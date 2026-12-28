# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Batch-level timing summaries the Ascend KV connectors add to their stats under ``_ascend_`` keys.

A key keeps its raw figures in one process, the newest ``MAX_SAMPLES`` samples ``[duration_ms, *counters]`` and
the figures of every observation. The summary a consumer reads carries no samples, because the scheduler sends
it with every step; summaries merged in the logger process add their sums and keep the larger maxima. A sample
of ``_ascend_p2p_slow_batch`` is a Mooncake P2P transfer bucket ``[elapsed_ms, bytes, failed]``, slow when it
takes more than ``SLOW_BATCH_THRESHOLD_MS`` or fails; one of ``_ascend_pool_lookup`` a scheduler interval of
synchronous pool lookups ``[lookup_ms, lookups, longest_lookup_ms]``; one of ``_ascend_pool_load`` a loading
step of the worker ``[load_ms, requests]``.
"""

from __future__ import annotations

import contextlib
import copy
import math
import threading
import time
from collections.abc import Callable, Sequence
from math import ceil
from typing import Any

from vllm.logger import logger

ASCEND_KEY_PREFIX = "_ascend_"
P2P_SLOW_BATCH_KEY = f"{ASCEND_KEY_PREFIX}p2p_slow_batch"
POOL_LOOKUP_KEY = f"{ASCEND_KEY_PREFIX}pool_lookup"
POOL_LOAD_KEY = f"{ASCEND_KEY_PREFIX}pool_load"
ASCEND_BATCH_STATS_KEYS = (P2P_SLOW_BATCH_KEY, POOL_LOOKUP_KEY, POOL_LOAD_KEY)
_POOL_KEYS = (POOL_LOOKUP_KEY, POOL_LOAD_KEY)  # the keys whose series reduce_series names unless told otherwise
SLOW_BATCH_THRESHOLD_MS = 100.0  # a P2P transfer bucket slower than this, or failed, is a slow batch
MAX_SAMPLES = 256  # the newest raw observations a key keeps; its figures cover every observation
_SAMPLES = "samples"
_RAW_HIST = "_hist"
_RAW_SLOW_HIST = "_slow_hist"
_HIST_KEY = "hist"
_SLOW_HIST_KEY = "slow_hist"
_HIST_KEYS = frozenset({_RAW_HIST, _RAW_SLOW_HIST, _HIST_KEY, _SLOW_HIST_KEY})
# Figures a merged summary adds a value to; maxima keep the larger one, and percentiles are recomputed from hist.
_SUMS = ("count", "total_ms", "buckets", "slow_bytes", "slow_failed", "lookups", "requests")
_PERCENTILES = frozenset({"p90_ms", "slow_p90_ms"})
# The figures of the pool keys beyond count, total_ms and max_ms, and the sample column each counts.
_POOL_FIGURES = {POOL_LOOKUP_KEY: {"lookups": 1, "lookup_max_ms": 2}, POOL_LOAD_KEY: {"requests": 1}}
# The series of the keys in the default logger's ``reduce()``: (key, figure, series name).
_SERIES = (
    (P2P_SLOW_BATCH_KEY, "count", "Num slow transfer batches"),
    (P2P_SLOW_BATCH_KEY, "max_ms", "Slow batch max (ms)"),
    (P2P_SLOW_BATCH_KEY, "slow_p90_ms", "Slow batch P90 (ms)"),
    (POOL_LOOKUP_KEY, "count", "ascend_store_pool_lookup_intervals"),
    (POOL_LOOKUP_KEY, "max_ms", "ascend_store_pool_lookup_max_ms"),
    (POOL_LOOKUP_KEY, "p90_ms", "ascend_store_pool_lookup_p90_ms"),
    (POOL_LOOKUP_KEY, "lookups", "ascend_store_pool_lookups"),
    (POOL_LOAD_KEY, "count", "ascend_store_pool_load_steps"),
    (POOL_LOAD_KEY, "max_ms", "ascend_store_pool_load_max_ms"),
    (POOL_LOAD_KEY, "p90_ms", "ascend_store_pool_load_p90_ms"),
    (POOL_LOAD_KEY, "requests", "ascend_store_pool_load_requests"),
)
# Each stat object has a lock of its own (``AscendBatchStats.batch_lock``): its recordings, its hand-out and
# its merge run under it, so the pull worker of one connector never waits for the statistics interval of
# another. The lock is made on first use and left out when the object is pickled to the engine core and the
# logger process; this lock guards the making only.
_LOCK_MAKER = threading.Lock()
_LOCK_ATTR = "_ascend_batch_lock"


def _quantize_ms(duration_ms: float) -> float:
    """Quantize a non-negative millisecond duration to a bounded log-linear histogram bin.

    Exact for common integer ms values (0..100ms in 1ms steps, 100..1000ms in 5ms steps) while keeping
    the total number of distinct bins strictly bounded for compact cross-process serialization.
    """
    if duration_ms <= 0.0:
        return 0.0
    if duration_ms < 10.0:
        return round(duration_ms * 10.0) / 10.0
    if duration_ms < 100.0:
        return float(round(duration_ms))
    if duration_ms < 1000.0:
        return round(duration_ms / 5.0) * 5.0
    if duration_ms < 10000.0:
        return round(duration_ms / 25.0) * 25.0
    return round(duration_ms / 100.0) * 100.0


def _hist_add(hist: dict[float, int], duration_ms: float, count: int = 1) -> None:
    if count <= 0:
        return
    bucket = _quantize_ms(float(duration_ms))
    hist[bucket] = hist.get(bucket, 0) + count


def _hist_to_pairs(hist: dict[float, int] | Sequence[Sequence[float]] | None) -> list[list[float | int]]:
    if not hist:
        return []
    if isinstance(hist, dict):
        return [[float(bucket), int(count)] for bucket, count in sorted(hist.items()) if count > 0]
    merged: dict[float, int] = {}
    for entry in hist:
        if len(entry) >= 2 and entry[1] > 0:
            bucket = float(entry[0])
            merged[bucket] = merged.get(bucket, 0) + int(entry[1])
    return [[bucket, count] for bucket, count in sorted(merged.items())]


def _merge_hist_dicts(target: dict[float, int] | None, source: dict[float, int] | None) -> dict[float, int]:
    merged: dict[float, int] = dict(target or {})
    for bucket, count in (source or {}).items():
        if count > 0:
            merged[bucket] = merged.get(bucket, 0) + int(count)
    return merged


def _merge_hist_pairs(
    left: Sequence[Sequence[float]] | None,
    right: Sequence[Sequence[float]] | None,
) -> list[list[float | int]]:
    merged: dict[float, int] = {}
    for side in (left, right):
        if not side:
            continue
        for entry in side:
            if len(entry) >= 2 and entry[1] > 0:
                bucket = float(entry[0])
                merged[bucket] = merged.get(bucket, 0) + int(entry[1])
    return [[bucket, count] for bucket, count in sorted(merged.items())]


def _summary_hist_pairs(
    summary: dict[str, Any], hist_key: str, fallback_value_key: str, fallback_count: int
) -> list[list[float | int]]:
    if hist_key in summary and isinstance(summary[hist_key], list):
        return _hist_to_pairs(summary[hist_key])
    if fallback_count > 0:
        val = summary.get(fallback_value_key, 0.0)
        if _is_valid_duration(val):
            return [[_quantize_ms(float(val)), int(fallback_count)]]
    return []


def _hist_percentile(pairs: Sequence[Sequence[float]], fraction: float) -> float:
    """Nearest-rank percentile over sorted ``[[bucket_ms, count], ...]`` pairs; 0.0 when empty."""
    total = sum(int(entry[1]) for entry in pairs if len(entry) >= 2 and entry[1] > 0)
    if total <= 0:
        return 0.0
    rank = max(ceil(fraction * total), 1)
    seen = 0
    for entry in pairs:
        if len(entry) < 2 or entry[1] <= 0:
            continue
        seen += int(entry[1])
        if seen >= rank:
            return float(entry[0])
    return float(pairs[-1][0])


def new_batch_stats(key: str) -> dict[str, Any]:
    """The raw figures of ``key`` before its first observation."""
    names = ["count", "total_ms", "max_ms", *_POOL_FIGURES.get(key, ())]
    names += ["buckets", "bucket_max_ms", "slow_bytes", "slow_failed"] if key == P2P_SLOW_BATCH_KEY else []
    raw: dict[str, Any] = {_SAMPLES: [], _RAW_HIST: {}, **dict.fromkeys(names, 0)}
    if key == P2P_SLOW_BATCH_KEY:
        raw[_RAW_SLOW_HIST] = {}
    return raw


def _is_valid_duration(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def record_sample(key: str, stats: dict[str, Any], sample: Sequence[float]) -> None:
    """Count one observation of ``key`` into its raw ``stats``: its samples and its figures.

    The caller holds the lock of the stat object the raw figures belong to (``AscendBatchStats.record_batch``).
    """
    if not sample or not _is_valid_duration(sample[0]):
        return
    duration = sample[0]
    for name, column in _POOL_FIGURES.get(key, {}).items():
        if name.endswith("_ms") and not _is_valid_duration(sample[column]):
            return
    samples = stats.setdefault(_SAMPLES, [])
    samples.append(list(sample))
    del samples[:-MAX_SAMPLES]
    _hist_add(stats.setdefault(_RAW_HIST, {}), duration)
    if key == P2P_SLOW_BATCH_KEY:
        # Every bucket counts here; the slow batches alone feed the figures below.
        stats["buckets"] += 1
        stats["bucket_max_ms"] = max(stats["bucket_max_ms"], duration)
        if duration <= SLOW_BATCH_THRESHOLD_MS and not sample[2]:
            return
        _hist_add(stats.setdefault(_RAW_SLOW_HIST, {}), duration)
        stats["slow_bytes"] += sample[1]
        stats["slow_failed"] += sample[2]
    stats["count"] += 1
    stats["total_ms"] += duration
    stats["max_ms"] = max(stats["max_ms"], duration)
    for name, column in _POOL_FIGURES.get(key, {}).items():
        stats[name] = max(stats[name], sample[column]) if name.endswith("_ms") else stats[name] + sample[column]


def _downsample_samples(samples: list[Any], limit: int) -> list[Any]:
    """Select ``limit`` evenly spaced samples across ``samples`` when it exceeds ``limit``."""
    n = len(samples)
    if n <= limit:
        return list(samples)
    if limit <= 0:
        return []
    return [samples[(i * n) // limit] for i in range(limit)]


def _merge_samples(
    target: dict[str, Any],
    source: dict[str, Any],
    limit: int = MAX_SAMPLES,
) -> list[Any]:
    """Combine raw sample lists proportionally across both sides when total exceeds ``limit``.

    Preserves samples evenly from both ``target`` and ``source`` (weighted by their total observation
    counts) so merging many ranks does not drop earlier/lower ranks as ``[-MAX_SAMPLES:]`` would.
    """
    t_samples = target[_SAMPLES]
    s_samples = source[_SAMPLES]
    if len(t_samples) + len(s_samples) <= limit:
        return t_samples + s_samples
    if not t_samples:
        return _downsample_samples(s_samples, limit)
    if not s_samples:
        return _downsample_samples(t_samples, limit)
    t_obs = max(target.get("buckets", target.get("count", len(t_samples))), len(t_samples))
    s_obs = max(source.get("buckets", source.get("count", len(s_samples))), len(s_samples))
    keep_t = round(limit * t_obs / (t_obs + s_obs))
    keep_t = max(1, min(len(t_samples), keep_t))
    keep_s = limit - keep_t
    if keep_s > len(s_samples):
        keep_s = len(s_samples)
        keep_t = limit - keep_s
    elif keep_s == 0:
        keep_s = 1
        keep_t = limit - 1
    return _downsample_samples(t_samples, keep_t) + _downsample_samples(s_samples, keep_s)


def batch_observed(key: str, stats: dict[str, Any] | None) -> bool:
    """Whether the raw or summarized ``stats`` of ``key`` holds an observation."""
    stats = stats or {}
    return bool(stats[_SAMPLES] if _SAMPLES in stats else stats.get("buckets", stats.get("count")))


def merge_batch_stats(key: str, target: dict[str, Any] | None, source: dict[str, Any] | None) -> dict[str, Any] | None:
    """The observations of both sides in a new dict, or ``target`` itself when ``source`` holds none.

    Two raw sides combine their raw samples and histograms; when either side is already summarized, both
    are summarized first and their sparse histograms are summed additively so merged ``p90_ms`` /
    ``slow_p90_ms`` reflect the true combined distribution rather than collapsing to ``max_ms``.
    """
    if not batch_observed(key, source):
        return target
    if not batch_observed(key, target):
        if _SAMPLES not in source:
            return summarize_batch_stats(key, source)
        copied = {**source, _SAMPLES: list(source[_SAMPLES])}
        if _RAW_HIST in source:
            copied[_RAW_HIST] = dict(source[_RAW_HIST])
        if _RAW_SLOW_HIST in source:
            copied[_RAW_SLOW_HIST] = dict(source[_RAW_SLOW_HIST])
        return copied
    if _SAMPLES in target and _SAMPLES in source:
        merged = {
            name: target[name] + value if name in _SUMS else max(target[name], value)
            for name, value in source.items()
            if name != _SAMPLES and name not in _HIST_KEYS
        }
        merged[_SAMPLES] = _merge_samples(target, source, MAX_SAMPLES)
        merged[_RAW_HIST] = _merge_hist_dicts(target.get(_RAW_HIST), source.get(_RAW_HIST))
        if key == P2P_SLOW_BATCH_KEY:
            merged[_RAW_SLOW_HIST] = _merge_hist_dicts(target.get(_RAW_SLOW_HIST), source.get(_RAW_SLOW_HIST))
        return merged

    t_sum = summarize_batch_stats(key, target)
    s_sum = summarize_batch_stats(key, source)
    merged = {
        name: t_sum[name] + value if name in _SUMS else max(t_sum[name], value)
        for name, value in s_sum.items()
        if name not in _HIST_KEYS and name not in _PERCENTILES
    }
    t_obs = int(t_sum.get("buckets", t_sum.get("count", 0)))
    s_obs = int(s_sum.get("buckets", s_sum.get("count", 0)))
    merged_hist = _merge_hist_pairs(
        _summary_hist_pairs(t_sum, _HIST_KEY, "p90_ms", t_obs),
        _summary_hist_pairs(s_sum, _HIST_KEY, "p90_ms", s_obs),
    )
    merged[_HIST_KEY] = merged_hist
    merged["p90_ms"] = round(_hist_percentile(merged_hist, 0.9), 3)
    if key == P2P_SLOW_BATCH_KEY:
        t_slow_obs = int(t_sum.get("count", 0))
        s_slow_obs = int(s_sum.get("count", 0))
        merged_slow_hist = _merge_hist_pairs(
            _summary_hist_pairs(t_sum, _SLOW_HIST_KEY, "slow_p90_ms", t_slow_obs),
            _summary_hist_pairs(s_sum, _SLOW_HIST_KEY, "slow_p90_ms", s_slow_obs),
        )
        merged[_SLOW_HIST_KEY] = merged_slow_hist
        merged["slow_p90_ms"] = round(_hist_percentile(merged_slow_hist, 0.9), 3)
    return merged


def summarize_batch_stats(key: str, stats: dict[str, Any] | None) -> dict[str, Any]:
    """The figures a consumer reads for ``key``: scalar totals/maxima, percentiles, and compact merge histograms."""
    if stats and _SAMPLES not in stats:
        copied = dict(stats)
        if _HIST_KEY in copied and isinstance(copied[_HIST_KEY], list):
            copied[_HIST_KEY] = [list(pair) for pair in copied[_HIST_KEY]]
        if _SLOW_HIST_KEY in copied and isinstance(copied[_SLOW_HIST_KEY], list):
            copied[_SLOW_HIST_KEY] = [list(pair) for pair in copied[_SLOW_HIST_KEY]]
        return copied  # a summary that reached the logger process: a copy, the consumer keeps it
    figures = dict(stats or new_batch_stats(key))
    samples = figures.pop(_SAMPLES)
    raw_hist = figures.pop(_RAW_HIST, None)
    raw_slow_hist = figures.pop(_RAW_SLOW_HIST, None)
    if raw_hist is None and samples:
        raw_hist = {}
        for sample in samples:
            if sample and _is_valid_duration(sample[0]):
                _hist_add(raw_hist, sample[0])
    if key == P2P_SLOW_BATCH_KEY and raw_slow_hist is None and samples:
        raw_slow_hist = {}
        for sample in samples:
            if sample and _is_valid_duration(sample[0]) and (sample[0] > SLOW_BATCH_THRESHOLD_MS or sample[2]):
                _hist_add(raw_slow_hist, sample[0])
    summary: dict[str, Any] = {
        name: value if isinstance(value, int) else round(float(value), 3)
        for name, value in figures.items()
        if name not in _HIST_KEYS
    }
    hist_pairs = _hist_to_pairs(raw_hist)
    obs_count = int(summary.get("buckets", summary.get("count", 0)))
    if len(samples) >= obs_count and samples:
        summary["p90_ms"] = round(percentile([sample[0] for sample in samples], 0.9), 3)
    elif hist_pairs:
        summary["p90_ms"] = round(_hist_percentile(hist_pairs, 0.9), 3)
    else:
        summary["p90_ms"] = 0.0
    summary[_HIST_KEY] = hist_pairs
    if key == P2P_SLOW_BATCH_KEY:
        slow_pairs = _hist_to_pairs(raw_slow_hist)
        slow = [sample[0] for sample in samples if sample[0] > SLOW_BATCH_THRESHOLD_MS or sample[2]]
        slow_count = int(summary.get("count", 0))
        if len(slow) >= slow_count and slow:
            slow_p90 = round(percentile(slow, 0.9), 3)
        elif slow_pairs:
            slow_p90 = round(_hist_percentile(slow_pairs, 0.9), 3)
        else:
            slow_p90 = 0.0
        summary.update(
            threshold_ms=SLOW_BATCH_THRESHOLD_MS,
            slow_p90_ms=slow_p90,
            slow_hist=slow_pairs,
        )
    return summary


def percentile(values: Sequence[float], fraction: float) -> float:
    """The nearest-rank percentile of ``values``; 0.0 without values."""
    if not values:
        return 0.0
    return sorted(values)[max(ceil(fraction * len(values)) - 1, 0)]


def reduce_series(data: dict[str, Any], keys: Sequence[str] = _POOL_KEYS) -> dict[str, int | float]:
    """The default logger's ``reduce()`` series of ``keys`` in the ``data`` of a stat class; a key that is absent
    or whose ``count`` is zero (a slow batch key without a slow batch) adds no series."""
    series = {}
    for key in keys:
        summary = summarize_batch_stats(key, data.get(key))
        if key in data and summary["count"]:
            series |= {name: summary[figure] for k, figure, name in _SERIES if k == key}
    return series


class AscendBatchStats:
    """The ``_ascend_`` keys in the ``data`` of a connector's stat class: recording, the payload without the
    samples and the merge; the other series of the stat class stay its own."""

    @property
    def batch_lock(self) -> threading.RLock:
        """The lock of this stat object, made on first use.

        The stat classes are dataclasses whose ``__init__`` does not call this mixin, so the lock cannot be
        made there; it is made under ``_LOCK_MAKER`` the first time the object records, is handed out or
        merges, and stays with the object from then on.
        """
        lock = self.__dict__.get(_LOCK_ATTR)
        if lock is None:
            with _LOCK_MAKER:
                lock = self.__dict__.setdefault(_LOCK_ATTR, threading.RLock())
        return lock

    def __getstate__(self) -> dict[str, Any]:
        # A lock is meaningless in the process that restores the object (the engine core, the logger): it is
        # left out here, and the restored object makes one of its own.
        state = self.__dict__.copy()
        state.pop(_LOCK_ATTR, None)
        return state

    def record_batch(self, key: str, *sample: float) -> None:
        # A worker thread records its batches while the statistics interval hands the object out: both
        # take the lock of this object.
        with self.batch_lock:
            record_sample(key, self.data.setdefault(key, new_batch_stats(key)), sample)

    def record_bucket_transfer(self, elapsed_ms: float, bytes_transferred: int, failed: bool) -> None:
        """Record one transfer bucket of the pull worker for the slow batch summary."""
        self.record_batch(P2P_SLOW_BATCH_KEY, elapsed_ms, bytes_transferred, int(failed))

    def record_pool_lookup_interval(self, lookup_ms: float, lookups: int, longest_lookup_ms: float) -> None:
        """Record the synchronous pool lookups of one scheduler interval; nothing without a lookup."""
        if lookups > 0:
            self.record_batch(POOL_LOOKUP_KEY, lookup_ms, lookups, longest_lookup_ms)

    def record_pool_load_step(self, load_ms: float, requests: int) -> None:
        """Record one step of synchronous pool loading on the worker; nothing without a request."""
        if requests > 0:
            self.record_batch(POOL_LOAD_KEY, load_ms, requests)

    def is_empty(self) -> bool:
        """Whether ``data`` holds nothing to report.

        Content is an observed batch key, a non-empty list (a series) or a value of another type: a counter
        is content even when it is zero, so that a gauge which went back to zero is still reported. A batch
        key that is ``None`` or an empty batch dict holds no observation and is not content. A worker thread
        may be recording into this object while the question is asked: the answer is taken under the lock.
        """
        with self.batch_lock:
            for key, value in self.data.items():
                if value is None:
                    continue  # a batch key with nothing behind it
                if isinstance(value, dict):
                    if key in ASCEND_BATCH_STATS_KEYS:
                        if batch_observed(key, value):
                            return False
                    elif value:
                        return False
                elif isinstance(value, list):
                    if value:
                        return False
                else:
                    return False  # a counter or a gauge, zero included
            return True

    def to_dict(self) -> dict[str, Any]:
        """The payload of these stats: every batch key that holds observations, as its summary; no samples.

        A batch key without an observation is left out: its raw figures (with the empty sample list) are
        the business of the process that recorded them and do not travel. The payload is one moment of
        the object: it is taken under the lock, so no figure of it belongs to two, and every mutable
        value of it is a copy, so no series of the object is shared with a consumer or a recording
        thread.
        """
        with self.batch_lock:
            data = dict(self.data)
            for key, value in data.items():
                if key not in ASCEND_BATCH_STATS_KEYS:
                    if isinstance(value, list):
                        data[key] = value.copy()
                    elif isinstance(value, (dict, set)):
                        data[key] = copy.deepcopy(value)
            for key in ASCEND_BATCH_STATS_KEYS:
                stats = data.pop(key, None)
                if batch_observed(key, stats):
                    data[key] = summarize_batch_stats(key, stats)
            return data

    def merge_ascend_batch_stats(self, other: Any) -> Any:
        """Add the batch observations of ``other`` to these stats; returns ``self``.

        A key only ``other`` carries is added, one only these stats carry stays as it is; a key neither
        side observed stays out of ``data`` (the merge of two empty sides is nothing, not ``None``). An
        ``other`` without this mixin (the plain upstream stats the logger aggregates) carries no
        ``batch_lock`` and is merged under the lock of this object alone. Both objects are locked for
        the merge, and in one order: a recording that runs against it is counted, and two merges that
        run against each other (each one merging the other) cannot deadlock. An object merged into
        itself takes its lock once.
        """
        first = self.batch_lock
        second = getattr(other, "batch_lock", None)
        if second is None or second is first:
            second = contextlib.nullcontext()  # no second object to lock: the one lock is taken once
        elif id(second) < id(first):
            first, second = second, first
        with first, second:
            for key in ASCEND_BATCH_STATS_KEYS:
                if key in other.data:
                    merged = merge_batch_stats(key, self.data.get(key), other.data[key])
                    if merged is not None:
                        self.data[key] = merged
            return self


def is_pool_load_stats_rank() -> bool:
    """Whether this worker rank should record synchronous pool load stats.

    Only TP rank 0 of PP rank 0 records per-step synchronous pool load batches so that aggregating
    across TP x PP workers does not overcount the same step. Falls back to ``True`` when the
    distributed groups are not initialized (e.g. standalone unit tests).
    """
    try:
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        return get_tp_group().rank_in_group == 0 and get_pp_group().rank_in_group == 0
    except Exception:
        return True


class SyncPoolBatchStats:
    """The lookups of the scheduler side and the loads of the worker side of a connector whose synchronous pool
    keeps the step waiting. ``time_lookups`` and ``time_loads`` switch a side on; the batches go into stat
    objects of the connector's own stat class, and ``take`` hands out what was recorded since its last call."""

    def __init__(self, new_stats: Callable[[], Any] | None) -> None:
        self._new_stats = new_stats
        self._lock = threading.RLock()
        self._interval = [0.0, 0, 0.0]  # lookup_ms, lookups, longest_lookup_ms of the current scheduler interval
        self._lookups: Any | None = None
        self._loads: Any | None = None

    def time_lookups(self) -> None:
        if self._new_stats is not None:
            self._lookups = self._new_stats()

    def time_loads(self) -> None:
        if self._new_stats is not None:
            self._loads = self._new_stats()

    def _timed(self, call: Callable[..., Any], args: tuple, note: Callable[..., None]) -> Any:
        """Run ``call(*args)``; ``note`` gets the duration in ms and ``args``, also when the call raises.

        The note is statistics: when it fails, its error is reported once and never replaces the exception
        or the result of the call.
        """
        started = time.perf_counter()
        try:
            return call(*args)
        finally:
            try:
                with self._lock:
                    note((time.perf_counter() - started) * 1000, *args)
            except Exception as exc:
                logger.error_once(
                    "ascend_batch_stats: the duration of a synchronous pool lookup or load is not recorded (%s)",
                    type(exc).__name__,
                )

    def time_lookup(self, lookup: Callable[..., Any], *args: Any) -> Any:
        """Run ``lookup(*args)``; its duration is one lookup of the current scheduler interval."""
        if self._lookups is None:
            return lookup(*args)
        return self._timed(lookup, args, self._note_lookup)

    def _note_lookup(self, lookup_ms: float, *unused: Any) -> None:
        self._interval = [self._interval[0] + lookup_ms, self._interval[1] + 1, max(self._interval[2], lookup_ms)]

    def time_load(self, load: Callable[[Any], Any], metadata: Any) -> Any:
        """Run ``load(metadata)``; its duration and the requests of ``metadata`` that can load are one step."""
        if self._loads is None:
            return load(metadata)
        return self._timed(load, (metadata,), self._note_load)

    def _note_load(self, load_ms: float, metadata: Any) -> None:
        requests = sum(1 for r in metadata.requests if r.load_spec is not None and r.load_spec.can_load)
        self._loads.record_pool_load_step(load_ms, requests)

    def take(self) -> Any | None:
        """The stat object of the lookups and the loads since the last call, or ``None`` without observations.

        Lookups and loads are timed in different processes in production (the scheduler's and the
        worker's), so one call usually returns one of the two; a process that times both gets both, in
        one stat object.
        """
        if self._lookups is None and self._loads is None:
            return None
        with self._lock:
            lookups, self._lookups = self._lookups, None if self._lookups is None else self._new_stats()
            loads, self._loads = self._loads, None if self._loads is None else self._new_stats()
            if lookups is not None:
                lookups.record_pool_lookup_interval(*self._interval)
                self._interval = [0.0, 0, 0.0]
        if lookups is None:
            return None if loads is None or loads.is_empty() else loads
        if loads is not None and not loads.is_empty():
            lookups.aggregate(loads)
        return None if lookups.is_empty() else lookups


NO_POOL_BATCH_STATS = SyncPoolBatchStats(None)
