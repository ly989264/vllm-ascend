# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Batch-level timing summaries the Ascend KV connectors add to their stats under ``_ascend_`` keys.

A key keeps its raw figures in one process: the newest ``MAX_SAMPLES`` samples ``[duration_ms, *counters]``
and the figures of every observation. The summary a consumer reads carries no samples, because the scheduler
sends it with every step; summaries merged in the logger process add their sums and keep the larger maxima.
Samples: ``_ascend_p2p_slow_batch`` ``[elapsed_ms, bytes, failed]`` is a Mooncake P2P transfer bucket, slow
when it takes more than ``SLOW_BATCH_THRESHOLD_MS`` or fails; ``_ascend_pool_lookup`` ``[lookup_ms, lookups,
longest_lookup_ms]`` is a scheduler interval of synchronous pool lookups; ``_ascend_pool_load`` ``[load_ms,
requests]`` is a step of synchronous pool loading on the worker.
"""

import threading
import time
from collections.abc import Callable, Sequence
from math import ceil
from typing import Any

ASCEND_KEY_PREFIX = "_ascend_"
P2P_SLOW_BATCH_KEY = f"{ASCEND_KEY_PREFIX}p2p_slow_batch"
POOL_LOOKUP_KEY = f"{ASCEND_KEY_PREFIX}pool_lookup"
POOL_LOAD_KEY = f"{ASCEND_KEY_PREFIX}pool_load"
ASCEND_BATCH_STATS_KEYS = (P2P_SLOW_BATCH_KEY, POOL_LOOKUP_KEY, POOL_LOAD_KEY)
SLOW_BATCH_THRESHOLD_MS = 100.0  # a P2P transfer bucket slower than this, or failed, is a slow batch
MAX_SAMPLES = 256  # the newest raw observations a key keeps; its figures cover every observation
_SAMPLES = "samples"
# Figures a merged summary adds a value to; every other figure (a maximum, a percentile) keeps the larger one.
_SUMS = ("count", "total_ms", "buckets", "slow_bytes", "slow_failed", "lookups", "requests")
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
# Stat objects are recorded into, swapped and cloned under this lock: worker
# threads record their batches while the statistics interval hands them out.
BATCH_STATS_LOCK = threading.RLock()


def new_batch_stats(key: str) -> dict[str, Any]:
    """The raw figures of ``key`` before its first observation."""
    names = ["count", "total_ms", "max_ms", *_POOL_FIGURES.get(key, ())]
    if key == P2P_SLOW_BATCH_KEY:
        names += ["buckets", "bucket_max_ms", "slow_bytes", "slow_failed"]
    return {_SAMPLES: [], **dict.fromkeys(names, 0)}


def record_sample(key: str, stats: dict[str, Any], sample: Sequence[float]) -> None:
    """Count one observation of ``key`` into its raw ``stats``: its samples and its figures."""
    with BATCH_STATS_LOCK:
        samples = stats.setdefault(_SAMPLES, [])
        samples.append(list(sample))
        del samples[:-MAX_SAMPLES]
        duration = sample[0]
        if key == P2P_SLOW_BATCH_KEY:
            # Every bucket counts here; the slow batches alone feed the figures below.
            stats["buckets"] += 1
            stats["bucket_max_ms"] = max(stats["bucket_max_ms"], duration)
            if duration <= SLOW_BATCH_THRESHOLD_MS and not sample[2]:
                return
            stats["slow_bytes"] += sample[1]
            stats["slow_failed"] += sample[2]
        stats["count"] += 1
        stats["total_ms"] += duration
        stats["max_ms"] = max(stats["max_ms"], duration)
        for name, column in _POOL_FIGURES.get(key, {}).items():
            added = sample[column]
            stats[name] = max(stats[name], added) if name.endswith("_ms") else stats[name] + added


def batch_observed(key: str, stats: dict[str, Any] | None) -> bool:
    """Whether the raw or summarized ``stats`` of ``key`` holds an observation."""
    stats = stats or {}
    return bool(stats[_SAMPLES] if _SAMPLES in stats else stats.get("buckets", stats.get("count")))


def merge_batch_stats(key: str, target: dict[str, Any] | None, source: dict[str, Any] | None) -> dict[str, Any] | None:
    """The observations of both sides in a new dict, or ``target`` itself when ``source`` holds none.

    Two raw sides keep the newest ``MAX_SAMPLES`` samples. A summarized side has
    no samples, so both are summarized first.
    """
    if not batch_observed(key, source):
        return target
    if not batch_observed(key, target):
        return dict(source) if _SAMPLES not in source else {**source, _SAMPLES: list(source[_SAMPLES])}
    if not (_SAMPLES in target and _SAMPLES in source):
        target, source = summarize_batch_stats(key, target), summarize_batch_stats(key, source)
    merged = {
        name: target[name] + value if name in _SUMS else max(target[name], value)
        for name, value in source.items()
        if name != _SAMPLES
    }
    if _SAMPLES in target:
        merged[_SAMPLES] = (target[_SAMPLES] + source[_SAMPLES])[-MAX_SAMPLES:]
    return merged


def summarize_batch_stats(key: str, stats: dict[str, Any] | None) -> dict[str, Any]:
    """The figures a consumer reads for ``key``: those of every observation and the percentiles of the kept samples."""
    if stats and _SAMPLES not in stats:
        return stats  # a summary that reached the logger process
    figures = dict(stats or new_batch_stats(key))
    samples = figures.pop(_SAMPLES)
    summary = {name: value if isinstance(value, int) else round(float(value), 3) for name, value in figures.items()}
    summary["p90_ms"] = round(percentile([sample[0] for sample in samples], 0.9), 3)
    if key == P2P_SLOW_BATCH_KEY:
        slow = [sample[0] for sample in samples if sample[0] > SLOW_BATCH_THRESHOLD_MS or sample[2]]
        summary.update(threshold_ms=SLOW_BATCH_THRESHOLD_MS, slow_p90_ms=round(percentile(slow, 0.9), 3))
    return summary


def percentile(values: Sequence[float], fraction: float) -> float:
    """The nearest-rank percentile of ``values``; 0.0 without values."""
    if not values:
        return 0.0
    return sorted(values)[max(ceil(fraction * len(values)) - 1, 0)]


def reduce_series(data: dict[str, Any], *keys: str) -> dict[str, int | float]:
    """The default logger's ``reduce()`` series of ``keys`` in the ``data`` of a stat class.

    A key that is absent, or whose ``count`` is zero (a slow batch key without
    a slow batch), adds no series.
    """
    series = {}
    for key in keys:
        summary = summarize_batch_stats(key, data.get(key))
        if key in data and summary["count"]:
            series |= {name: summary[figure] for k, figure, name in _SERIES if k == key}
    return series


class AscendBatchStats:
    """The ``_ascend_`` keys in the ``data`` of a connector's stat class.

    The class records them, summarizes them for the payload without the
    samples and merges them; the other series of the stat class stay its own.
    """

    def record_batch(self, key: str, *sample: float) -> None:
        with BATCH_STATS_LOCK:  # the stat dict is taken under the lock a swap hands it out with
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
        # A batch key without observations is empty; any other value is content.
        return not any(not isinstance(value, dict) or batch_observed(key, value) for key, value in self.data.items())

    def to_dict(self) -> dict[str, Any]:
        """The payload of these stats: every batch key that holds observations, as its summary."""
        data = dict(self.data)
        for key in ASCEND_BATCH_STATS_KEYS:
            stats = data.pop(key, None)
            if batch_observed(key, stats):
                data[key] = summarize_batch_stats(key, stats)
        return data

    def merge_ascend_batch_stats(self, other: Any) -> Any:
        """Add the batch observations of ``other`` to these stats; returns ``self``."""
        for key in ASCEND_BATCH_STATS_KEYS:
            if key in other.data:
                self.data[key] = merge_batch_stats(key, self.data.get(key), other.data[key])
        return self


class SyncPoolBatchStats:
    """The lookups and loads of a connector whose synchronous pool keeps the step waiting, timed per batch.

    ``time_lookups`` and ``time_loads`` switch the scheduler side and the
    worker side on. The batches go into stat objects of the connector's own
    stat class, so that class aggregates the ``_ascend_`` keys; ``take`` hands
    out the object recorded since its last call.
    """

    def __init__(self, new_stats: Callable[[], Any]) -> None:
        self._new_stats = new_stats
        self._interval = [0.0, 0, 0.0]  # lookup_ms, lookups, longest_lookup_ms of the current scheduler interval
        self._lookups: Any | None = None
        self._loads: Any | None = None

    def time_lookups(self) -> None:
        """From now on every ``time_lookup`` counts as one lookup of the current scheduler interval."""
        self._lookups = self._new_stats()

    def time_loads(self) -> None:
        """From now on every ``time_load`` is recorded as one loading step."""
        self._loads = self._new_stats()

    @staticmethod
    def _timed(call: Callable[..., Any], args: tuple, note: Callable[..., None]) -> Any:
        """Run ``call(*args)``; ``note`` gets the duration in ms and ``args``, also when the call raises."""
        started = time.perf_counter()
        try:
            return call(*args)
        finally:
            with BATCH_STATS_LOCK:
                note((time.perf_counter() - started) * 1000, *args)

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
        """The stat object of the lookups or the loads since the last call, or ``None`` without observations.

        Lookups and loads are timed in different processes (the scheduler's
        and the worker's), so one call returns the one that applies.
        """
        with BATCH_STATS_LOCK:
            lookups, self._lookups = self._lookups, None if self._lookups is None else self._new_stats()
            loads, self._loads = self._loads, None if self._loads is None else self._new_stats()
            if lookups is not None:
                lookups.record_pool_lookup_interval(*self._interval)
                self._interval = [0.0, 0, 0.0]
        stats = lookups if lookups is not None else loads
        return None if stats is None or stats.is_empty() else stats
