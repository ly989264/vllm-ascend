# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Batch-level timing summaries that the Ascend KV connectors add to their stats.

The connector stat classes keep these under keys that start with
``_ascend_`` so that they are told apart from the connector's own keys
(contract I2, section 3). A stat class stores the raw observations of a
key, ``{"samples": [[duration_ms, *counters], ...], "totals": {...}}``,
which is what travels between the worker, the scheduler and the logger.
The sample list keeps the newest ``MAX_SAMPLES`` observations only; the
totals keep the exact count, sum and maximum of every observation, so no
count or cumulative amount is cut with the samples. Only a percentile is
computed from the kept samples. Appending to a list is atomic, so worker
threads record without a lock and the stats stay serializable.

Keys and the meaning of one sample:

``_ascend_p2p_slow_batch``
    one transfer bucket of the Mooncake P2P worker:
    ``[elapsed_ms, bytes, failed]``. A bucket is slow when it took longer
    than ``SLOW_BATCH_THRESHOLD_MS`` or failed; the derived values
    ``count``, ``total_ms`` and ``max_ms`` describe the slow buckets,
    ``slow_p90_ms`` is their p90, and ``buckets`` and ``bucket_max_ms``
    cover every bucket.
``_ascend_pool_lookup``
    one scheduler interval of synchronous pool lookups:
    ``[lookup_ms, lookups, longest_lookup_ms]``.
``_ascend_pool_load``
    one step of synchronous pool loading on the worker:
    ``[load_ms, requests]``.

The derived dict of each key holds ``count``, ``total_ms``, ``max_ms`` and
``p90_ms`` of its durations, its further counters, and the raw ``samples``
(at most ``MAX_SAMPLES``, the oldest dropped). ``count``, ``total_ms``,
``max_ms`` and the counters are exact for every observation; ``p90_ms`` is
that of the kept samples, every kept bucket of the first key included.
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

# A P2P transfer bucket slower than this, or failed, is a slow batch.
SLOW_BATCH_THRESHOLD_MS = 100.0
# Raw observations kept per key; enough for a percentile of one interval.
MAX_SAMPLES = 256

_SAMPLES = "samples"
_TOTALS = "totals"
# Totals whose name ends like this are a maximum; the others are summed.
_MAX_SUFFIX = "max_ms"


def new_batch_stats(key: str) -> dict[str, Any]:
    """Raw observations of ``key``: its newest samples and the totals of all of them."""
    return {_SAMPLES: [], _TOTALS: empty_batch_totals(key)}


def empty_batch_totals(key: str) -> dict[str, Any]:
    """The totals of ``key`` before the first observation."""
    if key == P2P_SLOW_BATCH_KEY:
        return {
            "buckets": 0,
            "bucket_max_ms": 0.0,
            "count": 0,
            "total_ms": 0.0,
            "max_ms": 0.0,
            "slow_bytes": 0,
            "slow_failed": 0,
        }
    if key == POOL_LOOKUP_KEY:
        return {"count": 0, "total_ms": 0.0, "max_ms": 0.0, "lookups": 0, "lookup_max_ms": 0.0}
    return {"count": 0, "total_ms": 0.0, "max_ms": 0.0, "requests": 0}


def record_batch(key: str, stats: dict[str, Any], sample: Sequence[float]) -> None:
    """Append one observation to ``stats`` of ``key`` and add it to the totals.

    The oldest samples are dropped beyond ``MAX_SAMPLES``; the totals keep
    counting every observation.
    """
    samples = stats.setdefault(_SAMPLES, [])
    samples.append(list(sample))
    if len(samples) > MAX_SAMPLES:
        del samples[: len(samples) - MAX_SAMPLES]
    add_to_batch_totals(batch_totals(key, stats), key, sample)


def add_to_batch_totals(totals: dict[str, Any], key: str, sample: Sequence[float]) -> None:
    """Count one observation of ``key`` into its running totals."""
    duration = sample[0]
    if key == P2P_SLOW_BATCH_KEY:
        totals["buckets"] += 1
        totals["bucket_max_ms"] = max(totals["bucket_max_ms"], duration)
        if duration > SLOW_BATCH_THRESHOLD_MS or sample[2]:
            totals["count"] += 1
            totals["total_ms"] += duration
            totals["max_ms"] = max(totals["max_ms"], duration)
            totals["slow_bytes"] += sample[1]
            totals["slow_failed"] += sample[2]
        return
    totals["count"] += 1
    totals["total_ms"] += duration
    totals["max_ms"] = max(totals["max_ms"], duration)
    if key == POOL_LOOKUP_KEY:
        totals["lookups"] += sample[1]
        totals["lookup_max_ms"] = max(totals["lookup_max_ms"], sample[2])
    else:
        totals["requests"] += sample[1]


def batch_totals(key: str, stats: dict[str, Any] | None) -> dict[str, Any]:
    """The exact totals of the observations ``stats`` holds for ``key``.

    They are kept with the samples. Stats without them are a dict a
    consumer already summarized (its numbers are the totals) or raw
    samples alone (the totals are folded from them).
    """
    stats = stats or {}
    if _TOTALS in stats:
        return stats[_TOTALS]
    totals = empty_batch_totals(key)
    if "count" in stats:
        for name in totals:
            totals[name] = stats[name] if name in stats else totals[name]
        return totals
    for sample in stats.get(_SAMPLES) or ():
        add_to_batch_totals(totals, key, sample)
    return totals


def merge_batch_stats(key: str, target: dict[str, Any] | None, source: dict[str, Any] | None) -> dict[str, Any] | None:
    """Observations of both sides in a new dict, newest samples kept and totals added.

    ``None`` when both are empty.
    """
    if not source or not source.get(_SAMPLES):
        return target
    if not target or not target.get(_SAMPLES):
        return {_SAMPLES: list(source[_SAMPLES]), _TOTALS: dict(batch_totals(key, source))}
    target_totals, source_totals = batch_totals(key, target), batch_totals(key, source)
    return {
        _SAMPLES: (target[_SAMPLES] + source[_SAMPLES])[-MAX_SAMPLES:],
        _TOTALS: {
            name: max(value, source_totals[name]) if name.endswith(_MAX_SUFFIX) else value + source_totals[name]
            for name, value in target_totals.items()
        },
    }


def summarize_batch_stats(key: str, stats: dict[str, Any] | None) -> dict[str, Any]:
    """The numbers a consumer reads for ``key``.

    ``count``, ``total_ms``, ``max_ms`` and the counters are the totals of
    every observation; ``p90_ms`` is that of the kept ``samples``. For
    ``_ascend_p2p_slow_batch`` the common values describe the slow batches
    only; ``samples`` always holds every kept raw observation of the key.
    """
    samples = list((stats or {}).get(_SAMPLES) or [])
    durations = [sample[0] for sample in samples]
    totals = {
        name: value if isinstance(value, int) else _round(value) for name, value in batch_totals(key, stats).items()
    }
    summary: dict[str, Any] = {**totals, "p90_ms": _round(percentile(durations, 0.9)), _SAMPLES: samples}
    if key == P2P_SLOW_BATCH_KEY:
        slow = [sample for sample in samples if sample[0] > SLOW_BATCH_THRESHOLD_MS or sample[2]]
        summary.update(
            threshold_ms=SLOW_BATCH_THRESHOLD_MS,
            slow_p90_ms=_round(percentile([sample[0] for sample in slow], 0.9)),
        )
    return summary


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile; 0.0 without values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(ceil(fraction * len(ordered)) - 1, 0)]


def _round(value: float) -> float:
    return round(float(value), 3)


def slow_batch_reduce_values(stats: dict[str, Any] | None) -> dict[str, int | float]:
    """The slow batch series of the default logger's ``reduce()``; empty without a slow batch."""
    summary = summarize_batch_stats(P2P_SLOW_BATCH_KEY, stats)
    if not summary["count"]:
        return {}
    return {
        "Num slow transfer batches": summary["count"],
        "Slow batch max (ms)": summary["max_ms"],
        "Slow batch P90 (ms)": summary["slow_p90_ms"],
    }


def record_pool_lookup(stats: dict[str, Any], lookup_ms: float, lookups: int, longest_lookup_ms: float) -> None:
    """Record the synchronous pool lookups of one scheduler interval in the ``data`` of a stat class."""
    if lookups <= 0:
        return
    record_batch(
        POOL_LOOKUP_KEY,
        stats.setdefault(POOL_LOOKUP_KEY, new_batch_stats(POOL_LOOKUP_KEY)),
        [lookup_ms, lookups, longest_lookup_ms],
    )


def record_pool_load(stats: dict[str, Any], load_ms: float, requests: int) -> None:
    """Record one step of synchronous pool loading on the worker in the ``data`` of a stat class."""
    if requests <= 0:
        return
    record_batch(POOL_LOAD_KEY, stats.setdefault(POOL_LOAD_KEY, new_batch_stats(POOL_LOAD_KEY)), [load_ms, requests])


def pool_summary(stats: dict[str, Any]) -> dict[str, Any]:
    """The pool lookup and load series of the default logger's ``reduce()``; a key absent is not reported."""
    reduced: dict[str, Any] = {}
    if POOL_LOOKUP_KEY in stats:
        lookup = summarize_batch_stats(POOL_LOOKUP_KEY, stats[POOL_LOOKUP_KEY])
        reduced.update(
            ascend_store_pool_lookup_intervals=lookup["count"],
            ascend_store_pool_lookup_max_ms=lookup["max_ms"],
            ascend_store_pool_lookup_p90_ms=lookup["p90_ms"],
            ascend_store_pool_lookups=lookup["lookups"],
        )
    if POOL_LOAD_KEY in stats:
        load = summarize_batch_stats(POOL_LOAD_KEY, stats[POOL_LOAD_KEY])
        reduced.update(
            ascend_store_pool_load_steps=load["count"],
            ascend_store_pool_load_max_ms=load["max_ms"],
            ascend_store_pool_load_p90_ms=load["p90_ms"],
            ascend_store_pool_load_requests=load["requests"],
        )
    return reduced


class SyncPoolBatchStats:
    """Batch statistics of a connector whose synchronous pool keeps the step waiting.

    The connector hands the lookups of its scheduler (``time_lookup``) and the
    loads of its worker (``time_load``) to this object; ``time_lookups`` and
    ``time_loads`` switch each of the two on. The observations go into stat
    objects made by ``new_stats``, the connector's own stat class, so the
    ``_ascend_`` keys are aggregated by that class. ``take`` hands out the
    stat object holding the batches since its last call. Nothing is recorded
    on a side that was not switched on.
    """

    def __init__(self, new_stats: Callable[[], Any]) -> None:
        self._new_stats = new_stats
        self._lock = threading.Lock()
        # The lookups of the current scheduler interval:
        # lookup_ms, lookups, longest_lookup_ms.
        self._interval = [0.0, 0, 0.0]
        self._lookups: Any | None = None
        self._loads: Any | None = None

    def time_lookups(self) -> None:
        """From now on every ``time_lookup`` counts as one lookup of the current scheduler interval."""
        self._lookups = self._new_stats()

    def time_loads(self) -> None:
        """From now on every ``time_load`` is recorded as one loading step."""
        self._loads = self._new_stats()

    def time_lookup(self, lookup: Callable[..., Any], *args: Any) -> Any:
        """Run ``lookup(*args)``; its duration is one lookup of the current scheduler interval."""
        if self._lookups is None:
            return lookup(*args)
        started = time.perf_counter()
        try:
            return lookup(*args)
        finally:
            lookup_ms = (time.perf_counter() - started) * 1000
            with self._lock:
                interval = self._interval
                interval[0] += lookup_ms
                interval[1] += 1
                interval[2] = max(interval[2], lookup_ms)

    def time_load(self, load: Callable[[Any], Any], metadata: Any) -> Any:
        """Run ``load(metadata)``; its duration and the requests of ``metadata`` that can load are one step."""
        if self._loads is None:
            return load(metadata)
        started = time.perf_counter()
        try:
            return load(metadata)
        finally:
            load_ms = (time.perf_counter() - started) * 1000
            requests = sum(
                1 for request in metadata.requests if request.load_spec is not None and request.load_spec.can_load
            )
            with self._lock:
                record_pool_load(self._loads.data, load_ms, requests)

    def take(self) -> Any | None:
        """The stat object of the lookups and loads since the last call, or ``None`` without observations.

        Lookups and loads are timed in different processes (the scheduler's
        and the worker's), so one call returns the one that applies.
        """
        if self._lookups is None and self._loads is None:
            return None
        with self._lock:
            lookups, self._lookups = self._lookups, None if self._lookups is None else self._new_stats()
            loads, self._loads = self._loads, None if self._loads is None else self._new_stats()
            if lookups is not None:
                record_pool_lookup(lookups.data, *self._interval)
                self._interval = [0.0, 0, 0.0]
        stats = lookups if lookups is not None else loads
        return None if stats.is_empty() else stats
