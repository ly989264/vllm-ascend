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
    ``count``, ``total_ms``, ``max_ms`` and ``p90_ms`` describe the slow
    buckets, ``buckets`` and ``bucket_max_ms`` every bucket.
``_ascend_pool_lookup``
    one scheduler interval of synchronous pool lookups:
    ``[lookup_ms, lookups, longest_lookup_ms]``.
``_ascend_pool_load``
    one step of synchronous pool loading on the worker:
    ``[load_ms, requests]``.

The derived dict of each key holds ``count``, ``total_ms``, ``max_ms`` and
``p90_ms`` of its durations (for the slow batches of the first key), its
further counters, and the raw ``samples`` (at most ``MAX_SAMPLES``, the
oldest dropped). ``count``, ``total_ms``, ``max_ms`` and the counters are
exact for every observation; ``p90_ms`` is that of the kept samples.
"""

from collections.abc import Sequence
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
_MAX_SUFFIX = "_max_ms"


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
            slow_count=summary["count"],
            slow_total_ms=summary["total_ms"],
            slow_max_ms=summary["max_ms"],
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
