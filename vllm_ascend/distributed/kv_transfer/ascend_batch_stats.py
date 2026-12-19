# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Batch-level timing summaries that the Ascend KV connectors add to their stats.

The connector stat classes keep these under keys that start with
``_ascend_`` so that they are told apart from the connector's own keys
(contract I2, section 3). A stat class stores raw observations only, as
``{"samples": [[duration_ms, *counters], ...]}``, which is what travels
between the worker, the scheduler and the logger; every number a consumer
reads is derived from the samples when the stats are turned into a dict or
reduced. Appending to a list is atomic, so worker threads record without a
lock and the stats stay serializable.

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
oldest dropped).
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


def new_batch_stats() -> dict[str, Any]:
    return {_SAMPLES: []}


def record_batch(stats: dict[str, Any], sample: Sequence[float]) -> None:
    """Append one observation; the oldest are dropped beyond ``MAX_SAMPLES``."""
    samples = stats[_SAMPLES]
    samples.append(list(sample))
    if len(samples) > MAX_SAMPLES:
        del samples[: len(samples) - MAX_SAMPLES]


def merge_batch_stats(target: dict[str, Any] | None, source: dict[str, Any] | None) -> dict[str, Any] | None:
    """Raw observations of both sides in a new dict, newest kept; ``None`` when both are empty."""
    if not source or not source.get(_SAMPLES):
        return target
    if not target or not target.get(_SAMPLES):
        return {_SAMPLES: list(source[_SAMPLES])}
    samples = target[_SAMPLES] + source[_SAMPLES]
    return {_SAMPLES: samples[-MAX_SAMPLES:]}


def summarize_batch_stats(key: str, stats: dict[str, Any] | None) -> dict[str, Any]:
    """The numbers a consumer reads for ``key``, computed from its raw observations.

    For ``_ascend_p2p_slow_batch`` the common values describe the slow batches
    only; ``samples`` always holds every raw observation of the key.
    """
    samples = list((stats or {}).get(_SAMPLES) or [])
    durations = [sample[0] for sample in samples]
    summary: dict[str, Any] = {
        "count": len(samples),
        "total_ms": _round(sum(durations)),
        "max_ms": _round(max(durations, default=0.0)),
        "p90_ms": _round(percentile(durations, 0.9)),
        _SAMPLES: samples,
    }
    if key == P2P_SLOW_BATCH_KEY:
        slow = [sample for sample in samples if sample[0] > SLOW_BATCH_THRESHOLD_MS or sample[2]]
        slow_durations = [sample[0] for sample in slow]
        summary.update(
            threshold_ms=SLOW_BATCH_THRESHOLD_MS,
            buckets=len(samples),
            bucket_max_ms=_round(max(durations, default=0.0)),
            count=len(slow),
            total_ms=_round(sum(slow_durations)),
            max_ms=_round(max(slow_durations, default=0.0)),
            p90_ms=_round(percentile(slow_durations, 0.9)),
            slow_count=len(slow),
            slow_total_ms=_round(sum(slow_durations)),
            slow_max_ms=_round(max(slow_durations, default=0.0)),
            slow_p90_ms=_round(percentile(slow_durations, 0.9)),
            slow_bytes=int(sum(sample[1] for sample in slow)),
            slow_failed=int(sum(sample[2] for sample in slow)),
        )
    elif key == POOL_LOOKUP_KEY:
        summary.update(
            lookups=int(sum(sample[1] for sample in samples)),
            lookup_max_ms=_round(max((sample[2] for sample in samples), default=0.0)),
        )
    elif key == POOL_LOAD_KEY:
        summary.update(requests=int(sum(sample[1] for sample in samples)))
    return summary


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile; 0.0 without values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(ceil(fraction * len(ordered)) - 1, 0)]


def _round(value: float) -> float:
    return round(float(value), 3)
