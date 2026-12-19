# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from dataclasses import dataclass
from statistics import fmean
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.v1.metrics.utils import create_metric_per_engine

from vllm_ascend.distributed.kv_transfer.ascend_batch_stats import (
    ASCEND_BATCH_STATS_KEYS,
    POOL_LOAD_KEY,
    POOL_LOOKUP_KEY,
    merge_batch_stats,
    new_batch_stats,
    record_batch,
    summarize_batch_stats,
)

LOAD_GET_HISTOGRAM_BUCKETS = (
    1e-3,
    5e-3,
    1e-2,
    5e-2,
    1e-1,
    2e-1,
    3e-1,
    4e-1,
    5e-1,
    7.5e-1,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
)


@dataclass
class AscendStoreKVConnectorStats(KVConnectorStats):
    """Serializable CANN AscendStore connector metrics.

    Two batch-level summaries travel under ``_ascend_`` keys (see
    ``ascend_batch_stats``), as for the AscendStore connector:
    ``_ascend_pool_lookup`` holds one sample per scheduler interval of
    synchronous pool lookups, ``[lookup_ms, lookups, longest_lookup_ms]``,
    and ``_ascend_pool_load`` one sample per step of synchronous pool
    loading on the worker, ``[load_ms, requests]``. The dict a consumer
    reads for either key holds ``count`` (intervals or steps), ``total_ms``,
    ``max_ms``, ``p90_ms`` of those durations and, for lookups, ``lookups``
    and ``lookup_max_ms``, for loads ``requests``.
    """

    def reset(self) -> None:
        self.data.clear()

    def is_empty(self) -> bool:
        # A batch summary without observations is empty.
        return not any(not isinstance(value, dict) or value.get("samples") for value in self.data.values())

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.data)
        for key in ASCEND_BATCH_STATS_KEYS:
            stats = data.pop(key, None)
            if stats and stats.get("samples"):
                data[key] = summarize_batch_stats(key, stats)
        return data

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if durations := other.data.get("load_get_duration_seconds"):
            self.data.setdefault("load_get_duration_seconds", []).extend(durations)
        if num_keys := other.data.get("load_get_keys"):
            self.data["load_get_keys"] = self.data.get("load_get_keys", 0) + num_keys
        if "delayed_release_requests" in other.data:
            self.data["delayed_release_requests"] = other.data["delayed_release_requests"]
            self.data["delayed_release_blocks"] = other.data["delayed_release_blocks"]
        for key in ASCEND_BATCH_STATS_KEYS:
            if key in other.data:
                self.data[key] = merge_batch_stats(key, self.data.get(key), other.data[key])
        return self

    def record_pool_lookup_interval(self, lookup_ms: float, lookups: int, longest_lookup_ms: float) -> None:
        """Record the synchronous pool lookups of one scheduler interval."""
        if lookups <= 0:
            return
        record_batch(
            POOL_LOOKUP_KEY,
            self.data.setdefault(POOL_LOOKUP_KEY, new_batch_stats(POOL_LOOKUP_KEY)),
            [lookup_ms, lookups, longest_lookup_ms],
        )

    def record_pool_load_step(self, load_ms: float, requests: int) -> None:
        """Record one step of synchronous pool loading on the worker."""
        if requests <= 0:
            return
        record_batch(
            POOL_LOAD_KEY, self.data.setdefault(POOL_LOAD_KEY, new_batch_stats(POOL_LOAD_KEY)), [load_ms, requests]
        )

    def reduce(self) -> dict[str, int | float]:
        reduced: dict[str, int | float] = {
            "ascend_store_delayed_release_requests": self.data.get("delayed_release_requests", 0),
            "ascend_store_delayed_release_blocks": self.data.get("delayed_release_blocks", 0),
        }
        if durations := self.data.get("load_get_duration_seconds"):
            reduced["ascend_store_load_get_count"] = len(durations)
            reduced["ascend_store_load_get_avg_ms"] = round(fmean(durations) * 1e3, 3)
            reduced["ascend_store_load_get_keys"] = self.data.get("load_get_keys", 0)
        if POOL_LOOKUP_KEY in self.data:
            lookup = summarize_batch_stats(POOL_LOOKUP_KEY, self.data[POOL_LOOKUP_KEY])
            reduced.update(
                ascend_store_pool_lookup_intervals=lookup["count"],
                ascend_store_pool_lookup_max_ms=lookup["max_ms"],
                ascend_store_pool_lookup_p90_ms=lookup["p90_ms"],
                ascend_store_pool_lookups=lookup["lookups"],
            )
        if POOL_LOAD_KEY in self.data:
            load = summarize_batch_stats(POOL_LOAD_KEY, self.data[POOL_LOAD_KEY])
            reduced.update(
                ascend_store_pool_load_steps=load["count"],
                ascend_store_pool_load_max_ms=load["max_ms"],
                ascend_store_pool_load_p90_ms=load["p90_ms"],
                ascend_store_pool_load_requests=load["requests"],
            )
        return reduced

    def record_operation(self, operation: str, duration_seconds: float, num_keys: int) -> None:
        if operation != "load_get":
            return
        self.data.setdefault("load_get_duration_seconds", []).append(duration_seconds)
        self.data["load_get_keys"] = self.data.get("load_get_keys", 0) + num_keys

    def set_delayed_release(self, num_requests: int, num_blocks: int) -> None:
        self.data["delayed_release_requests"] = num_requests
        self.data["delayed_release_blocks"] = num_blocks


class AscendStorePromMetrics(KVConnectorPromMetrics):
    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        self._delayed_release_requests = create_metric_per_engine(
            self._gauge_cls(
                name="vllm:ascend_store_delayed_release_requests",
                documentation=(
                    "Number of finished requests whose KV cache block release is "
                    "delayed by an asynchronous AscendStore save."
                ),
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._delayed_release_blocks = create_metric_per_engine(
            self._gauge_cls(
                name="vllm:ascend_store_delayed_release_blocks",
                documentation=(
                    "Number of KV cache block references retained for finished "
                    "requests while asynchronous AscendStore saves complete."
                ),
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._load_get_duration = create_metric_per_engine(
            self._histogram_cls(
                name="vllm:ascend_store_load_get_duration_seconds",
                documentation="Histogram of per-worker non-layerwise AscendStore Backend.get duration.",
                buckets=LOAD_GET_HISTOGRAM_BUCKETS,
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._load_get_keys = create_metric_per_engine(
            self._counter_cls(
                name="vllm:ascend_store_load_get_keys_total",
                documentation="Number of keys passed to completed AscendStore Backend.get calls.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        metric = self._load_get_duration.get(engine_idx)
        if metric is not None:
            for duration in transfer_stats_data.get("load_get_duration_seconds", ()):
                metric.observe(duration)
        metric = self._load_get_keys.get(engine_idx)
        if metric is not None:
            metric.inc(transfer_stats_data.get("load_get_keys", 0))
        metric = self._delayed_release_requests.get(engine_idx)
        if metric is not None:
            if "delayed_release_requests" in transfer_stats_data:
                metric.set(transfer_stats_data["delayed_release_requests"])
        metric = self._delayed_release_blocks.get(engine_idx)
        if metric is not None:
            if "delayed_release_blocks" in transfer_stats_data:
                metric.set(transfer_stats_data["delayed_release_blocks"])
