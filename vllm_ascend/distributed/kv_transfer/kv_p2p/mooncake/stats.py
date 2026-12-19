# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Transfer statistics and Prometheus metrics for Mooncake.

Besides the connector's own per-transfer series, ``MooncakeKVConnectorStats``
carries a batch-level summary under ``_ascend_p2p_slow_batch`` (see
``ascend_batch_stats``): every transfer bucket of the pull worker with its
duration, size and outcome. A bucket that took longer than
``SLOW_BATCH_THRESHOLD_MS`` or failed is a slow batch. The dict a consumer
reads for the key describes the slow batches: ``count``, ``total_ms``,
``max_ms`` and ``p90_ms`` (also repeated as ``slow_*``), ``slow_bytes`` and
``slow_failed``; ``buckets`` and ``bucket_max_ms`` cover every bucket and
``threshold_ms`` is the slow threshold.
"""

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.v1.metrics.utils import create_metric_per_engine

from vllm_ascend.distributed.kv_transfer.ascend_batch_stats import (
    P2P_SLOW_BATCH_KEY,
    merge_batch_stats,
    new_batch_stats,
    record_batch,
    summarize_batch_stats,
)

_TRANSFER_KEYS = ("transfer_duration", "bytes_transferred", "num_failed_transfers")


@dataclass
class MooncakeKVConnectorStats(KVConnectorStats):
    """D2D transfer statistics collected by a Mooncake worker."""

    def __post_init__(self) -> None:
        # A payload may carry only the Ascend batch summary; the transfer
        # series then start empty instead of failing a later read. The
        # summary itself is created on first use, so the payload dict that
        # a logger hands in is not written to.
        for key in _TRANSFER_KEYS:
            self.data.setdefault(key, [])

    def reset(self) -> None:
        # Values must remain serializable because worker stats are aggregated
        # outside of the worker process.
        self.data: dict[str, Any] = {key: [] for key in _TRANSFER_KEYS}
        self.data[P2P_SLOW_BATCH_KEY] = new_batch_stats(P2P_SLOW_BATCH_KEY)

    def _slow_batches(self) -> dict[str, Any] | None:
        return self.data.get(P2P_SLOW_BATCH_KEY)

    def record_transfer(self, transfer_duration: float, bytes_transferred: int) -> None:
        """Record one completed D2D transfer.

        ``transfer_duration`` is expressed in seconds.
        """
        self.data["transfer_duration"].append(transfer_duration)
        self.data["bytes_transferred"].append(bytes_transferred)

    def record_failed_transfer(self) -> None:
        self.data["num_failed_transfers"].append(1)

    def record_bucket_transfer(self, elapsed_ms: float, bytes_transferred: int, failed: bool) -> None:
        """Record one transfer bucket of the pull worker for the slow batch summary."""
        # setdefault is atomic: worker threads may record at the same time.
        record_batch(
            P2P_SLOW_BATCH_KEY,
            self.data.setdefault(P2P_SLOW_BATCH_KEY, new_batch_stats(P2P_SLOW_BATCH_KEY)),
            [elapsed_ms, bytes_transferred, int(failed)],
        )

    def clone_and_reset(self) -> "MooncakeKVConnectorStats":
        previous = copy.copy(self)
        self.reset()
        return previous

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.data)
        slow = self._slow_batches()
        if slow and slow.get("samples"):
            data[P2P_SLOW_BATCH_KEY] = summarize_batch_stats(P2P_SLOW_BATCH_KEY, slow)
        else:
            data.pop(P2P_SLOW_BATCH_KEY, None)
        return data

    def is_empty(self) -> bool:
        return (
            self.num_successful_transfers == 0
            and not self.data["num_failed_transfers"]
            and not (self._slow_batches() or {}).get("samples")
        )

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if not other.is_empty():
            for key, values in other.data.items():
                if key == P2P_SLOW_BATCH_KEY:
                    self.data[key] = merge_batch_stats(P2P_SLOW_BATCH_KEY, self.data.get(key), values)
                else:
                    accumulator = self.data.setdefault(key, [])
                    assert isinstance(accumulator, list)
                    accumulator.extend(values)
        return self

    def reduce(self) -> dict[str, int | float]:
        reduced: dict[str, int | float] = {}
        summary = summarize_batch_stats(P2P_SLOW_BATCH_KEY, self._slow_batches())
        if summary["slow_count"]:
            reduced = {
                "Num slow transfer batches": summary["slow_count"],
                "Slow batch max (ms)": summary["slow_max_ms"],
                "Slow batch P90 (ms)": summary["slow_p90_ms"],
            }
        if self.num_successful_transfers == 0:
            reduced.update(
                {
                    "Num successful transfers": 0,
                    "Num failed transfers": len(self.data["num_failed_transfers"]),
                    "Avg xfer time (ms)": 0,
                    "P90 xfer time (ms)": 0,
                    "Avg MB per transfer": 0,
                    "Throughput (MB/s)": 0,
                }
            )
            return reduced

        durations = np.asarray(self.data["transfer_duration"])
        megabytes = np.asarray(self.data["bytes_transferred"]) / 2**20
        total_duration = durations.sum()
        throughput = megabytes.sum() / total_duration if total_duration > 0 else 0

        reduced.update(
            {
                "Num successful transfers": self.num_successful_transfers,
                "Num failed transfers": len(self.data["num_failed_transfers"]),
                "Avg xfer time (ms)": round(durations.mean() * 1e3, 3),
                "P90 xfer time (ms)": round(np.percentile(durations, 90).item() * 1e3, 3),
                "Avg MB per transfer": round(megabytes.mean(), 3),
                "Throughput (MB/s)": round(float(throughput), 3),
            }
        )
        return reduced

    @property
    def num_successful_transfers(self) -> int:
        return len(self.data["transfer_duration"])


class MooncakePromMetrics(KVConnectorPromMetrics):
    """Prometheus metrics for Mooncake D2D transfers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        super().__init__(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )

        transfer_duration = self._histogram_cls(
            name="vllm:mooncake_xfer_time_seconds",
            documentation=("Histogram of Mooncake KV cache D2D transfer duration."),
            buckets=[
                0.005,
                0.01,
                0.025,
                0.05,
                0.075,
                0.1,
                0.2,
                0.3,
                0.5,
                0.75,
                1.0,
                5.0,
            ],
            labelnames=labelnames,
        )
        self.transfer_duration = create_metric_per_engine(transfer_duration, self.per_engine_labelvalues)

        bytes_transferred = self._histogram_cls(
            name="vllm:mooncake_bytes_transferred",
            documentation=("Histogram of bytes transferred per Mooncake KV cache D2D transfer."),
            buckets=[2 ** (10 + index) for index in range(1, 25, 2)],
            labelnames=labelnames,
        )
        self.bytes_transferred = create_metric_per_engine(bytes_transferred, self.per_engine_labelvalues)

        failed_transfers = self._counter_cls(
            name="vllm:mooncake_num_failed_transfers",
            documentation="Number of failed Mooncake KV cache D2D transfers.",
            labelnames=labelnames,
        )
        self.failed_transfers = create_metric_per_engine(failed_transfers, self.per_engine_labelvalues)

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        for duration in transfer_stats_data["transfer_duration"]:
            self.transfer_duration[engine_idx].observe(duration)
        for num_bytes in transfer_stats_data["bytes_transferred"]:
            self.bytes_transferred[engine_idx].observe(num_bytes)
        for failure in transfer_stats_data["num_failed_transfers"]:
            self.failed_transfers[engine_idx].inc(failure)
