# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Transfer statistics and Prometheus metrics for Mooncake.

Besides the connector's own per-transfer series, ``MooncakeKVConnectorStats``
carries the slow batch summary of the pull worker's transfer buckets under
``_ascend_p2p_slow_batch`` (see ``ascend_batch_stats``).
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
    BATCH_STATS_LOCK,
    P2P_SLOW_BATCH_KEY,
    AscendBatchStats,
    batch_observed,
    reduce_series,
)

_TRANSFER_KEYS = ("transfer_duration", "bytes_transferred", "num_failed_transfers")


@dataclass
class MooncakeKVConnectorStats(AscendBatchStats, KVConnectorStats):
    """D2D transfer statistics collected by a Mooncake worker, with the slow batch summary."""

    def __post_init__(self) -> None:
        # A payload may carry only the Ascend batch summary: the transfer
        # series then start empty instead of failing a later read.
        for key in _TRANSFER_KEYS:
            self.data.setdefault(key, [])

    def reset(self) -> None:
        # Values must remain serializable because worker stats are aggregated
        # outside of the worker process.
        self.data: dict[str, Any] = {key: [] for key in _TRANSFER_KEYS}

    def record_transfer(self, transfer_duration: float, bytes_transferred: int) -> None:
        """Record one completed D2D transfer.

        ``transfer_duration`` is expressed in seconds.
        """
        self.data["transfer_duration"].append(transfer_duration)
        self.data["bytes_transferred"].append(bytes_transferred)

    def record_failed_transfer(self) -> None:
        self.data["num_failed_transfers"].append(1)

    def clone_and_reset(self) -> "MooncakeKVConnectorStats":
        with BATCH_STATS_LOCK:  # a worker thread may be recording a transfer bucket
            previous = copy.copy(self)
            self.reset()
        return previous

    def is_empty(self) -> bool:
        return (
            self.num_successful_transfers == 0
            and not self.data["num_failed_transfers"]
            and not batch_observed(P2P_SLOW_BATCH_KEY, self.data.get(P2P_SLOW_BATCH_KEY))
        )

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if not other.is_empty():
            for key, values in other.data.items():
                if key != P2P_SLOW_BATCH_KEY:
                    accumulator = self.data.setdefault(key, [])
                    assert isinstance(accumulator, list)
                    accumulator.extend(values)
            self.merge_ascend_batch_stats(other)
        return self

    def reduce(self) -> dict[str, int | float]:
        slow = reduce_series(self.data, P2P_SLOW_BATCH_KEY)
        if self.num_successful_transfers == 0:
            return {
                **slow,
                "Num successful transfers": 0,
                "Num failed transfers": len(self.data["num_failed_transfers"]),
                "Avg xfer time (ms)": 0,
                "P90 xfer time (ms)": 0,
                "Avg MB per transfer": 0,
                "Throughput (MB/s)": 0,
            }

        durations = np.asarray(self.data["transfer_duration"])
        megabytes = np.asarray(self.data["bytes_transferred"]) / 2**20
        total_duration = durations.sum()
        throughput = megabytes.sum() / total_duration if total_duration > 0 else 0

        return {
            **slow,
            "Num successful transfers": self.num_successful_transfers,
            "Num failed transfers": len(self.data["num_failed_transfers"]),
            "Avg xfer time (ms)": round(durations.mean() * 1e3, 3),
            "P90 xfer time (ms)": round(np.percentile(durations, 90).item() * 1e3, 3),
            "Avg MB per transfer": round(megabytes.mean(), 3),
            "Throughput (MB/s)": round(float(throughput), 3),
        }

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
