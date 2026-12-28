# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Permanent adversarial regression tests for Issue #99 fixes in KV transfer batch statistics.

Covers:
- P1-3 / REPRO-3d / REPRO 8A: merging summarized ``AscendBatchStats`` across steps preserves true
  nearest-rank ``p90_ms`` / ``slow_p90_ms`` instead of collapsing to ``max_ms``; ``MooncakePullRecvingThread``
  gates ``bucket_stats`` by TP/PP rank 0 to prevent ``TP x PP`` overcounting.
- P0-9: production KV connectors (``MooncakeHybridConnector``, ``MooncakePushConnectorWorker``,
  ``MooncakeLayerwiseConnector``, ``CANN MooncakeLayerwiseConnector``, async ``KVPoolWorker``,
  and ``LayerwiseKVPoolWorker``) emit ``AscendBatchStats`` with rank gating and exception isolation.
"""

from __future__ import annotations

import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vllm_ascend.distributed.kv_transfer import ascend_batch_stats as batch
from vllm_ascend.distributed.kv_transfer.kv_p2p import (
    cann_mooncake_layerwise_connector as cann_lw,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p import (
    mooncake_hybrid_connector as hybrid,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p import (
    mooncake_layerwise_connector as lw,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker, push_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import AscendStoreKVConnectorStats
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

MIB = 1024 * 1024


# ---- P1-3 / REPRO 8A / REPRO-3d: Cross-summary P90 merge & pull_worker rank gating ----------------------


def test_repro_8a_merged_summaries_preserve_true_p90_not_max_ms():
    """REPRO 8A / REPRO-3d: Merging 9 summaries of 10 ms + 1 summary of 500 ms must report
    ``p90_ms == 10.0`` (NOT ``500.0 == max_ms``!)."""
    # Pool load key: 9 steps of 10 ms + 1 outlier step of 500 ms.
    merged_pool = None
    for duration_ms in [10.0] * 9 + [500.0]:
        step = AscendStoreKVConnectorStats()
        step.record_pool_load_step(duration_ms, 1)
        rebuilt = AscendStoreKVConnectorStats(data=step.to_dict())
        merged_pool = rebuilt if merged_pool is None else merged_pool.aggregate(rebuilt)

    pool_summary = merged_pool.to_dict()[batch.POOL_LOAD_KEY]
    assert pool_summary["count"] == 10
    assert pool_summary["max_ms"] == 500.0
    assert pool_summary["p90_ms"] == 10.0  # True P90, NOT collapsed to 500.0!

    # P2P slow batch key: 9 slow buckets of 150 ms + 1 spike of 500 ms.
    merged_p2p = None
    for duration_ms in [150.0] * 9 + [500.0]:
        step = MooncakeKVConnectorStats()
        step.record_bucket_transfer(duration_ms, MIB, failed=False)
        rebuilt = MooncakeKVConnectorStats(data=step.to_dict())
        merged_p2p = rebuilt if merged_p2p is None else merged_p2p.aggregate(rebuilt)

    p2p_summary = merged_p2p.to_dict()[batch.P2P_SLOW_BATCH_KEY]
    assert p2p_summary["buckets"] == 10 and p2p_summary["count"] == 10
    assert p2p_summary["max_ms"] == 500.0
    assert p2p_summary["p90_ms"] == 150.0
    assert p2p_summary["slow_p90_ms"] == 150.0  # True slow P90, NOT collapsed to 500.0!


@pytest.mark.parametrize(
    ("tp_rank", "pp_rank", "expected_armed"),
    [
        (0, 0, True),
        (1, 0, False),
        (0, 1, False),
        (2, 1, False),
    ],
)
def test_p1_3_pull_worker_rank_gating_prevents_tp_pp_overcounting(tp_rank, pp_rank, expected_armed):
    """P1-3: Only TP rank 0 of PP rank 0 arms ``MooncakePullRecvingThread.bucket_stats``."""
    vllm_config = MagicMock()
    vllm_config.kv_transfer_config.get_from_extra_config.return_value = "batch"
    vllm_config.model_config.is_deepseek_mla = False
    vllm_config.model_config.hf_text_config.num_key_value_heads = 8
    vllm_config.speculative_config = None
    kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    local_meta = SimpleNamespace(
        block_size=16,
        layer_names=[],
        layer_block_sizes=[],
        group_indices=[],
        kv_caches_base_addr=[],
        block_strides=[],
        block_lens=[],
        block_shapes=[],
        block_size_scales=[],
        local_ip="10.0.0.1",
    )

    with (
        patch.object(pull_worker, "is_pool_load_stats_rank", return_value=(tp_rank == 0 and pp_rank == 0)),
        patch.object(pull_worker, "ThreadPoolExecutor", return_value=MagicMock()),
        patch.object(pull_worker.MooncakeBaseConnectorWorker, "_get_transfer_max_workers", return_value=1),
    ):
        thread = pull_worker.MooncakePullRecvingThread(
            engine=MagicMock(),
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            kv_cache_specs=[],
            layer_name_to_group_index={},
            layer_name_to_spec_index={},
            local_metadata=local_meta,
            tp_rank=tp_rank,
            tp_size=4,
            pp_rank=pp_rank,
            pp_size=2,
            dp_rank=0,
            dp_size=1,
            pcp_rank=0,
            pcp_size=1,
            dcp_rank=0,
            dcp_size=1,
            device="npu:0",
            ready_event=threading.Event(),
        )

    assert (thread.bucket_stats is not None) is expected_armed


# ---- P0-9: Production KV connector instrumentation (Hybrid, Push, Layerwise, AscendStore) ---------------


def test_p0_9_mooncake_hybrid_connector_records_bucket_stats_and_exposes_stats():
    """P0-9: ``MooncakeHybridConnector`` records P2P buckets on rank 0, exposes ``get_kv_connector_stats``
    and ``build_kv_connector_stats``, and isolates stats failures from KV transfer."""
    thread = hybrid.KVCacheRecvingThread.__new__(hybrid.KVCacheRecvingThread)
    thread.engine = MagicMock()
    thread.engine.batch_transfer_sync_read.return_value = 0
    thread.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_fault_tolerance=False))
    thread.kv_caches_base_addr = {"local": {5000: [1024]}, "remote": {6000: [2048]}}
    thread.block_len_per_addr = [4096]
    thread.block_stride_per_addr = [4096]
    thread.addr_group_idx = [[0]]
    thread.hma_group_size = 1
    thread.kv_cache_specs = [object()]
    thread.local_engine_id = "local"
    thread.local_handshake_port = 5000
    thread.tp_rank = 0
    thread._prefill_pp_size = 1
    thread.pp_layer_indices = {0: (0, 1)}
    thread.remote_te_host = {"remote": {6000: "10.0.0.2"}}
    thread.remote_te_port = {"remote": {6000: 15000}}
    thread.remote_metadata_lock = threading.Lock()
    thread.bucket_stats = MooncakeKVConnectorStats()

    req_meta = {
        "remote_request_id": "req-1",
        "remote_block_ids": [[0, 1]],
        "local_block_ids": [[0, 1]],
        "remote_engine_id": "remote",
        "remote_host": "10.0.0.2",
        "remote_handshake_port": 6000,
        "offset": 0,
    }
    with (
        patch("time.perf_counter", side_effect=[1.0, 1.0, 1.25, 1.25]),
        patch.object(hybrid, "get_ip", return_value="10.0.0.1"),
    ):
        thread._transfer_kv_cache_all_groups(req_meta)

    worker = hybrid.MooncakeConnectorWorker.__new__(hybrid.MooncakeConnectorWorker)
    worker.kv_recv_thread = thread
    connector = hybrid.MooncakeConnector.__new__(hybrid.MooncakeConnector)
    connector.connector_worker = worker

    stats = connector.get_kv_connector_stats()
    assert stats is not None
    summary = stats.to_dict()[batch.P2P_SLOW_BATCH_KEY]
    assert summary["buckets"] == 1 and summary["count"] == 1
    assert summary["max_ms"] == pytest.approx(250.0, abs=1.0)
    assert summary["slow_bytes"] == 8192
    assert isinstance(hybrid.MooncakeConnector.build_kv_connector_stats(stats.to_dict()), MooncakeKVConnectorStats)
    assert connector.get_kv_connector_stats() is None  # drained

    # Exception isolation: a broken bucket_stats never breaks KV transfer.
    broken = MagicMock()
    broken.record_bucket_transfer.side_effect = RuntimeError("stats boom")
    thread.bucket_stats = broken
    with patch.object(hybrid, "get_ip", return_value="10.0.0.1"):
        thread._transfer_kv_cache_all_groups(req_meta)


def test_p0_9_mooncake_push_worker_records_bucket_stats_with_rank_gating():
    """P0-9: ``MooncakePushConnectorWorker._execute_layer_transfer`` records P2P write buckets on TP/PP rank 0."""
    worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
    worker._layer_indices = {"layer0": 0}
    worker.kv_cache_specs = [object()]
    worker.layer_name_to_spec_index = {"layer0": 0}
    worker._supports_write_arrays = False
    worker.engine = MagicMock()
    worker.xfer_stats = MooncakeKVConnectorStats()
    worker._record_bucket_stats = True
    worker._build_attention_transfer_arrays = MagicMock(
        return_value=(
            np.array([100], dtype=np.uint64),
            np.array([200], dtype=np.uint64),
            np.array([4096], dtype=np.uint64),
        )
    )
    remote_worker = SimpleNamespace(local_ip="10.0.0.2", te_rpc_port=15001)
    remote_pp = SimpleNamespace(
        layer_name_to_index={"layer0": 0},
        metadata_by_pcp_rank={0: SimpleNamespace(metadata_by_tp_rank={0: remote_worker})},
    )
    batch_item = SimpleNamespace(
        layer_name="layer0",
        remote_rank=(0, 0, 0),
        remote_metadata=SimpleNamespace(metadata_by_pp_rank={0: remote_pp}),
        event=MagicMock(),
    )

    with (
        patch.object(push_worker, "batch_transfer_sync_write", return_value=0),
        patch("time.perf_counter", side_effect=[2.0, 2.2]),
    ):
        assert worker._execute_layer_transfer(batch_item) is None

    summary = worker.get_kv_connector_stats().to_dict()[batch.P2P_SLOW_BATCH_KEY]
    assert summary["buckets"] == 1 and summary["count"] == 1
    assert summary["max_ms"] == pytest.approx(200.0, abs=1.0)
    assert summary["slow_bytes"] == 4096

    # Non-zero rank (_record_bucket_stats=False) records nothing.
    worker._record_bucket_stats = False
    with patch.object(push_worker, "batch_transfer_sync_write", return_value=0):
        assert worker._execute_layer_transfer(batch_item) is None
    assert worker.get_kv_connector_stats() is None


def test_p0_9_mooncake_layerwise_and_cann_layerwise_record_bucket_stats():
    """P0-9: Both ``MooncakeLayerwiseConnector`` and CANN ``MooncakeLayerwiseConnector`` record
    layerwise write buckets and expose ``get_kv_connector_stats`` / ``build_kv_connector_stats``."""
    # 1. MooncakeLayerwiseConnector
    t1 = lw.KVCacheSendingLayerThread.__new__(lw.KVCacheSendingLayerThread)
    t1.engine = MagicMock()
    t1.engine.batch_transfer_sync_write.return_value = 0
    t1.pd_head_ratio = 1
    t1.failed_reqs = set()
    t1.layer_metadata = {"layer0": SimpleNamespace(tensor_group_idx=[0])}
    t1.bucket_stats = MooncakeKVConnectorStats()
    t1.get_transfer_meta = MagicMock(return_value=([100], [200], [8192]))
    send_task1 = SimpleNamespace(
        layer_idx=0,
        layer_name="layer0",
        layer_names=["layer0"],
        send_request={"req-1": SimpleNamespace(remote_host="10.0.0.2", remote_te_rpc_port=15000)},
        k_quant_cache=None,
        k_cache=None,
        v_cache=None,
        wait_event=MagicMock(),
    )
    with patch("time.perf_counter", side_effect=[1.0, 1.15]):
        assert t1._transfer_kv_cache(send_task1) is None

    w1 = lw.MooncakeLayerwiseConnectorWorker.__new__(lw.MooncakeLayerwiseConnectorWorker)
    w1.kv_send_layer_thread = t1
    c1 = lw.MooncakeLayerwiseConnector.__new__(lw.MooncakeLayerwiseConnector)
    c1.connector_worker = w1
    s1 = c1.get_kv_connector_stats()
    assert s1 is not None
    assert s1.to_dict()[batch.P2P_SLOW_BATCH_KEY]["count"] == 1
    assert s1.to_dict()[batch.P2P_SLOW_BATCH_KEY]["max_ms"] == pytest.approx(150.0, abs=1.0)
    assert isinstance(lw.MooncakeLayerwiseConnector.build_kv_connector_stats(s1.to_dict()), MooncakeKVConnectorStats)

    # 2. CANN MooncakeLayerwiseConnector
    t2 = cann_lw.KVCacheSendingLayerThread.__new__(cann_lw.KVCacheSendingLayerThread)
    t2.engine = MagicMock()
    t2.engine.batch_transfer_sync_write.return_value = -1  # failure also recorded as slow_failed=1
    t2.pd_head_ratio = 1
    t2.total_layers = 2
    t2.failed_reqs = set()
    t2.layer_metadata = {"layer0": SimpleNamespace(tensor_group_idx=[0])}
    t2._prepare_kv_cache = MagicMock()
    t2.bucket_stats = MooncakeKVConnectorStats()
    t2._discard_older_request_generations = MagicMock()
    t2._request_key = lambda req_id, req_meta: (req_id, 0)
    t2.get_transfer_meta = MagicMock(return_value=([100], [200], [16384]))
    send_task2 = SimpleNamespace(
        layer_idx=0,
        layer_name="layer0",
        send_request={"req-2": SimpleNamespace(remote_host="10.0.0.3", remote_te_rpc_port=15001, request_generation=0)},
        k_cache=None,
        v_cache=None,
        k_quant_cache=None,
        wait_event=MagicMock(),
    )
    with patch("time.perf_counter", side_effect=[3.0, 3.02]):
        t2._transfer_kv_cache(send_task2)

    w2 = cann_lw.MooncakeLayerwiseConnectorWorker.__new__(cann_lw.MooncakeLayerwiseConnectorWorker)
    w2.kv_send_layer_thread = t2
    c2 = cann_lw.MooncakeLayerwiseConnector.__new__(cann_lw.MooncakeLayerwiseConnector)
    c2.connector_worker = w2
    s2 = c2.get_kv_connector_stats()
    assert s2 is not None
    summary2 = s2.to_dict()[batch.P2P_SLOW_BATCH_KEY]
    assert summary2["count"] == 1 and summary2["slow_failed"] == 1 and summary2["slow_bytes"] == 16384
    assert isinstance(
        cann_lw.MooncakeLayerwiseConnector.build_kv_connector_stats(s2.to_dict()), MooncakeKVConnectorStats
    )


def test_p0_9_ascend_store_async_and_layerwise_pool_workers_record_pool_load_stats():
    """P0-9: Async ``KVPoolWorker`` and ``LayerwiseKVPoolWorker`` both populate ``_ascend_pool_load``
    on TP/PP rank 0 and stay silent on non-zero ranks."""
    # 1. Async KVPoolWorker via _record_kv_connector_operation("load_get", ...)
    async_worker = KVPoolWorker.__new__(KVPoolWorker)
    async_worker._kv_stats = AscendStoreKVConnectorStats()
    async_worker._kv_stats_lock = threading.Lock()
    async_worker.load_async = True
    async_worker._record_pool_load_batch_stats = True

    async_worker._record_kv_connector_operation("load_get", 0.045, 8)
    async_stats = async_worker.get_stats()
    assert async_stats is not None
    load_summary = async_stats.to_dict()[batch.POOL_LOAD_KEY]
    assert load_summary["count"] == 1 and load_summary["requests"] == 1
    assert load_summary["max_ms"] == pytest.approx(45.0, abs=0.5)

    # Non-zero rank records operation metric only, NOT _ascend_pool_load.
    async_worker._record_pool_load_batch_stats = False
    async_worker._record_kv_connector_operation("load_get", 0.050, 8)
    non_zero_stats = async_worker.get_stats()
    assert non_zero_stats is not None
    assert batch.POOL_LOAD_KEY not in non_zero_stats.to_dict()

    # 2. LayerwiseKVPoolWorker accumulates layer load waits and flushes at get_finished.
    lw_worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    lw_worker._kv_stats = AscendStoreKVConnectorStats()
    lw_worker._kv_stats_lock = threading.Lock()
    lw_worker._record_pool_load_batch_stats = True
    lw_worker._step_layerwise_load_ms = 32.5
    lw_worker._step_layerwise_load_reqs = 2
    lw_worker._flush_layerwise_load_batch_stats()

    lw_stats = lw_worker.get_stats()
    assert lw_stats is not None
    lw_summary = lw_stats.to_dict()[batch.POOL_LOAD_KEY]
    assert lw_summary["count"] == 1 and lw_summary["requests"] == 2
    assert lw_summary["max_ms"] == pytest.approx(32.5, abs=0.1)
    assert lw_worker._step_layerwise_load_reqs == 0 and lw_worker._step_layerwise_load_ms == 0.0
    # Prevent unused import warning for queue in test module.
    assert queue.Queue is not None
