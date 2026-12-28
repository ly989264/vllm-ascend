# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Where the connector batch statistics (contract I2, section 3) do not appear,
pinned to the code that decides it (direction I, rows 13 to 17; the known
boundaries to register next to R-41):

* an AscendStore connector with ``load_async=true`` makes neither pooled
  key: the pool is not synchronous, so lookups and loads are not timed;
* the receiving thread vLLM-Ascend uses for the Mooncake pull family with
  sparse KV offload enabled rewrites the transfer bucket and records no slow
  batch; the HiSparse variant inherits the recording method;
* under ``MultiConnector`` the keys stay one level down, under the connector
  name: a consumer that reads the top-level ``_ascend_*`` keys sees none;
* the keys are produced by three stat modules only; a connector without them
  publishes none.
"""

import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorStats,
)

from tests.ut.distributed.kv_transfer.test_kv_connector_batch_stats import (
    LOAD,
    LOOKUP,
    MIB,
    SLOW,
    _lookup_stats,
    _mooncake_with_buckets,
)
from vllm_ascend.distributed.kv_transfer import ascend_batch_stats as batch
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparseMooncakePullConnector, _HiSparsePullThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa import worker as sfa_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import MooncakeSFACompatibleConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
    AscendStoreConnector as StoreConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cann.ascend_store_connector import (
    AscendStoreConnector as CannStoreConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cann.metrics import (
    AscendStoreKVConnectorStats as CannStoreStats,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import AscendStoreKVConnectorStats

PACKAGE = Path(__file__).resolve().parents[4] / "vllm_ascend" / "distributed" / "kv_transfer"


def _store_connector_over_pool(role, configured_load_async, pool):
    """``AscendStoreConnector.__init__`` over pool objects that report their own ``load_async``."""
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"
    config = MagicMock()
    config.kv_transfer_config.kv_connector_extra_config = {"load_async": configured_load_async}
    config.parallel_config.rank = 0
    cache = SimpleNamespace(kv_cache_groups=[])
    with (
        patch(f"{module}.create_kv_pool_scheduler", return_value=pool),
        patch(f"{module}.create_kv_pool_worker", return_value=pool),
        patch(f"{module}.LookupKeyServer"),
    ):
        return StoreConnector(config, role, cache)


@pytest.mark.parametrize("configured, effective", [(False, True), (True, False), (False, False), (True, True)])
def test_sync_pool_follows_the_effective_load_async_of_the_pool(configured, effective):
    """F-32: the pool lookups and loads are timed when the pool is synchronous,
    which its scheduler and worker objects decide: SWA bounded replay makes
    them load asynchronously whatever ``load_async`` the configuration names.
    An asynchronous pool reports no pooled key, also when the configuration
    says ``load_async=false``."""
    armed = not effective
    pool = SimpleNamespace(load_async=effective, enable_lookup=True, start_load_kv=MagicMock(), get_stats=lambda: None)
    scheduler = _store_connector_over_pool(KVConnectorRole.SCHEDULER, configured, pool)
    pool.get_num_new_matched_tokens = lambda request, computed: (7, True)
    assert scheduler.get_num_new_matched_tokens("req", 0) == (7, True)
    assert (scheduler.get_kv_connector_stats() is not None) is armed

    worker = _store_connector_over_pool(KVConnectorRole.WORKER, configured, pool)
    worker._get_connector_metadata = lambda: SimpleNamespace(
        requests=[
            SimpleNamespace(
                req_id="a", load_spec=SimpleNamespace(can_load=True, vllm_cached_tokens=0, kvpool_cached_tokens=0)
            )
        ]
    )
    worker.start_load_kv(None)
    pool.start_load_kv.assert_called_once()
    assert (worker.get_kv_connector_stats() is not None) is armed

    # A pool object without the attribute (the layerwise worker) follows the configuration.
    bare = _store_connector_over_pool(
        KVConnectorRole.WORKER, False, SimpleNamespace(start_load_kv=MagicMock(), get_stats=lambda: None)
    )
    bare._get_connector_metadata = worker._get_connector_metadata
    bare.start_load_kv(None)
    assert bare.get_kv_connector_stats() is not None

    # The CANN variant reads the flag off its pool objects as well.
    assert "if not pool.load_async:" in inspect.getsource(CannStoreConnector.__init__)


def _async_store_connector(worker_role: bool):
    """The connector as ``__init__`` sets it up for an asynchronous pool, without
    the pool objects: no synchronous pool, so the stat object stays unarmed."""
    connector = StoreConnector.__new__(StoreConnector)
    connector.connector_worker = None
    connector._pool_batch_stats = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    return connector


def test_store_with_load_async_records_neither_pooled_key():
    """The scheduler side still looks up and the worker side still loads; the
    connector reports nothing for either, and the payload of such a connector
    carries no ``_ascend_`` key."""
    scheduler = _async_store_connector(worker_role=False)
    scheduler.connector_scheduler = SimpleNamespace(get_num_new_matched_tokens=lambda request, computed: (7, True))
    assert scheduler.get_num_new_matched_tokens("req", 0) == (7, True)

    worker = _async_store_connector(worker_role=True)
    loaded = []
    worker.connector_worker = SimpleNamespace(start_load_kv=loaded.append, get_stats=lambda: None)
    worker._get_connector_metadata = lambda: SimpleNamespace(
        requests=[
            SimpleNamespace(
                req_id="a",
                load_spec=SimpleNamespace(can_load=True, vllm_cached_tokens=0, kvpool_cached_tokens=0),
            )
        ]
    )
    worker.start_load_kv(None)

    assert len(loaded) == 1  # the worker was asked to load
    for connector in (scheduler, worker):
        assert connector.get_kv_connector_stats() is None
    assert AscendStoreKVConnectorStats().to_dict() == {} and CannStoreStats().to_dict() == {}
    # A consumer asking for the key of such a connector reads zeros, not an error.
    assert batch.summarize_batch_stats(LOOKUP, None)["count"] == 0


def test_sparse_offload_receiving_thread_records_no_slow_batches():
    """``MooncakeSFACompatibleConnector`` hands out the SFA worker and its
    receiving thread when sparse KV offload is enabled; that thread
    rewrites ``_execute_tp_transfer_bucket`` whole and never records a
    bucket. The HiSparse thread keeps the method of the base."""
    create_worker = inspect.getsource(MooncakeSFACompatibleConnector._create_worker)
    assert "if self._uses_sparse_offload(vllm_config):" in create_worker
    assert "return MooncakeSFAConnectorWorker(" in create_worker

    base = inspect.getsource(pull_worker.MooncakePullRecvingThread._execute_tp_transfer_bucket)
    sfa = inspect.getsource(sfa_worker.MooncakeSFAPullRecvingThread._execute_tp_transfer_bucket)
    assert "record_bucket_transfer(" in base or "bucket_stats" in base
    assert "record_bucket_transfer(" not in sfa and "bucket_stats" not in sfa
    assert "_execute_tp_transfer_bucket" in sfa_worker.MooncakeSFAPullRecvingThread.__dict__
    assert "_execute_tp_transfer_bucket" not in _HiSparsePullThread.__dict__


def test_sfa_transfer_bucket_leaves_the_thread_bucket_stats_empty():
    """One bucket through the SFA thread: the transfer runs and succeeds, and
    the thread's bucket statistics stay empty, so the worker reports none."""
    thread = sfa_worker.MooncakeSFAPullRecvingThread.__new__(sfa_worker.MooncakeSFAPullRecvingThread)
    thread.kv_cache_specs = {0: object()}
    thread._transfer_targets = []
    thread.tp_rank = 0
    thread.local_metadata = SimpleNamespace(local_ip="10.0.0.1")
    thread.bucket_stats = MooncakeKVConnectorStats()
    thread._append_sfa_spec_transfer_addresses = lambda **kwargs: kwargs["src_list"].append(1)
    thread._append_additional_reads = lambda *args: None
    thread._read_transfer_bucket = lambda *args: 0
    remote_metadata = SimpleNamespace(
        layer_dcp_sizes={0: 1},
        metadata_by_pcp_rank={
            0: SimpleNamespace(metadata_by_tp_rank={0: SimpleNamespace(local_ip="10.0.0.2", te_rpc_port=1)})
        },
    )
    entries = {0: {(0, 0): [("req-0", [1], [1])]}}

    thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote_metadata, entries)

    assert thread.bucket_stats.is_empty() is True
    assert SLOW not in thread.bucket_stats.to_dict()


def test_multi_connector_keeps_the_ascend_keys_one_level_down():
    """``AscendMultiConnector.get_kv_connector_stats`` renames the HiSparse
    child to ``MooncakeConnectorV2`` and changes nothing else: the payload
    is keyed by connector class name and the ``_ascend_*`` keys stay one
    level down, under it (R-41). Since stage three, batch one (Caching
    merge commit ``1f4219608``), the record plugin reads one level down as
    well and uses the connector class name as its ``connector`` label."""
    multi = MultiKVConnectorStats()
    multi[_HiSparseMooncakePullConnector.__name__] = _mooncake_with_buckets()
    multi["AscendStoreConnector"] = _lookup_stats()
    connector = AscendMultiConnector.__new__(AscendMultiConnector)

    with patch.object(MultiConnector, "get_kv_connector_stats", return_value=multi):
        stats = AscendMultiConnector.get_kv_connector_stats(connector)

    payload = stats.to_dict()
    assert set(payload) == {MooncakeConnectorV2.__name__, "AscendStoreConnector"}
    assert not any(key.startswith(batch.ASCEND_KEY_PREFIX) for key in payload)
    assert payload[MooncakeConnectorV2.__name__][SLOW]["count"] == 2
    assert payload["AscendStoreConnector"][LOOKUP]["count"] == 2
    assert payload["AscendStoreConnector"][LOAD]["requests"] == 4


def test_the_keys_are_produced_by_three_stat_modules_only():
    """Every connector whose stats are not made by these three modules
    publishes no ``_ascend_`` key: the push family, the layerwise, hybrid and
    D2RH connectors, the offload connectors."""

    def users(symbol):
        return sorted(
            path.relative_to(PACKAGE).as_posix()
            for path in PACKAGE.rglob("*.py")
            if path.name != "ascend_batch_stats.py" and symbol in path.read_text("utf-8")
        )

    # The stat classes that carry the keys, the one place a bucket is recorded, the connectors that time a pool.
    # cann/metrics.py re-exports AscendStoreKVConnectorStats from ascend_store/metrics.py.
    assert CannStoreStats is AscendStoreKVConnectorStats
    assert users("AscendBatchStats") == [
        "kv_p2p/mooncake/stats.py",
        "kv_pool/ascend_store/metrics.py",
    ]
    assert users("record_bucket_transfer") == [
        "kv_p2p/cann_mooncake_layerwise_connector.py",
        "kv_p2p/mooncake/pull_worker.py",
        "kv_p2p/mooncake/push_worker.py",
        "kv_p2p/mooncake_hybrid_connector.py",
        "kv_p2p/mooncake_layerwise_connector.py",
    ]
    assert users("SyncPoolBatchStats") == [
        "kv_pool/ascend_store/ascend_store_connector.py",
        "kv_pool/ascend_store/cann/ascend_store_connector.py",
    ]

    # A stat object that recorded nothing of the keys summarises without them.
    plain = MooncakeKVConnectorStats()
    plain.record_transfer(0.5, MIB)
    assert set(plain.to_dict()) == {"transfer_duration", "bytes_transferred", "num_failed_transfers"}
    assert plain.is_empty() is False
    assert "Num slow transfer batches" not in plain.reduce()
