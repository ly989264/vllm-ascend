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

import ast
import inspect
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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


def _created_under(tree: ast.AST, attribute: str, guard: str) -> bool:
    """Whether every creation ``self.<attribute> = SomeStats()`` of ``tree``
    lies in the body of an ``if`` whose test names ``guard``."""
    created, guarded = set(), set()

    def creations(node: ast.AST):
        return {
            id(inner)
            for inner in ast.walk(node)
            if isinstance(inner, ast.Assign)
            and any(ast.unparse(target) == f"self.{attribute}" for target in inner.targets)
            and isinstance(inner.value, ast.Call)
        }

    created = creations(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and guard in ast.unparse(node.test):
            guarded |= creations(ast.Module(body=node.body, type_ignores=[]))
    return bool(created) and created == guarded


def _called_under(tree: ast.AST, method: str, guard: str) -> bool:
    """Whether every call ``self._pool_batch_stats.<method>()`` of ``tree``
    lies in the body of an ``if`` whose test names ``guard``."""
    guarded = set()

    def calls(node: ast.AST):
        return {
            id(inner)
            for inner in ast.walk(node)
            if isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == method
            and ast.unparse(inner.func.value) == "self._pool_batch_stats"
        }

    called = calls(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and guard in ast.unparse(node.test):
            guarded |= calls(ast.Module(body=node.body, type_ignores=[]))
    return bool(called) and called == guarded


def test_sync_pool_follows_load_async_in_both_store_connectors():
    """``AscendStoreConnector.__init__``: ``_sync_pool`` is false with
    ``kv_connector_extra_config.load_async=true``. The stat object is made
    unconditionally; it is armed under ``if self._sync_pool`` only, so with
    an asynchronous pool neither ``time_lookups()`` nor ``time_loads()`` is
    called and no pooled key is timed. The CANN variant reads the flag off
    its pool objects and guards the same way."""
    source = textwrap.dedent(inspect.getsource(StoreConnector.__init__))
    tree = ast.parse(source)
    assert 'self._sync_pool = not extra_config.get("load_async", False)' in source
    for method in ("time_lookups", "time_loads"):
        assert _called_under(tree, method, "_sync_pool")

    source = textwrap.dedent(inspect.getsource(CannStoreConnector.__init__))
    assert "self._sync_pool = not pool.load_async" in source
    for method in ("time_lookups", "time_loads"):
        assert _called_under(ast.parse(source), method, "_sync_pool")


def _async_store_connector(worker_role: bool):
    """The connector as ``__init__`` sets it up for ``load_async=true``, without
    the pool objects: no synchronous pool, so the stat object stays unarmed."""
    connector = StoreConnector.__new__(StoreConnector)
    connector.connector_worker = None
    connector._sync_pool = False
    connector._batch_stats_lock = threading.Lock()
    connector._lookup_interval = [0.0, 0, 0.0]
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
    is keyed by connector name and the ``_ascend_*`` keys stay under it
    (R-41). A consumer that reads the top-level keys, as the record plugin
    does, finds none of them."""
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
    recorders = {
        name
        for name, value in vars(batch).items()
        if name.startswith("record_") and inspect.isfunction(value) and value.__module__ == batch.__name__
    }
    assert recorders, "ascend_batch_stats defines no record_* function: the scan below would look for nothing"
    producers = sorted(
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if any(f"{name}(" in path.read_text("utf-8") for name in recorders) and path.name != "ascend_batch_stats.py"
    )
    assert producers == [
        "kv_p2p/mooncake/stats.py",
        "kv_pool/ascend_store/cann/metrics.py",
        "kv_pool/ascend_store/metrics.py",
    ]

    # A stat object that recorded nothing of the keys summarises without them.
    plain = MooncakeKVConnectorStats()
    plain.record_transfer(0.5, MIB)
    assert set(plain.to_dict()) == {"transfer_duration", "bytes_transferred", "num_failed_transfers"}
    assert plain.is_empty() is False
    assert "Num slow transfer batches" not in plain.reduce()
