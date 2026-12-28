# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Batch statistics that the Ascend KV connectors carry under ``_ascend_`` keys (contract I2, section 3).

The stat classes, the connector hooks and the upstream logger path are the
real code. The Prometheus metric classes are the light fakes the sibling
``ascend_store/test_metrics.py`` uses, so no series is registered.
"""

import logging
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from prometheus_client import Counter, Gauge, Histogram
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorLogging
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorStats

from tests.ut.distributed.ascend_store.test_metrics import _Metric
from vllm_ascend.distributed.kv_transfer import ascend_batch_stats as batch
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import (
    MooncakeKVConnectorStats,
    MooncakePromMetrics,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import (
    AscendStoreKVConnectorStats,
    AscendStorePromMetrics,
)

SLOW = batch.P2P_SLOW_BATCH_KEY
LOOKUP = batch.POOL_LOOKUP_KEY
LOAD = batch.POOL_LOAD_KEY
MIB = 1 << 20


def _mooncake_with_buckets():
    stats = MooncakeKVConnectorStats()
    stats.record_bucket_transfer(20.0, 1 * MIB, failed=False)
    stats.record_bucket_transfer(150.0, 4 * MIB, failed=False)
    stats.record_bucket_transfer(90.0, 2 * MIB, failed=False)
    stats.record_bucket_transfer(300.0, 8 * MIB, failed=True)
    return stats


def _lookup_stats():
    stats = AscendStoreKVConnectorStats()
    stats.record_pool_lookup_interval(30.0, 2, 20.0)
    stats.record_pool_lookup_interval(5.0, 1, 5.0)
    stats.record_pool_load_step(400.0, 3)
    stats.record_pool_load_step(100.0, 1)
    return stats


def _metric_types():
    return {Gauge: _Metric, Counter: _Metric, Histogram: _Metric}


@pytest.fixture(autouse=True)
def _connector_names():
    # The default loggers resolve the stat class through the connector factory.
    for name, module, class_name in (
        ("MooncakeConnectorV2", "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector", "MooncakeConnectorV2"),
        (
            "AscendStoreConnector",
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
            "AscendStoreConnector",
        ),
    ):
        KVConnectorFactory._registry.pop(name, None)
        KVConnectorFactory.register_connector(name, module, class_name)


def test_sample_cap_cuts_the_sample_list_but_no_count_or_sum():
    count = 3 * batch.MAX_SAMPLES
    stats = MooncakeKVConnectorStats()
    for index in range(count):
        stats.record_bucket_transfer(150.0 + index / 1000, MIB + index, failed=index % 3 == 0)
    summary = stats.to_dict()[SLOW]

    # The raw stat keeps the newest samples; its figures and the payload cover every observation.
    samples = stats.data[SLOW]["samples"]
    assert len(samples) == batch.MAX_SAMPLES and "samples" not in summary
    assert samples[0] == [150.0 + (count - batch.MAX_SAMPLES) / 1000, MIB + count - batch.MAX_SAMPLES, 0]
    assert summary["buckets"] == count and summary["count"] == count
    assert summary["total_ms"] == pytest.approx(sum(150.0 + index / 1000 for index in range(count)), abs=0.01)
    assert summary["slow_bytes"] == count * MIB + sum(range(count))
    assert summary["slow_failed"] == len(range(0, count, 3))
    assert summary["bucket_max_ms"] == pytest.approx(150.0 + (count - 1) / 1000)
    assert stats.reduce()["Num slow transfer batches"] == count

    pool = AscendStoreKVConnectorStats()
    for index in range(count):
        pool.record_pool_lookup_interval(2.0 + index / 1000, 1 + index % 4, 1.0 + index / 2000)
        pool.record_pool_load_step(4.0 + index / 1000, 1 + index % 2)
    lookup, load = pool.to_dict()[LOOKUP], pool.to_dict()[LOAD]

    assert len(pool.data[LOOKUP]["samples"]) == batch.MAX_SAMPLES == len(pool.data[LOAD]["samples"])
    assert lookup["count"] == count
    assert lookup["lookups"] == sum(1 + index % 4 for index in range(count))
    assert lookup["total_ms"] == pytest.approx(sum(2.0 + index / 1000 for index in range(count)), abs=0.01)
    assert lookup["lookup_max_ms"] == round(1.0 + (count - 1) / 2000, 3)  # rounded like every duration
    assert load["count"] == count
    assert load["requests"] == sum(1 + index % 2 for index in range(count))
    assert load["max_ms"] == pytest.approx(4.0 + (count - 1) / 1000)


def test_totals_add_up_across_merges_and_logger_intervals():
    def worker(samples):
        stats = MooncakeKVConnectorStats()
        for index in range(samples):
            stats.record_bucket_transfer(150.0, MIB, failed=False)
        return stats

    stats = worker(300).aggregate(worker(300))
    assert stats.to_dict()[SLOW]["count"] == 600 and len(stats.data[SLOW]["samples"]) == batch.MAX_SAMPLES
    assert stats.to_dict()[SLOW]["total_ms"] == pytest.approx(600 * 150.0)

    # The default logger rebuilds stats from summarized payloads, whose numbers are the totals.
    payload = worker(300).to_dict()
    kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_both")
    logging_stats = KVConnectorLogging(kv_transfer_config)
    logging_stats.observe(payload)
    logging_stats.observe(payload)
    assert logging_stats.transfer_stats_accumulator.reduce()["Num slow transfer batches"] == 600


def test_slow_batch_max_stays_the_maximum_when_payloads_merge():
    def payload(elapsed_ms):
        stats = MooncakeKVConnectorStats()
        stats.record_bucket_transfer(elapsed_ms, MIB, failed=False)
        return stats.to_dict()

    # The default logger rebuilds the stat class from each summarized payload.
    merged = MooncakeConnectorV2.build_kv_connector_stats(payload(150.0))
    merged.aggregate(MooncakeConnectorV2.build_kv_connector_stats(payload(250.0)))

    summary = merged.to_dict()[SLOW]
    assert summary["count"] == 2 and summary["total_ms"] == 400.0
    assert summary["max_ms"] == 250.0
    assert merged.reduce()["Slow batch max (ms)"] == 250.0


def test_slow_batch_summary_counts_max_and_percentile():
    payload = _mooncake_with_buckets().to_dict()

    assert set(payload) == {"transfer_duration", "bytes_transferred", "num_failed_transfers", SLOW}
    summary = payload[SLOW]
    assert summary["buckets"] == 4 and summary["bucket_max_ms"] == 300.0
    assert summary["threshold_ms"] == 100.0
    assert summary["count"] == 2 and summary["total_ms"] == 450.0
    assert summary["max_ms"] == 300.0 and summary["slow_p90_ms"] == 300.0
    assert summary["slow_bytes"] == 12 * MIB
    assert summary["slow_failed"] == 1
    # The raw observations stay in the process that recorded them (see the next test).
    assert "samples" not in summary
    assert _mooncake_with_buckets().data[SLOW]["samples"] == [
        [20.0, MIB, 0],
        [150.0, 4 * MIB, 0],
        [90.0, 2 * MIB, 0],
        [300.0, 8 * MIB, 1],
    ]


def test_payload_carries_figures_without_samples_and_summaries_merge_by_them():
    """The scheduler sends ``to_dict()`` with every step: it carries the figures
    of every observation and compact merge histograms without raw samples. The
    logger process merges such summaries additively so ``p90_ms`` reflects the
    combined distribution instead of collapsing to ``max_ms``."""
    stats = _mooncake_with_buckets()
    assert set(stats.to_dict()[SLOW]) == {
        "buckets",
        "bucket_max_ms",
        "count",
        "total_ms",
        "max_ms",
        "p90_ms",
        "slow_p90_ms",
        "slow_bytes",
        "slow_failed",
        "threshold_ms",
        "hist",
        "slow_hist",
    }

    def payload(durations):
        stats = MooncakeKVConnectorStats()
        for elapsed_ms in durations:
            stats.record_bucket_transfer(float(elapsed_ms), MIB, failed=False)
        return MooncakeConnectorV2.build_kv_connector_stats(stats.to_dict())

    long_tailed = payload([100, 100, 100, 100, 500])
    summary = payload([1, 1, 1, 1, 1]).aggregate(long_tailed).to_dict()[SLOW]
    assert summary["buckets"] == 10 and summary["count"] == 1  # the 500 ms bucket is the slow one
    assert summary["total_ms"] == 500.0 and summary["max_ms"] == 500.0
    assert summary["slow_bytes"] == MIB  # the slow bucket alone
    # Combined buckets: [1]*5 + [100]*4 + [500]*1 -> true nearest-rank P90 is 100.0 ms, NOT 500.0 ms!
    assert summary["p90_ms"] == 100.0 and summary["slow_p90_ms"] == 500.0
    assert "samples" not in summary

    # Two raw sides merge inside the engine core; their figures are written back, so a later observation adds to them.
    first, second = MooncakeKVConnectorStats(), MooncakeKVConnectorStats()
    first.record_bucket_transfer(150.0, MIB, failed=False)
    second.record_bucket_transfer(250.0, MIB, failed=False)
    first.aggregate(second)
    first.record_bucket_transfer(50.0, MIB, failed=False)  # not slow: it counts as a bucket only
    summary = first.to_dict()[SLOW]
    assert summary["count"] == 2 and summary["total_ms"] == 400.0 and summary["max_ms"] == 250.0
    assert summary["buckets"] == 3


def test_slow_p90_is_that_of_the_slow_buckets_and_p90_that_of_every_kept_bucket():
    stats = MooncakeKVConnectorStats()
    for elapsed_ms in (20, 30, 40, 50, 60, 70, 80, 90, 100, 300):
        stats.record_bucket_transfer(float(elapsed_ms), MIB, failed=False)
    summary = stats.to_dict()[SLOW]

    # ``slow_p90_ms`` is not a second name of ``p90_ms``: the default logger's
    # "Slow batch P90 (ms)" is the percentile of the slow buckets only.
    assert summary["p90_ms"] == 100.0 and summary["slow_p90_ms"] == 300.0
    assert stats.reduce()["Slow batch P90 (ms)"] == 300.0


def _numeric_leaves(node, prefix=""):
    """The paths of the numeric leaves of ``node``, as the ledger plugin exports them."""
    if isinstance(node, dict):
        children = [_numeric_leaves(value, f"{prefix}.{key}" if prefix else key) for key, value in node.items()]
        return set().union(*children)
    return {prefix} if isinstance(node, (int, float)) and not isinstance(node, bool) else set()


def test_exported_leaf_names_of_the_ascend_keys():
    """Every numeric leaf of an ``_ascend_`` key is exported under its path; these are all of them."""
    payload = {**_mooncake_with_buckets().to_dict(), **_lookup_stats().to_dict()}

    leaves = {
        leaf for key, value in payload.items() if key.startswith("_ascend_") for leaf in _numeric_leaves(value, key)
    }
    assert leaves == {
        *(f"{SLOW}.{name}" for name in ("buckets", "bucket_max_ms", "slow_bytes", "slow_failed", "threshold_ms")),
        *(f"{name}.{leaf}" for name in (SLOW, LOOKUP, LOAD) for leaf in ("count", "total_ms", "max_ms", "p90_ms")),
        f"{SLOW}.slow_p90_ms",
        *(f"{LOOKUP}.{name}" for name in ("lookups", "lookup_max_ms")),
        f"{LOAD}.requests",
    }


def test_mooncake_stats_with_only_slow_batches_are_not_empty_and_serialize():
    stats = _mooncake_with_buckets()
    for key in ("transfer_duration", "bytes_transferred", "num_failed_transfers"):
        stats.data[key].clear()

    assert stats.is_empty() is False
    restored = ForkingPickler.loads(ForkingPickler.dumps(stats))
    assert restored.to_dict()[SLOW]["count"] == 2
    assert MooncakeKVConnectorStats().is_empty() is True
    assert SLOW not in MooncakeKVConnectorStats().to_dict()


def test_mooncake_payload_with_only_the_ascend_key_passes_the_default_loggers():
    payload = _mooncake_with_buckets().to_dict()
    for key in ("transfer_duration", "bytes_transferred", "num_failed_transfers"):
        payload.pop(key)
    kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_both")

    # A plugin runs before the default loggers and reads the key from the payload.
    assert payload[SLOW]["count"] == 2

    # The default logging stat logger rebuilds the stats from the payload.
    logging_stats = KVConnectorLogging(kv_transfer_config)
    logging_stats.observe(payload)
    logging_stats.observe(payload)
    logging_stats.log()
    assert logging_stats.transfer_stats_accumulator is None  # reset after the log line

    # The default Prometheus logger reads its own series only.
    MooncakePromMetrics(MagicMock(), _metric_types(), ["model_name"], {0: ["m"]}).observe(payload, 0)


def test_mooncake_aggregate_merges_a_counterpart_without_ascend_keys():
    worker = _mooncake_with_buckets()
    scheduler_side = MooncakeKVConnectorStats()
    scheduler_side.record_transfer(0.5, 1024)

    merged = worker.aggregate(scheduler_side)

    assert merged.to_dict()[SLOW]["count"] == 2
    assert merged.num_successful_transfers == 1
    # The other way round: plain stats absorb a payload that carries the key.
    plain = MooncakeKVConnectorStats()
    plain.record_transfer(0.25, 512)
    plain.aggregate(MooncakeKVConnectorStats(data={SLOW: worker.to_dict()[SLOW]}))
    assert plain.to_dict()[SLOW]["buckets"] == 4
    assert plain.reduce()["Num slow transfer batches"] == 2


def test_mooncake_clone_and_reset_keeps_the_summary_with_the_clone():
    worker = _mooncake_with_buckets()

    snapshot = worker.clone_and_reset()

    assert snapshot.to_dict()[SLOW]["count"] == 2
    assert worker.is_empty() is True
    assert SLOW not in worker.to_dict()


def test_mooncake_reduce_reports_slow_batches_only_when_there_are():
    upstream = {
        "Num successful transfers",
        "Num failed transfers",
        "Avg xfer time (ms)",
        "P90 xfer time (ms)",
        "Avg MB per transfer",
        "Throughput (MB/s)",
    }
    quiet = MooncakeKVConnectorStats()
    quiet.record_transfer(0.5, 1024)
    assert "Num slow transfer batches" not in quiet.reduce()
    assert set(quiet.reduce()) == upstream  # the upstream series, unchanged

    busy = _mooncake_with_buckets()
    reduced = busy.reduce()
    assert reduced["Num slow transfer batches"] == 2
    assert reduced["Slow batch max (ms)"] == 300.0 and reduced["Slow batch P90 (ms)"] == 300.0
    assert list(reduced)[:3] == ["Num slow transfer batches", "Slow batch max (ms)", "Slow batch P90 (ms)"]
    assert set(reduced) == upstream | set(list(reduced)[:3])


def test_pull_worker_records_each_transfer_bucket():
    def append_addresses(src_list, dst_list, length_list, **kwargs):
        src_list.append(np.array([1], dtype=np.uint64))
        dst_list.append(np.array([1], dtype=np.uint64))
        length_list.append(np.array([3 * 4096], dtype=np.uint64))

    thread = SimpleNamespace(
        engine=None,
        local_ip="10.0.0.1",
        local_metadata=SimpleNamespace(local_ip="10.0.0.1"),
        tp_rank=0,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_fault_tolerance=False)),
        bucket_stats=MooncakeKVConnectorStats(),
        _append_spec_transfer_addresses=append_addresses,
    )
    worker = pull_worker.MooncakePullConnectorWorker.__new__(pull_worker.MooncakePullConnectorWorker)
    worker._recving_thread = thread
    worker.xfer_stats = MooncakeKVConnectorStats()
    remote_metadata = SimpleNamespace(
        layer_dcp_sizes={0: 1},
        metadata_by_pcp_rank={
            0: SimpleNamespace(metadata_by_tp_rank={0: SimpleNamespace(local_ip="10.0.0.2", te_rpc_port=1)})
        },
    )
    entries = {0: {(0, 0): [("req-0", [1], [1])]}}

    with (
        patch.object(pull_worker, "batch_transfer_sync_read", return_value=0),
        patch("time.perf_counter", side_effect=[10.0, 10.25, 10.3]),
    ):
        pull_worker.MooncakePullRecvingThread._execute_tp_transfer_bucket(
            thread, 0, 0, 0, 1, 1, 1, remote_metadata, entries
        )
    with (
        patch.object(pull_worker, "batch_transfer_sync_read", return_value=-1),
        patch("time.perf_counter", side_effect=[20.0, 20.1]),
        pytest.raises(RuntimeError, match="KV transfer failed"),
    ):
        pull_worker.MooncakePullRecvingThread._execute_tp_transfer_bucket(
            thread, 0, 0, 0, 1, 1, 1, remote_metadata, entries
        )

    # The worker hands the buckets of its receiving thread out with its own statistics.
    stats = pull_worker.MooncakePullConnectorWorker.get_kv_connector_stats(worker)
    summary = stats.to_dict()[SLOW]
    assert summary["buckets"] == 2
    # The 250 ms bucket is slow by duration, the failed one by outcome.
    assert summary["count"] == 2 and summary["slow_failed"] == 1
    assert summary["max_ms"] == 250.0 and summary["slow_bytes"] == 2 * 3 * 4096
    assert pull_worker.MooncakePullConnectorWorker.get_kv_connector_stats(worker) is None


def test_pull_worker_without_the_receiving_thread_attribute_reports_it_once(caplog):
    worker = pull_worker.MooncakePullConnectorWorker.__new__(pull_worker.MooncakePullConnectorWorker)
    worker.xfer_stats = MooncakeKVConnectorStats()

    # A build that renamed the attribute: no AttributeError from the statistics interval, one error line.
    with caplog.at_level(logging.ERROR, logger="vllm"):
        for _ in range(3):
            assert pull_worker.MooncakePullConnectorWorker.get_kv_connector_stats(worker) is None

    assert [
        record.getMessage() for record in caplog.records if "item=mooncake.receiving_thread" in record.getMessage()
    ] == [
        "ascend_diag_selfcheck item=mooncake.receiving_thread result=missing: MooncakePullConnectorWorker has no "
        "_recving_thread in this build; the transfer buckets of its receiving thread are not reported"
    ]


def test_pool_lookup_and_load_summaries():
    payload = _lookup_stats().to_dict()
    lookup = payload[LOOKUP]
    load = payload[LOAD]

    assert lookup["count"] == 2 and lookup["lookups"] == 3
    assert lookup["total_ms"] == 35.0 and lookup["max_ms"] == 30.0 and lookup["p90_ms"] == 30.0
    assert lookup["lookup_max_ms"] == 20.0
    assert load["count"] == 2 and load["requests"] == 4
    assert load["total_ms"] == 500.0 and load["max_ms"] == 400.0 and load["p90_ms"] == 400.0
    # Intervals and steps without lookups or loads record nothing.
    empty = AscendStoreKVConnectorStats()
    empty.record_pool_lookup_interval(0.0, 0, 0.0)
    empty.record_pool_load_step(0.0, 0)
    assert empty.is_empty() and empty.to_dict() == {}


def test_sync_pool_max_stays_the_maximum_when_payloads_merge():
    def payload(load_ms, lookup_ms, longest_lookup_ms):
        stats = AscendStoreKVConnectorStats()
        stats.record_pool_load_step(load_ms, 1)
        stats.record_pool_lookup_interval(lookup_ms, 1, longest_lookup_ms)
        return stats.to_dict()

    # The default logger rebuilds the stat class from each summarized payload.
    merged = AscendStoreConnector.build_kv_connector_stats(payload(10.0, 30.0, 20.0))
    merged.aggregate(AscendStoreConnector.build_kv_connector_stats(payload(20.0, 5.0, 5.0)))

    lookup, load = merged.to_dict()[LOOKUP], merged.to_dict()[LOAD]
    assert load["count"] == 2 and load["total_ms"] == 30.0
    assert load["max_ms"] == 20.0
    assert lookup["count"] == 2 and lookup["total_ms"] == 35.0
    assert lookup["max_ms"] == 30.0 and lookup["lookup_max_ms"] == 20.0
    reduced = merged.reduce()
    assert reduced["ascend_store_pool_load_max_ms"] == 20.0
    assert reduced["ascend_store_pool_lookup_max_ms"] == 30.0

    # Stats that were never summarized merge the same way.
    raw = AscendStoreKVConnectorStats()
    raw.record_pool_load_step(10.0, 1)
    other = AscendStoreKVConnectorStats()
    other.record_pool_load_step(20.0, 1)
    raw.aggregate(other)
    assert raw.to_dict()[LOAD]["max_ms"] == 20.0


def test_store_payload_with_ascend_keys_passes_the_default_loggers():
    payload = _lookup_stats().to_dict()
    kv_transfer_config = KVTransferConfig(kv_connector="AscendStoreConnector", kv_role="kv_both")

    logging_stats = KVConnectorLogging(kv_transfer_config)
    logging_stats.observe(payload)
    logging_stats.log()
    assert logging_stats.transfer_stats_accumulator is None

    AscendStorePromMetrics(MagicMock(), _metric_types(), ["model_name"], {0: ["m"]}).observe(payload, 0)
    assert payload[LOAD]["count"] == 2


def test_store_stats_inside_a_multi_connector_keep_their_ascend_keys():
    multi = MultiKVConnectorStats()
    multi["AscendStoreConnector"] = _lookup_stats()
    other = MultiKVConnectorStats()
    other["AscendStoreConnector"] = AscendStoreKVConnectorStats()
    other["AscendStoreConnector"].record_pool_load_step(50.0, 1)

    multi.aggregate(other)

    merged = multi.to_dict()["AscendStoreConnector"]
    assert merged[LOAD]["count"] == 3 and merged[LOAD]["requests"] == 5
    assert merged[LOOKUP]["lookups"] == 3
    assert multi.reduce()["AscendStoreConnector"]["ascend_store_pool_load_steps"] == 3
    assert multi.is_empty() is False


def test_store_aggregate_keeps_ascend_keys_when_the_counterpart_has_none():
    stats = _lookup_stats()
    plain = AscendStoreKVConnectorStats()
    plain.record_operation("load_get", 0.01, 3)

    merged = stats.aggregate(plain)

    assert merged.to_dict()[LOOKUP]["count"] == 2
    assert merged.reduce()["ascend_store_load_get_count"] == 1
    assert plain.aggregate(stats).to_dict()[LOAD]["count"] == 2


def _bare_store_connector(worker_role: bool):
    """The connector as ``__init__`` sets it up for a synchronous pool, without the pool objects."""
    connector = AscendStoreConnector.__new__(AscendStoreConnector)
    connector.connector_worker = None
    connector._pool_batch_stats = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    if worker_role:
        connector._pool_batch_stats.time_loads()
    else:
        connector._pool_batch_stats.time_lookups()
    return connector


def test_store_connector_times_sync_pool_lookups_per_scheduler_interval():
    connector = _bare_store_connector(worker_role=False)
    connector.connector_scheduler = SimpleNamespace(get_num_new_matched_tokens=lambda request, computed: (0, False))

    with patch("time.perf_counter", side_effect=[1.0, 1.01, 2.0, 2.03]):
        assert connector.get_num_new_matched_tokens("req", 0) == (0, False)
        connector.get_num_new_matched_tokens("req", 0)
    stats = connector.get_kv_connector_stats()

    lookup = stats.to_dict()[LOOKUP]
    assert lookup["count"] == 1 and lookup["lookups"] == 2
    assert lookup["total_ms"] == pytest.approx(40.0) and lookup["max_ms"] == pytest.approx(40.0)
    assert lookup["lookup_max_ms"] == pytest.approx(30.0)
    # Nothing was looked up since: the next interval is empty.
    assert connector.get_kv_connector_stats() is None


def test_store_connector_times_sync_pool_loads_per_step():
    connector = _bare_store_connector(worker_role=True)
    loaded = []
    connector.connector_worker = SimpleNamespace(start_load_kv=loaded.append, get_stats=lambda: None)
    connector._get_connector_metadata = lambda: SimpleNamespace(
        requests=[
            SimpleNamespace(
                req_id="a", load_spec=SimpleNamespace(can_load=True, vllm_cached_tokens=0, kvpool_cached_tokens=0)
            ),
            SimpleNamespace(
                req_id="b", load_spec=SimpleNamespace(can_load=False, vllm_cached_tokens=0, kvpool_cached_tokens=0)
            ),
            SimpleNamespace(req_id="c", load_spec=None),
        ]
    )

    with patch("time.perf_counter", side_effect=[1.0, 1.4, 2.0, 2.1]):
        connector.start_load_kv(None)
        connector.start_load_kv(None)
    load = connector.get_kv_connector_stats().to_dict()[LOAD]

    assert len(loaded) == 2
    assert load["count"] == 2 and load["requests"] == 2
    assert load["max_ms"] == pytest.approx(400.0) and load["p90_ms"] == pytest.approx(400.0)
    assert connector.get_kv_connector_stats() is None


@pytest.mark.parametrize("as_init_leaves_it", [False, True])
def test_store_connector_without_sync_pool_records_no_batch_stats(as_init_leaves_it):
    connector = _bare_store_connector(worker_role=False)
    if as_init_leaves_it:
        # An asynchronous pool: ``__init__`` leaves both sides off.
        connector._pool_batch_stats = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    else:
        # A shell that never ran ``__init__``: nothing is switched on either.
        del connector._pool_batch_stats
    connector.connector_scheduler = SimpleNamespace(get_num_new_matched_tokens=lambda request, computed: (7, True))

    assert connector.get_num_new_matched_tokens("req", 0) == (7, True)
    assert connector.get_kv_connector_stats() is None


def test_store_connector_counts_a_failing_lookup_or_load_and_lets_the_error_through():
    connector = _bare_store_connector(worker_role=False)

    def failing_lookup(request, computed):
        raise LookupError("pool down")

    connector.connector_scheduler = SimpleNamespace(get_num_new_matched_tokens=failing_lookup)
    with patch("time.perf_counter", side_effect=[1.0, 1.02]), pytest.raises(LookupError, match="pool down"):
        connector.get_num_new_matched_tokens("req", 0)
    assert connector.get_kv_connector_stats().to_dict()[LOOKUP]["count"] == 1

    worker = _bare_store_connector(worker_role=True)
    worker.connector_worker = SimpleNamespace(
        start_load_kv=MagicMock(side_effect=OSError("pool down")), get_stats=lambda: None
    )
    worker._get_connector_metadata = lambda: SimpleNamespace(
        requests=[
            SimpleNamespace(
                req_id="a", load_spec=SimpleNamespace(can_load=True, vllm_cached_tokens=0, kvpool_cached_tokens=0)
            )
        ]
    )
    with patch("time.perf_counter", side_effect=[1.0, 1.02]), pytest.raises(OSError, match="pool down"):
        worker.start_load_kv(None)
    assert worker.get_kv_connector_stats().to_dict()[LOAD]["count"] == 1
