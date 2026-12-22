#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

"""Batch statistics of the CANN AscendStore connector: the two synchronous pool keys (contract I2, section 3).

The stat class, the connector hooks and the upstream logger path are the
real code; the Prometheus metric classes are the light fakes the sibling
``ascend_store/test_metrics.py`` uses.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# isort: off
import tests.ut.distributed.cann_ascend_store._mock_deps  # noqa: F401, E402

import pytest
from prometheus_client import Counter, Gauge, Histogram
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorLogging

from tests.ut.distributed.ascend_store.test_metrics import _Metric
from vllm_ascend.distributed.kv_transfer import ascend_batch_stats as batch
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cann.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cann.metrics import (
    AscendStoreKVConnectorStats,
    AscendStorePromMetrics,
)

# isort: on

CONNECTOR = "CannAscendStoreConnectorTest"
LOOKUP = batch.POOL_LOOKUP_KEY
LOAD = batch.POOL_LOAD_KEY


@pytest.fixture
def registered():
    # The default loggers resolve the stat class through the connector factory.
    KVConnectorFactory._registry.pop(CONNECTOR, None)
    KVConnectorFactory.register_connector(
        CONNECTOR,
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cann.ascend_store_connector",
        "AscendStoreConnector",
    )
    yield
    KVConnectorFactory._registry.pop(CONNECTOR, None)


def _pool_stats():
    stats = AscendStoreKVConnectorStats()
    stats.record_pool_lookup_interval(30.0, 2, 20.0)
    stats.record_pool_lookup_interval(5.0, 1, 5.0)
    stats.record_pool_load_step(400.0, 3)
    stats.record_pool_load_step(100.0, 1)
    return stats


def test_stats_carry_the_lookup_and_load_keys_and_merge_with_plain_stats():
    payload = _pool_stats().to_dict()
    lookup, load = payload[LOOKUP], payload[LOAD]

    assert lookup["count"] == 2 and lookup["lookups"] == 3
    assert lookup["total_ms"] == 35.0 and lookup["max_ms"] == 30.0 and lookup["lookup_max_ms"] == 20.0
    assert load["count"] == 2 and load["requests"] == 4
    assert load["total_ms"] == 500.0 and load["max_ms"] == 400.0
    # The payload carries the figures of every observation and no samples.
    assert batch.MAX_SAMPLES == 256 and "samples" not in lookup
    assert len(_pool_stats().data[LOOKUP]["samples"]) == 2

    plain = AscendStoreKVConnectorStats()
    plain.record_operation("load_get", 0.01, 3)
    merged = _pool_stats().aggregate(plain)
    assert merged.reduce()["ascend_store_pool_lookup_intervals"] == 2
    assert merged.reduce()["ascend_store_pool_lookups"] == 3
    assert merged.reduce()["ascend_store_pool_load_steps"] == 2
    assert merged.reduce()["ascend_store_pool_load_requests"] == 4
    assert merged.reduce()["ascend_store_load_get_count"] == 1
    # The series the default logger reads from this stat class.
    assert set(merged.reduce()) == {
        "ascend_store_delayed_release_requests",
        "ascend_store_delayed_release_blocks",
        "ascend_store_load_get_count",
        "ascend_store_load_get_avg_ms",
        "ascend_store_load_get_keys",
        "ascend_store_pool_lookup_intervals",
        "ascend_store_pool_lookup_max_ms",
        "ascend_store_pool_lookup_p90_ms",
        "ascend_store_pool_lookups",
        "ascend_store_pool_load_steps",
        "ascend_store_pool_load_max_ms",
        "ascend_store_pool_load_p90_ms",
        "ascend_store_pool_load_requests",
    }
    # The other way round: plain stats absorb a payload that carries the keys.
    assert plain.aggregate(_pool_stats()).to_dict()[LOAD]["count"] == 2
    assert AscendStoreKVConnectorStats().is_empty()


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


def test_payload_passes_the_default_loggers(registered):
    payload = _pool_stats().to_dict()
    kv_transfer_config = KVTransferConfig(kv_connector=CONNECTOR, kv_role="kv_both")

    logging_stats = KVConnectorLogging(kv_transfer_config)
    logging_stats.observe(payload)
    # A connector without build_kv_connector_stats is warned about once and its stats dropped.
    assert logging_stats.transfer_stats_accumulator is not None
    logging_stats.log()
    assert logging_stats.transfer_stats_accumulator is None

    AscendStorePromMetrics(
        MagicMock(), {Gauge: _Metric, Counter: _Metric, Histogram: _Metric}, ["model_name"], {0: ["m"]}
    ).observe(payload, 0)
    assert payload[LOAD]["count"] == 2


def _bare_connector(worker_role: bool):
    """The connector as ``__init__`` sets it up for a synchronous pool, without the pool objects."""
    connector = AscendStoreConnector.__new__(AscendStoreConnector)
    connector.connector_worker = None
    connector._pool_batch_stats = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    if worker_role:
        connector._pool_batch_stats.time_loads()
    else:
        connector._pool_batch_stats.time_lookups()
    return connector


def test_connector_times_sync_pool_lookups_per_scheduler_interval():
    connector = _bare_connector(worker_role=False)
    connector.connector_scheduler = SimpleNamespace(get_num_new_matched_tokens=lambda request, computed: (0, False))

    with patch("time.perf_counter", side_effect=[1.0, 1.01, 2.0, 2.03]):
        assert connector.get_num_new_matched_tokens("req", 0) == (0, False)
        connector.get_num_new_matched_tokens("req", 0)
    lookup = connector.get_kv_connector_stats().to_dict()[LOOKUP]

    assert lookup["count"] == 1 and lookup["lookups"] == 2
    assert lookup["total_ms"] == pytest.approx(40.0) and lookup["max_ms"] == pytest.approx(40.0)
    assert lookup["lookup_max_ms"] == pytest.approx(30.0)
    # Nothing was looked up since: the next interval is empty.
    assert connector.get_kv_connector_stats() is None


def test_connector_times_sync_pool_loads_per_step():
    connector = _bare_connector(worker_role=True)
    loaded = []
    connector.connector_worker = SimpleNamespace(start_load_kv=loaded.append)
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
def test_connector_without_a_sync_pool_records_no_batch_stats(as_init_leaves_it):
    connector = _bare_connector(worker_role=False)
    if as_init_leaves_it:
        # An asynchronous pool: ``__init__`` leaves both sides off.
        connector._pool_batch_stats = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    else:
        # A shell that never ran ``__init__``: nothing is switched on either.
        del connector._pool_batch_stats
    connector.connector_scheduler = SimpleNamespace(get_num_new_matched_tokens=lambda request, computed: (7, True))

    assert connector.get_num_new_matched_tokens("req", 0) == (7, True)
    assert connector.get_kv_connector_stats() is None
