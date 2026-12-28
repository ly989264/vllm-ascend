# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Hardening of the connector batch statistics after the adversarial review of issue #42 (batch F1).

Every test here failed on ``build/servingbench-diag`` @ f3473b508d unless its docstring says it guards the
fix of another one:

* ``to_dict`` carries no batch key without an observation (a raw key leaked with its ``"samples": []``);
* a merge writes no ``None`` into ``data``, and ``is_empty`` ignores a ``None`` and an empty batch dict
  (a ``None`` counted as content, so the stats were never empty again);
* the lock of the batch statistics is the one of each stat object, not one lock of the whole process: a
  recording of one connector no longer waits for the hand-out of another, and a stats object that
  recorded still travels to the logger process by pickle;
* a failing ``note`` of a timed pool lookup or load no longer hides the exception of the call;
* ``SyncPoolBatchStats.take`` hands out the lookups and the loads of one interval together;
* ``AscendStoreKVConnectorStats.reset`` leaves a shallow copy (a snapshot) what it was;
* the class default of the connector's pool batch statistics is inert, whatever a holder does to it;
* a Mooncake pull worker that produces (``_recving_thread`` is ``None``) is not reported as missing.

Guards the rework of the same review:

* ``is_empty``, ``to_dict`` and ``merge_ascend_batch_stats`` hold the lock of the stat object: a
  recording that runs against the hand-out or the merge is counted, and the payload of one moment
  carries no figure of two;
* two merges that run against each other take the two locks in one order;
* a deep copy locks and counts on its own.

Guards the second rework of the same review:

* a merge takes an ``other`` without the lock of the batch statistics (the plain upstream
  ``KVConnectorStats`` the logger aggregates) under the lock of this object alone, and an object
  merged into itself takes its lock once, not twice;
* the payload shares no mutable value with the object, and the payload of an already summarized key
  is a copy of it.
"""

import copy
import logging
import threading
import time
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import vllm.logger as logger_module
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats

from vllm_ascend.distributed.kv_transfer import ascend_batch_stats as batch
from vllm_ascend.distributed.kv_transfer.ascend_batch_stats import new_batch_stats
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cann.ascend_store_connector import (
    AscendStoreConnector as CannAscendStoreConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cann.metrics import (
    AscendStoreKVConnectorStats as CannAscendStoreKVConnectorStats,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import AscendStoreKVConnectorStats

SLOW = batch.P2P_SLOW_BATCH_KEY
LOOKUP = batch.POOL_LOOKUP_KEY
LOAD = batch.POOL_LOAD_KEY
MIB = 1 << 20
STAT_CLASSES = (MooncakeKVConnectorStats, AscendStoreKVConnectorStats, CannAscendStoreKVConnectorStats)
CONNECTOR_CLASSES = (AscendStoreConnector, CannAscendStoreConnector)


# ---- the payload and the merge -------------------------------------------------------------------------------


@pytest.mark.parametrize("stats_class", STAT_CLASSES, ids=lambda cls: cls.__name__)
def test_the_payload_carries_no_batch_key_without_an_observation(stats_class):
    """A raw key that was never observed (an empty interval left its figures behind) leaked into the payload
    with its ``"samples": []``; the payload of a key is its summary, and only when it has an observation."""
    stats = stats_class()
    for key in batch.ASCEND_BATCH_STATS_KEYS:
        stats.data[key] = new_batch_stats(key)

    payload = stats.to_dict()

    assert not set(batch.ASCEND_BATCH_STATS_KEYS) & set(payload)
    assert all("samples" not in value for value in payload.values() if isinstance(value, dict))


def test_a_merge_writes_nothing_for_a_key_the_other_side_did_not_observe():
    """The other side carried a raw key without an observation: the merge returned ``None`` for it, which
    was written into ``data``. From then on the stats were never empty and carried ``None`` in the payload."""
    stats = MooncakeKVConnectorStats()
    other = MooncakeKVConnectorStats()
    other.data[LOOKUP] = new_batch_stats(LOOKUP)

    merged = stats.merge_ascend_batch_stats(other)

    assert LOOKUP not in merged.data
    assert merged.is_empty() is True
    assert LOOKUP not in merged.to_dict()


def test_a_merge_still_adds_an_observed_key():
    stats = AscendStoreKVConnectorStats()
    other = AscendStoreKVConnectorStats()
    other.record_pool_load_step(20.0, 1)

    stats.merge_ascend_batch_stats(other)

    assert stats.to_dict()[LOAD]["count"] == 1 and stats.is_empty() is False


def test_is_empty_ignores_none_and_an_empty_batch_dict_but_keeps_a_zero_counter():
    stats = AscendStoreKVConnectorStats()
    stats.data[LOOKUP] = None
    stats.data[LOAD] = {}

    assert stats.is_empty() is True

    stats.data["load_get_keys"] = 0  # a counter is content even when it is zero
    assert stats.is_empty() is False


# ---- one lock per stat object --------------------------------------------------------------------------------


def test_each_stat_object_has_a_lock_of_its_own():
    first, second = MooncakeKVConnectorStats(), MooncakeKVConnectorStats()

    assert first.batch_lock is not second.batch_lock
    assert first.batch_lock is first.batch_lock  # made once
    assert not hasattr(batch, "BATCH_STATS_LOCK")


def test_a_recording_of_one_stat_object_does_not_wait_for_a_recording_of_another(monkeypatch):
    """Recording into a stat object and handing it out take the lock of that object. With one lock of the
    whole process, a transfer bucket the Mooncake pull worker recorded waited for the statistics interval
    of any other connector, and the other way round."""
    paused, release = threading.Event(), threading.Event()
    original = batch.record_sample
    paused_once = []

    def pausing(key, raw, sample):
        if not paused_once:  # the recording into ``first`` (the first one) waits; any other goes through
            paused_once.append(key)
            paused.set()
            assert release.wait(timeout=30)
        original(key, raw, sample)

    monkeypatch.setattr(batch, "record_sample", pausing)
    first, second = MooncakeKVConnectorStats(), MooncakeKVConnectorStats()
    recorder = threading.Thread(target=lambda: first.record_bucket_transfer(150.0, MIB, failed=False))
    recorder.start()
    assert paused.wait(timeout=30)  # the recording into ``first`` holds the lock of ``first``

    recorded = threading.Event()

    def record_second():
        second.record_bucket_transfer(150.0, MIB, failed=False)
        recorded.set()

    other = threading.Thread(target=record_second)
    other.start()
    try:
        assert recorded.wait(timeout=5), "the recording into the second stat object waited for the first"
    finally:
        release.set()
        recorder.join(timeout=30)
        other.join(timeout=30)

    assert second.to_dict()[SLOW]["count"] == 1 and first.to_dict()[SLOW]["count"] == 1


def test_a_stat_object_that_recorded_still_travels_by_pickle():
    """Guards the lock of each stat object: the worker process pickles its stats on the way to the engine
    core and the logger (``vllm.v1.serial_utils`` falls back to pickle)."""
    stats = MooncakeKVConnectorStats()
    stats.record_bucket_transfer(150.0, MIB, failed=False)
    snapshot = stats.clone_and_reset()  # the handed-out copy was made by a shallow copy of the object
    stats.record_bucket_transfer(20.0, MIB, failed=False)

    restored = ForkingPickler.loads(ForkingPickler.dumps(stats))
    restored_snapshot = ForkingPickler.loads(ForkingPickler.dumps(snapshot))

    assert restored.to_dict()[SLOW]["buckets"] == 1 and restored.to_dict()[SLOW]["count"] == 0
    assert restored_snapshot.to_dict()[SLOW]["count"] == 1
    # The restored objects make locks of their own in the process that restored them, and record on.
    assert restored.batch_lock is not stats.batch_lock
    restored.record_bucket_transfer(150.0, MIB, failed=False)
    assert restored.to_dict()[SLOW]["count"] == 1 and stats.to_dict()[SLOW]["count"] == 0


def test_the_hand_out_of_a_stat_object_waits_for_its_own_recording(monkeypatch):
    """Still true with a lock per object: a bucket that is being recorded into a stat object is counted
    before the object is handed out."""
    paused, release = threading.Event(), threading.Event()
    original = batch.record_sample

    def pausing(key, raw, sample):
        paused.set()
        assert release.wait(timeout=30)
        original(key, raw, sample)

    monkeypatch.setattr(batch, "record_sample", pausing)
    stats = MooncakeKVConnectorStats()
    recorder = threading.Thread(target=lambda: stats.record_bucket_transfer(150.0, MIB, failed=False))
    recorder.start()
    assert paused.wait(timeout=30)

    handed_out = []
    taker = threading.Thread(target=lambda: handed_out.append(stats.clone_and_reset()))
    taker.start()
    taker.join(timeout=0.3)
    waiting = taker.is_alive() and handed_out == []
    release.set()
    taker.join(timeout=30)
    recorder.join(timeout=30)

    assert waiting, "the stat object was handed out while its recording was in flight"
    assert handed_out[0].to_dict()[SLOW]["count"] == 1 and stats.is_empty()


# ---- the synchronous pool ------------------------------------------------------------------------------------


def _loaded_metadata(requests):
    return SimpleNamespace(
        requests=[SimpleNamespace(load_spec=SimpleNamespace(can_load=True)) for _ in range(requests)]
    )


def test_a_failing_note_does_not_hide_the_exception_of_the_timed_call(caplog):
    """The duration of a timed load is noted in a ``finally``. When the note itself failed (a metadata
    without ``requests``), its error replaced the error of the load, and the scheduler saw an
    ``AttributeError`` of the statistics instead of the pool's own exception."""
    pool = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    pool.time_loads()
    logger_module._print_error_once.cache_clear()  # reported once per process: start with an empty cache

    def load(metadata):
        raise LookupError("pool down")

    with caplog.at_level(logging.ERROR, logger="vllm"), pytest.raises(LookupError, match="pool down"):
        pool.time_load(load, SimpleNamespace())  # no ``requests``: the note cannot count them

    assert any("ascend_batch_stats" in record.getMessage() for record in caplog.records)


def test_a_failing_note_does_not_hide_the_result_of_the_timed_call(caplog):
    pool = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    pool.time_loads()
    logger_module._print_error_once.cache_clear()

    with caplog.at_level(logging.ERROR, logger="vllm"):
        assert pool.time_load(lambda metadata: "loaded", SimpleNamespace()) == "loaded"

    assert any("ascend_batch_stats" in record.getMessage() for record in caplog.records)


def test_take_hands_out_the_lookups_and_the_loads_of_one_interval_together():
    """Lookups and loads are timed in different processes in production, but nothing stops one process from
    timing both. ``take`` returned the lookups alone and dropped every load."""
    pool = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    pool.time_lookups()
    pool.time_loads()

    with patch("time.perf_counter", side_effect=[1.0, 1.02, 2.0, 2.4]):
        assert pool.time_lookup(lambda request: (0, False), "req") == (0, False)
        assert pool.time_load(lambda metadata: "loaded", _loaded_metadata(3)) == "loaded"
    stats = pool.take()

    assert stats.to_dict()[LOOKUP] == {
        "count": 1,
        "total_ms": 20.0,
        "max_ms": 20.0,
        "lookups": 1,
        "lookup_max_ms": 20.0,
        "p90_ms": 20.0,
        "hist": [[20.0, 1]],
    }
    assert stats.to_dict()[LOAD]["count"] == 1 and stats.to_dict()[LOAD]["requests"] == 3
    assert pool.take() is None


def test_take_still_hands_out_the_one_side_that_applies():
    lookups = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    lookups.time_lookups()
    lookups.time_lookup(lambda request: (0, False), "req")
    loads = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    loads.time_loads()
    loads.time_load(lambda metadata: "loaded", _loaded_metadata(1))

    assert set(lookups.take().to_dict()) == {LOOKUP}
    assert set(loads.take().to_dict()) == {LOAD}


@pytest.mark.parametrize(
    "stats_class",
    (AscendStoreKVConnectorStats, CannAscendStoreKVConnectorStats),
    ids=lambda c: c.__module__.rsplit(".", 2)[-2] + "." + c.__name__,
)
def test_reset_leaves_a_shallow_copy_what_it_was(stats_class):
    """A snapshot of the stats is a shallow copy (``copy.copy``): its ``data`` is the dict of the original.
    ``reset`` cleared that dict, so the snapshot lost its figures with the reset of the original."""
    stats = stats_class()
    stats.record_pool_load_step(10.0, 1)
    stats.record_operation("load_get", 0.01, 3)
    snapshot = copy.copy(stats)

    stats.reset()

    assert snapshot.to_dict()[LOAD]["count"] == 1
    assert snapshot.data["load_get_keys"] == 3 and snapshot.data["load_get_duration_seconds"] == [0.01]
    assert stats.is_empty() and stats.data == {}


@pytest.mark.parametrize(
    "connector_class", CONNECTOR_CLASSES, ids=lambda cls: f"{cls.__module__.rsplit('.', 2)[-2]}.{cls.__name__}"
)
def test_the_class_default_of_the_pool_batch_stats_is_inert(connector_class):
    """A connector built without ``__init__`` falls back to the class attribute. It was one shared, armed
    object: whoever switched a side on had every such connector time its lookups and report batches,
    and its own state was shared by all of them."""
    default = connector_class._pool_batch_stats
    default.time_lookups()
    default.time_loads()  # a holder of the class default tries to switch both sides on

    connector = connector_class.__new__(connector_class)
    connector.connector_scheduler = SimpleNamespace(get_num_new_matched_tokens=lambda request, computed: (7, True))
    connector.connector_worker = None

    assert connector._pool_batch_stats is default
    assert connector.get_num_new_matched_tokens("req", 0) == (7, True)  # passed through, not timed
    assert connector.get_kv_connector_stats() is None
    assert default.take() is None


def test_a_connector_that_ran_init_times_its_own_pool_and_no_other():
    """Two connectors do not share the interval of their lookups: the lookup of one is not counted as
    the lookup of the other."""
    first = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    second = batch.SyncPoolBatchStats(AscendStoreKVConnectorStats)
    first.time_lookups()
    second.time_lookups()

    first.time_lookup(lambda request: (0, False), "req")

    assert first.take().to_dict()[LOOKUP]["lookups"] == 1
    assert second.take() is None


# ---- the Mooncake pull worker -------------------------------------------------------------------------------


def test_a_pull_worker_that_produces_is_not_reported_as_missing_its_receiving_thread(caplog):
    """A Prefill producer has no receiving thread by design (``_recving_thread`` is ``None``). Every
    statistics interval reported it as a build without the attribute, at ERROR level, once per process."""
    worker = pull_worker.MooncakePullConnectorWorker.__new__(pull_worker.MooncakePullConnectorWorker)
    worker.xfer_stats = MooncakeKVConnectorStats()
    worker._recving_thread = None

    with caplog.at_level(logging.ERROR, logger="vllm"):
        for _ in range(3):
            assert pull_worker.MooncakePullConnectorWorker.get_kv_connector_stats(worker) is None

    assert [
        record.getMessage() for record in caplog.records if "mooncake.receiving_thread" in record.getMessage()
    ] == []


def test_a_stat_object_without_the_ascend_mixin_needs_no_lock():
    """A stat class of another connector (no batch keys) is not affected by the lock of the batch statistics."""
    plain = KVConnectorStats(data={"transfer_duration": [0.5]})
    assert not hasattr(plain, "batch_lock")
    assert plain.to_dict() == {"transfer_duration": [0.5]}


# ---- the locks of the hand-out and the merge (the rework of issue #42) ---------------------------------------


def test_concurrent_recording_and_merging_lose_no_updates():
    """A statistics interval merged a stat object a worker thread was recording into. The merge read and
    replaced ``data`` without the lock of the object: a recording that landed between the two was
    overwritten, and around a tenth of the updates never reached the figures."""
    other = AscendStoreKVConnectorStats()
    other.record_pool_load_step(1.0, 1)  # one observation every merge carries in
    stats = AscendStoreKVConnectorStats()
    stop = threading.Event()
    recorded = []
    merged = []

    def record():
        count = 0
        while not stop.is_set():
            stats.record_pool_load_step(1.0, 1)
            count += 1
        recorded.append(count)

    def merge():
        count = 0
        while not stop.is_set():
            stats.merge_ascend_batch_stats(other)
            count += 1
        merged.append(count)

    recorder = threading.Thread(target=record)
    merger = threading.Thread(target=merge)
    recorder.start()
    merger.start()
    time.sleep(0.5)
    stop.set()
    recorder.join(timeout=30)
    merger.join(timeout=30)
    stats.merge_ascend_batch_stats(other)  # whatever recorded after the last merge of the loop

    total_recorded, total_merged = recorded[0], merged[0] + 1
    assert total_recorded > 1000 and total_merged > 1000, "the loops did not run"
    # Every recording added one to the count and so did every merge: nothing may be lost in between.
    assert stats.data[LOAD]["count"] == total_recorded + total_merged


def test_concurrent_recording_and_handing_out_carry_no_torn_payload():
    """The hand-out of a stat object a worker thread was recording into was read without the lock: the
    ``buckets`` of its payload came from one moment and its ``count`` from a later one, and a payload
    could carry one more slow bucket than it counted."""
    stats = MooncakeKVConnectorStats()
    done = threading.Event()

    def record():
        for _ in range(30000):
            stats.record_bucket_transfer(150.0, MIB, failed=False)  # slow: buckets and count move together
        done.set()

    recorder = threading.Thread(target=record)
    recorder.start()
    try:
        while not done.is_set() or recorder.is_alive():
            payload = stats.to_dict()
            if SLOW in payload:
                summary = payload[SLOW]
                assert summary["count"] == summary["buckets"], "a payload counted fewer slow batches than it saw"
    finally:
        recorder.join(timeout=30)

    assert stats.to_dict()[SLOW]["count"] == 30000


def test_merges_that_run_against_each_other_cannot_deadlock():
    """The logger process aggregates the stat objects of two connectors into each other. The two merges
    take the two locks in one order (the lower ``id`` first); without the order, one merge holding the
    lock the other one waits for, and the other way round, is a deadlock."""
    first = MooncakeKVConnectorStats()
    second = MooncakeKVConnectorStats()
    first.record_bucket_transfer(150.0, MIB, failed=False)
    second.record_bucket_transfer(150.0, MIB, failed=False)
    stop = threading.Event()

    def merge(one, other):
        while not stop.is_set():
            one.merge_ascend_batch_stats(other)

    one = threading.Thread(target=merge, args=(first, second))
    two = threading.Thread(target=merge, args=(second, first))
    one.start()
    two.start()
    time.sleep(0.3)
    stop.set()
    one.join(timeout=10)
    two.join(timeout=10)

    assert not one.is_alive() and not two.is_alive()


def test_merging_a_stat_object_into_itself_takes_its_lock_once():
    stats = MooncakeKVConnectorStats()
    stats.record_bucket_transfer(150.0, MIB, failed=False)

    assert stats.merge_ascend_batch_stats(stats) is stats  # returns, and does not deadlock


def test_a_deep_copy_locks_and_counts_on_its_own():
    """A deep copy of a stats object (what ``serial_utils`` hands to a branch of its own) locks and counts
    on its own: the lock is left out by ``__getstate__``, the copy makes one of its own, and a recording
    into the copy never reaches the original."""
    stats = MooncakeKVConnectorStats()
    stats.record_bucket_transfer(150.0, MIB, failed=False)
    duplicate = copy.deepcopy(stats)

    assert duplicate.batch_lock is not stats.batch_lock
    assert duplicate.data is not stats.data

    duplicate.record_bucket_transfer(160.0, MIB, failed=False)
    stats.record_bucket_transfer(170.0, MIB, failed=False)

    assert duplicate.to_dict()[SLOW]["count"] == 2 and duplicate.to_dict()[SLOW]["buckets"] == 2
    assert stats.to_dict()[SLOW]["count"] == 2 and stats.to_dict()[SLOW]["buckets"] == 2


# ---- an other without the lock, and a payload without a shared value (the second rework of issue #42) ------


def test_a_merge_takes_an_other_without_the_lock_of_the_batch_statistics():
    """The logger aggregates the stat objects of the connectors into each other, and an ``other`` without
    this mixin (the plain upstream ``KVConnectorStats``) has no ``batch_lock``. The merge read it directly
    and raised on the missing attribute; it now merges under the lock of this object alone."""
    stats = AscendStoreKVConnectorStats()
    raw = new_batch_stats(LOOKUP)
    batch.record_sample(LOOKUP, raw, (10.0, 2, 10.0))
    other = KVConnectorStats(data={LOOKUP: raw})
    assert not hasattr(other, "batch_lock")

    stats.merge_ascend_batch_stats(other)

    assert stats.to_dict()[LOOKUP] == {
        "count": 1,
        "total_ms": 10.0,
        "max_ms": 10.0,
        "lookups": 2,
        "lookup_max_ms": 10.0,
        "p90_ms": 10.0,
        "hist": [[10.0, 1]],
    }


def test_the_aggregate_of_a_connector_takes_a_plain_upstream_stats():
    """The production path of the same rule: ``aggregate`` of a stat class with this mixin receives the
    stat objects of the logger process, plain ones among them (the class of a connector without the
    batch statistics), and calls the merge at its end."""

    @dataclass
    class _PlainStats(KVConnectorStats):
        """The stats class of another connector: no batch keys, no ``batch_lock`` of the mixin."""

        def is_empty(self) -> bool:
            return not self.data

        def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
            return self

        def reduce(self) -> dict[str, int | float]:
            return {}

    stats = MooncakeKVConnectorStats()
    plain = _PlainStats(data={"transfer_duration": [0.5]})
    assert not hasattr(plain, "batch_lock")

    stats.aggregate(plain)

    assert stats.to_dict()["transfer_duration"] == [0.5]


def test_merging_a_stat_object_into_itself_takes_its_lock_once_only():
    """``with first, second:`` entered the one lock of the object twice, and only the reentrancy of the
    ``RLock`` kept it from a self-deadlock. A counting lock counts the enters: one merge, one enter."""
    stats = MooncakeKVConnectorStats()
    stats.record_bucket_transfer(150.0, MIB, failed=False)

    class _CountingLock:
        def __init__(self):
            self._lock = threading.RLock()
            self.enters = 0

        def __enter__(self):
            self.enters += 1
            self._lock.__enter__()
            return self

        def __exit__(self, *exc):
            return self._lock.__exit__(*exc)

    lock = _CountingLock()
    stats.__dict__["_ascend_batch_lock"] = lock

    assert stats.merge_ascend_batch_stats(stats) is stats

    assert lock.enters == 1


def test_the_payload_shares_no_mutable_value_with_the_object():
    """The payload of one moment handed out the mutable values of the object themselves: a caller that
    kept a list of it and a recording that ran after the lock was released wrote into the same list."""
    stats = MooncakeKVConnectorStats()
    stats.record_bucket_transfer(150.0, MIB, failed=False)
    stats.data["transfer_duration"] = [0.5]

    payload = stats.to_dict()

    assert payload["transfer_duration"] == [0.5]
    assert payload["transfer_duration"] is not stats.data["transfer_duration"]
    payload["transfer_duration"].append(0.6)
    assert stats.data["transfer_duration"] == [0.5]


def test_the_payload_of_an_already_summarized_key_is_a_copy():
    """A batch key that already holds a summary (one that reached the logger process) was handed out as
    the dict of the object itself: a caller that wrote into it wrote into the object."""
    stats = MooncakeKVConnectorStats()
    stats.data[LOOKUP] = {"count": 1, "total_ms": 10.0, "max_ms": 10.0, "lookups": 2, "lookup_max_ms": 10.0}

    payload = stats.to_dict()

    assert payload[LOOKUP] is not stats.data[LOOKUP]
    payload[LOOKUP]["count"] = 9
    assert stats.data[LOOKUP]["count"] == 1


# ---- audit fixes: TPxPP gating, merge sample preservation, invalid durations, Mooncake aggregate -----------


def test_is_pool_load_stats_rank_gates_on_tp0_and_pp0_with_uninitialized_fallback():
    """[P0-3] Only TP rank 0 of PP rank 0 records synchronous pool load batches; falls back to True
    when distributed groups are not initialized."""
    assert batch.is_pool_load_stats_rank() is True  # uninitialized distributed groups in UT

    def _group(rank):
        return SimpleNamespace(rank_in_group=rank)

    with (
        patch("vllm.distributed.parallel_state.get_tp_group", return_value=_group(0)),
        patch("vllm.distributed.parallel_state.get_pp_group", return_value=_group(0)),
    ):
        assert batch.is_pool_load_stats_rank() is True

    with (
        patch("vllm.distributed.parallel_state.get_tp_group", return_value=_group(1)),
        patch("vllm.distributed.parallel_state.get_pp_group", return_value=_group(0)),
    ):
        assert batch.is_pool_load_stats_rank() is False

    with (
        patch("vllm.distributed.parallel_state.get_tp_group", return_value=_group(0)),
        patch("vllm.distributed.parallel_state.get_pp_group", return_value=_group(1)),
    ):
        assert batch.is_pool_load_stats_rank() is False


def test_store_connector_does_not_arm_pool_load_stats_on_non_zero_tp_or_pp_rank():
    """[P0-3] Non-zero TP/PP workers must not arm sync pool load timing, avoiding TP x PP overcounting."""
    from unittest.mock import MagicMock

    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector"
    config = MagicMock()
    config.kv_transfer_config.kv_connector_extra_config = {"load_async": False}
    config.parallel_config.rank = 1
    cache = SimpleNamespace(kv_cache_groups=[])
    pool = SimpleNamespace(load_async=False, start_load_kv=MagicMock(), get_stats=lambda: None)

    with (
        patch(f"{module}.create_kv_pool_worker", return_value=pool),
        patch(f"{module}.is_pool_load_stats_rank", return_value=False),
    ):
        worker = AscendStoreConnector(config, KVConnectorRole.WORKER, cache)

    worker._get_connector_metadata = lambda: SimpleNamespace(
        requests=[
            SimpleNamespace(
                req_id="a",
                load_spec=SimpleNamespace(can_load=True, vllm_cached_tokens=0, kvpool_cached_tokens=0),
            )
        ]
    )
    worker.start_load_kv(None)
    pool.start_load_kv.assert_called_once()
    assert worker.get_kv_connector_stats() is None


def test_merge_batch_stats_retains_lower_rank_samples_across_eight_tp_ranks():
    """[P0-3] Merging 8 TP ranks x 60 samples (480 > MAX_SAMPLES=256) must retain samples from lower
    ranks (rank 0) proportionally rather than discarding ranks 0..3 with ``[-256:]``."""
    ranks = []
    for rank in range(8):
        stats = MooncakeKVConnectorStats()
        duration = 500.0 if rank == 0 else 10.0
        for _ in range(60):
            stats.record_bucket_transfer(duration, MIB, failed=False)
        ranks.append(stats)

    merged = ranks[0]
    for other in ranks[1:]:
        merged.aggregate(other)

    samples = merged.data[SLOW]["samples"]
    rank0_samples = [s for s in samples if s[0] == 500.0]
    assert len(samples) == batch.MAX_SAMPLES
    # 1/8 of 256 is 32; rank 0 must retain proportional representation (not 0 as with [-256:]).
    assert 20 <= len(rank0_samples) <= 45
    summary = merged.to_dict()[SLOW]
    assert summary["buckets"] == 480
    assert summary["count"] == 60
    assert summary["p90_ms"] == 500.0  # 12.5% slow samples from rank 0 appear in p90


@pytest.mark.parametrize("bad_duration", [float("nan"), float("inf"), float("-inf"), -1.0, True, False])
def test_record_sample_ignores_non_finite_bool_and_negative_durations(bad_duration):
    """[P2] Invalid durations must not poison counts, sums, maxima, or sample lists."""
    stats = AscendStoreKVConnectorStats()
    stats.record_pool_load_step(bad_duration, 2)
    stats.record_pool_lookup_interval(bad_duration, 1, 5.0)
    stats.record_pool_lookup_interval(5.0, 1, bad_duration)

    assert stats.is_empty() is True
    assert stats.to_dict() == {}

    p2p = MooncakeKVConnectorStats()
    p2p.record_bucket_transfer(bad_duration, MIB, failed=True)
    assert p2p.is_empty() is True
    assert SLOW not in p2p.to_dict()


def test_mooncake_aggregate_skips_all_ascend_batch_stats_keys_in_list_loop():
    """[P2] MooncakeKVConnectorStats.aggregate must treat all ASCEND_BATCH_STATS_KEYS as batch dicts,
    not attempt list.extend() on them."""
    stats = MooncakeKVConnectorStats()
    other = MooncakeKVConnectorStats()
    other.record_pool_load_step(25.0, 1)

    stats.aggregate(other)

    assert stats.to_dict()[LOAD]["count"] == 1
    assert stats.to_dict()[LOAD]["max_ms"] == 25.0
