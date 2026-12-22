# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""The connector batch statistics under concurrency (F-29, F-33): worker threads
record transfer buckets while the statistics interval hands the batches out.

The recordings and the hand-out share one lock. A recording that is in flight
blocks the hand-out, so a bucket never lands in a stat object that was handed
out already, and concurrent recordings keep every figure, the maximum included.
"""

import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from vllm_ascend.distributed.kv_transfer import ascend_batch_stats as batch
from vllm_ascend.distributed.kv_transfer.ascend_batch_stats import new_batch_stats
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats

SLOW = batch.P2P_SLOW_BATCH_KEY
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _frequent_thread_switches():
    # Many thread switches make the loss of an unprotected figure likely.
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(previous)


def test_a_bucket_recorded_by_another_thread_in_between_is_not_lost():
    """F-29: recording a bucket reads a figure and writes it back. A bucket
    that another thread records in between must still be counted: its larger
    maximum survives, and both samples and both counts are kept."""
    stats = MooncakeKVConnectorStats()
    interleaved = {"records": lambda: stats.record_bucket_transfer(500.0, 2 * MIB, failed=False)}

    class Figures(dict):
        """The raw figures of the key: its first read of ``max_ms`` lets the
        other thread record its bucket before the value read is returned."""

        def __getitem__(self, name):
            value = super().__getitem__(name)
            if name == "max_ms" and (record := interleaved.pop("records", None)):
                interleaved["thread"] = threading.Thread(target=record)
                interleaved["thread"].start()
                interleaved["thread"].join(timeout=0.5)  # it waits for the lock the first recording holds
            return value

    stats.data[SLOW] = Figures(new_batch_stats(SLOW))
    stats.record_bucket_transfer(100.5, MIB, failed=False)  # slow as well: it reaches the maximum
    interleaved["thread"].join(timeout=30)

    summary = stats.to_dict()[SLOW]
    assert summary["buckets"] == 2 and summary["count"] == 2
    assert summary["max_ms"] == 500.0 and summary["total_ms"] == 600.5
    assert summary["slow_bytes"] == 3 * MIB


def test_concurrent_bucket_recordings_keep_every_figure():
    """Eight threads record at once; no figure of the result is lost (a smoke test of the same lock)."""
    stats = MooncakeKVConnectorStats()
    threads, per_thread = 8, 200
    durations = [150.0 + thread * 10 + index / 1000 for thread in range(threads) for index in range(per_thread)]
    barrier = threading.Barrier(threads)

    def record(thread):
        barrier.wait(timeout=30)
        for index in range(per_thread):
            stats.record_bucket_transfer(150.0 + thread * 10 + index / 1000, thread + 1, failed=thread == threads - 1)

    workers = [threading.Thread(target=record, args=(thread,)) for thread in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)

    summary = stats.to_dict()[SLOW]
    assert summary["buckets"] == len(durations)
    assert summary["count"] == len(durations)  # every bucket is slower than the threshold
    assert summary["total_ms"] == pytest.approx(sum(durations), abs=0.01)
    assert summary["max_ms"] == pytest.approx(max(durations))
    assert summary["bucket_max_ms"] == pytest.approx(max(durations))
    assert summary["slow_bytes"] == sum((thread + 1) * per_thread for thread in range(threads))
    assert summary["slow_failed"] == per_thread


def _paused_recording(monkeypatch):
    """A recording that stops before it counts, until it is released.

    Returns the event that is set once the recording waits and the event that releases it.
    """
    inside, release = threading.Event(), threading.Event()
    original = batch.record_sample

    def paused(key, raw, sample):
        inside.set()
        assert release.wait(timeout=30)
        original(key, raw, sample)

    monkeypatch.setattr(batch, "record_sample", paused)
    return inside, release


def _hand_out_while_recording(monkeypatch, record, hand_out):
    """Start ``record`` paused inside the lock, start ``hand_out`` and return
    whether ``hand_out`` is still waiting, then release both and return what ``hand_out`` produced."""
    inside, release = _paused_recording(monkeypatch)
    recorder = threading.Thread(target=record)
    recorder.start()
    assert inside.wait(timeout=30)
    handed_out = []
    taker = threading.Thread(target=lambda: handed_out.append(hand_out()))
    taker.start()
    taker.join(timeout=0.3)
    waiting = taker.is_alive() and handed_out == []
    release.set()
    taker.join(timeout=30)
    recorder.join(timeout=30)
    return waiting, handed_out[0]


def test_a_stat_object_is_not_handed_out_while_a_recording_is_in_flight(monkeypatch):
    """F-33: ``clone_and_reset`` hands a stat object out. A recording that
    started earlier is counted first, so the handed-out object never changes afterwards."""
    stats = MooncakeKVConnectorStats()
    stats.record_bucket_transfer(150.0, MIB, failed=False)

    waiting, snapshot = _hand_out_while_recording(
        monkeypatch, lambda: stats.record_bucket_transfer(500.0, 2 * MIB, False), stats.clone_and_reset
    )

    assert waiting, "the hand-out ran while a recording was in flight"
    summary = snapshot.to_dict()[SLOW]
    assert summary["count"] == 2 and summary["max_ms"] == 500.0 and summary["slow_bytes"] == 3 * MIB
    assert stats.is_empty()


def test_pull_worker_hands_out_the_buckets_only_between_two_recordings(monkeypatch):
    """F-29: the pull worker swaps the bucket statistics of its receiving thread
    while the thread records into them. A bucket that is being recorded is not
    lost between the swap and the hand-out."""

    def append_addresses(src_list, dst_list, length_list, **kwargs):
        src_list.append(np.array([1], dtype=np.uint64))
        dst_list.append(np.array([1], dtype=np.uint64))
        length_list.append(np.array([4096], dtype=np.uint64))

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

    with patch.object(pull_worker, "batch_transfer_sync_read", return_value=0):
        waiting, stats = _hand_out_while_recording(
            monkeypatch,
            lambda: pull_worker.MooncakePullRecvingThread._execute_tp_transfer_bucket(
                thread, 0, 0, 0, 1, 1, 1, remote_metadata, entries
            ),
            lambda: pull_worker.MooncakePullConnectorWorker.get_kv_connector_stats(worker),
        )

    assert waiting, "the worker handed the buckets out while the thread recorded one"
    assert stats.to_dict()[SLOW]["buckets"] == 1
    assert pull_worker.MooncakePullConnectorWorker.get_kv_connector_stats(worker) is None
