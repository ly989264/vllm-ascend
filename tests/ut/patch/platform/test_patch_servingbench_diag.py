#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Contract tests of patch_servingbench_diag against the real vLLM classes.

Covers the mount inventory, the two step buckets (I1.2), the carrier and its
guards (I2 section 1) and the request-state sidecar (I2 section 2). The only
stand-ins are the per-step ``ascend_step_us`` (the Worker-side class of W2 does
not exist yet) and, for the stop-string path, a token-to-text tokenizer.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import pytest
import torch
import vllm.logger as logger_module
import vllm.v1.core.sched.async_scheduler as async_scheduler_module
import vllm.v1.core.sched.scheduler as scheduler_module
from vllm.entrypoints.serve.utils.api_utils import with_cancellation
from vllm.inputs import tokens_input
from vllm.renderers.base import BaseRenderer
from vllm.renderers.params import ChatParams, TokenizeParams
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreEvent, EngineCoreEventType, EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.stats import (
    KV_FETCH_COMPLETED_WAITING,
    KV_FETCH_IN_PROGRESS,
    KV_FETCH_STAGES,
    KV_FETCH_WAITING_TO_START,
    IterationStats,
    PrefillStats,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

import vllm_ascend.patch.platform.patch_servingbench_diag as diag
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request, create_vllm_config
from vllm_ascend.core.batch_job_aware_scheduler import BatchJobAwareScheduler
from vllm_ascend.core.dyntra_lb_scheduler import DyntraLBScheduler
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

BLOCK_SIZE = 16
STAGES = ("prepare_inputs", "forward", "lm_head", "sampling", "draft")
DIAG_KEY = "_ascend_diag"
# Values at the scale of the contract's D-side sample, in microseconds.
LARGE_DIAG = {
    "v": 1,
    "first": [901, 16380, 360, 250, 450],
    "rest": [1802, 548900, 7920, 5500, 9900, 11, 11],
    "sched": [0, 0, 15, 40, 120, 0, 310, 800],
    "kv": [1200, 21040, 3300],
}
# Every scheduler class the branch can run; ``scheduler_module.Scheduler`` is
# what patch_balance_schedule left in the module, i.e. BalanceScheduler.
SCHEDULER_CLASSES = {
    "Scheduler": diag._SCHEDULER,
    "BalanceScheduler": scheduler_module.Scheduler,
    "AsyncScheduler": async_scheduler_module.AsyncScheduler,
    "RecomputeScheduler": RecomputeScheduler,
    "DyntraLBScheduler": DyntraLBScheduler,
    "BatchJobAwareScheduler": BatchJobAwareScheduler,
}
THREE_STEPS = ([1, 2, 3, 4, None], [10, 20, 30, 40, None], [100, 200, 300, 400, None])
THREE_STEP_CARRIER = {
    "v": 1,
    "first": [1, 2, 3, 4, None],
    "rest": [110, 220, 330, 440, None, 2, 2],
    "kv": [None, None, None],
}


@dataclass(slots=True)
class _StepOutput(ModelRunnerOutput):
    """The Worker's per-step output with the I1.1 field W2 will add."""

    ascend_step_us: list[int | None] | None = None


def _make_scheduler(scheduler_class, *, connector=None):
    vllm_config = create_vllm_config(max_num_seqs=4, max_num_batched_tokens=64, block_size=BLOCK_SIZE)
    vllm_config.kv_transfer_config = None
    vllm_config.cache_config.num_gpu_blocks = 64
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float16),
            )
        ],
    )
    kv_cache_config.hash_block_size = BLOCK_SIZE
    scheduler = scheduler_class(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK_SIZE,
        collect_stats=True,
    )
    for name, value in (
        ("current_step", 0),
        ("prefill_capacity_bound", False),
        ("num_sampled_tokens_per_step", 1),
        ("has_mamba_layers", False),
        ("num_spec_tokens", 0),
        ("sched_step_seq", 0),
    ):
        if not hasattr(scheduler, name):
            setattr(scheduler, name, value)
    if connector is not None:
        scheduler.connector = connector
    return scheduler


def _step(scheduler, step_us, *, allocate_slots=None, kv_output=None):
    """One engine step: schedule every runnable request, then sample one token each."""
    manager = scheduler.kv_cache_manager
    if allocate_slots is not None:
        manager.allocate_slots = allocate_slots
    try:
        scheduler_output = scheduler.schedule()
        req_ids = list(scheduler_output.num_scheduled_tokens)
        model_runner_output = _StepOutput(
            req_ids=req_ids,
            sampled_token_ids=[[1000]] * len(req_ids),
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            ascend_step_us=step_us,
            kv_connector_output=kv_output,
        )
        return scheduler.update_from_output(scheduler_output, model_runner_output)
    finally:
        if allocate_slots is not None:
            del manager.allocate_slots


def _warm_up(scheduler):
    """Finish one request first, so the request under test is never the only one the scheduler has seen."""
    warm_up = create_request(request_id=1, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(warm_up)
    _step(scheduler, None)
    assert getattr(scheduler.schedule, diag._WRAP_MARK, False)


def _run_request(scheduler, request, steps):
    outputs = None
    for step_us in steps:
        outputs = _step(scheduler, step_us)
    return outputs[0].outputs[0]


def _default_scheduler_lifecycle(async_scheduling):
    """Run one request on the scheduler class vLLM selects by default."""
    scheduler_config = create_vllm_config(
        max_num_seqs=4, max_num_batched_tokens=64, block_size=BLOCK_SIZE
    ).scheduler_config
    scheduler_config.async_scheduling = async_scheduling
    scheduler = _make_scheduler(scheduler_config.get_scheduler_cls())
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=3, block_size=BLOCK_SIZE)
    scheduler.add_request(request)
    terminal = _run_request(scheduler, request, THREE_STEPS)
    return {
        "scheduler": type(scheduler).__name__,
        "finish_reason": str(terminal.finish_reason),
        "diag": (terminal.kv_transfer_params or {}).get(DIAG_KEY),
    }


def _engine_request(request_id, *, external_req_id=None, **sampling_kwargs):
    return EngineCoreRequest(
        request_id=request_id,
        external_req_id=external_req_id or request_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(**{"detokenize": False, **sampling_kwargs}),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _terminal_output(request_id, diag_value, **kv_transfer_params):
    return EngineCoreOutput(
        request_id=request_id,
        new_token_ids=[9],
        finish_reason=FinishReason.STOP,
        kv_transfer_params={**kv_transfer_params, DIAG_KEY: diag_value},
    )


def _queue(request_id):
    return RequestOutputCollector(RequestOutputKind.DELTA, request_id)


def _collect(queue):
    output = queue.get_nowait()
    assert output is not None
    return output


class _SlowTokenizer:
    """Token id -> text, enough for vLLM's SlowIncrementalDetokenizer."""

    is_fast = False

    def __init__(self, pieces):
        self._pieces = pieces

    def __len__(self):
        return max(self._pieces) + 1

    def convert_ids_to_tokens(self, ids, skip_special_tokens=False):
        return [self._pieces[token_id] for token_id in ids]

    def get_added_vocab(self):
        return {}

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)


# ---------------------------------------------------------------------------
# Mount inventory
# ---------------------------------------------------------------------------


def test_mount_inventory_matches_contract():
    targets = {(cls, method) for _, cls, method, _ in diag.MOUNTS}

    groups = {group for group, _, _, _ in diag.MOUNTS}

    # At most 8 groups of sub-items and 16 method targets.
    assert len(groups) == 6 <= 8
    assert groups == {"B", "C", "D", "F", "G", "H"}
    assert len(targets) == 15 <= 16
    for _, cls, method, make_wrapper in diag.MOUNTS:
        # ``schedule`` is timed through an instance binding, never the class.
        assert getattr(getattr(cls, method), diag._WRAP_MARK, False) is (make_wrapper is not None), (cls, method)


def test_no_class_attribute_outside_the_inventory_is_wrapped():
    marked = set()
    for name, module in list(sys.modules.items()):
        if not name.startswith("vllm"):
            continue
        for attribute in vars(module).values():
            if isinstance(attribute, type):
                marked |= {
                    (attribute, method)
                    for method, value in list(vars(attribute).items())
                    if getattr(value, diag._WRAP_MARK, False)
                }

    assert marked == {(cls, method) for _, cls, method, make in diag.MOUNTS if make is not None}


def test_patch_description_is_registered_with_the_other_patches():
    # patch.md step 6: the description (Why / How / Related PR / Future Plan)
    # lives in vllm_ascend/patch/__init__.py; patch/platform/__init__.py only
    # imports the patch.
    patch_dir = Path(diag.__file__).resolve().parent.parent
    registered = (patch_dir / "__init__.py").read_text(encoding="utf-8")
    platform = (patch_dir / "platform" / "__init__.py").read_text(encoding="utf-8")

    header = "# ** File: platform/patch_servingbench_diag.py **"
    assert registered.count(header) == 1
    block = registered[registered.index(header) :].split("\n# ** ")[0]
    assert "#    Why:" in block and "#    How:" in block
    assert "AsyncLLM.add_request`" in block and "Scheduler.__init__`" in block
    assert platform.count("patch_servingbench_diag") == 1  # the import
    assert "import vllm_ascend.patch.platform.patch_servingbench_diag" in platform


def test_mounting_again_leaves_every_wrap_as_it_is():
    before = {(cls, method): getattr(cls, method) for _, cls, method, make in diag.MOUNTS if make is not None}

    importlib.reload(diag)

    after = {(cls, method): getattr(cls, method) for _, cls, method, make in diag.MOUNTS if make is not None}
    assert after == before


# ---------------------------------------------------------------------------
# EngineCore: two buckets, scheduling segments, KV waits, carrier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheduler_class", list(SCHEDULER_CLASSES.values()), ids=list(SCHEDULER_CLASSES))
def test_scheduler_classes_accumulate_buckets_and_attach_carrier(scheduler_class):
    scheduler = _make_scheduler(scheduler_class)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=3, block_size=BLOCK_SIZE)
    scheduler.add_request(request)

    outputs = []
    for step_us in THREE_STEPS:
        outputs.extend(_step(scheduler, step_us)[0].outputs)
    terminal = outputs[-1]

    # Only the terminal output carries the carrier.
    assert [output.finished for output in outputs] == [False, False, True]
    assert [output.kv_transfer_params for output in outputs[:-1]] == [None, None]
    assert terminal.finish_reason == FinishReason.LENGTH
    assert request.request_id not in scheduler.requests
    assert set(terminal.kv_transfer_params) == {DIAG_KEY}
    carrier = terminal.kv_transfer_params[DIAG_KEY]
    assert list(carrier) == ["v", "first", "rest", "sched", "kv"]
    assert {key: carrier[key] for key in ("v", "first", "rest", "kv")} == THREE_STEP_CARRIER
    # Scheduled in two timed steps: both groups are complete and "other" is never negative.
    assert all(isinstance(value, int) and value >= 0 for value in carrier["sched"])
    assert all(value > 0 for value in carrier["sched"][3::4])
    # The ``schedule`` timing version is bound on the instance; the class keeps its own.
    assert getattr(scheduler.schedule, diag._WRAP_MARK, False)
    assert not getattr(scheduler_class.schedule, diag._WRAP_MARK, False)


def test_single_step_request_has_empty_later_bucket():
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(request)

    carrier = _run_request(scheduler, request, ([7, 8, 9, 10, 11],)).kv_transfer_params[DIAG_KEY]

    assert carrier["first"] == [7, 8, 9, 10, 11]
    assert carrier["rest"] == [None] * 5 + [0, 0]


@pytest.mark.parametrize(
    ("steps", "expected_rest"),
    [
        # A stage that never has a value stays None while the others add up.
        ([[1, None, 3, None, None]] * 3, [2, None, 6, None, None, 2, 2]),
        # Steps that are not timed still count their steps and tokens.
        ([[1, 2, 3, 4, 5], None, [10, 20, 30, 40, 50], None], [10, 20, 30, 40, 50, 3, 3]),
        # None elements of a timed step are skipped, the others add up.
        ([[1, 2, 3, 4, 5], [10, None, 30, None, 50]], [10, None, 30, None, 50, 1, 1]),
    ],
)
def test_later_bucket_adds_only_measured_values(steps, expected_rest):
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=len(steps), block_size=BLOCK_SIZE)
    scheduler.add_request(request)

    carrier = _run_request(scheduler, request, steps).kv_transfer_params[DIAG_KEY]

    assert carrier["rest"] == expected_rest


def test_preempted_request_resumes_into_the_later_bucket():
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=8, block_size=BLOCK_SIZE)
    scheduler.add_request(request)
    _step(scheduler, [1, 2, 3, 4, 5])

    # No block for the second step: the request is preempted and produces no output.
    assert _step(scheduler, None, allocate_slots=MagicMock(return_value=None))[0].outputs == []
    assert request.status == RequestStatus.PREEMPTED
    assert request._ascend_rest["steps"] == 0

    for step_us in ([10, 20, 30, 40, 50], [100, 200, 300, 400, 500]):
        _step(scheduler, step_us)

    assert request._ascend_first == dict(zip(STAGES, [1, 2, 3, 4, 5]))
    assert request._ascend_rest == {**dict(zip(STAGES, [110, 220, 330, 440, 550])), "steps": 2, "tokens": 2}


def test_kv_waits_follow_the_fetch_stage_transitions():
    scheduler = _make_scheduler(diag._SCHEDULER)
    request = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.requests[request.request_id] = request

    def move(stage):
        time.sleep(0.002)
        scheduler._set_kv_fetch_stage(request, stage)

    def waits():
        return diag._build_diag(request)["kv"]

    move(KV_FETCH_WAITING_TO_START)
    move(KV_FETCH_IN_PROGRESS)
    # Each wait closes when the request moves out of the stage it measures.
    assert [wait is None for wait in waits()] == [False, True, True]
    move(KV_FETCH_COMPLETED_WAITING)
    assert [wait is None for wait in waits()] == [False, False, True]
    move(None)

    assert all(isinstance(value, int) and value >= 1000 for value in waits())
    # The upstream stage bookkeeping saw the same transitions.
    assert scheduler._kv_fetch_counts == dict.fromkeys(KV_FETCH_STAGES, 0)


def _run_candidate_step_scenario(monkeypatch, *, max_tokens=1, stalled=0):
    """Run a request that ``schedule()`` times without scheduling it and that
    a later call schedules, as a D-side request waiting for remote KV is.

    In each of the first ``stalled`` calls no block is found for the
    request and it is looked up again. The call after them is the candidate
    step, which looks it up and allocates its blocks without scheduling it.
    The next call schedules it for its first step.

    Returns the request's ``sched`` and, for every ``schedule()`` call that
    timed or scheduled the request, that call's outer duration and whether
    it scheduled the request.
    """
    connector = MagicMock()

    def matched(request, aligned):
        if request.request_id != "id-2":
            return 0, False
        time.sleep(0.003)  # makes the candidate step's outer duration unmistakable
        return 16, True  # an async KV load of one block

    connector.get_num_new_matched_tokens.side_effect = matched
    connector.get_loaded_kv_cache_group_ids.return_value = ()
    connector.request_finished.return_value = (False, None)
    connector.request_finished_all_groups.return_value = (False, None)
    scheduler = _make_scheduler(diag._SCHEDULER, connector=connector)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=32, max_tokens=max_tokens, block_size=BLOCK_SIZE)
    scheduler.add_request(request)
    calls = []
    flushed = []
    fold = diag._fold_schedule
    flush = diag._flush_pending_sched

    def spy(scheduler, scheduler_output, outer_us, timed):
        scheduled = request.request_id in scheduler_output.num_scheduled_tokens
        if request in timed or scheduled:
            calls.append((outer_us, getattr(request, "_ascend_sched_out_us", 0), scheduled))
        return fold(scheduler, scheduler_output, outer_us, timed)

    def spy_flush(req):
        if req is request:
            flushed.append(getattr(req, "_ascend_sched_out_us", 0))
        return flush(req)

    monkeypatch.setattr(diag, "_fold_schedule", spy)
    monkeypatch.setattr(diag, "_flush_pending_sched", spy_flush)
    for _ in range(stalled):
        # No block for the request: it is looked up again and not scheduled.
        _step(scheduler, None, allocate_slots=MagicMock(return_value=None))
    # Candidate step: looked up and allocated, but not scheduled.
    _step(scheduler, None)
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    # The load is reported finished; the next step schedules the request.
    _step(scheduler, None, kv_output=KVConnectorOutput(finished_recving={request.request_id}))
    terminal = _run_request(scheduler, request, ([1, 2, 3, 4, 5],) * max_tokens)
    return terminal.kv_transfer_params[DIAG_KEY]["sched"], calls, sum(flushed)


def _diag_warnings(caplog):
    return [
        record
        for record in caplog.records
        if record.levelno >= logging.WARNING and "patch_servingbench_diag" in record.getMessage()
    ]


@pytest.mark.parametrize(
    ("max_tokens", "stalled", "scheduled"),
    [
        # 1. Scheduled after a candidate step, one step: no later-steps group.
        (1, 0, [False, True]),
        # 2. Scheduled after a candidate step, several steps.
        (3, 0, [False, True, True, True]),
        # 3. Timed in several calls that did not schedule it, then scheduled.
        (1, 3, [False, False, False, False, True]),
    ],
    ids=["one-step", "several-steps", "several-candidate-calls"],
)
def test_scheduling_groups_split_where_the_request_is_first_scheduled(
    monkeypatch, caplog, max_tokens, stalled, scheduled
):
    # warning_once logs each message once per process: start with an empty cache.
    logger_module._print_warning_once.cache_clear()
    with caplog.at_level(logging.WARNING, logger="vllm"):
        sched, calls, flushed_out_us = _run_candidate_step_scenario(
            monkeypatch, max_tokens=max_tokens, stalled=stalled
        )

    # One entry per schedule() call that timed or scheduled the request: the
    # calls that did not schedule it, then one per step of the request.
    assert [was_scheduled for _, _, was_scheduled in calls] == scheduled
    assert all(value is None or (isinstance(value, int) and value >= 0) for value in sched), (sched, calls)
    # Calls where the request was not scheduled (waiting/stalled/candidate) are NOT
    # billed to schedule groups (their wait time belongs to queued_time, avoiding 2x
    # double-counting). The first-step group holds the first scheduled call plus its
    # out-of-schedule hashing (and trailing final-token hashing when max_tokens == 1).
    first = scheduled.index(True)
    first_outer, first_out, _ = calls[first]
    if max_tokens == 1:
        assert sum(sched[:4]) == first_outer + first_out + flushed_out_us, (sched, calls, flushed_out_us)
        assert sched[3] > 0, (sched, calls)
        # A request with one step has no later-steps group.
        assert sched[4:] == [None] * 4, (sched, calls)
    else:
        assert sum(sched[:4]) == first_outer + first_out, (sched, calls)
        assert sched[3] > 0, (sched, calls)
        # The later-steps group holds the calls after the first scheduled one plus
        # any trailing out-of-schedule block hashing flushed at _free_request.
        assert sum(sched[4:]) == sum(outer + out_us for outer, out_us, _ in calls[first + 1 :]) + flushed_out_us, (
            sched,
            calls,
            flushed_out_us,
        )
        assert sched[7] > 0, (sched, calls)
    # No remainder came out negative, so nothing was clamped and no warning was raised.
    assert _diag_warnings(caplog) == []


def test_negative_scheduling_remainder_is_clamped_and_warned_once(caplog):
    # A group is [outer, hash, lookup, alloc] in microseconds. The segments
    # of both groups below exceed the outer duration of their schedule() calls.
    groups = ([100, 60, 30, 20], [7, 5, 3, 2], [100, 10, 20, 30])
    logger_module._print_warning_once.cache_clear()

    with caplog.at_level(logging.WARNING, logger="vllm"):
        sched = [value for group in groups for value in diag._sched_group(group)]

    # Clamped to 0 both times, but warned once; an exact split stays as it is.
    assert sched == [60, 30, 20, 0, 5, 3, 2, 0, 10, 20, 30, 40]
    warnings = _diag_warnings(caplog)
    assert len(warnings) == 1
    assert "scheduling" in warnings[0].getMessage()


def test_fold_schedule_reads_only_the_requests_of_this_call():
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(request)
    accessed = []

    class Bystander:
        """A request the scheduler holds that no call timed or scheduled."""

        def __init__(self, request_id):
            self.request_id = request_id

        def __getattribute__(self, name):
            accessed.append(name)
            return super().__getattribute__(name)

    for index in range(20000):
        request_id = f"bystander-{index}"
        scheduler.requests[request_id] = Bystander(request_id)

    carrier = _run_request(scheduler, request, ([1, 2, 3, 4, 5],)).kv_transfer_params[DIAG_KEY]

    # The request of this step is folded as usual; none of the other 20000
    # requests in the scheduler is read.
    assert accessed == []
    assert len(scheduler.requests) == 20000
    assert carrier["sched"][4:] == [None] * 4
    assert all(isinstance(value, int) and value >= 0 for value in carrier["sched"][:4]), carrier["sched"]
    assert carrier["sched"][3] > 0


@pytest.mark.parametrize("scheduler_class", list(SCHEDULER_CLASSES.values()), ids=list(SCHEDULER_CLASSES))
def test_schedule_timer_is_bound_when_the_scheduler_is_constructed(scheduler_class):
    # Every scheduler class reaches the upstream Scheduler.__init__, which
    # binds the timing version; the class attribute itself stays untouched.
    scheduler = _make_scheduler(scheduler_class)

    assert getattr(scheduler.schedule, diag._WRAP_MARK, False)
    assert not getattr(scheduler_class.schedule, diag._WRAP_MARK, False)


def test_first_schedule_call_of_an_engine_is_timed():
    # No warm-up request: the step below is the engine's first schedule() call.
    scheduler = _make_scheduler(diag._SCHEDULER)
    request = create_request(request_id=1, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(request)

    carrier = _run_request(scheduler, request, ([1, 2, 3, 4, 5],)).kv_transfer_params[DIAG_KEY]

    # The first call's outer duration is credited to the first-step group:
    # "other" is not 0. A single-step request has no later-steps group.
    assert carrier["sched"][4:] == [None] * 4
    assert all(isinstance(value, int) and value >= 0 for value in carrier["sched"][:4]), carrier["sched"]
    assert carrier["sched"][3] > 0


# ---------------------------------------------------------------------------
# Carrier guards (frontend)
# ---------------------------------------------------------------------------


def test_connector_without_params_gets_a_dict_that_the_frontend_restores_to_none():
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(request)
    terminal = _run_request(scheduler, request, ([1, 2, 3, 4, 5],))
    assert set(terminal.kv_transfer_params) == {DIAG_KEY}

    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue(request.request_id)
    processor.add_request(_engine_request(request.request_id), "prompt", queue=queue)
    processor.process_outputs([terminal], 100.0, IterationStats())

    assert _collect(queue).kv_transfer_params is None
    assert terminal.kv_transfer_params is None
    assert request.request_id not in processor.request_states


def test_connector_params_keep_their_keys_and_lose_only_the_underscore_key():
    remote_params = {"remote_block_ids": [7, 8], "do_remote_prefill": True, "ascend_diag": "connector's own"}
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.request_finished_all_groups.return_value = (False, dict(remote_params))
    connector.request_finished.return_value = (False, dict(remote_params))
    scheduler = _make_scheduler(diag._SCHEDULER, connector=connector)
    request = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(request)
    terminal = _run_request(scheduler, request, ([1, 2, 3, 4, 5],))
    # P side: the connector's dict is kept and the carrier is added next to it.
    assert set(terminal.kv_transfer_params) == set(remote_params) | {DIAG_KEY, "remote_prefill_cached_tokens"}
    assert terminal.kv_transfer_params["ascend_diag"] == "connector's own"
    before = dict(terminal.kv_transfer_params)

    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue(request.request_id)
    processor.add_request(_engine_request(request.request_id), "prompt", queue=queue)
    processor.process_outputs([terminal], 100.0, IterationStats())

    expected = {key: value for key, value in before.items() if key != DIAG_KEY}
    assert _collect(queue).kv_transfer_params == expected
    assert terminal.kv_transfer_params == expected


def test_carrier_is_popped_before_an_aborted_request_is_discarded():
    processor = OutputProcessor(None, collect_stats=True)
    terminal = _terminal_output("aborted", {"v": 1})

    processed = processor.process_outputs([terminal], 100.0, IterationStats())

    assert processed.request_outputs == []
    assert processed.reqs_to_abort == []
    assert terminal.kv_transfer_params is None


def test_non_terminal_output_bytes_are_unchanged():
    def output():
        events = [EngineCoreEvent(EngineCoreEventType.QUEUED, 1.0), EngineCoreEvent(EngineCoreEventType.SCHEDULED, 2.0)]
        return EngineCoreOutput(request_id="r", new_token_ids=[1, 2, 3], events=events, prefill_stats=PrefillStats())

    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("r")
    processor.add_request(_engine_request("r"), "prompt", queue=queue)
    processed, pristine = output(), output()

    processor.process_outputs([processed], 100.0, IterationStats())

    encoder = msgspec.msgpack.Encoder()
    assert processed.kv_transfer_params is None
    assert encoder.encode(processed) == encoder.encode(pristine)
    assert _collect(queue).kv_transfer_params is None
    assert not hasattr(processor.request_states["r"], "_ascend_diag")


def test_terminal_output_stays_within_the_byte_budget():
    request_id = "chatcmpl-0123456789abcdef0123456789abcdef"

    def size(kv_transfer_params):
        output = EngineCoreOutput(
            request_id, [1, 2, 3], finish_reason=FinishReason.LENGTH, kv_transfer_params=kv_transfer_params
        )
        return len(msgspec.msgpack.encode(output)), output

    base, _ = size({"remote_prefill_cached_tokens": 37})
    with_carrier, output = size({"remote_prefill_cached_tokens": 37, DIAG_KEY: LARGE_DIAG})

    assert 0 < with_carrier - base <= 192
    # The carrier crosses the EngineCore-to-frontend codec unchanged.
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(output), type=EngineCoreOutput)
    assert decoded.kv_transfer_params[DIAG_KEY] == LARGE_DIAG


# ---------------------------------------------------------------------------
# Request-state sidecar
# ---------------------------------------------------------------------------


def test_finished_request_carries_engine_and_frontend_values():
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-7")
    processor.add_request(_engine_request("id-7", external_req_id="ext-7"), "prompt", queue=queue)
    state = processor.request_states["id-7"]
    submit_end_ts = state._ascend_frontend["submit_end_ts"]
    first, last = IterationStats(), IterationStats()
    t0 = time.time() + 10

    # First step: queued and scheduled events and the prefill cache split; no carrier yet.
    events = [EngineCoreEvent(EngineCoreEventType.QUEUED, 50.0), EngineCoreEvent(EngineCoreEventType.SCHEDULED, 51.0)]
    prefill = PrefillStats(num_local_cached_tokens=3, num_external_cached_tokens=5)
    processor.process_outputs([EngineCoreOutput("id-7", [1], events=events, prefill_stats=prefill)], t0, first)
    assert not hasattr(state, "_ascend_diag")
    processor.process_outputs([EngineCoreOutput("id-7", [2])], t0 + 0.5, IterationStats())
    # Last step: the carrier arrives with the terminal output.
    carrier = {**THREE_STEP_CARRIER, "sched": [None] * 8}
    processor.process_outputs([_terminal_output("id-7", carrier)], t0 + 0.9, last)

    assert state._ascend_diag == carrier
    # One entry per FinishedRequestStats, keyed by its index in the list; a
    # request without a parent has no child index.
    assert [finished.request_id for finished in last.finished_requests] == ["ext-7"]
    assert last._ascend_finished == {
        0: {
            "engine": carrier,
            "num_local_cached_tokens": 3,
            "num_external_cached_tokens": 5,
            "remote_prefill_cached_tokens": None,
            "first_token_latency": first.iteration_timestamp,
            "max_itl": pytest.approx(0.5),
            "queued_ts": 50.0,
            "tokenizer_time": None,
            "submit_end_ts": submit_end_ts,
            "child_index": None,
        }
    }


def test_remote_prefill_count_comes_from_the_request_state():
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-8")
    kv_transfer_params = {"do_remote_prefill": True, "remote_prefill_cached_tokens": 37}
    processor.add_request(
        _engine_request("id-8", extra_args={"kv_transfer_params": kv_transfer_params}), "prompt", queue=queue
    )
    submit_end_ts = processor.request_states["id-8"]._ascend_frontend["submit_end_ts"]
    first, last = IterationStats(), IterationStats()

    prefill = PrefillStats(num_local_cached_tokens=1)
    t0 = time.time() + 10
    processor.process_outputs([EngineCoreOutput("id-8", [1], prefill_stats=prefill)], t0, first)
    processor.process_outputs([_terminal_output("id-8", None)], t0 + 1, last)

    assert last._ascend_finished == {
        0: {
            "engine": None,
            "num_local_cached_tokens": 1,
            "num_external_cached_tokens": 0,
            "remote_prefill_cached_tokens": 37,
            "first_token_latency": first.iteration_timestamp,
            "max_itl": pytest.approx(1.0),
            "queued_ts": 0.0,
            "tokenizer_time": None,
            "submit_end_ts": submit_end_ts,
            "child_index": None,
        }
    }


def test_parallel_samples_finishing_together_keep_one_entry_each():
    # The fan-out of AsyncLLM.add_request for n > 1: one ParentRequest, one
    # child RequestState per sample, each with its own request_index.
    processor = OutputProcessor(None, collect_stats=True)
    parent = ParentRequest(_engine_request("int-5", external_req_id="ext-5", n=2))
    queue = _queue("ext-5")
    children = []
    for index in range(2):
        child_id, _ = parent.get_child_info(index)
        processor.add_request(_engine_request(child_id, external_req_id="ext-5"), "prompt", parent, index, queue=queue)
        children.append(child_id)
    processor.add_request(_engine_request("id-6"), "prompt")
    last = IterationStats()

    outputs = [_terminal_output("id-6", None)] + [
        _terminal_output(child_id, {"v": 1, "child": index}) for index, child_id in enumerate(children)
    ]
    processor.process_outputs(outputs, time.time() + 10, last)

    assert [finished.request_id for finished in last.finished_requests] == ["id-6", "ext-5", "ext-5"]
    entries = last._ascend_finished
    # The key of an entry is the index of its FinishedRequestStats.
    assert sorted(entries) == [0, 1, 2]
    assert [entries[index]["child_index"] for index in sorted(entries)] == [None, 0, 1]
    # Each child keeps its own carrier; the later one does not overwrite the earlier one.
    assert [entries[index]["engine"]["child"] for index in (1, 2)] == [0, 1]


def test_stop_string_completed_request_has_no_engine_data_and_drops_the_late_carrier():
    # Token 4 completes the stop string, so the frontend finishes the request
    # before EngineCore sends its terminal output.
    tokenizer = _SlowTokenizer({1: "a", 2: "b", 3: "c", 4: " STOP"})
    processor = OutputProcessor(tokenizer, collect_stats=True)
    queue = _queue("id-9")
    processor.add_request(_engine_request("id-9", detokenize=True, stop=["STOP"], max_tokens=8), "prompt", queue=queue)
    first, last = IterationStats(), IterationStats()

    processor.process_outputs([EngineCoreOutput("id-9", [2, 3])], time.time() + 10, first)
    processed = processor.process_outputs([EngineCoreOutput("id-9", [4])], time.time() + 11, last)

    assert processed.reqs_to_abort == ["id-9"]
    assert _collect(queue).finished
    assert last.finished_requests[0].finish_reason == FinishReason.STOP
    assert set(last._ascend_finished) == {0}
    assert last._ascend_finished[0]["engine"] is None
    # The terminal output of the aborted request arrives one step later.
    terminal = _terminal_output("id-9", {"v": 1})
    assert processor.process_outputs([terminal], time.time() + 12, IterationStats()).request_outputs == []
    assert terminal.kv_transfer_params is None


def test_finished_request_without_stats_collection_gets_no_entry_and_reports_nothing(caplog):
    # vLLM hands ``None`` as ``iteration_stats`` when it does not collect
    # stats (``--disable-log-stats``). The finished-request wrap then records
    # nothing, reports nothing and leaves the upstream return value as it is.
    processor = OutputProcessor(None, collect_stats=False)
    queue = _queue("id-12")
    processor.add_request(_engine_request("id-12"), "prompt", queue=queue)
    state = processor.request_states["id-12"]
    wrapped = OutputProcessor._update_stats_from_finished

    assert wrapped(processor, state, FinishReason.LENGTH, None) == wrapped.__wrapped__(
        processor, state, FinishReason.LENGTH, None
    )
    with caplog.at_level(logging.WARNING, logger="vllm"):
        processor.process_outputs([_terminal_output("id-12", {"v": 1})], time.time() + 10, None)

    assert _collect(queue).finished
    assert [record for record in caplog.records if "patch_servingbench_diag" in record.getMessage()] == []


def test_carrier_is_popped_when_the_timestamp_is_passed_by_keyword():
    # vllm/v1/engine/llm_engine.py calls process_outputs with
    # ``engine_core_timestamp`` as a keyword argument.
    processor = OutputProcessor(None, collect_stats=True)
    terminal = _terminal_output("id-13", {"v": 1})
    queue = _queue("id-13")
    processor.add_request(_engine_request("id-13"), "prompt", queue=queue)
    last = IterationStats()

    processor.process_outputs([terminal], engine_core_timestamp=100.0, iteration_stats=last)

    assert terminal.kv_transfer_params is None
    assert _collect(queue).kv_transfer_params is None
    assert last._ascend_finished[0]["engine"] == {"v": 1}


class _Renderer(BaseRenderer):
    def render_messages(self, messages, params):
        return [], {"prompt": "rendered"}


def test_renderer_entries_write_tokenizer_time_into_engine_inputs():
    renderer = _Renderer.__new__(_Renderer)

    async def tokenize(prompts, params):
        await asyncio.sleep(0.001)
        return [{"prompt_token_ids": [1, 2], **prompt} for prompt in prompts]

    async def process_for_engine(prompt, arrival_time, **kwargs):
        return {"type": "token", "arrival_time": arrival_time}

    renderer.tokenize_prompts_async = tokenize
    renderer.process_for_engine_async = process_for_engine
    tok_params = TokenizeParams(max_total_tokens=None)

    completions = asyncio.run(renderer.render_cmpl_async([{"prompt": "hello"}], tok_params))
    chat = asyncio.run(renderer.render_chat_async([[{"role": "user", "content": "hi"}]], ChatParams(), tok_params))
    reused = asyncio.run(renderer.render_cmpl_async([{"prompt_token_ids": [1, 2, 3]}], tok_params))

    assert len(completions) == 1 and 0 < completions[0]["tokenizer_time"] < 1
    assert len(chat[1]) == 1 and 0 < chat[1][0]["tokenizer_time"] < 1
    # Prompt token ids forwarded for reuse are not tokenized again: the value is 0.
    assert reused[0]["tokenizer_time"] == 0.0


def _async_llm():
    """A real ``AsyncLLM.add_request`` over a real ``OutputProcessor``.

    The input processor and the EngineCore client are stand-ins: they need a
    model and a separate process.
    """
    engine = AsyncLLM.__new__(AsyncLLM)
    engine.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(kv_sharing_fast_prefill=False))
    engine.model_config = SimpleNamespace(is_encoder_decoder=False)
    engine.observability_config = SimpleNamespace(otlp_traces_endpoint=None)
    engine.log_requests = False
    engine.logger_manager = None
    engine.output_handler = None
    # No output handler task: it would poll the absent EngineCore.
    engine._run_output_handler = lambda: None
    engine.check_admission = lambda *args, **kwargs: None
    engine.output_processor = OutputProcessor(None, collect_stats=True)
    added = []

    async def add_request_async(request):
        added.append(request.request_id)

    engine.engine_core = SimpleNamespace(
        resources=SimpleNamespace(engine_dead=False),
        add_request_async=add_request_async,
        shutdown=lambda timeout=None: None,
    )

    def process_inputs(request_id, prompt, params, **kwargs):
        return EngineCoreRequest(
            request_id=request_id,
            prompt_token_ids=[1, 2, 3],
            mm_features=None,
            sampling_params=params.clone(),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )

    async def process_inputs_async(*args, **kwargs):
        return process_inputs(*args, **kwargs)

    async def supported_tasks():
        return ()

    engine.get_supported_tasks = supported_tasks
    engine.input_processor = SimpleNamespace(
        process_inputs=process_inputs,
        process_inputs_async=process_inputs_async,
        assign_request_id=InputProcessor.assign_request_id,
    )
    return engine


def _tokenizer_times(engine):
    states = engine.output_processor.request_states.values()
    return {state.external_req_id: state._ascend_frontend.get("tokenizer_time") for state in states}


def test_tokenizer_time_follows_the_engine_input():
    # What the renderer entries hand over: a rendered EngineInput with the key.
    rendered = tokens_input([1, 2, 3])
    rendered["tokenizer_time"] = 0.25
    # The D-side reuse path (online_renderer.py) builds its input with
    # tokens_input() alone: rendered, but never tokenized.
    reused = tokens_input([1, 2, 3])
    params = SamplingParams(detokenize=False)
    engine = _async_llm()

    for request_id, prompt in (("rendered", rendered), ("reused", reused), ("raw", {"prompt": "hello"})):
        asyncio.run(asyncio.wait_for(engine.add_request(request_id, prompt, params), timeout=60))
    # Both samples of an n > 1 request share the prompt and its tokenizer time.
    asyncio.run(
        asyncio.wait_for(engine.add_request("pair", rendered, SamplingParams(detokenize=False, n=2)), timeout=60)
    )

    states = engine.output_processor.request_states
    # A rendered EngineInput takes the key's value, or 0.0 without the key;
    # anything else did not go through a renderer entry: None.
    assert _tokenizer_times(engine) == {"pair": 0.25, "raw": None, "rendered": 0.25, "reused": 0.0}
    # Both samples of an n > 1 request share the prompt and its tokenizer time.
    pair = [state for state in states.values() if state.external_req_id == "pair"]
    assert len(states) == 5
    assert [state._ascend_frontend["tokenizer_time"] for state in pair] == [0.25, 0.25]

    # The finished request carries the reused path's 0.0.
    (reused_state,) = [
        state for state in engine.output_processor.request_states.values() if state.external_req_id == "reused"
    ]
    last = IterationStats()
    engine.output_processor.process_outputs([_terminal_output(reused_state.request_id, None)], time.time() + 10, last)
    assert last._ascend_finished[0]["tokenizer_time"] == 0.0


class _RawRequest:
    """The least a request offers to ``with_cancellation``: it never disconnects."""

    async def receive(self):
        await asyncio.Event().wait()


@pytest.mark.parametrize("layout", ["non-streaming", "streaming"])
def test_tokenizer_time_reaches_the_request_state_in_both_serving_layouts(layout):
    rendered = tokens_input([1, 2, 3])
    rendered["tokenizer_time"] = 0.25
    params = SamplingParams(detokenize=False)

    async def run():
        engine = _async_llm()
        caller = asyncio.current_task()

        @with_cancellation
        async def handler(*args, **kwargs):
            # Non-streaming: with_cancellation runs the handler, and with it
            # the engine's generate(), in a task of its own.
            assert asyncio.current_task() is not caller
            return await engine.add_request(layout, rendered, params)

        async def body():
            # Streaming: the handler returns a generator; the response body
            # is consumed in another task, which starts generate() there.
            yield await engine.add_request(layout, rendered, params)

        if layout == "non-streaming":
            await handler(None, _RawRequest())
        else:

            async def respond():
                async for _ in body():
                    pass

            await asyncio.create_task(respond())
        return _tokenizer_times(engine)

    # The handoff is made inside AsyncLLM.add_request itself, so it holds
    # whichever task runs the call.
    assert asyncio.run(asyncio.wait_for(run(), timeout=60)) == {layout: 0.25}


def test_tokenizer_time_handoff_stays_with_its_own_add_request_call():
    async def run():
        engine = _async_llm()
        gate, held = asyncio.Event(), asyncio.Event()

        async def supported_tasks():
            # Holds only the first call that asks, before its input processing.
            if not held.is_set():
                held.set()
                await gate.wait()
            return ()

        engine.get_supported_tasks = supported_tasks
        first, second = tokens_input([1]), tokens_input([2])
        first["tokenizer_time"], second["tokenizer_time"] = 0.1, 0.2
        params = SamplingParams(detokenize=False)
        pending = asyncio.create_task(engine.add_request("first", first, params))
        await held.wait()

        # A second call runs in the enclosing task, as the enqueue of a
        # streaming response does, while the first call is still held.
        await engine.add_request("second", second, params)
        gate.set()
        await pending
        return _tokenizer_times(engine)

    # The pending call's value is not handed to the second call, nor the other way round.
    assert asyncio.run(asyncio.wait_for(run(), timeout=60)) == {"first": 0.1, "second": 0.2}


def test_tokenizer_time_handoff_ends_with_the_add_request_call():
    rendered = tokens_input([1])
    rendered["tokenizer_time"] = 0.25
    params = SamplingParams(detokenize=False)

    async def run():
        engine = _async_llm()
        spawned, released = [], asyncio.Event()

        async def later():
            # A task started inside the call, as the streaming-input path
            # starts handle_inputs(); it adds its request once the call is over.
            await released.wait()
            engine.output_processor.add_request(_engine_request("spawned-inside"), "prompt")

        async def supported_tasks():
            if not spawned:
                spawned.append(asyncio.create_task(later()))
            return ()

        engine.get_supported_tasks = supported_tasks
        await engine.add_request("added", rendered, params)
        released.set()
        await asyncio.gather(*spawned)
        # Same task, after the call: nothing is handed over any more.
        engine.output_processor.add_request(_engine_request("after-call"), "prompt")

        def failing(*args, **kwargs):
            raise RuntimeError("input processing failed")

        engine.input_processor.process_inputs = failing
        with pytest.raises(RuntimeError, match="input processing failed"):
            await engine.add_request("failed", rendered, params)
        # The call raised: its handoff is cleared all the same.
        engine.output_processor.add_request(_engine_request("after-failure"), "prompt")
        return engine.output_processor

    states = asyncio.run(asyncio.wait_for(run(), timeout=60)).request_states
    # AsyncLLM.assign_request_id() gave the request its own id; look it up by the external one.
    (added,) = [state for state in states.values() if state.external_req_id == "added"]
    assert added._ascend_frontend.get("tokenizer_time") == 0.25
    others = ("spawned-inside", "after-call", "after-failure")
    assert [states[name]._ascend_frontend.get("tokenizer_time") for name in others] == [None] * 3


# ---------------------------------------------------------------------------
# Failures inside the wraps are no-ops
# ---------------------------------------------------------------------------


def _boom(*args, **kwargs):
    raise RuntimeError("diag failure")


def test_engine_core_wraps_fail_open(monkeypatch):
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(request)
    monkeypatch.setattr(diag, "_fold_schedule", _boom)
    # A wrap holds its step from the mount: the wrap of update_from_output is mounted again
    # around the upstream method with a step that fails.
    monkeypatch.setattr(
        diag._SCHEDULER,
        "update_from_output",
        diag._guarded(_boom, diag._SCHEDULER.update_from_output.__wrapped__),
    )

    terminal = _run_request(scheduler, request, ([1, 2, 3, 4, 5],))

    assert terminal.finish_reason == FinishReason.LENGTH
    assert not hasattr(request, "_ascend_first")
    assert terminal.kv_transfer_params[DIAG_KEY]["first"] == [None] * 5

    monkeypatch.setattr(diag, "_build_diag", _boom)
    other = create_request(request_id=3, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(other)
    assert _run_request(scheduler, other, ([1, 2, 3, 4, 5],)).kv_transfer_params is None


def test_frontend_wraps_fail_open(monkeypatch, caplog):
    # A wrap holds its step from the mount: the two frontend wraps are mounted again around
    # the upstream methods with a step that fails.
    for name, after in (("process_outputs", False), ("_update_stats_from_finished", True)):
        monkeypatch.setattr(
            OutputProcessor, name, diag._guarded(_boom, getattr(OutputProcessor, name).__wrapped__, after=after)
        )
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-11")
    processor.add_request(_engine_request("id-11"), "prompt", queue=queue)
    last = IterationStats()
    logger_module._print_error_once.cache_clear()

    with caplog.at_level(logging.WARNING, logger="vllm"):
        processor.process_outputs([_terminal_output("id-11", {"v": 1})], time.time() + 10, last)

    assert len(last.finished_requests) == 1
    assert _collect(queue).finished
    assert [
        message.split(" failed ", 1)[0].split("patch_servingbench_diag: ", 1)[1] for message in _diag_reports(caplog)
    ] == [
        "OutputProcessor.process_outputs",
        "OutputProcessor._update_stats_from_finished",
    ]


def test_original_exceptions_still_propagate():
    processor = OutputProcessor(None, collect_stats=True)
    with pytest.raises(AttributeError):
        processor.add_request(object(), "prompt")
    assert processor.request_states == {}

    renderer = _Renderer.__new__(_Renderer)
    renderer.tokenize_prompts_async = _boom
    with pytest.raises(RuntimeError, match="diag failure"):
        asyncio.run(renderer.render_cmpl_async([{"prompt": "hello"}], TokenizeParams(max_total_tokens=None)))


# ---------------------------------------------------------------------------
# The wraps are in effect in a fresh process that mounts the platform patches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_default_scheduler_classes_are_covered_in_a_fresh_process(async_scheduling):
    # A new interpreter mounts the platform patches the way the EngineCore
    # process does, then runs a request on the scheduler vLLM selects by default.
    code = (
        "import json; import tests.ut.conftest; "
        "from vllm_ascend.utils import adapt_patch; adapt_patch(is_global_patch=True); "
        "import tests.ut.patch.platform.test_patch_servingbench_diag as t; "
        f"print(json.dumps(t._default_scheduler_lifecycle({async_scheduling})))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=600)

    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    sched = outcome["diag"].pop("sched")
    assert outcome == {
        "scheduler": "AsyncScheduler" if async_scheduling else "BalanceScheduler",
        "finish_reason": "length",
        "diag": THREE_STEP_CARRIER,
    }
    assert all(isinstance(value, int) and value >= 0 for value in sched)


# ---------------------------------------------------------------------------
# Start-up: one summary line, and an upstream shape the wraps do not know never raises
# ---------------------------------------------------------------------------


def _diag_reports(caplog):
    return [record.getMessage() for record in caplog.records if "patch_servingbench_diag:" in record.getMessage()]


def _mount_lines(caplog):
    return [
        (record.levelno, record.getMessage()) for record in caplog.records if "item=patch.mounts" in record.getMessage()
    ]


def test_the_mount_inventory_logs_one_ok_line(caplog):
    with caplog.at_level(logging.INFO, logger="vllm"):
        diag._mount_all()

    # 14 class attributes carry the mark; ``schedule`` is bound on instances and is not counted.
    assert _mount_lines(caplog) == [
        (logging.INFO, "ascend_diag_selfcheck item=patch.mounts result=ok mounted=14 expected=14")
    ]


def test_a_wrap_that_cannot_be_mounted_is_named_in_the_summary_line(monkeypatch, caplog):
    class _WithoutTheMethod:
        pass

    # A target upstream no longer has: that wrap is reported, every other wrap is mounted as usual.
    rows = (*diag.MOUNTS, ("B", _WithoutTheMethod, "add_request", diag._wrap_add_request))
    monkeypatch.setattr(diag, "MOUNTS", rows)
    logger_module._print_error_once.cache_clear()
    with caplog.at_level(logging.INFO, logger="vllm"):
        diag._mount_all()

    assert _mount_lines(caplog) == [
        (
            logging.ERROR,
            "ascend_diag_selfcheck item=patch.mounts result=missing mounted=14 expected=15 "
            "missing=_WithoutTheMethod.add_request",
        )
    ]
    assert len(_diag_reports(caplog)) == 1


def test_importing_the_patch_with_a_changed_upstream_signature_mounts_every_wrap(monkeypatch):
    # Upstream renamed a parameter of update_from_output. The import neither raises
    # nor holds back the other wraps; the one on the changed method is mounted too.
    upstream = diag._SCHEDULER.__dict__["update_from_output"].__wrapped__
    monkeypatch.setattr(diag._SCHEDULER, "update_from_output", lambda self, scheduler_output, runner_output: None)
    try:
        importlib.reload(diag)
        assert getattr(diag._SCHEDULER.update_from_output, diag._WRAP_MARK, False)
        assert getattr(OutputProcessor.add_request, diag._WRAP_MARK, False)
    finally:
        monkeypatch.setattr(diag._SCHEDULER, "update_from_output", upstream)
        importlib.reload(diag)
    assert diag._SCHEDULER.update_from_output.__wrapped__ is upstream


def test_a_call_shape_the_wrap_does_not_know_is_reported_once_and_passed_through(caplog):
    # The wrap of update_from_output reads the model runner output at position 1 or by
    # its keyword. A call that passes neither still reaches the original with its
    # arguments unchanged; the diagnostics of that call are skipped and reported once.
    calls = []

    def original(self, scheduler_output, runner_output):
        calls.append((scheduler_output, runner_output))

    wrapped = diag._guarded(diag._accumulate_step, original)
    scheduler_output, runner_output = object(), object()
    logger_module._print_error_once.cache_clear()
    with caplog.at_level(logging.WARNING, logger="vllm"):
        wrapped(None, scheduler_output, runner_output=runner_output)
        wrapped(None, scheduler_output=scheduler_output, runner_output=runner_output)

    assert calls == [(scheduler_output, runner_output)] * 2
    assert [message.split(" failed ", 1)[1] for message in _diag_reports(caplog)] == [
        "(KeyError); its diagnostics are skipped for this call."
    ]


@pytest.mark.parametrize(
    "call",
    [
        lambda processor, state, stats: processor._update_stats_from_finished(state, FinishReason.LENGTH, stats),
        lambda processor, state, stats: processor._update_stats_from_finished(
            state, FinishReason.LENGTH, iteration_stats=stats
        ),
        lambda processor, state, stats: processor._update_stats_from_finished(
            req_state=state, finish_reason=FinishReason.LENGTH, iteration_stats=stats
        ),
    ],
    ids=["all positional", "third by keyword", "all by keyword"],
)
def test_finished_request_entry_is_found_under_positional_and_keyword_calls(caplog, call):
    # vLLM v0.35.0 passes the three arguments by position. The entry is recorded, and
    # nothing is reported, when the wrap receives them by keyword as well.
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-14")
    processor.add_request(_engine_request("id-14"), "prompt", queue=queue)
    state = processor.request_states["id-14"]
    stats = IterationStats()
    logger_module._print_error_once.cache_clear()

    with caplog.at_level(logging.WARNING, logger="vllm"):
        call(processor, state, stats)

    assert len(stats.finished_requests) == 1
    assert list(stats._ascend_finished) == [0]
    assert _diag_reports(caplog) == []


# ---------------------------------------------------------------------------
# F-01, F-04, F-09 and the clock of tokenizer_time
# ---------------------------------------------------------------------------


class _SlottedManager:
    """A ``KVCacheManager`` as it would be with ``__slots__``: its instances have no ``__dict__``."""

    __slots__ = ()

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        time.sleep(0.02)
        return ("blocks", 3, 0)

    def get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
        return (*self.get_computed_blocks(request, max_cache_hit_length), False)

    def allocate_slots(self, request, num_new_tokens):
        return "slots"


def test_hash_lookup_and_alloc_timing_need_no_instance_dictionary():
    # The mark that keeps the nested lookup from being timed twice is a context
    # variable, not an attribute of the manager; the request is found by position or
    # by keyword.
    manager = _SlottedManager()
    request = SimpleNamespace()
    for method, make in (
        ("get_computed_blocks", diag._make_timed(1, reentrant=True)),
        ("get_computed_blocks_for_connector", diag._make_timed(1, reentrant=True)),
        ("allocate_slots", diag._make_timed(2)),
    ):
        setattr(_SlottedManager, method, make(getattr(_SlottedManager, method)))
    timed = []
    token = diag._TIMED.set(timed)
    try:
        assert manager.get_computed_blocks_for_connector(request) == ("blocks", 3, 0, False)
        assert manager.allocate_slots(request=request, num_new_tokens=3) == "slots"
    finally:
        diag._TIMED.reset(token)

    block_hash, lookup, alloc = request._ascend_sched_pending
    assert block_hash == 0
    # The connector entry delegates to get_computed_blocks: 20 ms once, not twice.
    assert 10_000 < lookup < 35_000
    assert alloc >= 0
    assert timed == [request, request]


def test_the_timed_wraps_report_a_failure_and_still_return_the_result(caplog):
    # No request at all: the duration is not credited, the failure is reported once,
    # and the original's result comes back.
    calls = []

    def allocate_slots(self, request, num_new_tokens):
        calls.append((request, num_new_tokens))
        return "slots"

    wrapped = diag._make_timed(2)(allocate_slots)
    logger_module._print_error_once.cache_clear()
    with caplog.at_level(logging.WARNING, logger="vllm"):
        assert wrapped(_SlottedManager(), object(), 3) == "slots"
        assert wrapped(_SlottedManager(), object(), 3) == "slots"

    assert len(calls) == 2
    assert len(_diag_reports(caplog)) == 1


def test_terminal_injection_copies_the_connector_params_instead_of_changing_them():
    connector_params = {"remote_block_ids": [7, 8]}
    request = SimpleNamespace()

    def free_request(self, request):
        return connector_params

    terminal_params = diag._wrap_free_request(free_request)(None, request)

    assert terminal_params.pop(DIAG_KEY) == diag._build_diag(request)
    assert terminal_params == {"remote_block_ids": [7, 8]}
    assert connector_params == {"remote_block_ids": [7, 8]}
    # Without connector params the carrier gets a dict of its own.
    assert set(diag._wrap_free_request(lambda self, request: None)(None, request)) == {DIAG_KEY}
    # vLLM's (kv_transfer_params, ec_transfer_params) keeps its shape.
    assert diag._wrap_free_request(lambda self, request: (connector_params, "ec"))(None, request) == (
        {**connector_params, DIAG_KEY: diag._build_diag(request)},
        "ec",
    )


def test_connector_params_of_a_finished_request_are_not_changed_in_place():
    remote_params = {"remote_block_ids": [7, 8], "do_remote_prefill": True}
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.request_finished_all_groups.return_value = (False, dict(remote_params))
    connector.request_finished.return_value = (False, dict(remote_params))
    scheduler = _make_scheduler(diag._SCHEDULER, connector=connector)
    request = create_request(request_id=2, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(request)

    terminal = _run_request(scheduler, request, ([1, 2, 3, 4, 5],))

    assert DIAG_KEY in terminal.kv_transfer_params
    assert terminal.kv_transfer_params["remote_block_ids"] == [7, 8]
    assert connector.request_finished_all_groups.return_value[1] == remote_params
    assert connector.request_finished.return_value[1] == remote_params


def test_a_first_step_of_zero_microseconds_is_a_timed_step(caplog):
    # Zero is a measured duration, not a missing one.
    scheduler = _make_scheduler(diag._SCHEDULER)
    carriers = []
    with caplog.at_level(logging.WARNING, logger="vllm"):
        for request_id in range(1, 7):
            request = create_request(request_id=request_id, num_tokens=8, max_tokens=1, block_size=BLOCK_SIZE)
            scheduler.add_request(request)
            carriers.append(_run_request(scheduler, request, ([0, 0, 0, 0, 0],)).kv_transfer_params[DIAG_KEY])

    assert [carrier["first"] for carrier in carriers] == [[0] * 5] * 6
    assert [record.getMessage() for record in caplog.records if "ascend_diag_selfcheck" in record.getMessage()] == []


def test_tokenizer_time_is_taken_from_the_clock_of_submit_end_ts(monkeypatch):
    # The two are compared downstream. A tokenizer_time taken from another clock than
    # the monotonic one of submit_end_ts can make that difference negative.
    monkeypatch.setattr(time, "perf_counter", lambda: 1_000_000.0)
    renderer = _Renderer.__new__(_Renderer)

    async def tokenize(prompts, params):
        await asyncio.sleep(0.001)
        return [{"prompt_token_ids": [1, 2], **prompt} for prompt in prompts]

    renderer.tokenize_prompts_async = tokenize

    async def process_for_engine(prompt, arrival_time, **kwargs):
        return {"type": "token", "arrival_time": arrival_time}

    renderer.process_for_engine_async = process_for_engine

    completions = asyncio.run(renderer.render_cmpl_async([{"prompt": "hello"}], TokenizeParams(max_total_tokens=None)))

    assert 0 < completions[0]["tokenizer_time"] < 1


# ---------------------------------------------------------------------------
# process_outputs: one pass over the outputs
# ---------------------------------------------------------------------------


class _UnreadableOutput:
    @property
    def kv_transfer_params(self):
        raise RuntimeError("unreadable output")


def test_a_failure_on_one_output_does_not_leave_the_carrier_on_the_others():
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-15")
    processor.add_request(_engine_request("id-15"), "prompt", queue=queue)
    terminal = _terminal_output("id-15", {"v": 1})

    diag._unwrap(processor, ([_UnreadableOutput(), terminal], 100.0), {})

    assert terminal.kv_transfer_params is None
    assert processor.request_states["id-15"]._ascend_diag == {"v": 1}


def test_an_output_without_a_dict_keeps_its_kv_transfer_params():
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-16")
    processor.add_request(_engine_request("id-16"), "prompt", queue=queue)
    output = EngineCoreOutput(request_id="id-16", new_token_ids=[1], kv_transfer_params=None)
    output.kv_transfer_params = ["the connector's own value"]

    diag._unwrap(processor, ([output], 100.0), {})

    assert output.kv_transfer_params == ["the connector's own value"]


# ---------------------------------------------------------------------------
# max_itl: a frame without output has no interval
# ---------------------------------------------------------------------------


def test_an_empty_terminal_frame_is_not_an_inter_token_interval():
    # EngineCore can end a request with a frame that carries no token, for example a
    # FinishReason.ERROR raised between two steps. The wait for that frame is not an
    # inter-token latency, so it does not reach max_itl.
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-17")
    processor.add_request(_engine_request("id-17"), "prompt", queue=queue)
    t0 = time.time() + 10
    processor.process_outputs([EngineCoreOutput("id-17", [1])], t0, IterationStats())
    processor.process_outputs([EngineCoreOutput("id-17", [2])], t0 + 0.5, IterationStats())
    last = IterationStats()

    processor.process_outputs([EngineCoreOutput("id-17", [], finish_reason=FinishReason.ERROR)], t0 + 30, last)

    assert last.finished_requests[0].finish_reason == FinishReason.ERROR
    assert last._ascend_finished[0]["max_itl"] == pytest.approx(0.5)
