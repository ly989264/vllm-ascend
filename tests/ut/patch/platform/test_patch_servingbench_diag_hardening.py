#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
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
"""Hardening of ``patch_servingbench_diag`` after the adversarial review of issue #42 (batch F1).

Every test here failed on ``build/servingbench-diag`` @ f3473b508d and passes with the fixes of that batch:

* ``process_outputs`` called without ``engine_core_timestamp`` (every parameter after the outputs is optional
  in vLLM v0.35.0) made the wrap fail before it stripped the carrier: ``_ascend_diag`` stayed in
  ``kv_transfer_params`` and reached the client;
* the carrier of every output is stripped before anything else is done with the outputs;
* ``_update_stats_from_finished`` without ``iteration_stats`` is no report;
* ``tokenizer_time``: a prompt iterator the renderer consumed is not mistaken for a batch of reused token
  ids, and the engine inputs of one batch carry one reading of the clock;
* a step without sampled tokens counts no token;
* a ``schedule()`` that raises leaves no timed segment behind for the next call.

Guards the rework of the same review:

* the outputs of one batch are read twice (every carrier stripped first, then the request states): a
  one-shot iterator is materialized, so the second pass still sees them;
* a params dict that carried no carrier is not rewritten to ``None``;
* the cleanup of a ``schedule()`` that raised drops a pending segment of a request that refuses the
  deletion quietly.

Guards the second rework of the same review:

* the wrap of ``process_outputs`` hands the original call the outputs it materialized itself: a one-shot
  iterator is read once for the diagnostics and once by the original, which still sees every output of
  it (no request finished and no output reached its queue when the original got the spent iterator).

The scheduler, processor and renderer stand-ins are those of ``test_patch_servingbench_diag``.
"""

from __future__ import annotations

import asyncio
import logging
import time

import pytest
import vllm.logger as logger_module
from vllm.renderers.params import TokenizeParams
from vllm.v1.engine import FinishReason
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.stats import IterationStats

import vllm_ascend.patch.platform.patch_servingbench_diag as diag
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request
from tests.ut.patch.platform.test_patch_servingbench_diag import (
    BLOCK_SIZE,
    DIAG_KEY,
    _collect,
    _diag_reports,
    _engine_request,
    _make_scheduler,
    _queue,
    _Renderer,
    _StepOutput,
    _terminal_output,
    _warm_up,
)

# ---- the carrier never leaks ----------------------------------------------------------------------------------


def test_arg_returns_the_default_of_an_omitted_parameter_and_still_requires_the_others():
    assert diag._arg((), {}, 1, "engine_core_timestamp", default=None) is None
    assert diag._arg((10.0,), {}, 0, "engine_core_timestamp", default=None) == 10.0
    assert diag._arg((), {"engine_core_timestamp": 5.0}, 1, "engine_core_timestamp", default=None) == 5.0
    with pytest.raises(KeyError):
        diag._arg((), {}, 1, "engine_core_timestamp")  # no default: a missing parameter is a reportable failure
    with pytest.raises(KeyError):
        diag._arg((), {}, 0, "engine_core_outputs")


def test_the_carrier_is_stripped_when_process_outputs_is_called_without_a_timestamp(caplog):
    """``engine_core_timestamp`` is optional in vLLM v0.35.0. The wrap read it without a default, failed on
    the ``KeyError`` before stripping anything, and the carrier of every output reached the client."""
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-20")
    processor.add_request(_engine_request("id-20"), "prompt", queue=queue)
    terminal = _terminal_output("id-20", {"v": 1})
    logger_module._print_error_once.cache_clear()

    with caplog.at_level(logging.WARNING, logger="vllm"):
        processor.process_outputs([terminal])

    assert terminal.kv_transfer_params is None
    assert _collect(queue).kv_transfer_params is None  # nothing of the carrier reaches the client
    assert _diag_reports(caplog) == []


def test_the_carrier_is_stripped_before_the_sidecar_of_a_request_state_is_read():
    """Whatever fails on a request state later in the wrap, the carriers of the whole batch are gone first.
    The sidecar of the first output cannot be read; the second output loses its carrier all the same."""

    class _UnreadableStats:
        @property
        def stats(self):
            raise RuntimeError("stats unreadable")

    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-22")
    processor.add_request(_engine_request("id-22"), "prompt", queue=queue)
    processor.request_states["id-21"] = _UnreadableStats()
    first = _terminal_output("id-21", {"v": 1})
    second = _terminal_output("id-22", {"v": 2})

    diag._unwrap(processor, ([first, second], 100.0), {})

    assert first.kv_transfer_params is None and DIAG_KEY not in (first.kv_transfer_params or {})
    assert second.kv_transfer_params is None
    assert processor.request_states["id-22"]._ascend_diag == {"v": 2}


def test_a_finished_request_without_iteration_stats_is_no_report(caplog):
    processor = OutputProcessor(None, collect_stats=True)
    queue = _queue("id-23")
    processor.add_request(_engine_request("id-23"), "prompt", queue=queue)
    logger_module._print_error_once.cache_clear()

    with caplog.at_level(logging.WARNING, logger="vllm"):
        diag._record_finished(processor, (processor.request_states["id-23"], FinishReason.LENGTH), {})

    assert _diag_reports(caplog) == []


# ---- tokenizer_time -------------------------------------------------------------------------------------------


def _renderer_with_tokenizer(sleep=0.001):
    renderer = _Renderer.__new__(_Renderer)

    async def tokenize(prompts, params):
        await asyncio.sleep(sleep)
        return [{"prompt_token_ids": [1, 2], **prompt} for prompt in prompts]

    async def process_for_engine(prompt, arrival_time, **kwargs):
        return {"type": "token", "arrival_time": arrival_time}

    renderer.tokenize_prompts_async = tokenize
    renderer.process_for_engine_async = process_for_engine
    return renderer


def test_a_prompt_iterator_the_renderer_consumed_is_not_a_batch_of_reused_token_ids():
    """The reuse check ran ``all(...)`` over the prompts after the renderer consumed them. An iterator is
    exhausted by then, ``all`` of nothing is true, and the batch of text prompts got a ``tokenizer_time``
    of 0.0 although it was tokenized."""
    seen = []

    async def render(self, prompts, params):
        seen.extend(prompts)  # the renderer consumes what it was given
        await asyncio.sleep(0.001)
        return [{"type": "token"} for _ in seen]

    wrapped = diag._make_render_async(render, "prompts", lambda result: result)

    engine_inputs = asyncio.run(wrapped(None, iter([{"prompt": "hello"}]), None))

    assert seen == [{"prompt": "hello"}]
    assert 0 < engine_inputs[0]["tokenizer_time"] < 1


def test_the_engine_inputs_of_one_batch_carry_one_reading_of_the_clock():
    renderer = _renderer_with_tokenizer()
    prompts = [{"prompt": "a"}, {"prompt": "b"}, {"prompt": "c"}]

    completions = asyncio.run(renderer.render_cmpl_async(prompts, TokenizeParams(max_total_tokens=None)))

    times = [completion["tokenizer_time"] for completion in completions]
    assert len(times) == 3 and 0 < times[0] < 1
    assert len(set(times)) == 1


def test_a_batch_of_reused_token_ids_still_writes_zero():
    """The reuse rule itself is unchanged: prompts that carry token ids are not tokenized again."""
    renderer = _renderer_with_tokenizer()

    reused = asyncio.run(
        renderer.render_cmpl_async([{"prompt_token_ids": [1, 2, 3]}], TokenizeParams(max_total_tokens=None))
    )

    assert reused[0]["tokenizer_time"] == 0.0


# ---- the later-steps bucket -----------------------------------------------------------------------------------


def test_a_step_without_sampled_tokens_counts_no_token():
    """The placeholder of a request that sampled nothing in a step (a pooling model, vLLM v0.35.0
    ``ModelRunnerOutput``) counted as one token."""
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=3, block_size=BLOCK_SIZE)
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()

    def output(sampled):
        return _StepOutput(
            req_ids=[request.request_id],
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            ascend_step_us=[1, 2, 3, 4, None],
        )

    diag._accumulate_step(scheduler, (scheduler_output, output([[1000]])), {})
    diag._accumulate_step(scheduler, (scheduler_output, output([None])), {})

    assert request._ascend_rest["steps"] == 1
    assert request._ascend_rest["tokens"] == 0
    assert request._ascend_rest["forward"] == 2  # the stage durations of the step are still added


# ---- schedule() that raises -----------------------------------------------------------------------------------


def test_a_schedule_call_that_raises_leaves_no_timed_segment_for_the_next_call(monkeypatch):
    """The hash, lookup and alloc durations a call timed before the scheduler raised belong to no step. They
    stayed on the request and the next call folded them into its own group."""
    real_schedule = diag._SCHEDULER.schedule
    fail_next = []

    def slow_lookup(self, request, max_cache_hit_length=None):
        time.sleep(0.05)
        return (0, 0)

    def flaky(self, *args, **kwargs):
        if not fail_next:
            return real_schedule(self, *args, **kwargs)
        fail_next.pop()
        # What the scheduler does before it fails: a lookup of the request, timed by the wrap.
        diag._make_timed(1, reentrant=True)(slow_lookup)(self.kv_cache_manager, lookup_request[0])
        raise RuntimeError("scheduler down")

    monkeypatch.setattr(diag._SCHEDULER, "schedule", flaky)
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=2, num_tokens=8, max_tokens=3, block_size=BLOCK_SIZE)
    lookup_request = [request]
    scheduler.add_request(request)
    other = create_request(request_id=3, num_tokens=8, max_tokens=3, block_size=BLOCK_SIZE)
    scheduler.add_request(other)
    # A segment timed outside any schedule() call is not this call's to drop.
    other._ascend_sched_pending = [0, 7, 0]

    fail_next.append(True)
    with pytest.raises(RuntimeError, match="scheduler down"):
        scheduler.schedule()

    assert getattr(request, "_ascend_sched_pending", None) in (None, [0, 0, 0])
    assert other._ascend_sched_pending == [0, 7, 0]

    # The next call succeeds and folds nothing of the failed call into the request's first group: its
    # lookup is the real one of this call, not the 50 ms of the failed one.
    scheduler.schedule()
    assert request._ascend_sched[0][2] < 40_000


# ---- the outputs of one batch (the rework of issue #42) -------------------------------------------------------


def test_the_carrier_is_stripped_and_the_original_sees_a_one_shot_iterator_of_outputs():
    """The wrap reads the ``engine_core_outputs`` of the call once, and the original ``process_outputs``
    reads them again. A caller that passed a one-shot iterator lost the outputs twice over: the wrap's
    second pass saw nothing, and the original received the iterator the wrap had already run down — no
    request finished and no output reached its queue."""
    processor = OutputProcessor(None, collect_stats=True)
    queue_first, queue_second = _queue("id-25"), _queue("id-26")
    processor.add_request(_engine_request("id-25"), "prompt", queue=queue_first)
    processor.add_request(_engine_request("id-26"), "prompt", queue=queue_second)
    first = _terminal_output("id-25", {"v": 1})
    second = _terminal_output("id-26", {"v": 2})
    iteration_stats = IterationStats()

    processor.process_outputs(iter([first, second]), 100.0, iteration_stats)

    assert first.kv_transfer_params is None and second.kv_transfer_params is None
    # The original call saw both outputs: each request's output reached its queue, and both finished.
    assert _collect(queue_first).kv_transfer_params is None
    assert _collect(queue_second).kv_transfer_params is None
    assert [entry["engine"] for entry in iteration_stats._ascend_finished.values()] == [{"v": 1}, {"v": 2}]


def test_a_params_dict_without_the_carrier_is_not_emptied_to_none():
    """The wrap set ``kv_transfer_params`` to ``None`` when the dict was empty after its look at it. A
    dict of the connector that was empty to begin with (no carrier was ever inside) was rewritten to
    ``None``, a value the connector did not put there."""
    processor = OutputProcessor(None, collect_stats=True)
    processor.add_request(_engine_request("id-27"), "prompt", queue=_queue("id-27"))
    processor.add_request(_engine_request("id-28"), "prompt", queue=_queue("id-28"))
    carried = _terminal_output("id-27", {"v": 1})
    empty = _terminal_output("id-28", {"v": 2})
    empty.kv_transfer_params = {}  # the connector's own dict: legal and empty, no carrier inside

    diag._unwrap(processor, ([carried, empty], 100.0), {})

    assert carried.kv_transfer_params is None  # it held only the carrier
    assert empty.kv_transfer_params == {}  # nothing was taken out of it, and it was not rewritten
    assert processor.request_states["id-27"]._ascend_diag == {"v": 1}
    assert getattr(processor.request_states["id-28"], "_ascend_diag", None) is None


def test_a_failing_property_of_one_output_does_not_stop_the_carriers_of_the_others_from_being_stripped(caplog):
    """Guards the isolation of the first pass: the carrier of every output is stripped, whatever the
    outputs around it do to the wrap."""
    logger_module._print_error_once.cache_clear()

    class _NoParams:
        request_id = "id-29"

        @property
        def kv_transfer_params(self):
            raise RuntimeError("params unreadable")

    processor = OutputProcessor(None, collect_stats=True)
    processor.add_request(_engine_request("id-30"), "prompt", queue=_queue("id-30"))
    broken = _NoParams()
    terminal = _terminal_output("id-30", {"v": 1})

    with caplog.at_level(logging.WARNING, logger="vllm"):
        diag._unwrap(processor, ([broken, terminal], 100.0), {})

    assert terminal.kv_transfer_params is None
    assert processor.request_states["id-30"]._ascend_diag == {"v": 1}
    assert _diag_reports(caplog)  # the one output that could not be read is reported


def test_a_request_whose_pending_segment_cannot_be_dropped_stops_the_cleanup_quietly():
    """``schedule()`` that raised cleans the segments it timed for its requests before it re-raises. A
    request that refuses the deletion made the cleanup itself raise, and the scheduler's own error was
    replaced by the error of the statistics on its way out."""
    logger_module._print_error_once.cache_clear()

    class _Refusing:
        def __init__(self):
            self._ascend_sched_pending = [0, 7, 0]

        def __delattr__(self, name):
            raise RuntimeError("this request refuses to forget anything")

    request = _Refusing()

    diag._drop_pending(request)  # the cleanup of a failing schedule() never raises into its except path


# ---- audit fixes: out-of-schedule hashing, max_itl guards, zero-step abort, _record_finished ----------------


def test_out_of_schedule_block_hashing_does_not_corrupt_or_clamp_schedule_other(monkeypatch, caplog):
    """[P0-2] Block hashing in Request.__init__ runs outside schedule() (_TIMED is None). Even when it
    takes much longer than schedule()'s outer_us, schedule.other must reflect only in-schedule() residual
    time without clamping or warning."""
    from vllm.v1.request import Request

    orig_update = Request.update_block_hashes.__wrapped__

    def slow_update_block_hashes(self, *args, **kwargs):
        time.sleep(0.02)
        return orig_update(self, *args, **kwargs)

    monkeypatch.setattr(Request, "update_block_hashes", diag._make_timed(0, on_self=True)(slow_update_block_hashes))
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    logger_module._print_warning_once.cache_clear()

    request = create_request(request_id=42, num_tokens=32, max_tokens=1, block_size=BLOCK_SIZE)
    out_us = getattr(request, "_ascend_sched_out_us", 0)
    assert out_us >= 15_000  # 20ms hashed outside schedule()
    scheduler.add_request(request)

    recorded_outer = []
    flushed_out = []
    orig_fold = diag._fold_schedule
    orig_flush = diag._flush_pending_sched

    def spy_fold(sched, sched_out, outer_us, timed):
        if request.request_id in sched_out.num_scheduled_tokens:
            recorded_outer.append(outer_us)
        return orig_fold(sched, sched_out, outer_us, timed)

    def spy_flush(req):
        if req is request:
            flushed_out.append(getattr(req, "_ascend_sched_out_us", 0))
        return orig_flush(req)

    monkeypatch.setattr(diag, "_fold_schedule", spy_fold)
    monkeypatch.setattr(diag, "_flush_pending_sched", spy_flush)
    with caplog.at_level(logging.WARNING, logger="vllm"):
        scheduler_output = scheduler.schedule()
        model_runner_output = _StepOutput(
            req_ids=list(scheduler_output.num_scheduled_tokens),
            sampled_token_ids=[[1000]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            ascend_step_us=[1, 2, 3, 4, None],
        )
        outputs = scheduler.update_from_output(scheduler_output, model_runner_output)

    sched = outputs[0].outputs[0].kv_transfer_params[DIAG_KEY]["sched"]
    block_hash, lookup, alloc, other = sched[:4]
    total_out_us = out_us + sum(flushed_out)
    assert block_hash >= out_us
    assert sum(flushed_out) >= 15_000  # final-step update_block_hashes flushed before _free_request (P1-2)
    assert recorded_outer and recorded_outer[0] < out_us  # outer_us alone was smaller than out-of-schedule hash
    assert other > 0  # not clamped to 0!
    assert block_hash + lookup + alloc + other == recorded_outer[0] + total_out_us
    assert not [r for r in caplog.records if "clamped to 0" in r.getMessage()]


def test_max_itl_ignores_zero_last_token_ts_and_negative_clock_skew():
    """[P1-5] Uninitialized last_token_ts == 0.0 or negative clock skew must not corrupt max_itl."""
    from vllm.v1.engine import EngineCoreOutput

    processor = OutputProcessor(None, collect_stats=True)
    processor.add_request(_engine_request("id-itl-zero"), "prompt", queue=_queue("id-itl-zero"))
    state_zero = processor.request_states["id-itl-zero"]
    state_zero.is_prefilling = False
    state_zero.stats.last_token_ts = 0.0  # uninitialized timestamp

    diag._unwrap(processor, ([EngineCoreOutput("id-itl-zero", [5])], 1_700_000_000.0), {})
    assert state_zero._ascend_frontend.get("max_itl") is None

    processor.add_request(_engine_request("id-itl-skew"), "prompt", queue=_queue("id-itl-skew"))
    state_skew = processor.request_states["id-itl-skew"]
    state_skew.is_prefilling = False
    state_skew.stats.last_token_ts = 100.0

    # Valid positive interval first, then negative skew must not overwrite it.
    diag._unwrap(processor, ([EngineCoreOutput("id-itl-skew", [5])], 100.5), {})
    assert state_skew._ascend_frontend.get("max_itl") == pytest.approx(0.5)
    diag._unwrap(processor, ([EngineCoreOutput("id-itl-skew", [6])], 99.0), {})
    assert state_skew._ascend_frontend.get("max_itl") == pytest.approx(0.5)

    # Negative skew as the very first interval must leave max_itl None.
    processor.add_request(_engine_request("id-itl-neg"), "prompt", queue=_queue("id-itl-neg"))
    state_neg = processor.request_states["id-itl-neg"]
    state_neg.is_prefilling = False
    state_neg.stats.last_token_ts = 100.0
    diag._unwrap(processor, ([EngineCoreOutput("id-itl-neg", [5])], 99.5), {})
    assert state_neg._ascend_frontend.get("max_itl") is None


def test_zero_step_aborted_request_emits_none_for_rest_steps_and_tokens():
    """[P1-6] A request freed before executing any step has rest_steps=None and rest_tokens=None."""
    from types import SimpleNamespace

    zero_step = SimpleNamespace()
    built_zero = diag._build_diag(zero_step)
    assert built_zero["first"] == [None] * 5
    assert built_zero["rest"] == [None] * 7

    # When first step ran (first is not None) but rest is None, rest_steps=0 and rest_tokens=0.
    one_step_no_rest = SimpleNamespace(_ascend_first=dict.fromkeys(diag._STAGES, 10))
    built_one = diag._build_diag(one_step_no_rest)
    assert built_one["first"] == [10] * 5
    assert built_one["rest"] == [None] * 5 + [0, 0]


def test_record_finished_skips_when_original_does_not_append_finished_request():
    """[P2] If _update_stats_from_finished did not append a FinishedRequestStats, do not write index -1
    or overwrite a previous request's entry."""
    processor = OutputProcessor(None, collect_stats=True)
    processor.add_request(_engine_request("id-noop"), "prompt", queue=_queue("id-noop"))
    state = processor.request_states["id-noop"]
    stats = IterationStats()

    noop_wrapped = diag._wrap_update_stats_from_finished(lambda self, req_state, finish_reason, it_stats=None: None)
    noop_wrapped(processor, state, FinishReason.ABORT, stats)

    assert getattr(stats, "_ascend_finished", None) is None
    assert -1 not in (getattr(stats, "_ascend_finished", None) or {})
