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
