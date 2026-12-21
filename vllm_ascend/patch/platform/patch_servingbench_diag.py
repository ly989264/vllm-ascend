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
"""Per-request engine-side diagnostics for latency breakdowns.

The wraps below (``MOUNTS``) collect, for every request, the five per-step
execution stages in a first-step bucket and a later-steps bucket, the four
scheduling segments, the three KV fetch waits, ``tokenizer_time`` and the
cache-hit split, and hand them to the stat loggers:

* EngineCore: state lives only on ``Request`` instances and is written once,
  when the request finishes, into ``kv_transfer_params["_ascend_diag"]`` of the
  terminal ``EngineCoreOutput``.
* Frontend: ``OutputProcessor.process_outputs`` pops that key at its entry
  before anything else reads the output, so it never reaches a client. The
  value is kept on ``RequestState`` and copied next to each finished request
  into ``IterationStats``. ``tokenizer_time`` is written into the rendered
  engine input by the two renderer entries and moved onto ``RequestState``
  by ``OutputProcessor.add_request``; it travels from one
  ``AsyncLLM.add_request`` call to the ``OutputProcessor.add_request`` calls
  that call makes, and nowhere else.

Any failure inside a wrap is a no-op: the original method is still called with
the same arguments and its return value or exception is passed through.

Two things are checked when this module is imported, and logged under the
``ascend_diag_selfcheck`` prefix so that the upgrade gate and the field scripts
can find them. The three wraps with a fixed parameter list (``_FIXED_PARAMETERS``)
are compared with the parameter table of their upstream method first: a mismatch
would raise ``TypeError`` at the upstream call site, outside the wrap, and stop
the engine in service, so it stops the start-up instead. Then the wraps that
were applied are counted; a wrap that is missing is logged, never fatal. After
the first steps, one more warning reports an engine whose steps carry no stage
timing although the timing is switched on.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import time
from importlib import metadata
from typing import Any

import vllm.v1.core.sched.scheduler as _SCHEDULER_MODULE
from vllm.logger import logger
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.stats import (
    KV_FETCH_COMPLETED_WAITING,
    KV_FETCH_IN_PROGRESS,
    KV_FETCH_WAITING_TO_START,
)
from vllm.v1.request import Request

from vllm_ascend.ascend_config import validate_additional_config_bool

_STAGES = ("prepare_inputs", "forward", "lm_head", "sampling", "draft")
_DIAG_KEY = "_ascend_diag"
_WRAP_MARK = "_ascend_diag_wrapped"
# (previous stage, next stage) -> position in "kv" of the wait that ends there.
_KV_SEGMENT = {
    (KV_FETCH_WAITING_TO_START, KV_FETCH_IN_PROGRESS): 0,  # queue_time
    (KV_FETCH_IN_PROGRESS, KV_FETCH_COMPLETED_WAITING): 1,  # start_load_kv
    (KV_FETCH_COMPLETED_WAITING, None): 2,  # kv_ready_wait
}


def _report(where: str, exc: Exception) -> None:
    logger.error_once(
        "patch_servingbench_diag: %s failed (%s); its diagnostics are skipped for this call.",
        where,
        type(exc).__name__,
    )


def _micros(start_ns: int) -> int:
    return round((time.monotonic_ns() - start_ns) / 1000)


def _micros_value(value: Any) -> int | None:
    """A carrier position is an integer number of microseconds or None."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# EngineCore: scheduling segments and the two step buckets
# --------------------------------------------------------------------------

# The requests the ``schedule()`` call in progress timed for hash, lookup or
# alloc, or None outside such a call. The timing wraps sit on ``Request`` and
# ``KVCacheManager``, which do not know the scheduler, so they report here;
# the list lives for that one call only and is handed to ``_fold_schedule``.
_TIMED: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar("ascend_diag_timed", default=None)


def _credit(request: Any, segment: int, start_ns: int) -> None:
    """Add one hash/lookup/alloc duration to the request's current call."""
    try:
        pending = getattr(request, "_ascend_sched_pending", None)
        if pending is None:
            pending = request._ascend_sched_pending = [0, 0, 0]
        pending[segment] += _micros(start_ns)
        timed = _TIMED.get()
        if timed is not None:
            timed.append(request)
    except Exception as exc:
        _report("scheduling segment", exc)


def _make_update_block_hashes(original: Any) -> Any:
    @functools.wraps(original)
    def update_block_hashes(self: Any) -> Any:
        start_ns = time.monotonic_ns()
        result = original(self)
        _credit(self, 0, start_ns)
        return result

    return update_block_hashes


def _make_lookup(original: Any) -> Any:
    @functools.wraps(original)
    def lookup(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        # get_computed_blocks_for_connector delegates to get_computed_blocks;
        # the outer call already times that lookup.
        if getattr(self, "_ascend_in_lookup", False):
            return original(self, request, *args, **kwargs)
        self._ascend_in_lookup = True
        start_ns = time.monotonic_ns()
        try:
            result = original(self, request, *args, **kwargs)
        finally:
            self._ascend_in_lookup = False
        _credit(request, 1, start_ns)
        return result

    return lookup


def _make_allocate_slots(original: Any) -> Any:
    @functools.wraps(original)
    def allocate_slots(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        start_ns = time.monotonic_ns()
        result = original(self, request, *args, **kwargs)
        _credit(request, 2, start_ns)
        return result

    return allocate_slots


def _bind_timed_schedule(scheduler: Any) -> None:
    """Time the outermost ``schedule()`` call of this scheduler instance.

    The timing version is bound on the instance, never on a class: it covers
    every scheduler class, including those that define their own ``schedule()``,
    and a ``super().schedule()`` inside them resolves through the class MRO,
    so it is not timed twice.
    """
    bound = scheduler.schedule
    if getattr(bound, _WRAP_MARK, False):
        return

    @functools.wraps(bound)
    def schedule(*args: Any, **kwargs: Any) -> Any:
        token = _TIMED.set([])
        start_ns = time.monotonic_ns()
        try:
            scheduler_output = bound(*args, **kwargs)
        finally:
            timed = _TIMED.get()
            _TIMED.reset(token)
        try:
            _fold_schedule(scheduler, scheduler_output, _micros(start_ns), timed)
        except Exception as exc:
            _report("Scheduler.schedule", exc)
        return scheduler_output

    setattr(schedule, _WRAP_MARK, True)
    scheduler.schedule = schedule


def _make_scheduler_init(original: Any) -> Any:
    @functools.wraps(original)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        # After the original: the instance exists, so its schedule() is timed
        # from the engine's first step. Every scheduler class gets here through
        # Scheduler.__init__.
        try:
            _bind_timed_schedule(self)
        except Exception as exc:
            _report("Scheduler.__init__", exc)

    return __init__


def _fold_schedule(scheduler: Any, scheduler_output: Any, outer_us: int, timed: list[Any]) -> None:
    """Move this call's segments of every request it involved into its buckets.

    Only two kinds of request are looked at: those the call timed for hash,
    lookup or alloc (``timed``) and those the step scheduled. The cost of
    the fold therefore does not grow with the number of requests the
    scheduler holds. Every request that was timed carries the call's outer
    duration, whether or not the step scheduled it: a request waiting for
    remote KV is looked up and allocated in a candidate step and scheduled
    only in a later one.

    ``_ascend_sched`` is ``[first-step group, later-steps group]``, the same
    split as the two step buckets. A group is ``[outer, hash, lookup,
    alloc]`` in microseconds. The first-step group is the request's first
    step: the call that first schedules it and every earlier call that timed
    it go there. Every later call goes to the later-steps group. A request
    that was never scheduled has no later-steps group.
    """
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
    involved = {request.request_id: request for request in timed}
    for req_id in scheduled:
        if req_id not in involved:
            request = scheduler.requests.get(req_id)
            if request is not None:
                involved[req_id] = request
    for req_id, request in involved.items():
        pending = request.__dict__.pop("_ascend_sched_pending", None) or (0, 0, 0)
        groups = getattr(request, "_ascend_sched", None)
        if groups is None:
            groups = request._ascend_sched = [None, None]
        first = not getattr(request, "_ascend_sched_scheduled", False)
        if req_id in scheduled:
            # This call is the request's first step unless an earlier one was.
            request._ascend_sched_scheduled = True
        index = 0 if first else 1
        group = groups[index] or [0, 0, 0, 0]
        group[0] += outer_us
        for segment in range(3):
            group[segment + 1] += pending[segment]
        groups[index] = group


# Start-up self-check: the first steps of an engine whose timing is switched on
# and that carry no stage duration at all. A missing carrier and an untimed step
# look the same here (all None), so the switch is read from the engine's config.
_EMPTY_FIRST_STEPS = 5
_EMPTY_FIRST_WARNING = (
    "ascend_diag_selfcheck item=patch.first_steps result=empty: the step timing is switched on, but the "
    "first %d steps of this engine carried no stage duration for any request; the workers' step timing "
    "does not reach the engine in this build (the five stages stay null)."
)


def _timing_expected(scheduler: Any) -> bool:
    """Whether the config of this engine asks its workers to time their steps; the key defaults to on."""
    additional = getattr(getattr(scheduler, "vllm_config", None), "additional_config", None)
    value = additional.get("enable_step_stage_timing", True) if isinstance(additional, dict) else True
    try:
        return validate_additional_config_bool(value, "additional_config.enable_step_stage_timing")
    except ValueError:
        return True  # the start-up reports the invalid value


def _note_first_step(scheduler: Any, first: dict[str, Any]) -> None:
    """Warn once when the first steps read for this engine carry no timing (``_EMPTY_FIRST_STEPS``)."""
    try:
        seen = getattr(scheduler, "_ascend_empty_first", 0)
        if seen < 0 or not _timing_expected(scheduler):
            return
        # Negative once a step carried a timing: the check is over for this engine.
        seen = -1 if any(first.values()) else seen + 1
        scheduler._ascend_empty_first = seen
        if seen == _EMPTY_FIRST_STEPS:
            logger.warning(_EMPTY_FIRST_WARNING, _EMPTY_FIRST_STEPS)
    except Exception as exc:
        _report("first-step self-check", exc)


def _accumulate_step(scheduler: Any, model_runner_output: Any) -> None:
    """Add this step's five stage durations to every request in the batch.

    Each request in the batch records the whole step; nothing is split. It
    runs before the upstream ``update_from_output`` because that call frees
    the requests that finish in this step.
    """
    step_us = getattr(model_runner_output, "ascend_step_us", None)
    if not isinstance(step_us, (list, tuple)) or len(step_us) != len(_STAGES):
        step_us = None
    sampled = getattr(model_runner_output, "sampled_token_ids", None) or ()
    for index, req_id in enumerate(model_runner_output.req_ids):
        request = scheduler.requests.get(req_id)
        if request is None:
            continue
        if getattr(request, "_ascend_first", None) is None:
            if step_us is None:
                request._ascend_first = dict.fromkeys(_STAGES)
            else:
                request._ascend_first = {stage: _micros_value(value) for stage, value in zip(_STAGES, step_us)}
            request._ascend_rest = {**dict.fromkeys(_STAGES), "steps": 0, "tokens": 0}
            _note_first_step(scheduler, request._ascend_first)
            continue
        rest = request._ascend_rest
        rest["steps"] += 1
        tokens = sampled[index] if index < len(sampled) else ()
        rest["tokens"] += len(tokens) if isinstance(tokens, (list, tuple)) else 1
        if step_us:
            for stage, value in zip(_STAGES, step_us):
                value = _micros_value(value)
                if value is not None:
                    rest[stage] = (rest[stage] or 0) + value


def _make_update_from_output(original: Any) -> Any:
    @functools.wraps(original)
    def update_from_output(self: Any, scheduler_output: Any, model_runner_output: Any) -> Any:
        try:
            _accumulate_step(self, model_runner_output)
        except Exception as exc:
            _report("Scheduler.update_from_output", exc)
        return original(self, scheduler_output, model_runner_output)

    return update_from_output


def _make_set_kv_fetch_stage(original: Any) -> Any:
    @functools.wraps(original)
    def _set_kv_fetch_stage(self: Any, request: Any, stage: str | None) -> None:
        original(self, request, stage)
        try:
            _settle_kv_fetch(request, stage)
        except Exception as exc:
            _report("Scheduler._set_kv_fetch_stage", exc)

    return _set_kv_fetch_stage


def _settle_kv_fetch(request: Any, stage: str | None) -> None:
    """Close the wait that ends when ``request`` moves to ``stage``.

    ``_ascend_kv`` is ``[stage, entered at ns, queue_time, start_load_kv,
    kv_ready_wait]``; the three durations are microseconds, or None while the
    transition that ends them has not happened.
    """
    state = getattr(request, "_ascend_kv", None)
    now_ns = time.monotonic_ns()
    if state is None:
        state = request._ascend_kv = [None, now_ns, None, None, None]
    previous = state[0]
    if stage == previous:
        return
    segment = _KV_SEGMENT.get((previous, stage))
    if segment is not None:
        state[segment + 2] = (state[segment + 2] or 0) + round((now_ns - state[1]) / 1000)
    state[0] = stage
    state[1] = now_ns


_CLAMP_WARNING = (
    "patch_servingbench_diag: the scheduling segments (hash, lookup, alloc) of a request exceed "
    'the outer duration of the schedule() calls it was timed in; "other" is clamped to 0 for '
    "this request."
)


def _sched_group(group: list[int] | None) -> list[int | None]:
    if group is None:
        return [None] * 4
    outer, block_hash, lookup, alloc = group
    other = outer - block_hash - lookup - alloc
    if other < 0:
        # Not expected once every schedule() call that timed the request
        # carries its own outer duration. Clamped and warned once per
        # process; nothing is counted.
        logger.warning_once(_CLAMP_WARNING)
        other = 0
    return [block_hash, lookup, alloc, other]


def _build_diag(request: Any) -> dict[str, Any]:
    """Snapshot of a request's diagnostics, taken before the request is freed."""
    first = getattr(request, "_ascend_first", None)
    rest = getattr(request, "_ascend_rest", None)
    sched = getattr(request, "_ascend_sched", None) or (None, None)
    kv = getattr(request, "_ascend_kv", None)
    return {
        "v": 1,
        "first": [first[stage] for stage in _STAGES] if first else [None] * len(_STAGES),
        "rest": (
            [rest[stage] for stage in _STAGES] + [rest["steps"], rest["tokens"]]
            if rest
            else [None] * len(_STAGES) + [0, 0]
        ),
        "sched": [value for group in sched for value in _sched_group(group)],
        "kv": list(kv[2:]) if kv else [None] * 3,
    }


def _attach_diag(kv_transfer_params: Any, diag: dict[str, Any]) -> Any:
    if kv_transfer_params is None:
        return {_DIAG_KEY: diag}
    if isinstance(kv_transfer_params, dict):
        kv_transfer_params[_DIAG_KEY] = diag
    return kv_transfer_params


def _make_free_request(original: Any) -> Any:
    @functools.wraps(original)
    def _free_request(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            # Before the original: it releases the request.
            diag = _build_diag(request)
        except Exception as exc:
            _report("Scheduler._free_request", exc)
            diag = None
        result = original(self, request, *args, **kwargs)
        if diag is not None:
            try:
                # vLLM returns (kv_transfer_params, ec_transfer_params).
                if isinstance(result, tuple):
                    result = (_attach_diag(result[0], diag), *result[1:])
                else:
                    result = _attach_diag(result, diag)
            except Exception as exc:
                _report("Scheduler._free_request", exc)
        return result

    return _free_request


# --------------------------------------------------------------------------
# Frontend: tokenizer_time and the request-state sidecar
# --------------------------------------------------------------------------

# ``type`` of the TypedDicts that make up ``vllm.inputs.EngineInput``.
_ENGINE_INPUT_TYPES = ("token", "embeds", "multimodal", "enc_dec")

# The ``tokenizer_time`` of the ``AsyncLLM.add_request`` call in progress,
# with the task that runs the call: ``(task, value)``, or ``None`` outside
# such a call. A context variable is seen by the call's own task only, so
# concurrent calls do not read each other's value; it is reset when the call
# returns or raises. Nothing is kept per request at module level.
_HANDOFF: contextvars.ContextVar[tuple[object, float | None] | None] = contextvars.ContextVar(
    "ascend_diag_tokenizer_time", default=None
)


def _tokenizer_time(prompt: Any) -> float | None:
    """``tokenizer_time`` of the engine input given to ``AsyncLLM.add_request``.

    A rendered ``EngineInput`` carries the value a renderer entry wrote into
    it, or 0.0 when it has no such key: the D-side reuse path forwards token
    ids without going through a renderer entry. Anything else did not come
    from a renderer entry and gets ``None``.
    """
    if not (isinstance(prompt, dict) and prompt.get("type") in _ENGINE_INPUT_TYPES):
        return None
    return prompt.get("tokenizer_time", 0.0)


def _frontend(req_state: Any) -> dict[str, Any]:
    sidecar = getattr(req_state, "_ascend_frontend", None)
    if sidecar is None:
        sidecar = req_state._ascend_frontend = {}
    return sidecar


def _reuse_token_ids(prompts: Any) -> bool:
    """Whether every prompt already carries token ids, so none is tokenized."""
    return bool(prompts) and all(
        isinstance(prompt, dict) and ("prompt_token_ids" in prompt or "prompt_embeds" in prompt) for prompt in prompts
    )


def _make_render_async(original: Any, prompt_key: str, engine_inputs: Any) -> Any:
    @functools.wraps(original)
    async def render(self: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = await original(self, *args, **kwargs)
        try:
            prompts = args[0] if args else kwargs[prompt_key]
            elapsed = 0.0 if _reuse_token_ids(prompts) else time.perf_counter() - start
            for engine_input in engine_inputs(result):
                if isinstance(engine_input, dict):
                    engine_input["tokenizer_time"] = elapsed
        except Exception as exc:
            _report(f"BaseRenderer.{original.__name__}", exc)
        return result

    return render


def _make_async_llm_add_request(original: Any) -> Any:
    @functools.wraps(original)
    async def add_request(self: Any, request_id: Any, prompt: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            value = _tokenizer_time(prompt)
        except Exception as exc:
            _report("AsyncLLM.add_request", exc)
            value = None
        # The ``OutputProcessor.add_request`` calls made below run in this
        # task; the handoff is cleared when the call returns or raises.
        token = _HANDOFF.set((asyncio.current_task(), value))
        try:
            return await original(self, request_id, prompt, *args, **kwargs)
        finally:
            _HANDOFF.reset(token)

    return add_request


def _make_add_request(original: Any) -> Any:
    @functools.wraps(original)
    def add_request(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        submit_end_ts = time.monotonic()
        result = original(self, request, *args, **kwargs)
        try:
            req_state = self.request_states.get(request.request_id)
            if req_state is not None:
                sidecar = _frontend(req_state)
                sidecar["submit_end_ts"] = submit_end_ts
                # Read only by the AsyncLLM.add_request call that set it.
                handoff = _HANDOFF.get()
                if handoff is not None and handoff[0] is asyncio.current_task() and handoff[1] is not None:
                    sidecar["tokenizer_time"] = handoff[1]
        except Exception as exc:
            _report("OutputProcessor.add_request", exc)
        return result

    return add_request


def _unwrap(outputs: Any, engine_core_outputs: Any, engine_core_timestamp: Any) -> None:
    """Pop the carrier of every output, then keep what the sidecar needs."""
    request_states = outputs.request_states
    diags: list[Any] = []
    for output in engine_core_outputs:
        params = output.kv_transfer_params
        diag = None
        if isinstance(params, dict):
            diag = params.pop(_DIAG_KEY, None)
            if not params:
                output.kv_transfer_params = None
        diags.append(diag)

    for output, diag in zip(engine_core_outputs, diags):
        try:
            req_state = request_states.get(output.request_id)
            if req_state is None:
                # Already aborted: the carrier is dropped with the output.
                continue
            if diag is not None:
                req_state._ascend_diag = diag
            sidecar = _frontend(req_state)
            prefill_stats = output.prefill_stats
            if prefill_stats is not None:
                sidecar["num_local_cached_tokens"] = prefill_stats.num_local_cached_tokens
                sidecar["num_external_cached_tokens"] = prefill_stats.num_external_cached_tokens
            stats = req_state.stats
            # The interval IterationStats.update_from_output records for this
            # step; read before that call overwrites last_token_ts.
            if stats is not None and engine_core_timestamp is not None and not req_state.is_prefilling:
                itl = engine_core_timestamp - stats.last_token_ts
                if sidecar.get("max_itl") is None or itl > sidecar["max_itl"]:
                    sidecar["max_itl"] = itl
        except Exception as exc:
            _report("OutputProcessor.process_outputs", exc)


def _make_process_outputs(original: Any) -> Any:
    @functools.wraps(original)
    def process_outputs(
        self: Any, engine_core_outputs: Any, engine_core_timestamp: Any = None, *args: Any, **kwargs: Any
    ) -> Any:
        try:
            _unwrap(self, engine_core_outputs, engine_core_timestamp)
        except Exception as exc:
            _report("OutputProcessor.process_outputs", exc)
        return original(self, engine_core_outputs, engine_core_timestamp, *args, **kwargs)

    return process_outputs


def _make_update_stats_from_finished(original: Any) -> Any:
    @functools.wraps(original)
    def _update_stats_from_finished(self: Any, req_state: Any, finish_reason: Any, iteration_stats: Any) -> Any:
        result = original(self, req_state, finish_reason, iteration_stats)
        try:
            if iteration_stats is not None:
                _record_finished(req_state, iteration_stats)
        except Exception as exc:
            _report("OutputProcessor._update_stats_from_finished", exc)
        return result

    return _update_stats_from_finished


def _record_finished(req_state: Any, iteration_stats: Any) -> None:
    sidecar = getattr(req_state, "_ascend_frontend", None) or {}
    stats = req_state.stats
    finished = getattr(iteration_stats, "_ascend_finished", None)
    if finished is None:
        finished = iteration_stats._ascend_finished = {}
    # The original method appended this request's FinishedRequestStats; its
    # index in the list is the key, so children of an n > 1 request that
    # finish in the same step keep one entry each.
    finished[len(iteration_stats.finished_requests) - 1] = {
        "engine": getattr(req_state, "_ascend_diag", None),
        "num_local_cached_tokens": sidecar.get("num_local_cached_tokens"),
        "num_external_cached_tokens": sidecar.get("num_external_cached_tokens"),
        "remote_prefill_cached_tokens": req_state.remote_prefill_cached_tokens,
        "first_token_latency": stats.first_token_latency,
        "max_itl": sidecar.get("max_itl"),
        "queued_ts": stats.queued_ts,
        "tokenizer_time": sidecar.get("tokenizer_time"),
        "submit_end_ts": sidecar.get("submit_end_ts"),
        # A child of an n > 1 request has a parent and its own index.
        "child_index": req_state.request_index if req_state.parent_req is not None else None,
    }


# --------------------------------------------------------------------------
# Mounts
# --------------------------------------------------------------------------

# patch_balance_schedule has already rebound the module-level name. The wraps
# go on the upstream base class, which every scheduler class in use inherits.
_SCHEDULER = next(
    cls
    for cls in _SCHEDULER_MODULE.Scheduler.__mro__
    if cls.__module__ == _SCHEDULER_MODULE.__name__ and cls.__name__ == "Scheduler"
)

try:
    from vllm.renderers.base import BaseRenderer
except Exception:
    logger.warning(
        "patch_servingbench_diag: cannot import BaseRenderer; tokenizer_time wrap skipped.",
        exc_info=True,
    )
    BaseRenderer = None  # type: ignore[assignment, misc]

# (sub-item, class, method, wrapper factory). A factory of None is the
# ``schedule()`` timing version: the ``Scheduler.__init__`` wrap binds it on
# the scheduler instance instead of replacing the class attribute.
_CHAT = functools.partial(_make_render_async, prompt_key="conversations", engine_inputs=lambda r: r[1])
_CMPL = functools.partial(_make_render_async, prompt_key="prompts", engine_inputs=lambda r: r)
MOUNTS = (
    ("B", OutputProcessor, "add_request", _make_add_request),
    ("B", OutputProcessor, "_update_stats_from_finished", _make_update_stats_from_finished),
    ("C", OutputProcessor, "_update_stats_from_finished", _make_update_stats_from_finished),
    ("D", BaseRenderer, "render_chat_async", _CHAT),
    ("D", BaseRenderer, "render_cmpl_async", _CMPL),
    ("D", AsyncLLM, "add_request", _make_async_llm_add_request),
    ("D", OutputProcessor, "add_request", _make_add_request),
    ("F", Request, "update_block_hashes", _make_update_block_hashes),
    ("F", KVCacheManager, "get_computed_blocks", _make_lookup),
    ("F", KVCacheManager, "get_computed_blocks_for_connector", _make_lookup),
    ("F", KVCacheManager, "allocate_slots", _make_allocate_slots),
    ("F", _SCHEDULER, "__init__", _make_scheduler_init),
    ("F", _SCHEDULER, "schedule", None),
    ("F", _SCHEDULER, "update_from_output", _make_update_from_output),
    ("G", _SCHEDULER, "_set_kv_fetch_stage", _make_set_kv_fetch_stage),
    ("H", _SCHEDULER, "_free_request", _make_free_request),
    ("H", OutputProcessor, "process_outputs", _make_process_outputs),
)


def _wrap(cls: Any, method: str, make_wrapper: Any) -> None:
    original = getattr(cls, method)
    if getattr(original, _WRAP_MARK, False):
        return
    wrapper = make_wrapper(original)
    setattr(wrapper, _WRAP_MARK, True)
    setattr(cls, method, wrapper)


# The wraps whose parameter list is fixed instead of ``*args, **kwargs``: the
# parameters after ``self`` that each wrap names. Upstream changing one of these
# tables raises TypeError at the upstream call site, outside the wrap, and stops
# the engine in service; the table is compared before mounting instead, and a
# mismatch stops the start-up. Every other wrap forwards what it is given and
# keeps failing open.
_FIXED_PARAMETERS = {
    (OutputProcessor, "_update_stats_from_finished"): ("req_state", "finish_reason", "iteration_stats"),
    (_SCHEDULER, "update_from_output"): ("scheduler_output", "model_runner_output"),
    (_SCHEDULER, "_set_kv_fetch_stage"): ("request", "stage"),
}


def _table_text(parameters: list[Any]) -> str:
    names = [p.name if p.default is inspect.Parameter.empty else f"{p.name}={p.default!r}" for p in parameters]
    return "(" + ", ".join(names) + ")"


def _require_fixed_parameters(cls: Any, method: str, names: tuple[str, ...]) -> None:
    """Raise when the upstream method no longer has the parameter table its wrap is written for."""
    # A method another patch wrapped with functools.wraps still reports the upstream table.
    parameters = list(inspect.signature(getattr(cls, method)).parameters.values())[1:]
    if [(p.name, p.kind, p.default) for p in parameters] != [
        (name, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty) for name in names
    ]:
        try:
            version = metadata.version("vllm")
        except metadata.PackageNotFoundError:
            version = "unknown"
        raise RuntimeError(
            f"patch_servingbench_diag: {cls.__name__}.{method} has the parameters {_table_text(parameters)} in this "
            f"vLLM ({version}), but its wrap is written for {names}. The wrap would raise TypeError at the upstream "
            "call site and stop the engine in service, so the engine is not started: run the upgrade gate on this "
            "image and adapt the wrap or its parameter table to this vLLM first.",
        )


def _selfcheck_mounts() -> None:
    """Log the wraps that are not in place; the upgrade gate and the field scripts look for the prefix.

    One entry per class attribute the inventory names (a row that appears twice counts once);
    ``schedule`` is bound on scheduler instances and is not counted here.
    """
    expected = list(
        dict.fromkeys((_cls, _method) for _, _cls, _method, _make_wrapper in MOUNTS if _make_wrapper is not None)
    )
    missing = [
        f"{_cls.__name__ if _cls is not None else 'BaseRenderer'}.{_method}"
        for _cls, _method in expected
        if not getattr(getattr(_cls, _method, None), _WRAP_MARK, False)
    ]
    if missing:
        logger.error(
            "ascend_diag_selfcheck item=patch.mounts result=missing mounted=%d expected=%d missing=%s",
            len(expected) - len(missing),
            len(expected),
            ",".join(missing),
        )
    else:
        logger.info(
            "ascend_diag_selfcheck item=patch.mounts result=ok mounted=%d expected=%d", len(expected), len(expected)
        )


for (_cls, _method), _names in _FIXED_PARAMETERS.items():
    _require_fixed_parameters(_cls, _method, _names)

for _, _cls, _method, _make_wrapper in MOUNTS:
    # A failed import leaves the two renderer rows out; every other row is applied.
    if _make_wrapper is not None and _cls is not None:
        _wrap(_cls, _method, _make_wrapper)

_selfcheck_mounts()
