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

The wraps in ``MOUNTS`` collect, per request, the five execution stages of its first
step and of its later steps, the four scheduling segments, the three KV fetch waits,
``tokenizer_time`` and the cache-hit split. EngineCore writes the first three into
``kv_transfer_params["_ascend_diag"]`` of the terminal ``EngineCoreOutput``; the frontend
pops that key at the entry of ``process_outputs``. Every wrap fails open: a failure is
reported once and skips that call's diagnostics; the original method is unaffected.
"""

import asyncio
import contextlib
import contextvars
import functools
import time
from collections.abc import Sequence
from typing import Any

import vllm.v1.core.sched.scheduler as _SCHEDULER_MODULE
from vllm.logger import logger
from vllm.renderers.base import BaseRenderer
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.stats import KV_FETCH_COMPLETED_WAITING, KV_FETCH_IN_PROGRESS, KV_FETCH_WAITING_TO_START
from vllm.v1.request import Request

_STAGES = ("prepare_inputs", "forward", "lm_head", "sampling", "draft")
_DIAG_KEY = "_ascend_diag"
_WRAP_MARK = "_ascend_diag_wrapped"
# (previous stage, next stage) -> position in "kv" of the wait that ends there.
_KV_SEGMENT = {
    (KV_FETCH_WAITING_TO_START, KV_FETCH_IN_PROGRESS): 0,  # queue_time
    (KV_FETCH_IN_PROGRESS, KV_FETCH_COMPLETED_WAITING): 1,  # start_load_kv
    (KV_FETCH_COMPLETED_WAITING, None): 2,  # kv_ready_wait
}
_FAILED = "patch_servingbench_diag: %s failed (%s); its diagnostics are skipped for this call."
# What ``_arg`` returns for a parameter that was omitted and has no default of its own: a ``KeyError``, which
# the wraps report once (the call does not match the signature this vLLM build wrapped).
_MISSING = object()


def _report(where: str, exc: Exception) -> None:
    logger.error_once(_FAILED, where, type(exc).__name__)


def _arg(args: tuple, kwargs: dict, index: int, name: str, default: Any = _MISSING) -> Any:
    """The argument ``name`` of a call, passed by position ``index`` or by keyword; ``default`` when it was
    omitted. A parameter vLLM may leave out (``engine_core_timestamp``, ``iteration_stats``) is read with one."""
    if len(args) > index:
        return args[index]
    if name in kwargs:
        return kwargs[name]
    if default is not _MISSING:
        return default
    raise KeyError(name)


def _guarded(step: Any, original: Any, *, after: bool = False) -> Any:
    # A wrap that runs ``step(self, args, kwargs)`` before or after the original; a failing step is reported once.
    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        if after:
            result = original(self, *args, **kwargs)
        try:
            step(self, args, kwargs)
        except Exception as exc:
            _report(wrapper.__qualname__, exc)
        return result if after else original(self, *args, **kwargs)

    return wrapper


# The requests the ``schedule()`` call in progress timed for hash, lookup or alloc,
# or None outside such a call. The timing wraps sit on ``Request`` and
# ``KVCacheManager``, which do not know the scheduler, so they report here.
_TIMED: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar("ascend_diag_timed", default=None)
# Set while a ``get_computed_blocks*`` call runs: the lookup it delegates to is timed once.
_IN_LOOKUP: contextvars.ContextVar[bool] = contextvars.ContextVar("ascend_diag_in_lookup", default=False)


def _make_timed(segment: int, on_self: bool = False, reentrant: bool = False) -> Any:
    # ``on_self``: the request is ``self``. ``reentrant``: only the outer of two nested lookups is timed.

    def make(original: Any) -> Any:
        @functools.wraps(original)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            if reentrant and _IN_LOOKUP.get():
                return original(self, *args, **kwargs)
            token = _IN_LOOKUP.set(True) if reentrant else None
            start_ns = time.monotonic_ns()
            try:
                result = original(self, *args, **kwargs)
            finally:
                if reentrant:
                    _IN_LOOKUP.reset(token)
            try:
                request = self if on_self else _arg(args, kwargs, 0, "request")
                elapsed_us = round((time.monotonic_ns() - start_ns) / 1000)
                pending = getattr(request, "_ascend_sched_pending", None)
                if pending is None:
                    pending = request._ascend_sched_pending = [0, 0, 0]
                pending[segment] += elapsed_us
                timed = _TIMED.get()
                if timed is not None:
                    timed.append(request)
                else:
                    # Work timed outside schedule() (e.g. Request.__init__ or append_output_token_ids
                    # block hashing) must also credit outer so schedule.other reflects only true
                    # in-schedule() residual time.
                    request._ascend_sched_out_us = getattr(request, "_ascend_sched_out_us", 0) + elapsed_us
            except Exception as exc:
                _report(original.__qualname__, exc)
            return result

        return wrapper

    return make


def _fold_schedule(scheduler: Any, scheduler_output: Any, outer_us: int, timed: list[Any]) -> None:
    # ``_ascend_sched`` is ``[first-step group, later-steps group]``, a group being ``[outer, hash, lookup, alloc]``.
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
    involved = {request.request_id: request for request in timed}
    for req_id in scheduled:
        if req_id not in involved and (request := scheduler.requests.get(req_id)) is not None:
            involved[req_id] = request
    for req_id, request in involved.items():
        groups = getattr(request, "_ascend_sched", None)
        if groups is None:
            groups = request._ascend_sched = [None, None]
        # The first-step group takes the call that first schedules the request and every earlier call that timed it.
        first = not getattr(request, "_ascend_sched_scheduled", False)
        if req_id in scheduled:
            request._ascend_sched_scheduled = True
        index = 0 if first else 1
        if groups[index] is None:
            groups[index] = [0, 0, 0, 0]
        groups[index][0] += outer_us + request.__dict__.pop("_ascend_sched_out_us", 0)
        for segment, value in enumerate(request.__dict__.pop("_ascend_sched_pending", ())):
            groups[index][segment + 1] += value


def _drop_pending(request: Any) -> None:
    """Forget the hash, lookup and alloc durations timed for ``request`` so far: they belong to no step.

    The cleanup runs in the failure path of ``schedule()``: a request that refuses the deletion (or
    fails in any other way) is left alone quietly, never instead of the scheduler's own error.
    """
    with contextlib.suppress(Exception):
        del request._ascend_sched_pending
    with contextlib.suppress(Exception):
        del request._ascend_sched_out_us


def _wrap_scheduler_init(original: Any) -> Any:
    # The instance binding covers every scheduler class; a ``super().schedule()`` inside them is not timed twice.

    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        original(self, *args, **kwargs)
        bound = self.schedule

        @functools.wraps(bound)
        def schedule(*args: Any, **kwargs: Any) -> Any:
            token = _TIMED.set([])
            start_ns = time.monotonic_ns()
            try:
                scheduler_output = bound(*args, **kwargs)
            except BaseException:
                # The call timed hash, lookup or alloc for its requests before it raised. Those durations
                # belong to no step: they are dropped here, not kept for the next call to fold in.
                for request in _TIMED.get():
                    _drop_pending(request)
                raise
            finally:
                timed = _TIMED.get()
                _TIMED.reset(token)
            try:
                _fold_schedule(self, scheduler_output, round((time.monotonic_ns() - start_ns) / 1000), timed)
            except Exception as exc:
                _report("Scheduler.schedule", exc)
            return scheduler_output

        setattr(schedule, _WRAP_MARK, True)
        self.schedule = schedule

    return wrapper


def _accumulate_step(scheduler: Any, args: tuple, kwargs: dict) -> None:
    # Runs before the upstream ``update_from_output``, which frees the requests that finish in this step.
    model_runner_output = _arg(args, kwargs, 1, "model_runner_output")
    step_us = getattr(model_runner_output, "ascend_step_us", None)
    if not isinstance(step_us, (list, tuple)) or len(step_us) != len(_STAGES):
        step_us = None
    sampled = getattr(model_runner_output, "sampled_token_ids", None) or ()
    for index, req_id in enumerate(model_runner_output.req_ids):
        request = scheduler.requests.get(req_id)
        if request is None:
            continue
        if getattr(request, "_ascend_first", None) is None:
            request._ascend_first = dict(zip(_STAGES, step_us)) if step_us is not None else dict.fromkeys(_STAGES)
            request._ascend_rest = {**dict.fromkeys(_STAGES), "steps": 0, "tokens": 0}
            continue
        rest = request._ascend_rest
        rest["steps"] += 1
        tokens = sampled[index] if index < len(sampled) else ()
        if tokens is None:
            tokens = ()  # the placeholder of a request that sampled nothing in this step: no token
        rest["tokens"] += len(tokens) if isinstance(tokens, (list, tuple)) else 1
        if step_us is not None:
            for stage, value in zip(_STAGES, step_us):
                if value is not None:
                    rest[stage] = value if rest[stage] is None else rest[stage] + value


def _settle_kv_fetch(self: Any, args: tuple, kwargs: dict) -> None:
    # ``_ascend_kv`` is ``[stage, entered at ns, queue_time, start_load_kv, kv_ready_wait]``, durations in microseconds.
    request = _arg(args, kwargs, 0, "request")
    stage = _arg(args, kwargs, 1, "stage")
    state = getattr(request, "_ascend_kv", None)
    now_ns = time.monotonic_ns()
    if state is None:
        state = request._ascend_kv = [None, now_ns, None, None, None]
    previous = state[0]
    if stage == previous:
        return
    segment = _KV_SEGMENT.get((previous, stage))
    if segment is not None:
        waited = round((now_ns - state[1]) / 1000)
        state[segment + 2] = waited if state[segment + 2] is None else state[segment + 2] + waited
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
        logger.warning_once(_CLAMP_WARNING)
        other = 0
    return [block_hash, lookup, alloc, other]


def _build_diag(request: Any) -> dict[str, Any]:
    first = getattr(request, "_ascend_first", None)
    rest = getattr(request, "_ascend_rest", None)
    sched = getattr(request, "_ascend_sched", None) or (None, None)
    kv = getattr(request, "_ascend_kv", None)
    if rest is not None:
        rest_row = [rest[stage] for stage in _STAGES] + [rest["steps"], rest["tokens"]]
    elif first is not None:
        rest_row = [None] * len(_STAGES) + [0, 0]
    else:
        rest_row = [None] * (len(_STAGES) + 2)
    return {
        "v": 1,
        "first": [first[stage] for stage in _STAGES] if first is not None else [None] * len(_STAGES),
        "rest": rest_row,
        "sched": [value for group in sched for value in _sched_group(group)],
        "kv": list(kv[2:]) if kv is not None else [None] * 3,
    }


# ``type`` of the TypedDicts that make up ``vllm.inputs.EngineInput``.
_ENGINE_INPUT_TYPES = ("token", "embeds", "multimodal", "enc_dec")

# The ``tokenizer_time`` of the ``AsyncLLM.add_request`` call in progress, with the task
# that runs the call: ``(task, value)``, or None outside such a call. A context variable
# is seen by the call's own task and by the tasks it starts, hence the task check.
_HANDOFF: contextvars.ContextVar[tuple[object, float | None] | None] = contextvars.ContextVar(
    "ascend_diag_tokenizer_time", default=None
)


def _make_render_async(original: Any, prompt_key: str, engine_inputs: Any) -> Any:
    @functools.wraps(original)
    async def render(self: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.monotonic()
        result = await original(self, *args, **kwargs)
        try:
            prompts = _arg(args, kwargs, 0, prompt_key)
            # Prompts that already carry token ids are not tokenized again. Only a sequence can tell: an
            # iterator was consumed by the original and would read as "all reused" although nothing was.
            reused = isinstance(prompts, Sequence) and all(
                isinstance(prompt, dict) and ("prompt_token_ids" in prompt or "prompt_embeds" in prompt)
                for prompt in prompts
            )
            # One reading of the clock for every engine input of the batch: they come from one tokenization.
            elapsed = time.monotonic() - start
            for engine_input in engine_inputs(result):
                if isinstance(engine_input, dict):
                    engine_input["tokenizer_time"] = 0.0 if prompts and reused else elapsed
        except Exception as exc:
            _report(f"BaseRenderer.{original.__name__}", exc)
        return result

    return render


def _make_async_llm_add_request(original: Any) -> Any:
    @functools.wraps(original)
    async def add_request(self: Any, request_id: Any, prompt: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            # A rendered engine input carries the value, or 0.0 without the key (D-side reuse skips the renderer).
            rendered = isinstance(prompt, dict) and prompt.get("type") in _ENGINE_INPUT_TYPES
            value = prompt.get("tokenizer_time", 0.0) if rendered else None
        except Exception as exc:
            _report("AsyncLLM.add_request", exc)
            value = None
        token = _HANDOFF.set((asyncio.current_task(), value))
        try:
            return await original(self, request_id, prompt, *args, **kwargs)
        finally:
            _HANDOFF.reset(token)

    return add_request


def _wrap_add_request(original: Any) -> Any:
    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        submit_end_ts = time.monotonic()
        result = original(self, *args, **kwargs)
        try:
            req_state = self.request_states.get(_arg(args, kwargs, 0, "request").request_id)
            if req_state is not None:
                sidecar = req_state.__dict__.setdefault("_ascend_frontend", {})
                sidecar["submit_end_ts"] = submit_end_ts
                handoff = _HANDOFF.get()
                if handoff is not None and handoff[0] is asyncio.current_task() and handoff[1] is not None:
                    sidecar["tokenizer_time"] = handoff[1]
        except Exception as exc:
            _report("OutputProcessor.add_request", exc)
        return result

    return wrapper


def _record_finished(self: Any, args: tuple, kwargs: dict, *, before: int | None = None) -> None:
    # Keyed by the index of the request's ``FinishedRequestStats``, so the children of an n > 1 request keep one each.
    iteration_stats = _arg(args, kwargs, 2, "iteration_stats", default=None)
    if iteration_stats is None:  # vLLM passes None when it does not collect stats
        return
    after = len(iteration_stats.finished_requests)
    if after == 0 or (before is not None and after <= before):
        return
    req_state = _arg(args, kwargs, 0, "req_state")
    sidecar = getattr(req_state, "_ascend_frontend", None) or {}
    stats = req_state.stats
    finished = getattr(iteration_stats, "_ascend_finished", None)
    if finished is None:
        finished = iteration_stats._ascend_finished = {}
    finished[after - 1] = {
        "engine": getattr(req_state, "_ascend_diag", None),
        "num_local_cached_tokens": sidecar.get("num_local_cached_tokens"),
        "num_external_cached_tokens": sidecar.get("num_external_cached_tokens"),
        "remote_prefill_cached_tokens": req_state.remote_prefill_cached_tokens,
        "first_token_latency": stats.first_token_latency,
        "max_itl": sidecar.get("max_itl"),
        "queued_ts": stats.queued_ts,
        "tokenizer_time": sidecar.get("tokenizer_time"),
        "submit_end_ts": sidecar.get("submit_end_ts"),
        "child_index": req_state.request_index if req_state.parent_req is not None else None,
    }


def _wrap_update_stats_from_finished(original: Any) -> Any:
    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        before: int | None = None
        try:
            iteration_stats = _arg(args, kwargs, 2, "iteration_stats", default=None)
            if iteration_stats is not None:
                before = len(iteration_stats.finished_requests)
        except Exception as exc:
            _report(wrapper.__qualname__, exc)
        result = original(self, *args, **kwargs)
        try:
            _record_finished(self, args, kwargs, before=before)
        except Exception as exc:
            _report(wrapper.__qualname__, exc)
        return result

    return wrapper


def _unwrap(self: Any, args: tuple, kwargs: dict, outputs: Sequence[Any] | None = None) -> None:
    # Pops the carrier of every output first, then keeps on the ``RequestState`` what the finished request needs.
    # The outputs are read twice: materialize only if the caller passed a non-Sequence (e.g. a one-shot iterator).
    if outputs is None:
        raw_outputs = _arg(args, kwargs, 0, "engine_core_outputs")
        outputs = raw_outputs if isinstance(raw_outputs, Sequence) else list(raw_outputs)
    # Pass one: strip the carrier of every output, whatever else goes wrong below. The carrier is the engine's
    # own; it must never leave with an output, whether or not its request state can be read.
    carriers: dict[int, Any] = {}
    for index, output in enumerate(outputs):
        try:
            params = output.kv_transfer_params
            if isinstance(params, dict) and _DIAG_KEY in params:
                carriers[index] = params.pop(_DIAG_KEY)
                if not params:
                    output.kv_transfer_params = None  # it held the carrier and nothing else
        except Exception as exc:
            _report("OutputProcessor.process_outputs", exc)
    # Pass two: the request state of each output, by the carrier that was stripped from it.
    engine_core_timestamp = _arg(args, kwargs, 1, "engine_core_timestamp", default=None)
    for index, output in enumerate(outputs):
        try:
            diag = carriers.get(index)
            req_state = self.request_states.get(output.request_id)
            if req_state is None:
                continue  # already aborted: the carrier is dropped with the output
            if diag is not None:
                req_state._ascend_diag = diag
            sidecar = req_state.__dict__.setdefault("_ascend_frontend", {})
            if output.prefill_stats is not None:
                sidecar["num_local_cached_tokens"] = output.prefill_stats.num_local_cached_tokens
                sidecar["num_external_cached_tokens"] = output.prefill_stats.num_external_cached_tokens
            stats = req_state.stats
            # Read before IterationStats.update_from_output overwrites last_token_ts. An empty frame has no interval.
            has_output = bool(output.new_token_ids or getattr(output, "pooling_output", None) is not None)
            if (
                has_output
                and stats is not None
                and engine_core_timestamp is not None
                and not req_state.is_prefilling
                and stats.last_token_ts > 0
            ):
                itl = engine_core_timestamp - stats.last_token_ts
                if itl >= 0 and (sidecar.get("max_itl") is None or itl > sidecar["max_itl"]):
                    sidecar["max_itl"] = itl
        except Exception as exc:
            _report("OutputProcessor.process_outputs", exc)


def _wrap_process_outputs(original: Any) -> Any:
    # The outputs of a batch are read twice, once by the diag pass below and once by the original call
    # that follows: a caller may hand a one-shot iterator, so it is materialized here and the argument
    # replaced for both. The wrap fails open like the others: the original still runs, with what it was
    # given when anything here fails.
    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            outputs = _arg(args, kwargs, 0, "engine_core_outputs")
            if not isinstance(outputs, Sequence):
                outputs = list(outputs)
                if len(args) > 0:
                    args = (outputs, *args[1:])
                else:
                    kwargs["engine_core_outputs"] = outputs
            _unwrap(self, args, kwargs, outputs=outputs)
        except Exception as exc:
            _report(wrapper.__qualname__, exc)
        return original(self, *args, **kwargs)

    return wrapper


def _wrap_free_request(original: Any) -> Any:
    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        diag = None
        try:
            diag = _build_diag(_arg(args, kwargs, 0, "request"))
        except Exception as exc:
            _report("Scheduler._free_request", exc)
        result = original(self, *args, **kwargs)
        try:
            if diag is not None:
                # vLLM returns (kv_transfer_params, ec_transfer_params); the copy leaves the connector's dict as it is.
                if isinstance(result, tuple):
                    result = ({**(result[0] or {}), _DIAG_KEY: diag}, *result[1:])
                else:
                    result = {**(result or {}), _DIAG_KEY: diag}
        except Exception as exc:
            _report("Scheduler._free_request", exc)
        return result

    return wrapper


# patch_balance_schedule has already rebound the module-level name. The wraps go on the
# upstream base class, which every scheduler class in use inherits.
_SCHEDULER = next(
    cls
    for cls in _SCHEDULER_MODULE.Scheduler.__mro__
    if cls.__module__ == _SCHEDULER_MODULE.__name__ and cls.__name__ == "Scheduler"
)
_CHAT = functools.partial(_make_render_async, prompt_key="conversations", engine_inputs=lambda result: result[1])
_CMPL = functools.partial(_make_render_async, prompt_key="prompts", engine_inputs=lambda result: result)

# (sub-item, class, method, wrapper factory). None: ``schedule()``, timed through the ``Scheduler.__init__`` wrap.
MOUNTS = (
    ("B", OutputProcessor, "add_request", _wrap_add_request),
    ("C", OutputProcessor, "_update_stats_from_finished", _wrap_update_stats_from_finished),
    ("D", BaseRenderer, "render_chat_async", _CHAT),
    ("D", BaseRenderer, "render_cmpl_async", _CMPL),
    ("D", AsyncLLM, "add_request", _make_async_llm_add_request),
    ("F", Request, "update_block_hashes", _make_timed(0, on_self=True)),
    ("F", KVCacheManager, "get_computed_blocks", _make_timed(1, reentrant=True)),
    ("F", KVCacheManager, "get_computed_blocks_for_connector", _make_timed(1, reentrant=True)),
    ("F", KVCacheManager, "allocate_slots", _make_timed(2)),
    ("F", _SCHEDULER, "__init__", _wrap_scheduler_init),
    ("F", _SCHEDULER, "schedule", None),
    ("F", _SCHEDULER, "update_from_output", functools.partial(_guarded, _accumulate_step)),
    ("G", _SCHEDULER, "_set_kv_fetch_stage", functools.partial(_guarded, _settle_kv_fetch, after=True)),
    ("H", _SCHEDULER, "_free_request", _wrap_free_request),
    ("H", OutputProcessor, "process_outputs", _wrap_process_outputs),
)


def _mount_all() -> None:
    factories: dict[tuple[Any, str], Any] = {}
    for _, cls, method, make in MOUNTS:
        if make is not None:
            factories.setdefault((cls, method), make)
    missing = []
    for (cls, method), make in factories.items():
        original = getattr(cls, method, None)
        if getattr(original, _WRAP_MARK, False):
            continue  # a repeated mount does not wrap twice
        try:
            if original is None:
                raise AttributeError("the method does not exist in this vLLM")
            wrapper = make(original)
            setattr(wrapper, _WRAP_MARK, True)
            setattr(cls, method, wrapper)
        except Exception as exc:
            missing.append(f"{cls.__name__}.{method}")
            _report(f"mount {cls.__name__}.{method}", exc)
    mounted = len(factories) - len(missing)
    counts = f"mounted={mounted} expected={len(factories)}"
    if missing:
        logger.error("ascend_diag_selfcheck item=patch.mounts result=missing %s missing=%s", counts, ",".join(missing))
    else:
        logger.info("ascend_diag_selfcheck item=patch.mounts result=ok %s", counts)


_mount_all()
