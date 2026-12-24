#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The timeline points of the on-demand trace, as typed hooks.

A hook is a plain function that receives ``self``, the wrapped instance, and the arguments of the call by name,
so it reads ``arguments["request"]`` instead of a positional index. The scopes are ``platform`` (the API server
and the engine core processes) and ``worker`` (the model runner and the KV transfer workers). No attribute of
a vLLM object is replaced by a logging stand-in: ``Request.status`` and ``Scheduler.running`` stay as vLLM
defines them, and requests that start waiting for a remote KV transfer are logged from the scheduler's own
state around ``Scheduler.schedule``. ``DyntraLBScheduler`` has a ``schedule()`` of its own that the trace does
not wrap, so requests it schedules produce no points of that boundary (F-40).
"""

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vllm.v1.request import RequestStatus

from vllm_ascend.trace.utils import (
    PREFILL,
    get_role,
    ip_str,
    log_action,
    log_raw,
    now,
    request_id_from_obj,
)

PLATFORM = "platform"
WORKER = "worker"
# (self, arguments by name) before a call; (self, arguments by name, result) after it;
# (self, arguments by name, 1-based position, item) before an item is yielded.
EnterHook = Callable[[Any, dict[str, Any]], None]
ExitHook = Callable[[Any, dict[str, Any], Any], None]
ItemHook = Callable[[Any, dict[str, Any], int, Any], None]
# Streamed chunks the timeline counts after the leading role chunk.
_STREAM_TOKEN_ACTIONS = {
    2: "First decode output token",
    3: "Second decode output token",
    4: "Third decode output token",
}
_STREAM_DONE_CHUNK = "data: [DONE]\n\n"
_logger = logging.getLogger(__name__)
_reported: set[tuple[str, int]] = set()
# Active step's engine_core_str on the current worker thread, set on execute_model entry so
# speculator.propose() (which receives InputBatch without engine_core_str) logs the same step key.
_worker_state = threading.local()


def safe_hook(label: str, hook: Callable[..., None], *args: Any) -> None:
    """Call a trace hook; one that fails is reported once per target and never reaches the traced call."""
    if hook is None:
        return
    try:
        hook(*args)
    except Exception as exc:
        if (label, id(hook)) not in _reported:
            _reported.add((label, id(hook)))
            _logger.warning(
                "Trace hook %s of %s failed and is skipped when it fails again (%s)", hook.__name__, label, exc
            )


@dataclass(frozen=True)
class TraceTarget:
    """One wrapped function and the hooks called around it.

    ``on_item`` is for an async generator function: it runs before every
    yielded item instead of ``on_enter`` and ``on_exit``. A target of a
    component a deployment does not have is skipped quietly when ``optional``.
    """

    module: str
    function: str
    class_name: str
    on_enter: EnterHook | None = None
    on_exit: ExitHook | None = None
    on_item: ItemHook | None = None
    optional: bool = False

    @property
    def label(self) -> str:
        """The target as the log names it."""
        return f"{self.class_name}.{self.function}" if self.class_name else self.function


def _is_prefill() -> bool:
    return get_role() == PREFILL


def _request_ids(requests: Any) -> list[str]:
    return [getattr(request, "req_id", None) or request_id_from_obj(request) for request in requests or ()]


def _step_key(obj: Any, fallback: str = "") -> str:
    return getattr(obj, "engine_core_str", fallback)


def _waiting_for_remote_kv(scheduler: Any) -> set[str]:
    """Ids of the waiting requests that wait for a remote KV transfer."""
    return {
        request.request_id
        for request in getattr(scheduler, "waiting", ())
        if getattr(request, "status", None) == RequestStatus.WAITING_FOR_REMOTE_KVS
    }


def _free_blocks(scheduler: Any) -> int:
    try:
        return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    except Exception:
        return 0


# ---- API server and engine core -------------------------------------------------------------------------


def on_chat_request(self: Any, arguments: dict[str, Any]) -> None:
    from vllm_ascend.trace.utils import get_or_set_chat_request_id

    request_id = get_or_set_chat_request_id(arguments["request"], arguments.get("raw_request"))
    log_action("PD api server get request" if _is_prefill() else "Enter decode to generate", request_id)


def on_stream_item(self: Any, arguments: dict[str, Any], position: int, item: Any) -> None:
    """One streamed chunk of a chat completion, before it is sent to the client."""
    request_id = arguments.get("request_id") or "unknown"
    if action := _STREAM_TOKEN_ACTIONS.get(position):
        log_action(action, request_id)
    if item == _STREAM_DONE_CHUNK:
        log_action("Finish decode pickle and start response", request_id)


def on_scheduler_add_request(self: Any, arguments: dict[str, Any]) -> None:
    if _is_prefill():
        log_action("Prefill add waiting queue", arguments["request"].request_id)


def on_kv_send_finished(self: Any, arguments: dict[str, Any]) -> None:
    output = arguments["kv_connector_output"]
    for request_id in getattr(output, "finished_sending", None) or ():
        if request_id in self.requests:
            log_action("Prefill free kv blocks", request_id)


def on_allocate_slots(self: Any, arguments: dict[str, Any], result: Any) -> None:
    request_id = arguments["request"].request_id
    delay_cache_blocks = arguments.get("delay_cache_blocks", False)
    if result and delay_cache_blocks is False and _is_prefill():
        log_action("Prefill get new_blocks", request_id)
    elif result and delay_cache_blocks:
        log_action("Add need pulling sequence", request_id)
    if result is None and _is_prefill():
        log_action("fail to add result of kv insufficient", request_id)


def on_schedule_enter(self: Any, arguments: dict[str, Any]) -> None:
    self._trace_step_start = now()
    self._trace_start_free_block_num = _free_blocks(self)
    for request in getattr(self, "waiting", ()):
        log_action("try to schedule in waiting queue", request.request_id)
    self._trace_remote_kv_waiting = _waiting_for_remote_kv(self)


def on_schedule_exit(self: Any, arguments: dict[str, Any], result: Any) -> None:
    scheduler_output = result
    execute_model_start = now()
    scheduler_output.engine_core_str = f"{os.getpid()}-{execute_model_start}"
    scheduler_output.engine_step_start_time = getattr(self, "_trace_step_start", execute_model_start)
    scheduler_output.start_free_block_num = getattr(self, "_trace_start_free_block_num", 0)
    # The step carries its own start: under asynchronous scheduling the next step is scheduled before this
    # step's output is processed.
    scheduler_output.execute_model_start_time = execute_model_start
    # Requests that started to wait for a remote KV transfer in this call: only their status is read.
    already_waiting = getattr(self, "_trace_remote_kv_waiting", set())
    for request_id in sorted(_waiting_for_remote_kv(self) - already_waiting):
        log_action("Add need pulling sequence", request_id)
    new_requests = _request_ids(getattr(scheduler_output, "scheduled_new_reqs", None))
    resumed = _request_ids(
        getattr(getattr(scheduler_output, "scheduled_cached_reqs", None), "resumed_from_preemption", None)
    )
    if _is_prefill():
        # Logged when the scheduler appended these requests to its running queue.
        for request_id in new_requests + resumed:
            log_action("success add to seq groups", request_id)
        for request_id in new_requests:
            log_action("Prefill start execute_model", request_id)
    else:
        for request_id in new_requests + resumed:
            log_action("Start append running sequence for decode", request_id)
        for request_id in new_requests:
            log_action("Start to send output", request_id)


def on_balance_schedule_enter(self: Any, arguments: dict[str, Any]) -> None:
    """Trace BalanceScheduler.schedule only when balance scheduling is active; otherwise it calls super()."""
    if getattr(self, "_balance_enabled", False):
        on_schedule_enter(self, arguments)


def on_balance_schedule_exit(self: Any, arguments: dict[str, Any], result: Any) -> None:
    """Trace BalanceScheduler.schedule exit only when balance scheduling is active."""
    if getattr(self, "_balance_enabled", False):
        on_schedule_exit(self, arguments, result)


def on_update_from_output_enter(self: Any, arguments: dict[str, Any]) -> None:
    self.execute_model_end_time = now()
    if _is_prefill():
        for request_id in _request_ids(getattr(arguments["scheduler_output"], "scheduled_new_reqs", None)):
            log_action("Prefill done execute_model", request_id)


def on_update_from_output_exit(self: Any, arguments: dict[str, Any], result: Any) -> None:
    scheduler_output = arguments["scheduler_output"]
    total_tokens = getattr(scheduler_output, "total_num_scheduled_tokens", 0)
    if not total_tokens:
        return
    engine_step_finish = now()
    engine_step_start = getattr(scheduler_output, "engine_step_start_time", engine_step_finish)
    start_free_block_num = getattr(scheduler_output, "start_free_block_num", 0)
    execute_model_start = getattr(scheduler_output, "execute_model_start_time", engine_step_start)
    execute_model_end = getattr(self, "execute_model_end_time", engine_step_finish)
    new_requests = getattr(scheduler_output, "scheduled_new_reqs", [])
    cached_requests = getattr(scheduler_output, "scheduled_cached_reqs", None)
    running_reqs_num_after_step = len(new_requests) + getattr(cached_requests, "num_reqs", 0)
    waiting_reqs_num_after_step = len(getattr(self, "waiting", ()))
    request_ids: list[str] = []
    batch_tokens: list[int] = []
    if _is_prefill():
        for request_id, num_scheduled_token in getattr(scheduler_output, "num_scheduled_tokens", {}).items():
            request_ids.append(request_id)
            batch_tokens.append(num_scheduled_token)
    else:
        total_tokens += sum(getattr(request, "num_computed_tokens", 0) for request in new_requests)
        total_tokens += sum(getattr(cached_requests, "num_computed_tokens", ()) or ())
    kv_cache_usage = 0
    for engine_core_outputs in result.values() if isinstance(result, dict) else ():
        if getattr(engine_core_outputs, "scheduler_stats", None) is not None:
            kv_cache_usage = getattr(engine_core_outputs.scheduler_stats, "kv_cache_usage", 0)
            break
    kv_blocks_num = getattr(getattr(self, "kv_cache_config", None), "num_blocks", 0)
    # The free block count at the end of the step is read once: the count the line prints and the one its
    # difference is taken from are the same reading, whatever the block pool does in between.
    end_free_block_num = _free_blocks(self)
    log_raw(
        f"profile: {get_role()}_{ip_str()}|{engine_step_start}|{engine_step_finish}|"
        f"{(engine_step_finish - engine_step_start) * 1000}|{running_reqs_num_after_step}|"
        f"{total_tokens}|{waiting_reqs_num_after_step}|{request_ids}|{batch_tokens}|{execute_model_start}|"
        f"{execute_model_end}|{(execute_model_end - execute_model_start) * 1000}|{kv_cache_usage}|{kv_blocks_num}|"
        f"{start_free_block_num}|{end_free_block_num}|{start_free_block_num - end_free_block_num}|"
        f"{_step_key(scheduler_output, f'{os.getpid()}-{engine_step_start}')}"
    )


def _log_request_taken_in(item: Any) -> None:
    """The ADD request the engine core takes in: ``item`` is what ``input_queue.put_nowait`` receives."""
    from vllm.v1.engine import EngineCoreRequestType

    request_type, request = item
    if request_type == EngineCoreRequestType.ADD:
        engine_request = request[0] if isinstance(request, tuple) and request else request
        request_id = getattr(engine_request, "request_id", "unknown")
        log_action(
            "Start process request in prefill engine" if _is_prefill() else "Start to dispatch decode request",
            request_id,
        )


def on_engine_core_inputs(self: Any, arguments: dict[str, Any]) -> None:
    """Log every request the engine core takes in; the queue wrapper isolates its hook like a typed hook (F-41)."""
    if getattr(self, "_trace_input_queue_wrapped", False):
        return
    original_put = self.input_queue.put_nowait

    def put_nowait(item, *put_args, **put_kwargs):
        safe_hook("EngineCoreProc.input_queue.put_nowait", _log_request_taken_in, item)
        return original_put(item, *put_args, **put_kwargs)

    self.input_queue.put_nowait = put_nowait
    self._trace_input_queue_wrapped = True


def _log_outputs_taken_out(value: Any) -> None:
    if not isinstance(value, bytes) and _is_prefill():
        for request in getattr(value[1], "outputs", ()):
            log_action("Start to send output in prefill stage", request.request_id)


def on_engine_core_outputs(self: Any, arguments: dict[str, Any]) -> None:
    """Log every output the engine core hands out; the queue wrapper isolates its hook like a typed hook (F-41)."""
    if getattr(self, "_trace_output_queue_wrapped", False):
        return
    original_get = self.output_queue.get

    def get(*get_args, **get_kwargs):
        value = original_get(*get_args, **get_kwargs)
        safe_hook("EngineCoreProc.output_queue.get", _log_outputs_taken_out, value)
        return value

    self.output_queue.get = get
    self._trace_output_queue_wrapped = True


def _log_prefill_outputs(result: Any, *actions: str) -> None:
    from vllm.v1.engine import EngineCoreOutputs

    if isinstance(result, EngineCoreOutputs) and _is_prefill():
        for request in result.outputs:
            for action in actions:
                log_action(action, request.request_id)


def on_engine_core_output_decoded(self: Any, arguments: dict[str, Any], result: Any) -> None:
    _log_prefill_outputs(result, "Client get prefill output")


def on_output_async(self: Any, arguments: dict[str, Any], result: Any) -> None:
    _log_prefill_outputs(result, "Pop output queues", "Finish prefill pickle and start response")


# ---- worker -----------------------------------------------------------------------------------------------


def on_execute_model_enter(self: Any, arguments: dict[str, Any]) -> None:
    self._trace_main_model_start_time = now()
    scheduler_output = arguments.get("scheduler_output")
    _worker_state.step_key = _step_key(scheduler_output)
    if _is_prefill():
        for request_id in _request_ids(getattr(scheduler_output, "scheduled_new_reqs", None)):
            log_action("Prefill start execute main model", request_id)


def on_execute_model_exit(self: Any, arguments: dict[str, Any], result: Any) -> None:
    scheduler_output = arguments.get("scheduler_output")
    if _is_prefill():
        for request_id in _request_ids(getattr(scheduler_output, "scheduled_new_reqs", None)):
            log_action("Prefill done execute main model", request_id)
    start = getattr(self, "_trace_main_model_start_time", None)
    if start is not None and not _is_prefill() and getattr(scheduler_output, "total_num_scheduled_tokens", 0):
        end = now()
        log_raw(
            f"profile_mainmodel: {get_role()}_{ip_str()}|{start}|{end}|{(end - start) * 1000}|"
            f"{_step_key(scheduler_output)}"
        )


def on_propose_enter(self: Any, arguments: dict[str, Any]) -> None:
    batch = arguments.get("input_batch")
    if batch is not None:
        self._trace_mtp_model_start_time = now()
        if _is_prefill():
            for request_id in getattr(batch, "req_ids", ()):
                log_action("Prefill start execute mtp model", request_id)


def on_propose_exit(self: Any, arguments: dict[str, Any], result: Any) -> None:
    batch = arguments.get("input_batch")
    if batch is None:
        return
    if _is_prefill():
        for request_id in getattr(batch, "req_ids", ()):
            log_action("Prefill done execute mtp model", request_id)
    start = getattr(self, "_trace_mtp_model_start_time", None)
    if start is not None and not _is_prefill() and getattr(batch, "num_tokens", 0):
        end = now()
        step_key = _step_key(batch) or getattr(_worker_state, "step_key", "")
        log_raw(f"profile_mtpmodel: {get_role()}_{ip_str()}|{start}|{end}|{(end - start) * 1000}|{step_key}")


def on_start_load_kv(self: Any, arguments: dict[str, Any]) -> None:
    for request_id in getattr(arguments.get("metadata"), "requests", None) or ():
        log_action("Start pull kv", request_id)


def on_get_finished(self: Any, arguments: dict[str, Any], result: Any) -> None:
    done_recving = result[1] if result and len(result) > 1 else set()
    for request_id in done_recving or ():
        log_action("Finish pull kv", request_id)


# ---- the targets of the two scopes ------------------------------------------------------------------------

_SERVING = "vllm.entrypoints.openai.chat_completion.serving"
_SCHEDULER = "vllm.v1.core.sched.scheduler"
_SPECULATOR = "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator"
_HYBRID = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector"
PLATFORM_TARGETS: tuple[TraceTarget, ...] = (
    TraceTarget(_SERVING, "create_chat_completion", "OpenAIServingChat", on_enter=on_chat_request),
    TraceTarget(_SERVING, "chat_completion_stream_generator", "OpenAIServingChat", on_item=on_stream_item),
    TraceTarget(_SCHEDULER, "add_request", "Scheduler", on_enter=on_scheduler_add_request),
    TraceTarget(_SCHEDULER, "_update_from_kv_xfer_finished", "Scheduler", on_enter=on_kv_send_finished),
    TraceTarget("vllm.v1.core.kv_cache_manager", "allocate_slots", "KVCacheManager", on_exit=on_allocate_slots),
    TraceTarget("vllm.v1.engine.core", "process_input_sockets", "EngineCoreProc", on_enter=on_engine_core_inputs),
    TraceTarget("vllm.v1.engine.core", "process_output_sockets", "EngineCoreProc", on_enter=on_engine_core_outputs),
    TraceTarget(
        "vllm.v1.serial_utils", "decode", "MsgpackDecoder", on_exit=on_engine_core_output_decoded, optional=True
    ),
    TraceTarget(
        "vllm.v1.engine.core_client", "get_output_async", "AsyncMPClient", on_exit=on_output_async, optional=True
    ),
)
WORKER_TARGETS: tuple[TraceTarget, ...] = (
    TraceTarget(
        "vllm_ascend.worker.v2.model_runner",
        "execute_model",
        "NPUModelRunner",
        on_execute_model_enter,
        on_execute_model_exit,
    ),
    TraceTarget(
        _SPECULATOR, "propose", "AscendTargetDependentARSpeculator", on_propose_enter, on_propose_exit, optional=True
    ),
    TraceTarget(_HYBRID, "start_load_kv", "MooncakeConnectorWorker", on_enter=on_start_load_kv, optional=True),
    TraceTarget(_HYBRID, "get_finished", "MooncakeConnectorWorker", on_exit=on_get_finished, optional=True),
)
# vLLM's base Scheduler plus vllm-ascend schedulers that override schedule() without delegating to super().
# RecomputeScheduler.update_from_output calls super().update_from_output(), so wrapping only Scheduler avoids
# double-firing. BalanceScheduler.schedule delegates to super() when disabled, guarded in its hooks.
PLATFORM_TARGETS += (
    TraceTarget(_SCHEDULER, "schedule", "Scheduler", on_schedule_enter, on_schedule_exit),
    TraceTarget(
        _SCHEDULER,
        "update_from_output",
        "Scheduler",
        on_update_from_output_enter,
        on_update_from_output_exit,
    ),
    TraceTarget(
        "vllm_ascend.core.recompute_scheduler",
        "schedule",
        "RecomputeScheduler",
        on_schedule_enter,
        on_schedule_exit,
        optional=True,
    ),
    TraceTarget(
        "vllm_ascend.patch.platform.patch_balance_schedule",
        "schedule",
        "BalanceScheduler",
        on_balance_schedule_enter,
        on_balance_schedule_exit,
        optional=True,
    ),
)

TARGETS_BY_SCOPE = {PLATFORM: PLATFORM_TARGETS, WORKER: WORKER_TARGETS}
