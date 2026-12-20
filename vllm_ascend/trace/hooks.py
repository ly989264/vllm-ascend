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

A hook is a plain function. It receives ``self``, the wrapped instance, and
the arguments of the call bound by name, so it reads ``arguments["request"]``
rather than a positional index. Two scopes exist: ``platform`` covers the
API server and the engine core processes, ``worker`` the model runner and
the KV transfer workers. The records keep the names and line formats that
``tools/trace/parse_logs.py`` reads.

Nothing here replaces an attribute of a vLLM object with a logging stand-in.
``Request.status`` and ``Scheduler.running`` stay what vLLM defines: requests
that join the running queue, or that start waiting for a remote KV transfer,
are logged from the scheduler's own state around ``Scheduler.schedule``.
"""

import os
from dataclasses import dataclass
from typing import Any

from vllm.v1.request import RequestStatus

from vllm_ascend.trace.prof_wrapper import EnterHook, ExitHook, ItemHook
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

# Streamed chunks the timeline counts after the leading role chunk.
_STREAM_TOKEN_ACTIONS = {
    2: "First decode output token",
    3: "Second decode output token",
    4: "Third decode output token",
}
_STREAM_DONE_CHUNK = "data: [DONE]\n\n"


@dataclass(frozen=True)
class TraceTarget:
    """One wrapped function and the hooks called around it.

    ``on_item`` is for an async generator function: it runs before every
    yielded item instead of ``on_enter`` and ``on_exit``.
    """

    module: str
    function: str
    class_name: str
    on_enter: EnterHook | None = None
    on_exit: ExitHook | None = None
    on_item: ItemHook | None = None
    # A target of a component a deployment does not have is skipped quietly.
    optional: bool = False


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


# ---- API server and engine core -------------------------------------------------------------------------


def on_chat_request(self: Any, arguments: dict[str, Any]) -> None:
    from vllm_ascend.trace.utils import get_or_set_chat_request_id

    request_id = get_or_set_chat_request_id(arguments["request"], arguments.get("raw_request"))
    log_action("PD api server get request" if _is_prefill() else "Enter decode to generate", request_id)


def on_stream_item(self: Any, arguments: dict[str, Any], position: int, item: Any) -> None:
    """One streamed chunk of a chat completion, before it is sent to the client."""
    request_id = arguments.get("request_id") or "unknown"
    action = _STREAM_TOKEN_ACTIONS.get(position)
    if action is not None:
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
    try:
        self._trace_start_free_block_num = self.kv_cache_manager.block_pool.get_num_free_blocks()
    except Exception:
        self._trace_start_free_block_num = 0
    for request in getattr(self, "waiting", ()):
        log_action("try to schedule in waiting queue", request.request_id)
    self._trace_remote_kv_waiting = _waiting_for_remote_kv(self)


def on_schedule_exit(self: Any, arguments: dict[str, Any], result: Any) -> None:
    scheduler_output = result
    execute_model_start = now()
    scheduler_output.engine_core_str = f"{os.getpid()}-{execute_model_start}"
    scheduler_output.engine_step_start_time = getattr(self, "_trace_step_start", execute_model_start)
    scheduler_output.start_free_block_num = getattr(self, "_trace_start_free_block_num", 0)
    # The step carries its own start: under asynchronous scheduling the next
    # step is scheduled before this step's output is processed.
    scheduler_output.execute_model_start_time = execute_model_start
    # Requests that started to wait for a remote KV transfer in this call.
    # Only the requests' status is read; nothing is written to a request.
    already_waiting = getattr(self, "_trace_remote_kv_waiting", set())
    for request_id in sorted(_waiting_for_remote_kv(self) - already_waiting):
        log_action("Add need pulling sequence", request_id)
    new_requests = _request_ids(getattr(scheduler_output, "scheduled_new_reqs", None))
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    resumed = _request_ids(getattr(cached, "resumed_from_preemption", None))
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


def on_update_from_output_enter(self: Any, arguments: dict[str, Any]) -> None:
    self.execute_model_end_time = now()
    if _is_prefill():
        scheduler_output = arguments["scheduler_output"]
        for request_id in _request_ids(getattr(scheduler_output, "scheduled_new_reqs", None)):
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
    try:
        end_free_block_num = self.kv_cache_manager.block_pool.get_num_free_blocks()
    except Exception:
        end_free_block_num = 0
    kv_cache_usage = 0
    for engine_core_outputs in result.values() if isinstance(result, dict) else ():
        if getattr(engine_core_outputs, "scheduler_stats", None) is not None:
            kv_cache_usage = getattr(engine_core_outputs.scheduler_stats, "kv_cache_usage", 0)
            break
    kv_blocks_num = getattr(getattr(self, "kv_cache_config", None), "num_blocks", 0)
    log_raw(
        f"profile: {get_role()}_{ip_str}|{engine_step_start}|{engine_step_finish}|"
        f"{(engine_step_finish - engine_step_start) * 1000}|{running_reqs_num_after_step}|"
        f"{total_tokens}|{waiting_reqs_num_after_step}|{request_ids}|{batch_tokens}|{execute_model_start}|"
        f"{execute_model_end}|{(execute_model_end - execute_model_start) * 1000}|{kv_cache_usage}|{kv_blocks_num}|"
        f"{start_free_block_num}|{end_free_block_num}|{start_free_block_num - end_free_block_num}|"
        f"{_step_key(scheduler_output, f'{os.getpid()}-{engine_step_start}')}"
    )


def on_engine_core_inputs(self: Any, arguments: dict[str, Any]) -> None:
    from vllm.v1.engine import EngineCoreRequestType

    if getattr(self, "_trace_input_queue_wrapped", False):
        return
    original_put = self.input_queue.put_nowait

    def put_nowait(item, *put_args, **put_kwargs):
        request_type, request = item
        if request_type == EngineCoreRequestType.ADD:
            engine_request = request[0] if isinstance(request, tuple) and request else request
            request_id = getattr(engine_request, "request_id", "unknown")
            if _is_prefill():
                log_action("Start process request in prefill engine", request_id)
            else:
                log_action("Start to dispatch decode request", request_id)
        return original_put(item, *put_args, **put_kwargs)

    self.input_queue.put_nowait = put_nowait
    self._trace_input_queue_wrapped = True


def on_engine_core_outputs(self: Any, arguments: dict[str, Any]) -> None:
    if getattr(self, "_trace_output_queue_wrapped", False):
        return
    original_get = self.output_queue.get

    def get(*get_args, **get_kwargs):
        value = original_get(*get_args, **get_kwargs)
        if not isinstance(value, bytes) and _is_prefill():
            _client_index, engine_core_outputs = value
            for request in getattr(engine_core_outputs, "outputs", ()):
                log_action("Start to send output in prefill stage", request.request_id)
        return value

    self.output_queue.get = get
    self._trace_output_queue_wrapped = True


def on_engine_core_output_decoded(self: Any, arguments: dict[str, Any], result: Any) -> None:
    from vllm.v1.engine import EngineCoreOutputs

    if isinstance(result, EngineCoreOutputs) and _is_prefill():
        for request in getattr(result, "outputs", ()):
            log_action("Client get prefill output", request.request_id)


def on_output_async(self: Any, arguments: dict[str, Any], result: Any) -> None:
    from vllm.v1.engine import EngineCoreOutputs

    if isinstance(result, EngineCoreOutputs) and _is_prefill():
        for request in getattr(result, "outputs", ()):
            log_action("Pop output queues", request.request_id)
            log_action("Finish prefill pickle and start response", request.request_id)


# ---- worker -----------------------------------------------------------------------------------------------


def on_execute_model_enter(self: Any, arguments: dict[str, Any]) -> None:
    self._trace_main_model_start_time = now()
    if _is_prefill():
        scheduler_output = arguments.get("scheduler_output")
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
            f"profile_mainmodel: {get_role()}_{ip_str}|{start}|{end}|{(end - start) * 1000}|"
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
        log_raw(f"profile_mtpmodel: {get_role()}_{ip_str}|{start}|{end}|{(end - start) * 1000}|{_step_key(batch)}")


def on_start_load_kv(self: Any, arguments: dict[str, Any]) -> None:
    metadata = arguments.get("metadata")
    for request_id in getattr(metadata, "requests", None) or ():
        log_action("Start pull kv", request_id)


def on_get_finished(self: Any, arguments: dict[str, Any], result: Any) -> None:
    done_recving = result[1] if result and len(result) > 1 else set()
    for request_id in done_recving or ():
        log_action("Finish pull kv", request_id)


_SCHEDULERS = (
    ("vllm.v1.core.sched.scheduler", "Scheduler"),
    ("vllm_ascend.core.recompute_scheduler", "RecomputeScheduler"),
)

PLATFORM_TARGETS: tuple[TraceTarget, ...] = (
    TraceTarget(
        "vllm.entrypoints.openai.chat_completion.serving",
        "create_chat_completion",
        "OpenAIServingChat",
        on_enter=on_chat_request,
    ),
    TraceTarget(
        "vllm.entrypoints.openai.chat_completion.serving",
        "chat_completion_stream_generator",
        "OpenAIServingChat",
        on_item=on_stream_item,
    ),
    TraceTarget("vllm.v1.core.sched.scheduler", "add_request", "Scheduler", on_enter=on_scheduler_add_request),
    TraceTarget(
        "vllm.v1.core.sched.scheduler", "_update_from_kv_xfer_finished", "Scheduler", on_enter=on_kv_send_finished
    ),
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
for _module, _class in _SCHEDULERS:
    PLATFORM_TARGETS += (
        TraceTarget(_module, "schedule", _class, on_schedule_enter, on_schedule_exit, optional=_class != "Scheduler"),
        TraceTarget(
            _module,
            "update_from_output",
            _class,
            on_update_from_output_enter,
            on_update_from_output_exit,
            optional=_class != "Scheduler",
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
        "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator",
        "propose",
        "AscendTargetDependentARSpeculator",
        on_propose_enter,
        on_propose_exit,
        optional=True,
    ),
    TraceTarget(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector",
        "start_load_kv",
        "MooncakeConnectorWorker",
        on_enter=on_start_load_kv,
        optional=True,
    ),
    TraceTarget(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector",
        "get_finished",
        "MooncakeConnectorWorker",
        on_exit=on_get_finished,
        optional=True,
    ),
)

TARGETS_BY_SCOPE = {PLATFORM: PLATFORM_TARGETS, WORKER: WORKER_TARGETS}
