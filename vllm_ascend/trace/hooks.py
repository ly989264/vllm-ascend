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
state around ``Scheduler.schedule``. ``RecomputeScheduler``, ``BalanceScheduler`` and ``DyntraLBScheduler``
all have their ``schedule()`` boundary covered, and both ``AscendTargetDependentARSpeculator`` and
``AscendMultiModuleMTPSpeculator`` have their ``propose()`` covered.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import msgspec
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
# Streamed token actions keyed by 1-based real token count (ignoring role-only/usage-only/[DONE] frames).
_STREAM_TOKEN_ACTIONS = {
    1: "First decode output token",
    2: "Second decode output token",
    3: "Third decode output token",
}
_STREAM_DONE_CHUNK = "data: [DONE]\n\n"
_MAX_STREAM_COUNTERS = 4096
_MAX_STEP_META = 512
_logger = logging.getLogger(__name__)
_reported: set[tuple[str, int]] = set()
# Active step's step key on the current worker thread, set on execute_model entry so
# speculator.propose() (which receives InputBatch without engine_core_str) logs the same step key.
_worker_state = threading.local()
# Bounded per-stream emitted token counters keyed by (id(self), request_id).
_stream_counts_lock = threading.Lock()
_stream_token_counts: OrderedDict[tuple[int, str], int] = OrderedDict()
# Bounded in-process step metadata side-table for SchedulerOutput instances that cannot carry dynamic
# attributes (e.g. msgspec.Struct without engine_core_str in __struct_fields__).
_step_meta_lock = threading.Lock()
_step_meta_by_id: OrderedDict[int, dict[str, Any]] = OrderedDict()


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


def _is_struct_without_step_key(obj: Any) -> bool:
    """True when ``obj`` is a ``msgspec.Struct`` whose schema omits ``engine_core_str`` (stripped on IPC)."""
    if not isinstance(obj, msgspec.Struct):
        return False
    struct_fields = getattr(type(obj), "__struct_fields__", ())
    return "engine_core_str" not in struct_fields


def step_fingerprint(scheduler_output: Any, *, owner: Any = None, dp_rank: int | None = None) -> str:
    """Deterministic step identifier derived solely from IPC-preserved ``SchedulerOutput`` fields.

    Used whenever ``engine_core_str`` is absent or cannot survive ``msgspec.Struct`` IPC serialization,
    so EngineCore and Worker independently compute the exact same step key. The prefix embeds the fixed
    DP / core index (``dp<rank>-step-<hex>`` or ``core0-step-<hex>``) so ``tools/trace/parse_logs.py``
    groups all steps of one EngineCore into a single die-load column group instead of matching random
    decimal digits inside the hex hash.
    """
    if scheduler_output is None:
        return ""
    total = getattr(scheduler_output, "total_num_scheduled_tokens", None)
    num_sched = getattr(scheduler_output, "num_scheduled_tokens", None)
    new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
    cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
    finished = getattr(scheduler_output, "finished_req_ids", None)
    if total is None and num_sched is None and new_reqs is None and cached_reqs is None and finished is None:
        return ""

    prefix = "core0"
    if isinstance(dp_rank, int) and not isinstance(dp_rank, bool):
        prefix = f"dp{dp_rank}"
    else:
        pconf = getattr(getattr(owner, "vllm_config", None), "parallel_config", None)
        if pconf is not None:
            rank = getattr(pconf, "data_parallel_rank", None)
            size = getattr(pconf, "data_parallel_size", 1) or 1
            if isinstance(rank, int) and not isinstance(rank, bool) and (size > 1 or rank > 0):
                prefix = f"dp{rank}"
        if prefix == "core0":
            env_rank = os.getenv("VLLM_DP_RANK")
            if env_rank is not None:
                stripped = env_rank.strip()
                if stripped.isdigit():
                    env_size = os.getenv("VLLM_DP_SIZE", "1").strip()
                    if stripped != "0" or (env_size.isdigit() and int(env_size) > 1):
                        prefix = f"dp{stripped}"

    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(f"tot={total or 0};".encode())
    if isinstance(num_sched, dict):
        for req_id, ntok in sorted(num_sched.items(), key=lambda kv: str(kv[0])):
            hasher.update(f"s:{req_id}={ntok};".encode())
    for req in new_reqs or ():
        rid = getattr(req, "req_id", None) or getattr(req, "request_id", None)
        comp = getattr(req, "num_computed_tokens", 0)
        b_ids = getattr(req, "block_ids", None)
        hasher.update(f"n:{rid}:{comp}:{b_ids!r};".encode())
    if cached_reqs is not None:
        c_ids = getattr(cached_reqs, "req_ids", None) or ()
        c_comp = getattr(cached_reqs, "num_computed_tokens", None) or ()
        c_blocks = getattr(cached_reqs, "new_block_ids", None) or ()
        c_resumed = getattr(cached_reqs, "resumed_req_ids", None)
        if c_resumed is None:
            c_resumed = getattr(cached_reqs, "resumed_from_preemption", None)
        for idx, rid in enumerate(c_ids):
            comp = c_comp[idx] if idx < len(c_comp) else 0
            blk = c_blocks[idx] if idx < len(c_blocks) else None
            hasher.update(f"c:{rid}:{comp}:{blk!r};".encode())
        if c_resumed:
            hasher.update(f"res:{sorted(str(r) for r in c_resumed)};".encode())
    spec_tokens = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
    if isinstance(spec_tokens, dict) and spec_tokens:
        for req_id, toks in sorted(spec_tokens.items(), key=lambda kv: str(kv[0])):
            hasher.update(f"sp:{req_id}={toks!r};".encode())
    ext_tokens = getattr(scheduler_output, "num_external_computed_tokens", None)
    if ext_tokens is not None:
        if isinstance(ext_tokens, dict):
            for req_id, ntok in sorted(ext_tokens.items(), key=lambda kv: str(kv[0])):
                hasher.update(f"ext:{req_id}={ntok};".encode())
        else:
            hasher.update(f"ext={ext_tokens};".encode())
    enc_inputs = getattr(scheduler_output, "scheduled_encoder_inputs", None)
    if isinstance(enc_inputs, dict) and enc_inputs:
        for req_id, e_in in sorted(enc_inputs.items(), key=lambda kv: str(kv[0])):
            hasher.update(f"enc:{req_id}={e_in!r};".encode())
    preempted = getattr(scheduler_output, "preempted_req_ids", None)
    if preempted:
        for rid in sorted(str(r) for r in preempted):
            hasher.update(f"p:{rid};".encode())
    if finished:
        for rid in sorted(str(r) for r in finished):
            hasher.update(f"f:{rid};".encode())
    free_mm = getattr(scheduler_output, "free_encoder_mm_hashes", None)
    if free_mm:
        for h in sorted(str(x) for x in free_mm):
            hasher.update(f"mm:{h};".encode())
    return f"{prefix}-step-{hasher.hexdigest()}"


def step_key_for(obj: Any, fallback: str = "", *, owner: Any = None, dp_rank: int | None = None) -> str:
    """Resolve the step key for a ``SchedulerOutput`` or ``InputBatch`` across both pickle and msgspec IPC."""
    if obj is None:
        return fallback
    # Prefer in-process metadata side-table if present (handles msgspec.Struct on EngineCore side).
    with _step_meta_lock:
        meta = _step_meta_by_id.get(id(obj))
        if meta is not None and meta.get("obj") is obj and meta.get("engine_core_str"):
            return meta["engine_core_str"]
    direct = getattr(obj, "engine_core_str", None)
    if isinstance(direct, str) and direct:
        return direct
    fp = step_fingerprint(obj, owner=owner, dp_rank=dp_rank)
    return fp or fallback


def _step_key(obj: Any, fallback: str = "", *, owner: Any = None) -> str:
    return step_key_for(obj, fallback, owner=owner)


def _record_step_meta(scheduler_output: Any, meta: dict[str, Any]) -> None:
    with _step_meta_lock:
        key = id(scheduler_output)
        _step_meta_by_id[key] = {"obj": scheduler_output, **meta}
        _step_meta_by_id.move_to_end(key)
        while len(_step_meta_by_id) > _MAX_STEP_META:
            _step_meta_by_id.popitem(last=False)


def _pop_step_meta(scheduler_output: Any) -> dict[str, Any]:
    with _step_meta_lock:
        meta = _step_meta_by_id.get(id(scheduler_output))
        if meta is not None and meta.get("obj") is scheduler_output:
            _step_meta_by_id.pop(id(scheduler_output), None)
            return meta
    return {}


def _is_token_stream_chunk(item: Any) -> bool:
    """Return True only when an SSE stream chunk contains an actual generated token/tool delta.

    Ignores leading role-only frames (``{"delta": {"role": "assistant", "content": ""}}``),
    empty finish frames, trailing ``usage``-only frames (``"choices": []``), SSE keepalives,
    and ``data: [DONE]``.
    """
    if not isinstance(item, str):
        return False
    stripped = item.strip()
    if not stripped or stripped.startswith(":"):
        return False
    if stripped == "data: [DONE]":
        return False
    if stripped.startswith("data:"):
        payload_text = stripped[5:].strip()
        if not payload_text or payload_text == "[DONE]":
            return False
        try:
            payload = json.loads(payload_text)
        except Exception:
            return False
        if not isinstance(payload, dict):
            return False
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return False
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                for field in ("content", "reasoning_content", "reasoning", "tool_calls", "function_call"):
                    val = delta.get(field)
                    if val:
                        return True
            if choice.get("text"):
                return True
        return False
    # Non-SSE string fallback (legacy unit tests): treat non-empty text other than a bare "role" placeholder as a token.
    return stripped.lower() != "role"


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
    stream_key = (id(self), str(request_id))
    if isinstance(item, str) and (item == _STREAM_DONE_CHUNK or item.strip() == "data: [DONE]"):
        with _stream_counts_lock:
            _stream_token_counts.pop(stream_key, None)
        log_action("Finish decode pickle and start response", request_id)
        return
    with _stream_counts_lock:
        if position == 1:
            _stream_token_counts[stream_key] = 0
        count = _stream_token_counts.get(stream_key, 0)
        if _is_token_stream_chunk(item):
            count += 1
            _stream_token_counts[stream_key] = count
            _stream_token_counts.move_to_end(stream_key)
            while len(_stream_token_counts) > _MAX_STREAM_COUNTERS:
                _stream_token_counts.popitem(last=False)
            action = _STREAM_TOKEN_ACTIONS.get(count)
        else:
            action = None
    if action:
        log_action(action, request_id)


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
    engine_step_start = getattr(self, "_trace_step_start", execute_model_start)
    start_free_block_num = getattr(self, "_trace_start_free_block_num", 0)
    if _is_struct_without_step_key(scheduler_output):
        # msgspec.Struct drops non-schema dynamic attributes on IPC; use the deterministic
        # content-derived fingerprint on BOTH EngineCore and Worker so their step keys match.
        step_key = step_fingerprint(scheduler_output, owner=self) or f"{os.getpid()}-{execute_model_start}"
        _record_step_meta(
            scheduler_output,
            {
                "engine_core_str": step_key,
                "engine_step_start_time": engine_step_start,
                "start_free_block_num": start_free_block_num,
                "execute_model_start_time": execute_model_start,
            },
        )
    else:
        step_key = f"{os.getpid()}-{execute_model_start}"
        with suppress(Exception):
            scheduler_output.engine_core_str = step_key
            scheduler_output.engine_step_start_time = engine_step_start
            scheduler_output.start_free_block_num = start_free_block_num
            # The step carries its own start: under asynchronous scheduling the next step is scheduled before this
            # step's output is processed.
            scheduler_output.execute_model_start_time = execute_model_start
        if getattr(scheduler_output, "engine_core_str", None) != step_key:
            _record_step_meta(
                scheduler_output,
                {
                    "engine_core_str": step_fingerprint(scheduler_output, owner=self) or step_key,
                    "engine_step_start_time": engine_step_start,
                    "start_free_block_num": start_free_block_num,
                    "execute_model_start_time": execute_model_start,
                },
            )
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
    step_meta = _pop_step_meta(scheduler_output)
    engine_step_start = step_meta.get(
        "engine_step_start_time", getattr(scheduler_output, "engine_step_start_time", engine_step_finish)
    )
    start_free_block_num = step_meta.get(
        "start_free_block_num", getattr(scheduler_output, "start_free_block_num", 0)
    )
    execute_model_start = step_meta.get(
        "execute_model_start_time", getattr(scheduler_output, "execute_model_start_time", engine_step_start)
    )
    step_key = step_meta.get("engine_core_str") or _step_key(
        scheduler_output, f"{os.getpid()}-{engine_step_start}", owner=self
    )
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
        f"{step_key}"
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
    _worker_state.step_key = _step_key(scheduler_output, owner=self)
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
            f"{_step_key(scheduler_output, owner=self)}"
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
_MULTI_MODULE_MTP_SPECULATOR = "vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator"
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
    TraceTarget(
        _MULTI_MODULE_MTP_SPECULATOR,
        "propose",
        "AscendMultiModuleMTPSpeculator",
        on_propose_enter,
        on_propose_exit,
        optional=True,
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
    TraceTarget(
        "vllm_ascend.core.dyntra_lb_scheduler",
        "schedule",
        "DyntraLBScheduler",
        on_schedule_enter,
        on_schedule_exit,
        optional=True,
    ),
)

TARGETS_BY_SCOPE = {PLATFORM: PLATFORM_TARGETS, WORKER: WORKER_TARGETS}
