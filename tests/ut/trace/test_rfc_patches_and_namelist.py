#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Regression tests for the trace hot-path patches and the packaged namelist.

Covers the defects of the original RFC trace listed in problem table one:
#1 (switch off must not touch vLLM), #2 (hot-path fail-open), #8 (real first/second/third
token), #9 (overlapping steps keep their own timing), #10 (step key that survives the
EngineCore -> worker IPC) and #12 (targets adapted to vLLM 0.35.0 / current Mooncake).
"""

import ast
import asyncio
import importlib
import importlib.util
import inspect
import logging
import queue
import textwrap
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from starlette.requests import Request as RawRequest
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.entrypoints.generate.base.protocol import DeltaFunctionCall, DeltaToolCall, RequestResponseMetadata, UsageInfo
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    DeltaMessage,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, EngineCoreRequestType
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

import vllm_ascend.trace.utils as trace_utils
from vllm_ascend.trace import patcher
from vllm_ascend.trace.prof_wrapper import marker_prof_wrapper

NAMELIST_PATH = Path(trace_utils.__file__).with_name("tracelogger_namelist.yml")
WRAPPED_ATTR = "__vllm_ascend_trace_wrapped__"
_MISSING = object()
DONE_CHUNK = "data: [DONE]\n\n"

# Captured at import time, before any test applies a trace patch.
_PRISTINE_STREAM_GENERATOR = OpenAIServingChat.__dict__["chat_completion_stream_generator"]


# --------------------------------------------------------------------------- helpers


class _ActionLog:
    """Stands in for ``log_action`` and records ``(action, request_id)`` pairs."""

    def __init__(self, fail=False):
        self.actions = []
        self.fail = fail

    def __call__(self, action, request_id, role=None, timestamp=None):
        if self.fail:
            raise OSError("disk full")
        self.actions.append((action, request_id))


def _platform_patch():
    return importlib.import_module("vllm_ascend.patch.platform.patch_trace")


def _step_key():
    return importlib.import_module("vllm_ascend.trace.step_key")


def _namelist_targets(scope):
    with NAMELIST_PATH.open("r", encoding="utf-8") as file:
        targets = yaml.safe_load(file)["targets"]
    return [target for target in targets if target.get("trace_scope") == scope]


def _target(scope, module_suffix, function_name):
    matches = [
        target
        for target in _namelist_targets(scope)
        if target["module"].endswith(module_suffix) and target["function_name"] == function_name
    ]
    assert matches, f"no {scope} trace target {module_suffix}:{function_name} in {NAMELIST_PATH.name}"
    return matches[0]


def _base_scheduler_target(function_name):
    """The target that hooks vLLM's own ``Scheduler`` (every vllm-ascend scheduler derives from it)."""
    matches = [
        target
        for target in _namelist_targets("platform")
        if target["function_name"] == function_name
        and target["module"].endswith(("sched.scheduler:Scheduler", "patch_trace:UpstreamScheduler"))
    ]
    assert matches, f"no base scheduler trace target for {function_name}"
    return matches[0]


def _wrapped(target, original):
    """Wrap ``original`` exactly like the patcher does, with the snippets of a namelist target."""
    params = _target_params(target)
    return marker_prof_wrapper(original, params)


def _target_params(target):
    """The parameters the patcher passes for a namelist target."""
    return {
        "entry_operation": target.get("entry_operation"),
        "exit_operation": target.get("exit_operation"),
        "finally_operation": target.get("finally_operation"),
    }


def _namespace(obj, args=(), kwargs=None, result=None):
    """The per-call namespace ``prof_wrapper`` hands to the entry / exit snippets of one call."""
    return {"self": obj, "args": args, "kwargs": kwargs or {}, "result": result}


def _exec(snippet, namespace):
    exec(snippet, namespace)


@contextmanager
def _frozen_time(monkeypatch, now):
    with monkeypatch.context() as patched:
        patched.setattr(time, "time", lambda: now)
        yield


def _raw_request(request_id_header=None):
    headers = [] if request_id_header is None else [(b"x-request-id", request_id_header.encode())]
    return RawRequest({"type": "http", "headers": headers})


def _engine_request(request_id="req-1"):
    return Request(request_id, [1, 2, 3], SamplingParams(max_tokens=4), None)


def _chat_request():
    return ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], model="m")


def _prefill_step(req_id="chatcmpl-abc"):
    return SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=[1, 2, 3],
                mm_features=[],
                sampling_params=SamplingParams(max_tokens=8),
                pooling_params=None,
                block_ids=([1, 2],),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=[1, 2, 3],
            )
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={req_id: 3},
        total_num_scheduled_tokens=3,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def _decode_step():
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=["chatcmpl-a", "chatcmpl-b"],
            new_token_ids=[[], []],
            new_block_ids=[None, None],
            num_computed_tokens=[10, 10],
            num_output_tokens=[1, 1],
        ),
        num_scheduled_tokens={"chatcmpl-a": 1, "chatcmpl-b": 1},
        total_num_scheduled_tokens=2,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def _fake_scheduler():
    return SimpleNamespace(
        running=[],
        waiting=[],
        kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 0)),
        kv_cache_config=SimpleNamespace(num_blocks=0),
    )


def _last_field(line):
    return line.rstrip().split("|")[-1]


def _chunk(delta=None, finish_reason=None, choices=None, usage=None):
    """Build a real stream chunk as ``chat_completion_stream_generator_raw`` emits it."""
    if choices is None:
        choices = [
            ChatCompletionResponseStreamChoice(
                index=0, delta=delta or DeltaMessage(), logprobs=None, finish_reason=finish_reason
            )
        ]
    return ChatCompletionStreamResponse(model="m", choices=choices, usage=usage)


def _sse(chunk):
    """Serialise a chunk exactly like ``OpenAIServingChat.chat_completion_stream_generator``."""
    return f"data: {chunk.model_dump_json(exclude_unset=True, exclude_none=not chunk.choices)}\n\n"


def _streaming_server(chunks):
    """A real ``OpenAIServingChat`` whose raw stream yields ``chunks`` (no engine needed)."""

    async def raw_stream(self, *args, **kwargs):
        for chunk in chunks:
            yield chunk

    server = object.__new__(OpenAIServingChat)
    server.chat_completion_stream_generator_raw = raw_stream
    return server


def _stream_args(server):
    """Arguments vLLM passes to ``chat_completion_stream_generator`` (serving.py:431-440)."""
    return (
        server,
        None,
        None,
        "chatcmpl-abc",
        "model",
        [],
        None,
        RequestResponseMetadata(request_id="chatcmpl-abc"),
    )


async def _collect(stream, sink):
    async for chunk in stream:
        sink.append(chunk)
    return sink


def _run_stream(monkeypatch, raw_chunks):
    """Drive the real ``chat_completion_stream_generator`` fed with ``raw_chunks``.

    Returns the yielded SSE frames and ``[(action, index of the frame being processed)]``.
    """
    patch = _reload_platform_patch(monkeypatch, enabled=True)
    logged, yielded = [], []

    def log(action, request_id, role=None):
        logged.append((action, len(yielded)))

    monkeypatch.setattr(patch, "log_action", log)
    server = _streaming_server(raw_chunks)
    stream = OpenAIServingChat.chat_completion_stream_generator(*_stream_args(server))
    asyncio.run(_collect(stream, yielded))
    return yielded, logged


def _run_raw_stream(monkeypatch, frames):
    """Drive the patched generator over a fake original that yields raw SSE ``frames``."""

    async def original(self, *args, **kwargs):
        for frame in frames:
            yield frame

    patch = _reload_platform_patch(monkeypatch, enabled=True, original=original)
    logged, yielded = [], []

    def log(action, request_id, role=None):
        logged.append((action, len(yielded)))

    monkeypatch.setattr(patch, "log_action", log)
    stream = OpenAIServingChat.chat_completion_stream_generator(*_stream_args(None))
    asyncio.run(_collect(stream, yielded))
    return yielded, logged


def _reload_platform_patch(monkeypatch, enabled, original=_PRISTINE_STREAM_GENERATOR):
    """Import the platform patch module the way ``vllm_ascend.patch.platform`` does, under ``enabled``."""
    if enabled:
        monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    else:
        monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    patcher._APPLIED_SCOPES.discard("platform")
    for name in ("status", "_vllm_ascend_trace_status_patched"):
        if name in Request.__dict__:
            delattr(Request, name)
    OpenAIServingChat.chat_completion_stream_generator = original
    return importlib.reload(_platform_patch())


@pytest.fixture(autouse=True)
def _restore_patched_classes():
    """Undo every class attribute, vLLM patch and module state a trace test may install."""
    snapshots = []
    for scope in ("platform", "worker"):
        for target in _namelist_targets(scope):
            module_name, _, class_name = target["module"].partition(":")
            try:
                module = importlib.import_module(module_name)
                owner = getattr(module, class_name) if class_name else module
            except (ImportError, AttributeError):
                continue
            snapshots.append((owner, target["function_name"], owner.__dict__.get(target["function_name"], _MISSING)))
    snapshots.append((Request, "status", Request.__dict__.get("status", _MISSING)))
    snapshots.append(
        (
            Request,
            "_vllm_ascend_trace_status_patched",
            Request.__dict__.get("_vllm_ascend_trace_status_patched", _MISSING),
        )
    )
    snapshots.append(
        (
            OpenAIServingChat,
            "chat_completion_stream_generator",
            OpenAIServingChat.__dict__.get("chat_completion_stream_generator", _MISSING),
        )
    )
    applied_scopes = set(patcher._APPLIED_SCOPES)
    yield
    for owner, name, value in snapshots:
        if value is _MISSING:
            if name in owner.__dict__:
                delattr(owner, name)
        else:
            setattr(owner, name, value)
    patcher._APPLIED_SCOPES.clear()
    patcher._APPLIED_SCOPES.update(applied_scopes)
    if importlib.util.find_spec("vllm_ascend.trace.step_key") is not None:
        _step_key().reset_step_keys()


@pytest.fixture
def action_log(monkeypatch):
    log = _ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", log)
    monkeypatch.setattr(trace_utils, "log_raw", lambda message: None)
    return log


# --------------------------------------------------------------------------- 表一 #1


def test_switch_off_leaves_vllm_classes_untouched(monkeypatch):
    _reload_platform_patch(monkeypatch, enabled=False)

    assert "status" not in Request.__dict__
    assert OpenAIServingChat.chat_completion_stream_generator is _PRISTINE_STREAM_GENERATOR
    assert "platform" not in patcher._APPLIED_SCOPES


def test_switch_on_patches_vllm_classes(monkeypatch):
    _reload_platform_patch(monkeypatch, enabled=True)

    assert isinstance(Request.__dict__.get("status"), property)
    patched_generator = OpenAIServingChat.chat_completion_stream_generator
    assert patched_generator is not _PRISTINE_STREAM_GENERATOR
    assert patched_generator.__wrapped__ is _PRISTINE_STREAM_GENERATOR
    assert "platform" in patcher._APPLIED_SCOPES


def test_worker_switch_off_applies_nothing(monkeypatch):
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    original = NPUModelRunner.__dict__.get("execute_model", _MISSING)
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    patcher._APPLIED_SCOPES.discard("worker")
    patcher.apply_trace_patches("worker")
    assert getattr(NPUModelRunner.execute_model, WRAPPED_ATTR, False)
    if original is _MISSING:
        delattr(NPUModelRunner, "execute_model")
    else:
        NPUModelRunner.execute_model = original
    patcher._APPLIED_SCOPES.discard("worker")

    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    importlib.reload(importlib.import_module("vllm_ascend.patch.worker.patch_trace"))

    assert getattr(NPUModelRunner.execute_model, WRAPPED_ATTR, False) is False
    assert "worker" not in patcher._APPLIED_SCOPES


# --------------------------------------------------------------------------- 表一 #2


def test_request_status_is_stored_even_when_logging_fails(monkeypatch):
    patch = _reload_platform_patch(monkeypatch, enabled=True)
    request = _engine_request()
    monkeypatch.setattr(patch, "log_action", _ActionLog(fail=True))

    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS

    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_request_status_logs_waiting_for_remote_kvs(monkeypatch):
    patch = _reload_platform_patch(monkeypatch, enabled=True)
    log = _ActionLog()
    monkeypatch.setattr(patch, "log_action", log)
    request = _engine_request()

    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    request.status = RequestStatus.RUNNING

    assert log.actions == [("Add need pulling sequence", "req-1")]


def test_stream_wrapper_yields_every_chunk_when_logging_fails(monkeypatch):
    raw_chunks = [_chunk(DeltaMessage(role="assistant", content="")), _chunk(DeltaMessage(content="a"))]
    patch = _reload_platform_patch(monkeypatch, enabled=True)
    monkeypatch.setattr(patch, "log_action", _ActionLog(fail=True))
    server = _streaming_server(raw_chunks)
    stream = OpenAIServingChat.chat_completion_stream_generator(*_stream_args(server))

    assert asyncio.run(_collect(stream, [])) == [_sse(chunk) for chunk in raw_chunks] + [DONE_CHUNK]


def test_trace_running_list_appends_before_logging(monkeypatch):
    # The closures created by a snippet bind ``log_action`` when the snippet runs.
    monkeypatch.setattr(trace_utils, "log_action", _ActionLog(fail=True))
    scheduler = _fake_scheduler()
    _exec(_base_scheduler_target("schedule")["entry_operation"], _namespace(scheduler))
    item = SimpleNamespace(request_id="chatcmpl-abc")

    scheduler.running.append(item)

    assert list(scheduler.running) == [item]


def test_engine_core_queue_hooks_are_fail_open(monkeypatch):
    monkeypatch.setattr(trace_utils, "log_action", _ActionLog(fail=True))
    monkeypatch.setenv("ROLE", "prefill")
    executor = SimpleNamespace(input_queue=queue.Queue(), output_queue=queue.Queue())
    _exec(
        _target("platform", "engine.core:EngineCoreProc", "process_input_sockets")["entry_operation"],
        _namespace(executor),
    )
    _exec(
        _target("platform", "engine.core:EngineCoreProc", "process_output_sockets")["entry_operation"],
        _namespace(executor),
    )
    request = _engine_request()
    outputs = (7, EngineCoreOutputs(outputs=[EngineCoreOutput(request_id="req-1", new_token_ids=[1])]))

    executor.input_queue.put_nowait((EngineCoreRequestType.ADD, (request,)))
    executor.output_queue.put(outputs)

    assert executor.input_queue.get_nowait() == (EngineCoreRequestType.ADD, (request,))
    assert executor.output_queue.get() is outputs


def test_engine_core_queue_hooks_log_request_ids(monkeypatch):
    action_log = _ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", action_log)
    monkeypatch.setenv("ROLE", "decode")
    executor = SimpleNamespace(input_queue=queue.Queue(), output_queue=queue.Queue())
    _exec(
        _target("platform", "engine.core:EngineCoreProc", "process_input_sockets")["entry_operation"],
        _namespace(executor),
    )
    _exec(
        _target("platform", "engine.core:EngineCoreProc", "process_output_sockets")["entry_operation"],
        _namespace(executor),
    )
    monkeypatch.setenv("ROLE", "decode")
    request = _engine_request()
    outputs = (7, EngineCoreOutputs(outputs=[EngineCoreOutput(request_id="req-1", new_token_ids=[1])]))

    executor.input_queue.put_nowait((EngineCoreRequestType.ADD, (request,)))
    executor.output_queue.put(outputs)
    executor.output_queue.get()

    assert [action for action, _ in action_log.actions] == ["Start to dispatch decode request"]


# --------------------------------------------------------------------------- 表一 #8


def test_stream_wrapper_counts_only_chunks_with_generated_delta(monkeypatch):
    raw_chunks = [
        _chunk(DeltaMessage(role="assistant", content="")),  # role only
        _chunk(DeltaMessage()),  # empty delta
        _chunk(choices=[], usage=UsageInfo(prompt_tokens=3, completion_tokens=0, total_tokens=3)),  # usage only
        _chunk(DeltaMessage(content="Hello")),
        _chunk(DeltaMessage(content=" world")),
        _chunk(DeltaMessage(reasoning="thinking")),
        _chunk(finish_reason="stop"),  # the last chunk carries no delta
    ]

    yielded, logged = _run_stream(monkeypatch, raw_chunks)

    assert yielded == [_sse(chunk) for chunk in raw_chunks] + [DONE_CHUNK]
    assert logged == [
        ("First decode output token", 3),
        ("Second decode output token", 4),
        ("Third decode output token", 5),
        ("Finish decode pickle and start response", 7),
    ]


def test_stream_wrapper_counts_tool_call_deltas(monkeypatch):
    named_tool_call = DeltaToolCall(
        index=0, id="call-1", type="function", function=DeltaFunctionCall(name="f", arguments="")
    )
    raw_chunks = [
        _chunk(DeltaMessage(role="assistant", content="")),  # role only
        _chunk(DeltaMessage(tool_calls=[DeltaToolCall(index=0)])),  # tool call entry without any content
        _chunk(DeltaMessage(tool_calls=[named_tool_call])),
        _chunk(DeltaMessage(reasoning_content="thinking")),
        _chunk(DeltaMessage(tool_calls=[DeltaToolCall(index=0, function=DeltaFunctionCall(arguments="{}"))])),
    ]

    yielded, logged = _run_stream(monkeypatch, raw_chunks)

    assert yielded == [_sse(chunk) for chunk in raw_chunks] + [DONE_CHUNK]
    assert logged == [
        ("First decode output token", 2),
        ("Second decode output token", 3),
        ("Third decode output token", 4),
        ("Finish decode pickle and start response", 5),
    ]


def test_stream_wrapper_skips_frames_without_generated_delta(monkeypatch):
    frames = [
        "data: not json\n\n",  # not JSON
        "data: x\n\n",  # unknown payload
        'data: {"object": "error", "message": "boom"}\n\n',  # error frame without choices
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}\n\n',  # empty tool call entry
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}}]}\n\n',
        DONE_CHUNK,
    ]

    yielded, logged = _run_raw_stream(monkeypatch, frames)

    assert yielded == frames
    assert logged == [("First decode output token", 4), ("Finish decode pickle and start response", 5)]


def test_stream_wrapper_logs_only_the_first_token_of_a_short_stream(monkeypatch):
    raw_chunks = [_chunk(DeltaMessage(role="assistant", content="")), _chunk(DeltaMessage(content="Hi"))]

    yielded, logged = _run_stream(monkeypatch, raw_chunks)

    assert yielded == [_sse(chunk) for chunk in raw_chunks] + [DONE_CHUNK]
    assert logged == [("First decode output token", 1), ("Finish decode pickle and start response", 2)]


# --------------------------------------------------------------------------- 表一 #9


def test_overlapping_model_steps_keep_their_own_timing(monkeypatch):
    monkeypatch.setenv("ROLE", "decode")
    lines = []
    monkeypatch.setattr(trace_utils, "log_raw", lines.append)
    monkeypatch.setattr(trace_utils, "log_action", _ActionLog())
    target = _target("worker", "model_runner:NPUModelRunner", "execute_model")
    runner = SimpleNamespace()
    # Two ``execute_model`` calls overlap: the second one starts before the first one returns.
    step1 = _namespace(runner, args=(_prefill_step(),))
    step2 = _namespace(runner, args=(_prefill_step(),))

    with _frozen_time(monkeypatch, 100.000):
        _exec(target["entry_operation"], step1)
    with _frozen_time(monkeypatch, 100.048):
        _exec(target["entry_operation"], step2)
    with _frozen_time(monkeypatch, 100.080):
        step1["result"] = None
        _exec(target["exit_operation"], step1)
        step2["result"] = None
        _exec(target["exit_operation"], step2)

    mains = [line.split("|") for line in lines if line.startswith("profile_mainmodel:")]
    assert len(mains) == 2
    (start1, end1, cost1, key1), (start2, end2, cost2, key2) = (fields[1:5] for fields in mains)
    assert (float(start1), float(end1), float(cost1)) == (100.000, 100.080, pytest.approx(80.0))
    assert (float(start2), float(end2), float(cost2)) == (100.048, 100.080, pytest.approx(32.0))
    assert key1 != key2


def test_overlapping_engine_steps_keep_their_own_timing(monkeypatch):
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "ip_str", "10.0.0.9")
    lines = []
    monkeypatch.setattr(trace_utils, "log_raw", lines.append)
    monkeypatch.setattr(trace_utils, "log_action", _ActionLog())
    schedule = _base_scheduler_target("schedule")
    update = _base_scheduler_target("update_from_output")
    scheduler = _fake_scheduler()
    outputs = [_decode_step(), _decode_step()]
    schedule_calls = [_namespace(scheduler, result=output) for output in outputs]
    update_calls = [_namespace(scheduler, args=(output,), result={}) for output in outputs]

    # Step 2 is scheduled while step 1 still executes (async scheduling / batch queue).
    with _frozen_time(monkeypatch, 300.000):
        _exec(schedule["entry_operation"], schedule_calls[0])
    with _frozen_time(monkeypatch, 300.050):
        _exec(schedule["exit_operation"], schedule_calls[0])
        _exec(schedule["finally_operation"], schedule_calls[0])
        _exec(schedule["entry_operation"], schedule_calls[1])
    with _frozen_time(monkeypatch, 300.090):
        _exec(schedule["exit_operation"], schedule_calls[1])
        _exec(schedule["finally_operation"], schedule_calls[1])
        _exec(update["entry_operation"], update_calls[0])
    with _frozen_time(monkeypatch, 300.100):
        _exec(update["exit_operation"], update_calls[0])
        _exec(update["entry_operation"], update_calls[1])
    with _frozen_time(monkeypatch, 300.130):
        _exec(update["exit_operation"], update_calls[1])

    profiles = [line.split("|") for line in lines if line.startswith("profile:")]
    assert len(profiles) == 2
    first, second = profiles
    assert (float(first[1]), float(first[2]), float(first[3])) == (300.000, 300.100, pytest.approx(100.0))
    assert (float(second[1]), float(second[2]), float(second[3])) == (300.050, 300.130, pytest.approx(80.0))
    assert (float(first[9]), float(first[10])) == (300.050, 300.090)
    assert (float(second[9]), float(second[10])) == (300.090, 300.100)


# --------------------------------------------------------------------------- 表一 #10


def test_step_key_survives_real_msgpack_round_trip():
    step_key = _step_key()
    step = _prefill_step()
    step.engine_core_str = "4711-1700000000.0"  # what the original trace attached to the output

    decoded = MsgpackDecoder().decode(MsgpackEncoder().encode(step))

    assert isinstance(decoded, dict) and "engine_core_str" not in decoded
    assert step_key.scheduler_step_key(step) == step_key.worker_step_key(decoded)


def test_identical_consecutive_steps_get_different_keys():
    step_key = _step_key()

    first, second = step_key.scheduler_step_key(_decode_step()), step_key.scheduler_step_key(_decode_step())

    assert first != second
    assert first.rsplit("-", 1)[1] == second.rsplit("-", 1)[1]  # same content digest, different step index


def test_empty_steps_do_not_consume_a_step_index():
    step_key = _step_key()
    empty = SchedulerOutput.make_empty()

    assert step_key.scheduler_step_key(empty) is None
    assert step_key.worker_step_key(MsgpackDecoder().decode(MsgpackEncoder().encode(empty))) is None
    assert step_key.scheduler_step_key(_decode_step()).split("-")[1] == "0000000001"


def test_step_key_reads_attributes_and_mappings_alike():
    step_key = _step_key()

    assert step_key.scheduler_step_key(_decode_step()) == step_key.worker_step_key(
        MsgpackDecoder().decode(MsgpackEncoder().encode(_decode_step()))
    )


def test_profile_lines_of_one_step_share_the_key_across_msgpack(monkeypatch):
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "ip_str", "10.0.0.9")
    lines = []
    monkeypatch.setattr(trace_utils, "log_raw", lines.append)
    monkeypatch.setattr(trace_utils, "log_action", _ActionLog())
    step = _prefill_step()
    scheduler = _fake_scheduler()
    schedule = _wrapped(_base_scheduler_target("schedule"), lambda self, throttle_prefills=False: step)
    update = _wrapped(_base_scheduler_target("update_from_output"), lambda self, scheduler_output, model_output: {})
    execute = _wrapped(
        _target("worker", "model_runner:NPUModelRunner", "execute_model"),
        lambda self, so, intermediate_tensors=None: None,
    )
    propose = _wrapped(
        _target("worker", "speculator:AscendTargetDependentARSpeculator", "propose"),
        lambda self, input_batch, **kwargs: None,
    )

    with _frozen_time(monkeypatch, 200.000):
        schedule(scheduler)
    with _frozen_time(monkeypatch, 200.050):
        update(scheduler, step, None)
    # The worker only ever sees the scheduler output after the EngineCore -> worker serialisation.
    decoded = MsgpackDecoder().decode(MsgpackEncoder().encode(step))
    with _frozen_time(monkeypatch, 200.100):
        execute(SimpleNamespace(), decoded)
    with _frozen_time(monkeypatch, 200.300):
        propose(SimpleNamespace(), input_batch=SimpleNamespace(req_ids=["chatcmpl-abc"], num_tokens=3))

    profile = [line for line in lines if line.startswith("profile:")]
    main = [line for line in lines if line.startswith("profile_mainmodel:")]
    mtp = [line for line in lines if line.startswith("profile_mtpmodel:")]
    assert len(profile) == len(main) == len(mtp) == 1
    assert "|" not in _last_field(profile[0])
    assert _last_field(main[0]) == _last_field(profile[0])
    assert _last_field(mtp[0]) == _last_field(profile[0])


# --------------------------------------------------------------------------- review: AsyncScheduler
# #12 / P1-3: the default --async-scheduling path and the balance super() path


def test_async_scheduler_and_layerwise_variant_inherit_the_wrapped_schedule(monkeypatch):
    """The upstream schedule() entry covers every scheduler that does not override it; the
    default --async-scheduling path (AsyncScheduler) used to run no schedule hook at all."""
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    patcher._APPLIED_SCOPES.discard("platform")
    patcher.apply_trace_patches("platform")

    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    assert getattr(AsyncScheduler.schedule, WRAPPED_ATTR, False)

    async_scheduler_attrs = dict(vars(AsyncScheduler))
    try:
        from vllm_ascend.patch.platform.patch_layerwise_offload_scheduler import LayerwiseOffloadAsyncScheduler

        assert getattr(LayerwiseOffloadAsyncScheduler.schedule, WRAPPED_ATTR, False)
        assert LayerwiseOffloadAsyncScheduler.__dict__["__init__"] is not AsyncScheduler.__dict__["__init__"]
    finally:
        for name in set(vars(AsyncScheduler)) - set(async_scheduler_attrs):
            delattr(AsyncScheduler, name)
        for name, value in async_scheduler_attrs.items():
            setattr(AsyncScheduler, name, value)


def _balance_like_scheduler(balance_cls):
    """A subclass whose schedule() delegates to the wrapped base-class entry when balance is
    disabled (what BalanceScheduler.schedule does on its ``not self._balance_enabled`` path)."""

    class BalanceLike(balance_cls):
        def schedule(self, throttle_prefills=False):
            if not getattr(self, "balance_enabled", False):
                return super().schedule(throttle_prefills)
            return _prefill_step()

    return BalanceLike


def _drive_balance_like(monkeypatch, balance_enabled):
    import vllm.v1.core.sched.scheduler as scheduler_module

    balance_cls = scheduler_module.Scheduler  # BalanceScheduler after the platform patch rebind
    patch = _platform_patch()
    upstream_cls = patch._upstream_scheduler()
    schedule_target = _base_scheduler_target("schedule")
    actions = []

    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "log_action", lambda action, request_id, role=None: actions.append(action))
    monkeypatch.setattr(trace_utils, "log_raw", lambda message: None)

    def upstream_body(self, throttle_prefills=False):
        return _prefill_step()

    def balance_body(self, throttle_prefills=False):
        return _prefill_step()

    monkeypatch.setattr(upstream_cls, "schedule", upstream_body)
    monkeypatch.setattr(balance_cls, "schedule", balance_body)
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    patcher._APPLIED_SCOPES.discard("platform")
    patcher.apply_trace_patches("platform")

    balance_like = _balance_like_scheduler(balance_cls)
    # what the namelist does for the rebound Scheduler module attribute: the subclass override
    # gets the same anchored operations, so super().schedule() runs the inner wrapped entry
    balance_like.schedule = marker_prof_wrapper(
        balance_like.__dict__["schedule"],
        {
            "entry_operation": schedule_target["entry_operation"],
            "exit_operation": schedule_target["exit_operation"],
            "finally_operation": schedule_target.get("finally_operation"),
        },
    )
    scheduler = object.__new__(balance_like)  # the real __init__ needs a vllm_config; the hooks do not
    scheduler.running = []
    scheduler.waiting = [SimpleNamespace(request_id=f"chatcmpl-wait-{index}") for index in range(2)]
    scheduler.kv_cache_manager = SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 0))
    scheduler.kv_cache_config = SimpleNamespace(num_blocks=0)
    scheduler.balance_enabled = balance_enabled

    balance_like.schedule(scheduler)
    balance_like.schedule(scheduler)  # the re-entry guard must be cleared again after every call

    return actions, scheduler


def test_balance_super_path_records_every_step_once(monkeypatch):
    """BalanceScheduler.schedule() calls super().schedule() when balance is disabled: the
    wrapped base-class entry must not record the step a second time."""
    actions, scheduler = _drive_balance_like(monkeypatch, balance_enabled=False)

    assert actions.count("try to schedule in waiting queue") == 4  # two waiting requests, twice
    assert actions.count("Start to send output") == 2  # once per scheduled step of _decode_step
    assert getattr(scheduler, "_vllm_ascend_trace_in_schedule", False) is False  # the guard is cleared


def test_balance_enabled_path_records_every_step_once(monkeypatch):
    """With balance enabled the subclass algorithm runs without super(): one record per step."""
    actions, scheduler = _drive_balance_like(monkeypatch, balance_enabled=True)

    assert actions.count("try to schedule in waiting queue") == 4
    assert actions.count("Start to send output") == 2
    assert getattr(scheduler, "_vllm_ascend_trace_in_schedule", False) is False


# --------------------------------------------------------------------------- review: MTP propose
# P1-5: dummy / profile runs produce no record and no step key; both MTP speculators hooked


def _propose_target(module_suffix):
    return _target("worker", module_suffix, "propose")


def test_propose_hooks_filter_dummy_runs_by_keyword_and_position(monkeypatch, action_log):
    monkeypatch.setenv("ROLE", "prefill")
    _step_key().reset_step_keys()
    batch = SimpleNamespace(req_ids=["chatcmpl-abc"], num_tokens=3)
    positional = (
        batch,
        {},
        {},
        object(),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        True,
    )  # 13 positional arguments: dummy_run is the 13th

    def body(self, input_batch, *args, **kwargs):
        return None

    for module_suffix in ("speculator:AscendTargetDependentARSpeculator", "speculator:AscendMultiModuleMTPSpeculator"):
        target = _propose_target(module_suffix)
        wrapped = marker_prof_wrapper(body, _target_params(target))
        wrapped(None, *positional)
        wrapped(None, batch, dummy_run=True)
        wrapped(None, batch, is_profile=True)

    assert action_log.actions == []  # no _dummy_req_* record reaches the report


def test_propose_hooks_record_real_runs_with_the_step_key(monkeypatch, action_log):
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "ip_str", "10.0.0.9")
    lines = []
    monkeypatch.setattr(trace_utils, "log_raw", lines.append)
    _step_key().reset_step_keys()
    worker_step_key = _step_key().worker_step_key(_decode_step())
    batch = SimpleNamespace(req_ids=["chatcmpl-abc"], num_tokens=3)

    def body(self, input_batch, *args, **kwargs):
        return None

    target = _propose_target("speculator:AscendTargetDependentARSpeculator")
    wrapped = marker_prof_wrapper(body, _target_params(target))
    wrapped(None, batch, dummy_run=False)

    (line,) = [line for line in lines if line.startswith("profile_mtpmodel:")]
    assert _last_field(line) == worker_step_key


def test_propose_hooks_skip_the_step_key_for_dummy_runs(monkeypatch):
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "ip_str", "10.0.0.9")
    lines = []
    monkeypatch.setattr(trace_utils, "log_raw", lines.append)
    monkeypatch.setattr(trace_utils, "log_action", _ActionLog())
    _step_key().reset_step_keys()
    batch = SimpleNamespace(req_ids=["chatcmpl-abc"], num_tokens=3)

    def body(self, input_batch, *args, **kwargs):
        return None

    target = _propose_target("speculator:AscendTargetDependentARSpeculator")
    wrapped = marker_prof_wrapper(body, _target_params(target))
    wrapped(None, batch, dummy_run=True)

    assert [line for line in lines if "profile_mtpmodel:" in line] == []


def test_execute_model_entry_detects_positional_dummy_run(monkeypatch):
    """NPUModelRunner.execute_model receives dummy_run as its 3rd positional parameter; the
    step key must not be consumed for a positional dummy run either."""
    monkeypatch.setenv("ROLE", "decode")
    seen = {}
    monkeypatch.setattr(trace_utils, "log_raw", lambda message: None)

    def fake_worker_step_key(scheduler_output):
        seen["calls"] = seen.get("calls", 0) + 1
        return "key"

    import vllm_ascend.trace.step_key as step_key_module

    monkeypatch.setattr(step_key_module, "worker_step_key", fake_worker_step_key)
    target = _target("worker", "model_runner:NPUModelRunner", "execute_model")

    def body(self, scheduler_output, intermediate_tensors=None, dummy_run=False, *args, **kwargs):
        return None

    wrapped = marker_prof_wrapper(body, {"entry_operation": target["entry_operation"]})
    wrapped(None, _prefill_step(), None, True)  # 3rd positional argument: dummy_run
    wrapped(None, _prefill_step(), None, False, None, True)  # 5th positional argument: is_profile

    assert seen.get("calls", 0) == 0  # no dummy or profile run consumed a step key


# --------------------------------------------------------------------------- review round 2
# P1-2: V2 warmup_kernels synthetic steps; P1-3: cleanup in a finally operation; P2-2


def _warmup_step(req_id="_warmup_0_"):
    """A scheduler output as the V2 warmup helpers hand it to ``execute_model``."""
    return SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=[1, 2, 3],
                mm_features=[],
                sampling_params=SamplingParams(max_tokens=8),
                pooling_params=None,
                block_ids=([1, 2],),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=[1, 2, 3],
            )
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={req_id: 3},
        total_num_scheduled_tokens=3,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def test_synthetic_step_and_batch_detection():
    """``_warmup*`` / ``_dummy_req_*`` steps and batches are recognised by their request ids
    (also as a decoded mapping) or an ``is_dummy`` flag; a step that mixes a real id in is
    not synthetic."""
    step_key = _step_key()

    assert step_key.is_synthetic_step(_warmup_step("_warmup_0_"))
    assert step_key.is_synthetic_step(_warmup_step("_context_warmup_0_"))
    assert step_key.is_synthetic_step(_warmup_step("_v2_mixed_warmup_prefill_0_"))
    assert step_key.is_synthetic_step(_warmup_step("_dummy_req_0"))
    assert step_key.is_synthetic_step({"num_scheduled_tokens": {"_dummy_req_0": 2}, "total_num_scheduled_tokens": 2})
    assert step_key.is_synthetic_step(SimpleNamespace(is_dummy=True, total_num_scheduled_tokens=1))
    assert not step_key.is_synthetic_step(_prefill_step())
    mixed = _warmup_step("_warmup_0_")
    mixed.num_scheduled_tokens["chatcmpl-real"] = 4
    mixed.total_num_scheduled_tokens += 4
    assert not step_key.is_synthetic_step(mixed)  # a real request scheduled with it

    assert step_key.is_synthetic_batch(SimpleNamespace(is_dummy=True))
    assert step_key.is_synthetic_batch(SimpleNamespace(req_ids=["_context_warmup_0"]))
    assert step_key.is_synthetic_batch(SimpleNamespace(req_ids=["_v2_mixed_warmup_prefill_0_"]))
    assert not step_key.is_synthetic_batch(SimpleNamespace(req_ids=["chatcmpl-real"]))
    assert not step_key.is_synthetic_batch(SimpleNamespace(req_ids=["chatcmpl-real", "_warmup_0_"]))


def test_warmup_steps_do_not_shift_the_step_key(monkeypatch):
    """V2 ``warmup_kernels`` runs synthetic requests through the worker's ``execute_model``
    with ``dummy_run=False``: the warmup step gets no key and consumes no index, so the
    first real step still matches between the scheduler and the worker."""
    _step_key().reset_step_keys()

    assert _step_key().worker_step_key(_warmup_step()) is None
    assert _step_key().scheduler_step_key(_warmup_step()) is None
    # the warmup step locked no tag and consumed no index
    assert _step_key().scheduler_step_key(_prefill_step()) == _step_key().worker_step_key(_prefill_step())


def test_execute_model_hooks_skip_warmup_prefill_records(monkeypatch, action_log):
    """The warmup batches reach ``execute_model`` with ``dummy_run=False``: their synthetic
    requests must not leave prefill records (the loops used to log every
    ``scheduled_new_reqs`` entry unconditionally)."""
    monkeypatch.setenv("ROLE", "prefill")
    _step_key().reset_step_keys()
    target = _target("worker", "model_runner:NPUModelRunner", "execute_model")

    def body(self, scheduler_output, *args, **kwargs):
        return None

    wrapped = marker_prof_wrapper(body, _target_params(target))
    wrapped(None, _warmup_step("_warmup_0_"))
    wrapped(None, _warmup_step("_context_warmup_1_"))

    assert action_log.actions == []  # no fake "Prefill start/done execute main model" record
    wrapped(None, _prefill_step())  # a real step right after still records normally
    assert action_log.actions == [
        ("Prefill start execute main model", "chatcmpl-abc"),
        ("Prefill done execute main model", "chatcmpl-abc"),
    ]


def test_propose_hooks_skip_synthetic_warmup_batches(monkeypatch, action_log):
    """``propose`` on a warmup batch produces no record and no MTP line with a stale step key."""
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(trace_utils, "ip_str", "10.0.0.9")
    lines = []
    monkeypatch.setattr(trace_utils, "log_raw", lines.append)
    _step_key().reset_step_keys()
    worker_key = _step_key().worker_step_key(_decode_step())  # the last real step of this worker

    def body(self, input_batch, *args, **kwargs):
        return None

    target = _propose_target("speculator:AscendTargetDependentARSpeculator")
    wrapped = marker_prof_wrapper(body, _target_params(target))
    wrapped(None, SimpleNamespace(req_ids=["_v2_mixed_warmup_prefill_0_"], num_tokens=3))

    assert action_log.actions == []
    assert [line for line in lines if "profile_mtpmodel:" in line] == []  # no stale-key MTP line

    wrapped(None, SimpleNamespace(req_ids=["chatcmpl-abc"], num_tokens=3))  # a real batch still logs
    (line,) = [line for line in lines if "profile_mtpmodel:" in line]
    assert _last_field(line) == worker_key


def test_scheduler_entry_releases_the_reentry_guard_when_schedule_raises(monkeypatch):
    """A ``schedule()`` that raises must not leave the re-entry guard set: it used to stay
    ``True`` forever and silently kill the schedule record of every later step."""
    monkeypatch.setenv("ROLE", "decode")
    actions = []
    monkeypatch.setattr(trace_utils, "log_action", lambda action, request_id, role=None: actions.append(action))
    monkeypatch.setattr(trace_utils, "log_raw", lambda message: None)
    schedule_target = _base_scheduler_target("schedule")

    def failing(self, throttle_prefills=False):
        raise RuntimeError("engine fault")

    wrapped = marker_prof_wrapper(failing, _target_params(schedule_target))
    scheduler = _fake_scheduler()
    scheduler.waiting = [SimpleNamespace(request_id="chatcmpl-abc")]

    with pytest.raises(RuntimeError):
        wrapped(scheduler)

    assert getattr(scheduler, "_vllm_ascend_trace_in_schedule", False) is False

    def healthy(self, throttle_prefills=False):
        return _prefill_step()

    healthy_wrapped = marker_prof_wrapper(healthy, _target_params(schedule_target))
    healthy_wrapped(scheduler)

    # once for the failing call's entry, once for the healthy call: the guard no longer
    # swallows the second one
    assert actions.count("try to schedule in waiting queue") == 2


def test_create_chat_completion_resets_the_remembered_request_when_cancelled(monkeypatch):
    """A cancelled / failed chat call must not leak the remembered request (with its prompts):
    the reset runs in the finally operation, not only after a normal return.

    The assertion reads the ContextVar inside the call's task context: a ContextVar set
    inside ``asyncio.run`` never leaks to the outer context."""
    monkeypatch.setenv("ROLE", "prefill")
    monkeypatch.setattr(trace_utils, "log_action", _ActionLog())
    patch = _platform_patch()
    request = _chat_request()
    raw_request = _raw_request("job-1")

    async def cancelled(self, request, raw_request=None):
        raise asyncio.CancelledError

    create = _wrapped(
        _target("platform", "chat_completion.serving:OpenAIServingChat", "create_chat_completion"), cancelled
    )

    async def scenario():
        with pytest.raises(asyncio.CancelledError):
            await create(None, request, raw_request)
        return patch._CURRENT_CHAT_TRACE_REQUEST.get()

    assert asyncio.run(scenario()) is None


def test_schedule_entries_carry_the_guard_release_in_a_finally_operation():
    """Every schedule target releases the re-entry guard in ``finally_operation`` (which also
    runs when ``schedule()`` raises), and no longer in its exit operation."""
    schedule_targets = [target for target in _namelist_targets("platform") if target["function_name"] == "schedule"]
    assert len(schedule_targets) == 4  # default, Recompute, DyntraLB, upstream
    for target in schedule_targets:
        assert "_vllm_ascend_trace_in_schedule" in target.get("finally_operation", "")
        assert "_vllm_ascend_trace_in_schedule = False" not in target["exit_operation"]


def test_short_request_first_async_scheduler_has_no_own_schedule_entry():
    """ShortRequestFirstAsyncScheduler does not override ``schedule()``: it inherits the
    wrapped upstream entry, and its own entry would only leave a redundant wrapper in the
    subclass ``__dict__``."""
    targets = [
        target
        for target in _namelist_targets("platform")
        if target["function_name"] == "schedule"
        and target["module"].endswith("short_request_first_scheduler:ShortRequestFirstAsyncScheduler")
    ]
    assert targets == []


def test_readme_documents_the_upstream_schedule_coverage():
    """The README says the upstream ``schedule()`` entry covers the schedulers that do not
    override it (AsyncScheduler / LayerwiseOffloadAsyncScheduler / ShortRequestFirstAsyncScheduler)."""
    text = (NAMELIST_PATH.parent / "README.md").read_text(encoding="utf-8")
    section = text[text.index("- Scheduler:") : text.index("- Mooncake:")]
    flat = " ".join(section.split())
    assert "The upstream entry also covers every scheduler that does not override `schedule()` at all" in flat
    assert "`AsyncScheduler`, `LayerwiseOffloadAsyncScheduler`, and `ShortRequestFirstAsyncScheduler`" in flat


# --------------------------------------------------------------------------- 表一 #12


def test_namelist_targets_all_resolve_against_vllm_0350(monkeypatch, caplog):
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    caplog.set_level(logging.WARNING, logger="vllm_ascend.trace.patcher")
    patcher._APPLIED_SCOPES.clear()

    patcher.apply_trace_patches("platform")
    patcher.apply_trace_patches("worker")

    problems = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING and record.name.startswith("vllm_ascend.trace")
    ]
    assert problems == []


def test_scheduler_hooks_fire_exactly_once_for_every_scheduler_class(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    patcher._APPLIED_SCOPES.discard("platform")
    patcher.apply_trace_patches("platform")

    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler as DefaultScheduler

    from vllm_ascend.core import (
        batch_job_aware_scheduler,
        dyntra_lb_scheduler,
        recompute_scheduler,
        short_request_first_scheduler,
    )

    # importing the layerwise module installs its own hook on AsyncScheduler: restore it after
    async_scheduler_attrs = dict(vars(AsyncScheduler))
    try:
        from vllm_ascend.patch.platform.patch_layerwise_offload_scheduler import LayerwiseOffloadAsyncScheduler
    finally:
        for name in set(vars(AsyncScheduler)) - set(async_scheduler_attrs):
            delattr(AsyncScheduler, name)
        for name, value in async_scheduler_attrs.items():
            setattr(AsyncScheduler, name, value)

    scheduler_classes = [
        DefaultScheduler,
        recompute_scheduler.RecomputeScheduler,
        recompute_scheduler.AsyncRecomputeScheduler,
        recompute_scheduler.DyntraLBRecomputeScheduler,
        recompute_scheduler.AsyncDyntraLBRecomputeScheduler,
        dyntra_lb_scheduler.DyntraLBScheduler,
        dyntra_lb_scheduler.AsyncDyntraLBScheduler,
        batch_job_aware_scheduler.BatchJobAwareScheduler,
        batch_job_aware_scheduler.BatchJobAwareAsyncScheduler,
        short_request_first_scheduler.ShortRequestFirstAsyncScheduler,
        AsyncScheduler,
        LayerwiseOffloadAsyncScheduler,
    ]
    for cls in scheduler_classes:
        for method in ("schedule", "update_from_output", "add_request", "_update_from_kv_xfer_finished"):
            assert _wrapped_providers(cls, method) == 1, f"{cls.__name__}.{method}"


def _wrapped_providers(cls, method):
    """Number of wrapped ``method`` definitions a call on ``cls`` runs through, following ``super()`` calls.

    The ``schedule`` entries share a re-entry guard (``_vllm_ascend_trace_in_schedule`` on the
    scheduler): a chain of wrapped providers -- BalanceScheduler with balance disabled calls
    ``super().schedule()``, which the upstream entry hooks again -- still records every step
    exactly once, so such a chain counts as one provider.
    """
    mro = cls.__mro__
    count, start = 0, 0
    guarded = method == "schedule"
    while True:
        index = next((i for i in range(start, len(mro)) if method in mro[i].__dict__), None)
        if index is None:
            return count
        func = mro[index].__dict__[method]
        if getattr(func, WRAPPED_ATTR, False):
            count += 1
            if guarded:
                return count
        if not _calls_super(func, method):
            return count
        start = index + 1


def _calls_super(func, method):
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError):
        return False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == method
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "super"
        ):
            return True
    return False


def test_render_hooks_wrap_the_vllm_0350_chat_render_entry(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    patcher._APPLIED_SCOPES.discard("platform")
    patcher.apply_trace_patches("platform")

    assert not any("serve.render.serving" in target["module"] for target in _namelist_targets("platform"))
    assert getattr(OpenAIServingChat.render_chat_request, WRAPPED_ATTR, False)


def _create_chat_completion_hook():
    async def create_chat_completion(self, request, raw_request=None):
        await asyncio.sleep(0)
        return "created"

    return _wrapped(
        _target("platform", "chat_completion.serving:OpenAIServingChat", "create_chat_completion"),
        create_chat_completion,
    )


def test_render_hooks_log_tokenizer_actions_with_engine_request_id(monkeypatch):
    monkeypatch.setenv("ROLE", "prefill")
    log = _ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", log)
    request = _chat_request()
    raw_request = _raw_request("job-1")
    events = []

    async def render(self, request, tok_params=None):
        events.append("render")
        await asyncio.sleep(0)
        events.append("rendered")
        return "rendered"

    render_hook = _wrapped(
        _target("platform", "chat_completion.serving:OpenAIServingChat", "render_chat_request"), render
    )

    async def create(self, request, raw_request=None):
        # serving.py:329: the render is awaited inside create_chat_completion
        return await render_hook(self, request)

    create_hook = _wrapped(
        _target("platform", "chat_completion.serving:OpenAIServingChat", "create_chat_completion"), create
    )

    assert asyncio.run(create_hook(None, request, raw_request)) == "rendered"
    assert events == ["render", "rendered"]
    assert log.actions == [
        ("PD api server get request", "chatcmpl-job-1"),
        ("Get prefill engine request and start pickle", "chatcmpl-job-1"),
        ("Finish process request in prefill engine", "chatcmpl-job-1"),
    ]


def test_create_chat_completion_hook_does_not_touch_the_request(monkeypatch):
    monkeypatch.setenv("ROLE", "prefill")
    log = _ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", log)
    request = _chat_request()
    original_request_id = request.request_id
    original_extra = dict(request.__pydantic_extra__)

    asyncio.run(_create_chat_completion_hook()(None, request, _raw_request("job-1")))

    assert log.actions == [("PD api server get request", "chatcmpl-job-1")]
    assert request.request_id == original_request_id
    assert dict(request.__pydantic_extra__) == original_extra


def test_create_chat_completion_hook_logs_vllm_request_id_when_entry_had_none(monkeypatch):
    monkeypatch.setenv("ROLE", "decode")
    log = _ActionLog()
    monkeypatch.setattr(trace_utils, "log_action", log)
    request = SimpleNamespace()  # neither a header nor ``request.request_id`` is available
    raw_request = _raw_request()
    raw_request.state.request_metadata = RequestResponseMetadata(request_id="chatcmpl-real")  # vLLM publishes it
    create = _wrapped(
        _target("platform", "chat_completion.serving:OpenAIServingChat", "create_chat_completion"),
        lambda self, request, raw_request=None: ChatCompletionStreamResponse(model="m", choices=[]),
    )

    create(None, request, raw_request)

    assert log.actions == [("Enter decode to generate", "chatcmpl-real")]


def test_create_chat_completion_hook_resets_the_remembered_request(monkeypatch):
    """The remembered request must not be kept (with its prompts) after the API call ended."""
    monkeypatch.setenv("ROLE", "prefill")
    monkeypatch.setattr(trace_utils, "log_action", _ActionLog())
    request = _chat_request()
    raw_request = _raw_request("job-1")

    asyncio.run(_create_chat_completion_hook()(None, request, raw_request))

    assert _platform_patch()._CURRENT_CHAT_TRACE_REQUEST.get() is None


def test_create_chat_completion_fallback_record_keeps_the_entry_time(monkeypatch):
    """The fallback arrival record stands for the arrival, so it carries the entry time of the
    call, not the moment the (slow) API call returned."""
    monkeypatch.setenv("ROLE", "decode")
    logged = []

    def log(action, request_id, role=None, timestamp=None):
        logged.append((action, request_id, timestamp))

    monkeypatch.setattr(trace_utils, "log_action", log)
    now = [100.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    request = SimpleNamespace()
    raw_request = _raw_request()
    raw_request.state.request_metadata = RequestResponseMetadata(request_id="chatcmpl-real")

    async def body(self, request, raw_request=None):
        now[0] = 100.5  # the API call takes half a second
        return SimpleNamespace()

    create = _wrapped(_target("platform", "chat_completion.serving:OpenAIServingChat", "create_chat_completion"), body)

    asyncio.run(create(None, request, raw_request))

    assert logged == [("Enter decode to generate", "chatcmpl-real", 100.0)]


def test_request_id_helpers_are_read_only_and_never_raise(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    patch = _platform_patch()
    request = _chat_request()
    raw_request = _raw_request("job-1")

    assert patch.chat_trace_request_id(request, raw_request) == "chatcmpl-job-1"
    assert patch.chat_trace_request_id(request, _raw_request()) == f"chatcmpl-{request.request_id}"
    assert patch.chat_trace_request_id(SimpleNamespace(), None) is None
    assert patch.request_id_from_response(raw_request, None) is None
    raw_request.state.request_metadata = RequestResponseMetadata(request_id="chatcmpl-real")
    assert patch.request_id_from_response(raw_request, None) == "chatcmpl-real"
    assert patch.request_id_from_response(None, SimpleNamespace(id="chatcmpl-resp")) == "chatcmpl-resp"
    assert patch.request_id_from_response(None, None) is None


def test_mooncake_pull_worker_hooks_log_start_and_finish_pull_kv(monkeypatch, action_log):
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    patcher._APPLIED_SCOPES.discard("worker")
    patcher.apply_trace_patches("worker")
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker

    worker = object.__new__(MooncakePullConnectorWorker)
    worker.kv_transfer_config = SimpleNamespace(is_kv_consumer=True)
    received = {}
    worker._recving_thread = SimpleNamespace(
        add_requests=lambda engine_id, requests: received.update(requests),
        add_not_transfer_request=lambda request_id: None,
        get_and_clear_finished_requests=lambda: KVConnectorTransferResults(finished_recving={"chatcmpl-1"}),
    )
    metadata = SimpleNamespace(requests={"chatcmpl-1": SimpleNamespace(do_virtual=False, remote_engine_id="engine-1")})

    worker.start_load_kv(metadata)
    assert received == metadata.requests
    assert worker.get_transfer_results().finished_recving == {"chatcmpl-1"}
    assert action_log.actions == [("Start pull kv", "chatcmpl-1"), ("Finish pull kv", "chatcmpl-1")]


def test_mooncake_push_worker_hooks_log_push_and_pull_events(action_log):
    metadata = SimpleNamespace(
        push_send_requests={"local-1": SimpleNamespace(request_id="remote-1")},
        push_requests={"remote-2": SimpleNamespace(request_id="remote-2")},
    )
    start = _target("worker", "mooncake.push_worker:MooncakePushConnectorWorker", "start_load_kv")
    finish = _target("worker", "mooncake.push_worker:MooncakePushConnectorWorker", "get_transfer_results")

    _exec(start["entry_operation"], _namespace(None, args=(metadata,)))
    _exec(
        finish["exit_operation"],
        _namespace(
            None, result=KVConnectorTransferResults(finished_sending={"local-1"}, finished_recving={"remote-2"})
        ),
    )

    assert action_log.actions == [
        ("Start push kv", "local-1"),
        ("Start pull kv", "remote-2"),
        ("Finish push kv", "local-1"),
        ("Finish pull kv", "remote-2"),
    ]
