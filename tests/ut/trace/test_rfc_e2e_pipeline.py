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
#

"""Cross-package end-to-end test of the trace chain against vLLM 0.35.0.

Everything between a request and the workbook is the real code of the three work packages:
``apply_trace_patches`` with the wrappers and the fail-open log sink (R-A), the packaged namelist and the
hot-path patches of ``patch_trace.py`` (R-B), and ``tools/trace/parse_logs.py`` followed by
``tools/trace/process_trace_model.py`` (R-C), both run as subprocesses. Only the business bodies are
fake: they are installed on the real vLLM classes before the patches are applied, so the patcher wraps
them.

One client request (``X-Request-Id: job-00000001``) is driven through a prefill and a decode node that
share the test process: ``ROLE`` and the node ip are switched per call and each node logs into its own
directory. vLLM 0.35.0 rewrites the id an engine receives into ``<api id>-<8 hex>``
(``InputProcessor.assign_request_id``), so the API-level records carry ``chatcmpl-job-00000001``, the
prefill engine ``chatcmpl-job-00000001-1a2b3c4d`` and the decode engine ``chatcmpl-job-00000001-9f8e7d6c``.
``time.time`` is replaced by a deterministic clock. The engine step key that joins the scheduler record
with the worker records is derived on both sides from the scheduler output
(``<stream tag>-<step index>-<content digest>``); the worker only sees that output after the real
``MsgpackEncoder`` / ``MsgpackDecoder`` round trip of the EngineCore -> worker IPC.

The ``.xlsx`` chain needs ``pandas`` and ``openpyxl``; those tests skip with a clear reason when the
packages are not installed.
"""

import asyncio
import importlib
import importlib.util
import queue
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from starlette.requests import Request as RawRequest
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata, UsageInfo
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    DeltaMessage,
)
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.serve.engine.serving import BaseServing
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, EngineCoreRequest, EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

import vllm_ascend.trace.utils as trace_utils
from vllm_ascend.trace import patcher

REPO_ROOT = Path(__file__).resolve().parents[3]
TRACE_TOOLS = REPO_ROOT / "tools" / "trace"
PARSE_LOGS = TRACE_TOOLS / "parse_logs.py"
PROCESS_MODEL = TRACE_TOOLS / "process_trace_model.py"
NAMELIST_PATH = Path(trace_utils.__file__).with_name("tracelogger_namelist.yml")
_MISSING = object()

HEADER_ID = "job-00000001"
API_ID = f"chatcmpl-{HEADER_ID}"
PREFILL_ENGINE_ID = f"{API_ID}-1a2b3c4d"
DECODE_ENGINE_ID = f"{API_ID}-9f8e7d6c"
PREFILL_IP, DECODE_IP = "10.0.0.1", "10.0.0.2"
T0 = 1_769_000_000.0  # arrival of the first request; every timestamp of the log set is T0 plus an offset
RETRY_GAP = 5.0  # the client retries with the same X-Request-Id this long after the first request
# Engine step key both sides derive from one scheduler output: <stream tag>-<step index>-<content digest>.
STEP_KEY_RE = r"\d{10}-\d{10}-[0-9a-f]{16}"

ARRIVAL_P = "PD api server get request"
ARRIVAL_D = "Enter decode to generate"
RENDER_START_ACTION = "Get prefill engine request and start pickle"
RENDER_END_ACTION = "Finish process request in prefill engine"
DISPATCH_D = "Start to dispatch decode request"

# Seconds between the arrival of a request and the moment a hook fires. The driver moves the clock to the
# start of a phase; the fake body then advances it by the duration of the work it stands in for.
AT_RENDER_START, AT_RENDER_END = 0.020, 0.070  # OpenAIServingChat.render_chat_request
# prefill node
AT_ENGINE_START = 0.080  # the ADD item reaches the engine input queue
AT_WAITING_QUEUE = 0.085  # Scheduler.add_request
AT_SCHEDULE_START, AT_RUNNING, AT_SCHEDULE_END = 0.100, 0.110, 0.120  # the prefill step is scheduled
AT_MODEL_DONE, AT_STEP_DONE = 0.310, 0.320  # update_from_output() is entered / writes its record
AT_OUTPUT_DECODED, AT_RESPONSE = 0.330, 0.340  # the API server process decodes / dequeues the outputs
AT_KV_FREED = 0.900  # the decode node has pulled the KV blocks
# decode node
AT_DECODE_ARRIVAL, AT_DISPATCH = 0.005, 0.090  # API server / engine input queue
AT_KV_WAIT = 0.150  # schedule() starts the KV pull with an empty step
AT_PULL_START, AT_PULL_END = 0.160, 0.400  # the worker pulls the KV blocks
AT_DECODE_SCHEDULE_START = 0.410  # the decode step is scheduled (running / end as on prefill: +0.010 each)
AT_MAIN_START, AT_MAIN_END = 0.440, 0.520  # NPUModelRunner.execute_model
AT_MTP_START, AT_MTP_END = 0.525, 0.530  # the MTP speculator proposes
AT_DECODE_MODEL_DONE, AT_DECODE_STEP_DONE = 0.540, 0.550  # update_from_output() entered / record written
# the streamed answer
AT_TOKEN_1, AT_TOKEN_2, AT_STREAM_DONE = 0.650, 0.700, 0.800

MISSING_XLSX_STACK = (
    "pandas/openpyxl are not installed in this environment; "
    "the chain parse_logs.py -> process_trace_model.py cannot write or read its .xlsx reports here"
)


# --------------------------------------------------------------------------- helpers


class _Clock:
    """Replaces ``time.time``: a hook stamps its record with the time the scenario gave that moment."""

    def __init__(self):
        self.base = T0  # arrival of the request being driven
        self.now = T0

    def set(self, offset):
        self.now = self.base + offset

    def advance(self, seconds):
        self.now += seconds

    def __call__(self):
        return self.now


class _Scheduler:
    """What the scheduler hooks read from a ``Scheduler``."""

    def __init__(self, clock, kv_pull):
        self.clock = clock
        self.kv_pending = [] if kv_pull else None  # requests whose KV blocks still have to be pulled
        self.running = []
        self.waiting = []
        self.requests = {}
        self.kv_cache_manager = SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 100))
        self.kv_cache_config = SimpleNamespace(num_blocks=1000)


class _Node:
    """One PD node simulated in the test process: its role, ip, log directory and the objects hooks see."""

    def __init__(self, root, name, role, ip, clock):
        self.role, self.ip = role, ip
        self.log_dir = root / name
        self.clock = clock
        # the real class, so that ``self.render_chat_request`` inside a body is the wrapped hook
        self.server = object.__new__(OpenAIServingChat)
        self.server.clock = clock
        self.server.frames = _stream_frames()
        self.engine_core = SimpleNamespace(input_queue=queue.Queue())
        self.scheduler = _Scheduler(clock, kv_pull=role == "decode")
        self.client = SimpleNamespace(outputs=None)
        self.runner = SimpleNamespace(clock=clock)
        self.speculator = SimpleNamespace(clock=clock)


class _Deployment:
    """The patched hooks of a prefill and a decode node, logging into one root directory."""

    def __init__(self, monkeypatch, root, clock):
        self.monkeypatch = monkeypatch
        self.root = root
        self.clock = clock
        self.prefill = _Node(root, "P", "prefill", PREFILL_IP, clock)
        self.decode = _Node(root, "D", "decode", DECODE_IP, clock)
        self._step_states = {}  # every node is a process of its own: it keeps its step counters
        self._step_node = None

    @contextmanager
    def on(self, node):
        """Run the hooks as ``node``: ROLE, ip and log directory are read when a record is written."""
        with self.monkeypatch.context() as patched:
            if node.role is None:
                patched.delenv("ROLE", raising=False)
            else:
                patched.setenv("ROLE", node.role)
            patched.setattr(trace_utils, "ip_str", node.ip)
            patched.setattr(trace_utils, "trace_output_directory", str(node.log_dir))
            self._switch_step_keys(node)
            yield node

    def _switch_step_keys(self, node):
        """A node is a process of its own: it counts its engine steps from zero the first time
        and keeps counting across requests (the step keys of two requests must differ)."""
        step_key = importlib.import_module("vllm_ascend.trace.step_key")
        if self._step_node is node:
            return
        if self._step_node is not None:
            self._step_states[self._step_node] = (
                {side: list(state) for side, state in step_key._STEP_STATE.items()},
                step_key._WORKER_CURRENT_KEY[0],
            )
        saved = self._step_states.pop(node, None)
        if saved is None:
            step_key.reset_step_keys()
        else:
            states, current = saved
            step_key._STEP_STATE.clear()
            step_key._STEP_STATE.update({side: list(state) for side, state in states.items()})
            step_key._WORKER_CURRENT_KEY[0] = current
        self._step_node = node


def _xlsx_stack_available():
    try:
        import openpyxl  # noqa: F401
        import pandas  # noqa: F401
    except ImportError:
        return False
    return True


skip_without_xlsx_stack = pytest.mark.skipif(not _xlsx_stack_available(), reason=MISSING_XLSX_STACK)


def _ms(value):
    """Durations come from epoch timestamps (a float keeps ~0.2 us at that scale): allow 1 us."""
    return pytest.approx(value, abs=1e-3)


def _chat_request():
    return ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], model="m")


def _raw_request():
    """Real Starlette request carrying the client's ``X-Request-Id``."""
    return RawRequest({"type": "http", "headers": [(b"x-request-id", HEADER_ID.encode())]})


def _engine_request(suffix):
    """The request vLLM 0.35.0 hands to an engine: ``assign_request_id`` has drawn ``suffix`` for it."""
    return EngineCoreRequest(
        request_id=f"{API_ID}-{suffix}",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _engine_request_object(suffix):
    return Request.from_engine_core_request(_engine_request(suffix), None)


def _new_request_step(req_id):
    """A real ``SchedulerOutput`` that schedules ``req_id`` as a new request."""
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


def _sse(delta=None, usage=None):
    """One streamed chunk, serialised the way ``chat_completion_stream_generator`` does it."""
    choices = (
        []
        if usage is not None
        else [ChatCompletionResponseStreamChoice(index=0, delta=delta, logprobs=None, finish_reason=None)]
    )
    chunk = ChatCompletionStreamResponse(model="m", choices=choices, usage=usage)
    return f"data: {chunk.model_dump_json(exclude_unset=True, exclude_none=not chunk.choices)}\n\n"


def _stream_frames():
    """The SSE frames of one streamed answer: a role-only chunk, two content chunks, a usage-only chunk, [DONE]."""
    return (
        (0.600, _sse(DeltaMessage(role="assistant", content=""))),
        (AT_TOKEN_1, _sse(DeltaMessage(content="Hello"))),
        (AT_TOKEN_2, _sse(DeltaMessage(content=" world"))),
        (0.750, _sse(usage=UsageInfo(prompt_tokens=3, completion_tokens=2, total_tokens=5))),
        (AT_STREAM_DONE, "data: [DONE]\n\n"),
    )


def _traced_classes():
    """The vllm-ascend classes whose worker-scope hooks the scenario drives."""
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator

    return NPUModelRunner, AscendTargetDependentARSpeculator, MooncakePullConnectorWorker


def _pull_worker():
    """A real ``MooncakePullConnectorWorker`` whose receiving thread is a stand-in that finishes every pull."""
    _, _, pull_worker_cls = _traced_classes()
    pulling = set()
    worker = object.__new__(pull_worker_cls)
    worker.kv_transfer_config = SimpleNamespace(is_kv_consumer=True)
    worker._recving_thread = SimpleNamespace(
        add_requests=lambda remote_engine_id, requests: pulling.update(requests),
        add_not_transfer_request=lambda request_id: None,
        get_and_clear_finished_requests=lambda: KVConnectorTransferResults(finished_recving=set(pulling)),
    )
    return worker


def _reset_step_keys():
    if importlib.util.find_spec("vllm_ascend.trace.step_key") is not None:
        importlib.import_module("vllm_ascend.trace.step_key").reset_step_keys()


def _close_writers():
    """The sink is asynchronous: wait for the queued records before a log file is read."""
    if hasattr(trace_utils, "close_trace_writers"):
        trace_utils.close_trace_writers()


def _log_text(node):
    return "".join(path.read_text(encoding="utf-8") for path in sorted(node.log_dir.glob("*.log")))


def _run_tool(script, *args):
    result = subprocess.run(
        [sys.executable, str(script), *(str(arg) for arg in args)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, f"{script.name} exited with {result.returncode}\n{result.stdout}\n{result.stderr}"
    assert "Traceback" not in result.stderr, result.stderr
    return result


# The business bodies. They run between the entry and the exit operation of their hook, so they only
# move the clock and touch the stand-in the scenario gave them as ``self``.


async def _create_chat_completion(self, request, raw_request=None):
    """``OpenAIServingChat._create_chat_completion`` without an engine: it awaits the render (serving.py:329)."""
    self.clock.set(AT_RENDER_START)
    await self.render_chat_request(request)
    return "response"


async def _render_chat_request(self, request, tok_params=None):
    self.clock.advance(AT_RENDER_END - AT_RENDER_START)
    return "rendered"


async def _stream_generator(self, request, result_generator, request_id, model_name, *args, **kwargs):
    for offset, frame in self.frames:
        self.clock.set(offset)
        yield frame


def _add_request(self, request):
    self.requests[request.request_id] = request
    self.waiting.append(request)
    if self.kv_pending is not None:
        self.kv_pending.append(request)


def _schedule(self, throttle_prefills=False):
    if self.kv_pending:
        # The first decode step cannot run the request: it only starts the asynchronous KV pull
        # (vllm/v1/core/sched/scheduler.py:1600-1605) and is an empty step.
        self.kv_pending.pop(0).status = RequestStatus.WAITING_FOR_REMOTE_KVS
        return SchedulerOutput.make_empty()
    request = self.waiting.pop(0)
    self.clock.advance(AT_RUNNING - AT_SCHEDULE_START)
    self.running.append(request)
    self.clock.advance(AT_SCHEDULE_END - AT_RUNNING)
    return _new_request_step(request.request_id)


def _update_from_output(self, scheduler_output, model_runner_output):
    self.clock.advance(AT_STEP_DONE - AT_MODEL_DONE)
    return {}


async def _get_output_async(self):
    return self.outputs


def _execute_model(self, scheduler_output, intermediate_tensors=None):
    self.clock.advance(AT_MAIN_END - AT_MAIN_START)
    return None


def _propose(self, input_batch, *args, **kwargs):
    self.clock.advance(AT_MTP_END - AT_MTP_START)
    return None


def _install_fake_bodies(monkeypatch):
    """Put the fake business bodies on the real classes; the patcher then wraps exactly these."""
    import vllm.v1.core.sched.scheduler as scheduler_module

    # The namelist hooks add_request / update_from_output / _update_from_kv_xfer_finished on vLLM's
    # own Scheduler (patch_trace:UpstreamScheduler); patch_balance_schedule rebinds the module
    # attribute to BalanceScheduler, so bodies set on that subclass would shadow the hooked
    # base-class methods instead of being wrapped by them.
    upstream = Scheduler if Scheduler.__module__ == scheduler_module.__name__ else Scheduler.__bases__[0]
    runner_cls, speculator_cls, _ = _traced_classes()
    for owner, name, body in (
        (OpenAIServingChat, "create_chat_completion", _create_chat_completion),
        (OpenAIServingChat, "render_chat_request", _render_chat_request),
        (OpenAIServingChat, "chat_completion_stream_generator", _stream_generator),
        (EngineCoreProc, "process_input_sockets", lambda self, *args, **kwargs: None),
        (AsyncMPClient, "get_output_async", _get_output_async),
        (upstream, "add_request", _add_request),
        (Scheduler, "schedule", _schedule),
        (upstream, "update_from_output", _update_from_output),
        (upstream, "_update_from_kv_xfer_finished", lambda self, kv_connector_output: None),
        (runner_cls, "execute_model", _execute_model),
        (speculator_cls, "propose", _propose),
    ):
        monkeypatch.setattr(owner, name, body)


def _snapshot_trace_targets():
    """The class attributes the trace patches replace, with the values they have before anything is patched."""
    owners = []
    with NAMELIST_PATH.open("r", encoding="utf-8") as file:
        for target in yaml.safe_load(file)["targets"]:
            module_name, _, class_name = target["module"].partition(":")
            try:
                module = importlib.import_module(module_name)
                owner = getattr(module, class_name) if class_name else module
            except (ImportError, AttributeError):
                continue
            owners.append((owner, target["function_name"]))
    owners.append((Request, "status"))
    owners.append((Request, "_vllm_ascend_trace_status_patched"))
    return [(owner, name, owner.__dict__.get(name, _MISSING)) for owner, name in owners]


@pytest.fixture
def deployment(monkeypatch, tmp_path):
    """The real trace patches over the fake business bodies; everything they touch is undone at the end."""
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    monkeypatch.delenv("PROFILING_NAMELIST", raising=False)
    monkeypatch.delenv("ROLE", raising=False)
    monkeypatch.setattr(trace_utils, "_WARNED", set(), raising=False)
    snapshots = _snapshot_trace_targets()
    applied_scopes = set(patcher._APPLIED_SCOPES)

    clock = _Clock()
    monkeypatch.setattr(time, "time", clock)
    _install_fake_bodies(monkeypatch)
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    patcher._APPLIED_SCOPES.difference_update(("platform", "worker"))
    # The production entry points: vllm_ascend.patch.platform imports this module when tracing is on,
    # and the worker module applies its scope when it is imported.
    importlib.reload(importlib.import_module("vllm_ascend.patch.platform.patch_trace"))
    importlib.reload(importlib.import_module("vllm_ascend.patch.worker.patch_trace"))

    yield _Deployment(monkeypatch, tmp_path, clock)

    _close_writers()
    for owner, name, value in snapshots:
        if value is _MISSING:
            if name in owner.__dict__:
                delattr(owner, name)
        else:
            setattr(owner, name, value)
    patcher._APPLIED_SCOPES.clear()
    patcher._APPLIED_SCOPES.update(applied_scopes)
    _reset_step_keys()


async def _consume(stream):
    """What the API server sends to the client."""
    return [frame async for frame in stream]


def _engine_step(node, request_id):
    """One engine step as the scheduler and the worker of a node see it."""
    runner_cls, speculator_cls, _ = _traced_classes()
    step = Scheduler.schedule(node.scheduler)
    # The worker only sees the scheduler output after the EngineCore -> worker IPC.
    decoded = MsgpackDecoder().decode(MsgpackEncoder().encode(step))
    node.clock.set(AT_MAIN_START)
    runner_cls.execute_model(node.runner, decoded)
    node.clock.set(AT_MTP_START)
    speculator_cls.propose(node.speculator, input_batch=SimpleNamespace(req_ids=[request_id], num_tokens=1))
    node.clock.set(AT_DECODE_MODEL_DONE)
    Scheduler.update_from_output(node.scheduler, step, None)


def _run_request(deployment, *, prefill_suffix, decode_suffix, decode=True):
    """Drive one client request through the nodes; ``deployment.clock.base`` is its arrival time.

    ``decode=False`` stops after the prefill node: the client disconnected before the decode node
    received the request (the ``decode`` flag must not be shadowed by the decode node of the pair).
    """
    clock = deployment.clock
    prefill, decode_node = deployment.prefill, deployment.decode
    with deployment.on(prefill):
        raw_request = _raw_request()
        clock.set(0.0)
        asyncio.run(OpenAIServingChat.create_chat_completion(prefill.server, _chat_request(), raw_request))
        # The API server process hands the request to the engine, which logs it with its engine-side id.
        request = _engine_request_object(prefill_suffix)
        prefill.client.outputs = EngineCoreOutputs(
            outputs=[EngineCoreOutput(request_id=request.request_id, new_token_ids=[1])]
        )
        clock.set(AT_ENGINE_START)
        EngineCoreProc.process_input_sockets(prefill.engine_core)  # the hook patches input_queue.put_nowait
        prefill.engine_core.input_queue.put_nowait((EngineCoreRequestType.ADD, (request, 0)))
        clock.set(AT_WAITING_QUEUE)
        Scheduler.add_request(prefill.scheduler, request)
        clock.set(AT_SCHEDULE_START)
        step = Scheduler.schedule(prefill.scheduler)
        clock.set(AT_MODEL_DONE)
        Scheduler.update_from_output(prefill.scheduler, step, None)
        clock.set(AT_OUTPUT_DECODED)
        MsgpackDecoder(EngineCoreOutputs).decode(MsgpackEncoder().encode(prefill.client.outputs))
        clock.set(AT_RESPONSE)
        asyncio.run(AsyncMPClient.get_output_async(prefill.client))
        clock.set(AT_KV_FREED)
        Scheduler._update_from_kv_xfer_finished(
            prefill.scheduler,
            KVConnectorOutput(finished_sending={request.request_id}, invalid_block_ids=set(), failed_recving=set()),
        )
    if not decode:
        return  # the client disconnected before the decode node received the request
    with deployment.on(decode_node):
        chat_request, raw_request = _chat_request(), _raw_request()
        clock.set(AT_DECODE_ARRIVAL)
        asyncio.run(OpenAIServingChat.create_chat_completion(decode_node.server, chat_request, raw_request))
        request = _engine_request_object(decode_suffix)
        worker = _pull_worker()
        clock.set(AT_DISPATCH)
        EngineCoreProc.process_input_sockets(decode_node.engine_core)
        decode_node.engine_core.input_queue.put_nowait((EngineCoreRequestType.ADD, (request, 0)))
        Scheduler.add_request(decode_node.scheduler, request)
        clock.set(AT_KV_WAIT)
        Scheduler.schedule(decode_node.scheduler)  # an empty step: it only starts the KV pull
        clock.set(AT_PULL_START)
        _, _, pull_worker_cls = _traced_classes()
        pull_worker_cls.start_load_kv(
            worker,
            SimpleNamespace(requests={request.request_id: SimpleNamespace(do_virtual=False, remote_engine_id="P")}),
        )
        clock.set(AT_PULL_END)
        pull_worker_cls.get_transfer_results(worker)
        clock.set(AT_DECODE_SCHEDULE_START)
        _engine_step(decode_node, request.request_id)
        request_id = f"chatcmpl-{BaseServing._base_request_id(raw_request, chat_request.request_id)}"
        stream = OpenAIServingChat.chat_completion_stream_generator(
            decode_node.server,
            chat_request,
            None,
            request_id,
            "model",
            [],
            None,
            RequestResponseMetadata(request_id=request_id),
        )
        asyncio.run(_consume(stream))


# --------------------------------------------------------------------------- the whole chain


@skip_without_xlsx_stack
def test_e2e_one_request_reaches_both_workbooks_with_real_durations(deployment):
    """Real log lines -> parse_logs.py -> process_trace_model.py for one request of a P/D deployment.

    表一 #4 / #12: the tokenizer durations are real numbers instead of NaN; #10: the decode step record
    is joined with its main / MTP model timing through the step key; #42 Mode 2: a ``profile_stages:``
    record is ignored; #8: only the two content chunks count as tokens.
    """
    import pandas as pd

    _run_request(deployment, prefill_suffix="1a2b3c4d", decode_suffix="9f8e7d6c")
    with deployment.on(deployment.decode):
        trace_utils.log_raw(f"profile_stages: decode_{DECODE_IP}|{T0}|{T0 + 1}|sample|5.0|7")  # #42 Mode 2
    _close_writers()
    prefill_log, decode_log = _log_text(deployment.prefill), _log_text(deployment.decode)

    # vLLM 0.35.0 gives every engine its own id; the runtime writes all three unchanged (表一 #4).
    assert f"RequestID:{API_ID}; Role:prefill_{PREFILL_IP}" in prefill_log, prefill_log
    assert f"RequestID:{PREFILL_ENGINE_ID}; Role:prefill_{PREFILL_IP}" in prefill_log, prefill_log
    assert f"RequestID:{DECODE_ENGINE_ID}; Role:decode_{DECODE_IP}" in decode_log, decode_log
    # Only the two content chunks carry a token; the role-only and the usage-only chunk do not (表一 #8).
    tokens = re.findall(rf"<<<Action: (\S+) decode output token; Timestamp:([\d.]+); RequestID:{API_ID};", decode_log)
    assert [action for action, _ in tokens] == ["First", "Second"], tokens
    assert [float(stamp) for _, stamp in tokens] == pytest.approx([T0 + AT_TOKEN_1, T0 + AT_TOKEN_2])

    parsed = _run_tool(PARSE_LOGS, deployment.root)
    # the planted profile_stages record is ignored without a warning or an error
    assert "Warning" not in parsed.stdout and "Error" not in parsed.stdout, parsed.stdout

    analysis = pd.read_excel(deployment.root / "time_analysis.xlsx", sheet_name="time_analysis")
    assert analysis["RequestID"].dropna().tolist() == [API_ID]  # one request: one row under the id the client knows
    row = analysis[analysis["RequestID"] == API_ID].iloc[0]
    assert (row["P_NODE"], row["D_NODE"], row["STATUS"]) == (PREFILL_IP, DECODE_IP, "complete")

    _run_tool(PROCESS_MODEL, deployment.root, deployment.root / "model")
    book = pd.ExcelFile(deployment.root / "model" / "trace_model.xlsx")
    model = pd.read_excel(book, sheet_name="time_analysis")
    assert model["request p_node"].tolist() == [PREFILL_IP, "平均值"]
    request = model.iloc[0]
    for column, expected in {
        "tokenizer排队耗时(ms)": 20.0,
        "tokenizer耗时(ms)": 50.0,
        "waiting队列耗时(ms)": 5.0,
        "schedule耗时(ms)": 10.0,
        "pull kv排队耗时(ms)": 10.0,
        "pull kv耗时(ms)": 240.0,
    }.items():
        assert request[column] == _ms(expected), f"{column} = {request[column]!r}, expected {expected} ms"

    steps = pd.ExcelFile(deployment.root / "engine_step.xlsx")
    prefill_step = pd.read_excel(steps, sheet_name="engine_step")
    decode_step = pd.read_excel(steps, sheet_name="decode_engine_step")
    assert prefill_step["node"].tolist() == [f"prefill_{PREFILL_IP}"]  # the profile_stages record added no row
    assert decode_step["node"].tolist() == [f"decode_{DECODE_IP}"]
    assert PREFILL_ENGINE_ID in prefill_step.loc[0, "reqs_ids"]
    # The scheduler and the worker derive the key of a step from its scheduler output only (表一 #10);
    # without the join the parser fills the main / MTP columns with zeros.
    (main_model,) = [line for line in decode_log.splitlines() if "profile_mainmodel:" in line]
    (mtp_model,) = [line for line in decode_log.splitlines() if "profile_mtpmodel:" in line]
    key = decode_step.loc[0, "engine_core_str"]
    assert re.fullmatch(STEP_KEY_RE, key), key
    assert main_model.endswith(f"|{key}") and mtp_model.endswith(f"|{key}"), (main_model, mtp_model)
    joined = decode_step.iloc[0]
    assert joined["execute_main_model_cost_time"] == _ms(80.0)
    assert joined["execute_mtp_model_cost_time"] == _ms(5.0)
    assert joined["main_model_start_time"] == pytest.approx(T0 + AT_MAIN_START)
    assert joined["mtp_model_end_time"] == pytest.approx(T0 + AT_MTP_END)
    assert joined["execute time(ms)"] == _ms(140.0)
    assert joined["execute_model_cost_time(ms)"] == _ms(110.0)

    engine = pd.read_excel(book, sheet_name="engine_step")
    decode_engine = pd.read_excel(book, sheet_name="decode_engine_step")
    assert engine.loc[0, "engine step总耗时(ms)"] == _ms(220.0)
    assert engine.loc[0, "模型执行耗时(ms)"] == _ms(190.0)
    assert engine.loc[0, "前处理耗时(ms)"] == _ms(20.0)
    assert engine.loc[0, "后处理耗时(ms)"] == _ms(10.0)
    assert decode_engine.loc[0, "engine step总耗时(ms)"] == _ms(140.0)
    assert decode_engine.loc[0, "模型执行耗时(ms)"] == _ms(110.0)


@skip_without_xlsx_stack
def test_e2e_reused_request_id_is_one_row_per_attempt(deployment):
    """表一 #3: a retry with the same ``X-Request-Id`` is a second request, not a merge with the first one."""
    import pandas as pd

    _run_request(deployment, prefill_suffix="1a2b3c4d", decode_suffix="9f8e7d6c")
    deployment.clock.base = T0 + RETRY_GAP
    _run_request(deployment, prefill_suffix="5e6f7a8b", decode_suffix="0b1c2d3e")
    _close_writers()

    _run_tool(PARSE_LOGS, deployment.root)
    analysis = pd.read_excel(deployment.root / "time_analysis.xlsx", sheet_name="time_analysis")
    attempts = analysis[analysis["RequestID"] == API_ID].reset_index(drop=True)
    assert attempts["STATUS"].tolist() == ["complete", "complete"], analysis["RequestID"].dropna().tolist()
    assert attempts[ARRIVAL_P].tolist() == pytest.approx([T0, T0 + RETRY_GAP])
    assert attempts["Prefill start execute_model"].tolist() == pytest.approx(
        [T0 + AT_SCHEDULE_END, T0 + RETRY_GAP + AT_SCHEDULE_END]
    )

    # a node keeps its step counters across requests: the two attempts get different step keys
    steps = pd.ExcelFile(deployment.root / "engine_step.xlsx")
    prefill_steps = pd.read_excel(steps, sheet_name="engine_step")
    attempt_keys = prefill_steps["engine_core_str"].tolist()
    assert len(attempt_keys) == 2 and attempt_keys[0] != attempt_keys[1], attempt_keys

    _run_tool(PROCESS_MODEL, deployment.root, deployment.root / "model")
    model = pd.read_excel(deployment.root / "model" / "trace_model.xlsx", sheet_name="time_analysis")
    assert model["request p_node"].tolist() == [PREFILL_IP, PREFILL_IP, "平均值"]
    # the queue delay of the retry is measured from its own arrival, not from the first one (5 s earlier)
    assert model["tokenizer排队耗时(ms)"].tolist() == pytest.approx([20.0, 20.0, 20.0])
    assert model["tokenizer耗时(ms)"].tolist() == pytest.approx([50.0, 50.0, 50.0])


@skip_without_xlsx_stack
def test_e2e_request_lost_before_decode_is_kept_as_prefill_only(deployment):
    """表一 #6: a request with API-level and prefill engine records only is kept, with STATUS prefill_only."""
    import pandas as pd

    _run_request(deployment, prefill_suffix="1a2b3c4d", decode_suffix="9f8e7d6c", decode=False)
    _close_writers()

    _run_tool(PARSE_LOGS, deployment.root)
    analysis = pd.read_excel(deployment.root / "time_analysis.xlsx", sheet_name="time_analysis")
    kept = analysis[analysis["RequestID"] == API_ID]
    assert len(kept) == 1, f"the request was dropped; rows kept: {analysis['RequestID'].dropna().tolist()}"
    row = kept.iloc[0]
    assert (row["STATUS"], row["P_NODE"], row["D_NODE"]) == ("prefill_only", PREFILL_IP, "-")
    assert row[DISPATCH_D] == "-"

    _run_tool(PROCESS_MODEL, deployment.root, deployment.root / "model")
    model = pd.read_excel(deployment.root / "model" / "trace_model.xlsx", sheet_name="time_analysis")
    assert model["request p_node"].tolist() == [PREFILL_IP, "平均值"]
    assert model.loc[0, "tokenizer排队耗时(ms)"] == _ms(20.0)
    assert model.loc[0, "tokenizer耗时(ms)"] == _ms(50.0)
    assert pd.isna(model.loc[0, "pull kv耗时(ms)"])  # nothing pulled KV blocks for this request


# --------------------------------------------------------------------------- runtime / offline contracts


def test_e2e_engine_step_lines_carry_the_normalised_role_when_role_is_unset(deployment):
    """表一 #7 (runtime side): without ``ROLE`` the engine step records say ``unknown_<ip>``, not ``None_<ip>``."""
    node = _Node(deployment.root, "U", None, PREFILL_IP, deployment.clock)

    with deployment.on(node):
        Scheduler.add_request(node.scheduler, _engine_request_object("1a2b3c4d"))
        _engine_step(node, PREFILL_ENGINE_ID)
    _close_writers()

    records = [line.split(" - ", 1)[1].split("|")[0] for line in _log_text(node).splitlines() if " - profile" in line]
    assert records == [
        f"profile_mainmodel: unknown_{PREFILL_IP}",
        f"profile_mtpmodel: unknown_{PREFILL_IP}",
        f"profile: unknown_{PREFILL_IP}",
    ]


def test_e2e_engine_request_id_gets_the_vllm_0350_suffix():
    """The ids of this file follow vLLM 0.35.0: an engine receives ``<api id>-<8 hex>``, a new one per engine."""
    engine_request = _engine_request("00000000")
    engine_request.request_id = API_ID  # the API server hands the engine the id the client knows

    InputProcessor.assign_request_id(engine_request)

    assert engine_request.external_req_id == API_ID
    assert re.fullmatch(rf"{API_ID}-[0-9a-f]{{8}}", engine_request.request_id), engine_request.request_id
