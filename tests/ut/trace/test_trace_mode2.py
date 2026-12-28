# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""The on-demand trace (Mode 2): typed hooks, queued writer and parser-compatible output.

``tools/trace/parse_logs.py`` imports pandas and openpyxl, which the CPU test
bed does not have; empty stand-ins for those two packages let the parser's
line-classification functions run unchanged.
"""

import asyncio
import contextlib
import importlib.util
import inspect
import logging
import subprocess
import sys
import threading
import time
import types
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import regex as re

import vllm_ascend.trace as trace
import vllm_ascend.trace.patcher as patcher
import vllm_ascend.trace.utils as trace_utils
from vllm_ascend.trace import hooks
from vllm_ascend.trace.patcher import _WRAPPED_ATTR, apply_trace_patches, wrap_call, wrap_generator
from vllm_ascend.trace.utils import TraceWriter, normalize_request_id

REPO_ROOT = Path(__file__).resolve().parents[3]
PARSER = REPO_ROOT / "tools" / "trace" / "parse_logs.py"
_CLOSE_TIMEOUT_S = trace_utils._CLOSE_TIMEOUT_S


@contextlib.contextmanager
def _warnings_of(logger_name):
    """The warnings ``logger_name`` emits, read on that logger itself.

    The root handler of ``caplog`` sees them only while every logger above
    propagates, and an earlier test may have switched that off
    (``configure_ascend_logging`` does); a handler on the logger itself
    does not depend on it.
    """
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger(logger_name)
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


@pytest.fixture
def fixed_ip(monkeypatch):
    """A known role prefix, whether or not the host has a route to read its IP from."""
    monkeypatch.setattr(trace_utils, "ip_str", lambda: "10.0.0.1")
    monkeypatch.setattr(hooks, "ip_str", lambda: "10.0.0.1")


@pytest.fixture
def trace_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(trace_utils, "trace_output_directory", str(tmp_path))
    monkeypatch.setattr(trace_utils, "_writer", None)
    yield tmp_path
    trace.flush_trace()
    if trace_utils._writer is not None:
        trace_utils._writer.close()
        monkeypatch.setattr(trace_utils, "_writer", None)


def _lines(directory):
    trace.flush_trace()
    return [line for file in sorted(directory.glob("log_pid_*.log")) for line in file.read_text().splitlines()]


def _load_parser():
    for package in ("pandas", "openpyxl"):
        module = types.ModuleType(package)
        module.__spec__ = importlib.util.spec_from_loader(package, loader=None)
        sys.modules.setdefault(package, module)
    spec = importlib.util.spec_from_file_location("trace_parse_logs", PARSER)
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    return parser


def test_record_waits_for_no_disk_and_reaches_the_file(trace_dir, monkeypatch):
    gate = threading.Event()
    entered = threading.Event()
    original_write = TraceWriter._write

    def slow_write(self, item):
        entered.set()
        gate.wait(timeout=10)
        original_write(self, item)

    monkeypatch.setattr(TraceWriter, "_write", slow_write)
    trace.log_action("PD api server get request", "chatcmpl-req-0123abcd")
    assert entered.wait(timeout=10)

    # The record was handed to the writer, which has not reached the disk;
    # log_action returned anyway.
    assert not list(trace_dir.glob("log_pid_*.log"))
    gate.set()

    lines = _lines(trace_dir)
    assert len(lines) == 1
    assert re.fullmatch(
        r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} - <<<Action: PD api server get request; Timestamp:[\d.]+; "
        r"RequestID:chatcmpl-req; Role:unknown_.+",
        lines[0],
    )


def test_record_timestamps_come_from_the_monotonic_clock(trace_dir, monkeypatch):
    monkeypatch.setattr(trace_utils.time, "monotonic", lambda: 1234.5)
    trace.log_action("Start pull kv", "req-1")
    trace.log_raw("profile_mainmodel: decode_10.0.0.1|1234.5|1234.6|100.0|42-1234.5")

    lines = _lines(trace_dir)

    assert "Timestamp:1234.5; RequestID:req-1;" in lines[0]
    assert lines[1].endswith("profile_mainmodel: decode_10.0.0.1|1234.5|1234.6|100.0|42-1234.5")
    # The file stamp is the wall clock for humans; the records use the monotonic clock.
    assert trace_utils.now() == 1234.5


def test_step_stage_line_is_written_only_while_tracing(trace_dir, monkeypatch, fixed_ip):
    values = [120, 5000, None, 300, 800]

    trace.record_step_stages(values, "42-1234.5")
    assert _lines(trace_dir) == []

    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    trace.record_step_stages(values, "42-1234.5")
    trace.record_step_stages(None, "42-1234.5")

    line = _lines(trace_dir)[0]
    assert line.endswith("profile_stages: unknown_10.0.0.1|42-1234.5|120|5000|-|300|800")


def test_trace_output_parses_with_tools_trace_and_ignores_stage_lines(trace_dir, monkeypatch, fixed_ip):
    monkeypatch.setenv("ROLE", "prefill")
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    trace.log_action("PD api server get request", "chatcmpl-abc-0123abcd")
    trace.log_action("Prefill add waiting queue", "chatcmpl-abc-0123abcd-0badcafe")
    trace.log_raw(
        "profile: prefill_10.0.0.1|100.0|100.5|0.5|1|64|0|['req-0123abcd']|[64]|100.2|100.4|0.2|0.1|10|9|8|1|42-100.2"
    )
    trace.log_raw("profile_mainmodel: prefill_10.0.0.1|100.2|100.4|0.2|42-100.2")
    trace.record_step_stages([100, 200, 300, 400, None], "42-100.2")
    trace.flush_trace()
    parser = _load_parser()

    data_by_request, request_role, action_timestamps, engine_steps, decode_steps = (
        defaultdict(dict),
        defaultdict(dict),
        {},
        [],
        [],
    )
    # The action-line pattern of tools/trace/parse_logs.py::parse_trace_logs.
    parser._get_step_line(
        r"<<<Action: (.*?); Timestamp:([\d.]+); RequestID:([^;]+)(?:; Role:(\S+))?",
        data_by_request,
        request_role,
        action_timestamps,
        engine_steps,
        decode_steps,
        {},
        str(trace_dir),
        next(trace_dir.glob("log_pid_*.log")).name,
    )

    assert set(data_by_request) == {"chatcmpl-abc"}
    assert set(data_by_request["chatcmpl-abc"]) == {"PD api server get request", "Prefill add waiting queue"}
    assert all(isinstance(value, float) for value in data_by_request["chatcmpl-abc"].values())
    assert request_role["chatcmpl-abc"] == {"prefill": "10.0.0.1"}
    assert len(engine_steps) == 1 and engine_steps[0].count("|") == 17
    assert decode_steps == []


def test_writer_stops_after_a_write_error_and_drops_no_caller(trace_dir, monkeypatch):
    def failing_write(self, item):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(TraceWriter, "_write", failing_write)
    with _warnings_of("vllm_ascend.trace.utils") as warnings:
        trace.log_action("Start pull kv", "req-1")
        trace.log_action("Start pull kv", "req-2")
        trace.flush_trace()

    writer = trace_utils._writer
    assert writer.stopped is not None and "No space left" in writer.stopped
    assert [record.getMessage() for record in warnings] == [
        f"Trace output stopped: the log files cannot be written ({writer.stopped})"
    ]


def test_close_returns_at_once_on_the_stop_marker(trace_dir, monkeypatch):
    with _warnings_of("vllm_ascend.trace.utils") as warnings:
        writer = trace_utils._get_writer()
        trace.log_action("Start pull kv", "req-1")

        started = time.monotonic()
        writer.close()
        elapsed = time.monotonic() - started
        # The fixture's teardown would flush a closed writer and wait for it.
        monkeypatch.setattr(trace_utils, "_writer", None)

    assert elapsed < _CLOSE_TIMEOUT_S / 2
    assert not writer._thread.is_alive()
    assert writer.stopped is None
    assert warnings == []
    assert any("RequestID:req-1;" in line for line in _lines(trace_dir))


def test_writer_drops_lines_when_the_queue_is_full_and_never_blocks(trace_dir, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(TraceWriter, "_write", lambda self, item: gate.wait(timeout=10))
    writer = trace_utils._get_writer()
    try:
        for index in range(writer._queue.maxsize + 10):
            trace.log_raw(f"profile: line {index}")
        # The writer holds one line while it waits; the queue takes the rest.
        assert 0 < writer.dropped_lines <= 10
    finally:
        gate.set()


def test_normalize_request_id_keeps_the_engine_suffix_rule():
    assert normalize_request_id("chatcmpl-abc-0123abcd") == "chatcmpl-abc"
    # Non-prefixed user request IDs ending in -<8hex> (e.g. order-deadbeef) must NOT be truncated.
    assert normalize_request_id("abc-0123abcd") == "abc-0123abcd"
    assert normalize_request_id("order-deadbeef") == "order-deadbeef"
    assert normalize_request_id("abc-XYZ") == "abc-XYZ"
    assert normalize_request_id(SimpleNamespace(req_id="chatcmpl-r-0123abcd")) == "chatcmpl-r"
    assert (
        normalize_request_id(SimpleNamespace(external_req_id="order-deadbeef", req_id="chatcmpl-r-0123abcd"))
        == "order-deadbeef"
    )


class _Model:
    def forward(self, tokens, hidden=None):
        return f"{tokens}:{hidden}"

    async def forward_async(self, tokens, hidden=None):
        return f"{tokens}:{hidden}"


def test_typed_wrapper_binds_arguments_by_name_and_isolates_hook_errors(monkeypatch):
    seen = []

    def on_enter(self, arguments):
        seen.append(("enter", arguments["tokens"], arguments.get("hidden")))

    def on_exit(self, arguments, result):
        seen.append(("exit", result))
        raise ValueError("hook failed")

    # A failing hook is reported once per process and target; this test starts clean.
    monkeypatch.setattr(hooks, "_reported", set())
    wrapped = wrap_call(_Model.forward, on_enter, on_exit, "Model.forward")
    model = _Model()
    with _warnings_of("vllm_ascend.trace.hooks") as warnings:
        assert wrapped(model, 3, hidden=7) == "3:7"
        assert wrapped(model, 3, hidden=8) == "3:8"
        assert wrapped(model, 2) == "2:None"

    assert seen[:3] == [("enter", 3, 7), ("exit", "3:7"), ("enter", 3, 8)]
    assert [record.getMessage() for record in warnings] == [
        "Trace hook on_exit of Model.forward failed and is skipped when it fails again (hook failed)"
    ]


def test_a_wrapped_call_binds_no_signature_and_names_the_arguments_it_was_passed(monkeypatch):
    """F-43: the arguments of a call are named from the parameter list, which is read once when the function
    is wrapped; a call binds no signature, which the frequent hooks paid for on every call."""

    def bind(self, *args, **kwargs):
        raise AssertionError("inspect.Signature.bind ran on a call")

    def forward(self, tokens, hidden=None, *more, **options):
        return tokens

    monkeypatch.setattr(inspect.Signature, "bind", bind)
    seen = []
    wrapped = wrap_call(forward, lambda self_, arguments: seen.append(arguments), None, "forward")

    assert wrapped(None, 3, hidden=7, extra=1) == 3
    assert seen == [{"self": None, "tokens": 3, "hidden": 7, "extra": 1}]


def test_typed_wrapper_awaits_coroutine_functions():
    seen = []

    def on_exit(self, arguments, result):
        seen.append(result)

    wrapped = wrap_call(_Model.forward_async, None, on_exit, "Model.forward_async")

    assert asyncio.run(wrapped(_Model(), tokens=5)) == "5:None"
    assert seen == ["5:None"]


class _Stream:
    """A chat completion stream: the chunks it yields and whether it was closed."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def stream(self, request, result_generator, request_id, model_name="model"):
        try:
            for chunk in self.chunks:
                yield chunk
        finally:
            self.closed = True


def _collect(stream_generator):
    async def consume():
        return [chunk async for chunk in stream_generator]

    return asyncio.run(consume())


def test_typed_agenerator_wrapper_counts_items_and_binds_the_request_id_by_name(monkeypatch):
    seen = []

    def on_item(self, arguments, position, item):
        seen.append((arguments.get("request_id"), position, item))

    def failing_on_item(self, arguments, position, item):
        raise ValueError("hook failed")

    monkeypatch.setattr(hooks, "_reported", set())
    stream = _Stream(["role", "data: token", "data: [DONE]\n\n"])
    wrapped = wrap_generator(_Stream.stream, on_item, "Stream.stream")

    # The request id is read by name, whether it was passed by position or by keyword.
    assert _collect(wrapped(stream, None, None, "chatcmpl-req-1")) == stream.chunks
    assert _collect(wrapped(stream, request=None, result_generator=None, request_id="chatcmpl-req-2")) == stream.chunks
    assert [entry[:2] for entry in seen] == [
        ("chatcmpl-req-1", 1),
        ("chatcmpl-req-1", 2),
        ("chatcmpl-req-1", 3),
        ("chatcmpl-req-2", 1),
        ("chatcmpl-req-2", 2),
        ("chatcmpl-req-2", 3),
    ]

    with _warnings_of("vllm_ascend.trace.hooks") as warnings:
        assert _collect(wrap_generator(_Stream.stream, failing_on_item, "Stream.stream")(stream, None, None, "r"))
    assert [record.getMessage() for record in warnings] == [
        "Trace hook failing_on_item of Stream.stream failed and is skipped when it fails again (hook failed)"
    ]


def test_closing_the_wrapped_stream_closes_the_stream_of_the_serving_layer():
    stream = _Stream(["a", "b", "c"])
    generator = wrap_generator(_Stream.stream, None, "Stream.stream")(stream, None, None, "r")

    async def read_one_chunk_and_stop():
        assert await generator.__anext__() == "a"
        await generator.aclose()

    asyncio.run(read_one_chunk_and_stop())

    assert stream.closed is True


def _owner(target):
    """The module or class the patcher wraps a target on: for a class whose module-level name a patch
    rebound (``Scheduler``), the upstream class that name's ``__mro__`` leads to."""
    return patcher._resolve_owner(target)


@pytest.mark.parametrize("scope", ["platform", "worker"])
def test_apply_trace_patches_mounts_each_scope_once_and_restores(monkeypatch, scope):
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    all_targets = hooks.TARGETS_BY_SCOPE[scope]
    required_targets = [target for target in all_targets if not target.optional]
    # Save every target owner (including optional ones) so cleanup leaves no wrapped methods behind.
    originals = {}
    for target in all_targets:
        try:
            owner = _owner(target)
            originals[target] = (owner, getattr(owner, target.function), target.function in vars(owner))
        except (ImportError, AttributeError):
            continue

    try:
        apply_trace_patches(scope)
        apply_trace_patches(scope)
        for target in required_targets:
            wrapped = getattr(_owner(target), target.function)
            assert getattr(wrapped, _WRAPPED_ATTR, False) is True
            assert wrapped.__wrapped__ is originals[target][1]
    finally:
        for target, (owner, original, owned) in originals.items():
            if owned:
                setattr(owner, target.function, original)
            else:
                delattr(owner, target.function)


def test_trace_off_mounts_nothing(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    from vllm.v1.core.sched.scheduler import Scheduler

    apply_trace_patches("platform")

    assert not getattr(Scheduler.schedule, _WRAPPED_ATTR, False)


@contextlib.contextmanager
def _selfcheck_lines():
    """The ``ascend_diag_selfcheck`` lines the patcher logs, read on its own logger at INFO."""
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger(patcher.__name__)
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


def _selfcheck_of(records):
    return [
        (record.levelno, record.getMessage()) for record in records if "ascend_diag_selfcheck" in record.getMessage()
    ]


@pytest.mark.parametrize("scope", ["platform", "worker"])
def test_apply_trace_patches_logs_how_many_of_its_targets_are_mounted(monkeypatch, scope):
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    targets = hooks.TARGETS_BY_SCOPE[scope]
    originals = {
        target: (getattr(_owner(target), target.function), target.function in vars(_owner(target)))
        for target in targets
    }

    try:
        with _selfcheck_lines() as records:
            apply_trace_patches(scope)
        lines = _selfcheck_of(records)
    finally:
        for target, (original, owned) in originals.items():
            if owned:
                setattr(_owner(target), target.function, original)
            else:
                delattr(_owner(target), target.function)

    # Every target of this vLLM build resolves, the optional ones included: one INFO line, nothing missing.
    assert lines == [
        (
            logging.INFO,
            f"ascend_diag_selfcheck item=trace.{scope} result=ok mounted={len(targets)} expected={len(targets)}",
        )
    ]


def test_a_missing_optional_trace_target_shows_in_the_mounted_count(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    target = hooks.TraceTarget("vllm_ascend.worker.v2.model_runner", "no_such_method", "NPUModelRunner", optional=True)
    monkeypatch.setattr(patcher, "TARGETS_BY_SCOPE", {"worker": (target,)})

    with _selfcheck_lines() as records:
        apply_trace_patches("worker")
    lines = _selfcheck_of(records)

    # An optional target is skipped without a warning of its own; the count is what reports it.
    assert lines == [(logging.WARNING, "ascend_diag_selfcheck item=trace.worker result=degraded mounted=0 expected=1")]


def test_schedule_hooks_log_the_running_queue_from_the_step_output(monkeypatch):
    monkeypatch.setenv("ROLE", "prefill")
    actions = []
    monkeypatch.setattr(hooks, "log_action", lambda action, request_id, role=None: actions.append((action, request_id)))
    scheduler = SimpleNamespace(
        waiting=[SimpleNamespace(request_id="w")],
        running=[],
        kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 9)),
    )
    output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r1")],
        scheduled_cached_reqs=SimpleNamespace(resumed_from_preemption=[SimpleNamespace(req_id="r2")], num_reqs=1),
    )

    hooks.on_schedule_enter(scheduler, {})
    hooks.on_schedule_exit(scheduler, {}, output)

    # The running queue itself is left as it is: the records come from the step output.
    assert type(scheduler.running) is list and scheduler.running == []
    assert actions == [
        ("try to schedule in waiting queue", "w"),
        ("success add to seq groups", "r1"),
        ("success add to seq groups", "r2"),
        ("Prefill start execute_model", "r1"),
    ]
    assert output.engine_core_str == f"{hooks.os.getpid()}-{output.execute_model_start_time}"
    assert output.start_free_block_num == 9
    assert output.engine_step_start_time == scheduler._trace_step_start


def _engine_request(request_id):
    from vllm import SamplingParams
    from vllm.v1.request import Request

    return Request(request_id, [1, 2, 3], sampling_params=SamplingParams(), pooling_params=None)


def _scheduler_stub(waiting):
    return SimpleNamespace(
        waiting=waiting,
        running=[],
        kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 9)),
    )


def _step_output():
    return SimpleNamespace(scheduled_new_reqs=[], scheduled_cached_reqs=None)


def test_profile_line_takes_the_execute_model_start_of_its_own_step(monkeypatch):
    # Asynchronous scheduling: EngineCore.step_with_batch_queue schedules the
    # next step before it passes the previous step's output to the scheduler.
    monkeypatch.setenv("ROLE", "prefill")
    lines = []
    monkeypatch.setattr(hooks, "log_raw", lines.append)
    clock = iter([100.0, 100.5, 200.0, 200.5, 260.0, 261.0])
    monkeypatch.setattr(hooks, "now", lambda: next(clock))
    scheduler = _scheduler_stub([])
    first = _step_output()
    first.total_num_scheduled_tokens = 8
    second = _step_output()
    second.total_num_scheduled_tokens = 8

    hooks.on_schedule_enter(scheduler, {})
    hooks.on_schedule_exit(scheduler, {}, first)  # step 1 starts execute_model at 100.5
    hooks.on_schedule_enter(scheduler, {})
    hooks.on_schedule_exit(scheduler, {}, second)  # step 2 is scheduled first
    hooks.on_update_from_output_enter(scheduler, {"scheduler_output": first})
    hooks.on_update_from_output_exit(scheduler, {"scheduler_output": first}, {})

    # profile: role|step start|step finish|ms|...|execute_model start|execute_model end|...
    fields = lines[-1].split("|")
    assert float(fields[1]) == 100.0 and float(fields[2]) == 261.0
    assert float(fields[9]) == 100.5
    assert float(fields[10]) == 260.0
    assert fields[-1] == first.engine_core_str == f"{hooks.os.getpid()}-100.5"
    # The scheduler keeps no start of its own that a later step could replace.
    assert not hasattr(scheduler, "execute_model_start_time")


def test_stream_hook_logs_the_token_and_finish_points_of_the_timeline(monkeypatch):
    actions = []
    monkeypatch.setattr(hooks, "log_action", lambda action, request_id, role=None: actions.append((action, request_id)))
    chunks = ["role", "token 1", "token 2", "token 3", "token 4", "data: [DONE]\n\n"]

    for position, chunk in enumerate(chunks, start=1):
        hooks.on_stream_item(None, {"request_id": "chatcmpl-req-1"}, position, chunk)
    hooks.on_stream_item(None, {}, 2, "token 1")

    assert actions == [
        ("First decode output token", "chatcmpl-req-1"),
        ("Second decode output token", "chatcmpl-req-1"),
        ("Third decode output token", "chatcmpl-req-1"),
        ("Finish decode pickle and start response", "chatcmpl-req-1"),
        ("First decode output token", "unknown"),
    ]


def test_schedule_hooks_log_requests_that_start_waiting_for_a_remote_kv(monkeypatch):
    from vllm.v1.request import RequestStatus

    actions = []
    monkeypatch.setattr(hooks, "log_action", lambda action, request_id, role=None: actions.append((action, request_id)))
    already_waiting = _engine_request("already-0123abcd")
    already_waiting.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    newcomer = _engine_request("new-0123abcd")
    scheduler = _scheduler_stub([already_waiting, newcomer])

    hooks.on_schedule_enter(scheduler, {})
    # What Scheduler.schedule does to a request whose KV is loaded asynchronously.
    newcomer.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    hooks.on_schedule_exit(scheduler, {}, _step_output())

    assert ("Add need pulling sequence", "new-0123abcd") in actions
    assert ("Add need pulling sequence", "already-0123abcd") not in actions
    # The hooks only read the requests and the queues.
    assert newcomer.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert "_vllm_ascend_trace_status" not in vars(newcomer)
    assert scheduler.waiting == [already_waiting, newcomer] and type(scheduler.running) is list


def test_platform_trace_leaves_request_status_and_scheduler_running_as_vllm_defines(monkeypatch, trace_dir):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request, RequestStatus

    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    monkeypatch.setenv("ROLE", "decode")
    # What each target owner had before the platform patch mounted its scope.
    originals = {}
    for target in hooks.PLATFORM_TARGETS:
        try:
            owner = _owner(target)
        except (ImportError, AttributeError):
            continue
        originals[target] = (getattr(owner, target.function), target.function in vars(owner))

    try:
        # The platform package imports this module at service start when the trace is on.
        platform_patch = importlib.import_module("vllm_ascend.patch.platform.patch_trace")
        importlib.reload(platform_patch)

        # Request.status is the instance attribute vLLM defines, not a logging property.
        assert "status" not in vars(Request)
        assert not hasattr(Request, "_vllm_ascend_trace_status_patched")
        request = _engine_request("chatcmpl-req-0123abcd")
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        assert request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
        assert "_vllm_ascend_trace_status" not in vars(request)
        assert trace_utils._writer is None  # the assignment alone wrote no record

        # The stream points of the timeline are a typed hook on the serving class.
        serving = importlib.import_module("vllm.entrypoints.openai.chat_completion.serving").OpenAIServingChat
        assert getattr(serving.chat_completion_stream_generator, _WRAPPED_ATTR, False) is True

        # No hook or patch hands Scheduler a `running` stand-in.
        assert "running" not in vars(Scheduler)
        request.status = RequestStatus.WAITING
        scheduler = _scheduler_stub([request])
        hooks.on_schedule_enter(scheduler, {})
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        hooks.on_schedule_exit(scheduler, {}, _step_output())
        assert type(scheduler.running) is list and scheduler.running == []
    finally:
        for target, (original, owned) in originals.items():
            if owned:
                setattr(_owner(target), target.function, original)
            else:
                delattr(_owner(target), target.function)

    # The timeline point the Request.status property used to produce comes from the scheduler state.
    lines = _lines(trace_dir)
    assert any("<<<Action: Add need pulling sequence; " in line and "RequestID:chatcmpl-req;" in line for line in lines)
    assert any("<<<Action: try to schedule in waiting queue; " in line for line in lines)


def test_a_failing_hook_is_reported_once_per_target_not_once_per_function(monkeypatch):
    """F-44: one hook function serves several targets (``on_schedule_enter``
    the scheduler and the recompute scheduler). A failure on one of them must
    not hide the failure on the other."""
    monkeypatch.setattr(hooks, "_reported", set())

    def failing(self, arguments):
        raise ValueError("hook failed")

    with _warnings_of("vllm_ascend.trace.hooks") as warnings:
        hooks.safe_hook("Scheduler.schedule", failing, None, {})
        hooks.safe_hook("Scheduler.schedule", failing, None, {})
        hooks.safe_hook("RecomputeScheduler.schedule", failing, None, {})

    assert [record.getMessage() for record in warnings] == [
        "Trace hook failing of Scheduler.schedule failed and is skipped when it fails again (hook failed)",
        "Trace hook failing of RecomputeScheduler.schedule failed and is skipped when it fails again (hook failed)",
    ]


class _Queue:
    """A queue of the engine core that notes what it is asked to put and returns a fixed value on get."""

    def __init__(self, value=None):
        self.value = value
        self.items = []

    def put_nowait(self, item, *args, **kwargs):
        self.items.append(item)

    def get(self, *args, **kwargs):
        return self.value


def test_queue_wrappers_keep_working_when_their_hook_fails(monkeypatch):
    """F-41: the hooks installed on the engine core's queues run outside the
    wrapper that isolates the typed hooks. A failure of theirs is reported
    once and the queue call goes on, like for any other trace hook."""
    from vllm.v1.engine import EngineCoreRequestType

    monkeypatch.setattr(hooks, "_reported", set())
    monkeypatch.setenv("ROLE", "prefill")
    monkeypatch.setattr(hooks, "log_action", Mock(side_effect=ValueError("log down")))
    request = _engine_request("req-0123abcd")
    core = SimpleNamespace(input_queue=_Queue(), output_queue=_Queue((0, SimpleNamespace(outputs=[request]))))

    with _warnings_of("vllm_ascend.trace.hooks") as warnings:
        hooks.on_engine_core_inputs(core, {})
        hooks.on_engine_core_inputs(core, {})
        core.input_queue.put_nowait((EngineCoreRequestType.ADD, request))
        core.input_queue.put_nowait((EngineCoreRequestType.ADD, request))
        hooks.on_engine_core_outputs(core, {})
        core.output_queue.get()
        core.output_queue.get()

    # The queue calls themselves are unaffected, each wrapper is installed once, and each failure is reported once.
    assert core.input_queue.items == [(EngineCoreRequestType.ADD, request)] * 2
    assert [record.getMessage() for record in warnings] == [
        "Trace hook _log_request_taken_in of EngineCoreProc.input_queue.put_nowait failed and is skipped when it "
        "fails again (log down)",
        "Trace hook _log_outputs_taken_out of EngineCoreProc.output_queue.get failed and is skipped when it fails "
        "again (log down)",
    ]


def test_queue_wrappers_log_the_requests_and_outputs_they_see(monkeypatch):
    from vllm.v1.engine import EngineCoreRequestType

    actions = []
    monkeypatch.setattr(hooks, "log_action", lambda action, request_id, role=None: actions.append((action, request_id)))
    monkeypatch.setenv("ROLE", "decode")
    request = _engine_request("req-0123abcd")
    core = SimpleNamespace(input_queue=_Queue(), output_queue=_Queue((0, SimpleNamespace(outputs=[request]))))

    hooks.on_engine_core_inputs(core, {})
    core.input_queue.put_nowait((EngineCoreRequestType.ADD, request))
    core.input_queue.put_nowait((EngineCoreRequestType.ABORT, request))
    hooks.on_engine_core_outputs(core, {})
    core.output_queue.get()

    # A decode engine core dispatches the request it takes in; its outputs are no prefill outputs.
    assert actions == [("Start to dispatch decode request", "req-0123abcd")]


def test_the_local_ip_is_read_on_first_use_not_at_import(monkeypatch, trace_dir):
    """A process that writes no record opens no socket for its IP, and the IP is read once."""
    monkeypatch.setattr(trace_utils, "_ip", None)
    opened = []

    class _Socket:
        def __init__(self, family, kind):
            opened.append((family, kind))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def connect(self, address):
            opened.append(address)

        def getsockname(self):
            return ("10.1.2.3", 0)

    monkeypatch.setattr(trace_utils.socket, "socket", _Socket)
    assert trace_utils.ip_str() == "10.1.2.3"
    assert opened == [(trace_utils.socket.AF_INET, trace_utils.socket.SOCK_DGRAM), ("10.255.255.255", 1)]
    assert trace_utils.ip_str() == "10.1.2.3" and len(opened) == 2

    # A fresh import reads no IP: the attribute is still unset until a record needs it.
    fresh = subprocess.run(
        [sys.executable, "-c", "import vllm_ascend.trace.utils as u; print(u._ip)"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert fresh.returncode == 0 and fresh.stdout.splitlines()[-1] == "None"


def test_the_scheduler_boundary_note_names_dyntra_lb_scheduler():
    """F-40: ``DyntraLBScheduler`` has a ``schedule()`` of its own that the trace does not wrap; the docs say so."""
    readme = (REPO_ROOT / "vllm_ascend" / "trace" / "README.md").read_text(encoding="utf-8")
    assert "DyntraLBScheduler" in readme and "schedule()" in readme
    assert "DyntraLBScheduler" in inspect.getsource(hooks)


def test_every_action_the_hooks_emit_is_a_column_of_the_timeline_report():
    import ast

    parser = _load_parser()
    hook_tree = ast.parse((REPO_ROOT / "vllm_ascend" / "trace" / "hooks.py").read_text())
    logged = set()
    for call in ast.walk(hook_tree):
        if not isinstance(call, ast.Call) or getattr(call.func, "id", None) not in (
            "log_action",
            "_log_prefill_outputs",
        ):
            continue
        # log_action(action, ...) names its action first; _log_prefill_outputs(result, *actions) after the result.
        arguments = call.args[:1] if call.func.id == "log_action" else call.args[1:]
        for argument in arguments:
            logged.update(
                node.value
                for node in ast.walk(argument)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
            )
    columns = set(parser._get_action_map())
    # Names the parser derives from a role: the prefill variant of an action.
    role_variants = {name for mapping in parser._ACTION_ROLE_MAP.values() for name in mapping.values()}
    produced = logged | set(hooks._STREAM_TOKEN_ACTIONS.values())

    assert logged <= columns
    assert set(parser._ACTION_ROLE_MAP) <= produced
    # The two columns without a source belong to a serving class this vLLM build does not have.
    assert columns - produced - role_variants == {
        "Get prefill engine request and start pickle",
        "Finish process request in prefill engine",
    }


def test_trace_package_has_no_exec_and_no_synchronous_file_logging():
    trace_dir_path = REPO_ROOT / "vllm_ascend" / "trace"
    sources = " ".join(file.read_text() for file in trace_dir_path.glob("*.py"))
    patch_dir = REPO_ROOT / "vllm_ascend" / "patch"
    sources += (patch_dir / "platform" / "patch_trace.py").read_text()
    sources += (patch_dir / "worker" / "patch_trace.py").read_text()

    assert "exec(" not in sources
    assert "FileHandler" not in sources
    assert "tracelogger_namelist" not in sources
    # Neither Request.status nor Scheduler.running is replaced by a logging stand-in.
    assert "Request.status =" not in sources and "TraceRunningList" not in sources
    assert ".running = " not in sources
    assert not (trace_dir_path / "tracelogger_namelist.yml").exists()
