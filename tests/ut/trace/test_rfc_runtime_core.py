#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Regression tests for the trace runtime core: 表一 #2, #4, #7, #11, #13 and #14.

Wherever a traced object is a vLLM object the tests use the real vLLM 0.35.0 classes
(``ChatCompletionRequest``, ``Request``, ``BaseServing._base_request_id``,
``OpenAIServingChat.chat_completion_stream_generator``).
"""

import asyncio
import errno
import functools
import inspect
import logging
import os
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from starlette.requests import Request as StarletteRequest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.serve.engine.serving import BaseServing
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request

import vllm_ascend.trace
from vllm_ascend.trace import patcher, prof_wrapper, utils

REPO_ROOT = Path(__file__).resolve().parents[3]

ACTION_LINE = (
    r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - "
    r"<<<Action: (?P<action>.+); Timestamp:(?P<timestamp>\d+\.\d+); "
    r"RequestID:(?P<request_id>[^;]+); Role:(?P<role>\S+)"
)
RAW_LINE = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - (?P<message>.+)"
NAMESPACE_NAMES = "sorted(set(locals()) - {'__builtins__', 'p'})"


class _BodyFailure(RuntimeError):
    """Exception raised by generator bodies under test."""


class _Targets:
    """Targets living in a throw-away module, used to exercise ``patcher._wrap_target``."""

    @staticmethod
    def double(number):
        return number * 2

    @classmethod
    def class_name(cls, suffix=""):
        return cls.__name__ + suffix

    def remainder(self, dividend, divisor):
        return dividend % divisor


def _record_call(phase):
    """Trace operation that reports the namespace it runs in."""
    return f"import _trace_probe as p\np.events.append(({phase!r}, self, args, kwargs, result))"


def _record_value(expression):
    """Trace operation that reports ``expression`` evaluated in its namespace."""
    return f"import _trace_probe as p\np.values.append({expression})"


def _record_args():
    """Trace operation valid at entry time: reports ``self``/``args``/``kwargs`` only."""
    return "import _trace_probe as p\np.events.append((self, args, kwargs))"


def _trace_warnings(caplog):
    return [
        record
        for record in caplog.records
        if record.name.startswith("vllm_ascend.trace") and record.levelno >= logging.WARNING
    ]


def _profiler_records(caplog):
    return [record for record in caplog.records if record.name == prof_wrapper.__name__]


def _open_fd_count():
    for fd_dir in ("/proc/self/fd", "/dev/fd"):  # Linux and macOS
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    pytest.skip("counting file descriptors needs /proc/self/fd or /dev/fd")


def _close_writers(timeout=None):
    """Wait for queued lines to be written; nothing to do for a sink that writes synchronously."""
    if hasattr(utils, "close_trace_writers"):
        utils.close_trace_writers(timeout=timeout)


def _read_process_log(directory, pid=None):
    path = directory / f"log_pid_{os.getpid() if pid is None else pid}.log"
    return path.read_text(encoding="utf-8")


def _read_only_log_file(directory):
    (path,) = list(directory.glob("*.log"))
    return path.read_text(encoding="utf-8")


def _http_request(headers):
    """Real Starlette request carrying the given (decoded) headers."""
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
    }
    return StarletteRequest(scope)


def _engine_core_request(request_id):
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        prompt_embeds=None,
        prompt_is_token_ids=None,
        client_index=0,
        current_wave=0,
        priority=0,
        trace_headers=None,
        resumable=False,
        external_req_id=None,
        reasoning_ended=None,
        reasoning_parser_kwargs=None,
        abort_immediately=False,
        session_id=None,
        kv_hints=None,
        block_hashes=None,
    )


def _write_namelist(tmp_path, targets):
    lines = ["type: marker", "targets:"]
    for target in targets:
        lines.append(f"  - module: {target['module']!r}")
        lines.append(f"    trace_scope: {target['trace_scope']}")
        lines.append(f"    function_name: {target['function_name']}")
        if "entry_operation" in target:
            lines.append("    entry_operation: |")
            lines.extend(f"      {line}" for line in target["entry_operation"].splitlines())
    path = tmp_path / "namelist.yml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _chat_request():
    return ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], model="test-model")


def _counting_stream(count, delay):
    for index in range(count):
        time.sleep(delay)
        yield index


async def _delayed_stream(count, delay):
    for index in range(count):
        await asyncio.sleep(delay)
        yield index


def _failing_stream():
    yield 1
    raise _BodyFailure("stream body failed")


async def _failing_async_stream():
    yield 1
    raise _BodyFailure("stream body failed")


@pytest.fixture
def trace_dir(tmp_path, monkeypatch):
    """Send trace output to a temporary directory and close the writers when the test ends."""
    monkeypatch.delenv("ROLE", raising=False)
    monkeypatch.delenv("TRACE_OUTPUT_DIRECTORY", raising=False)
    monkeypatch.setattr(utils, "trace_output_directory", str(tmp_path))
    monkeypatch.setattr(utils, "ip_str", "10.0.0.1")
    monkeypatch.setattr(utils, "_WARNED", set(), raising=False)
    yield tmp_path
    _close_writers()


@pytest.fixture
def probe(monkeypatch):
    """Tiny module that trace operations import to report what they observed."""
    module = ModuleType("_trace_probe")
    module.events = []
    module.values = []
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.fixture
def target_module(monkeypatch):
    """Publish ``_Targets`` as an importable module and restore its attributes afterwards."""
    module = ModuleType("rfc_trace_test_target")
    module.Targets = _Targets
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for name in ("double", "class_name", "remainder"):
        monkeypatch.setattr(_Targets, name, vars(_Targets)[name])
    return module


# --------------------------------------------------------------------------- A1: 表一 #2 / #14 log sink


@pytest.mark.skipif(not (os.path.isdir("/proc/self/fd") or os.path.isdir("/dev/fd")), reason="nowhere to count fds")
def test_a1_short_lived_threads_share_one_file_and_leak_no_descriptors(trace_dir):
    """One never-closed FileHandler used to be created per (pid, tid)."""
    fd_before = _open_fd_count()

    def log_fifty_lines():
        for _ in range(50):
            utils.log_action("thread action", "chatcmpl-job-00000001")

    threads = [threading.Thread(target=log_fifty_lines) for _ in range(200)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    fd_after = _open_fd_count()

    assert fd_after - fd_before <= 1
    assert sorted(path.name for path in trace_dir.iterdir()) == [f"log_pid_{os.getpid()}.log"]
    _close_writers()
    assert _read_process_log(trace_dir).count("<<<Action: thread action;") == 10_000
    assert _open_fd_count() == fd_before


def test_a1_directory_is_created_once_instead_of_once_per_line(trace_dir, monkeypatch):
    mkdir_calls = []
    real_mkdir = os.mkdir

    def counting_mkdir(path, *args, **kwargs):
        mkdir_calls.append(os.fspath(path))
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", counting_mkdir)
    for _ in range(1000):
        utils.log_action("repeated action", "chatcmpl-job-00000001")
    _close_writers()

    assert mkdir_calls.count(str(trace_dir)) == 1
    assert _read_process_log(trace_dir).count("<<<Action: repeated action;") == 1000


def test_a1_queue_is_bounded_and_drops_are_reported_once(trace_dir, monkeypatch, caplog):
    """A writer that cannot keep up drops and counts lines instead of buffering without bound."""
    monkeypatch.setattr(utils, "_QUEUE_SIZE", 64, raising=False)
    real_write_line = getattr(utils, "_write_line", None)

    def slow_write_line(fd, data):
        time.sleep(0.02)
        real_write_line(fd, data)

    monkeypatch.setattr(utils, "_write_line", slow_write_line, raising=False)
    for _ in range(1000):
        utils.log_action("burst action", "chatcmpl-job-00000001")
    writer = utils._WRITERS[str(trace_dir)]
    _close_writers(timeout=30)
    written = _read_process_log(trace_dir).count("<<<Action: burst action;")
    assert 1 <= written <= 65
    assert writer.dropped == 1000 - written
    warnings = _trace_warnings(caplog)
    assert len(warnings) == 1 and "full" in warnings[0].getMessage()


def test_a1_close_reaches_the_writer_even_when_the_queue_is_full(trace_dir, monkeypatch):
    """close() used to give up when the queue was full: the sentinel never reached the writer
    thread, the file descriptor stayed open and a new writer for the same file was started."""
    monkeypatch.setattr(utils, "_QUEUE_SIZE", 4, raising=False)
    real_write_line = utils._write_line
    release = threading.Event()
    entered = threading.Event()

    def blocked_write_line(fd, data):
        entered.set()
        release.wait(timeout=10)
        real_write_line(fd, data)

    monkeypatch.setattr(utils, "_write_line", blocked_write_line, raising=False)
    for index in range(10):
        utils.log_action("blocked action", f"chatcmpl-job-{index:03d}")
    writer = utils._WRITERS[str(trace_dir)]
    # the writer holds one record inside blocked_write_line; keep queueing until the bounded
    # queue is full, so the sentinel has nowhere to go without making room
    assert entered.wait(timeout=5)
    deadline = time.monotonic() + 5.0
    while not writer._queue.full() and time.monotonic() < deadline:
        utils.log_action("fill action", "chatcmpl-job-fill")
    assert writer._queue.full()

    writer.close(timeout=1.0)

    # one queued line was dropped to make room for the sentinel
    assert None in list(writer._queue.queue)
    release.set()
    writer._thread.join(timeout=5.0)
    assert not writer._thread.is_alive()
    assert writer.closed
    assert writer._fd is None  # the thread closed the file when it saw the sentinel


def test_a1_closed_writers_are_replaced_by_fresh_ones(trace_dir):
    """After close_trace_writers() the registry is empty and the next line opens the file again."""
    utils.log_action("before close", "chatcmpl-job-00000001")
    utils.close_trace_writers()
    assert not utils._WRITERS
    utils.log_action("after close", "chatcmpl-job-00000002")
    _close_writers()

    text = _read_process_log(trace_dir)
    assert "<<<Action: before close;" in text
    assert "<<<Action: after close;" in text


def test_a1_unwritable_directory_is_fail_open(trace_dir, monkeypatch, caplog):
    """An unusable output directory must not raise into the caller and is reported once."""
    (trace_dir / "plain_file").write_text("not a directory", encoding="utf-8")
    broken_directory = str(trace_dir / "plain_file" / "trace")
    monkeypatch.setattr(utils, "trace_output_directory", broken_directory)
    open_attempts = []
    real_open = getattr(utils, "_open_log_file", None)

    def counting_open(directory, owner_pid):
        open_attempts.append(directory)
        return real_open(directory, owner_pid)

    monkeypatch.setattr(utils, "_open_log_file", counting_open, raising=False)

    started = time.monotonic()
    utils.log_action("first action", "chatcmpl-job-00000001")
    for _ in range(1000):
        utils.log_action("later action", "chatcmpl-job-00000001")
    elapsed = time.monotonic() - started
    _close_writers()

    assert open_attempts == [broken_directory]
    assert len(_trace_warnings(caplog)) == 1
    assert elapsed < 10
    assert list(trace_dir.rglob("*.log")) == []


def test_a1_disk_full_is_circuit_broken_without_stack_traces(trace_dir, monkeypatch, caplog, capsys):
    """ENOSPC must neither reach the caller nor print a stack trace for every line."""

    def raise_enospc(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    class DiskFullStream:
        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self):
            pass

    real_emit = logging.StreamHandler.emit

    def disk_full_emit(self, record):
        if not isinstance(self, logging.FileHandler):
            return real_emit(self, record)
        real_stream, self.stream = self.stream, DiskFullStream()
        try:
            real_emit(self, record)
        finally:
            self.stream = real_stream

    monkeypatch.setattr(logging.StreamHandler, "emit", disk_full_emit)
    monkeypatch.setattr(utils, "_write_line", raise_enospc, raising=False)
    for _ in range(1000):
        utils.log_action("disk full action", "chatcmpl-job-00000001")
    _close_writers()

    stderr = capsys.readouterr().err
    assert "Traceback" not in stderr, f"{stderr.count('Traceback')} stack traces printed for 1000 lines"
    assert len(_trace_warnings(caplog)) == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a1_forked_child_logs_to_its_own_file(trace_dir):
    """After fork the child must never write through the writer thread inherited from the parent."""
    utils.log_action("parent action", "chatcmpl-job-00000001")
    child_pid = os.fork()
    if child_pid == 0:
        exit_code = 1
        try:
            utils.log_action("child action", "chatcmpl-job-00000002")
            _close_writers()
            exit_code = 0
        finally:
            os._exit(exit_code)
    _, status = os.waitpid(child_pid, 0)
    _close_writers()

    assert os.waitstatus_to_exitcode(status) == 0
    assert sorted(path.name for path in trace_dir.iterdir()) == sorted(
        [f"log_pid_{os.getpid()}.log", f"log_pid_{child_pid}.log"]
    )
    parent_log = _read_process_log(trace_dir)
    child_log = _read_process_log(trace_dir, child_pid)
    assert parent_log.count("<<<Action: parent action;") == 1
    assert "child action" not in parent_log
    assert child_log.count("<<<Action: child action;") == 1
    assert "parent action" not in child_log


def test_a1_line_format_is_unchanged(trace_dir, monkeypatch):
    """The offline parser depends on the exact Action and raw line format."""
    monkeypatch.setenv("ROLE", "prefill")
    before = time.time()
    utils.log_action("PD api server get request", "chatcmpl-job-00000001")
    after = time.time()
    utils.log_raw("profile: prefill_10.0.0.1|1.0|2.0|3.0")
    _close_writers()

    action_line, raw_line = _read_process_log(trace_dir).splitlines()
    action = re.fullmatch(ACTION_LINE, action_line)
    assert action is not None, action_line
    assert action.group("action") == "PD api server get request"
    assert before <= float(action.group("timestamp")) <= after
    assert action.group("request_id") == "chatcmpl-job-00000001"
    assert action.group("role") == "prefill_10.0.0.1"
    raw = re.fullmatch(RAW_LINE, raw_line)
    assert raw is not None, raw_line
    assert raw.group("message") == "profile: prefill_10.0.0.1|1.0|2.0|3.0"


def test_a1_asctime_is_byte_compatible_with_logging_defaults(monkeypatch):
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    for created in (1700000000.0, 1700000000.5, 1700000000.9999999, time.time()):
        monkeypatch.setattr(time, "time", lambda created=created: created)
        record = logging.LogRecord("t", logging.INFO, __file__, 1, "message", None, None)
        assert utils._format_asctime(created) == formatter.formatTime(record)
        assert f"{utils._format_asctime(created)} - message" == formatter.format(record)


def test_a1_pending_lines_are_flushed_at_interpreter_exit(tmp_path):
    """The sink is asynchronous: queued lines must still reach the file when the process exits."""
    script = "from vllm_ascend.trace.utils import log_action; log_action('exit action', 'chatcmpl-job-00000001')"
    env = {**os.environ, "TRACE_OUTPUT_DIRECTORY": str(tmp_path), "ROLE": "decode"}
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stderr
    (line,) = _read_only_log_file(tmp_path).splitlines()
    assert re.fullmatch(ACTION_LINE, line), line


def test_a1_log_action_timestamp_reaches_the_asctime_prefix(trace_dir):
    """A fallback record that stands for an earlier moment writes that moment into the
    ``Timestamp:`` field AND into the line's asctime prefix (the prefix used to show the
    moment the slow call returned)."""
    utils.log_action("PD api server get request", "chatcmpl-job-00000001", timestamp=1_700_000_000.5)
    _close_writers()

    (line,) = _read_process_log(trace_dir).splitlines()

    assert line.startswith(
        f"{utils._format_asctime(1_700_000_000.5)} - <<<Action: PD api server get request; "
        f"Timestamp:1700000000.5; RequestID:chatcmpl-job-00000001;"
    )


def test_a1_close_with_zero_timeout_still_stops_the_writer_thread(trace_dir):
    """``close(timeout=0)`` delivers the sentinel without waiting: the writer thread stops
    and the file descriptor is closed (it used to leave the thread blocked on the queue)."""
    utils.log_action("one action", "chatcmpl-job-00000001")
    writer = utils._WRITERS[str(trace_dir)]

    writer.close(timeout=0.0)

    writer._thread.join(timeout=5.0)
    assert not writer._thread.is_alive()
    assert writer.closed
    assert "<<<Action: one action;" in _read_process_log(trace_dir)


# --------------------------------------------------------------------------- A2: 表一 #14 exec breaker


@pytest.mark.parametrize("phase", ["entry_operation", "exit_operation"])
def test_a2_failing_operation_is_logged_once_and_disabled(phase, caplog):
    seen = []

    def target(self, value):
        seen.append(value)
        return value * 2

    params = {phase: "raise RuntimeError('namelist field does not exist')"}
    wrapped = prof_wrapper.timer_prof_wrapper(target, params)

    results = [wrapped(SimpleNamespace(), index) for index in range(1000)]

    assert results == [index * 2 for index in range(1000)]
    assert seen == list(range(1000))
    records = _profiler_records(caplog)
    assert len(records) == 1
    assert records[0].exc_info is not None
    assert "target" in records[0].getMessage()


def test_a2_uncompilable_operation_is_reported_once_at_wrap_time(caplog):
    wrapped = prof_wrapper.timer_prof_wrapper(lambda self: 1, {"exit_operation": "this is not python("})

    assert [wrapped(None) for _ in range(100)] == [1] * 100

    assert len(_profiler_records(caplog)) == 1


def test_a2_operations_are_compiled_once_per_wrap(monkeypatch):
    exec_arguments, compile_arguments = [], []
    real_exec, real_compile = exec, compile

    def spy_exec(source, *args, **kwargs):
        exec_arguments.append(type(source))
        return real_exec(source, *args, **kwargs)

    def spy_compile(source, *args, **kwargs):
        compile_arguments.append(source)
        return real_compile(source, *args, **kwargs)

    monkeypatch.setattr(prof_wrapper, "exec", spy_exec, raising=False)
    monkeypatch.setattr(prof_wrapper, "compile", spy_compile, raising=False)
    params = {"entry_operation": "entry_seen = True", "exit_operation": "exit_seen = entry_seen"}
    wrapped = prof_wrapper.marker_prof_wrapper(lambda self: "result", params)

    assert [wrapped(object()) for _ in range(100)] == ["result"] * 100
    assert sorted(compile_arguments) == sorted(params.values())
    assert exec_arguments and set(exec_arguments) == {types.CodeType}


def test_a2_execute_operation_still_works_and_breaks_after_a_failure(caplog):
    namespace = {}

    prof_wrapper.execute_operation("seen = 1", namespace, "legacy")
    prof_wrapper.execute_operation(None, {}, "legacy")
    for _ in range(10):
        prof_wrapper.execute_operation("raise ValueError('boom')", {}, "legacy")

    assert namespace["seen"] == 1
    assert len(_profiler_records(caplog)) == 1


# --------------------------------------------------------------------------- A3: 表一 #13 wrappers


def test_a3_function_without_self_can_be_wrapped(probe):
    def ping(*, echo="pong"):
        return echo

    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.marker_prof_wrapper(ping, params)

    assert wrapped.__name__ == "ping"
    assert wrapped() == "pong"
    assert wrapped(echo="hi") == "hi"
    assert probe.events == [
        ("entry", None, (), {}, None),
        ("exit", None, (), {}, "pong"),
        ("entry", None, (), {"echo": "hi"}, None),
        ("exit", None, (), {"echo": "hi"}, "hi"),
    ]


def test_a3_first_parameter_named_self_is_exposed_and_removed_from_args(probe):
    class Greeter:
        def greet(self, name, punctuation="!"):
            return f"hello {name}{punctuation}"

    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.marker_prof_wrapper(Greeter.greet, params)
    greeter = Greeter()

    assert wrapped(greeter, "ada") == "hello ada!"

    assert probe.events == [("entry", greeter, ("ada",), {}, None), ("exit", greeter, ("ada",), {}, "hello ada!")]
    assert greeter.greet("bob", punctuation="?") == "hello bob?"


def test_a3_namespace_contains_exactly_the_documented_names(probe):
    def report(phase):
        return _record_value(f"({phase!r}, {NAMESPACE_NAMES})")

    marker = prof_wrapper.marker_prof_wrapper(
        lambda self, value: value, {"entry_operation": report("marker-entry"), "exit_operation": report("marker-exit")}
    )
    timer = prof_wrapper.timer_prof_wrapper(
        lambda self, value: value, {"entry_operation": report("timer-entry"), "exit_operation": report("timer-exit")}
    )

    marker(None, 1)
    timer(None, 2)

    assert probe.values == [
        ("marker-entry", ["args", "kwargs", "result", "self"]),
        ("marker-exit", ["args", "kwargs", "result", "self"]),
        ("timer-entry", ["args", "kwargs", "result", "self"]),
        ("timer-exit", ["args", "end_time", "kwargs", "result", "self", "start_time"]),
    ]


def test_a3_variable_set_in_entry_operation_is_visible_in_exit_operation(probe):
    params = {"entry_operation": "trace_start_marker = 42", "exit_operation": _record_value("trace_start_marker")}
    wrapped = prof_wrapper.marker_prof_wrapper(lambda self: "result", params)

    assert wrapped(None) == "result"

    assert probe.values == [42]


def test_a3_coroutine_function_keeps_entry_await_exit_behaviour(probe):
    async def fetch(value):
        await asyncio.sleep(0)
        return value

    params = {
        "entry_operation": _record_call("entry"),
        "exit_operation": _record_value("end_time - start_time >= 0"),
    }
    wrapped = prof_wrapper.timer_prof_wrapper(fetch, params)

    assert inspect.iscoroutinefunction(wrapped)
    assert asyncio.run(wrapped("value")) == "value"
    assert probe.events == [("entry", None, ("value",), {}, None)]
    assert probe.values == [True]


def test_a3_sync_generator_timer_measures_the_whole_consumption(probe):
    """Generator wrappers used to measure the creation of the generator object only."""
    wrapped = prof_wrapper.timer_prof_wrapper(
        _counting_stream, {"exit_operation": _record_value("end_time - start_time")}
    )

    assert inspect.isgeneratorfunction(wrapped)
    assert wrapped.__name__ == "_counting_stream"
    assert list(wrapped(6, 0.01)) == list(range(6))

    assert len(probe.values) == 1
    assert probe.values[0] >= 0.05


def test_a3_async_generator_timer_measures_the_whole_stream(probe):
    """Async generator functions used to be treated as plain functions: about 0.001 ms per call."""
    wrapped = prof_wrapper.timer_prof_wrapper(
        _delayed_stream, {"exit_operation": _record_value("end_time - start_time")}
    )

    async def consume():
        return [item async for item in wrapped(6, 0.01)]

    assert asyncio.run(consume()) == list(range(6))

    assert len(probe.values) == 1
    assert probe.values[0] >= 0.05


def test_a3_wrapper_of_a_real_vllm_async_generator_is_an_async_generator_function():
    original = OpenAIServingChat.chat_completion_stream_generator
    assert inspect.isasyncgenfunction(original)

    wrapped = prof_wrapper.timer_prof_wrapper(original, {"exit_operation": "pass"})

    assert inspect.isasyncgenfunction(wrapped)
    assert wrapped.__name__ == original.__name__
    assert wrapped.__doc__ == original.__doc__


def test_a3_generator_entry_runs_before_the_first_item_and_exit_once_at_the_end(probe):
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.marker_prof_wrapper(_counting_stream, params)

    generator = wrapped(3, 0.0)
    assert probe.events == []
    assert next(generator) == 0
    assert [event[0] for event in probe.events] == ["entry"]
    assert list(generator) == [1, 2]
    assert [event[0] for event in probe.events] == ["entry", "exit"]


@pytest.mark.parametrize(
    "close", [lambda generator: generator.close(), lambda generator: None], ids=["closed", "collected"]
)
def test_a3_sync_generator_exit_runs_once_when_the_consumer_stops_early(probe, close):
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.marker_prof_wrapper(_counting_stream, params)

    generator = wrapped(5, 0.0)
    assert next(generator) == 0
    close(generator)
    del generator

    assert [event[0] for event in probe.events] == ["entry", "exit"]
    assert probe.events[1][4] is None


@pytest.mark.parametrize("close_explicitly", [True, False], ids=["aclose", "finalized by the event loop"])
def test_a3_async_generator_exit_runs_once_when_the_consumer_breaks_early(probe, close_explicitly):
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.marker_prof_wrapper(_delayed_stream, params)

    async def consume_one_item():
        stream = wrapped(5, 0.0)
        async for item in stream:
            assert item == 0
            break
        if close_explicitly:
            await stream.aclose()

    asyncio.run(consume_one_item())

    assert [event[0] for event in probe.events] == ["entry", "exit"]


def test_a3_sync_generator_body_exception_propagates_and_exit_runs_once(probe):
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.marker_prof_wrapper(_failing_stream, params)

    with pytest.raises(_BodyFailure, match="stream body failed"):
        list(wrapped())

    assert [event[0] for event in probe.events] == ["entry", "exit"]


def test_a3_async_generator_body_exception_propagates_and_exit_runs_once(probe):
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.marker_prof_wrapper(_failing_async_stream, params)

    async def consume():
        async for _ in wrapped():
            pass

    with pytest.raises(_BodyFailure, match="stream body failed"):
        asyncio.run(consume())

    assert [event[0] for event in probe.events] == ["entry", "exit"]


def test_a3_generator_return_value_is_the_exit_result(probe):
    def stream_returning_value():
        yield 1
        return "done"

    params = {"exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.marker_prof_wrapper(stream_returning_value, params)

    assert list(wrapped()) == [1]

    assert probe.events == [("exit", None, (), {}, "done")]


def test_a3_generator_keeps_receiving_what_the_consumer_sends(probe):
    def echo_stream():
        value = yield "ready"
        yield f"got {value}"
        return "done"

    wrapped = prof_wrapper.marker_prof_wrapper(echo_stream, {"exit_operation": _record_call("exit")})

    generator = wrapped()
    assert generator.send(None) == "ready"
    assert generator.send("ping") == "got ping"
    with pytest.raises(StopIteration) as stop:
        generator.send(None)

    assert stop.value.value == "done"
    assert probe.events == [("exit", None, (), {}, "done")]


def test_a3_async_generator_keeps_receiving_what_the_consumer_sends():
    async def echo_stream():
        value = yield "ready"
        yield f"got {value}"

    wrapped = prof_wrapper.marker_prof_wrapper(echo_stream, {"exit_operation": "pass"})

    async def converse():
        stream = wrapped()
        received = [await stream.asend(None)]
        received.append(await stream.asend("ping"))
        return received

    assert asyncio.run(converse()) == ["ready", "got ping"]


def test_a3_sync_generator_forwards_throw_into_the_body(probe):
    """A consumer's ``throw()`` reaches the body's ``except`` clauses; the wrapper must not
    replace it with GeneratorExit from its own close()."""

    def guarded_stream():
        probe.values.append("entered")
        try:
            yield 1
            yield 2
        except _BodyFailure:
            probe.values.append("cleaned")
            raise
        finally:
            probe.values.append("closed")

    wrapped = prof_wrapper.marker_prof_wrapper(guarded_stream, {"exit_operation": _record_call("exit")})
    generator = wrapped()
    assert next(generator) == 1
    with pytest.raises(_BodyFailure):
        generator.throw(_BodyFailure("consumer failed"))

    assert probe.values == ["entered", "cleaned", "closed"]
    assert [event[0] for event in probe.events] == ["exit"]


def test_a3_sync_generator_keeps_streaming_after_throw():
    def resilient_stream():
        try:
            yield 1
        except _BodyFailure:
            yield "recovered"
        yield 3

    wrapped = prof_wrapper.marker_prof_wrapper(resilient_stream, {"exit_operation": "pass"})
    generator = wrapped()

    assert next(generator) == 1
    assert generator.throw(_BodyFailure("first")) == "recovered"
    assert next(generator) == 3
    with pytest.raises(StopIteration):
        next(generator)


def test_a3_async_generator_forwards_athrow_into_the_body(probe):
    async def guarded_stream():
        probe.values.append("entered")
        try:
            yield 1
        except _BodyFailure:
            probe.values.append("cleaned")
            raise

    wrapped = prof_wrapper.marker_prof_wrapper(guarded_stream, {"exit_operation": "pass"})

    async def throw_into(stream):
        await stream.asend(None)
        await stream.athrow(_BodyFailure("consumer failed"))

    with pytest.raises(_BodyFailure):
        asyncio.run(throw_into(wrapped()))

    assert probe.values == ["entered", "cleaned"]


def test_a3_async_generator_keeps_streaming_after_athrow():
    async def resilient_stream():
        try:
            yield 1
        except _BodyFailure:
            yield "recovered"
        yield 3

    wrapped = prof_wrapper.marker_prof_wrapper(resilient_stream, {"exit_operation": "pass"})

    async def converse():
        stream = wrapped()
        items = [await stream.asend(None)]
        items.append(await stream.athrow(_BodyFailure("again")))
        items.append(await stream.asend(None))
        return items

    assert asyncio.run(converse()) == [1, "recovered", 3]


def test_a3_async_generator_athrow_lands_where_the_body_is_suspended():
    """Every athrow is raised exactly where the wrapped body is suspended, like PEP 525
    prescribes for a bare generator (the wrapper never substitutes its own state)."""

    async def stubborn_stream():
        try:
            yield 1
        except _BodyFailure:
            yield "recovered-1"
        try:
            yield 2
        except _BodyFailure:
            yield "recovered-2"
        yield 3

    wrapped = prof_wrapper.marker_prof_wrapper(stubborn_stream, {"exit_operation": "pass"})

    async def converse():
        stream = wrapped()
        items = [await stream.asend(None)]
        items.append(await stream.athrow(_BodyFailure("one")))  # the body is at its recovery yield
        items.append(await stream.asend(None))
        items.append(await stream.athrow(_BodyFailure("two")))
        items.append(await stream.asend(None))
        return items

    assert asyncio.run(converse()) == [1, "recovered-1", 2, "recovered-2", 3]


def test_a3_decorated_generator_returning_a_plain_value_is_not_drained(probe):
    """A decorator may turn a generator function into a plain callable; the wrapper must follow."""

    def drain(function):
        @functools.wraps(function)
        def decorated(*args, **kwargs):
            return list(function(*args, **kwargs))

        return decorated

    @drain
    def items():
        yield from range(3)

    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = prof_wrapper.timer_prof_wrapper(items, params)

    assert wrapped() == [0, 1, 2]
    assert [event[0] for event in probe.events] == ["entry", "exit"]
    assert probe.events[1][4] == [0, 1, 2]


def test_a3_operation_errors_never_break_a_generator():
    params = {"entry_operation": "raise RuntimeError('boom')", "exit_operation": "raise RuntimeError('boom')"}
    wrapped = prof_wrapper.marker_prof_wrapper(_counting_stream, params)

    assert list(wrapped(3, 0.0)) == [0, 1, 2]


def test_a3_finally_operation_runs_after_exit_on_success(probe):
    """The finally operation runs on a normal return too, after the exit operation."""
    params = {
        "entry_operation": _record_call("entry"),
        "exit_operation": _record_call("exit"),
        "finally_operation": _record_call("finally"),
    }
    wrapped = prof_wrapper.marker_prof_wrapper(lambda value: value * 2, params)

    assert wrapped(5) == 10
    assert [event[0] for event in probe.events] == ["entry", "exit", "finally"]
    assert probe.events[1][4] == 10  # the exit still sees the result


def test_a3_finally_operation_runs_without_exit_when_the_body_raises(probe):
    """An exception skips the exit operation but never the finally operation: a cleanup that
    only ran after a normal return left guards set and requests remembered."""
    params = {
        "entry_operation": _record_call("entry"),
        "exit_operation": _record_call("exit"),
        "finally_operation": _record_call("finally"),
    }

    def failing():
        raise _BodyFailure("body failed")

    wrapped = prof_wrapper.marker_prof_wrapper(failing, params)

    with pytest.raises(_BodyFailure):
        wrapped()

    assert [event[0] for event in probe.events] == ["entry", "finally"]


def test_a3_coroutine_finally_operation_runs_when_the_body_raises(probe):
    """A cancelled / failing coroutine also runs the finally operation; the exit operation
    (which would see ``result=None``) is skipped."""
    params = {
        "entry_operation": _record_call("entry"),
        "exit_operation": _record_call("exit"),
        "finally_operation": _record_call("finally"),
    }

    async def failing():
        raise _BodyFailure("stream body failed")

    wrapped = prof_wrapper.marker_prof_wrapper(failing, params)

    with pytest.raises(_BodyFailure):
        asyncio.run(wrapped())

    assert [event[0] for event in probe.events] == ["entry", "finally"]


def test_a3_staticmethod_keeps_working_through_class_and_instance(target_module, probe):
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = patcher._wrap_target(
        "rfc_trace_test_target", "Targets", "double", prof_wrapper.timer_prof_wrapper, params
    )

    assert wrapped
    assert isinstance(vars(_Targets)["double"], staticmethod)
    assert _Targets.double(21) == 42
    assert _Targets().double(3) == 6
    assert probe.events == [
        ("entry", None, (21,), {}, None),
        ("exit", None, (21,), {}, 42),
        ("entry", None, (3,), {}, None),
        ("exit", None, (3,), {}, 6),
    ]


def test_a3_classmethod_keeps_binding_its_class(target_module, probe):
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    wrapped = patcher._wrap_target(
        "rfc_trace_test_target", "Targets", "class_name", prof_wrapper.marker_prof_wrapper, params
    )

    assert wrapped
    assert isinstance(vars(_Targets)["class_name"], classmethod)
    assert _Targets.class_name("!") == "_Targets!"
    assert _Targets().class_name() == "_Targets"
    assert probe.events == [
        ("entry", _Targets, ("!",), {}, None),
        ("exit", _Targets, ("!",), {}, "_Targets!"),
        ("entry", _Targets, (), {}, None),
        ("exit", _Targets, (), {}, "_Targets"),
    ]


def test_a3_real_vllm_staticmethod_can_be_traced(monkeypatch, probe):
    monkeypatch.setattr(BaseServing, "_base_request_id", vars(BaseServing)["_base_request_id"])
    raw_request = _http_request({"X-Request-Id": "job-00000007"})
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}

    assert patcher._wrap_target(
        "vllm.entrypoints.serve.engine.serving",
        "BaseServing",
        "_base_request_id",
        prof_wrapper.marker_prof_wrapper,
        params,
    )
    assert isinstance(vars(BaseServing)["_base_request_id"], staticmethod)

    assert BaseServing._base_request_id(raw_request) == "job-00000007"
    assert probe.events == [
        ("entry", None, (raw_request,), {}, None),
        ("exit", None, (raw_request,), {}, "job-00000007"),
    ]


def test_a3_real_vllm_classmethod_can_be_traced(monkeypatch, probe):
    monkeypatch.setattr(Request, "from_engine_core_request", vars(Request)["from_engine_core_request"])
    engine_core_request = _engine_core_request("chatcmpl-job-00000001")
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}

    assert patcher._wrap_target(
        "vllm.v1.request", "Request", "from_engine_core_request", prof_wrapper.marker_prof_wrapper, params
    )
    assert isinstance(vars(Request)["from_engine_core_request"], classmethod)

    request = Request.from_engine_core_request(engine_core_request, None)

    assert request.request_id == "chatcmpl-job-00000001"
    assert probe.events == [
        ("entry", Request, (engine_core_request, None), {}, None),
        ("exit", Request, (engine_core_request, None), {}, request),
    ]


def test_a3_inherited_staticmethod_keeps_working_through_the_subclass(target_module, probe):
    """A subclass that only inherits a ``@staticmethod`` gets its own descriptor: writing the
    bare wrapped function back used to turn instance calls into ``wrapped(self, ...)``."""

    class SubTargets(_Targets):
        pass

    target_module.SubTargets = SubTargets
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    try:
        assert patcher._wrap_target(
            "rfc_trace_test_target", "SubTargets", "double", prof_wrapper.timer_prof_wrapper, params
        )
        assert isinstance(vars(SubTargets)["double"], staticmethod)

        # three call paths: through the subclass, through an instance, through the (unhooked) parent
        assert SubTargets.double(21) == 42
        assert SubTargets().double(3) == 6
        assert _Targets.double(7) == 14
        assert probe.events == [
            ("entry", None, (21,), {}, None),
            ("exit", None, (21,), {}, 42),
            ("entry", None, (3,), {}, None),
            ("exit", None, (3,), {}, 6),
        ]
    finally:
        delattr(SubTargets, "double")  # the parent's own descriptor was never modified
        del target_module.SubTargets


def test_a3_inherited_classmethod_keeps_binding_the_subclass(target_module, probe):
    """An inherited ``@classmethod`` must keep binding the SUBCLASS when it is hooked through
    the subclass (it used to keep the parent class or take the instance as ``cls``)."""

    class SubTargets(_Targets):
        pass

    target_module.SubTargets = SubTargets
    params = {"entry_operation": _record_call("entry"), "exit_operation": _record_call("exit")}
    try:
        assert patcher._wrap_target(
            "rfc_trace_test_target", "SubTargets", "class_name", prof_wrapper.marker_prof_wrapper, params
        )
        assert isinstance(vars(SubTargets)["class_name"], classmethod)

        assert SubTargets.class_name("!") == "SubTargets!"
        assert SubTargets().class_name() == "SubTargets"
        assert probe.events == [
            ("entry", SubTargets, ("!",), {}, None),
            ("exit", SubTargets, ("!",), {}, "SubTargets!"),
            ("entry", SubTargets, (), {}, None),
            ("exit", SubTargets, (), {}, "SubTargets"),
        ]
    finally:
        delattr(SubTargets, "class_name")
        del target_module.SubTargets


# --------------------------------------------------------------------------- A4: 表一 #11 request object


def test_a4_chat_request_object_is_never_modified():
    request = _chat_request()
    attributes_before = dict(request.__dict__)
    fields_before = set(request.model_fields_set)

    trace_id = utils.get_or_set_chat_request_id(request)

    assert trace_id == f"chatcmpl-{attributes_before['request_id']}"
    assert request.__dict__ == attributes_before
    assert request.model_fields_set == fields_before
    assert not hasattr(request, "raw_request_id")
    assert "raw_request_id" not in request.model_dump()


def test_a4_trace_id_follows_the_vllm_request_id_rule():
    request = _chat_request()
    request.request_id = "engine-side-id"
    raw_request = _http_request({"X-Request-Id": "job-00000001"})

    assert utils.get_or_set_chat_request_id(request, raw_request) == "chatcmpl-job-00000001"
    assert (
        utils.get_or_set_chat_request_id(request, raw_request)
        == f"chatcmpl-{BaseServing._base_request_id(raw_request)}"
    )
    assert utils.get_or_set_chat_request_id(request) == "chatcmpl-engine-side-id"
    assert (
        utils.get_or_set_chat_request_id(request)
        == f"chatcmpl-{BaseServing._base_request_id(None, request.request_id)}"
    )
    dict_headers = SimpleNamespace(headers={"X-Request-Id": "job-00000002"})
    assert utils.get_or_set_chat_request_id(_chat_request(), dict_headers) == "chatcmpl-job-00000002"


def test_a4_trace_id_is_generated_locally_when_the_request_has_no_id():
    request = SimpleNamespace()

    first = utils.get_or_set_chat_request_id(request)
    second = utils.get_or_set_chat_request_id(request)

    assert re.fullmatch(r"chatcmpl-[0-9a-f]{32}", first)
    assert re.fullmatch(r"chatcmpl-[0-9a-f]{32}", second)
    assert first != second
    assert vars(request) == {}


# --------------------------------------------------------------------------- A5: 表一 #4 / #7 runtime


def test_a5_request_ids_ending_in_eight_hex_digits_stay_distinct():
    assert utils.normalize_request_id("chatcmpl-job-00000001") == "chatcmpl-job-00000001"
    assert utils.normalize_request_id("chatcmpl-job-00000002") == "chatcmpl-job-00000002"
    assert utils.normalize_request_id("chatcmpl-job-00000001") != utils.normalize_request_id("chatcmpl-job-00000002")
    assert utils.request_id_from_obj(SimpleNamespace(request_id="chatcmpl-job-00000002")) == "chatcmpl-job-00000002"


def test_a5_non_string_request_ids_still_go_through_their_attributes():
    assert utils.normalize_request_id(SimpleNamespace(req_id="job-00000002")) == "job-00000002"
    assert utils.normalize_request_id(SimpleNamespace(), "fallback") == "fallback"
    assert utils.request_id_from_obj({"unrelated": 1}, "fallback") == "fallback"


def test_a5_action_lines_keep_request_ids_untouched(trace_dir):
    utils.log_action("first action", "chatcmpl-job-00000001")
    utils.log_action("second action", SimpleNamespace(request_id="chatcmpl-job-00000002"))
    _close_writers()

    request_ids = re.findall(r"RequestID:([^;]+);", _read_process_log(trace_dir))

    assert request_ids == ["chatcmpl-job-00000001", "chatcmpl-job-00000002"]


@pytest.mark.parametrize(
    "raw_role, expected",
    [
        (None, "unknown"),
        ("", "unknown"),
        ("   ", "unknown"),
        ("___", "unknown"),
        ("prefill", "prefill"),
        ("prefill_", "prefill"),
        ("  decode", "decode"),
        ("P_D_prefill", "P-D-prefill"),
    ],
)
def test_a5_get_role_reads_the_environment_at_call_time(monkeypatch, raw_role, expected):
    if raw_role is None:
        monkeypatch.delenv("ROLE", raising=False)
    else:
        monkeypatch.setenv("ROLE", raw_role)

    assert utils.get_role() == expected


def test_a5_role_never_contains_the_separator_of_the_log_line(monkeypatch):
    monkeypatch.setenv("ROLE", "P_D_prefill")

    assert utils.get_role() == "P-D-prefill"
    monkeypatch.setenv("ROLE", "prefill_")
    assert utils.get_role() == "prefill"


def test_a5_action_line_role_can_be_split_on_its_last_underscore(trace_dir, monkeypatch):
    monkeypatch.setenv("ROLE", "prefill_")
    utils.log_action("first action", "chatcmpl-job-00000001")
    _close_writers()

    (line,) = _read_process_log(trace_dir).splitlines()
    match = re.fullmatch(ACTION_LINE, line)

    assert match is not None, line
    assert match.group("role").rsplit("_", 1) == ["prefill", "10.0.0.1"]


# --------------------------------------------------------------------------- A6: API stability


@pytest.mark.parametrize(
    "name, parameters",
    [
        (
            "log_action",
            [
                ("action", inspect.Parameter.empty),
                ("request_id", inspect.Parameter.empty),
                ("role", None),
                ("timestamp", None),
            ],
        ),
        ("log_raw", [("message", inspect.Parameter.empty)]),
        (
            "safe_print",
            [
                ("directory", inspect.Parameter.empty),
                ("message", inspect.Parameter.empty),
                ("timestamp", None),
            ],
        ),
        ("get_ip", []),
        ("get_role", []),
        ("request_id_from_obj", [("obj", inspect.Parameter.empty), ("default", "unknown")]),
        ("normalize_request_id", [("request_id", inspect.Parameter.empty), ("default", "unknown")]),
        ("get_or_set_chat_request_id", [("request", inspect.Parameter.empty), ("raw_request", None)]),
    ],
)
def test_a6_utils_keeps_its_public_api(name, parameters):
    function = getattr(utils, name)

    assert callable(function)
    assert [(p.name, p.default) for p in inspect.signature(function).parameters.values()] == parameters
    assert isinstance(utils.ip_str, str)
    assert isinstance(utils.trace_output_directory, str)


def test_a6_trace_package_keeps_its_exports(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    assert vllm_ascend.trace.apply_trace_patches is patcher.apply_trace_patches
    assert vllm_ascend.trace.trace_enabled is patcher.trace_enabled
    assert {"apply_trace_patches", "trace_enabled"} <= set(vllm_ascend.trace.__all__)
    assert set(patcher._WRAPPERS) == {"marker", "timer"}
    assert patcher.trace_enabled() is False


def _apply_test_namelist(monkeypatch, tmp_path, targets):
    """Run ``apply_trace_patches`` with only the given targets (the shipped namelist is hidden)."""
    monkeypatch.setattr(patcher, "_DEFAULT_NAMELIST", tmp_path / "not-shipped.yml")
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    monkeypatch.setenv("PROFILING_NAMELIST", str(_write_namelist(tmp_path, targets)))
    patcher.apply_trace_patches("platform")


def test_a6_custom_namelist_target_is_wrapped(target_module, monkeypatch, tmp_path, probe):
    target = {
        "module": "rfc_trace_test_target:Targets",
        "trace_scope": "platform",
        "function_name": "remainder",
        "entry_operation": _record_args(),
    }
    _apply_test_namelist(monkeypatch, tmp_path, [target])

    instance = _Targets()

    assert instance.remainder(7, 4) == 3
    assert probe.events == [(instance, (7, 4), {})]


def test_a6_already_wrapped_target_is_skipped(target_module):
    params = {"entry_operation": "pass"}
    arguments = ("rfc_trace_test_target", "Targets", "remainder", prof_wrapper.marker_prof_wrapper, params)

    assert patcher._wrap_target(*arguments) is True
    first_wrapper = vars(_Targets)["remainder"]
    assert patcher._wrap_target(*arguments) is False
    assert vars(_Targets)["remainder"] is first_wrapper


@pytest.mark.parametrize(
    "module",
    ["rfc_trace_missing_module", "rfc_trace_test_target:MissingClass", "rfc_trace_test_target:Targets"],
)
def test_a6_missing_targets_are_skipped_with_a_warning(target_module, monkeypatch, tmp_path, caplog, module):
    target = {"module": module, "trace_scope": "platform", "function_name": "missing_function"}
    _apply_test_namelist(monkeypatch, tmp_path, [target])

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Skipping trace target" in warnings[0]
    assert "platform" in patcher._APPLIED_SCOPES


@pytest.mark.parametrize(
    "content", [b"- not\n- a mapping\n", b"\xff\xfe: not utf-8", None], ids=["list", "encoding", "directory"]
)
def test_a6_unusable_namelist_does_not_break_the_caller(monkeypatch, tmp_path, caplog, content):
    namelist = tmp_path / "namelist.yml"
    if content is None:
        namelist.mkdir()
    else:
        namelist.write_bytes(content)
    monkeypatch.setattr(patcher, "_DEFAULT_NAMELIST", tmp_path / "not-shipped.yml")
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    monkeypatch.setenv("PROFILING_NAMELIST", str(namelist))

    patcher.apply_trace_patches("platform")

    assert "platform" in patcher._APPLIED_SCOPES
    assert len([record for record in caplog.records if record.levelno >= logging.WARNING]) == 1
