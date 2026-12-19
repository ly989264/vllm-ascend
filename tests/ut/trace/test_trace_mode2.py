# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""The on-demand trace (Mode 2): typed hooks, queued writer and parser-compatible output.

``tools/trace/parse_logs.py`` imports pandas and openpyxl, which the CPU test
bed does not have; empty stand-ins for those two packages let the parser's
line-classification functions run unchanged.
"""

import asyncio
import importlib.util
import logging
import sys
import threading
import types
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re

import vllm_ascend.trace as trace
import vllm_ascend.trace.patcher as patcher
import vllm_ascend.trace.utils as trace_utils
from vllm_ascend.trace import hooks
from vllm_ascend.trace.patcher import _WRAPPED_ATTR, apply_trace_patches
from vllm_ascend.trace.prof_wrapper import typed_prof_wrapper
from vllm_ascend.trace.utils import TraceWriter, normalize_request_id

REPO_ROOT = Path(__file__).resolve().parents[3]
PARSER = REPO_ROOT / "tools" / "trace" / "parse_logs.py"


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
        r"RequestID:chatcmpl-req; Role:unknown_role_.+",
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


def test_step_stage_line_is_written_only_while_tracing(trace_dir, monkeypatch):
    values = [120, 5000, None, 300, 800]

    trace.record_step_stages(values, "42-1234.5")
    assert _lines(trace_dir) == []

    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    trace.record_step_stages(values, "42-1234.5")
    trace.record_step_stages(None, "42-1234.5")

    line = _lines(trace_dir)[0]
    assert line.endswith("profile_stages: unknown_role_" + trace_utils.ip_str + "|42-1234.5|120|5000|-|300|800")


def test_trace_output_parses_with_tools_trace_and_ignores_stage_lines(trace_dir, monkeypatch):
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
    assert request_role["chatcmpl-abc"] == {"prefill": trace_utils.ip_str}
    assert len(engine_steps) == 1 and engine_steps[0].count("|") == 17
    assert decode_steps == []


def test_writer_stops_after_a_write_error_and_drops_no_caller(trace_dir, monkeypatch, caplog):
    def failing_write(self, item):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(TraceWriter, "_write", failing_write)
    with caplog.at_level(logging.WARNING, logger="vllm_ascend.trace.utils"):
        trace.log_action("Start pull kv", "req-1")
        trace.log_action("Start pull kv", "req-2")
        trace.flush_trace()

    writer = trace_utils._writer
    assert writer.stopped is not None and "No space left" in writer.stopped
    warnings = [record for record in caplog.records if "Trace output stopped" in record.getMessage()]
    assert len(warnings) == 1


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
    assert normalize_request_id("abc-0123abcd") == "abc"
    assert normalize_request_id("abc-XYZ") == "abc-XYZ"
    assert normalize_request_id(SimpleNamespace(req_id="r-0123abcd")) == "r"


class _Model:
    def forward(self, tokens, hidden=None):
        return f"{tokens}:{hidden}"

    async def forward_async(self, tokens, hidden=None):
        return f"{tokens}:{hidden}"


def test_typed_wrapper_binds_arguments_by_name_and_isolates_hook_errors(caplog):
    seen = []

    def on_enter(self, arguments):
        seen.append(("enter", arguments["tokens"], arguments.get("hidden")))

    def on_exit(self, arguments, result):
        seen.append(("exit", result))
        raise ValueError("hook failed")

    wrapped = typed_prof_wrapper(_Model.forward, on_enter, on_exit)
    model = _Model()
    with caplog.at_level(logging.WARNING):
        assert wrapped(model, 3, hidden=7) == "3:7"
        assert wrapped(model, 3, hidden=8) == "3:8"
        assert wrapped(model, 2) == "2:None"

    assert seen[:3] == [("enter", 3, 7), ("exit", "3:7"), ("enter", 3, 8)]
    warnings = [record for record in caplog.records if "Trace hook on_exit failed" in record.getMessage()]
    assert len(warnings) == 1


def test_typed_wrapper_awaits_coroutine_functions():
    seen = []

    def on_exit(self, arguments, result):
        seen.append(result)

    wrapped = typed_prof_wrapper(_Model.forward_async, None, on_exit)

    assert asyncio.run(wrapped(_Model(), tokens=5)) == "5:None"
    assert seen == ["5:None"]


def _owner(target):
    module = importlib.import_module(target.module)
    return getattr(module, target.class_name) if target.class_name else module


@pytest.mark.parametrize("scope", ["platform", "worker"])
def test_apply_trace_patches_mounts_each_scope_once_and_restores(monkeypatch, scope):
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    targets = [target for target in hooks.TARGETS_BY_SCOPE[scope] if not target.optional]
    # The function each owner had, and whether it was defined on the owner itself,
    # so the restore leaves an inherited method inherited.
    originals = {
        target: (getattr(_owner(target), target.function), target.function in vars(_owner(target)))
        for target in targets
    }

    try:
        apply_trace_patches(scope)
        apply_trace_patches(scope)
        for target in targets:
            wrapped = getattr(_owner(target), target.function)
            assert getattr(wrapped, _WRAPPED_ATTR, False) is True
            assert wrapped.__wrapped__ is originals[target][0]
    finally:
        for target, (original, owned) in originals.items():
            if owned:
                setattr(_owner(target), target.function, original)
            else:
                delattr(_owner(target), target.function)


def test_trace_off_mounts_nothing(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_TRACE", raising=False)
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    from vllm.v1.core.sched.scheduler import Scheduler

    apply_trace_patches("platform")

    assert not getattr(Scheduler.schedule, _WRAPPED_ATTR, False)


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
    assert output.engine_core_str == f"{hooks.os.getpid()}-{scheduler.execute_model_start_time}"
    assert output.start_free_block_num == 9
    assert output.engine_step_start_time == scheduler._trace_step_start


def test_trace_package_has_no_exec_and_no_synchronous_file_logging():
    sources = " ".join(file.read_text() for file in (REPO_ROOT / "vllm_ascend" / "trace").glob("*.py"))

    assert "exec(" not in sources
    assert "FileHandler" not in sources
    assert "tracelogger_namelist" not in sources
    assert not (REPO_ROOT / "vllm_ascend" / "trace" / "tracelogger_namelist.yml").exists()
