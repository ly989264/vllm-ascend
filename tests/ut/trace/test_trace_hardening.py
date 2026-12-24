# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Hardening of the on-demand trace (Mode 2) after the adversarial review of issue #42 (batch F1).

Every test here failed on ``build/servingbench-diag`` @ f3473b508d and passes with the fixes of that batch:

* the arguments of a wrapped call are named from the positional parameters of the wrapped function only:
  the positional arguments beyond them (``*args``) no longer land on a keyword-only parameter;
* a target that is a static method or a module-level function is wrapped without a forced ``self``, so a
  call with keyword arguments reaches it;
* ``TraceWriter``: a process forked from the one that made the writer writes a file of its own; the files
  are flushed every ``_WRITE_BATCH_LINES`` lines; ``flush`` returns at once when the writer stopped or the
  queue is full; ``close`` and the writer close the files once and leave none behind;
* the ``profile:`` line reads the free block count once, so its end count and its difference agree;
* a ``Scheduler`` target is wrapped on the upstream base class the name's ``__mro__`` leads to, not on the
  subclass ``patch_balance_schedule`` left in the module (``AsyncScheduler`` inherited nothing).

Guards the second rework of the same review:

* ``flush_trace`` calls the writer it checked: a writer dropped from the module between the check and
  the call no longer turns the flush into an error of ``None``.
"""

import asyncio
import builtins
import contextlib
import importlib
import inspect
import os
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import vllm_ascend.trace as trace
import vllm_ascend.trace.patcher as patcher
import vllm_ascend.trace.utils as trace_utils
from vllm_ascend.trace import hooks
from vllm_ascend.trace.hooks import TraceTarget
from vllm_ascend.trace.patcher import _WRAPPED_ATTR, _wrap_target, wrap_call, wrap_generator
from vllm_ascend.trace.utils import TraceWriter

_CLOSE_TIMEOUT_S = trace_utils._CLOSE_TIMEOUT_S
_WRITE_BATCH_LINES = trace_utils._WRITE_BATCH_LINES


@pytest.fixture
def trace_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(trace_utils, "trace_output_directory", str(tmp_path))
    monkeypatch.setattr(trace_utils, "_writer", None)
    yield tmp_path
    trace.flush_trace()
    if trace_utils._writer is not None:
        trace_utils._writer.close()
        monkeypatch.setattr(trace_utils, "_writer", None)


def _wait_until(condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.01)


# ---- the arguments of a wrapped call -------------------------------------------------------------------------


def test_positional_arguments_beyond_the_parameters_do_not_land_on_a_keyword_only_parameter():
    """The wrap names a call's positional arguments after the parameters of the wrapped function. ``*more``
    was one of them, so the positional arguments beyond it were named after the keyword-only parameters
    that follow it: a hook read a positional value under a keyword-only name."""
    seen = []

    def forward(self, tokens, *more, hidden=None):
        return tokens

    wrapped = wrap_call(forward, lambda self_, arguments: seen.append(arguments), None, "forward")

    assert wrapped(None, 3, 4, 5) == 3  # 4 and 5 belong to ``more``
    assert seen == [{"self": None, "tokens": 3}]
    assert wrapped(None, 3, 4, hidden=9) == 3
    assert seen[-1] == {"self": None, "tokens": 3, "hidden": 9}


def test_positional_only_and_positional_or_keyword_parameters_are_named():
    seen = []

    def forward(value, /, tokens, hidden=None):
        return tokens

    wrapped = wrap_call(forward, lambda self_, arguments: seen.append(arguments), None, "forward", instance_first=False)

    assert wrapped(7, 8) == 8
    assert wrapped(7, tokens=8, hidden=5) == 8
    assert seen == [{"value": 7, "tokens": 8}, {"value": 7, "tokens": 8, "hidden": 5}]


def test_a_target_without_an_instance_is_wrapped_without_a_forced_self():
    """A static method (or a module-level function) has no instance. The wrapper took the first positional
    argument as ``self`` and required it: a call with keyword arguments only did not reach the function."""
    seen = []

    def on_exit(self, arguments, result):
        seen.append((self, arguments, result))

    class _Decoder:
        @staticmethod
        def decode(data, *, kind=None):
            return (data, kind)

    wrapped = wrap_call(_Decoder.__dict__["decode"].__func__, None, on_exit, "Decoder.decode", instance_first=False)

    assert wrapped(b"x", kind=int) == (b"x", int)
    assert seen == [(None, {"data": b"x", "kind": int}, (b"x", int))]


def test_a_coroutine_target_without_an_instance_awaits_and_passes_keyword_arguments():
    seen = []

    async def fetch(value, *, flag=False):
        return (value, flag)

    wrapped = wrap_call(
        fetch, None, lambda self_, arguments, result: seen.append(result), "fetch", instance_first=False
    )

    assert asyncio.run(wrapped(value=1, flag=True)) == (1, True)
    assert seen == [(1, True)]


class _StaticStream:
    @staticmethod
    async def stream(request_id, model_name="model"):
        yield request_id
        yield model_name


def test_an_async_generator_target_without_an_instance_binds_by_name():
    seen = []
    wrapped = wrap_generator(
        _StaticStream.__dict__["stream"].__func__,
        lambda self_, arguments, position, item: seen.append((self_, arguments.get("request_id"), item)),
        "StaticStream.stream",
        instance_first=False,
    )

    async def consume():
        return [item async for item in wrapped(request_id="r-1")]

    assert asyncio.run(consume()) == ["r-1", "model"]
    assert seen == [(None, "r-1", "r-1"), (None, "r-1", "model")]


# ---- mounting a static method or a module function -----------------------------------------------------------

_THIS_MODULE = __name__


def _module_function(value, *, flag=False):
    return (value, flag)


class _Decoder:
    @staticmethod
    def decode(data, *, kind=None):
        return (data, kind)


def test_a_module_level_target_is_mounted_and_keeps_its_keyword_arguments():
    seen = []

    def on_exit(self, arguments, result):
        seen.append((self, arguments))

    target = TraceTarget(_THIS_MODULE, "_module_function", "", on_exit=on_exit)
    original = _module_function
    try:
        assert _wrap_target(target) is True
        module = sys.modules[_THIS_MODULE]
        assert getattr(module._module_function, _WRAPPED_ATTR, False) is True
        assert module._module_function(1) == (1, False)
        assert module._module_function(value=2, flag=True) == (2, True)
    finally:
        sys.modules[_THIS_MODULE]._module_function = original

    # Only what the call passed is named: the default of ``flag`` is not an argument of the first call.
    assert seen == [(None, {"value": 1}), (None, {"value": 2, "flag": True})]


def test_a_static_method_target_is_mounted_as_a_static_method_and_keeps_its_keyword_arguments():
    seen = []

    def on_exit(self, arguments, result):
        seen.append((self, arguments))

    target = TraceTarget(_THIS_MODULE, "decode", "_Decoder", on_exit=on_exit)
    original = _Decoder.__dict__["decode"]
    try:
        assert _wrap_target(target) is True
        assert isinstance(inspect.getattr_static(_Decoder, "decode"), staticmethod)  # still a static method
        assert _Decoder.decode(b"x", kind=int) == (b"x", int)
        assert _Decoder().decode(b"y") == (b"y", None)
    finally:
        _Decoder.decode = original

    assert seen == [(None, {"data": b"x", "kind": int}), (None, {"data": b"y"})]


# ---- a class method target ------------------------------------------------------------------------------------


class _Encoder:
    @classmethod
    def encode(cls, data, *, kind=None):
        return (cls, data, kind)


def test_a_class_method_target_is_mounted_as_a_class_method_and_calls_with_its_class():
    """A class method stays one after the wrap: the wrapped function was set on the class as a plain
    attribute, so an instance call passed the instance to a method that takes the class (a
    ``TypeError``), and a call through a subclass bound the class the wrap captured instead of the one
    the call ran with."""
    seen = []

    def on_exit(self, arguments, result):
        seen.append((self, arguments, result))

    target = TraceTarget(_THIS_MODULE, "encode", "_Encoder", on_exit=on_exit)
    original = _Encoder.__dict__["encode"]
    try:
        assert _wrap_target(target) is True
        assert isinstance(inspect.getattr_static(_Encoder, "encode"), classmethod)  # still a class method
        assert _Encoder.encode(b"x", kind=int) == (_Encoder, b"x", int)  # the class call
        assert _Encoder().encode(b"y") == (_Encoder, b"y", None)  # the instance call
    finally:
        _Encoder.encode = original

    assert seen == [
        (_Encoder, {"cls": _Encoder, "data": b"x", "kind": int}, (_Encoder, b"x", int)),
        (_Encoder, {"cls": _Encoder, "data": b"y"}, (_Encoder, b"y", None)),
    ]


def test_a_class_method_target_calls_a_subclass_with_the_subclass():
    """The class of a call through a subclass is the subclass: the wrap must not capture the class it
    found at the mount and hand that one to the function."""
    seen = []

    def on_exit(self, arguments, result):
        seen.append((self, arguments, result))

    class _Sub(_Encoder):
        pass

    target = TraceTarget(_THIS_MODULE, "encode", "_Encoder", on_exit=on_exit)
    original = _Encoder.__dict__["encode"]
    try:
        assert _wrap_target(target) is True
        assert _Sub.encode(b"z") == (_Sub, b"z", None)
        assert _Sub().encode(b"w", kind=float) == (_Sub, b"w", float)
    finally:
        _Encoder.encode = original

    assert seen == [
        (_Sub, {"cls": _Sub, "data": b"z"}, (_Sub, b"z", None)),
        (_Sub, {"cls": _Sub, "data": b"w", "kind": float}, (_Sub, b"w", float)),
    ]


def test_a_class_method_target_that_was_wrapped_once_is_not_wrapped_again():
    target = TraceTarget(_THIS_MODULE, "encode", "_Encoder", on_enter=lambda self, arguments: None)
    original = _Encoder.__dict__["encode"]
    try:
        assert _wrap_target(target) is True
        mounted = inspect.getattr_static(_Encoder, "encode")
        assert _wrap_target(target) is True  # the mark on the function under the class method

        assert inspect.getattr_static(_Encoder, "encode") is mounted  # nothing was wrapped around it again
    finally:
        _Encoder.encode = original


# ---- the Scheduler target lands on the upstream base class ---------------------------------------------------


def test_a_scheduler_target_is_wrapped_on_the_class_the_name_stands_for_through_the_mro():
    """``patch_balance_schedule`` runs before the trace and rebinds ``vllm.v1.core.sched.scheduler.Scheduler``
    to its own subclass. The wrap went onto that subclass, and every other scheduler that inherits the
    method from the upstream base (``AsyncScheduler``) was not traced."""
    module = types.ModuleType("rebound_scheduler_module_for_the_trace_test")

    class Scheduler:
        def schedule(self):
            return "base"

    class AsyncScheduler(Scheduler):
        pass

    class BalanceScheduler(Scheduler):
        def schedule(self):
            return "balance"

    Scheduler.__module__ = module.__name__
    AsyncScheduler.__module__ = "another_module"
    BalanceScheduler.__module__ = "another_module"
    module.Scheduler = BalanceScheduler  # what the patch leaves in the module
    sys.modules[module.__name__] = module
    target = TraceTarget(module.__name__, "schedule", "Scheduler", on_enter=lambda self, arguments: None)
    balance_schedule = BalanceScheduler.schedule
    try:
        assert _wrap_target(target) is True
        assert getattr(Scheduler.schedule, _WRAPPED_ATTR, False) is True
        assert "schedule" not in vars(AsyncScheduler)
        # The subclass with a schedule() of its own keeps it; the others inherit the wrapped one.
        assert BalanceScheduler.schedule is balance_schedule
        assert getattr(BalanceScheduler.schedule, _WRAPPED_ATTR, False) is False
        assert getattr(AsyncScheduler.schedule, _WRAPPED_ATTR, False) is True
    finally:
        del sys.modules[module.__name__]


@contextlib.contextmanager
def _platform_scope_mounted(monkeypatch):
    """Mount the platform scope on the classes of this vLLM build and unmount it again afterwards."""
    monkeypatch.setenv("VLLM_ASCEND_TRACE", "1")
    monkeypatch.setattr(patcher, "_APPLIED_SCOPES", set())
    originals = {}
    resolve = getattr(patcher, "_resolve_owner", None) or (
        lambda target: getattr(importlib.import_module(target.module), target.class_name)
    )
    for target in hooks.PLATFORM_TARGETS:
        try:
            owner = resolve(target)
        except (ImportError, AttributeError):
            continue
        originals[owner, target.function] = vars(owner).get(target.function)
    try:
        patcher.apply_trace_patches("platform")
        yield
    finally:
        for (owner, function), original in originals.items():
            if original is None:
                if function in vars(owner):
                    delattr(owner, function)
            else:
                setattr(owner, function, original)


def test_async_scheduler_inherits_the_wrapped_schedule_of_the_upstream_scheduler(monkeypatch):
    """The same through the real mount: ``AsyncScheduler`` is traced like the scheduler the name points to."""
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler as BoundScheduler

    upstream = next(cls for cls in BoundScheduler.__mro__ if cls.__module__ == "vllm.v1.core.sched.scheduler")
    with _platform_scope_mounted(monkeypatch):
        for function in ("schedule", "update_from_output", "add_request"):
            assert getattr(getattr(upstream, function), _WRAPPED_ATTR, False) is True
            assert getattr(getattr(AsyncScheduler, function), _WRAPPED_ATTR, False) is True
    assert not getattr(upstream.schedule, _WRAPPED_ATTR, False)


# ---- TraceWriter ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_process_writes_a_file_of_its_own_with_a_writer_of_its_own(trace_dir):
    """A process forked from the API server or the engine core inherits the writer object, not its thread:
    its lines went into a queue nobody read, and no file carried the child's pid."""
    parent = trace_utils._get_writer()
    trace.log_action("PD api server get request", "chatcmpl-parent")
    pid = os.fork()
    if pid == 0:  # the child
        try:
            trace.log_action("PD api server get request", "chatcmpl-child")
            trace.flush_trace()
            os._exit(0 if trace_utils._writer is not parent else 3)
        except BaseException:
            os._exit(1)
    _, status = os.waitpid(pid, 0)

    assert os.waitstatus_to_exitcode(status) == 0
    trace.flush_trace()
    files = {path.name: path.read_text() for path in trace_dir.glob("log_pid_*.log")}
    child_files = [text for name, text in files.items() if f"log_pid_{pid}_" in name]
    assert len(child_files) == 1
    assert [line for line in child_files[0].splitlines() if "RequestID:chatcmpl-child;" in line]
    assert all("chatcmpl-child" not in text for name, text in files.items() if f"log_pid_{pid}_" not in name)
    assert all(
        "RequestID:chatcmpl-parent;" in text for name, text in files.items() if f"log_pid_{os.getpid()}_" in name
    )


def test_flush_returns_at_once_when_the_writer_stopped(trace_dir, monkeypatch):
    def failing_write(self, item):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(TraceWriter, "_write", failing_write)
    writer = trace_utils._get_writer()
    trace.log_action("Start pull kv", "req-1")
    _wait_until(lambda: writer.stopped is not None)

    started = time.monotonic()
    trace.flush_trace()
    elapsed = time.monotonic() - started

    assert elapsed < _CLOSE_TIMEOUT_S / 2


def test_flush_returns_at_once_when_the_queue_is_full(trace_dir, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(TraceWriter, "_write", lambda self, item: gate.wait(timeout=10))
    writer = trace_utils._get_writer()
    try:
        for index in range(writer._queue.maxsize + 10):
            trace.log_raw(f"profile: line {index}")
        assert writer.dropped_lines > 0  # the queue is full

        started = time.monotonic()
        writer.flush()
        elapsed = time.monotonic() - started
    finally:
        gate.set()

    assert elapsed < _CLOSE_TIMEOUT_S / 2


class _FileOnHold:
    """A trace file that stops the writer on one write, until the test lets it go on."""

    def __init__(self, stop_at_write):
        self.writes = 0
        self.flushes = 0
        self.closed = False
        self.stop_at_write = stop_at_write
        self.on_hold = threading.Event()
        self.release = threading.Event()

    def write(self, text):
        self.writes += 1
        if self.writes == self.stop_at_write:
            self.on_hold.set()
            assert self.release.wait(timeout=30)

    def flush(self):
        self.flushes += 1

    def close(self):
        self.closed = True


def test_the_writer_flushes_the_files_every_write_batch_lines(trace_dir, monkeypatch):
    """A long burst of lines is flushed to the files every ``_WRITE_BATCH_LINES`` lines, not only once the
    queue ran dry (which under a sustained load it never does)."""
    file = _FileOnHold(stop_at_write=_WRITE_BATCH_LINES + 1)
    real_open = open

    def open_trace_file(path, *args, **kwargs):
        return file if str(path).startswith(str(trace_dir)) else real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_trace_file)
    # The writer of the constructor stays idle: the test starts the loop once the queue holds the whole burst.
    with patch.object(TraceWriter, "_run", lambda self: None):
        writer = TraceWriter(str(trace_dir))
    monkeypatch.setattr(trace_utils, "_writer", writer)
    for index in range(_WRITE_BATCH_LINES + 3):
        writer._queue.put((threading.get_ident(), f"profile: line {index}"))
    writer._queue.put(None)
    runner = threading.Thread(target=TraceWriter._run, args=(writer,))
    runner.start()
    try:
        assert file.on_hold.wait(timeout=30)
        assert file.flushes >= 1, "the files were not flushed before the burst was complete"
    finally:
        file.release.set()
        runner.join(timeout=30)

    assert file.writes == _WRITE_BATCH_LINES + 3
    assert file.flushes >= 2


def test_close_closes_the_files_leaves_none_behind_and_takes_no_later_line(trace_dir):
    writer = trace_utils._get_writer()
    trace.log_action("Start pull kv", "req-1")
    trace.flush_trace()
    files = dict(writer._files)
    assert files

    writer.close()

    assert all(file.closed for file in files.values())
    assert writer._files == {}
    assert not writer._thread.is_alive()
    writer.write("a line written after the close")
    assert writer._queue.empty()
    assert len(list(trace_dir.glob("log_pid_*.log"))) == len(files)


def test_the_writer_closes_the_files_when_it_stops_on_its_own(trace_dir, monkeypatch):
    """The writer that stops on the close marker closes the files itself; ``close`` finds none left."""
    closed = []
    original_close = TraceWriter._close_files

    def closing(self):
        closed.append(dict(self._files))
        original_close(self)

    real_run = TraceWriter._run
    # The writer of the constructor stays idle; the test runs the loop by hand.
    with patch.object(TraceWriter, "_run", lambda self: None), patch.object(TraceWriter, "_close_files", closing):
        writer = TraceWriter(str(trace_dir))
        monkeypatch.setattr(trace_utils, "_writer", writer)
        trace.log_action("Start pull kv", "req-2")
        writer._queue.put(None)

        real_run(writer)  # the loop returns on the stop marker

        assert len(closed) == 1 and all(file.closed for file in closed[0].values())
        assert writer._files == {}
        writer.close()  # nothing is left to close, and nothing waits
        assert all(file.closed for files in closed for file in files.values())


# ---- the writer of another process (the rework of issue #42) --------------------------------------------------


def test_the_writer_of_another_process_neither_writes_nor_flushes(trace_dir):
    """A process forked from the one that made the writer inherits the object, not the thread: its lines
    went into a queue nobody in that process reads. ``write`` and ``flush`` of such an object must return
    without touching the queue (a forked process makes a writer of its own when it records)."""
    with patch.object(TraceWriter, "_run", lambda self: None):
        writer = TraceWriter(str(trace_dir))
    writer._pid = os.getpid() - 1  # the forked child: the writer belongs to the parent

    writer.write("a line of the forked process")
    writer.flush()

    assert writer._queue.empty()
    assert writer.dropped_lines == 0


def test_flush_trace_makes_no_writer_of_a_process_that_was_forked(trace_dir, monkeypatch):
    """``flush_trace`` of a forked process must not make a writer of its own (with a thread of that
    process) just to flush an empty queue: the records of the child make the writer when they are
    written."""
    with patch.object(TraceWriter, "_run", lambda self: None):
        writer = TraceWriter(str(trace_dir))
    monkeypatch.setattr(trace_utils, "_writer", writer)
    writer._pid = os.getpid() - 1  # the forked child: the writer belongs to the parent

    trace.flush_trace()

    assert trace_utils._writer is writer  # nothing was made for the flush


def test_flush_trace_calls_the_writer_it_checked(trace_dir, monkeypatch):
    """``flush_trace`` read the writer it had checked once more for the call: a writer dropped from the
    module between the two reads (the fork detection of ``_get_writer`` drops one not of this process)
    turned the call into an ``AttributeError`` of ``None``. The writer of the check is the writer of the
    call."""
    flushed = []

    class _Vanishing:
        @property
        def in_this_process(self):
            monkeypatch.setattr(trace_utils, "_writer", None)  # dropped between the check and the call
            return True

        def flush(self):
            flushed.append(True)

    monkeypatch.setattr(trace_utils, "_writer", _Vanishing())

    trace.flush_trace()

    assert flushed == [True]


def test_a_flush_that_misses_the_writer_of_a_close_does_not_wait_the_whole_timeout(trace_dir, monkeypatch):
    """A close that finished between the check and the marker of a concurrent flush leaves nobody to
    set that marker: the flush waited the whole close timeout on it. The flush sees the finished close
    after queueing the marker and returns then."""
    writer = trace_utils._get_writer()
    real_put = writer._queue.put

    def put_after_the_close(item, *args, **kwargs):
        if isinstance(item, threading.Event):
            # The close of another thread finished between the flush's check and this put: the writer
            # has stopped and the files are closed by then.
            writer.close()
        return real_put(item, *args, **kwargs)

    monkeypatch.setattr(writer._queue, "put", put_after_the_close)

    started = time.monotonic()
    writer.flush()
    elapsed = time.monotonic() - started

    assert elapsed < _CLOSE_TIMEOUT_S / 2


# ---- the profile line ----------------------------------------------------------------------------------------


def test_the_profile_line_reads_the_free_block_count_once(monkeypatch):
    """The end count and the difference of the ``profile:`` line came from two readings: blocks freed in
    between made the difference disagree with the two counts printed next to it."""
    monkeypatch.setenv("ROLE", "prefill")
    lines = []
    monkeypatch.setattr(hooks, "log_raw", lines.append)
    monkeypatch.setattr(hooks, "now", lambda: 100.0)
    readings = iter([10, 9, 8])
    scheduler = SimpleNamespace(
        waiting=[],
        kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: next(readings))),
    )
    output = SimpleNamespace(
        total_num_scheduled_tokens=1,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"r": 1},
        start_free_block_num=10,  # what on_schedule_exit takes from the scheduler's first reading
    )

    hooks.on_schedule_enter(scheduler, {})
    hooks.on_update_from_output_exit(scheduler, {"scheduler_output": output}, {})

    fields = lines[-1].split("|")
    # profile: role|step start|step finish|ms|running|tokens|waiting|req ids|batch tokens|execute start|execute end|
    #          execute ms|kv usage|kv blocks|start free|end free|freed in the step|step key
    assert int(fields[14]) == 10 and int(fields[15]) == 9
    assert int(fields[16]) == 10 - 9


# ---- audit fixes: MTP step key, RecomputeScheduler dedup, BalanceScheduler, sanitization, O_NOFOLLOW, FD cap -


def test_profile_mtpmodel_inherits_step_key_from_execute_model(monkeypatch):
    """[P0-4] InputBatch passed to speculator.propose() has no engine_core_str; on_propose_exit must
    read the active step key stashed by on_execute_model_enter."""
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(hooks, "ip_str", lambda: "10.0.0.1")
    lines = []
    monkeypatch.setattr(hooks, "log_raw", lines.append)
    clock = iter([10.0, 10.2, 10.3, 10.4])
    monkeypatch.setattr(hooks, "now", lambda: next(clock))

    runner = SimpleNamespace()
    speculator = SimpleNamespace()
    sched_output = SimpleNamespace(engine_core_str="42-10.0", total_num_scheduled_tokens=4)
    input_batch = SimpleNamespace(num_tokens=4, req_ids=["r1"])  # no engine_core_str

    hooks.on_execute_model_enter(runner, {"scheduler_output": sched_output})
    hooks.on_execute_model_exit(runner, {"scheduler_output": sched_output}, None)
    hooks.on_propose_enter(speculator, {"input_batch": input_batch})
    hooks.on_propose_exit(speculator, {"input_batch": input_batch}, None)

    assert len(lines) == 2
    assert lines[0].startswith("profile_mainmodel: decode_10.0.0.1|") and lines[0].endswith("|42-10.0")
    assert lines[1].startswith("profile_mtpmodel: decode_10.0.0.1|") and lines[1].endswith("|42-10.0")


def test_recompute_scheduler_update_from_output_is_not_duplicated_in_platform_targets():
    """[P0-4] RecomputeScheduler.update_from_output delegates to super().update_from_output(), so only
    Scheduler.update_from_output should be wrapped (no double-firing)."""
    target_keys = [(t.class_name, t.function) for t in hooks.PLATFORM_TARGETS]
    assert ("RecomputeScheduler", "schedule") in target_keys
    assert ("RecomputeScheduler", "update_from_output") not in target_keys
    assert ("Scheduler", "update_from_output") in target_keys
    assert ("BalanceScheduler", "schedule") in target_keys


def test_balance_scheduler_schedule_fires_once_when_enabled_and_once_when_disabled(monkeypatch):
    """[P0-4] BalanceScheduler.schedule runs its own body when _balance_enabled=True and delegates to
    super().schedule() when _balance_enabled=False; hooks must fire exactly once in both modes."""
    monkeypatch.setenv("ROLE", "prefill")
    actions = []
    monkeypatch.setattr(hooks, "log_action", lambda action, request_id, role=None: actions.append((action, request_id)))

    output = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r1")], scheduled_cached_reqs=None)
    sched = SimpleNamespace(
        _balance_enabled=True,
        waiting=[SimpleNamespace(request_id="w1")],
        kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 5)),
    )

    hooks.on_balance_schedule_enter(sched, {})
    hooks.on_balance_schedule_exit(sched, {}, output)
    assert actions == [
        ("try to schedule in waiting queue", "w1"),
        ("success add to seq groups", "r1"),
        ("Prefill start execute_model", "r1"),
    ]

    # When _balance_enabled is False, BalanceScheduler hooks are a no-op because super().schedule() fires.
    actions.clear()
    sched._balance_enabled = False
    hooks.on_balance_schedule_enter(sched, {})
    hooks.on_balance_schedule_exit(sched, {}, output)
    assert actions == []


def test_trace_fields_sanitize_delimiters_newlines_and_cap_length(trace_dir, monkeypatch):
    """[P1-7] Malicious X-Request-Id / request_id / action / role values cannot inject forged trace lines."""
    monkeypatch.setattr(trace_utils, "ip_str", lambda: "10.0.0.1")
    injected = "req-1\n<<<Action: Fake; Timestamp:0; RequestID:victim; Role:prefill_1.2.3.4\r;a|b"
    normalized = trace_utils.normalize_request_id(injected)
    assert "\n" not in normalized and "\r" not in normalized and ";" not in normalized and "|" not in normalized
    assert len(trace_utils.normalize_request_id("x" * 500)) == trace_utils._MAX_FIELD_LEN

    req = SimpleNamespace(request_id=None)
    raw_req = SimpleNamespace(headers={"X-Request-Id": "bad\n;id|here"})
    chat_id = trace_utils.get_or_set_chat_request_id(req, raw_req)
    assert "\n" not in chat_id and ";" not in chat_id and "|" not in chat_id

    trace.log_action("Act;\n|ion", injected, role="pre;\n|fill")
    trace.flush_trace()
    lines = [line for path in trace_dir.glob("log_pid_*.log") for line in path.read_text().splitlines()]
    assert len(lines) == 1  # no injected second line
    # Parser regex sees exactly one record with sanitized action/request_id/role (never a forged Fake/victim record).
    import regex as re

    matches = re.findall(r"<<<Action: (.*?); Timestamp:([\d.]+); RequestID:([^;]+)(?:; Role:(\S+))?", lines[0])
    assert len(matches) == 1
    assert matches[0][0] == "Act_ion"
    assert matches[0][2] == normalized
    assert matches[0][3] == "pre_fill_10.0.0.1"


def test_trace_writer_refuses_symlinks_and_sets_restrictive_permissions(tmp_path, monkeypatch):
    """[P1-4] TraceWriter creates directories with 0o700, log files with 0o600, and refuses symlinks."""
    out_dir = tmp_path / "secure_trace"
    monkeypatch.setattr(trace_utils, "trace_output_directory", str(out_dir))
    monkeypatch.setattr(trace_utils, "_writer", None)
    try:
        trace.log_action("Start pull kv", "req-1")
        trace.flush_trace()
        assert (out_dir.stat().st_mode & 0o777) == 0o700
        log_files = list(out_dir.glob("log_pid_*.log"))
        assert len(log_files) == 1
        assert (log_files[0].stat().st_mode & 0o777) == 0o600
    finally:
        if trace_utils._writer is not None:
            trace_utils._writer.close()
            monkeypatch.setattr(trace_utils, "_writer", None)

    # Pre-placed symlink at the target log filename must not be followed.
    sym_dir = tmp_path / "sym_trace"
    sym_dir.mkdir(mode=0o700)
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched")
    target = sym_dir / f"log_pid_{os.getpid()}_tid_{threading.get_ident()}.log"
    target.symlink_to(victim)

    monkeypatch.setattr(trace_utils, "trace_output_directory", str(sym_dir))
    monkeypatch.setattr(trace_utils, "_writer", None)
    try:
        trace.log_action("Start pull kv", "req-2")
        writer = trace_utils._writer
        _wait_until(lambda: writer.stopped is not None)
        assert victim.read_text() == "untouched"
    finally:
        if trace_utils._writer is not None:
            trace_utils._writer.close()
            monkeypatch.setattr(trace_utils, "_writer", None)


def test_trace_writer_bounds_open_file_descriptors_across_many_threads(trace_dir):
    """[P1-4] Writing from more threads than _MAX_OPEN_FILES evicts old handles so FDs stay bounded."""
    writer = trace_utils._get_writer()
    num_tids = trace_utils._MAX_OPEN_FILES + 20
    for tid in range(1, num_tids + 1):
        writer._queue.put((tid, f"line-from-tid-{tid}"))
    writer.flush()

    assert len(writer._files) <= trace_utils._MAX_OPEN_FILES
    written_files = list(trace_dir.glob("log_pid_*.log"))
    assert len(written_files) == num_tids
    assert sum(len(f.read_text().splitlines()) for f in written_files) == num_tids
