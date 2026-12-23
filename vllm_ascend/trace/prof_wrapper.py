#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Wrappers that run the trace namelist operations around a function call.

Every call of a wrapped function gets ONE namespace dict that is shared by its entry and its
exit operation, so a variable assigned by the entry operation can be read by the exit operation
of the same call. The namespace exposes exactly these names:

- ``self``: the instance or class bound to the call when the first parameter of the wrapped callable
  is named ``self`` or ``cls``, otherwise ``None``;
- ``args`` and ``kwargs``: the positional arguments without ``self`` and the keyword arguments;
- ``result``: ``None`` for the entry operation and the return value for the exit operation (for a
  sync generator the value of its ``return`` statement, or ``None`` when it was closed or raised);
- ``start_time`` and ``end_time``: only for the exit operation of ``timer_prof_wrapper``.

Operations are compiled once, when the function is wrapped. An operation that raises is logged once
with its traceback and then disabled for the rest of the process, so a broken namelist expression
neither floods the log nor breaks the wrapped function.

The exit operation runs on a normal return only. The optional ``finally_operation`` runs in a
``finally`` block instead: also when the wrapped function raised or was cancelled. It is meant
for cleanup (releasing a re-entry guard, forgetting a remembered request) and must not read
``result``; the exit operation keeps the result-driven work, so a cleanup that ran through the
exit path could mistake an aborted call's ``result=None`` for a real observation.
"""

import functools
import inspect
import logging
import time
from collections.abc import Callable
from types import CodeType
from typing import Any

logger = logging.getLogger(__name__)

_SELF_PARAMETER_NAMES = ("self", "cls")


class _Operation:
    """One namelist operation, compiled once and disabled after its first failure."""

    def __init__(self, source: str | None, label: str) -> None:
        self._label = label
        self._code: CodeType | None = None
        if not source:
            return
        try:
            self._code = compile(source, f"<trace operation {label}>", "exec")
        except Exception:
            logger.exception("Trace operation %s does not compile and is disabled", label)

    def execute(self, namespace: dict[str, Any]) -> None:
        if self._code is None:
            return
        try:
            exec(self._code, namespace)
        except Exception:
            self._code = None
            logger.exception("Trace operation %s failed and is disabled for the rest of the process", self._label)


class _TracePoint:
    """Entry and exit operations of one wrapped function and the namespace they run in."""

    def __init__(self, original: Callable[..., Any], params: dict[str, Any], timed: bool) -> None:
        function_name = getattr(original, "__name__", "")
        self.entry = _Operation(params.get("entry_operation"), f"{function_name}:entry")
        self.exit = _Operation(params.get("exit_operation"), f"{function_name}:exit")
        self.finalizer = _Operation(params.get("finally_operation"), f"{function_name}:finally")
        self._self_parameter = _self_parameter_name(original)
        self._timed = timed

    def namespace(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        if self._self_parameter is None:
            return {"self": None, "args": args, "kwargs": kwargs, "result": None}
        return {
            "self": args[0] if args else kwargs.get(self._self_parameter),
            "args": args[1:],
            "kwargs": kwargs,
            "result": None,
        }

    def start(self) -> float | None:
        return time.time() if self._timed else None

    def finish(self, namespace: dict[str, Any], result: Any, start_time: float | None) -> None:
        """Publish the result, and for timer wrappers its duration, to the exit operation."""
        namespace["result"] = result
        if start_time is not None:
            namespace["start_time"] = start_time
            namespace["end_time"] = time.time()

    def cleanup(self, namespace: dict[str, Any]) -> None:
        """Run the finally operation of this call: also when the body raised or was cancelled."""
        self.finalizer.execute(namespace)


def _self_parameter_name(func: Callable[..., Any]) -> str | None:
    """Return the name of the first parameter when it is ``self`` or ``cls``, else ``None``."""
    try:
        first = next(iter(inspect.signature(func).parameters.values()))
    except (StopIteration, TypeError, ValueError):
        return None
    if first.kind in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD) and first.name in _SELF_PARAMETER_NAMES:
        return first.name
    return None


def execute_operation(operation_str: str | None, param_dict: dict[str, Any], func_name: str = "") -> None:
    """Compatibility helper: run ``operation_str`` in ``param_dict`` (compiled once, circuit-broken)."""
    if not operation_str:
        return
    _legacy_operation(func_name, operation_str).execute(param_dict)


@functools.lru_cache(maxsize=256)
def _legacy_operation(func_name: str, operation_str: str) -> _Operation:
    return _Operation(operation_str, f"{func_name}:operation")


def marker_prof_wrapper(original_method: Callable[..., Any], params: dict[str, Any]) -> Callable[..., Any]:
    """Wrap ``original_method`` so that the namelist operations run before and after every call."""
    return _wrap(original_method, params, timed=False)


def timer_prof_wrapper(original_method: Callable[..., Any], params: dict[str, Any]) -> Callable[..., Any]:
    """Like ``marker_prof_wrapper``; the exit operation also sees ``start_time`` and ``end_time``."""
    return _wrap(original_method, params, timed=True)


def _wrap(original_method: Callable[..., Any], params: dict[str, Any], timed: bool) -> Callable[..., Any]:
    # Classify by the callable's own code object: a decorator may wrap a generator function with
    # ``functools.wraps`` and still return something else, and the wrapper must match what the
    # callable really returns.
    code = getattr(original_method, "__code__", None)
    flags = code.co_flags if code is not None else 0
    trace_point = _TracePoint(original_method, params, timed)
    if flags & inspect.CO_ASYNC_GENERATOR:
        return _wrap_async_generator(original_method, trace_point)
    if flags & inspect.CO_GENERATOR:
        return _wrap_generator(original_method, trace_point)
    if flags & inspect.CO_COROUTINE:
        return _wrap_coroutine(original_method, trace_point)
    return _wrap_function(original_method, trace_point)


def _wrap_function(original_method: Callable[..., Any], trace_point: _TracePoint) -> Callable[..., Any]:
    @functools.wraps(original_method)
    def wrapper(*args, **kwargs):
        namespace = trace_point.namespace(args, kwargs)
        trace_point.entry.execute(namespace)
        start_time = trace_point.start()
        result = None
        try:
            result = original_method(*args, **kwargs)
            trace_point.finish(namespace, result, start_time)
            trace_point.exit.execute(namespace)
        finally:
            # also on an exception: an operation that only releases a guard must not be
            # skipped because the wrapped call failed
            trace_point.cleanup(namespace)
        return result

    return wrapper


def _wrap_coroutine(original_method: Callable[..., Any], trace_point: _TracePoint) -> Callable[..., Any]:
    @functools.wraps(original_method)
    async def wrapper(*args, **kwargs):
        namespace = trace_point.namespace(args, kwargs)
        trace_point.entry.execute(namespace)
        start_time = trace_point.start()
        result = None
        try:
            result = await original_method(*args, **kwargs)
            trace_point.finish(namespace, result, start_time)
            trace_point.exit.execute(namespace)
        finally:
            # also on a CancelledError or any other exception: the cleanup must not leak
            trace_point.cleanup(namespace)
        return result

    return wrapper


def _wrap_generator(original_method: Callable[..., Any], trace_point: _TracePoint) -> Callable[..., Any]:
    @functools.wraps(original_method)
    def wrapper(*args, **kwargs):
        namespace = trace_point.namespace(args, kwargs)
        trace_point.entry.execute(namespace)
        start_time = trace_point.start()
        generator = original_method(*args, **kwargs)
        result = None
        try:
            # ``yield from`` forwards everything the consumer does to the wrapped generator:
            # send(), throw() (the body's ``except`` clauses see the consumer's exception) and
            # close(), and it captures the value of the body's ``return`` statement.
            result = yield from generator
        finally:
            trace_point.finish(namespace, result, start_time)
            trace_point.exit.execute(namespace)
            trace_point.cleanup(namespace)
        return result  # re-raised to the consumer as ``StopIteration(result)``

    return wrapper


def _wrap_async_generator(original_method: Callable[..., Any], trace_point: _TracePoint) -> Callable[..., Any]:
    @functools.wraps(original_method)
    async def wrapper(*args, **kwargs):
        namespace = trace_point.namespace(args, kwargs)
        trace_point.entry.execute(namespace)
        start_time = trace_point.start()
        generator = original_method(*args, **kwargs)
        result = None
        sent = None
        thrown = None
        try:
            while True:
                try:
                    if thrown is not None:
                        # PEP 525 has no ``yield from``: the consumer's athrow() is forwarded
                        # explicitly, so the body's ``except`` clauses see the real exception.
                        item = await generator.athrow(thrown)
                        thrown = None
                    else:
                        item = await generator.asend(sent)  # ``asend(None)`` starts the generator
                except StopAsyncIteration:  # async generators cannot return a value
                    break
                try:
                    sent = yield item
                except GeneratorExit:
                    raise  # close is forwarded to the wrapped generator by the finally block
                except BaseException as exc:
                    thrown = exc
        finally:
            try:
                await generator.aclose()
            finally:
                trace_point.finish(namespace, result, start_time)
                trace_point.exit.execute(namespace)
                trace_point.cleanup(namespace)

    return wrapper
