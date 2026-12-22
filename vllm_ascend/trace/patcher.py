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

"""Mounts the typed trace hooks of one process scope.

The trace is on-demand: nothing is mounted unless ``VLLM_ASCEND_TRACE`` is
``1``. The hooks of a scope are listed in ``vllm_ascend.trace.hooks``; each
names the function it wraps. A function this vLLM build does not have is
reported and skipped, so a new vLLM version loses timeline points instead of
failing to start. A hook receives the arguments of the call by name: they are
taken from the parameter names of the wrapped function, which are read once
when it is wrapped, not with a signature binding on every call.
"""

import contextlib
import functools
import importlib
import inspect
import logging
from collections.abc import Callable
from typing import Any

from vllm_ascend.trace.hooks import TARGETS_BY_SCOPE, EnterHook, ExitHook, ItemHook, TraceTarget, safe_hook
from vllm_ascend.trace.utils import trace_enabled

logger = logging.getLogger(__name__)

_WRAPPED_ATTR = "__vllm_ascend_trace_wrapped__"
_APPLIED_SCOPES: set[str] = set()


def apply_trace_patches(scope: str) -> None:
    """Wrap the functions of ``scope`` with their trace hooks; once per scope.

    The scope is summed up in one log line under the ``ascend_diag_selfcheck``
    prefix: how many of its targets are wrapped and how many it lists. A
    target of a component this build does not have is skipped quietly, so the
    line is the only signal that an optional point is missing; it is a warning
    then.
    """
    if not trace_enabled() or scope in _APPLIED_SCOPES:
        return
    _APPLIED_SCOPES.add(scope)
    targets = TARGETS_BY_SCOPE[scope]
    mounted = sum(1 for target in targets if _wrap_target(target))
    logger.log(
        logging.INFO if mounted == len(targets) else logging.WARNING,
        "ascend_diag_selfcheck item=trace.%s result=%s mounted=%d expected=%d",
        scope,
        "ok" if mounted == len(targets) else "degraded",
        mounted,
        len(targets),
    )


def _named_arguments(original: Callable[..., Any]) -> Callable[[Any, tuple, dict], dict[str, Any]]:
    """Name the arguments of a call of ``original`` by its parameter names, which are read once, here."""
    try:
        names = tuple(inspect.signature(original).parameters)
    except (TypeError, ValueError):
        names = ()

    def named(self: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
        arguments = dict(zip(names, (self, *args)))
        arguments.update(kwargs)
        return arguments

    return named


def wrap_call(
    original: Callable[..., Any], on_enter: EnterHook | None, on_exit: ExitHook | None, label: str
) -> Callable[..., Any]:
    """``original`` with ``on_enter`` before and ``on_exit`` after the call, isolated by ``safe_hook``."""
    named = _named_arguments(original)

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def async_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            arguments = named(self, args, kwargs)
            safe_hook(label, on_enter, self, arguments)
            result = await original(self, *args, **kwargs)
            safe_hook(label, on_exit, self, arguments, result)
            return result

        return async_wrapper

    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        arguments = named(self, args, kwargs)
        safe_hook(label, on_enter, self, arguments)
        result = original(self, *args, **kwargs)
        safe_hook(label, on_exit, self, arguments, result)
        return result

    return wrapper


def wrap_generator(original: Callable[..., Any], on_item: ItemHook, label: str) -> Callable[..., Any]:
    """The async generator function ``original`` with ``on_item`` before each yielded item.

    The wrapped generator yields exactly what ``original`` yields. When the
    consumer stops early and closes the wrapped generator, the generator of
    ``original`` is closed as well.
    """
    named = _named_arguments(original)

    @functools.wraps(original)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        arguments = named(self, args, kwargs)
        position = 0
        async with contextlib.aclosing(original(self, *args, **kwargs)) as stream:
            async for item in stream:
                position += 1
                safe_hook(label, on_item, self, arguments, position, item)
                yield item

    return wrapper


def _wrap_target(target: TraceTarget) -> bool:
    """Wrap one target; True when its function is wrapped after the call, False when it was skipped."""
    try:
        owner: Any = importlib.import_module(target.module)
        if target.class_name:
            owner = getattr(owner, target.class_name)
        original = getattr(owner, target.function)
    except (ImportError, AttributeError) as exc:
        if not target.optional:
            logger.warning("Trace target %s is missing in this build: %s", target.label, exc)
        return False
    if getattr(original, _WRAPPED_ATTR, False):
        return True
    if target.on_item is not None:
        if not inspect.isasyncgenfunction(original):
            logger.warning("Trace target %s is not an async generator in this build", target.label)
            return False
        wrapped = wrap_generator(original, target.on_item, target.label)
    else:
        wrapped = wrap_call(original, target.on_enter, target.on_exit, target.label)
    setattr(wrapped, _WRAPPED_ATTR, True)
    setattr(owner, target.function, wrapped)
    logger.info("Trace wrapped %s", target.label)
    return True
