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


def _positional_names(original: Callable[..., Any]) -> tuple[str, ...]:
    """The parameters of ``original`` that a positional argument of a call lands on, in order.

    These are the positional-only and the positional-or-keyword parameters, up to ``*args``: the positional
    arguments beyond them belong to ``*args`` and must not be named after a keyword-only parameter that
    follows it in the parameter list. A keyword-only parameter is named only when the call passed it as one.
    """
    try:
        parameters = inspect.signature(original).parameters.values()
    except (TypeError, ValueError):
        return ()
    names = []
    for parameter in parameters:
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            break
        names.append(parameter.name)
    return tuple(names)


def _named_arguments(original: Callable[..., Any]) -> Callable[[tuple, dict], dict[str, Any]]:
    """Name the arguments of a call of ``original`` by its parameter names, which are read once, here."""
    names = _positional_names(original)

    def named(args: tuple, kwargs: dict) -> dict[str, Any]:
        # The positional arguments of the call, the instance of a class target first, meet the parameters
        # that take one; what was passed by keyword is added by its name.
        arguments = dict(zip(names, args))
        arguments.update(kwargs)
        return arguments

    return named


def _instance_and_arguments(instance_first: bool, args: tuple) -> Any:
    """The instance the hooks receive as ``self``: the first positional argument of a call to the function
    of a class target, or ``None`` for a static method or a module-level function, which has none. The
    arguments of the call are passed on to the function as they are either way.
    """
    if instance_first and args:
        return args[0]
    return None


def wrap_call(
    original: Callable[..., Any],
    on_enter: EnterHook | None,
    on_exit: ExitHook | None,
    label: str,
    *,
    instance_first: bool = True,
) -> Callable[..., Any]:
    """``original`` with ``on_enter`` before and ``on_exit`` after the call, isolated by ``safe_hook``.

    With ``instance_first`` (the default) the first positional argument is the wrapped instance, which the
    hooks receive as ``self``. A static method or a module-level function is wrapped with ``False``: the
    wrapper then requires no ``self`` and a call with keyword arguments only reaches the function.
    """
    named = _named_arguments(original)

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            self = _instance_and_arguments(instance_first, args)
            arguments = named(args, kwargs)
            safe_hook(label, on_enter, self, arguments)
            result = await original(*args, **kwargs)
            safe_hook(label, on_exit, self, arguments, result)
            return result

        return async_wrapper

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        self = _instance_and_arguments(instance_first, args)
        arguments = named(args, kwargs)
        safe_hook(label, on_enter, self, arguments)
        result = original(*args, **kwargs)
        safe_hook(label, on_exit, self, arguments, result)
        return result

    return wrapper


def wrap_generator(
    original: Callable[..., Any], on_item: ItemHook, label: str, *, instance_first: bool = True
) -> Callable[..., Any]:
    """The async generator function ``original`` with ``on_item`` before each yielded item.

    The wrapped generator yields exactly what ``original`` yields. When the
    consumer stops early and closes the wrapped generator, the generator of
    ``original`` is closed as well. ``instance_first`` is that of ``wrap_call``.
    """
    named = _named_arguments(original)

    @functools.wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        self = _instance_and_arguments(instance_first, args)
        arguments = named(args, kwargs)
        position = 0
        async with contextlib.aclosing(original(*args, **kwargs)) as stream:
            async for item in stream:
                position += 1
                safe_hook(label, on_item, self, arguments, position, item)
                yield item

    return wrapper


def _resolve_owner(target: TraceTarget) -> Any:
    """The module or the class the function of ``target`` lives on.

    A class is looked up by its name in its module. When a patch rebound that name to a class of its own
    (``patch_balance_schedule`` replaces ``vllm.v1.core.sched.scheduler.Scheduler`` with its subclass), the
    class the target names is found through the ``__mro__`` of what the name points to now. The wrap then
    lands on the class every scheduler in use inherits from, and not on the one subclass the name stands
    for: ``AsyncScheduler`` inherited an unwrapped ``schedule()`` otherwise.
    """
    owner: Any = importlib.import_module(target.module)
    if not target.class_name:
        return owner
    owner = getattr(owner, target.class_name)
    for cls in owner.__mro__:
        if cls.__name__ == target.class_name and cls.__module__ == target.module:
            return cls
    return owner


def _wrap_target(target: TraceTarget) -> bool:
    """Wrap one target; True when its function is wrapped after the call, False when it was skipped."""
    try:
        owner: Any = _resolve_owner(target)
        # What the class carries, not what ``getattr`` hands back: a static method arrives as a plain
        # function and a class method as one bound to its class, and the wrap is written back as what it
        # found. A class method is wrapped through the function under it and stays a class method: set
        # as a plain attribute it would take the instance of a call as the class the function receives.
        raw = inspect.getattr_static(owner, target.function, None)
        original = getattr(owner, target.function)
    except (ImportError, AttributeError) as exc:
        if not target.optional:
            logger.warning("Trace target %s is missing in this build: %s", target.label, exc)
        return False
    static = isinstance(raw, staticmethod)
    class_method = isinstance(raw, classmethod)
    if static or class_method:
        original = raw.__func__
    if getattr(original, _WRAPPED_ATTR, False):
        return True
    # A static method (and a module-level function) has no instance the wrapper would receive as ``self``;
    # a class method receives its class as the first positional argument.
    instance_first = bool(target.class_name) and not static
    if target.on_item is not None:
        if not inspect.isasyncgenfunction(original):
            logger.warning("Trace target %s is not an async generator in this build", target.label)
            return False
        wrapped = wrap_generator(original, target.on_item, target.label, instance_first=instance_first)
    else:
        wrapped = wrap_call(original, target.on_enter, target.on_exit, target.label, instance_first=instance_first)
    setattr(wrapped, _WRAPPED_ATTR, True)
    # A static method stays one and a class method stays one: a plain function set on the class would
    # turn into an instance method.
    if static:
        setattr(owner, target.function, staticmethod(wrapped))
    elif class_method:
        setattr(owner, target.function, classmethod(wrapped))
    else:
        setattr(owner, target.function, wrapped)
    logger.info("Trace wrapped %s", target.label)
    return True
