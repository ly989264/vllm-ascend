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

"""Wraps a function with typed trace hooks.

``typed_prof_wrapper`` calls one hook before and one after the call;
``typed_agenerator_wrapper`` calls one hook before every item an async
generator function yields. The hooks are Python functions from
:mod:`vllm_ascend.trace.hooks`; nothing is compiled from a string. A hook
receives the arguments of the call by name, as far as they were passed, so a
hook names the parameters it reads instead of guessing positions. A hook
that fails is logged once and the call goes on: tracing never changes what
the wrapped function returns or yields.
"""

import contextlib
import functools
import inspect
import logging
from collections.abc import Callable
from typing import Any

_logger = logging.getLogger(__name__)

# (self, arguments by name) before the call; (self, arguments by name, result) after it.
EnterHook = Callable[[Any, dict[str, Any]], None]
ExitHook = Callable[[Any, dict[str, Any], Any], None]
# (self, arguments by name, 1-based position of the item, item) before the item is yielded.
ItemHook = Callable[[Any, dict[str, Any], int, Any], None]
_reported: set[int] = set()


def _safe(hook: Callable[..., None] | None, *args: Any) -> None:
    if hook is None:
        return
    try:
        hook(*args)
    except Exception as exc:
        if id(hook) not in _reported:
            _reported.add(id(hook))
            _logger.warning("Trace hook %s failed and is skipped when it fails (%s)", hook.__name__, exc)


def _named_args(signature: inspect.Signature | None, self: Any, args: tuple, kwargs: dict) -> dict[str, Any] | None:
    if signature is None:
        return None
    try:
        return signature.bind(self, *args, **kwargs).arguments
    except TypeError:
        return None  # the call does not match the signature this build wrapped


def _signature_of(original: Callable[..., Any]) -> inspect.Signature | None:
    try:
        return inspect.signature(original)
    except (TypeError, ValueError):
        return None


def typed_prof_wrapper(
    original: Callable[..., Any], on_enter: EnterHook | None, on_exit: ExitHook | None
) -> Callable[..., Any]:
    """Return ``original`` wrapped with ``on_enter`` and ``on_exit``."""
    signature = _signature_of(original)

    def named(self: Any, args: tuple, kwargs: dict) -> dict[str, Any]:
        return _named_args(signature, self, args, kwargs) or {}

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def async_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            arguments = named(self, args, kwargs)
            _safe(on_enter, self, arguments)
            result = await original(self, *args, **kwargs)
            _safe(on_exit, self, arguments, result)
            return result

        return async_wrapper

    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        arguments = named(self, args, kwargs)
        _safe(on_enter, self, arguments)
        result = original(self, *args, **kwargs)
        _safe(on_exit, self, arguments, result)
        return result

    return wrapper


def typed_agenerator_wrapper(original: Callable[..., Any], on_item: ItemHook | None) -> Callable[..., Any]:
    """Return the async generator function ``original`` with ``on_item`` before each yielded item.

    The wrapped generator yields exactly what ``original`` yields. When the
    consumer stops early and closes the wrapped generator, the generator of
    ``original`` is closed as well.
    """
    signature = _signature_of(original)

    @functools.wraps(original)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        arguments = _named_args(signature, self, args, kwargs) or {}
        position = 0
        async with contextlib.aclosing(original(self, *args, **kwargs)) as stream:
            async for item in stream:
                position += 1
                _safe(on_item, self, arguments, position, item)
                yield item

    return wrapper
