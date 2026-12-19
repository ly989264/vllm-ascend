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

"""Wraps a function with two typed trace hooks: one before and one after the call.

The hooks are Python functions from :mod:`vllm_ascend.trace.hooks`; nothing
is compiled from a string. A hook receives the arguments of the call by
name, as far as they were passed, so a hook names the parameters it reads
instead of guessing positions. A hook that fails is logged once and the
call goes on: tracing never changes what the wrapped function returns.
"""

import functools
import inspect
import logging
from collections.abc import Callable
from typing import Any

_logger = logging.getLogger(__name__)

# (self, arguments by name) before the call; (self, arguments by name, result) after it.
EnterHook = Callable[[Any, dict[str, Any]], None]
ExitHook = Callable[[Any, dict[str, Any], Any], None]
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


def typed_prof_wrapper(
    original: Callable[..., Any], on_enter: EnterHook | None, on_exit: ExitHook | None
) -> Callable[..., Any]:
    """Return ``original`` wrapped with ``on_enter`` and ``on_exit``."""
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        signature = None  # type: ignore[assignment]

    def named(self: Any, args: tuple, kwargs: dict) -> dict[str, Any] | None:
        if signature is None:
            return None
        try:
            return signature.bind(self, *args, **kwargs).arguments
        except TypeError:
            return None  # the call does not match the signature this build wrapped

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def async_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            arguments = named(self, args, kwargs)
            _safe(on_enter, self, arguments or {})
            result = await original(self, *args, **kwargs)
            _safe(on_exit, self, arguments or {}, result)
            return result

        return async_wrapper

    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        arguments = named(self, args, kwargs)
        _safe(on_enter, self, arguments or {})
        result = original(self, *args, **kwargs)
        _safe(on_exit, self, arguments or {}, result)
        return result

    return wrapper
