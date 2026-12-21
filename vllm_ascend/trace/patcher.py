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
``1``. The hooks of a scope are listed in :mod:`vllm_ascend.trace.hooks`;
each one names the function it wraps. A function that this vLLM build does
not have is reported and skipped, so a new vLLM version loses timeline
points instead of failing to start.
"""

import importlib
import inspect
import logging
from typing import Any

from vllm_ascend.trace.hooks import TARGETS_BY_SCOPE
from vllm_ascend.trace.prof_wrapper import typed_agenerator_wrapper, typed_prof_wrapper
from vllm_ascend.trace.utils import trace_enabled

logger = logging.getLogger(__name__)

_WRAPPED_ATTR = "__vllm_ascend_trace_wrapped__"
_APPLIED_SCOPES: set[str] = set()


def apply_trace_patches(scope: str) -> None:
    """Wrap the functions of ``scope`` with their trace hooks; once per scope.

    The scope is summed up in one log line under the ``ascend_diag_selfcheck``
    prefix: how many of its targets are wrapped and how many it lists. A target
    of a component this build does not have is skipped quietly, so the line is
    the only signal that an optional point is missing; it is a warning then.
    """
    if not trace_enabled() or scope in _APPLIED_SCOPES:
        return
    _APPLIED_SCOPES.add(scope)
    targets = TARGETS_BY_SCOPE[scope]
    mounted = sum(1 for target in targets if _wrap_target(target))
    level = logging.INFO if mounted == len(targets) else logging.WARNING
    logger.log(
        level,
        "ascend_diag_selfcheck item=trace.%s result=%s mounted=%d expected=%d",
        scope,
        "ok" if mounted == len(targets) else "degraded",
        mounted,
        len(targets),
    )


def _wrap_target(target: Any) -> bool:
    """Wrap one target; True when its function is wrapped after the call, False when it was skipped."""
    try:
        owner: Any = importlib.import_module(target.module)
        if target.class_name is not None:
            owner = getattr(owner, target.class_name)
        original = getattr(owner, target.function)
    except (ImportError, AttributeError) as exc:
        if not target.optional:
            logger.warning("Trace target %s.%s is missing in this build: %s", target.module, target.function, exc)
        return False
    if getattr(original, _WRAPPED_ATTR, False):
        return True
    if target.on_item is not None:
        if not inspect.isasyncgenfunction(original):
            logger.warning("Trace target %s.%s is not an async generator in this build", target.module, target.function)
            return False
        wrapped = typed_agenerator_wrapper(original, target.on_item)
    else:
        wrapped = typed_prof_wrapper(original, target.on_enter, target.on_exit)
    setattr(wrapped, _WRAPPED_ATTR, True)
    setattr(owner, target.function, wrapped)
    logger.info("Trace wrapped %s.%s", target.module, target.function)
    return True
