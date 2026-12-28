# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device duration of the five NPUModelRunner execution stages.

There is no wrapped symbol here: the step stage event ring of the model runner hands each step's durations to
``record_step_stage_handler`` once it read them. One histogram series per stage, at detail level only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vllm_ascend.observability.ms_metrics.handlers.common import (
    METRIC_LEVEL_DETAIL,
    MetricSpec,
    MetricType,
    metric_enabled,
    record_observation,
)
from vllm_ascend.worker.v2.step_timing import STAGE_NAMES

_KEY = "step_stage"
_STEP_STAGE_SPEC = MetricSpec(
    "executor:step_stage:duration_ms", MetricType.HISTOGRAM, ("stage",), level=METRIC_LEVEL_DETAIL
)
_SPECS = (_STEP_STAGE_SPEC,)
_recorders: dict[str, object] = {}


def record_step_stage_handler(step_us: Sequence[int | None], step_key: Any = None) -> None:
    """Record one observation per timed stage of a step (``step_us`` in microseconds); ``step_key`` is unused."""
    if not metric_enabled(_STEP_STAGE_SPEC):
        return
    for stage, microseconds in zip(STAGE_NAMES, step_us):
        if microseconds is not None:
            record_observation(
                _recorders, _KEY, _SPECS, _STEP_STAGE_SPEC, microseconds / 1000.0, {"stage": stage}, _KEY
            )
