# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device duration of the five NPUModelRunner execution stages.

Unlike the other handler modules there is no wrapped symbol: the step stage
event ring of the model runner hands each step's durations to
``record_step_stage_handler`` once it read them. One histogram series per
stage; a stage the step did not time is skipped. Per-step device samples stay
at detail so the default basic level does not sample them.
"""

from collections.abc import Sequence

from vllm_ascend.observability.ms_metrics.handlers.common import (
    METRIC_LEVEL_DETAIL,
    MetricSpec,
    MetricType,
    metric_enabled,
    record_observation,
)
from vllm_ascend.worker.v2.step_timing import STAGE_NAMES

_recorders: dict[str, object] = {}
_KEY = "step_stage"

_STEP_STAGE_SPEC = MetricSpec(
    "executor:step_stage:duration_ms",
    MetricType.HISTOGRAM,
    ("stage",),
    level=METRIC_LEVEL_DETAIL,
)
_SPECS = (_STEP_STAGE_SPEC,)


def record_step_stage_handler(step_us: Sequence[int | None]) -> None:
    """Record one observation per timed stage of a step (``step_us`` in microseconds)."""
    if not metric_enabled(_STEP_STAGE_SPEC):
        return
    for stage, microseconds in zip(STAGE_NAMES, step_us):
        if microseconds is not None:
            record_observation(
                _recorders, _KEY, _SPECS, _STEP_STAGE_SPEC, microseconds / 1000.0, {"stage": stage}, _KEY
            )
