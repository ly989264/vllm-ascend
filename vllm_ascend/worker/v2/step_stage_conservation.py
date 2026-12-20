# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Conservation checks for the five per-step device stage durations.

Two layers, evaluated per step from the values of ``ascend_step_us``:

Layer 1, chain additivity (every mode). The five durations are consecutive
intervals of one event chain on one stream, so their sum equals the span from
the first boundary event to the last one:

    |sum(stages) - span| < 0.01 * span

The gate is relative at every span. The values are whole microseconds, so a
correct chain still differs from its span by up to 3 microseconds of
rounding; below 300 microseconds of span that can exceed one percent, and
the gate then reports a violation.

Layer 2, closure against a baseline measured with the monotonic clock.

Synchronous scheduling without overlap (``sync_closure_error``): the device
is idle when the step starts and the host waits for the step's output, so
``wall_us``, the time from the start of ``execute_model`` until the output is
ready, is the device time of the stages up to ``sampling`` plus the copy tail
``copy_tail_us`` of the sampled tokens. The relative error must stay below
5 %. The stage values passed here are the ones that were complete when the
output became ready.

Asynchronous scheduling or MTP (``step_envelope``): the host work of one step
overlaps the device work of another, so the sum does not close. With
``wall_us`` the time between the starts of two consecutive active steps,
``host_us`` the host time of one step outside the device chain and
``device_us`` the sum of the five stages, two bounds hold up to a host slack
``slack_us``:

    max(host_us, device_us) - slack_us <= wall_us
    wall_us <= host_us + device_us + copy_tail_us + slack_us

The lower bound is full overlap of host and device, the upper bound no
overlap. The overlap benefit is the part of the two that overlapped:

    overlap_benefit_us = host_us + device_us - wall_us

The values are the ones the production path reads, once per step when its
output is ready. With MTP the draft an output carries is the one the step
before left behind (see ``step_timing``), so the five stages of a step are
its four stages from its own output and its draft from the next output.

A step with a missing stage cannot be checked and yields ``None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

CHAIN_RELATIVE_TOLERANCE = 0.01
SYNC_CLOSURE_TOLERANCE = 0.05
# Each stage value is rounded to one microsecond, so their sum may be up to
# half a microsecond per stage below the device time.
STAGE_ROUNDING_US = 2.5


def stage_sum_us(stage_us: Sequence[int | None]) -> int | None:
    """Sum of the stages, or ``None`` when one of them is missing."""
    if any(value is None for value in stage_us):
        return None
    return sum(value for value in stage_us if value is not None)


def chain_additivity_error_us(stage_us: Sequence[int | None], span_us: int | None) -> float | None:
    """Layer 1: absolute difference between the stage sum and the chain span, in microseconds."""
    total = stage_sum_us(stage_us)
    if total is None or span_us is None:
        return None
    return abs(total - span_us)


def chain_additivity_holds(stage_us: Sequence[int | None], span_us: int | None) -> bool:
    """Layer 1 gate: the stage sum is within one percent of the chain span, at any span."""
    error = chain_additivity_error_us(stage_us, span_us)
    if error is None:
        return False
    assert span_us is not None
    return error < CHAIN_RELATIVE_TOLERANCE * span_us


def sync_closure_error(stage_us: Sequence[int | None], wall_us: float, copy_tail_us: float = 0.0) -> float | None:
    """Layer 2 (synchronous baseline): relative gap between the stages plus the copy tail and the wall time."""
    total = stage_sum_us(stage_us)
    if total is None or wall_us <= 0:
        return None
    return abs(total + copy_tail_us - wall_us) / wall_us


def sync_closure_holds(stage_us: Sequence[int | None], wall_us: float, copy_tail_us: float = 0.0) -> bool:
    """Layer 2 gate for the synchronous baseline: the closure error stays below 5 %."""
    error = sync_closure_error(stage_us, wall_us, copy_tail_us)
    return error is not None and error < SYNC_CLOSURE_TOLERANCE


@dataclass(frozen=True)
class StepEnvelope:
    """Result of the two-sided envelope check of one overlapped step."""

    lower_ok: bool
    upper_ok: bool
    overlap_benefit_us: float

    @property
    def holds(self) -> bool:
        return self.lower_ok and self.upper_ok


def step_envelope(
    stage_us: Sequence[int | None],
    wall_us: float,
    host_us: float,
    copy_tail_us: float = 0.0,
    slack_us: float = 0.0,
) -> StepEnvelope | None:
    """Layer 2 gate for asynchronous scheduling or MTP; see the module docstring."""
    device_us = stage_sum_us(stage_us)
    if device_us is None:
        return None
    return StepEnvelope(
        lower_ok=max(host_us, device_us) - slack_us <= wall_us,
        upper_ok=wall_us <= host_us + device_us + copy_tail_us + slack_us + STAGE_ROUNDING_US,
        overlap_benefit_us=host_us + device_us - wall_us,
    )
