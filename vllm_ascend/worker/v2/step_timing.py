# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Per-step device timing of the five execution stages of ``NPUModelRunner``.

On the TP rank 0 worker of the last pipeline stage, every real step records a
chain of NPU events on the compute stream, one event at each boundary between
two consecutive stages. A stage's duration is the time between its two
boundary events, so the five durations are consecutive intervals of one chain
and their sum is the span from the first event to the last one.

Stages, in the fixed order of ``STAGE_NAMES`` and of ``ascend_step_us``:

===== =============== ==========================================================
index stage           boundaries
===== =============== ==========================================================
0     prepare_inputs  ``execute_model`` entry -> just before the target model
1     forward         just before the target model -> ``execute_model`` return
2     lm_head         ``execute_model`` return -> the sample logits exist
3     sampling        the sample logits exist -> the sampler returned
4     draft           the sampler returned -> ``sample_tokens`` return (MTP only)
===== =============== ==========================================================

Events are read without waiting, once the step's output is ready: every event
is queried first and ``elapsed_time`` is only called on completed events. A
stage whose end event has not completed by then, or whose boundary was not
recorded in this step, is reported as ``None`` and the step is not delayed.

The draft runs after the copy of the sampled tokens started, so it is
usually still running when the output is ready. A step reports at most one
draft duration: its own when that was complete, otherwise the one the step
before left behind unfinished (contract I1.1, draft rule N-2). Each draft
event is reported at most once. A draft that is still running when the next
step's output is ready, or that is left over when that step reports a draft
of its own, is not reported at all.

Event objects are reused: a step takes its events from a pool of at most
``_RING_SLOTS`` idle events per boundary and gives each one back once it
completed and the step was read. The two events of a draft that was still
running stay with their step until that draft was reported, so a step is
never timed with events that still belong to an older step.

Nothing in this module raises into inference: on any unexpected error the ring
switches itself off for the rest of the process, logs one warning and reports
``None`` for every later step. One start-up self-check warns once, under the
``ascend_diag_selfcheck`` prefix, when an enabled ring reads its first steps
without a duration for any of the four stages every step has: a hook of this
vLLM build that no longer marks a boundary shows there, not only as ``None``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

from vllm.logger import logger
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

try:
    from vllm.v1.worker.gpu.async_utils import StepTimingCollector
except ImportError:  # pragma: no cover - a vLLM without the hook stays untimed
    StepTimingCollector = None  # type: ignore[assignment, misc]

STAGE_NAMES = ("prepare_inputs", "forward", "lm_head", "sampling", "draft")
NUM_STAGES = len(STAGE_NAMES)

# Boundaries of one step's event chain, in host record order. Stage ``i`` is
# the interval between boundary ``i`` and boundary ``i + 1``.
PREPARE_START = 0
FORWARD_START = 1
FORWARD_END = 2
SAMPLING_START = 3
SAMPLING_END = 4
DRAFT_END = 5
NUM_BOUNDARIES = DRAFT_END + 1

# Idle events kept per boundary for reuse; a step that is read late never
# shares events with a newer one.
_RING_SLOTS = 4

# Start-up self-check: the first steps an enabled ring reads without a duration
# for any of the four stages every step has (``draft`` needs a draft model).
_EMPTY_READS_BEFORE_WARNING = 5
_EMPTY_READS_WARNING = (
    "ascend_diag_selfcheck item=step.first_steps result=empty: the ring is on, but the first %d steps it read "
    "carry no duration for prepare_inputs, forward, lm_head or sampling; the forward_start hook, the logits "
    "boundary or the event read has moved in this vLLM build (the stages stay untimed)."
)

StepUs = list[int | None] | None


@dataclass(slots=True)
class AscendModelRunnerOutput(ModelRunnerOutput):
    """Model runner output that carries the step's five device stage durations.

    ``ascend_step_us`` is ``None`` when the step was not timed: not on TP rank
    0 of the last pipeline stage, a dummy run or a profiling step, an ACLGraph
    capture, or the timing switched off or tripped. One entry is ``None`` when
    that stage's events had not completed when the step was read or the stage
    does not apply to the step (``draft`` without MTP). The ``draft`` entry
    follows the rule of the module doc: it can be the draft of the step before.
    """

    ascend_step_us: StepUs = None

    @classmethod
    def from_output(cls, output: ModelRunnerOutput, ascend_step_us: StepUs) -> AscendModelRunnerOutput:
        """Copy ``output`` into an :class:`AscendModelRunnerOutput`."""
        base = {field.name: getattr(output, field.name) for field in fields(ModelRunnerOutput)}
        return cls(**base, ascend_step_us=ascend_step_us)


class _StepEvents:
    """The event set of one step and the boundaries recorded on it."""

    __slots__ = ("events", "marks", "tag", "draft_reported", "draft_us")

    def __init__(self, events: list[Any], tag: Any = None) -> None:
        self.events = events
        self.marks = 0
        # Identifies the step for consumers of the durations (the trace).
        self.tag = tag
        # The step's own draft duration, once a read returned it: the same
        # draft event is never reported twice.
        self.draft_reported = False
        self.draft_us: int | None = None


class StepStageEventRing:
    """Records and reads the per-step event chain described in the module doc."""

    def __init__(
        self,
        *,
        new_event: Callable[[], Any] | None = None,
        current_stream: Callable[[], Any] | None = None,
        capturing: Callable[[], bool] | None = None,
        on_read: Callable[[StepUs, Any], None] | None = None,
        num_slots: int = _RING_SLOTS,
    ) -> None:
        self.enabled = new_event is not None and current_stream is not None and capturing is not None
        self.tripped: str | None = None
        self._warned: set[str] = set()
        self._new_event = new_event
        self._current_stream = current_stream
        self._capturing = capturing
        self._on_read = on_read
        self._num_event_sets = num_slots
        self._free_events: list[list[Any]] = [[] for _ in range(NUM_BOUNDARIES)]
        self._current: _StepEvents | None = None
        # The step whose draft was still running when its output was read;
        # the next step without a complete draft of its own reports it.
        self._pending_draft: _StepEvents | None = None
        # Steps read so far without a stage duration; negative once one carried a duration.
        self._empty_reads = 0

    @property
    def active(self) -> bool:
        """Whether a step is being timed right now."""
        return self._current is not None

    def begin_step(self, skip: bool = False, tag: Any = None) -> None:
        """Start timing a step. ``skip`` marks a step that is never timed.

        ``tag`` is kept with the step and handed to ``on_read`` with its values.
        """
        self._current = None
        if not self.enabled:
            return
        if skip:
            return
        try:
            if self._capturing():
                # ACLGraph capture: events recorded inside a capture are not
                # stream markers of a replayed step, so the step is not timed.
                return
            events = [free.pop() if free else self._new_event() for free in self._free_events]
            self._current = _StepEvents(events, tag)
        except Exception as exc:
            self.trip("begin_step", exc)

    def mark(self, boundary: int) -> None:
        """Record the event of ``boundary`` for the step being timed."""
        step = self._current
        if step is None:
            return
        try:
            if step.marks >> boundary & 1:
                return
            step.events[boundary].record(self._current_stream())
            step.marks |= 1 << boundary
        except Exception as exc:
            self.trip("mark", exc)

    def take_step(self) -> _StepEvents | None:
        """Detach the step being timed from the ring; the caller reads or discards it."""
        step = self._current
        self._current = None
        return step

    def discard(self, step: _StepEvents | None) -> None:
        """Give up on ``step`` without reading its stages."""
        if step is not None:
            self._recycle(step)

    def read(self, step: _StepEvents | None) -> StepUs:
        """Read the five stages of ``step`` without waiting for any event.

        A stage whose events were incomplete stays ``None`` for this read; a
        later ``read`` of the same step sees events that completed in the
        meantime, as long as no newer step recorded them.
        """
        if step is None or not self.enabled:
            return None
        try:
            values: list[int | None] = [self._interval_us(step, stage) for stage in range(NUM_STAGES - 1)]
            values.append(self._draft_us(step))
            self._recycle(step)
        except Exception as exc:
            self.trip("read", exc)
            return None
        self._note_read(values)
        if self._on_read is not None:
            try:
                self._on_read(values, step.tag)
            except Exception:
                logger.warning("Step stage timing could not publish one step", exc_info=True)
        return values

    def _note_read(self, values: StepUs) -> None:
        """Warn once when the first steps this ring read carry no stage duration (start-up self-check)."""
        if self._empty_reads < 0:
            return
        self._empty_reads = (
            -1 if any(value is not None for value in values[: NUM_STAGES - 1]) else self._empty_reads + 1
        )
        if self._empty_reads == _EMPTY_READS_BEFORE_WARNING:
            logger.warning(_EMPTY_READS_WARNING, _EMPTY_READS_BEFORE_WARNING)

    def span_us(self, step: _StepEvents, first: int, last: int) -> int | None:
        """Duration between two recorded boundaries, or ``None`` if not complete."""
        try:
            return self._elapsed_us(step, first, last)
        except Exception as exc:
            self.trip("span", exc)
            return None

    def _draft_us(self, step: _StepEvents) -> int | None:
        """The one draft duration ``step`` reports; see the module doc."""
        if step.draft_reported:
            return step.draft_us  # a later read of the same step repeats its value
        own = self._elapsed_us(step, SAMPLING_END, DRAFT_END) if step.marks >> DRAFT_END & 1 else None
        leftover, self._pending_draft = self._pending_draft, None
        value = None
        if own is not None:
            step.draft_reported, step.draft_us = True, own
            value = own  # one value per step: a leftover is not reported then
        elif leftover is not None and leftover is not step:
            value = self._elapsed_us(leftover, SAMPLING_END, DRAFT_END)
            leftover.draft_reported, leftover.draft_us = value is not None, value
        if leftover is not None and leftover is not step:
            self._release(leftover, SAMPLING_END)
            self._release(leftover, DRAFT_END)
        if step.marks >> DRAFT_END & 1 and not step.draft_reported:
            # Still running: the next step reports it, or nothing does.
            self._pending_draft = step
        return value

    def _recycle(self, step: _StepEvents) -> None:
        # Every completed event goes back to the pool; the two events of a
        # draft that was not reported yet stay with the step.
        for boundary in range(SAMPLING_END):
            self._release(step, boundary)
        if step.draft_reported or not step.marks >> DRAFT_END & 1:
            self._release(step, SAMPLING_END)
            self._release(step, DRAFT_END)

    def _release(self, step: _StepEvents, boundary: int) -> None:
        # An event the step did not record carries nothing for it; a recorded
        # one is free once it completed. A pending event may not be recorded
        # again for a newer step.
        free = self._free_events[boundary]
        if len(free) < self._num_event_sets and (not step.marks >> boundary & 1 or step.events[boundary].query()):
            free.append(step.events[boundary])

    def _interval_us(self, step: _StepEvents, stage: int) -> int | None:
        return self._elapsed_us(step, stage, stage + 1)

    def _elapsed_us(self, step: _StepEvents, start: int, end: int) -> int | None:
        marks = step.marks
        if not (marks >> start & 1 and marks >> end & 1):
            return None
        start_event, end_event = step.events[start], step.events[end]
        # Query first: elapsed_time on an incomplete event would wait for it.
        if not (end_event.query() and start_event.query()):
            return None
        ms = start_event.elapsed_time(end_event)
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms < 0:
            return None
        return int(round(ms * 1000))

    def warn_once(self, where: str, exc: Exception) -> None:
        """Report a condition that leaves part of a step untimed; logged once per ``where``."""
        if where not in self._warned:
            self._warned.add(where)
            logger.warning(
                "Ascend step stage timing cannot time every stage (%s: %s); the affected stages stay untimed.",
                where,
                exc,
            )

    def trip(self, where: str, exc: Exception) -> None:
        """Switch the timing off for this process; the first error is logged once."""
        self.enabled = False
        self._current = None
        if self.tripped is None:
            self.tripped = f"{where}: {type(exc).__name__}: {exc}"
            logger.warning(
                "Ascend step stage timing is switched off for this process after an error "
                "(%s); steps carry no stage timing from now on.",
                self.tripped,
            )


_TIMED_OUTPUT_CLASSES: dict[type, type] = {}


def _timed_output_class(base: type) -> type | None:
    """``base`` with a ``get_output`` that also reads the step's events, made once per class."""
    if base in _TIMED_OUTPUT_CLASSES:
        return _TIMED_OUTPUT_CLASSES[base]

    def get_output(self: AsyncModelRunnerOutput) -> ModelRunnerOutput:
        result = super(cls, self).get_output()
        ring, step = self._ascend_step_timing
        timing = ring.read(step)
        if isinstance(result, AscendModelRunnerOutput):
            result.ascend_step_us = timing
        return result

    try:
        cls = type(f"_StepTimed{base.__name__}", (base,), {"get_output": get_output})
    except TypeError:
        cls = None  # type: ignore[assignment,misc]
    _TIMED_OUTPUT_CLASSES[base] = cls  # type: ignore[assignment]
    return cls


def attach_step_timing(
    async_output: AsyncModelRunnerOutput, ring: StepStageEventRing, step: _StepEvents | None
) -> bool:
    """Read the step's events after ``async_output.get_output()`` has waited for the step.

    The output is ready once the sampled tokens reached the host, which is
    after the compute stream passed every stage up to ``sampling``. The
    instance moves to a subclass of its own class whose ``get_output`` calls
    the original one and then fills ``ascend_step_us`` on its result. The
    instance stays free of reference cycles and keeps satisfying every
    ``isinstance`` check it satisfied before.
    """
    if step is None or not hasattr(type(async_output), "get_output"):
        return False
    if "get_output" in getattr(async_output, "__dict__", {}):
        return False  # an output with a get_output of its own is left alone
    cls = _timed_output_class(type(async_output))
    if cls is None:
        return False
    try:
        async_output._ascend_step_timing = (ring, step)
        async_output.__class__ = cls
    except Exception:
        return False
    return True


def make_step_timing(*, on_read: Callable[[StepUs, Any], None] | None = None) -> StepStageEventRing:
    """Ring bound to the NPU event API, or a disabled ring without that API."""
    try:
        import torch

        npu = torch.npu
        return StepStageEventRing(
            new_event=functools.partial(npu.Event, enable_timing=True),
            current_stream=npu.current_stream,
            capturing=npu.is_current_stream_capturing,
            on_read=on_read,
        )
    except Exception as exc:
        logger.warning("Ascend step stage timing is off: no NPU event API (%s)", exc)
        return StepStageEventRing(on_read=on_read)


def bind_forward_start(runner: Any, ring: StepStageEventRing) -> bool:
    """Record the forward boundary where the runner starts the target model.

    ``GPUModelRunner.execute_model`` calls ``self.step_timing.forward_start``
    right before the model runs. The collector is replaced by a subclass that
    keeps upstream behavior and marks the boundary there.
    """
    if StepTimingCollector is None:
        return False

    class _RingStepTiming(StepTimingCollector):
        def forward_start(self) -> None:
            super().forward_start()
            ring.mark(FORWARD_START)

    try:
        runner.step_timing = _RingStepTiming()
    except Exception:
        return False
    return True


def bind_logits_boundary(model_state: Any, ring: StepStageEventRing) -> None:
    """Mark the lm_head/sampling boundary once the step's sample logits exist.

    ``GPUModelRunner.sample`` asks ``model_state.compute_sample_logits`` for
    the logits and calls the sampler afterwards. The model-state object is a
    component of the runner, so its bound method is wrapped once per object.
    """
    if getattr(model_state, "_ascend_step_timing_bound", False):
        return
    try:
        original = model_state.compute_sample_logits

        @functools.wraps(original)
        def compute_sample_logits(hidden_states: Any) -> Any:
            logits = original(hidden_states)
            ring.mark(SAMPLING_START)
            return logits

        model_state.compute_sample_logits = compute_sample_logits
        model_state._ascend_step_timing_bound = True
    except Exception as exc:
        # Without this boundary lm_head and sampling stay None; the other
        # stages are still timed.
        ring.warn_once("logits_boundary", exc)


def is_step_timing_rank() -> bool:
    """True on TP rank 0, the rank whose model runner output reaches the engine."""
    try:
        from vllm.distributed.parallel_state import get_tp_group

        return get_tp_group().rank_in_group == 0
    except Exception:
        return False
