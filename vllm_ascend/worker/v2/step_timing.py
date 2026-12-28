# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Per-step device timing of the five execution stages of ``NPUModelRunner``.

On the TP rank 0 worker of the last pipeline stage every real step records a chain of NPU events on the compute
stream, one at each stage boundary; ``ascend_step_us`` holds the five stages of ``STAGE_NAMES`` (draft with MTP
only). A stage is ``None`` when its boundary was not recorded or its end event had not completed when the step
was read; the read never waits. Each step's ``ascend_step_us[4]`` reports ONLY that step's own draft duration
(never a previous step's draft); when a step's draft is still running at output time, its completion is polled
non-blockingly on later reads and backfilled to ``on_read`` under its original ``step.tag``. Nothing here raises
into inference: an unexpected error switches the ring off for the rest of the process with one warning, and later
steps report ``None``. A mandatory stage untimed for ``_EMPTY_READS_BEFORE_WARNING`` steps is reported once under
``ascend_diag_selfcheck``.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import math
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Any, Optional

from vllm.logger import logger
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

try:
    from vllm.v1.worker.gpu.async_utils import AsyncOutput, StepTimingCollector
except ImportError:  # pragma: no cover - a vLLM without the hook stays untimed
    StepTimingCollector = None  # type: ignore[assignment, misc]
    AsyncOutput = None  # type: ignore[assignment, misc]

STAGE_NAMES = ("prepare_inputs", "forward", "lm_head", "sampling", "draft")
# The base boundaries 0..5 keep their indices for compatibility; DRAFT_START (6) isolates speculator.propose()
# from non-draft work in sample_tokens(), and PREPARE_END (7) isolates prepare_inputs from kv_connector.pre_forward().
PREPARE_START, FORWARD_START, FORWARD_END, SAMPLING_START, SAMPLING_END, DRAFT_END = range(6)
DRAFT_START = 6
PREPARE_END = 7
NUM_BOUNDARIES = 8
# Idle events kept per boundary for reuse; a step that is read late never shares events with a newer one.
_RING_SLOTS = 4
# Start-up self-check: the stages every step has (batch-sharded sampling leaves lm_head and sampling untimed)
# and how many consecutive steps one of them may stay untimed before that is reported once.
_MANDATORY_STAGES = (0, 1)
_EMPTY_READS_BEFORE_WARNING = 5
_EMPTY_READS_WARNING = (
    "ascend_diag_selfcheck item=step.first_steps result=empty: the ring is on, but %s stayed untimed for %d "
    "consecutive steps; the forward_start hook or the event read has moved in this vLLM build (they stay untimed)"
)

StepUs = Optional[list[Optional[int]]]  # noqa: UP045
BackfilledDrafts = Optional[list[tuple[tuple[str, ...], int]]]  # noqa: UP045
_DATACLASS_KWARGS: dict[str, Any] = {"slots": True} if sys.version_info >= (3, 10) else {}
_MAX_BACKFILLED_DRAFTS = 64


@dataclass(**_DATACLASS_KWARGS)
class AscendModelRunnerOutput(ModelRunnerOutput):
    """Model runner output that carries the step's five device stage durations.

    ``ascend_step_us`` is ``None`` when the step was not timed (a rank that does not time, a dummy or
    profiling step, an ACLGraph capture, the timing off or tripped); one entry is ``None`` when its events
    had not completed when the step was read or the stage does not apply (``draft`` without MTP).
    ``ascend_backfilled_drafts`` carries ``(req_ids, draft_us)`` tuples for earlier steps whose delayed MTP
    draft completed after their own output was sent, so EngineCore credits each request's draft accurately.
    """

    ascend_step_us: StepUs = None
    ascend_backfilled_drafts: BackfilledDrafts = None

    @classmethod
    def from_output(
        cls,
        output: ModelRunnerOutput,
        ascend_step_us: StepUs,
        ascend_backfilled_drafts: BackfilledDrafts = None,
    ) -> AscendModelRunnerOutput:
        """A copy of ``output`` that carries ``ascend_step_us`` and any backfilled drafts."""
        values = {field.name: getattr(output, field.name) for field in fields(ModelRunnerOutput)}
        return cls(
            **values,
            ascend_step_us=ascend_step_us,
            ascend_backfilled_drafts=ascend_backfilled_drafts,
        )


@dataclass(**_DATACLASS_KWARGS)
class _StepEvents:
    """The event set of one step and the boundaries recorded on it."""

    events: list[Any]
    # Identifies the step for the consumers of the durations (the trace).
    tag: Any = None
    # Request IDs participating in this step so a delayed draft backfill reaches the right requests on EngineCore.
    req_ids: tuple[str, ...] = ()
    marks: int = 0
    # The boundaries whose event went back to the ring's pool already, one bit each: an event of a step is
    # returned once, however often the step is read or discarded.
    released: int = 0
    # The step's own draft duration once a read returned it: the same draft event is never reported twice.
    draft_reported: bool = False
    draft_us: int | None = None
    # First four stages buffered while DRAFT_END is still running so ``on_read`` emits ONE complete 5-stage row.
    head_us: list[int | None] | None = None
    published: bool = False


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
        self._new_event = new_event
        self._current_stream = current_stream
        self._capturing = capturing
        self._on_read = on_read
        self._num_event_sets = num_slots
        self._free_events: list[list[Any]] = [[] for _ in range(NUM_BOUNDARIES)]
        self._current: _StepEvents | None = None
        # Steps whose own draft was still running when their output was read. Their completion is polled
        # non-blockingly on subsequent reads, published once as a complete 5-stage row via ``on_read`` under
        # each step's OWN ``tag``, and collected for cross-process backfill to EngineCore via
        # ``AscendModelRunnerOutput.ascend_backfilled_drafts``.
        self._pending_drafts: list[_StepEvents] = []
        self._completed_backfills: list[tuple[tuple[str, ...], int]] = []
        # Consecutive steps each mandatory stage read without a duration; ``None`` once that was reported.
        self._empty_reads: list[int] | None = [0] * len(_MANDATORY_STAGES)

    @property
    def active(self) -> bool:
        """Whether a step is being timed right now."""
        return self._current is not None

    def begin_step(self, skip: bool = False, tag: Any = None, req_ids: Sequence[str] | None = None) -> None:
        """Start timing a step, unless ``skip`` marks a step that is never timed; ``tag`` travels with it.

        If a previous step was left untaken (e.g. a failed ``execute_model`` or bypassed ``sample_tokens``),
        its events are released so they never leak. A step that is not timed (a dummy or idle step, a capture)
        ends the interval of any unfinished pending drafts.
        """
        if self._current is not None:
            stale, self._current = self._current, None
            with contextlib.suppress(Exception):
                for boundary in range(NUM_BOUNDARIES):
                    self._release(stale, boundary)
        if not self.enabled:
            return
        try:
            if skip or self._capturing():
                # Events recorded inside an ACLGraph capture are no stream markers of a replayed step.
                self._drop_pending_drafts(flush_on_read=True)
                return
            events = [free.pop() if free else self._new_event() for free in self._free_events]
            self._current = _StepEvents(events, tag, tuple(req_ids) if req_ids else ())
        except Exception as exc:
            self.trip("begin_step", exc)

    def mark(self, boundary: int) -> None:
        """Record the event of ``boundary`` for the step being timed, at most once."""
        step = self._current
        if step is None or (step.marks >> boundary) & 1:
            return
        try:
            step.events[boundary].record(self._current_stream())
            step.marks |= 1 << boundary
        except Exception as exc:
            self.trip("mark", exc)

    def remark(self, boundary: int) -> None:
        """Re-record the event of ``boundary`` for the step being timed (e.g. advancing ``FORWARD_START``
        past synchronous ``kv_connector.pre_forward()``)."""
        step = self._current
        if step is None:
            return
        try:
            step.events[boundary].record(self._current_stream())
            step.marks |= 1 << boundary
        except Exception as exc:
            self.trip("mark", exc)

    def take_step(self) -> _StepEvents | None:
        """Detach the step being timed from the ring; the caller reads or discards it."""
        step, self._current = self._current, None
        return step

    def discard(self, step: _StepEvents | None) -> None:
        """Give up on ``step`` without reading its stages.

        The step belongs to an interval nothing else of is part of: unfinished pending drafts are given up
        with it, and every boundary of the step is returned when completed.
        """
        if step is not None:
            self._drop_pending_drafts(flush_on_read=True)
            for boundary in range(NUM_BOUNDARIES):
                self._release(step, boundary)

    def _emit_on_read(self, values: StepUs, tag: Any, label: str = "one step") -> None:
        if self._on_read is None:
            return
        try:
            self._on_read(values, tag)
        except Exception:
            logger.warning("Step stage timing could not publish %s", label, exc_info=True)

    def _record_backfill(self, req_ids: tuple[str, ...], draft_us: int) -> None:
        if not req_ids:
            return
        self._completed_backfills.append((req_ids, draft_us))
        if len(self._completed_backfills) > _MAX_BACKFILLED_DRAFTS:
            del self._completed_backfills[: len(self._completed_backfills) - _MAX_BACKFILLED_DRAFTS]

    def take_backfilled_drafts(self) -> BackfilledDrafts:
        """Pop completed delayed drafts ``[(req_ids, draft_us), ...]`` to carry back to EngineCore."""
        if not self._completed_backfills:
            return None
        drained, self._completed_backfills = self._completed_backfills, []
        return drained

    def read_with_backfills(
        self,
        step: _StepEvents | None,
        req_ids: Sequence[str] | None = None,
    ) -> tuple[StepUs, BackfilledDrafts]:
        """Read ``step``'s own five stages and pop any newly completed historical draft backfills."""
        step_us = self.read(step, req_ids=req_ids)
        return step_us, self.take_backfilled_drafts()

    def read(self, step: _StepEvents | None, req_ids: Sequence[str] | None = None) -> StepUs:
        """Read the five stages of ``step`` without waiting; a later ``read`` of it sees events that completed."""
        if step is None or not self.enabled:
            return None
        if req_ids and not step.req_ids:
            step.req_ids = tuple(req_ids)
        evicted_flushes: list[tuple[list[int | None], Any]] = []
        backfilled: list[tuple[list[int | None], Any, tuple[str, ...], int]] = []
        draft_pending = False
        try:
            prepare_end = PREPARE_END if (step.marks >> PREPARE_END) & 1 else FORWARD_START
            head: list[int | None] = [
                self._elapsed_us(step, PREPARE_START, prepare_end),
                self._elapsed_us(step, FORWARD_START, FORWARD_END),
                self._elapsed_us(step, FORWARD_END, SAMPLING_START),
                self._elapsed_us(step, SAMPLING_START, SAMPLING_END),
            ]
            own_draft = self._own_draft_us(step, evicted_flushes=evicted_flushes)
            values: list[int | None] = [*head, own_draft]
            draft_pending = bool((step.marks >> DRAFT_END) & 1) and not step.draft_reported
            if draft_pending:
                # Defer on_read emission until DRAFT_END completes (or is evicted/flushed) so Mode 2 trace
                # emits a SINGLE complete 5-column profile_stages line per step_key instead of two partials.
                step.head_us = list(head)
            # Poll earlier steps whose draft was still running at their own output time, without ever
            # attributing their draft to ``step``'s ``values[4]``.
            backfilled = self._drain_pending_drafts(exclude=step)
            for _full_values, _tag, pending_req_ids, draft_us in backfilled:
                self._record_backfill(pending_req_ids, draft_us)
            self._recycle(step)
        except Exception as exc:
            self.trip("read", exc)
            return None
        self._note_read(values)
        if self._on_read is not None:
            for flushed_values, evicted_tag in evicted_flushes:
                self._emit_on_read(flushed_values, evicted_tag, "one evicted step")
            for full_values, pending_tag, _req_ids, _draft_us in backfilled:
                self._emit_on_read(full_values, pending_tag, "one backfilled step")
            if not draft_pending and not step.published:
                step.published = True
                self._emit_on_read(values, step.tag, "one step")
        return values

    def drain_pending_drafts(self) -> list[tuple[int, Any]]:
        """Non-blockingly collect and publish any previously pending drafts that have now completed."""
        if not self.enabled or not self._pending_drafts:
            return []
        try:
            completed = self._drain_pending_drafts()
            for _full_values, _tag, pending_req_ids, draft_us in completed:
                self._record_backfill(pending_req_ids, draft_us)
        except Exception as exc:
            self.trip("drain_pending_drafts", exc)
            return []
        if self._on_read is not None:
            for full_values, pending_tag, _req_ids, _draft_us in completed:
                self._emit_on_read(full_values, pending_tag, "one backfilled step")
        return [(draft_us, pending_tag) for _full, pending_tag, _req_ids, draft_us in completed]

    def flush_pending_drafts(self) -> BackfilledDrafts:
        """Publish any completed pending drafts and flush remaining incomplete steps once (e.g. at shutdown)."""
        if not self._pending_drafts:
            return self.take_backfilled_drafts()
        if self.enabled:
            self.drain_pending_drafts()
        self._drop_pending_drafts(flush_on_read=True)
        return self.take_backfilled_drafts()

    def _note_read(self, values: StepUs) -> None:
        """Warn once when a mandatory stage stays untimed for ``_EMPTY_READS_BEFORE_WARNING`` consecutive steps."""
        if self._empty_reads is None:
            return
        counts = [
            count + 1 if values[stage] is None else 0 for stage, count in zip(_MANDATORY_STAGES, self._empty_reads)
        ]
        empty = [
            STAGE_NAMES[stage]
            for stage, count in zip(_MANDATORY_STAGES, counts)
            if count >= _EMPTY_READS_BEFORE_WARNING
        ]
        self._empty_reads = None if empty else counts
        if empty:
            logger.warning(_EMPTY_READS_WARNING, " and ".join(empty), _EMPTY_READS_BEFORE_WARNING)

    def span_us(self, step: _StepEvents, first: int, last: int) -> int | None:
        """Duration between two recorded boundaries of ``step``, or ``None`` if they did not complete."""
        try:
            return self._elapsed_us(step, first, last)
        except Exception as exc:
            self.trip("span", exc)
            return None

    @staticmethod
    def _draft_start_boundary(step: _StepEvents) -> int:
        return DRAFT_START if (step.marks >> DRAFT_START) & 1 else SAMPLING_END

    def _own_draft_us(
        self,
        step: _StepEvents,
        *,
        evicted_flushes: list[tuple[list[int | None], Any]] | None = None,
    ) -> int | None:
        """Return ``step``'s own draft duration when complete, else ``None`` (never another step's draft)."""
        if step.draft_reported:
            return step.draft_us  # a later read of the same step repeats its value
        if not ((step.marks >> DRAFT_END) & 1):
            return None
        own = self._elapsed_us(step, self._draft_start_boundary(step), DRAFT_END)
        if own is not None:
            step.draft_reported, step.draft_us = True, own
            if step in self._pending_drafts:
                self._pending_drafts = [s for s in self._pending_drafts if s is not step]
            return own
        # Still running on device: keep tracked until completed so it can be backfilled under its own tag.
        if step not in self._pending_drafts:
            max_pending = max(self._num_event_sets, 4)
            while len(self._pending_drafts) >= max_pending:
                evicted = self._pending_drafts.pop(0)
                if evicted_flushes is not None and evicted.head_us is not None and not evicted.published:
                    evicted.published = True
                    evicted_flushes.append(([*evicted.head_us, None], evicted.tag))
                self._release_draft_events(evicted)
            self._pending_drafts.append(step)
        return None

    def _drain_pending_drafts(
        self, exclude: _StepEvents | None = None
    ) -> list[tuple[list[int | None], Any, tuple[str, ...], int]]:
        """Collect all completed pending drafts (except ``exclude``) and return their draft events to the pool."""
        if not self._pending_drafts:
            return []
        completed: list[tuple[list[int | None], Any, tuple[str, ...], int]] = []
        still_pending: list[_StepEvents] = []
        for pending in self._pending_drafts:
            if pending is exclude:
                still_pending.append(pending)
                continue
            if pending.draft_reported:
                self._release_draft_events(pending)
                continue
            draft_val = self._elapsed_us(pending, self._draft_start_boundary(pending), DRAFT_END)
            if draft_val is not None:
                pending.draft_reported, pending.draft_us = True, draft_val
                self._release_draft_events(pending)
                head = list(pending.head_us) if pending.head_us is not None else [None, None, None, None]
                pending.published = True
                completed.append(([*head, draft_val], pending.tag, pending.req_ids, draft_val))
            else:
                still_pending.append(pending)
        self._pending_drafts = still_pending
        return completed

    def _release_draft_events(self, step: _StepEvents) -> None:
        self._release(step, SAMPLING_END)
        self._release(step, DRAFT_START)
        self._release(step, DRAFT_END)

    def _drop_pending_drafts(self, *, flush_on_read: bool = False) -> None:
        """Give up on any drafts still running; their completed events go back to the pool."""
        pending, self._pending_drafts = self._pending_drafts, []
        for item in pending:
            if flush_on_read and self._on_read is not None and item.head_us is not None and not item.published:
                item.published = True
                self._emit_on_read([*item.head_us, None], item.tag, "one dropped step")
            self._release_draft_events(item)

    def _recycle(self, step: _StepEvents) -> None:
        # Every completed non-draft event goes back to the pool; the two events of a draft that was not
        # reported yet stay with the step.
        for boundary in (PREPARE_START, PREPARE_END, FORWARD_START, FORWARD_END, SAMPLING_START):
            self._release(step, boundary)
        has_draft_start = bool((step.marks >> DRAFT_START) & 1)
        if step.draft_reported or not ((step.marks >> DRAFT_END) & 1):
            self._release_draft_events(step)
        elif has_draft_start:
            # Draft spans DRAFT_START..DRAFT_END, so SAMPLING_END is no longer needed by the pending draft.
            self._release(step, SAMPLING_END)
        else:
            # Legacy draft spans SAMPLING_END..DRAFT_END; DRAFT_START was unmarked and can return immediately.
            self._release(step, DRAFT_START)

    def _release(self, step: _StepEvents, boundary: int) -> None:
        # Each boundary of a step is returned once, however often the step is read or discarded: an event
        # returned twice would be handed to two steps, which would record it over each other. A boundary
        # whose event is still recording is not returned yet: it stays with the step, and a later read of
        # it (``get_output`` waited for the step by then) returns the event instead of losing it.
        if (step.released >> boundary) & 1:
            return
        free = self._free_events[boundary]
        if not (step.marks >> boundary) & 1 or step.events[boundary].query():
            step.released |= 1 << boundary
            if len(free) < self._num_event_sets:
                free.append(step.events[boundary])

    def _elapsed_us(self, step: _StepEvents, start: int, end: int) -> int | None:
        if not ((step.marks >> start) & 1 and (step.marks >> end) & 1):
            return None
        # Query first: elapsed_time on an incomplete event would wait for it.
        if not (step.events[end].query() and step.events[start].query()):
            return None
        ms = step.events[start].elapsed_time(step.events[end])
        # A duration is a finite, non-negative number; a boolean is not one (a device layer that returns
        # anything else leaves the stage untimed instead of tripping the timing of the process).
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms < 0:
            return None
        return int(round(ms * 1000))

    def trip(self, where: str, exc: Exception) -> None:
        """Switch the timing off for this process; the first error is logged once."""
        self.enabled = False
        self._current = None
        # The timing is off: pending drafts that cannot be queried now are dropped.
        with contextlib.suppress(Exception):
            self._drop_pending_drafts()
        if self.tripped is None:
            self.tripped = f"{where}: {type(exc).__name__}: {exc}"
            logger.warning(
                "Ascend step stage timing is switched off for this process after an error (%s); steps carry no "
                "stage timing from now on.",
                self.tripped,
            )


NO_STEP_TIMING = StepStageEventRing()
_TIMED_OUTPUT_CLASSES: dict[tuple[type, bool], type | None] = {}


def _timed_output_class(base: type, guarded: bool) -> type | None:
    """``base`` with a ``get_output`` that also reads the step's events, made once per class.

    With ``guarded`` the worker's fault-barrier class ``AscendAsyncOutput`` comes first in the method order:
    the original ``get_output`` runs behind the barrier and the events are read once it returned. The barrier
    guards ``AsyncOutput.get_output``, so it is mixed in around an ``AsyncOutput`` only, and never twice: a
    ``base`` that carries it already keeps it as it is (the same base twice is no valid method order). One
    class carries the barrier and the timing, so the worker makes no class of its own for a timed step.
    """
    if (base, guarded) not in _TIMED_OUTPUT_CLASSES:
        barrier = _fault_barrier_class() if guarded else None
        if barrier is not None and AsyncOutput is not None and not issubclass(base, AsyncOutput):
            barrier = None  # another async output has a get_output of its own class hierarchy
        # The barrier goes in front of the get_output of ``base`` unless ``base`` carries it already.
        guarded_here = barrier is not None and not issubclass(base, barrier)
        bases = (barrier, base) if guarded_here else (base,)

        def get_output(self: Any) -> ModelRunnerOutput:
            result = barrier.get_output(self) if guarded_here else super(cls, self).get_output()
            ring, step = self._ascend_step_timing
            try:
                if isinstance(result, AscendModelRunnerOutput):
                    req_ids = tuple(getattr(result, "req_ids", ()) or ())
                    result.ascend_step_us, result.ascend_backfilled_drafts = ring.read_with_backfills(
                        step, req_ids=req_ids
                    )
                elif isinstance(result, ModelRunnerOutput):
                    req_ids = tuple(getattr(result, "req_ids", ()) or ())
                    step_us, backfills = ring.read_with_backfills(step, req_ids=req_ids)
                    result = AscendModelRunnerOutput.from_output(result, step_us, backfills)
                else:
                    # The get_output of this output class returned something that is not the step output the
                    # runner timed: nothing can carry the stages of the step.
                    logger.warning_once(
                        "Ascend step stage timing discarded step: get_output() returned unexpected type %s.",
                        result.__class__.__qualname__,
                    )
                    ring.discard(step)
            except Exception as exc:
                ring.trip("get_output", exc)  # the timing never raises into the engine
            return result

        try:
            cls = type(f"Ascend{base.__name__}", bases, {"get_output": get_output})
        except TypeError:
            cls = None  # type: ignore[assignment,misc]
        _TIMED_OUTPUT_CLASSES[base, guarded] = cls
    return _TIMED_OUTPUT_CLASSES[base, guarded]


def _fault_barrier_class() -> type | None:
    """The class the worker re-classes an ``AsyncOutput`` to so ``get_output`` is guarded by the fault barrier."""
    try:
        from vllm_ascend.patch.worker.patch_async_output import AscendAsyncOutput

        return AscendAsyncOutput
    except Exception:
        return None


def attach_step_timing(
    async_output: AsyncModelRunnerOutput, ring: StepStageEventRing, step: _StepEvents | None, guarded: bool = False
) -> bool:
    """Read the step's events after ``async_output.get_output()`` has waited for the step.

    The output is ready once the sampled tokens reached the host, after the compute stream passed every stage
    up to ``sampling``. The instance moves to a subclass of its own class (``_timed_output_class``); it stays
    free of reference cycles and keeps satisfying every ``isinstance`` check it satisfied before.
    """
    if (
        step is None
        or not hasattr(type(async_output), "get_output")
        or "get_output" in getattr(async_output, "__dict__", {})
    ):
        return False  # nothing to time, or an output with a get_output of its own is left alone
    cls = _timed_output_class(type(async_output), guarded)
    if cls is None:
        return False
    try:
        async_output._ascend_step_timing = (ring, step)
        async_output.__class__ = cls
    except Exception:
        return False
    return True


_STEP_EXITS = (
    ("vllm_ascend.observability.ms_metrics.handlers.step_stage", "record_step_stage_handler", "the stage histograms"),
    ("vllm_ascend.trace", "record_step_stages", "the trace step stages"),
)
_bound_exits: list[tuple[str, Callable[[StepUs, Any], None]]] | None = None


def _bind_exits() -> list[tuple[str, Callable[[StepUs, Any], None]]]:
    """Import the exits of a step once; one this build does not have is reported then.

    The timing makes the binding when it is made, so the report (``step.publishers``) is in the start-up log
    and not delayed to the first step a worker reads.
    """
    global _bound_exits
    if _bound_exits is None:
        exits = []
        for module, name, what in _STEP_EXITS:
            try:
                exits.append((what, getattr(importlib.import_module(module), name)))
            except Exception:
                logger.warning(
                    "ascend_diag_selfcheck item=step.publishers result=missing: %s.%s cannot be imported in this "
                    "build; the step timing will not reach %s",
                    module,
                    name,
                    what,
                    exc_info=True,
                )
        _bound_exits = exits
    return _bound_exits


def publish_step(step_us: StepUs, step_key: Any = None) -> None:
    """Hand a read step to its exits; one that fails is reported once and never reaches inference."""
    for what, exit_ in _bind_exits():
        try:
            exit_(step_us, step_key)
        except Exception as exc:
            logger.warning_once("Step stage timing could not record %s (%s)", what, type(exc).__name__)


def make_step_timing(runner: Any) -> StepStageEventRing:
    """A ring bound to the NPU event API and to the forward boundary of ``runner``, or a disabled ring."""
    try:
        import torch

        npu = torch.npu
        ring = StepStageEventRing(
            new_event=functools.partial(npu.Event, enable_timing=True),
            current_stream=npu.current_stream,
            capturing=npu.is_current_stream_capturing,
            on_read=publish_step,
        )
    except Exception as exc:
        logger.warning("Ascend step stage timing is off: no NPU event API (%s)", exc)
        return NO_STEP_TIMING
    # The exits are probed now, at start-up, so their self-check is in the start-up log.
    _bind_exits()
    if bind_forward_start(runner, ring):
        return ring
    logger.warning("Ascend step stage timing is off: the vLLM model runner has no forward_start hook")
    return NO_STEP_TIMING


def bind_forward_start(runner: Any, ring: StepStageEventRing) -> bool:
    """Record the forward boundary where the runner starts the target model.

    ``GPUModelRunner.execute_model`` calls ``self.step_timing.forward_start`` right before the model runs;
    the collector is replaced by a subclass that keeps that call and marks the boundary there.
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
    """Mark the lm_head/sampling boundary after ``model_state.compute_sample_logits`` returned the logits.

    ``GPUModelRunner.sample`` asks the model state for the sample logits and calls the sampler afterwards.
    The bound method is wrapped once per object; without this boundary lm_head and sampling stay ``None``.
    A model state whose hook cannot be replaced is marked as tried on its first failure: ``sample`` binds
    on every step, and the hot path of a step must not run the failing binding again. A state that takes
    the hook but no other attribute (a slotted one without the mark) keeps the mark on the wrapper itself,
    which the next binding reads back instead of stacking another wrap on the first.
    """
    if getattr(model_state, "_ascend_step_timing_bound", False):
        return
    try:
        original = model_state.compute_sample_logits
        if getattr(original, "_ascend_step_timing_bound", False):
            return  # the state cannot hold the mark, but its hook is wrapped already

        @functools.wraps(original)
        def compute_sample_logits(hidden_states: Any) -> Any:
            logits = original(hidden_states)
            ring.mark(SAMPLING_START)
            return logits

        compute_sample_logits._ascend_step_timing_bound = True  # the mark travels with the wrapper
        model_state.compute_sample_logits = compute_sample_logits
        model_state._ascend_step_timing_bound = True
    except Exception as exc:
        # The state is marked as tried even when the binding failed, when it accepts the mark: a model
        # state that refuses every attribute cannot be marked and is tried (and reported) again.
        with contextlib.suppress(Exception):
            model_state._ascend_step_timing_bound = True
        logger.warning_once(
            "Ascend step stage timing cannot time every stage (logits_boundary: %s: %s); the affected stages stay "
            "untimed.",
            type(exc).__name__,
            exc,
        )


def find_output_holder(output: Any, max_depth: int = 8) -> tuple[Any, str, ModelRunnerOutput] | None:
    """Locate the holder object and attribute storing ``ModelRunnerOutput`` across async wrapper chains.

    Handles both ``AsyncOutput.model_runner_output`` (vLLM v0.35.0) and ``AsyncKVChecksumOutput.output``
    (vLLM v0.36.0+), including nested ``AsyncModelRunnerOutput`` wrappers.
    """
    seen: set[int] = set()
    curr = output
    for _ in range(max_depth):
        if curr is None or id(curr) in seen:
            return None
        seen.add(id(curr))
        for attr in ("model_runner_output", "output"):
            inner = getattr(curr, attr, None)
            if isinstance(inner, ModelRunnerOutput):
                return curr, attr, inner
        next_curr = None
        for attr in ("output", "model_runner_output"):
            candidate = getattr(curr, attr, None)
            if candidate is not None and candidate is not curr and hasattr(candidate, "get_output"):
                next_curr = candidate
                break
        if next_curr is None:
            return None
        curr = next_curr
    return None


def bind_kv_connector_boundaries(kv_connector: Any, ring: StepStageEventRing) -> None:
    """Tighten ``prepare_inputs`` and ``forward`` around ``kv_connector.pre_forward`` / ``finish_forward``.

    ``GPUModelRunner.execute_model`` invokes ``kv_connector.pre_forward()`` AFTER ``step_timing.forward_start()``
    and BEFORE the model forward, and ``kv_connector.finish_forward()`` immediately AFTER the model forward.
    Marking ``PREPARE_END`` before ``pre_forward``, advancing ``FORWARD_START`` after ``pre_forward``, and marking
    ``FORWARD_END`` before ``finish_forward`` prevents synchronous KV loading from inflating ``forward`` or
    ``prepare_inputs``.
    """
    if kv_connector is None or getattr(kv_connector, "_ascend_step_timing_bound", False) is True:
        return
    try:
        orig_pre = getattr(kv_connector, "pre_forward", None)
        orig_finish = getattr(kv_connector, "finish_forward", None)
        if callable(orig_pre) and getattr(orig_pre, "_ascend_step_timing_bound", False) is not True:

            @functools.wraps(orig_pre)
            def pre_forward(*args: Any, **kwargs: Any) -> Any:
                ring.mark(PREPARE_END)
                result = orig_pre(*args, **kwargs)
                ring.remark(FORWARD_START)
                return result

            pre_forward._ascend_step_timing_bound = True  # type: ignore[attr-defined]
            kv_connector.pre_forward = pre_forward
        if callable(orig_finish) and getattr(orig_finish, "_ascend_step_timing_bound", False) is not True:

            @functools.wraps(orig_finish)
            def finish_forward(*args: Any, **kwargs: Any) -> Any:
                ring.mark(FORWARD_END)
                return orig_finish(*args, **kwargs)

            finish_forward._ascend_step_timing_bound = True  # type: ignore[attr-defined]
            kv_connector.finish_forward = finish_forward
        with contextlib.suppress(Exception):
            kv_connector._ascend_step_timing_bound = True
    except Exception as exc:
        with contextlib.suppress(Exception):
            kv_connector._ascend_step_timing_bound = True
        logger.warning_once(
            "Ascend step stage timing could not bind kv_connector boundaries (%s: %s).",
            type(exc).__name__,
            exc,
        )


def resolve_step_tag(scheduler_output: Any, owner: Any = None) -> Any:
    """Resolve the step tag carried to trace exits, falling back to content fingerprint if IPC stripped it."""
    tag = getattr(scheduler_output, "engine_core_str", None)
    if tag:
        return tag
    if os.getenv("VLLM_ASCEND_TRACE", "0").strip().lower() in ("1", "true", "on", "yes"):
        with contextlib.suppress(Exception):
            from vllm_ascend.trace.hooks import step_key_for

            return step_key_for(scheduler_output, owner=owner)
    return None


def resolve_step_req_ids(scheduler_output: Any) -> tuple[str, ...]:
    """Extract the scheduled request IDs from ``scheduler_output`` for delayed draft backfill attribution."""
    num_sched = getattr(scheduler_output, "num_scheduled_tokens", None)
    if isinstance(num_sched, dict) and num_sched:
        return tuple(num_sched.keys())
    req_ids: list[str] = []
    for req in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
        rid = getattr(req, "req_id", None) or getattr(req, "request_id", None)
        if rid is not None:
            req_ids.append(rid)
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is not None:
        req_ids.extend(getattr(cached, "req_ids", None) or ())
    return tuple(req_ids)


def is_step_timing_rank() -> bool:
    """True on TP rank 0, the rank whose model runner output reaches the engine."""
    try:
        from vllm.distributed.parallel_state import get_tp_group

        return get_tp_group().rank_in_group == 0
    except Exception:
        return False
