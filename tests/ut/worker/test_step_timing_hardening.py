"""Hardening of the step stage timing after the adversarial review of issue #42 (batch F1).

Every test here failed on ``build/servingbench-diag`` @ f3473b508d and passes with the fixes of that batch:

* the lm_head/sampling boundary is bound when the model state exists (at the end of ``load_model``), not in
  ``__init__``, where the upstream ``GPUModelRunner`` has no ``model_state`` yet;
* an event of a step goes back to the pool of the ring once, however often the step is read or discarded;
* the draft a step left running does not cross an interval without a timed step (a dummy step, a capture, a trip);
* a duration that is not a finite non-negative number leaves its stage ``None`` and the ring on;
* the timed output class takes the fault barrier once and only around an ``AsyncOutput``; its ``get_output``
  never raises into inference; the worker leaves the class of an output that got one of its own alone;
* the exits of a step are bound when the timing is made, so their self-check is in the start-up log.

The runner and device helpers are those of ``test_step_stage_timing``.
"""

import json
import logging
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.config.offload import OffloadConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from tests.ut.worker.test_step_stage_timing import (
    _DEVICE,
    _AsyncOutput,
    _event_us,
    _FakeEvent,
    _load_model,
    _make_runner,
    _read_at_output_time,
    _record_step,
    _ring,
    _run_step,
    _same_events,
    _timed_runner,
    upstream_model_execution_patches,
)
from vllm_ascend.ascend_config import FinegrainedTPConfig
from vllm_ascend.worker.v2 import step_timing as st
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@pytest.fixture(autouse=True)
def _device():
    _DEVICE.reset()
    yield
    _DEVICE.reset()


@pytest.fixture
def upstream_model_execution():
    """The upstream bodies and the device layer the runner tests replace, as in ``test_step_stage_timing``."""
    with upstream_model_execution_patches():
        yield


# ---- the lm_head/sampling boundary is bound when the model state exists --------------------------------------


def _upstream_init(self, vllm_config, device):
    """What ``GPUModelRunner.__init__`` of vLLM v0.35.0 leaves on the runner that ``NPUModelRunner.__init__`` reads,
    reduced to what that init needs (the stand-in of ``test_model_runner_v2.py``). Like upstream, it creates no
    ``model_state``: that is what ``load_model`` does."""
    self.vllm_config = vllm_config
    self.device = device
    self.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.NONE, mode=SimpleNamespace(), has_full_cudagraphs=lambda: False
    )
    self.model_config = SimpleNamespace(enforce_eager=True, architecture="Qwen3_5ForConditionalGeneration")
    self.speculative_config = None
    self.use_pp = False
    self.is_last_pp_rank = True
    self.pp_handler = None
    self.max_num_reqs = 2
    self.max_model_len = 32
    self.max_num_tokens = 8
    self.num_speculative_steps = 0
    vllm_config.num_spec_tokens_for_verification = 0
    self.vocab_size = 16
    self.dtype = torch.float16
    self.req_states = object()
    self.input_buffers = object()
    self.speculator = None
    self.prompt_logprobs_worker = None
    self.execute_model_state = None
    self.is_pooling_model = False


def _init_runner(monkeypatch, ring):
    """A runner through the real ``NPUModelRunner.__init__``, on the rank that times, with the fake-device ``ring``."""
    monkeypatch.setattr(st, "is_step_timing_rank", lambda: True)
    monkeypatch.setattr(st, "make_step_timing", lambda runner: ring)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=False, pipeline_parallel_size=1, enable_fault_tolerance=False),
        offload_config=OffloadConfig(),
    )
    ascend_config = SimpleNamespace(
        eplb_config=SimpleNamespace(load_collection_phase="all"),
        dump_config_path=None,
        finegrained_tp_config=FinegrainedTPConfig(
            oproj_tensor_parallel_size=0,
            lmhead_tensor_parallel_size=0,
            embedding_tensor_parallel_size=0,
            mlp_tensor_parallel_size=0,
        ),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        enable_step_stage_timing=True,
    )
    with (
        patch("vllm_ascend.worker.v2.model_runner.get_ascend_config", return_value=ascend_config),
        patch("vllm_ascend.worker.v2.model_runner.set_potential_max_tokens"),
        patch("vllm_ascend.worker.v2.model_runner.resolve_spec_pp_support", return_value=None),
        patch("vllm_ascend.worker.v2.model_runner.torch_cuda_wrapper", return_value=nullcontext()),
        patch.object(GPUModelRunner, "__init__", _upstream_init),
        patch("vllm_ascend.worker.v2.model_runner.AscendEPLBController", return_value="eplb"),
        patch("vllm_ascend.worker.v2.model_runner.AscendRequestState", return_value="req"),
        patch("vllm_ascend.worker.v2.model_runner.AscendInputBuffers", return_value="buf"),
        patch("vllm_ascend.worker.v2.model_runner.set_cos_and_sin"),
        patch("vllm_ascend.worker.v2.model_runner.set_mc2_tokens_capacity"),
        patch("vllm_ascend.worker.v2.model_runner.set_mc2_mask"),
        patch(
            "vllm_ascend.worker.v2.model_runner.breakable_cudagraph.is_breakable_cudagraph_enabled",
            return_value=False,
        ),
        patch("torch.npu.Event", return_value="event"),
        patch("torch.npu.Stream", return_value="stream"),
        patch("torch.empty", return_value=torch.zeros(2, dtype=torch.int32)),
        patch(
            "vllm_ascend.observability.runtime_guard.processor.RuntimeGuardProcessor.bind",
            return_value=MagicMock(name="runtime_guard"),
        ),
    ):
        runner = NPUModelRunner(vllm_config, torch.device("cpu"))
    # What the patched make_step_timing does, and a KVPP runtime that needs no device.
    st.bind_forward_start(runner, ring)
    runner.kvpp = SimpleNamespace(complete_forward=lambda: None)
    return runner


def test_a_runner_made_by_init_times_lm_head_and_sampling_after_load_model(monkeypatch):
    """The lifecycle of a worker: ``__init__`` (no ``model_state``), ``load_model`` (the model state is created),
    steps. On the baseline ``__init__`` bound the boundary to a ``model_state`` that did not exist: the binding
    failed, was reported once, and every later step left ``lm_head`` and ``sampling`` ``None``."""
    ring = _ring()
    runner = _init_runner(monkeypatch, ring)

    assert runner._step_ring is ring and ring.enabled is True
    assert not hasattr(runner, "model_state")  # as the upstream init leaves the runner

    _load_model(runner)
    assert getattr(runner.model_state.compute_sample_logits, "__wrapped__", None) is not None

    with upstream_model_execution_patches():
        output = _run_step(runner)
    _DEVICE.complete_to(_DEVICE.enqueue_us)

    assert output.get_output().ascend_step_us[2:4] == pytest.approx([0, 0], abs=1)  # both boundaries recorded


def test_sample_binds_a_model_state_that_appeared_after_load_model(upstream_model_execution):
    """A sleep and wake-up creates a new model state without going through ``load_model`` again. The boundary
    wrapper of the old one is gone with it; ``sample`` binds the new one, once."""
    runner = _timed_runner({})
    runner.model_state = SimpleNamespace(
        finish_execution=Mock(), compute_sample_logits=lambda hidden: "logits", created_by="wake-up"
    )

    first_step = _run_step(runner)
    _DEVICE.complete_to(_DEVICE.enqueue_us)
    bound = runner.model_state.compute_sample_logits
    second_step = _run_step(runner)
    _DEVICE.complete_to(_DEVICE.enqueue_us)

    assert first_step.get_output().ascend_step_us[2:4] == pytest.approx([0, 0], abs=1)
    assert second_step.get_output().ascend_step_us[2:4] == pytest.approx([0, 0], abs=1)
    # The wrapper of the first step is the one of the second: the second step wrapped nothing around it.
    assert runner.model_state.compute_sample_logits is bound
    assert not hasattr(bound.__wrapped__, "__wrapped__")


def test_a_disabled_ring_binds_nothing_on_load_model():
    """A rank that does not time keeps the model state's ``compute_sample_logits`` as it is."""
    runner = _make_runner(ring=st.StepStageEventRing())

    _load_model(runner)

    assert not hasattr(runner.model_state.compute_sample_logits, "__wrapped__")


def test_a_model_state_that_cannot_be_bound_is_marked_and_not_bound_again_every_step(caplog):
    """``sample()`` binds the boundary of a model state that appeared since ``load_model``, on every
    step. A state whose hook cannot be read raised on every step of the hot path; the first failure now
    marks the state as tried and the steps after it stop there. The warning of the failure is still
    logged once."""
    import vllm.logger as logger_module

    class _NoHook:
        """A model state without the hook the boundary needs; it counts every lookup of it."""

        looks = 0

        @property
        def compute_sample_logits(self):
            _NoHook.looks += 1
            raise AttributeError("no such hook in this vLLM build")

    state = _NoHook()
    ring = _ring()
    logger_module._print_warning_once.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger="vllm"):
            st.bind_logits_boundary(state, ring)  # the first step
            st.bind_logits_boundary(state, ring)  # every step after it
    finally:
        logger_module._print_warning_once.cache_clear()

    assert _NoHook.looks == 1  # the steps after the first did not read the hook again
    assert state._ascend_step_timing_bound is True
    warnings = [record for record in caplog.records if "cannot time every stage" in record.getMessage()]
    assert len(warnings) == 1


def test_a_slotted_model_state_is_bound_once_whatever_it_cannot_remember():
    """``sample()`` binds the boundary on every step. A state that takes the hook but no other attribute
    (``__slots__`` without the mark's) could not be marked as bound: every step wrapped the wrapped hook
    again, and the wraps stacked deeper with every step until the stack overflowed."""
    import vllm.logger as logger_module

    class _Slotted:
        __slots__ = ("compute_sample_logits",)

        def __init__(self):
            self.compute_sample_logits = self._compute

        def _compute(self, hidden_states):
            return hidden_states

    state = _Slotted()
    ring = _ring()
    logger_module._print_warning_once.cache_clear()
    try:
        st.bind_logits_boundary(state, ring)  # the first step
        first_bound = state.compute_sample_logits

        for _ in range(20):  # every step after it
            st.bind_logits_boundary(state, ring)
            assert state.compute_sample_logits is first_bound  # no second wrap on the first
    finally:
        logger_module._print_warning_once.cache_clear()

    with pytest.raises(AttributeError):
        state._ascend_step_timing_bound = True  # the state cannot hold the mark: only the hook does
    assert first_bound._ascend_step_timing_bound is True


# ---- the event pool ------------------------------------------------------------------------------------------


def _assert_no_event_twice(ring):
    for free in ring._free_events:
        assert len({id(event) for event in free}) == len(free)


def test_an_event_returns_to_the_pool_once_how_often_its_step_is_read():
    """A step may be read again (a later read sees events that completed late) and discarded afterwards. Each
    of its events must return to the pool once: on the baseline the second read returned them again, and two
    later steps then recorded the same ``Event`` and read each other's durations."""
    ring = _ring()
    first = _record_step(ring, [100.0, 5000.0, 200.0, 300.0, 800.0])
    _DEVICE.complete_to(_event_us(first, st.DRAFT_END))

    assert ring.read(first) == pytest.approx([100, 5000, 200, 300, 800], abs=1)
    assert ring.read(first) == pytest.approx([100, 5000, 200, 300, 800], abs=1)
    ring.discard(first)

    _assert_no_event_twice(ring)
    second = _record_step(ring, [1.0] * 5)
    third = _record_step(ring, [2.0] * 5)
    assert not _same_events(second, third)
    assert not any(event in third.events for event in second.events)


def test_a_discarded_step_returns_its_events_once():
    ring = _ring()
    first = _record_step(ring, [1.0] * 5)
    _DEVICE.complete_to(_event_us(first, st.DRAFT_END))

    ring.discard(first)
    ring.discard(first)

    _assert_no_event_twice(ring)
    second = _record_step(ring, [2.0] * 5)
    third = _record_step(ring, [3.0] * 5)
    assert not any(event in third.events for event in second.events)


def test_a_step_read_again_after_the_draft_completed_reports_the_draft_once():
    """The repeated read keeps its values and reports the draft it first left running, without returning an
    event twice."""
    ring = _ring()
    step = _record_step(ring, [1.0, 2.0, 3.0, 4.0, 500.0])
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
    assert ring.read(step) == pytest.approx([1, 2, 3, 4, None], abs=1)  # the draft still runs

    _DEVICE.complete_to(_event_us(step, st.DRAFT_END))
    assert ring.read(step) == pytest.approx([1, 2, 3, 4, 500], abs=1)
    _assert_no_event_twice(ring)


def test_the_draft_a_step_left_running_is_given_up_with_a_discarded_step():
    """A step that is never read (its output is not one the engine consumes) ends the interval of the draft
    the step before left running. On the baseline the discard left the draft pending: the events of it were
    handed to a step of a later interval and its duration was reported as that step's draft."""
    ring = _ring()
    assert _read_at_output_time(ring, [1.0, 2.0, 3.0, 4.0, 500.0]) == pytest.approx([1, 2, 3, 4, None], abs=1)
    pending = ring._pending_draft
    assert pending is not None

    discarded = _record_step(ring, [10.0, 20.0, 30.0, 40.0], with_draft=False)
    _DEVICE.complete_to(_event_us(discarded, st.SAMPLING_END))
    ring.discard(discarded)

    assert ring._pending_draft is None
    # The draft of the step before, complete by now, went back with the step, and nothing is pooled twice.
    assert pending.events[st.SAMPLING_END] in ring._free_events[st.SAMPLING_END]
    assert pending.events[st.DRAFT_END] in ring._free_events[st.DRAFT_END]
    assert all(event in free for free, event in zip(ring._free_events, discarded.events))
    _assert_no_event_twice(ring)
    # The next step reports its own draft or none, never the 500 us of the discarded interval.
    assert _read_at_output_time(ring, [10.0, 20.0, 30.0, 40.0, 700.0]) == pytest.approx([10, 20, 30, 40, None], abs=1)
    _assert_no_event_twice(ring)


def test_an_incomplete_event_of_a_read_step_is_returned_by_a_later_read_not_lost():
    """The read of a step does not wait: an event that was still recording when the step was read stays
    with the step, and a later read of it returns it to the pool. On the baseline the first read marked
    the boundary as returned although the event was not, and the event was lost: every later step made
    a new one."""
    ring = _ring(num_slots=1)
    step = _record_step(ring, [100.0, 5000.0, 200.0, 300.0, 800.0])

    assert ring.read(step) == [None] * 5  # nothing completed: every stage is untimed
    # The event of the prepare start completed the moment it was recorded; the others stay with the step.
    assert all(event not in free for free, event in zip(ring._free_events[1:], step.events[1:]))

    _DEVICE.complete_to(_event_us(step, st.DRAFT_END))
    ring.read(step)  # the same step again, its events completed by now

    assert all(event in free for free, event in zip(ring._free_events, step.events))
    second = _record_step(ring, [1.0] * 5)
    assert _same_events(second, step)  # the events of the first step, returned by its later read


# ---- the draft a step left running ----------------------------------------------------------------------------


@pytest.mark.parametrize("interval", ["skipped step", "capture", "trip"])
def test_the_draft_a_step_left_running_does_not_cross_an_interval_without_a_timed_step(interval):
    """The draft of a step that still ran when its output was read is reported with the next step, as its
    own duration was not complete yet. When no timed step follows at once (a dummy or idle step, an ACL graph
    capture, or the timing tripping), the draft belongs to an interval the next step is not part of: it is
    dropped there, with its events returned, instead of being reported as the draft of that later step."""
    ring = _ring()
    assert _read_at_output_time(ring, [1.0, 2.0, 3.0, 4.0, 500.0]) == pytest.approx([1, 2, 3, 4, None], abs=1)
    pending = ring._pending_draft
    assert pending is not None
    assert pending.events[st.DRAFT_END] not in ring._free_events[st.DRAFT_END]

    if interval == "skipped step":
        ring.begin_step(skip=True)
    elif interval == "capture":
        _DEVICE.capturing = True
        ring.begin_step()
        _DEVICE.capturing = False
    else:
        ring.trip("test", RuntimeError("device error"))

    assert ring._pending_draft is None
    # The event of the sampling end completed and is back in the pool; the draft event, still running, is
    # given up with the draft: nobody reports it, however long the device takes to finish it.
    assert pending.events[st.SAMPLING_END] in ring._free_events[st.SAMPLING_END]
    _DEVICE.complete_to(_DEVICE.enqueue_us)
    assert pending.events[st.DRAFT_END] not in ring._free_events[st.DRAFT_END]
    if interval == "trip":
        assert ring.enabled is False  # nothing is timed any more, so no later step reports the draft
        return
    # The next step reports its own draft or none, never the 500 us of the step before the interval.
    assert _read_at_output_time(ring, [10.0, 20.0, 30.0, 40.0, 700.0]) == pytest.approx([10, 20, 30, 40, None], abs=1)


# ---- durations that are not durations ------------------------------------------------------------------------


def _ring_with_elapsed(elapsed):
    class _OddEvent(_FakeEvent):
        def elapsed_time(self, end_event):
            return elapsed

    return _ring(new_event=_OddEvent)


@pytest.mark.parametrize("elapsed", [True, False, None, "1.0", object()])
def test_a_duration_that_is_no_number_leaves_the_stage_none_and_the_ring_on(elapsed):
    """``Event.elapsed_time`` of a broken or stand-in device layer may return anything. A boolean is a number
    to ``round`` and made a 1000 us stage out of ``True``; anything ``math.isfinite`` rejects tripped the ring,
    which switched the timing of the whole process off for one odd value."""
    ring = _ring_with_elapsed(elapsed)
    step = _record_step(ring, [1.0] * 5)
    _DEVICE.complete_to(_event_us(step, st.DRAFT_END))

    assert ring.read(step) == [None] * 5
    assert ring.enabled is True and ring.tripped is None


@pytest.mark.parametrize("elapsed", [float("nan"), float("inf"), -1.0])
def test_a_duration_outside_the_finite_non_negative_range_is_none(elapsed):
    ring = _ring_with_elapsed(elapsed)
    step = _record_step(ring, [1.0] * 5)
    _DEVICE.complete_to(_event_us(step, st.DRAFT_END))

    assert ring.read(step) == [None] * 5
    assert ring.enabled is True and ring.tripped is None


# ---- the timed output class and the fault barrier -------------------------------------------------------------


def _barrier_class():
    """The fault barrier class the worker re-classes an async output with."""
    from vllm_ascend.patch.worker.patch_async_output import AscendAsyncOutput

    return AscendAsyncOutput


def test_a_base_that_carries_the_barrier_already_does_not_get_it_a_second_time():
    """``(AscendAsyncOutput, base)`` with a ``base`` that is an ``AscendAsyncOutput`` itself is no valid method
    resolution order. The baseline caught the ``TypeError`` and attached nothing, so the step of such an output
    was never read."""
    barrier = _barrier_class()

    class _AlreadyGuarded(barrier):
        def __init__(self, model_runner_output):
            self.model_runner_output = model_runner_output

        def get_output(self):
            return self.model_runner_output

    ring = _ring()
    step = _record_step(ring, [10.0, 20.0, 30.0, 40.0, 50.0], with_draft=False)
    output = _AlreadyGuarded(st.AscendModelRunnerOutput.from_output(ModelRunnerOutput(req_ids=[]), None))

    assert st.attach_step_timing(output, ring, step, guarded=True) is True
    assert type(output).__mro__.count(barrier) == 1
    assert issubclass(type(output), _AlreadyGuarded)
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
    assert output.get_output().ascend_step_us == pytest.approx([10, 20, 30, 40, None], abs=1)


def test_the_barrier_is_mixed_in_only_around_an_async_output():
    """``guarded`` asks for the barrier around ``AsyncOutput.get_output``. An async output of another class (the
    pooling output, or the stand-in of these tests) keeps a ``get_output`` of its own class hierarchy: the
    barrier is not put around it."""
    ring = _ring()
    step = _record_step(ring, [1.0] * 5, with_draft=False)
    output = _AsyncOutput(st.AscendModelRunnerOutput.from_output(ModelRunnerOutput(req_ids=[]), None))

    assert st.attach_step_timing(output, ring, step, guarded=True) is True
    assert _barrier_class() not in type(output).__mro__
    assert type(output).__mro__[1] is _AsyncOutput
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
    assert output.get_output().ascend_step_us == pytest.approx([1, 1, 1, 1, None], abs=1)


def test_an_output_whose_get_output_returns_no_step_output_raises_nothing():
    """The timed ``get_output`` wrote ``ascend_step_us`` onto whatever the upstream ``get_output`` returned.
    An output whose ``get_output`` returns something else raised an ``AttributeError`` into the engine."""

    class _Foreign(_AsyncOutput):
        def get_output(self):
            return SimpleNamespace(not_a="step output")

    ring = _ring()
    step = _record_step(ring, [1.0] * 5, with_draft=False)
    output = _Foreign(None)

    assert st.attach_step_timing(output, ring, step, guarded=False) is True
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
    assert output.get_output() == SimpleNamespace(not_a="step output")
    assert all(len(free) == 1 for free in ring._free_events)  # the step was given up and its events returned
    assert ring.enabled is True and ring.tripped is None


def test_an_output_that_refuses_the_step_field_trips_the_ring_and_returns_its_result(caplog):
    """An exception while the step is read must not reach the engine: the result is returned as it is and the
    ring is switched off with one warning."""

    class _RefusingStep(st.AscendModelRunnerOutput):
        """A step output whose step field cannot be written after the object was made."""

        def __init__(self):
            object.__setattr__(self, "ascend_step_us", None)

        def __setattr__(self, name, value):
            if name == "ascend_step_us":
                raise AttributeError("the step field of this output is read-only")
            object.__setattr__(self, name, value)

    class _Refusing(_AsyncOutput):
        def get_output(self):
            return _RefusingStep()

    ring = _ring()
    step = _record_step(ring, [1.0] * 5, with_draft=False)
    output = _Refusing(None)
    assert st.attach_step_timing(output, ring, step, guarded=False) is True

    with caplog.at_level(logging.WARNING, logger="vllm"):
        result = output.get_output()

    assert isinstance(result, _RefusingStep)
    assert ring.enabled is False and ring.tripped is not None and ring.tripped.startswith("get_output")
    warnings = [r for r in caplog.records if "step stage timing is switched off" in r.getMessage()]
    assert len(warnings) == 1


# ---- the worker and a subclassed output ----------------------------------------------------------------------


def test_the_worker_leaves_the_class_of_a_subclassed_output_alone():
    """``Worker.sample_tokens`` re-classes a plain ``AsyncOutput`` with the fault barrier. An output whose class
    was already given a ``get_output`` of its own (the class the step timing makes) keeps that class: on the
    baseline the worker overwrote it and the step's events were never read."""
    repo_root = Path(__file__).resolve().parents[3]
    probe = subprocess.run(
        [sys.executable, "-m", "tests.ut.worker.step_timing_fault_tolerance_probe"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    # The probe prints one JSON line per configuration; the lines are taken from the end, because the
    # process of a real device prints its own lines to stdout first.
    lines = probe.stdout.splitlines()
    assert len(lines) >= 4
    subclassed = json.loads(lines[-2])

    assert subclassed["is_barrier_class"] is False  # the class is the one the step timing made
    assert subclassed["own_get_output"] is True
    assert subclassed["step_us"] == pytest.approx([100, 5000, 0, None, None], abs=1)


# ---- the exits of a step are bound when the timing is made -----------------------------------------------------


def test_making_the_timing_binds_the_exits_of_a_step_and_reports_a_missing_one(monkeypatch, caplog):
    """The exits (the stage histograms and the trace) were imported with the first step a worker read. A
    worker that reads no step, or whose first step comes minutes later, showed the self-check of its exits
    late or never; it belongs to the start-up log, so the exits are bound when the timing is made."""
    missing = ("no.such.publisher", "record_nothing", "the nothing")
    monkeypatch.setattr(st, "_STEP_EXITS", (*st._STEP_EXITS, missing))
    monkeypatch.setattr(st, "_bound_exits", None)

    with caplog.at_level(logging.WARNING, logger="vllm"):
        ring = st.make_step_timing(SimpleNamespace())

    assert ring.enabled is True
    assert st._bound_exits is not None and len(st._bound_exits) == len(st._STEP_EXITS) - 1
    assert [record.getMessage() for record in caplog.records] == [
        "ascend_diag_selfcheck item=step.publishers result=missing: no.such.publisher.record_nothing cannot be "
        "imported in this build; the step timing will not reach the nothing"
    ]


def test_step_us_type_alias_uses_typing_optional_for_py39_compat():
    """[P1-5] Runtime type alias StepUs must not use Python 3.10+ ``|`` union syntax."""
    import typing

    assert typing.get_origin(st.StepUs) is typing.Union


def test_lmhead_tp_marks_sampling_start_before_apply_grammar_bitmask():
    """[P2] Under lmhead_tp_enable(), SAMPLING_START must be marked before apply_grammar_bitmask,
    matching GPUModelRunner.sample."""
    import inspect

    src = inspect.getsource(NPUModelRunner.sample)
    assert src.index("timing.mark(step_timing.SAMPLING_START)") < src.index(
        "self.structured_outputs_worker.apply_grammar_bitmask"
    )
