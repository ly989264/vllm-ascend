"""Step stage timing of NPUModelRunner: event ring, output class and runner hooks.

The code under test is real. Two things cannot run on a CPU runner and are
replaced:

- the ``torch.npu`` device layer: events whose timestamps come from a
  scripted fake device (``_FakeDevice``);
- the upstream ``GPUModelRunner`` bodies that execute the model on the device
  (``execute_model``, ``sample``, ``sample_tokens``), patched at the class
  boundary like ``test_model_runner_v2.py`` does. The ``sample_tokens``
  stand-in keeps the part of the upstream contract the timing relies on: it
  calls the runner's ``sample`` and returns an ``AsyncOutput`` wrapping a
  ``ModelRunnerOutput``.
"""

import builtins
import contextlib
import inspect
import json
import logging
import subprocess
import sys
import threading
from dataclasses import fields
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput, StepTimingCollector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.worker.v2 import step_timing as st
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


class _FakeEvent:
    """torch.npu.Event stand-in: the fake device's stream position when recorded."""

    def __init__(self, enable_timing: bool = True, blocking: bool = False):
        self.enable_timing = enable_timing
        self.stamp_us = None

    def record(self, stream=None):
        self.stamp_us = _DEVICE.enqueue_us

    def query(self):
        return self.stamp_us is not None and self.stamp_us <= _DEVICE.completed_us

    def elapsed_time(self, end_event):
        assert self.enable_timing
        return (end_event.stamp_us - self.stamp_us) / 1000.0

    def synchronize(self):
        return None


class _FakeDevice:
    """A device that executes enqueued work only when the test lets it."""

    def __init__(self):
        self.enqueue_us = 0.0
        self.completed_us = 0.0
        self.capturing = False

    def enqueue(self, microseconds):
        self.enqueue_us += microseconds

    def complete_to(self, microseconds):
        self.completed_us = max(self.completed_us, min(microseconds, self.enqueue_us))

    def reset(self):
        self.__init__()


_DEVICE = _FakeDevice()


def _ring(new_event=_FakeEvent, **kwargs):
    return st.StepStageEventRing(
        new_event=new_event, current_stream=lambda: None, capturing=lambda: _DEVICE.capturing, **kwargs
    )


def _record_step(ring, durations, with_draft=True):
    """Run one step on ``ring`` whose stages take ``durations`` of device time."""
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    boundaries = [st.FORWARD_START, st.FORWARD_END, st.SAMPLING_START, st.SAMPLING_END]
    for boundary, microseconds in zip(boundaries, durations):
        _DEVICE.enqueue(microseconds)
        ring.mark(boundary)
    if with_draft:
        _DEVICE.enqueue(durations[4])
        ring.mark(st.DRAFT_END)
    return ring.take_step()


def _enqueue_before_mark(ring, work):
    """Make the device busy for ``work[boundary]`` microseconds before each mark."""
    original_mark = ring.mark

    def mark(boundary):
        if boundary in work:
            _DEVICE.enqueue(work[boundary])
        original_mark(boundary)

    ring.mark = mark


def _event_us(step, boundary):
    return step.events[boundary].stamp_us


@pytest.fixture(autouse=True)
def _device():
    _DEVICE.reset()
    yield
    _DEVICE.reset()


def test_chain_values_match_device_work_and_add_up():
    ring = _ring()
    durations = [120.4, 90050.0, 1830.6, 410.2, 7700.9]
    step = _record_step(ring, durations)
    _DEVICE.complete_to(_event_us(step, st.DRAFT_END))

    values = ring.read(step)

    assert values == pytest.approx(durations, abs=1)
    span = ring.span_us(step, st.PREPARE_START, st.DRAFT_END)
    assert span == pytest.approx(sum(durations), abs=1)
    assert sum(values) == pytest.approx(span, abs=3)
    assert ring.read(step) == values  # a second read of the same step is stable


def test_read_does_not_wait_and_reports_incomplete_stages_as_none():
    ring = _ring()
    step = _record_step(ring, [100.0, 5000.0, 200.0, 300.0, 800.0])

    # The device finished the forward but not the logits.
    _DEVICE.complete_to(_event_us(step, st.FORWARD_END))
    assert ring.read(step)[:3] == pytest.approx([100, 5000, None], abs=1)
    assert ring.read(step)[3:] == [None, None]

    # The output is ready once the sampled tokens were copied: the device
    # reached the end of sampling, the draft of this step is still running.
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
    values = ring.read(step)
    assert values[:4] == pytest.approx([100, 5000, 200, 300], abs=1)
    assert values[4] is None


def test_draft_is_none_without_a_draft_model():
    ring = _ring()
    step = _record_step(ring, [100.0, 5000.0, 200.0, 300.0, 800.0], with_draft=False)
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))

    values = ring.read(step)

    assert values[:4] == pytest.approx([100, 5000, 200, 300], abs=1)
    assert values[4] is None


def test_unrecorded_boundary_leaves_its_two_stages_none():
    # A step whose logits boundary was not recorded: forward keeps a value,
    # lm_head and sampling cannot be separated from it.
    ring = _ring()
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    _DEVICE.enqueue(100.0)
    ring.mark(st.FORWARD_START)
    _DEVICE.enqueue(5000.0)
    ring.mark(st.FORWARD_END)
    _DEVICE.enqueue(500.0)
    ring.mark(st.SAMPLING_END)
    step = ring.take_step()
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))

    assert ring.read(step) == [pytest.approx(100, abs=1), pytest.approx(5000, abs=1), None, None, None]


def test_a_boundary_recorded_twice_keeps_the_first_event():
    ring = _ring()
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    _DEVICE.enqueue(100.0)
    ring.mark(st.FORWARD_START)
    _DEVICE.enqueue(900.0)
    ring.mark(st.FORWARD_START)  # ignored: the chain stays contiguous
    _DEVICE.enqueue(5000.0)
    ring.mark(st.FORWARD_END)
    step = ring.take_step()
    _DEVICE.complete_to(_event_us(step, st.FORWARD_END))

    # The 900 us before the repeated mark belong to the forward, as recorded first.
    assert ring.read(step)[:2] == pytest.approx([100, 5900], abs=1)


@pytest.mark.parametrize("case", ["disabled", "skipped", "capturing"])
def test_untimed_step_is_none_as_a_whole(case):
    ring = st.StepStageEventRing() if case == "disabled" else _ring()
    _DEVICE.capturing = case == "capturing"
    ring.begin_step(skip=case == "skipped")
    ring.mark(st.PREPARE_START)
    step = ring.take_step()

    assert step is None
    assert ring.active is False
    assert ring.read(step) is None


def _same_events(first, second):
    return len(first.events) == len(second.events) and all(a is b for a, b in zip(first.events, second.events))


def test_event_set_of_an_unread_step_is_not_reused():
    ring = _ring(num_slots=2)
    first = _record_step(ring, [100.0, 5000.0, 200.0, 300.0, 800.0])
    _record_step(ring, [1.0] * 5)
    # A third step although the first one was never read.
    third = _record_step(ring, [7.0, 9.0, 11.0, 13.0, 15.0])
    _DEVICE.complete_to(_event_us(third, st.DRAFT_END))

    assert not _same_events(third, first)
    assert ring.read(third) == pytest.approx([7, 9, 11, 13, 15], abs=1)
    # The first step keeps its own events and can still be read.
    _DEVICE.complete_to(_event_us(first, st.DRAFT_END))
    assert ring.read(first)[:2] == pytest.approx([100, 5000], abs=1)


def test_event_set_is_reused_after_its_step_was_read_and_completed():
    ring = _ring(num_slots=2)
    first = _record_step(ring, [100.0, 5000.0, 200.0, 300.0, 800.0])
    _DEVICE.complete_to(_event_us(first, st.DRAFT_END))
    ring.read(first)
    second = _record_step(ring, [1.0] * 5)
    third = _record_step(ring, [2.0] * 5)

    assert _same_events(second, first)  # completed and read: reused
    assert not _same_events(third, first)  # the second step is not read yet


def test_event_set_with_pending_events_is_not_reused():
    ring = _ring()
    first = _record_step(ring, [100.0, 5000.0, 200.0, 300.0, 800.0])
    ring.read(first)  # nothing completed yet
    second = _record_step(ring, [1.0] * 5)

    assert not _same_events(second, first)


def _read_at_output_time(ring, durations):
    """Read a step when its output is ready: the device passed sampling, the draft still runs."""
    step = _record_step(ring, durations)
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
    return ring.read(step)


def test_events_are_reused_while_the_draft_of_each_step_is_still_running():
    created = []

    def new_event():
        created.append(_FakeEvent())
        return created[-1]

    ring = _ring(new_event=new_event)

    def run(steps):
        for _ in range(steps):
            # Every output is read while the step's own draft still runs.
            assert _read_at_output_time(ring, [1.0, 2.0, 3.0, 4.0, 5.0])[:4] == pytest.approx([1, 2, 3, 4], abs=1)

    run(10)
    after_ten_steps = len(created)
    run(40)

    assert len(created) == after_ten_steps  # nothing is created per step
    assert after_ten_steps == st.NUM_BOUNDARIES + 2  # one set, and a second draft pair


def test_draft_still_running_at_output_time_is_backfilled_under_its_own_tag_never_shifted():
    published = []
    ring = _ring(on_read=lambda values, tag: published.append((tag, values)))

    def read_tagged(tag, durations):
        ring.begin_step(tag=tag)
        ring.mark(st.PREPARE_START)
        for boundary, us in zip([st.FORWARD_START, st.FORWARD_END, st.SAMPLING_START, st.SAMPLING_END], durations):
            _DEVICE.enqueue(us)
            ring.mark(boundary)
        _DEVICE.enqueue(durations[4])
        ring.mark(st.DRAFT_END)
        step = ring.take_step()
        _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
        return ring.read(step)

    assert read_tagged("s1", [1.0, 2.0, 3.0, 4.0, 500.0]) == pytest.approx([1, 2, 3, 4, None], abs=1)

    # Step 1's draft finished before Step 2's sampling, but Step 2 NEVER reports Step 1's draft in values[4];
    # instead Step 1's draft is backfilled to on_read under tag "s1".
    assert read_tagged("s2", [10.0, 20.0, 30.0, 40.0, 700.0]) == pytest.approx([10, 20, 30, 40, None], abs=1)
    assert read_tagged("s3", [100.0, 200.0, 300.0, 400.0, 900.0]) == pytest.approx(
        [100, 200, 300, 400, None], abs=1
    )
    assert read_tagged("s4", [1000.0, 2000.0, 3000.0, 4000.0, 1100.0]) == pytest.approx(
        [1000, 2000, 3000, 4000, None], abs=1
    )
    # Each deferred step is published ONCE as a complete 5-stage row under its own tag (never split into
    # two partial lines and never shifted to the next step).
    assert published == [
        ("s1", pytest.approx([1, 2, 3, 4, 500], abs=1)),
        ("s2", pytest.approx([10, 20, 30, 40, 700], abs=1)),
        ("s3", pytest.approx([100, 200, 300, 400, 900], abs=1)),
    ]


def test_step_whose_draft_runs_reports_none_and_backfills_when_later_step_reads():
    published = []
    ring = _ring(on_read=lambda values, tag: published.append((tag, values)))
    first = _record_step(ring, [1.0, 2.0, 3.0, 4.0, 500.0])
    _DEVICE.complete_to(_event_us(first, st.DRAFT_END))
    # Its own draft was complete when the output was read: reported with it.
    assert ring.read(first) == pytest.approx([1, 2, 3, 4, 500], abs=1)

    assert _read_at_output_time(ring, [10.0, 20.0, 30.0, 40.0, 700.0]) == pytest.approx([10, 20, 30, 40, None], abs=1)
    assert _read_at_output_time(ring, [100.0, 200.0, 300.0, 400.0, 900.0]) == pytest.approx(
        [100, 200, 300, 400, None], abs=1
    )
    assert len(published) == 2
    assert published[0][1] == pytest.approx([1, 2, 3, 4, 500], abs=1)
    assert published[1][1] == pytest.approx([10, 20, 30, 40, 700], abs=1)


def test_a_draft_complete_at_output_time_is_reported_once_and_replaces_the_leftover():
    ring = _ring()
    assert _read_at_output_time(ring, [1.0, 2.0, 3.0, 4.0, 500.0]) == pytest.approx([1, 2, 3, 4, None], abs=1)
    second = _record_step(ring, [10.0, 20.0, 30.0, 40.0, 700.0])
    _DEVICE.complete_to(_event_us(second, st.DRAFT_END))

    # Both drafts are complete: the step reports its own, at most one value per step.
    assert ring.read(second) == pytest.approx([10, 20, 30, 40, 700], abs=1)
    assert _read_at_output_time(ring, [100.0, 200.0, 300.0, 400.0, 900.0]) == pytest.approx(
        [100, 200, 300, 400, None], abs=1
    )


@pytest.mark.parametrize("where", ["record", "query", "elapsed"])
def test_timing_error_trips_the_ring_and_warns_once(where, caplog):
    class _BrokenEvent(_FakeEvent):
        def record(self, stream=None):
            if where == "record":
                raise RuntimeError("device error")
            super().record(stream)

        def query(self):
            if where == "query":
                raise RuntimeError("device error")
            return super().query()

        def elapsed_time(self, end_event):
            if where == "elapsed":
                raise RuntimeError("device error")
            return super().elapsed_time(end_event)

    ring = _ring(new_event=_BrokenEvent)
    with caplog.at_level(logging.WARNING, logger="vllm"):
        step = _record_step(ring, [1.0] * 5)
        _DEVICE.complete_to(_DEVICE.enqueue_us)
        first = ring.read(step)
        second = ring.read(step)

    assert first is None and second is None
    assert ring.enabled is False
    assert ring.tripped is not None and ring.tripped.startswith("mark" if where == "record" else "read")
    warnings = [record for record in caplog.records if "step stage timing is switched off" in record.getMessage()]
    assert len(warnings) == 1


def test_on_read_receives_each_read_and_its_error_is_contained(caplog):
    seen = []
    tags = []
    ring = _ring(on_read=lambda values, tag: (seen.append(values), tags.append(tag)))
    step = _record_step(ring, [1.0, 2.0, 3.0, 4.0, 5.0])
    _DEVICE.complete_to(_event_us(step, st.DRAFT_END))

    assert ring.read(step) == pytest.approx([1, 2, 3, 4, 5], abs=1)
    assert len(seen) == 1 and seen[0] == pytest.approx([1, 2, 3, 4, 5], abs=1)
    assert tags == [None]  # the step tag travels with its values

    def _fail(values, tag=None):
        raise ValueError("publisher down")

    ring._on_read = _fail
    step2 = _record_step(ring, [2.0, 3.0, 4.0, 5.0, 6.0])
    _DEVICE.complete_to(_event_us(step2, st.DRAFT_END))
    with caplog.at_level(logging.WARNING, logger="vllm"):
        assert ring.read(step2) is not None
    assert ring.enabled is True  # publishing is not timing
    assert any("could not publish" in record.getMessage() for record in caplog.records)


def test_output_class_is_a_model_runner_output_with_the_step_field():
    output = st.AscendModelRunnerOutput(req_ids=["req-0"])

    assert isinstance(output, ModelRunnerOutput)
    assert output.ascend_step_us is None
    assert "ascend_step_us" in st.AscendModelRunnerOutput.__slots__

    output.ascend_step_us = [1, None, 3, None, 5]
    # The engine's process channel encodes the output with pickle.
    restored = ForkingPickler.loads(ForkingPickler.dumps(output))
    assert restored == output and restored.req_ids == ["req-0"]
    assert restored.ascend_step_us == [1, None, 3, None, 5]


def test_output_class_copies_every_upstream_field():
    original = ModelRunnerOutput(
        req_ids=["req-1"],
        sampled_token_ids=[[7]],
        num_drafted_tokens_per_req=[2],
        num_verified_tokens_per_req=[1],
    )

    output = st.AscendModelRunnerOutput.from_output(original, [None] * 5)

    upstream_fields = [field.name for field in fields(ModelRunnerOutput)]
    assert {name: getattr(output, name) for name in upstream_fields} == {
        name: getattr(original, name) for name in upstream_fields
    }
    assert output.ascend_step_us == [None] * 5
    assert not hasattr(original, "ascend_step_us")


class _AsyncOutput(AsyncModelRunnerOutput):
    """Minimal async output: get_output() waits, then returns the step's output."""

    def __init__(self, model_runner_output):
        self.model_runner_output = model_runner_output
        self.calls = 0

    def get_output(self):
        self.calls += 1
        return self.model_runner_output

    def get_kv_connector_output(self):
        return self.model_runner_output.kv_connector_output


def test_attached_output_reads_after_get_output_as_a_subclass_instance():
    ring = _ring()
    step = _record_step(ring, [10.0, 20.0, 30.0, 40.0, 50.0], with_draft=False)
    output = _AsyncOutput(st.AscendModelRunnerOutput.from_output(ModelRunnerOutput(req_ids=[]), None))

    assert st.attach_step_timing(output, ring, step) is True
    _DEVICE.complete_to(_event_us(step, st.SAMPLING_START))
    assert output.get_output().ascend_step_us == pytest.approx([10, 20, 30, None, None], abs=1)

    _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
    # Also when the caller does not keep the output in a variable of its own.
    assert output.get_output().ascend_step_us == pytest.approx([10, 20, 30, 40, None], abs=1)
    assert output.calls == 2
    assert isinstance(output, _AsyncOutput) and type(output) is not _AsyncOutput
    assert type(output).__name__ == "Ascend_AsyncOutput"  # one class made for the output's own class


def test_attach_declines_an_output_without_usable_get_output():
    ring = _ring()
    step = _record_step(ring, [1.0] * 5)
    own_get_output = _AsyncOutput(None)
    own_get_output.get_output = lambda: None

    assert st.attach_step_timing(SimpleNamespace(), ring, step) is False
    assert st.attach_step_timing(_AsyncOutput(None), ring, None) is False
    assert st.attach_step_timing(own_get_output, ring, step) is False
    assert type(own_get_output) is _AsyncOutput


def _make_runner(ring):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._step_ring = ring
    runner.ascend_config = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(enabled=False), enable_step_stage_timing=True
    )
    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    # Like after the real ``__init__``: no ``model_state`` yet. vLLM v0.35.0 creates it in ``load_model()``.
    runner.prompt_logprobs_worker = None
    runner.execute_model_state = None
    runner.pcp_manager = None
    runner.is_last_pp_rank = True
    runner.is_pooling_model = False
    runner.debugger = None
    runner._debugger_started = False
    runner.speculator = None
    runner.input_buffers = SimpleNamespace(dummy_batch_shape=None)
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
    runner.sync_spec_pp_cpu_counts = False
    runner.kvpp = SimpleNamespace(complete_forward=lambda: None)
    runner.step_timing = StepTimingCollector()
    return runner


def _upstream_sample(self, hidden_states, input_batch, grammar_output):
    self.model_state.compute_sample_logits(hidden_states)
    return SimpleNamespace(num_sampled=1, num_rejected=0), 1, 0


def _upstream_sample_tokens(self, grammar_output):
    # What GPUModelRunner.sample_tokens does around the runner's sample():
    # sample, then wrap the step's ModelRunnerOutput in an AsyncOutput.
    self.sample(None, None, grammar_output)
    return AsyncOutput(
        model_runner_output=ModelRunnerOutput(req_ids=["req-0"]),
        sampler_output=SimpleNamespace(
            sampled_token_ids=torch.tensor([[7]]), logprobs_tensors=None, num_nans=None, sampling_mask_tensors=None
        ),
        num_sampled_tokens=torch.tensor([1]),
        main_stream=SimpleNamespace(),
        copy_stream=SimpleNamespace(wait_stream=lambda stream: None),
        check_ep_fault=False,
        pending_aux_output=None,
    )


@contextlib.contextmanager
def upstream_model_execution_patches():
    """The upstream bodies and the device layer the runner tests replace."""
    with (
        patch("vllm_ascend.worker.v2.model_runner.has_kv_transfer_group", lambda: False),
        patch(
            "vllm_ascend.worker.v2.model_runner.should_skip_allreduce_across_dp_group",
            lambda _config, *, includes_draft_vote: False,
        ),
        patch("vllm_ascend.worker.v2.model_runner.d2h_record_source_ready", lambda runner: None),
        # The upstream forward: the runner's forward_start hook, then the model.
        patch.object(GPUModelRunner, "execute_model", lambda self, *args, **kwargs: self.step_timing.forward_start()),
        patch.object(GPUModelRunner, "sample", _upstream_sample),
        patch.object(GPUModelRunner, "sample_tokens", _upstream_sample_tokens),
        # Device layer used by AsyncOutput: a CUDA-style event and stream switches.
        patch.object(torch, "Event", _FakeEvent),
        patch("vllm.v1.worker.gpu.async_utils.stream", lambda to_stream, from_stream: contextlib.nullcontext()),
    ):
        yield


@pytest.fixture
def upstream_model_execution():
    with upstream_model_execution_patches():
        yield


def _scheduler_output(tokens=4):
    return SimpleNamespace(
        disable_profiling_timing=False,
        total_num_scheduled_tokens=tokens,
        num_scheduled_tokens={"req-0": tokens},
    )


def _run_step(runner, **kwargs):
    runner.execute_model(_scheduler_output(), **kwargs)
    return runner.sample_tokens(None)


def _load_model(runner, compute_sample_logits=lambda hidden: "logits"):
    """The real ``NPUModelRunner.load_model`` on a runner that has no ``model_state`` yet.

    The upstream ``GPUModelRunner.load_model`` is replaced by what it does for the timing: it creates the
    model state (vLLM v0.35.0: ``self.model_state = init_model_state(...)``) with ``compute_sample_logits``.
    The warmup threads and the aux layer lookup of the Ascend load are stand-ins, like in
    ``test_model_runner_v2.py``.
    """

    def upstream_load_model(self, *args, **kwargs):
        self.model_state = SimpleNamespace(finish_execution=Mock(), compute_sample_logits=compute_sample_logits)

    with (
        patch.object(GPUModelRunner, "load_model", upstream_load_model),
        patch("vllm_ascend.model_executor.warmup.nz_warmup.start_nz_warm_thread"),
        patch("vllm_ascend.model_executor.warmup.nz_warmup.join_nz_warm_thread"),
        patch("vllm_ascend.worker.v2.model_runner.get_pd_dspark_aux_layer_ids", return_value=()),
    ):
        runner.load_model()
    return runner


def _timed_runner(work):
    runner = _make_runner(ring=_ring())
    st.bind_forward_start(runner, runner._step_ring)
    # The lm_head/sampling boundary is bound where the model state comes to exist, not by the test.
    _load_model(runner)
    _enqueue_before_mark(runner._step_ring, work)
    return runner


def test_runner_step_reports_its_stages_on_the_async_output(upstream_model_execution):
    runner = _timed_runner({st.FORWARD_START: 100.0, st.FORWARD_END: 5000.0, st.SAMPLING_END: 650.0})
    output = _run_step(runner)

    # The upstream output object is kept; its step output already is an
    # AscendModelRunnerOutput without a value until get_output() read it.
    assert isinstance(output, AsyncOutput)
    assert isinstance(output.model_runner_output, st.AscendModelRunnerOutput)
    assert output.model_runner_output.ascend_step_us is None
    # The device passed the sampling start; sampling itself still runs.
    _DEVICE.complete_to(_DEVICE.enqueue_us - 650.0)

    result = output.get_output()

    assert isinstance(result, st.AscendModelRunnerOutput) and result.req_ids == ["req-0"]
    assert result.ascend_step_us == pytest.approx([100, 5000, 0, None, None], abs=1)
    # Sampling was still running when the output became ready; no draft model.
    assert runner._step_ring.active is False


def test_runner_step_with_mtp_times_the_draft(upstream_model_execution):
    runner = _timed_runner({st.DRAFT_END: 700.0})
    runner.speculator = SimpleNamespace()
    output = _run_step(runner)
    _DEVICE.complete_to(_DEVICE.enqueue_us)

    result = output.get_output()

    assert result.ascend_step_us == pytest.approx([0, 0, 0, 0, 700], abs=1)


def test_runner_outputs_never_misattribute_previous_step_draft_and_backfill_by_tag(upstream_model_execution):
    published = []
    runner = _make_runner(ring=_ring(on_read=lambda values, tag: published.append((tag, values))))
    st.bind_forward_start(runner, runner._step_ring)
    _load_model(runner)
    _enqueue_before_mark(runner._step_ring, {st.DRAFT_END: 700.0})
    runner.speculator = SimpleNamespace()

    # get_output() is called once the copy of the sampled tokens is done;
    # the draft of the step takes 700 us more on the device.
    s1 = _scheduler_output()
    s1.engine_core_str = "step-1"
    runner.execute_model(s1)
    first = runner.sample_tokens(None)
    _DEVICE.complete_to(_DEVICE.enqueue_us - 700.0)
    assert first.get_output().ascend_step_us == pytest.approx([0, 0, 0, 0, None], abs=1)

    s2 = _scheduler_output()
    s2.engine_core_str = "step-2"
    runner.execute_model(s2)
    second = runner.sample_tokens(None)
    _DEVICE.complete_to(_DEVICE.enqueue_us - 700.0)
    # Step 2 never inherits Step 1's draft; Step 1's draft is backfilled both via ascend_backfilled_drafts
    # (for EngineCore) and as a single complete 5-stage row under "step-1" in on_read (for Mode 2 trace).
    second_out = second.get_output()
    assert second_out.ascend_step_us == pytest.approx([0, 0, 0, 0, None], abs=1)
    assert second_out.ascend_backfilled_drafts == [(("req-0",), pytest.approx(700, abs=1))]
    assert published == [("step-1", pytest.approx([0, 0, 0, 0, 700], abs=1))]


WORKER_TIMING_WORK = {st.FORWARD_START: 100.0, st.FORWARD_END: 5000.0, st.SAMPLING_END: 650.0}


def worker_sample_tokens_step_us(enable_fault_tolerance: bool) -> dict[str, object]:
    """``Worker.sample_tokens`` with one timed step, for ``step_timing_fault_tolerance_probe``.

    Returns whether the output is an ``AscendAsyncOutput``, whether a failing upstream ``get_output``
    surfaces as the fault barrier's error, the five stages the output carries, and how many dynamic
    classes the step timing makes. Only the probe calls this: importing ``vllm_ascend.worker.worker``
    needs vLLM's CUDA memory allocator and patches vLLM classes, so it runs in a process of its own.
    """
    from vllm_ascend.patch.worker.patch_async_output import AscendAsyncOutput
    from vllm_ascend.worker.sentinel import npu_worker_sentinel
    from vllm_ascend.worker.worker import NPUWorker

    # The fault barrier acts on the worker's sentinel, which a worker creates at start-up.
    npu_worker_sentinel._sentinel = SimpleNamespace(worker_faulted=False, fault_info=None, _fault_lock=threading.Lock())
    runner = _timed_runner(WORKER_TIMING_WORK)
    runner._step_guarded = enable_fault_tolerance
    worker = NPUWorker.__new__(NPUWorker)
    worker.model_runner = runner
    worker.parallel_config = SimpleNamespace(enable_fault_tolerance=enable_fault_tolerance)
    runner.execute_model(_scheduler_output())
    output = worker.sample_tokens(None)

    # The output is read once the device passed sampling, as the engine core does.
    _DEVICE.complete_to(_DEVICE.enqueue_us - WORKER_TIMING_WORK[st.SAMPLING_END])
    step_us = output.get_output().ascend_step_us

    def failing_synchronize(self):
        raise LookupError("the copy of the sampled tokens failed")

    with patch.object(_FakeEvent, "synchronize", failing_synchronize):
        try:
            output.get_output()
            barrier_error = False
        except RuntimeError as exc:
            barrier_error = "worker faulted" in str(exc)
        except LookupError:
            barrier_error = False

    return {
        "barrier_class": isinstance(output, AscendAsyncOutput),
        "barrier_error": barrier_error,
        "step_us": step_us,
        "timing_classes": inspect.getsource(st._timed_output_class).count("type("),
    }


def worker_keeps_the_class_of_a_subclassed_output() -> dict[str, object]:
    """``Worker.sample_tokens`` with fault tolerance on, for a step whose timed output class carries no barrier.

    The runner reports ``_step_guarded`` False while the worker's configuration says fault tolerance. Whatever
    made the two disagree, the output's class is one the step timing made, with a ``get_output`` of its own:
    the worker must leave it alone. Returns the output's class name, whether that class defines
    ``get_output`` itself, and the five stages the output carries.
    """
    from vllm_ascend.patch.worker.patch_async_output import AscendAsyncOutput
    from vllm_ascend.worker.sentinel import npu_worker_sentinel
    from vllm_ascend.worker.worker import NPUWorker

    npu_worker_sentinel._sentinel = SimpleNamespace(worker_faulted=False, fault_info=None, _fault_lock=threading.Lock())
    runner = _timed_runner(WORKER_TIMING_WORK)
    runner._step_guarded = False
    worker = NPUWorker.__new__(NPUWorker)
    worker.model_runner = runner
    worker.parallel_config = SimpleNamespace(enable_fault_tolerance=True)
    runner.execute_model(_scheduler_output())
    output = worker.sample_tokens(None)

    _DEVICE.complete_to(_DEVICE.enqueue_us - WORKER_TIMING_WORK[st.SAMPLING_END])
    result = output.get_output()
    return {
        # The timed class of an ``AsyncOutput`` and the barrier class share the name "AscendAsyncOutput".
        "is_barrier_class": type(output) is AscendAsyncOutput,
        "own_get_output": "get_output" in vars(type(output)),
        "step_us": getattr(result, "ascend_step_us", "no step field"),
    }


def worker_reclasses_a_plain_output_with_fault_tolerance() -> dict[str, object]:
    """``Worker.sample_tokens`` with fault tolerance on, for a step of a rank that does not time.

    The runner of such a rank has a disabled ring: its ``sample_tokens`` returns the plain
    ``AsyncOutput`` of the upstream path, the class of which the worker must exchange for the fault
    barrier. Returns whether the output's class is exactly the barrier class and whether a failing
    upstream ``get_output`` surfaces as the fault barrier's error. Only the probe calls this, like
    ``worker_sample_tokens_step_us``.
    """
    from vllm_ascend.patch.worker.patch_async_output import AscendAsyncOutput
    from vllm_ascend.worker.sentinel import npu_worker_sentinel
    from vllm_ascend.worker.worker import NPUWorker

    npu_worker_sentinel._sentinel = SimpleNamespace(worker_faulted=False, fault_info=None, _fault_lock=threading.Lock())
    # A rank that does not time: the disabled ring makes the runner return the plain upstream output.
    runner = _make_runner(ring=st.StepStageEventRing())
    _load_model(runner)
    runner._step_guarded = False
    worker = NPUWorker.__new__(NPUWorker)
    worker.model_runner = runner
    worker.parallel_config = SimpleNamespace(enable_fault_tolerance=True)
    runner.execute_model(_scheduler_output())
    output = worker.sample_tokens(None)

    def failing_synchronize(self):
        raise LookupError("the copy of the sampled tokens failed")

    with patch.object(_FakeEvent, "synchronize", failing_synchronize):
        try:
            output.get_output()
            barrier_error = False
        except RuntimeError as exc:
            barrier_error = "worker faulted" in str(exc)
        except LookupError:
            barrier_error = False

    return {
        "plain_output_is_reclassed": type(output) is AscendAsyncOutput,
        "barrier_error": barrier_error,
    }


def test_fault_tolerance_keeps_the_step_timing_of_the_async_output():
    repo_root = Path(__file__).resolve().parents[3]
    probe = subprocess.run(
        [sys.executable, "-m", "tests.ut.worker.step_timing_fault_tolerance_probe"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    # One JSON line per configuration the probe runs, in the order of ``step_timing_fault_tolerance_probe.main``.
    # The lines are taken from the end: the process of a real device prints its own lines to stdout first.
    without, with_fault_tolerance, _subclassed, plain = (json.loads(line) for line in probe.stdout.splitlines()[-4:])

    # Without fault tolerance the upstream get_output is called as it is; with
    # it, the fault barrier turns its failure into the worker's own error.
    assert without["barrier_class"] is False and without["barrier_error"] is False
    assert with_fault_tolerance["barrier_class"] is True and with_fault_tolerance["barrier_error"] is True
    assert without["step_us"] == pytest.approx([100, 5000, 0, None, None], abs=1)
    assert with_fault_tolerance["step_us"] == without["step_us"]
    # One dynamic class carries the barrier and the timing: the worker makes none.
    assert with_fault_tolerance["timing_classes"] == 1
    # A step of a rank that does not time: the plain AsyncOutput is re-classed with the barrier, whose
    # get_output is then guarded by it.
    assert plain["plain_output_is_reclassed"] is True
    assert plain["barrier_error"] is True


def test_logits_boundary_is_bound_once_and_splits_lm_head_from_sampling(upstream_model_execution):
    calls = []
    runner = _make_runner(ring=_ring())
    st.bind_forward_start(runner, runner._step_ring)
    # The boundary is bound when load_model() created the model state; binding it again wraps nothing twice.
    _load_model(runner, compute_sample_logits=lambda hidden_states: calls.append(hidden_states) or "logits")
    st.bind_logits_boundary(runner.model_state, runner._step_ring)
    st.bind_logits_boundary(runner.model_state, runner._step_ring)
    bound = runner.model_state.compute_sample_logits
    _enqueue_before_mark(runner._step_ring, {st.SAMPLING_START: 300.0, st.SAMPLING_END: 120.0})

    first = _run_step(runner)
    _DEVICE.complete_to(_DEVICE.enqueue_us)
    second = _run_step(runner)
    _DEVICE.complete_to(_DEVICE.enqueue_us)

    assert first.get_output().ascend_step_us[2:4] == pytest.approx([300, 120], abs=1)
    assert second.get_output().ascend_step_us[2:4] == pytest.approx([300, 120], abs=1)
    assert runner.model_state.compute_sample_logits is bound
    assert calls == [None, None]
    assert bound("x") == "logits"


@pytest.mark.parametrize(
    "errors, expected", [([AttributeError("no hook")] * 3, 1), ([AttributeError("a"), OSError("b")], 2)]
)
def test_logits_boundary_failure_warns_once_per_error_and_keeps_the_other_stages(caplog, errors, expected):
    import vllm.logger as logger_module

    class _Unbindable:
        """A model state whose hook cannot be replaced: the assignment raises the error."""

        def __init__(self, error):
            self._error = error

        def compute_sample_logits(self, hidden_states):
            return "logits"

        def __setattr__(self, name, value):
            if name == "_error":
                object.__setattr__(self, name, value)
            else:
                raise self._error

    logger_module._print_warning_once.cache_clear()  # logged once per process: start with an empty cache
    ring = _ring()
    try:
        with caplog.at_level(logging.WARNING, logger="vllm"):
            for error in errors:
                st.bind_logits_boundary(_Unbindable(error), ring)
    finally:
        logger_module._print_warning_once.cache_clear()

    warnings = [record for record in caplog.records if "cannot time every stage" in record.getMessage()]
    assert len(warnings) == expected
    assert f"(logits_boundary: {type(errors[0]).__name__}: {errors[0]})" in warnings[0].getMessage()
    assert ring.enabled is True and ring.tripped is None


def test_dummy_profile_and_empty_steps_are_not_timed(upstream_model_execution):
    runner = _timed_runner({})

    for kwargs in ({"dummy_run": True}, {"is_profile": True}):
        runner.execute_model(_scheduler_output(), **kwargs)
        assert runner._step_ring.active is False
    # No step is timed: the upstream output is returned as it is (F-16), without a step field.
    assert not hasattr(_run_step(runner, dummy_run=True).get_output(), "ascend_step_us")

    runner.execute_model(_scheduler_output(tokens=0))
    assert runner._step_ring.active is False


def test_capture_period_is_not_timed(upstream_model_execution):
    runner = _timed_runner({})
    _DEVICE.capturing = True

    output = _run_step(runner)

    assert runner._step_ring.active is False
    assert not hasattr(output.get_output(), "ascend_step_us")


def test_disabled_ring_creates_no_event_and_returns_the_upstream_output(upstream_model_execution):
    runner = _make_runner(ring=st.StepStageEventRing())
    _load_model(runner)

    with patch("torch.npu.Event") as npu_event, patch.object(st.AscendModelRunnerOutput, "from_output") as copy:
        result = _run_step(runner).get_output()

    npu_event.assert_not_called()
    # F-16: a worker that times nothing copies no field of the upstream output.
    copy.assert_not_called()
    assert type(result) is ModelRunnerOutput and result.req_ids == ["req-0"]


def test_a_step_after_the_timing_tripped_is_returned_as_it_was(upstream_model_execution):
    """F-16: once the ring tripped, every later step is returned without a copy, like on a rank that never timed."""
    runner = _timed_runner({})
    runner._step_ring.trip("test", RuntimeError("device error"))
    upstream = ModelRunnerOutput(req_ids=["req-7"])

    with patch.object(GPUModelRunner, "sample_tokens", return_value=upstream):
        assert runner.sample_tokens(None) is upstream


def test_plain_runner_output_is_reported_as_a_step(upstream_model_execution):
    runner = _timed_runner({})
    plain = ModelRunnerOutput(req_ids=["req-1"])

    with patch.object(GPUModelRunner, "sample_tokens", return_value=plain):
        # No step is being timed: the output is returned as it is.
        assert runner.sample_tokens(None) is plain

        # A timed step whose output is not an async output is read at once,
        # without waiting: only the stages before sampling exist here.
        runner.execute_model(_scheduler_output())
        output = runner.sample_tokens(None)
    assert output.ascend_step_us == [0, 0, None, None, None]
    assert output.req_ids == ["req-1"]


def test_create_step_timing_follows_switch_and_rank(monkeypatch):
    monkeypatch.setattr(st, "make_step_timing", lambda runner: _ring())
    runner = _make_runner(ring=None)

    def create():
        return NPUModelRunner._create_step_timing(runner)

    monkeypatch.setattr(st, "is_step_timing_rank", lambda: False)
    assert create().enabled is False
    monkeypatch.setattr(st, "is_step_timing_rank", lambda: True)
    assert create().enabled is True
    runner.ascend_config.enable_step_stage_timing = False
    assert create().enabled is False
    runner.ascend_config.enable_step_stage_timing = True
    runner.is_last_pp_rank = False
    assert create().enabled is False
    # A config object without the key (the stand-in of the worker tests): on.
    runner.is_last_pp_rank = True
    runner.ascend_config = SimpleNamespace()
    assert create().enabled is True


@pytest.fixture
def ascend_config_from(monkeypatch, tmp_path):
    """Build the AscendConfig that ``--additional-config`` with a given dict produces."""
    # The runtime config bootstrap writes below the working directory.
    monkeypatch.chdir(tmp_path)
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
    from vllm_ascend.utils import clear_enable_sp

    def build(additional_config):
        # The device is named so that the config needs no NPU to be built.
        config = VllmConfig(device_config={"device": "cpu"})
        config.model_config = SimpleNamespace(
            is_moe=False,
            is_deepseek_mla=False,
            use_mla=False,
            enforce_eager=True,
            architectures=[],
            hf_text_config=SimpleNamespace(),
            get_total_num_kv_heads=lambda: 0,
            get_num_experts=lambda: 0,
            get_hidden_size=lambda: 0,
        )
        config.additional_config = additional_config
        return init_ascend_config(config)

    clear_ascend_config()
    clear_enable_sp()
    try:
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            yield build
    finally:
        clear_ascend_config()
        clear_enable_sp()


def test_step_timing_switch_is_an_additional_config_bool_that_defaults_to_on(ascend_config_from):
    assert ascend_config_from({}).enable_step_stage_timing is True
    assert ascend_config_from({"enable_step_stage_timing": False}).enable_step_stage_timing is False
    # The lax bool rules of every AscendConfig switch apply.
    assert ascend_config_from({"enable_step_stage_timing": "false"}).enable_step_stage_timing is False
    assert ascend_config_from({"enable_step_stage_timing": 1}).enable_step_stage_timing is True


def test_step_timing_switch_rejects_a_value_that_is_not_a_bool(ascend_config_from):
    # Like every AscendConfig switch, an invalid value fails the start-up.
    for value in ("maybe", 2, None):
        with pytest.raises(ValueError, match="enable_step_stage_timing"):
            ascend_config_from({"enable_step_stage_timing": value})


@pytest.mark.parametrize("where", ["record", "query"])
def test_timing_error_in_the_runner_never_changes_the_output(upstream_model_execution, caplog, where):
    class _BrokenEvent(_FakeEvent):
        def record(self, stream=None):
            if where == "record":
                raise RuntimeError("device error")
            super().record(stream)

        def query(self):
            if where == "query":
                raise RuntimeError("device error")
            return super().query()

    ring = _ring(new_event=_BrokenEvent)
    runner = _make_runner(ring=ring)
    st.bind_forward_start(runner, ring)
    _load_model(runner)
    with caplog.at_level(logging.WARNING, logger="vllm"):
        result = _run_step(runner).get_output()

    assert isinstance(result, ModelRunnerOutput) and result.req_ids == ["req-0"]
    # The step was still timed when the ring tripped on reading it: it carries no timing, nothing else changed.
    assert getattr(result, "ascend_step_us", None) is None
    assert ring.enabled is False and ring.tripped is not None
    warnings = [record for record in caplog.records if "step stage timing is switched off" in record.getMessage()]
    assert len(warnings) == 1


def test_stage_histogram_records_each_timed_stage_at_detail_level(monkeypatch):
    from vllm_ascend.observability.ms_metrics import handlers
    from vllm_ascend.observability.ms_metrics.handlers import common
    from vllm_ascend.observability.ms_metrics.handlers.step_stage import record_step_stage_handler
    from vllm_ascend.observability.ms_metrics.level import set_metric_level

    class _Recorder:
        def __init__(self):
            self.created = []
            self.observed = []

        def get_or_create_metric(self, **kwargs):
            self.created.append((kwargs["metric_name"], kwargs["metric_type"], kwargs["label_names"]))

        def record_metric(self, name, value, labels):
            self.observed.append((name, value, labels))

    recorder = _Recorder()
    monkeypatch.setattr(common, "PROVIDER_AVAILABLE", True)
    monkeypatch.setattr(common, "get_metric_recorder", lambda: recorder)
    monkeypatch.setattr(handlers.step_stage, "_recorders", {})
    set_metric_level("detail")

    record_step_stage_handler([120, 5000, None, 300, 800])

    assert recorder.created == [("executor:step_stage:duration_ms", "histogram", ["stage"])]
    assert recorder.observed == [
        ("executor:step_stage:duration_ms", 0.12, {"stage": "prepare_inputs"}),
        ("executor:step_stage:duration_ms", 5.0, {"stage": "forward"}),
        ("executor:step_stage:duration_ms", 0.3, {"stage": "sampling"}),
        ("executor:step_stage:duration_ms", 0.8, {"stage": "draft"}),
    ]

    # At the basic level, the default, the per-step series stays dark.
    set_metric_level("basic")
    recorder.observed.clear()
    record_step_stage_handler([1, 1, 1, 1, 1])
    assert recorder.observed == []


# ---- start-up self-check and the exits of a step ------------------------------------------------------------


def _selfcheck_messages(caplog, item):
    return [record.getMessage() for record in caplog.records if f"item={item}" in record.getMessage()]


def _step_without_forward_end(ring):
    """A step whose FORWARD_END boundary was not recorded: forward and lm_head are untimed, the rest is timed."""
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    for boundary in (st.FORWARD_START, st.SAMPLING_START, st.SAMPLING_END):
        _DEVICE.enqueue(100.0)
        ring.mark(boundary)
    step = ring.take_step()
    _DEVICE.complete_to(_DEVICE.enqueue_us)
    return step


def test_ring_warns_once_when_its_first_steps_carry_no_timing(caplog):
    ring = _ring()
    with caplog.at_level(logging.WARNING, logger="vllm"):
        for _ in range(st._EMPTY_READS_BEFORE_WARNING + 2):
            ring.begin_step()  # a real step whose boundaries were never marked
            assert ring.read(ring.take_step()) == [None] * 5

    stages = " and ".join(st.STAGE_NAMES[stage] for stage in st._MANDATORY_STAGES)
    assert _selfcheck_messages(caplog, "step.first_steps") == [
        st._EMPTY_READS_WARNING % (stages, st._EMPTY_READS_BEFORE_WARNING)
    ]
    assert ring.enabled is True  # a report, never a trip


def test_ring_warns_once_when_one_mandatory_stage_alone_stays_untimed(caplog):
    """F-15: a moved hook that leaves one mandatory stage untimed is reported,
    not only a step whose four stages are all untimed."""
    ring = _ring()
    with caplog.at_level(logging.WARNING, logger="vllm"):
        for _ in range(st._EMPTY_READS_BEFORE_WARNING - 1):
            ring.read(_step_without_forward_end(ring))
        assert _selfcheck_messages(caplog, "step.first_steps") == []
        assert ring.read(_step_without_forward_end(ring)) == pytest.approx([100, None, None, 100, None], abs=1)
        ring.read(_step_without_forward_end(ring))

    assert _selfcheck_messages(caplog, "step.first_steps") == [
        st._EMPTY_READS_WARNING % ("forward", st._EMPTY_READS_BEFORE_WARNING)
    ]


def _step_without_logits_boundary(ring):
    """A step as batch-sharded sampling records it: no SAMPLING_START, so lm_head and sampling are untimed."""
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    for boundary in (st.FORWARD_START, st.FORWARD_END, st.SAMPLING_END):
        _DEVICE.enqueue(100.0)
        ring.mark(boundary)
    step = ring.take_step()
    _DEVICE.complete_to(_DEVICE.enqueue_us)
    return step


def test_ring_does_not_warn_for_stages_batch_sharded_sampling_leaves_untimed(caplog):
    """lm_head and sampling are not mandatory: under batch-sharded sampling their boundary is never recorded."""
    ring = _ring()
    with caplog.at_level(logging.WARNING, logger="vllm"):
        for _ in range(2 * st._EMPTY_READS_BEFORE_WARNING):
            assert ring.read(_step_without_logits_boundary(ring)) == pytest.approx([100, 100, None, None, None], abs=1)

    assert _selfcheck_messages(caplog, "step.first_steps") == []


def test_a_read_with_a_timing_resets_the_count_of_untimed_steps(caplog):
    ring = _ring()
    with caplog.at_level(logging.WARNING, logger="vllm"):
        for _ in range(st._EMPTY_READS_BEFORE_WARNING - 1):
            ring.begin_step()
            ring.read(ring.take_step())
        step = _record_step(ring, [100.0, 5000.0, 200.0, 300.0, 800.0], with_draft=False)
        _DEVICE.complete_to(_event_us(step, st.SAMPLING_END))
        assert ring.read(step)[:4] == pytest.approx([100, 5000, 200, 300], abs=1)
        for _ in range(st._EMPTY_READS_BEFORE_WARNING - 1):
            ring.begin_step()
            ring.read(ring.take_step())
        assert _selfcheck_messages(caplog, "step.first_steps") == []
        ring.begin_step()
        ring.read(ring.take_step())

    assert len(_selfcheck_messages(caplog, "step.first_steps")) == 1


def _bind_exits_to(monkeypatch, histogram, trace):
    """Make the next published step bind the exits of a step to the two stand-ins."""
    import vllm_ascend.trace as trace_module
    from vllm_ascend.observability.ms_metrics.handlers import step_stage

    monkeypatch.setattr(step_stage, "record_step_stage_handler", histogram)
    monkeypatch.setattr(trace_module, "record_step_stages", trace)
    monkeypatch.setattr(st, "_bound_exits", None)


def test_a_read_step_reaches_both_exits_and_no_import_runs_on_later_steps(monkeypatch, caplog):
    """F-23: the exits of a step are bound when the first step is published; a later step imports nothing."""
    calls = []
    _bind_exits_to(
        monkeypatch,
        lambda step_us, step_key: calls.append(("histograms", step_us)),
        lambda step_us, step_key: calls.append(("trace", step_us, step_key)),
    )
    st.publish_step([1, 2, 3, 4, None], "step-7")
    st.publish_step([5, 6, 7, 8, None], "step-8")
    assert calls == [
        ("histograms", [1, 2, 3, 4, None]),
        ("trace", [1, 2, 3, 4, None], "step-7"),
        ("histograms", [5, 6, 7, 8, None]),
        ("trace", [5, 6, 7, 8, None], "step-8"),
    ]

    def no_import(name, *args, **kwargs):
        raise ImportError(f"{name} is not imported on the step")

    monkeypatch.setattr(builtins, "__import__", no_import)
    with caplog.at_level(logging.WARNING, logger="vllm"):
        st.publish_step([9, 10, 11, 12, None], "step-9")
    assert calls[4:] == [("histograms", [9, 10, 11, 12, None]), ("trace", [9, 10, 11, 12, None], "step-9")]
    assert [record.getMessage() for record in caplog.records] == []


@pytest.mark.parametrize("failing", ["histograms", "trace"])
def test_a_failing_exit_is_reported_once_and_the_other_exit_still_runs(monkeypatch, caplog, failing):
    class _ExitError(Exception):
        # The exception type is an argument of ``warning_once``, which logs once per process for
        # the same arguments: a type that exists here only keeps this test order-independent.
        pass

    calls = []

    def exit_(name):
        def record(step_us, step_key):
            calls.append(name)
            if name == failing:
                raise _ExitError("the exit failed")

        return record

    _bind_exits_to(monkeypatch, exit_("histograms"), exit_("trace"))
    with caplog.at_level(logging.WARNING, logger="vllm"):
        for _ in range(2):
            st.publish_step([1, 2, 3, 4, None], "step-7")

    # One exit failing neither skips the other nor reaches inference, and it is reported once.
    assert calls == ["histograms", "trace"] * 2
    what = "the stage histograms" if failing == "histograms" else "the trace step stages"
    assert [record.getMessage() for record in caplog.records] == [
        f"Step stage timing could not record {what} (_ExitError)"
    ]


def test_an_exit_this_build_lacks_is_reported_when_the_exits_are_bound(monkeypatch, caplog):
    missing = ("no.such.publisher", "record_nothing", "the nothing")
    monkeypatch.setattr(st, "_STEP_EXITS", (*st._STEP_EXITS, missing))
    monkeypatch.setattr(st, "_bound_exits", None)
    with caplog.at_level(logging.WARNING, logger="vllm"):
        st.publish_step([1, 2, 3, 4, None], "step-7")

    assert _selfcheck_messages(caplog, "step.publishers") == [
        "ascend_diag_selfcheck item=step.publishers result=missing: no.such.publisher.record_nothing cannot be "
        "imported in this build; the step timing will not reach the nothing"
    ]
    assert len(st._bound_exits) == 2  # the two exits the build has
