"""Two-layer conservation of the five device stages on scripted device timelines.

The event ring is the real code and the conservation checks live next to this
test (``step_stage_conservation.py``); they are not shipped with the package.
The device is the scripted ``FakeDevice``. Two kinds of timeline are used:

- asynchronous scheduling with MTP: virtual microseconds, each step read
  once when its output is ready, as the production path does
  (``get_output()``). The draft of a step is still running then, so its
  output carries the draft the step before left behind, and the envelope of
  a step is checked from the four stages of its own output and its draft
  from the next output;
- the synchronous baseline: real time. The device is busy for real
  microseconds, its clock follows the monotonic clock, and the wall time of
  a step is read with the monotonic clock at both ends of the step,
  independently of the device timestamps.

The spans are at least several milliseconds, so that one percent of a span
is far above the rounding of the whole-microsecond stage values.
"""

import math
import random
import time

import pytest

from tests.ut.worker.step_stage_conservation import (
    CHAIN_RELATIVE_TOLERANCE,
    SYNC_CLOSURE_TOLERANCE,
    chain_additivity_error_us,
    chain_additivity_holds,
    stage_sum_us,
    step_envelope,
    sync_closure_error,
    sync_closure_holds,
)
from tests.ut.worker.step_timing_fake_device import FAKE_DEVICE, make_ring, record_step, stamp_us
from vllm_ascend.worker.v2 import step_timing as st

COPY_TAIL_US = 3000.0


@pytest.fixture(autouse=True)
def _device():
    FAKE_DEVICE.reset()
    yield
    FAKE_DEVICE.reset()


def test_layer_one_chain_is_additive_in_every_mode():
    rng = random.Random(20261219)
    for with_draft in (False, True, False, True):
        ring = make_ring()
        durations = [rng.uniform(2000.0, 50000.0) for _ in range(5)]
        step = record_step(ring, durations, with_draft=with_draft)
        FAKE_DEVICE.complete_all()
        values = ring.read(step)
        if not with_draft:
            values = values[:4]

        span = ring.span_us(step, st.PREPARE_START, st.DRAFT_END if with_draft else st.SAMPLING_END)
        assert values == pytest.approx(durations[: len(values)], abs=1)
        assert chain_additivity_error_us(values, span) <= 3  # rounding of each stage
        assert chain_additivity_holds(values, span)
        assert chain_additivity_error_us(values, span) / span < CHAIN_RELATIVE_TOLERANCE


def test_layer_one_gate_is_one_percent_at_every_span():
    def first_failing_span(stages):
        # The smallest span whose distance from the stage sum is one percent
        # of the span: span - sum = 0.01 * span.
        return math.ceil(sum(stages) / (1 - CHAIN_RELATIVE_TOLERANCE))

    # A span of 65 ms: one percent is about 650 us, far above the rounding.
    long_chain = [2000, 50000, 2000, 3000, 8000]
    assert chain_additivity_holds(long_chain, sum(long_chain))
    assert chain_additivity_holds(long_chain, first_failing_span(long_chain) - 1)
    assert not chain_additivity_holds(long_chain, first_failing_span(long_chain))  # one percent: not below it
    assert not chain_additivity_holds(long_chain, sum(long_chain) * 1.02)  # 2 % of the chain unaccounted

    # A span below 5 ms: the gate is not wider than one percent either. The
    # 50 us an earlier revision allowed here would be 10 % of this chain.
    short_chain = [100, 100, 100, 100, 100]
    assert chain_additivity_holds(short_chain, first_failing_span(short_chain) - 1)
    assert not chain_additivity_holds(short_chain, first_failing_span(short_chain))
    assert not chain_additivity_holds(short_chain, 550)

    assert not chain_additivity_holds([100, 5000, None, 300, 800], 6400)  # a stage is missing


def _synchronous_step(ring, durations, wakeup_us=0.0):
    """One synchronous step: the host records the stages and waits for the output.

    The device executes each stage in real time; ``stage_us`` is the real
    time each stage took. ``wall_us`` is read with the monotonic clock
    before the first record and after the copy of the sampled tokens and
    the host's wake-up (``wakeup_us`` of real time); ``copy_tail_us`` is
    the measured time of that copy.
    """
    boundaries = (st.FORWARD_START, st.FORWARD_END, st.SAMPLING_START, st.SAMPLING_END)
    wall_start = time.monotonic()
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    stage_us = []
    for boundary, microseconds in zip(boundaries, durations):
        stage_us.append(_device_runs(microseconds))
        ring.mark(boundary)
    copy_start = time.perf_counter()
    _device_runs(COPY_TAIL_US)
    copy_tail_us = (time.perf_counter() - copy_start) * 1e6
    if wakeup_us:
        time.sleep(wakeup_us / 1e6)
    wall_us = (time.monotonic() - wall_start) * 1e6
    return ring.read(ring.take_step()), wall_us, copy_tail_us, stage_us


def _device_runs(microseconds: float) -> float:
    """The device is busy for ``microseconds`` of real time; returns the real time it took.

    Its clock follows the monotonic clock, so the overshoot of a sleep is part of the stage.
    """
    started = time.perf_counter()
    time.sleep(microseconds / 1e6)
    elapsed_us = (time.perf_counter() - started) * 1e6
    FAKE_DEVICE.enqueue_us += elapsed_us
    FAKE_DEVICE.completed_us = FAKE_DEVICE.enqueue_us
    return elapsed_us


def test_layer_two_synchronous_baseline_closes_within_5_percent():
    rng = random.Random(7)
    errors = []
    for _ in range(10):
        ring = make_ring()
        FAKE_DEVICE.reset()
        # Synchronous scheduling without a draft model: the device is idle
        # when the step starts; the host waits for the output.
        durations = [rng.uniform(2000.0, 10000.0) for _ in range(4)]
        visible, wall_us, copy_tail_us, stage_us = _synchronous_step(ring, durations)

        assert visible[4] is None
        # A sleep overshoots; the stages hold the real time of each stage,
        # as does the wall clock below.
        assert visible[:4] == pytest.approx(stage_us, rel=0.02)
        assert wall_us > sum(durations)  # measured, not derived from the device stamps
        assert sync_closure_holds(visible[:4], wall_us, copy_tail_us)
        errors.append(sync_closure_error(visible[:4], wall_us, copy_tail_us))

    # The host time outside the chain is a few microseconds. A loaded host can
    # pause the process there; the step it disturbed least shows the time the
    # code itself spends outside the chain.
    assert min(errors) < 0.01


def test_layer_two_closure_check_rejects_a_step_with_unaccounted_host_time():
    ring = make_ring()
    durations = [3000.0, 8000.0, 2000.0, 2000.0]
    values, wall_us, copy_tail_us, _ = _synchronous_step(ring, durations)
    assert sync_closure_holds(values[:4], wall_us, copy_tail_us)

    # Host work outside the chain: the host wakes up 20 % of the step late.
    late, late_wall_us, _, _ = _synchronous_step(ring, durations, wakeup_us=sum(durations) * 0.2)
    assert late_wall_us > sum(durations) * 1.15
    assert not sync_closure_holds(late[:4], late_wall_us, copy_tail_us)
    assert sync_closure_error(values[:4], wall_us * 0.8, copy_tail_us) > SYNC_CLOSURE_TOLERANCE
    assert not sync_closure_holds(values[:4] + [None], wall_us, copy_tail_us)
    assert sync_closure_error(values[:4], 0.0) is None


def _output_time_step(ring, durations, host_us, overlap, tag=None):
    """One step of asynchronous scheduling with MTP, read once when its output is ready.

    The host work of a step and the device chain overlap by ``overlap`` (0:
    fully, 1: not at all); the period between two steps is what is left.
    """
    ring.begin_step(tag=tag)
    ring.mark(st.PREPARE_START)
    for boundary, microseconds in zip(
        [st.FORWARD_START, st.FORWARD_END, st.SAMPLING_START, st.SAMPLING_END, st.DRAFT_END], durations
    ):
        FAKE_DEVICE.enqueue(microseconds)
        ring.mark(boundary)
    step = ring.take_step()
    # The output is ready when the device passed sampling; the draft of the
    # step is still running at that time.
    FAKE_DEVICE.complete_to(stamp_us(step, st.SAMPLING_END))
    values = ring.read(step)
    four_stage_span = ring.span_us(step, st.PREPARE_START, st.SAMPLING_END)
    device_us = sum(durations)
    period_us = max(host_us, device_us) + overlap * min(host_us, device_us) + COPY_TAIL_US
    # What the step's own output carries, the span of its four complete
    # stages, the period until the next step, and its host time.
    return durations, values, four_stage_span, period_us, host_us


def _check_previous_step(output, draft_us):
    """Check the step whose four stages came with ``output`` and whose draft was backfilled under its tag.

    ``draft_us`` is the step's own backfilled draft duration. Returns the envelope
    result and the device time of the five stages.
    """
    complete = output[1][:4] + [draft_us]
    assert chain_additivity_holds(output[1][:4], output[2])
    device_us = stage_sum_us(complete)
    result = step_envelope(complete, output[3], output[4], COPY_TAIL_US)
    assert result is not None and result.holds
    assert result.overlap_benefit_us == pytest.approx(output[4] + device_us - output[3])
    return result, device_us


@pytest.mark.parametrize("overlap", [0.0, 0.3, 1.0])
def test_layer_two_async_and_mtp_steps_satisfy_the_envelope_at_output_time(overlap):
    rng = random.Random(11)
    for host_us in (3000.0, 20000.0, 200000.0):
        backfilled = {}

        def on_read(values, tag, _bf=backfilled):
            if values[:4] == [None, None, None, None] and values[4] is not None:
                _bf[tag] = values[4]

        ring = make_ring(on_read=on_read)
        FAKE_DEVICE.reset()
        previous = None
        for idx in range(5):
            durations = [rng.uniform(2000.0, 20000.0) for _ in range(5)]
            output = _output_time_step(ring, durations, host_us, overlap, tag=idx)

            assert output[1][:4] == pytest.approx(durations[:4], abs=1)
            # An unfinished draft is never misattributed to the next step's output[1][4].
            assert output[1][4] is None
            if previous is not None:
                prev_idx, prev_output = previous
                assert backfilled[prev_idx] == pytest.approx(prev_output[0][4], abs=1)
                result, device_us = _check_previous_step(prev_output, backfilled[prev_idx])
            previous = (idx, output)

        # No overlap: nothing was gained; full overlap: the smaller side was hidden.
        if overlap == 0.0:
            assert result.overlap_benefit_us == pytest.approx(min(host_us, device_us) - COPY_TAIL_US, abs=3)
        if overlap == 1.0:
            assert result.overlap_benefit_us == pytest.approx(-COPY_TAIL_US, abs=3)


def test_layer_two_envelope_check_rejects_a_period_outside_the_envelope():
    values = [2000.0, 50000.0, 2000.0, 3000.0, 8000.0]
    host_us = 10000.0

    inside = step_envelope(values, 75000.0, host_us, COPY_TAIL_US)  # between 65000 and 78000
    assert inside is not None and inside.holds
    too_short = step_envelope(values, 60000.0, host_us, COPY_TAIL_US)  # below max(host, device)
    assert too_short is not None and not too_short.lower_ok and too_short.upper_ok
    too_long = step_envelope(values, 90000.0, host_us, COPY_TAIL_US)  # above host + device + copy tail
    assert too_long is not None and too_long.lower_ok and not too_long.upper_ok
    slack = step_envelope(values, 60000.0, host_us, COPY_TAIL_US, slack_us=5000.0)
    assert slack is not None and slack.holds
    assert step_envelope([100, None, 200, 300, 800], 75000.0, host_us) is None


def test_fifteen_second_synthetic_request_conservation():
    """One request, prefill plus decode steps with MTP, in asynchronous scheduling, read at output time."""
    rng = random.Random(42)
    backfilled = {}

    def on_read(values, tag):
        if values[:4] == [None, None, None, None] and values[4] is not None:
            backfilled[tag] = values[4]

    ring = make_ring(num_slots=4, on_read=on_read)
    started = time.monotonic()
    num_steps = 4000
    request_stages = [0.0] * 5
    reported_stages = [0.0] * 5
    overlaps = []
    previous = None
    for index in range(num_steps):
        # A prefill step is long in forward, decode steps in the draft.
        scale = 40.0 if index == 0 else 1.0
        durations = [
            rng.uniform(2000.0, 8000.0),
            rng.uniform(10000.0, 30000.0) * scale,
            rng.uniform(2000.0, 6000.0) * scale,
        ] + [rng.uniform(2000.0, 6000.0) * scale, rng.uniform(4000.0, 12000.0) * scale]
        host_us = rng.uniform(1000.0, 15000.0)
        output = _output_time_step(ring, durations, host_us, rng.random(), tag=index)
        at_output = output[1]

        assert at_output[:4] == pytest.approx(durations[:4], abs=1)
        assert at_output[4] is None  # own draft is still running and never replaced by prior step's draft
        if previous is not None:
            prev_idx, prev_output = previous
            prev_draft = backfilled[prev_idx]
            assert prev_draft == pytest.approx(prev_output[0][4], abs=1)
            result, _ = _check_previous_step(prev_output, prev_draft)
            overlaps.append(result.overlap_benefit_us)
            reported_stages[4] += prev_draft

        for stage in range(4):
            request_stages[stage] += durations[stage]
            reported_stages[stage] += at_output[stage] or 0.0
        request_stages[4] += durations[4]
        previous = (index, output)

    elapsed = time.monotonic() - started
    assert elapsed < 15.0
    # Request-level conservation: the four target-model stages the steps
    # reported add up to the device work of the request, one microsecond of
    # rounding per step.
    assert reported_stages[:4] == pytest.approx(request_stages[:4], abs=num_steps)
    # Every step's draft except the final still-running step was backfilled under its own tag.
    assert reported_stages[4] == pytest.approx(request_stages[4] - previous[1][0][4], abs=num_steps)
    assert len(overlaps) == num_steps - 1 and min(overlaps) >= -COPY_TAIL_US - 3  # stage rounding
