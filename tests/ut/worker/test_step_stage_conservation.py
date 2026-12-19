"""Two-layer conservation of the five device stages on scripted device timelines.

The event ring and the conservation checks are the real code; the device is
the scripted ``FakeDevice``. Timelines are virtual (microseconds), so the
tests state the physics of each mode instead of measuring wall-clock time:

- synchronous scheduling without MTP: the host waits for the output, the
  device is idle when the step starts, so the stages complete at output time
  plus the copy tail close onto the step's wall time (below 5 %);
- asynchronous scheduling or MTP: the draft of a step, or the host work of
  the next step, overlaps the output copy, so only a two-sided envelope
  holds, and the check reports the overlap benefit.
"""

import random
import time

import pytest

from tests.ut.worker.step_timing_fake_device import (
    FAKE_DEVICE,
    make_ring,
    record_step,
    stamp_us,
)
from vllm_ascend.worker.v2 import step_timing as st
from vllm_ascend.worker.v2.step_stage_conservation import (
    CHAIN_ABSOLUTE_TOLERANCE_US,
    SYNC_CLOSURE_TOLERANCE,
    chain_additivity_error_us,
    chain_additivity_holds,
    stage_sum_us,
    step_envelope,
    sync_closure_error,
    sync_closure_holds,
)

COPY_TAIL_US = 30.0
WAKEUP_US = 40.0  # host wake-up after the copy of the sampled tokens finished


@pytest.fixture(autouse=True)
def _device():
    FAKE_DEVICE.reset()
    yield
    FAKE_DEVICE.reset()


def _complete_chain(ring, step):
    """Read the whole chain once the device executed it."""
    FAKE_DEVICE.complete_all()
    return ring.read(step)


def test_layer_one_chain_is_additive_in_every_mode():
    rng = random.Random(20261219)
    for with_draft in (False, True, False, True):
        ring = make_ring()
        durations = [rng.uniform(50.0, 50000.0) for _ in range(5)]
        step = record_step(ring, durations, with_draft=with_draft)
        FAKE_DEVICE.complete_all()
        values = ring.read(step)
        if not with_draft:
            values = values[:4]

        span = ring.span_us(step, st.PREPARE_START, st.DRAFT_END if with_draft else st.SAMPLING_END)
        assert values == pytest.approx(durations[: len(values)], abs=1)
        assert chain_additivity_error_us(values, span) <= 3  # rounding of each stage
        assert chain_additivity_holds(values, span)
        assert chain_additivity_error_us(values, span) / span < 0.01


def test_layer_one_check_rejects_a_broken_chain():
    values = [100, 5000, 200, 300, 800]

    assert chain_additivity_holds(values, sum(values))
    assert not chain_additivity_holds(values, sum(values) * 1.02)  # 2 % of the chain unaccounted
    assert not chain_additivity_holds([100, 5000, None, 300, 800], sum(values))  # a stage is missing
    assert chain_additivity_holds([1, 1, 1, 1, 1], 6)  # within the 50 us absolute tolerance
    assert CHAIN_ABSOLUTE_TOLERANCE_US == 50.0


def test_layer_two_synchronous_baseline_closes_within_5_percent():
    rng = random.Random(7)
    for _ in range(200):
        ring = make_ring()
        FAKE_DEVICE.reset()
        durations = [rng.uniform(20.0, 4000.0) for _ in range(4)]
        # Synchronous scheduling without a draft model: the device is idle
        # when the step starts; the host waits for the output.
        step = record_step(ring, durations, with_draft=False)
        FAKE_DEVICE.complete_to(stamp_us(step, st.SAMPLING_END))
        wall_us = stamp_us(step, st.SAMPLING_END) + COPY_TAIL_US + WAKEUP_US
        visible = ring.read(step)  # what the engine receives for this step

        assert visible[4] is None
        error = sync_closure_error(visible[:4], wall_us, COPY_TAIL_US)
        assert error == pytest.approx(WAKEUP_US / wall_us, abs=1e-3)  # stage values are rounded to 1 us
        assert error < SYNC_CLOSURE_TOLERANCE
        assert sync_closure_holds(visible[:4], wall_us, COPY_TAIL_US)


def test_layer_two_closure_check_rejects_an_unclosed_step():
    values = [100.0, 5000.0, 200.0, 300.0]
    wall = sum(values) + COPY_TAIL_US + WAKEUP_US

    assert sync_closure_holds(values, wall, COPY_TAIL_US)
    assert not sync_closure_holds(values, wall * 1.2, COPY_TAIL_US)  # 20 % of the step elsewhere
    assert not sync_closure_holds(values + [None], wall, COPY_TAIL_US)
    assert sync_closure_error(values, 0.0) is None


def _overlapped_step(ring, durations, host_us, overlap):
    """One step of asynchronous scheduling with MTP, in steady state.

    The host work of a step and the device chain overlap by ``overlap`` (0:
    fully, 1: not at all); the period between two steps is what is left.
    """
    step = record_step(ring, durations)
    # The output becomes ready when the device passed sampling; the draft
    # of the step is still running and is reported as missing.
    FAKE_DEVICE.complete_to(stamp_us(step, st.SAMPLING_END))
    at_output = ring.read(step)
    device_us = sum(durations)
    period_us = max(host_us, device_us) + overlap * min(host_us, device_us) + COPY_TAIL_US
    complete = _complete_chain(ring, step)
    return step, at_output, complete, period_us


def test_layer_two_async_and_mtp_steps_satisfy_the_envelope():
    rng = random.Random(11)
    for overlap in (0.0, 0.3, 1.0):
        for host_us in (150.0, 3000.0, 20000.0):
            ring = make_ring()
            FAKE_DEVICE.reset()
            durations = [rng.uniform(20.0, 5000.0) for _ in range(5)]
            step, at_output, complete, period_us = _overlapped_step(ring, durations, host_us, overlap)

            # At output time the step cannot be checked: its draft is missing.
            assert at_output[4] is None and step_envelope(at_output, period_us, host_us) is None
            device_us = stage_sum_us(complete)
            assert chain_additivity_holds(complete, ring.span_us(step, st.PREPARE_START, st.DRAFT_END))
            result = step_envelope(complete, period_us, host_us, COPY_TAIL_US)

            assert result is not None and result.holds
            expected_benefit = host_us + device_us - period_us
            assert result.overlap_benefit_us == pytest.approx(expected_benefit)
            # No overlap: nothing was gained; full overlap: the smaller side was hidden.
            if overlap == 0.0:
                assert result.overlap_benefit_us == pytest.approx(min(host_us, device_us) - COPY_TAIL_US, abs=3)
            if overlap == 1.0:
                assert result.overlap_benefit_us == pytest.approx(-COPY_TAIL_US, abs=3)


def test_layer_two_envelope_check_rejects_a_period_outside_the_envelope():
    values = [100.0, 5000.0, 200.0, 300.0, 800.0]
    host_us = 1000.0

    inside = step_envelope(values, 7000.0, host_us, COPY_TAIL_US)  # between 6400 and 7430
    assert inside is not None and inside.holds
    too_short = step_envelope(values, 3000.0, host_us, COPY_TAIL_US)  # below max(host, device)
    assert too_short is not None and not too_short.lower_ok and too_short.upper_ok
    too_long = step_envelope(values, 12000.0, host_us, COPY_TAIL_US)  # above host + device + copy tail
    assert too_long is not None and too_long.lower_ok and not too_long.upper_ok
    slack = step_envelope(values, 3000.0, host_us, COPY_TAIL_US, slack_us=4000.0)
    assert slack is not None and slack.holds
    assert step_envelope([100, None, 200, 300, 800], 7000.0, host_us) is None


def test_fifteen_second_synthetic_request_conservation():
    """One request, prefill plus decode steps with MTP, in asynchronous scheduling."""
    rng = random.Random(42)
    ring = make_ring(num_slots=4)
    started = time.monotonic()
    num_steps = 4000
    request_stages = [0.0] * 5
    reported_stages = [0.0] * 5
    overlaps = []
    for index in range(num_steps):
        # A prefill step is long in forward, decode steps in the draft.
        scale = 40.0 if index == 0 else 1.0
        durations = [
            rng.uniform(20.0, 80.0),
            rng.uniform(3000.0, 9000.0) * scale,
            rng.uniform(100.0, 300.0) * scale,
        ] + [rng.uniform(50.0, 150.0) * scale, rng.uniform(200.0, 600.0) * scale]
        host_us = rng.uniform(100.0, 1500.0)
        step, at_output, complete, period_us = _overlapped_step(ring, durations, host_us, rng.random())
        assert complete == pytest.approx(durations, abs=1)
        assert at_output[4] is None  # the draft is read as missing at output time

        assert chain_additivity_holds(complete, ring.span_us(step, st.PREPARE_START, st.DRAFT_END))
        result = step_envelope(complete, period_us, host_us, COPY_TAIL_US)
        assert result is not None and result.holds
        overlaps.append(result.overlap_benefit_us)

        for stage, microseconds in enumerate(durations):
            request_stages[stage] += microseconds
            reported_stages[stage] += complete[stage]

    elapsed = time.monotonic() - started
    assert elapsed < 15.0
    # Request-level conservation: what the steps reported adds up to the
    # device work of the request, one microsecond of rounding per step.
    assert reported_stages == pytest.approx(request_stages, abs=num_steps)
    assert len(overlaps) == num_steps and min(overlaps) >= -COPY_TAIL_US - 3  # stage rounding
