# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Permanent adversarial regression tests for Issue #99 fixes in ``step_timing`` and ``NPUModelRunner``.

Covers:
- P0-7c / REPRO 7: MTP delayed ``draft`` is NEVER misattributed from Step 1 (Req A) to Step 2 (Req B),
  and Step 2's completed draft is backfilled under its own tag rather than silently dropped when Step 3
  arrives ready.
- P0-7d: ``kv_connector.pre_forward`` synchronous KV load is excluded from ``forward`` and ``prepare_inputs``;
  ``draft_context()`` isolates ``speculator.propose()`` from non-draft ``sample_tokens()`` overhead.
- P0-11 / REPRO 10: vLLM v0.36.0 ``AsyncKVChecksumOutput`` (``.output``) and nested async output wrappers
  preserve step timing; unrecognized outputs emit ``warning_once`` instead of silently discarding steps.
- P1-4: Pooling models and direct ``NPUModelRunner.pool()`` calls leak zero NPU events.
"""

from __future__ import annotations

import contextlib
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm import logger as logger_module
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from tests.ut.worker.test_step_stage_timing import (
    _DEVICE,
    _AsyncOutput,
    _FakeEvent,
    _load_model,
    _make_runner,
    _ring,
    _scheduler_output,
    upstream_model_execution_patches,
)
from vllm_ascend.worker.v2 import step_timing as st


@pytest.fixture(autouse=True)
def _reset_device():
    _DEVICE.reset()
    yield
    _DEVICE.reset()


# ---- P0-7c / REPRO 7: No cross-step MTP draft misattribution or silent drop -----------------------------


def test_repro_7_mtp_delayed_draft_never_misattributed_or_silently_dropped():
    """REPRO 7:
    - Step 1 (Req A, draft=10ms): still running when Step 1 read -> r1[4] is None.
    - Step 2 (Req B, draft=3ms): Step 1 draft finished, Step 2 draft still running ->
      r2[4] MUST be None (NEVER Req A's 10000us!), and Req A's 10000us is backfilled under tag 'step-1'.
    - Step 3 (Req C, draft=7ms): Step 2 draft finished AND Step 3 draft already finished ->
      r3[4] == 7000us, AND Step 2's 3000us draft is backfilled under tag 'step-2' (NOT dropped!).
    """

    class _ManualEvent:
        def __init__(self):
            self.ts = 0.0
            self.done = True

        def record(self, stream):
            self.ts = stream["t"]

        def query(self):
            return self.done

        def elapsed_time(self, other):
            return other.ts - self.ts

    stream = {"t": 0.0}
    published: list[tuple[str, list[int | None]]] = []
    ring = st.StepStageEventRing(
        new_event=_ManualEvent,
        current_stream=lambda: stream,
        capturing=lambda: False,
        on_read=lambda vals, tag: published.append((tag, vals)),
    )

    def run_step(tag: str, durations_ms: list[float], draft_ready_now: bool):
        ring.begin_step(tag=tag)
        for boundary, duration in enumerate([0.0, *durations_ms]):
            stream["t"] += duration
            ring.mark(boundary)
        step = ring.take_step()
        step.events[st.DRAFT_END].done = draft_ready_now
        return step

    s1 = run_step("step-1-req-A", [1.0, 20.0, 2.0, 1.0, 10.0], draft_ready_now=False)
    r1 = ring.read(s1)

    s1.events[st.DRAFT_END].done = True
    s2 = run_step("step-2-req-B", [1.0, 5.0, 1.0, 1.0, 3.0], draft_ready_now=False)
    r2 = ring.read(s2)

    s2.events[st.DRAFT_END].done = True
    s3 = run_step("step-3-req-C", [1.0, 5.0, 1.0, 1.0, 7.0], draft_ready_now=True)
    r3 = ring.read(s3)

    assert r1 == [1000, 20000, 2000, 1000, None]
    assert r2 == [1000, 5000, 1000, 1000, None]  # NEVER Req A's 10000us!
    assert r3 == [1000, 5000, 1000, 1000, 7000]  # Step 3's own 7000us!
    # Every step is published ONCE as a single complete 5-stage row under its original tag (never split
    # into duplicate partial rows and never dropping Step 2).
    assert published == [
        ("step-1-req-A", [1000, 20000, 2000, 1000, 10000]),
        ("step-2-req-B", [1000, 5000, 1000, 1000, 3000]),
        ("step-3-req-C", [1000, 5000, 1000, 1000, 7000]),
    ]


def test_adv_1_mtp_async_draft_backfills_servingbench_diag_and_emits_single_trace_line():
    """ADV-1 / P0-A: Under asynchronous MTP scheduling where ``DRAFT_END`` finishes after ``get_output()``,
    delayed drafts must ride ``AscendModelRunnerOutput.ascend_backfilled_drafts`` across IPC back to
    EngineCore ``_accumulate_step`` so ``diag['first'][4]`` and ``diag['rest'][4]`` are populated accurately
    (never 100% ``None`` and never double-counting ``steps``), while Mode 2 ``on_read`` emits exactly ONE
    complete 5-column ``profile_stages`` line per ``step_key``."""
    from multiprocessing.reduction import ForkingPickler

    from vllm_ascend.patch.platform import patch_servingbench_diag as diag

    class _ManualEvent:
        def __init__(self):
            self.ts = 0.0
            self.done = True

        def record(self, stream):
            self.ts = stream["t"]

        def query(self):
            return self.done

        def elapsed_time(self, other):
            return other.ts - self.ts

    trace_lines: list[str] = []

    def _trace_on_read(step_us, step_key=None):
        stages = "|".join("-" if v is None else str(v) for v in step_us)
        trace_lines.append(f"profile_stages: decode_10.0.0.1|{step_key or '-'}|{stages}")

    stream = {"t": 0.0}
    ring = st.StepStageEventRing(
        new_event=_ManualEvent,
        current_stream=lambda: stream,
        capturing=lambda: False,
        on_read=_trace_on_read,
    )

    class _SimpleAsyncOutput(AsyncModelRunnerOutput):
        def __init__(self, mro: ModelRunnerOutput):
            self.model_runner_output = mro

        def get_output(self) -> ModelRunnerOutput:
            return self.model_runner_output

        def get_kv_connector_output(self):
            return None

    req = SimpleNamespace(request_id="req-mtp-1", is_finished=lambda: False)
    scheduler = SimpleNamespace(requests={"req-mtp-1": req})
    prev_step = None

    for step_idx in range(1, 6):
        if prev_step is not None:
            prev_step.events[st.DRAFT_END].done = True
        ring.begin_step(tag=f"core0-step-{step_idx}", req_ids=("req-mtp-1",))
        for boundary, dur_ms in (
            (st.PREPARE_START, 0.0),
            (st.FORWARD_START, 1.0),
            (st.FORWARD_END, 10.0),
            (st.SAMPLING_START, 0.5),
            (st.SAMPLING_END, 0.5),
            (st.DRAFT_START, 0.2),
            (st.DRAFT_END, 4.0),  # 4000 us real MTP draft on every step
        ):
            stream["t"] += dur_ms
            ring.mark(boundary)
        cur_step = ring.take_step()
        cur_step.events[st.DRAFT_END].done = False  # still running when copy_event completes

        async_out = _SimpleAsyncOutput(
            st.AscendModelRunnerOutput.from_output(
                ModelRunnerOutput(req_ids=["req-mtp-1"], sampled_token_ids=[[100, 101]]), None
            )
        )
        assert st.attach_step_timing(async_out, ring, cur_step) is True
        raw_mro = async_out.get_output()
        # Verify cross-process pickle round-trip preserves ascend_backfilled_drafts!
        ipc_mro = ForkingPickler.loads(ForkingPickler.dumps(raw_mro))
        diag._accumulate_step(scheduler, (None, ipc_mro), {})
        prev_step = cur_step

    built = diag._build_diag(req)
    # Step 1's 4000us draft landed in first[4], Steps 2..4's 3x4000=12000us drafts landed in rest[4],
    # and rest.steps is still exactly 4 (backfills never double-count steps or tokens).
    assert built["first"] == [1000, 10000, 500, 500, 4000]
    assert built["rest"] == [4000, 40000, 2000, 2000, 12000, 4, 8]

    # Mode 2 trace emitted EXACTLY ONE complete 5-column profile_stages line per completed step (no duplicates!).
    for idx in range(1, 5):
        matching = [ln for ln in trace_lines if f"|core0-step-{idx}|" in ln]
        assert matching == [f"profile_stages: decode_10.0.0.1|core0-step-{idx}|1000|10000|500|500|4000"]
    # Step 5 is still pending on device until drained/flushed.
    assert [ln for ln in trace_lines if "|core0-step-5|" in ln] == []

    # When Step 5's draft finishes on device and a flush / subsequent step drains it, Step 5 emits ONCE too.
    prev_step.events[st.DRAFT_END].done = True
    step5_backfills = ring.flush_pending_drafts()
    assert step5_backfills == [(("req-mtp-1",), 4000)]
    assert [ln for ln in trace_lines if "|core0-step-5|" in ln] == [
        "profile_stages: decode_10.0.0.1|core0-step-5|1000|10000|500|500|4000"
    ]
    # And if that backfill rides an empty/other-req step into EngineCore before req-mtp-1 is freed:
    follow_mro = st.AscendModelRunnerOutput.from_output(ModelRunnerOutput(req_ids=[]), None, step5_backfills)
    diag._accumulate_step(scheduler, (None, follow_mro), {})
    assert diag._build_diag(req)["rest"] == [4000, 40000, 2000, 2000, 16000, 4, 8]


# ---- P0-7d: Tight boundaries around kv_connector.pre_forward and speculator.propose ---------------------


def test_p0_7d_kv_connector_pre_forward_excluded_from_forward_and_prepare_inputs():
    """P0-7d: Synchronous KV transfer inside ``kv_connector.pre_forward()`` (50 ms) must not inflate
    ``forward`` or ``prepare_inputs``, and ``finish_forward()`` must not inflate ``forward``."""
    ring = _ring()
    runner = _make_runner(ring=ring)
    st.bind_forward_start(runner, ring)
    _load_model(runner)

    class _SyncKVConnector:
        def pre_forward(self, *args, **kwargs):
            _DEVICE.enqueue(50_000.0)  # 50 ms synchronous KV load!

        def finish_forward(self, *args, **kwargs):
            _DEVICE.enqueue(2_000.0)

    runner.kv_connector = _SyncKVConnector()

    def upstream_execute(self, *args, **kwargs):
        _DEVICE.enqueue(1_000.0)  # prepare_inputs: 1 ms
        self.step_timing.forward_start()
        self.kv_connector.pre_forward()
        _DEVICE.enqueue(5_000.0)  # pure target forward: 5 ms
        self.kv_connector.finish_forward()

    with upstream_model_execution_patches(), patch.object(GPUModelRunner, "execute_model", upstream_execute):
        runner.execute_model(_scheduler_output())
        output = runner.sample_tokens(None)

    _DEVICE.complete_to(_DEVICE.enqueue_us)
    step_us = output.get_output().ascend_step_us
    assert step_us[0] == pytest.approx(1_000, abs=1)  # prepare_inputs = 1 ms (excludes 50 ms pre_forward)
    assert step_us[1] == pytest.approx(5_000, abs=1)  # forward = 5 ms (excludes 50 ms pre_forward & 2 ms finish)


def test_p0_7d_draft_context_isolates_speculator_propose_from_sample_tokens_overhead():
    """P0-7d: Non-draft work between ``sample()`` and ``draft_context()`` (e.g. ``pp_handler.broadcast``,
    ``prompt_logprobs``, ``post_forward``) and after ``draft_context()`` (``finalize_step``) must not
    inflate the ``draft`` stage."""
    ring = _ring()
    runner = _make_runner(ring=ring)
    st.bind_forward_start(runner, ring)
    _load_model(runner)
    runner.speculator = SimpleNamespace()

    def upstream_execute(self, *args, **kwargs):
        _DEVICE.enqueue(500.0)
        self.step_timing.forward_start()
        _DEVICE.enqueue(4_000.0)

    def upstream_sample_tokens(self, grammar_output):
        _DEVICE.enqueue(200.0)  # lm_head
        self.model_state.compute_sample_logits(None)
        _DEVICE.enqueue(300.0)  # sampling
        ring.mark(st.SAMPLING_END)
        _DEVICE.enqueue(2_000.0)  # non-draft: broadcast + prompt_logprobs + post_forward
        with self.draft_context():
            _DEVICE.enqueue(3_000.0)  # pure speculator.propose(): 3 ms
        _DEVICE.enqueue(1_500.0)  # non-draft: finalize_step
        return _AsyncOutput(ModelRunnerOutput(req_ids=["req-0"]))

    with (
        upstream_model_execution_patches(),
        patch.object(GPUModelRunner, "execute_model", upstream_execute),
        patch.object(GPUModelRunner, "sample_tokens", upstream_sample_tokens),
        patch.object(GPUModelRunner, "draft_context", lambda self: contextlib.nullcontext()),
    ):
        runner.execute_model(_scheduler_output())
        output = runner.sample_tokens(None)

    _DEVICE.complete_to(_DEVICE.enqueue_us)
    step_us = output.get_output().ascend_step_us
    assert step_us == pytest.approx([500, 4_000, 200, 300, 3_000], abs=1)


# ---- P0-11 / REPRO 10: vLLM v0.36.0 AsyncKVChecksumOutput & warning_once on discard ---------------------


def test_repro_10_async_kv_checksum_output_and_nested_wrapper_preserve_timing():
    """REPRO 10 / P0-11: ``AsyncKVChecksumOutput`` (whose inner field is ``.output`` instead of
    ``.model_runner_output``) and nested async output chains must preserve ``ascend_step_us``."""

    class _FakeAsyncKVChecksumOutput(AsyncModelRunnerOutput):
        def __init__(self, inner):
            self.output = inner

        def get_output(self):
            return self.output.get_output() if isinstance(self.output, AsyncModelRunnerOutput) else self.output

        def get_kv_connector_output(self):
            return None

    # Case 1: direct AsyncKVChecksumOutput(ModelRunnerOutput)
    ring = _ring()
    runner = _make_runner(ring=ring)
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    boundaries = (st.FORWARD_START, st.FORWARD_END, st.SAMPLING_START, st.SAMPLING_END)
    for boundary, us in zip(boundaries, (100, 5000, 200, 300)):
        _DEVICE.enqueue(us)
        ring.mark(boundary)
    wrapped = runner._finish_step_timing(_FakeAsyncKVChecksumOutput(ModelRunnerOutput(req_ids=["r1"])))
    _DEVICE.complete_to(_DEVICE.enqueue_us)
    result = wrapped.get_output()
    assert isinstance(result, st.AscendModelRunnerOutput)
    assert result.ascend_step_us == pytest.approx([100, 5000, 200, 300, None], abs=1)
    assert ring.tripped is None

    # Case 2: nested AsyncKVChecksumOutput(AsyncOutput(ModelRunnerOutput))
    ring.begin_step()
    ring.mark(st.PREPARE_START)
    for boundary, us in zip(boundaries, (50, 2500, 100, 150)):
        _DEVICE.enqueue(us)
        ring.mark(boundary)
    nested = _FakeAsyncKVChecksumOutput(_AsyncOutput(ModelRunnerOutput(req_ids=["r2"])))
    wrapped2 = runner._finish_step_timing(nested)
    _DEVICE.complete_to(_DEVICE.enqueue_us)
    result2 = wrapped2.get_output()
    assert isinstance(result2, st.AscendModelRunnerOutput)
    assert result2.ascend_step_us == pytest.approx([50, 2500, 100, 150, None], abs=1)
    assert ring.tripped is None


def test_p0_11_unsupported_runner_output_logs_warning_once_when_discarded(caplog):
    """P0-11: Falling into ``ring.discard(step)`` for an unrecognized output type must log a warning once."""
    logger_module._print_warning_once.cache_clear()
    ring = _ring()
    runner = _make_runner(ring=ring)

    with caplog.at_level(logging.WARNING, logger="vllm"):
        for _ in range(3):
            ring.begin_step()
            ring.mark(st.PREPARE_START)
            runner._finish_step_timing(SimpleNamespace(unexpected=True))

    warnings = [r for r in caplog.records if "unsupported runner output type" in r.getMessage()]
    assert len(warnings) == 1
    assert ring.active is False


# ---- P1-4: NPUModelRunner.pool() leaks zero NPU events --------------------------------------------------


def test_p1_4_pooling_model_and_pool_method_leak_zero_npu_events():
    """P1-4: Pooling models must skip ``begin_step()`` (creating 0 events), and even if a step is active
    when ``pool()`` runs or raises, ``pool()`` releases/finishes it without leaking NPU events."""
    created: list[_FakeEvent] = []

    def new_event():
        ev = _FakeEvent()
        created.append(ev)
        return ev

    # Case 1: standard pooling model skips begin_step() entirely.
    ring = _ring(new_event=new_event)
    runner = _make_runner(ring=ring)
    runner.model = SimpleNamespace()
    runner.is_pooling_model = True
    st.bind_forward_start(runner, ring)
    _load_model(runner)

    with (
        upstream_model_execution_patches(),
        patch.object(GPUModelRunner, "pool", lambda self: _AsyncOutput(ModelRunnerOutput(req_ids=["p1"]))),
    ):
        for _ in range(20):
            runner.execute_model(_scheduler_output())
            out = runner.pool()
            out.get_output()

    assert len(created) == 0
    assert ring.active is False

    # Case 2: active step entering pool() directly is finalized/recycled with bounded event reuse.
    runner.is_pooling_model = False
    with (
        upstream_model_execution_patches(),
        patch.object(GPUModelRunner, "pool", lambda self: _AsyncOutput(ModelRunnerOutput(req_ids=["p2"]))),
    ):
        for _ in range(20):
            runner.execute_model(_scheduler_output())
            out = runner.pool()
            _DEVICE.complete_to(_DEVICE.enqueue_us)
            out.get_output()

    assert len(created) == st.NUM_BOUNDARIES  # 1 reusable set across 20 steps, zero leak!
    assert ring.active is False

    # Case 3: exception inside super().pool() still discards active step cleanly.
    def failing_pool(self):
        raise RuntimeError("pool failed")

    with upstream_model_execution_patches(), patch.object(GPUModelRunner, "pool", failing_pool):
        runner.execute_model(_scheduler_output())
        with pytest.raises(RuntimeError, match="pool failed"):
            runner.pool()

    assert ring.active is False
