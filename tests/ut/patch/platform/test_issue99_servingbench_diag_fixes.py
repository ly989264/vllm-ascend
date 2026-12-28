# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Permanent adversarial regression tests for Issue #99 fixes in ``patch_servingbench_diag`` and Ascend schedulers.

Covers:
- P0-2 / REPRO-3c: open KV fetch stages settled on abort/timeout in ``_wrap_free_request``, and
  ``BalanceScheduler`` / ``RecomputeScheduler`` / ``DyntraLBScheduler`` emitting ``_set_kv_fetch_stage``.
- P0-4: ``VLLM_ASCEND_SERVINGBENCH_DIAG`` kill switch (import-time + runtime) and ``_ascend_diag``
  carrier suppression under ``VLLM_USE_RUST_FRONTEND=1``, ``VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER=0``,
  or an unwrapped ``OutputProcessor.process_outputs``.
- P0-7b / REPRO 5: mixed-batch 1 prefill + 9 decodes eliminates 368x ``other`` cross-contamination,
  and waiting-queue failed peeks never double-count ``queued_time``.
- P1-2: trailing ``update_block_hashes`` flushed before ``_free_request``; ``_accumulate_step`` skips
  ``failed_kv_load_req_ids`` and finished requests.
- P1-7a: ``_resolve_scheduler_base`` returns ``None`` instead of raising ``StopIteration`` on unexpected MRO.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.stats import (
    KV_FETCH_COMPLETED_WAITING,
    KV_FETCH_IN_PROGRESS,
    KV_FETCH_WAITING_TO_START,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from tests.ut.patch.platform.test_patch_servingbench_diag import (
    BLOCK_SIZE,
    DIAG_KEY,
    _make_scheduler,
    _warm_up,
    create_request,
)
from vllm_ascend.patch.platform import patch_servingbench_diag as diag

REPO_ROOT = Path(__file__).resolve().parents[4]


# ---- P0-2 / REPRO-3c: open KV fetch stage settled on abort & custom schedulers emit stages ---------------


@pytest.mark.parametrize(
    ("open_stage", "expected_index"),
    [
        (KV_FETCH_WAITING_TO_START, 0),
        (KV_FETCH_IN_PROGRESS, 1),
        (KV_FETCH_COMPLETED_WAITING, 2),
    ],
)
def test_repro_3c_aborted_mid_kv_fetch_records_open_stage_duration(monkeypatch, open_stage, expected_index):
    """REPRO-3c: A request aborted/timed-out after stalling 200ms in KV_FETCH_IN_PROGRESS must record
    that 200ms in ``diag['kv'][1]`` rather than reporting ``None``."""
    clock_ns = [1_000_000_000]
    monkeypatch.setattr(diag.time, "monotonic_ns", lambda: clock_ns[0])

    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)
    request = create_request(request_id=99, num_tokens=32, max_tokens=4, block_size=BLOCK_SIZE)
    scheduler.add_request(request)

    # Walk into the target open stage, then stall 200 ms before aborting via _free_request.
    if open_stage == KV_FETCH_WAITING_TO_START:
        scheduler._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)
    elif open_stage == KV_FETCH_IN_PROGRESS:
        scheduler._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)
        clock_ns[0] += 5_000_000  # 5 ms queue wait
        scheduler._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
    else:
        scheduler._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)
        clock_ns[0] += 5_000_000
        scheduler._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
        clock_ns[0] += 10_000_000
        scheduler._set_kv_fetch_stage(request, KV_FETCH_COMPLETED_WAITING)

    # Stall 200 ms and abort without ever advancing to the next stage.
    clock_ns[0] += 200_000_000
    request.status = RequestStatus.FINISHED_ABORTED
    result = scheduler._free_request(request)
    params = result[0] if isinstance(result, tuple) else result

    assert params is not None and DIAG_KEY in params
    kv = params[DIAG_KEY]["kv"]
    assert kv[expected_index] == 200_000
    if expected_index >= 1:
        assert kv[0] == 5_000
    if expected_index >= 2:
        assert kv[1] == 10_000


def test_ascend_custom_schedulers_wire_kv_fetch_stage_transitions():
    """P0-2: BalanceScheduler, RecomputeScheduler, and DyntraLBScheduler all invoke
    ``_set_kv_fetch_stage`` across remote KV pull transitions."""
    from vllm_ascend.core.dyntra_lb_scheduler import DyntraLBScheduler
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler
    from vllm_ascend.patch.platform.patch_balance_schedule import BalanceScheduler

    for cls in (BalanceScheduler, RecomputeScheduler, DyntraLBScheduler):
        src = inspect.getsource(cls.schedule)
        assert "_set_kv_fetch_stage" in src, f"{cls.__name__}.schedule missing _set_kv_fetch_stage"
        assert "KV_FETCH_WAITING_TO_START" in src, f"{cls.__name__}.schedule missing KV_FETCH_WAITING_TO_START"
        assert "KV_FETCH_IN_PROGRESS" in src, f"{cls.__name__}.schedule missing KV_FETCH_IN_PROGRESS"

    prefetch_src = inspect.getsource(DyntraLBScheduler._run_lb_kv_prefetch)
    assert "_set_kv_fetch_stage" in prefetch_src
    assert "KV_FETCH_WAITING_TO_START" in prefetch_src
    assert "KV_FETCH_IN_PROGRESS" in prefetch_src


# ---- P0-4: Emergency kill switch and _ascend_diag carrier leak prevention --------------------------------


@pytest.mark.parametrize("off_value", ["0", "false", "off", "NO"])
def test_env_kill_switch_skips_import_and_runtime_patching(monkeypatch, off_value):
    """P0-4: Setting VLLM_ASCEND_SERVINGBENCH_DIAG=0/false/off/no completely skips loading
    ``patch_servingbench_diag`` at import time and short-circuits runtime wrappers."""
    env = os.environ.copy()
    env["VLLM_ASCEND_SERVINGBENCH_DIAG"] = off_value
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.setdefault("VLLM_VERSION", "0.35.0")
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tests.ut.conftest, vllm_ascend.patch.platform; "
            "print('LOADED' if 'vllm_ascend.patch.platform.patch_servingbench_diag' in sys.modules else 'SKIPPED')",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert probe.stdout.strip().splitlines()[-1] == "SKIPPED"

    # Runtime toggle also disables diag_enabled() and suppresses carrier injection.
    monkeypatch.setenv("VLLM_ASCEND_SERVINGBENCH_DIAG", off_value)
    assert diag.diag_enabled() is False
    assert diag._carrier_enabled() is False


def test_carrier_suppressed_under_rust_frontend_or_unwrapped_output_processor(monkeypatch):
    """P0-4: EngineCore must NEVER inject ``_ascend_diag`` into ``kv_transfer_params`` when
    ``VLLM_USE_RUST_FRONTEND=1``, when ``VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER=0``, or when
    ``OutputProcessor.process_outputs`` is not wrapped to strip it."""
    scheduler = _make_scheduler(diag._SCHEDULER)
    _warm_up(scheduler)

    # 1. VLLM_USE_RUST_FRONTEND=1 blocks carrier injection while preserving legitimate connector params.
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    assert diag._carrier_enabled() is False
    req1 = create_request(request_id=101, num_tokens=16, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(req1)
    req1.status = RequestStatus.FINISHED_ABORTED
    res1 = scheduler._free_request(req1)
    assert (res1[0] if isinstance(res1, tuple) else res1) is None

    # 2. VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER=0 blocks carrier injection.
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    monkeypatch.setenv("VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER", "0")
    assert diag._carrier_enabled() is False
    req2 = create_request(request_id=102, num_tokens=16, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(req2)
    req2.status = RequestStatus.FINISHED_ABORTED
    res2 = scheduler._free_request(req2)
    assert (res2[0] if isinstance(res2, tuple) else res2) is None

    # 3. Unwrapped OutputProcessor.process_outputs (when mount did not occur) blocks carrier injection.
    monkeypatch.delenv("VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER", raising=False)
    monkeypatch.setattr(diag, "_OUTPUT_PROCESSOR_MOUNTED", False)
    orig_process_outputs = OutputProcessor.process_outputs
    monkeypatch.setattr(OutputProcessor, "process_outputs", lambda self, *a, **kw: None)
    assert diag._carrier_enabled() is False
    req3 = create_request(request_id=103, num_tokens=16, max_tokens=1, block_size=BLOCK_SIZE)
    scheduler.add_request(req3)
    req3.status = RequestStatus.FINISHED_ABORTED
    res3 = scheduler._free_request(req3)
    assert (res3[0] if isinstance(res3, tuple) else res3) is None

    # Restoring wrapped OutputProcessor re-enables carrier injection.
    monkeypatch.setattr(OutputProcessor, "process_outputs", orig_process_outputs)
    assert diag._carrier_enabled() is True


def test_adv_2_carrier_headless_safe_default_and_profiler_wrap_resilience(monkeypatch):
    """ADV-2 / P0-B:
    1. In default ``auto`` mode, a ``--headless`` EngineCore process MUST NOT inject ``_ascend_diag``
       over ZMQ (even though EngineCore itself imported and marked ``OutputProcessor.process_outputs``).
    2. Explicit ``VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER=1`` opts in for Ascend-to-Ascend headless
       deployments, while ``VLLM_USE_RUST_FRONTEND=1`` still forcibly disables it.
    3. Post-hoc wrapping of ``OutputProcessor.process_outputs`` by ``ms_service_profiler`` (both with
       ``@functools.wraps`` and with a plain lambda/closure omitting ``__wrapped__``) MUST NOT kill
       cluster-wide diagnostics.
    """
    import functools

    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_HEADLESS_ENGINE", raising=False)

    # 1. --headless defaults to safe False in auto mode and logs info_once.
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", "DeepSeek-V3", "--headless", "--data-parallel-size", "8"])
    assert diag._carrier_enabled() is False

    # Also --api-server-count=0 and VLLM_ASCEND_HEADLESS_ENGINE=1 propagate headless suppression.
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", "DeepSeek-V3", "--api-server-count", "0"])
    assert diag._carrier_enabled() is False
    monkeypatch.setattr(sys, "argv", ["python", "-c", "EngineCoreProc"])
    monkeypatch.setenv("VLLM_ASCEND_HEADLESS_ENGINE", "1")
    assert diag._carrier_enabled() is False

    # 2. Explicit opt-in CARRIER=1 enables carrier in headless mode, unless RUST frontend is enabled.
    monkeypatch.setenv("VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER", "1")
    assert diag._carrier_enabled() is True
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    assert diag._carrier_enabled() is False

    # 3. Non-headless cluster remains enabled after ms_service_profiler wraps OutputProcessor.process_outputs.
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_SERVINGBENCH_DIAG_CARRIER", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_HEADLESS_ENGINE", raising=False)
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", "DeepSeek-V3"])

    orig_wrapped = OutputProcessor.process_outputs

    # 3a. @functools.wraps post-hoc wrapper preserves __wrapped__ chain even if module flag is False.
    @functools.wraps(orig_wrapped)
    def wraps_profiler(self, *a, **kw):
        return orig_wrapped(self, *a, **kw)

    delattr(wraps_profiler, diag._WRAP_MARK)
    monkeypatch.setattr(OutputProcessor, "process_outputs", wraps_profiler)
    monkeypatch.setattr(diag, "_OUTPUT_PROCESSOR_MOUNTED", False)
    assert diag._carrier_enabled() is True

    # 3b. Plain lambda closure without __wrapped__ (ms_service_profiler style) works via BOTH
    #     closure traversal AND _OUTPUT_PROCESSOR_MOUNTED module flag.
    monkeypatch.setattr(OutputProcessor, "process_outputs", lambda self, *a, **kw: orig_wrapped(self, *a, **kw))
    assert diag._carrier_enabled() is True
    monkeypatch.setattr(diag, "_OUTPUT_PROCESSOR_MOUNTED", True)
    assert diag._carrier_enabled() is True


# ---- P0-7b / REPRO 5: Mixed batch contamination & waiting-queue double-counting -------------------------


def test_repro_5a_mixed_batch_eliminates_368x_schedule_other_contamination():
    """REPRO 5 Case A: 1 heavy prefill (hash=1000, lookup=2000, alloc=500) + 9 decodes (alloc=10 each)
    with outer_us=3690 (shared overhead=100us). Each decode must report other=100us, NOT 3680us."""
    req_p = SimpleNamespace(request_id="prefill-1", _ascend_sched_pending=[1000, 2000, 500])
    req_ds = [
        SimpleNamespace(request_id=f"decode-{i}", _ascend_sched_pending=[0, 0, 10], _ascend_sched_scheduled=True)
        for i in range(9)
    ]
    all_reqs = [req_p, *req_ds]
    sched = SimpleNamespace(requests={r.request_id: r for r in all_reqs})
    out = SimpleNamespace(num_scheduled_tokens={r.request_id: 1 for r in all_reqs})

    diag._fold_schedule(sched, out, 3690, all_reqs)

    assert diag._sched_group(req_p._ascend_sched[0]) == [1000, 2000, 500, 100]
    for req_d in req_ds:
        assert diag._sched_group(req_d._ascend_sched[1]) == [0, 0, 10, 100]


def test_repro_5b_waiting_request_peeks_do_not_double_count_queued_time():
    """REPRO 5 Case B: A waiting request peeked 20 times during 20x2ms decode steps must accumulate
    zero schedule time while unscheduled so its waiting wall time is not double-counted with queued_time."""
    req_wait = SimpleNamespace(request_id="wait-1")
    sched = SimpleNamespace(requests={"wait-1": req_wait})
    empty_out = SimpleNamespace(num_scheduled_tokens={})

    for _ in range(20):
        req_wait._ascend_sched_pending = [0, 50, 30]
        diag._fold_schedule(sched, empty_out, 2000, [req_wait])

    assert getattr(req_wait, "_ascend_sched", None) is None

    # Scheduled on step 21.
    req_wait._ascend_sched_pending = [0, 50, 100]
    diag._fold_schedule(sched, SimpleNamespace(num_scheduled_tokens={"wait-1": 128}), 2000, [req_wait])

    grp = diag._sched_group(req_wait._ascend_sched[0])
    assert grp == [0, 50, 100, 1850]
    assert sum(grp) == 2000  # 2 ms, NOT 42 ms!


# ---- P1-2: Trailing update_block_hashes flush & _accumulate_step filtering ------------------------------


def test_p1_2_trailing_update_block_hashes_flushed_and_failed_or_finished_skipped():
    """P1-2:
    1) Out-of-schedule ``update_block_hashes`` recorded after the last ``schedule()`` is flushed into
       ``diag['sched']`` before ``_free_request`` builds the payload.
    2) ``_accumulate_step`` skips requests in ``failed_kv_load_req_ids`` / ``failed_recving`` and
       already-finished requests.
    """
    req_ok = SimpleNamespace(
        request_id="ok-1",
        is_finished=lambda: False,
        _ascend_sched=[[500, 100, 100, 100], None],
        _ascend_sched_out_pending=[75, 0, 0],
        _ascend_sched_out_us=75,
    )
    diag._flush_pending_sched(req_ok)
    assert diag._sched_group(req_ok._ascend_sched[0]) == [175, 100, 100, 200]
    assert "_ascend_sched_out_pending" not in req_ok.__dict__

    req_failed_mro = SimpleNamespace(request_id="fail-mro", is_finished=lambda: False)
    req_failed_sched = SimpleNamespace(request_id="fail-sched", is_finished=lambda: False)
    req_failed_conn = SimpleNamespace(request_id="fail-conn", is_finished=lambda: False)
    req_finished = SimpleNamespace(request_id="done-1", is_finished=lambda: True)
    req_active = SimpleNamespace(request_id="active-1", is_finished=lambda: False)

    scheduler = SimpleNamespace(
        requests={
            r.request_id: r
            for r in (req_failed_mro, req_failed_sched, req_failed_conn, req_finished, req_active)
        },
        failed_recving_kv_req_ids={"fail-sched"},
    )
    kv_conn_out = KVConnectorOutput()
    kv_conn_out.failed_recving = {"fail-conn"}
    mro = SimpleNamespace(
        req_ids=["fail-mro", "fail-sched", "fail-conn", "done-1", "active-1"],
        sampled_token_ids=[[1], [2], [3], [4], [5]],
        kv_connector_output=kv_conn_out,
        ascend_step_us=[10, 20, 30, 40, None],
        failed_kv_load_req_ids={"fail-mro"},
    )

    diag._accumulate_step(scheduler, (None, mro), {})

    assert getattr(req_failed_mro, "_ascend_first", None) is None
    assert getattr(req_failed_sched, "_ascend_first", None) is None
    assert getattr(req_failed_conn, "_ascend_first", None) is None
    assert getattr(req_finished, "_ascend_first", None) is None
    assert req_active._ascend_first == {
        "prepare_inputs": 10,
        "forward": 20,
        "lm_head": 30,
        "sampling": 40,
        "draft": None,
    }


# ---- P1-7a: Safe fallback when Scheduler MRO does not match expected upstream module --------------------


def test_p1_7a_resolve_scheduler_base_returns_none_without_stop_iteration(monkeypatch):
    """P1-7a: An unexpected Scheduler MRO must never raise StopIteration during startup."""

    class _AlienScheduler:
        pass

    monkeypatch.setattr(diag._SCHEDULER_MODULE, "Scheduler", _AlienScheduler)
    assert diag._resolve_scheduler_base(diag._SCHEDULER_MODULE) is None
