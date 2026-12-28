# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Permanent adversarial regression tests for Issue #99 fixes in Mode 2 trace and Python 3.9 compatibility.

Covers:
- P0-10 / REPRO-5a: ``msgspec.Struct`` ``SchedulerOutput`` crossing IPC retains matching EngineCore and
  Worker step keys via deterministic content fingerprinting.
- P0-10 / REPRO-5b: unset ``ROLE`` defaults to ``"unknown"`` (no underscore), and ``tools/trace/parse_logs.py``
  uses ``rsplit("_", 1)`` so both ``unknown_<ip>`` and multi-underscore roles parse without ``ValueError``.
- P0-10 / REPRO-5c: ``get_or_set_chat_request_id`` never mutates ``request.request_id`` / ``raw_request_id``,
  preserves ``chatcmpl-`` parity with vLLM, and ``normalize_request_id("order-deadbeef")`` is not truncated.
- P0-10 / REPRO-5d: ``on_stream_item`` ignores role-only / empty / finish-only / usage-only / ``[DONE]``
  frames and counts only real content / reasoning / tool_call tokens.
- P0-10: ``TraceWriter`` registers ``os.register_at_fork(after_in_child=...)`` to reset ``_writer_lock``
  and inherited fds without deadlock.
- P1-7b: ``DyntraLBScheduler.schedule`` and ``AscendMultiModuleMTPSpeculator.propose`` are registered
  and resolvable trace targets.
- P1-6 / REPRO 9: AST check confirming zero Python 3.9 syntax/annotation violations across all touched
  servingbench-diag modules.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import subprocess
import threading
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest

from tests.ut.trace.test_trace_mode2 import _load_parser
from vllm_ascend.trace import hooks
from vllm_ascend.trace import utils as trace_utils

REPO_ROOT = Path(__file__).resolve().parents[3]


class _MockCachedReqs(msgspec.Struct):
    req_ids: list[str]
    num_computed_tokens: list[int]
    num_reqs: int = 1


class _MockSchedulerOutput(msgspec.Struct):
    total_num_scheduled_tokens: int
    num_scheduled_tokens: dict[str, int]
    scheduled_new_reqs: list[str] = []
    scheduled_cached_reqs: _MockCachedReqs | None = None
    finished_req_ids: list[str] = []


# ---- P0-10 / REPRO-5a: msgspec.Struct IPC preserves matching step key -----------------------------------


def test_repro_5a_msgspec_struct_ipc_preserves_matching_enginecore_and_worker_step_keys(monkeypatch):
    """REPRO-5a: A ``msgspec.Struct`` ``SchedulerOutput`` (which strips non-schema dynamic attributes
    during ``msgspec.msgpack.encode/decode``) must produce the EXACT SAME non-empty step key on
    EngineCore (``profile:``) and Worker (``profile_mainmodel:`` / ``profile_mtpmodel:``)."""
    raw_lines: list[str] = []
    monkeypatch.setenv("ROLE", "decode")
    monkeypatch.setattr(hooks, "log_raw", raw_lines.append)
    monkeypatch.setattr(hooks, "log_action", lambda *a, **kw: None)
    monkeypatch.setattr(hooks, "ip_str", lambda: "10.0.0.1")

    scheduler = SimpleNamespace(
        waiting=[],
        kv_cache_config=SimpleNamespace(num_blocks=100),
        kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 80)),
    )
    so_engine = _MockSchedulerOutput(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={"chatcmpl-req-1": 4},
        scheduled_cached_reqs=_MockCachedReqs(req_ids=["chatcmpl-req-1"], num_computed_tokens=[128]),
    )

    # EngineCore schedules step.
    hooks.on_schedule_enter(scheduler, {})
    hooks.on_schedule_exit(scheduler, {}, so_engine)

    # Cross IPC boundary via msgspec.msgpack encode/decode (any non-schema dynamic attr is stripped!).
    wire = msgspec.msgpack.encode(so_engine)
    so_worker = msgspec.msgpack.decode(wire, type=_MockSchedulerOutput)
    assert not hasattr(so_worker, "engine_core_str")

    # Worker executes model and speculator.
    runner = SimpleNamespace()
    hooks.on_execute_model_enter(runner, {"scheduler_output": so_worker})
    hooks.on_execute_model_exit(runner, {"scheduler_output": so_worker}, None)
    spec = SimpleNamespace()
    batch_in = SimpleNamespace(req_ids=["chatcmpl-req-1"], num_tokens=4)
    hooks.on_propose_enter(spec, {"input_batch": batch_in})
    hooks.on_propose_exit(spec, {"input_batch": batch_in}, None)

    # EngineCore finishes step.
    hooks.on_update_from_output_enter(scheduler, {"scheduler_output": so_engine})
    hooks.on_update_from_output_exit(scheduler, {"scheduler_output": so_engine}, {})

    profile_line = next(line for line in raw_lines if line.startswith("profile: "))
    main_line = next(line for line in raw_lines if line.startswith("profile_mainmodel: "))
    mtp_line = next(line for line in raw_lines if line.startswith("profile_mtpmodel: "))

    engine_key = profile_line.split("|")[-1]
    main_key = main_line.split("|")[-1]
    mtp_key = mtp_line.split("|")[-1]
    assert engine_key and engine_key.startswith("core0-step-")
    assert engine_key == main_key == mtp_key


# ---- P1-C / ADV-7: step_fingerprint DP prefix, parse_logs grouping & FIFO duplicate matching -----------


def test_adv_7_step_fingerprint_prefix_parse_logs_no_column_explosion_and_fifo_retry(tmp_path, monkeypatch):
    """ADV-7 / P1-C:
    1. ``step_fingerprint`` embeds a stable ``core0-step-<hex>`` / ``dp<rank>-step-<hex>`` prefix and
       incorporates ``scheduled_spec_decode_tokens`` / ``num_external_computed_tokens`` / block IDs.
    2. ``parse_logs.py`` maps 50 sequential decode steps on one EngineCore (and all-``[a-f]`` hex
       fingerprints) to exactly ONE ``decode_die_load`` column group without NaN / ``ValueError``.
    3. Identical recompute/retry step fingerprints are paired in FIFO order via ``deque`` so attempt 2
       never overwrites attempt 1's main/mtp timings.
    """
    monkeypatch.delenv("VLLM_DP_RANK", raising=False)
    monkeypatch.delenv("VLLM_DP_SIZE", raising=False)

    class _SO(msgspec.Struct):
        total_num_scheduled_tokens: int
        num_scheduled_tokens: dict[str, int]
        scheduled_new_reqs: list[Any] = []
        scheduled_cached_reqs: _MockCachedReqs | None = None
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        num_external_computed_tokens: int = 0
        finished_req_ids: list[str] = []

    # 1. Distinguishing fields differentiate fingerprints; DP owner sets dp<rank> prefix.
    so_a = _SO(1, {"chatcmpl-r1": 1}, scheduled_cached_reqs=_MockCachedReqs(["chatcmpl-r1"], [10]))
    so_b = _SO(
        1,
        {"chatcmpl-r1": 1},
        scheduled_cached_reqs=_MockCachedReqs(["chatcmpl-r1"], [10]),
        scheduled_spec_decode_tokens={"chatcmpl-r1": [42, 43]},
    )
    so_c = _SO(
        1,
        {"chatcmpl-r1": 1},
        scheduled_cached_reqs=_MockCachedReqs(["chatcmpl-r1"], [10]),
        num_external_computed_tokens=16,
    )
    fp_a = hooks.step_fingerprint(so_a)
    fp_b = hooks.step_fingerprint(so_b)
    fp_c = hooks.step_fingerprint(so_c)
    assert fp_a.startswith("core0-step-")
    assert len({fp_a, fp_b, fp_c}) == 3

    dp_owner = SimpleNamespace(
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_size=8, data_parallel_rank=3))
    )
    assert hooks.step_fingerprint(so_a, owner=dp_owner).startswith("dp3-step-")

    # 2. Load tools/trace/parse_logs.py with lightweight pandas/openpyxl stubs if not installed.
    parse_logs = _load_parser()

    # Check _extract_core_group_id directly on 50 sequential steps + all-[a-f] hex + legacy pid-ts.
    sample_fps = [
        hooks.step_fingerprint(_SO(1, {"chatcmpl-r1": 1}, scheduled_cached_reqs=_MockCachedReqs(["chatcmpl-r1"], [i])))
        for i in range(1, 51)
    ]
    sample_fps.extend(["step-abcdefabcdefabcd", "step-1234567890abcdef", "core0-step-abcdefabcdefabcd"])

    class _FakeStrAccessor:
        def __init__(self, vals):
            self._vals = vals

        def strip(self):
            return _FakeSeries([v.strip() for v in self._vals])

        def extract(self, pat, expand=False):
            import re as _re

            out = []
            for v in self._vals:
                m = _re.search(pat, v)
                out.append(m.group(1) if m else None)
            return _FakeSeries(out)

    class _FakeSeries:
        def __init__(self, vals):
            self._vals = list(vals)

        def fillna(self, other):
            if isinstance(other, _FakeSeries):
                return _FakeSeries([a if a is not None else b for a, b in zip(self._vals, other._vals)])
            return _FakeSeries([a if a is not None else other for a in self._vals])

        def astype(self, typ):
            return _FakeSeries([typ(v) for v in self._vals])

        @property
        def str(self):
            return _FakeStrAccessor(self._vals)

    groups = parse_logs._extract_core_group_id(_FakeSeries(sample_fps))._vals
    assert set(groups) == {"0"}, f"Expected single group '0' across 50+ steps & all-[a-f] hex, got {set(groups)}"
    legacy_and_dp = parse_logs._extract_core_group_id(
        _FakeSeries(["12345-1700000000.1", "dp4-step-abcdefabcdefabcd"])
    )._vals
    assert legacy_and_dp == ["12345", "4"]

    # 3. FIFO duplicate fingerprint matching in _collect_engine_core_timing + _set_decode_info:
    dup_key = fp_a
    log_file = tmp_path / "decode_worker.log"
    log_file.write_text(
        "\n".join(
            [
                f"profile_mainmodel: decode_10.0.0.1|10.0|10.5|500.0|{dup_key}",
                f"profile_mtpmodel: decode_10.0.0.1|10.5|10.6|100.0|{dup_key}",
                f"profile_mainmodel: decode_10.0.0.1|20.0|20.8|800.0|{dup_key}",
                f"profile_mtpmodel: decode_10.0.0.1|20.8|20.9|120.0|{dup_key}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    info_map = parse_logs._collect_engine_core_timing(str(tmp_path))
    decode_lines: list[str] = []
    base_profile = (
        f"decode_10.0.0.1|10.0|10.6|600.0|1|128|0|[]|[]|10.0|10.6|600.0|0.1|100|90|89|1|{dup_key}"
    )
    parse_logs._set_decode_info(decode_lines, info_map, base_profile)
    parse_logs._set_decode_info(decode_lines, info_map, base_profile)
    assert len(decode_lines) == 2
    # Attempt 1 keeps 500.0 / 100.0; Attempt 2 keeps 800.0 / 120.0 (no overwrite!).
    assert decode_lines[0].strip().endswith("|10.0|10.5|500.0|10.5|10.6|100.0")
    assert decode_lines[1].strip().endswith("|20.0|20.8|800.0|20.8|20.9|120.0")


# ---- P0-10 / REPRO-5b: Default ROLE="unknown" & parse_logs.py rsplit("_", 1) ----------------------------


def test_repro_5b_default_role_and_parse_logs_rsplit_never_crash(tmp_path, monkeypatch):
    """REPRO-5b: Unset ``ROLE`` defaults to ``"unknown"`` (no underscore), and ``parse_logs.py``
    uses ``rsplit("_", 1)`` so both ``unknown_<ip>`` and legacy ``unknown_role_<ip>`` parse cleanly."""
    monkeypatch.delenv("ROLE", raising=False)
    assert trace_utils.get_role() == "unknown"
    assert "_" not in trace_utils.get_role()

    log_file = tmp_path / "log_pid_1_tid_1.log"
    log_file.write_text(
        "2026-12-28 00:00:00,000 - <<<Action: PD api server get request; Timestamp:10.0; "
        "RequestID:chatcmpl-r1; Role:unknown_10.0.0.1\n"
        "2026-12-28 00:00:00,100 - <<<Action: Start pull kv; Timestamp:10.1; "
        "RequestID:chatcmpl-r1; Role:unknown_role_10.0.0.2\n"
        "2026-12-28 00:00:00,200 - <<<Action: Finish pull kv; Timestamp:10.2; "
        "RequestID:chatcmpl-r1; Role:custom_pd_role_10.0.0.3\n",
        encoding="utf-8",
    )
    parser = _load_parser()
    data_by_request: dict = defaultdict(dict)
    request_role: dict = defaultdict(dict)
    parser._get_step_line(
        r"<<<Action: (.*?); Timestamp:([\d.]+); RequestID:([^;]+)(?:; Role:(\S+))?",
        data_by_request,
        request_role,
        {},
        [],
        [],
        {},
        str(tmp_path),
        log_file.name,
    )

    assert set(data_by_request["chatcmpl-r1"]) == {
        "PD api server get request",
        "Start pull kv",
        "Finish pull kv",
    }
    assert request_role["chatcmpl-r1"] == {
        "unknown": "10.0.0.1",
        "unknown_role": "10.0.0.2",
        "custom_pd_role": "10.0.0.3",
    }


# ---- P0-10 / REPRO-5c: Non-mutating get_or_set_chat_request_id & safe normalize_request_id --------------


def test_repro_5c_chat_request_id_non_mutating_and_normalize_preserves_plain_ids():
    """REPRO-5c:
    - ``get_or_set_chat_request_id`` NEVER mutates ``request.request_id`` or sets ``request.raw_request_id``.
    - Matches vLLM ``OpenAIServingChat`` ``f"chatcmpl-{base_id}"`` even when ``X-Request-Id`` starts
      with ``chatcmpl-``.
    - ``normalize_request_id("order-deadbeef")`` keeps ``"order-deadbeef"`` untouched.
    """
    req_none = SimpleNamespace(request_id=None)
    rid_auto = trace_utils.get_or_set_chat_request_id(req_none, None)
    assert rid_auto.startswith("chatcmpl-")
    assert req_none.request_id is None  # NEVER mutated!
    assert not hasattr(req_none, "raw_request_id")  # NEVER mutated!

    req_with_header = SimpleNamespace(request_id=None)
    raw_req = SimpleNamespace(headers={"x-request-id": "chatcmpl-ext-42"})
    assert trace_utils.get_or_set_chat_request_id(req_with_header, raw_req) == "chatcmpl-chatcmpl-ext-42"
    assert req_with_header.request_id is None

    # Plain user IDs ending in -<8hex> are never truncated; vLLM-prefixed internal suffixes are stripped.
    assert trace_utils.normalize_request_id("order-deadbeef") == "order-deadbeef"
    assert trace_utils.normalize_request_id("bench-00000001") == "bench-00000001"
    assert trace_utils.normalize_request_id("chatcmpl-order-a1b2c3d4") == "chatcmpl-order"
    assert trace_utils.normalize_request_id(SimpleNamespace(external_req_id="chatcmpl-order-deadbeef")) == (
        "chatcmpl-order-deadbeef"
    )


# ---- P0-10 / REPRO-5d: on_stream_item counts only real token deltas -------------------------------------


def test_repro_5d_on_stream_item_ignores_non_token_frames(monkeypatch):
    """REPRO-5d: Role-only, empty-content, finish-only, usage-only, keepalive, and ``[DONE]`` SSE
    frames must NOT be miscounted as decode tokens 1/2/3."""
    actions: list[tuple[str, str]] = []
    monkeypatch.setattr(hooks, "log_action", lambda action, request_id, role=None: actions.append((action, request_id)))

    def sse(payload: dict) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    chunks = [
        ": keepalive\n\n",
        sse({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
        sse({"choices": [{"delta": {}}]}),
        sse({"choices": [{"delta": {"content": "Hello"}}]}),  # real token 1
        sse({"choices": [{"delta": {"reasoning_content": "thought"}}]}),  # real token 2
        sse({"choices": [{"delta": {"tool_calls": [{"id": "c1"}]}}]}),  # real token 3
        sse({"choices": [{"delta": {"content": "world"}}]}),  # real token 4 (not logged)
        sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        sse({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 4}}),
        "data: [DONE]\n\n",
    ]
    serving = object()
    for pos, chunk in enumerate(chunks, start=1):
        hooks.on_stream_item(serving, {"request_id": "chatcmpl-stream-1"}, pos, chunk)

    assert actions == [
        ("First decode output token", "chatcmpl-stream-1"),
        ("Second decode output token", "chatcmpl-stream-1"),
        ("Third decode output token", "chatcmpl-stream-1"),
        ("Finish decode pickle and start response", "chatcmpl-stream-1"),
    ]


# ---- P0-10: TraceWriter os.register_at_fork lock reset --------------------------------------------------


def test_p0_10_trace_writer_after_fork_resets_lock_without_deadlock(tmp_path, monkeypatch):
    """P0-10: ``_after_fork_in_child`` resets a held ``_writer_lock`` and closes inherited fds
    without flushing parent buffers, preventing fork deadlocks."""
    monkeypatch.setattr(trace_utils, "trace_output_directory", str(tmp_path))
    old_writer = trace_utils._writer
    old_lock = trace_utils._writer_lock
    try:
        fake_lock = threading.Lock()
        fake_lock.acquire()  # Simulate another thread holding _writer_lock during os.fork()
        monkeypatch.setattr(trace_utils, "_writer_lock", fake_lock)
        r_fd, w_fd = os.pipe()
        os.close(r_fd)
        fake_file = SimpleNamespace(fileno=lambda: w_fd)
        fake_writer = SimpleNamespace(closed=False, _files={1: fake_file})
        monkeypatch.setattr(trace_utils, "_writer", fake_writer)

        trace_utils._after_fork_in_child()

        assert trace_utils._writer is None
        assert trace_utils._writer_lock is not fake_lock
        assert fake_writer.closed is True
        assert fake_writer._files == {}
        # Child can acquire _writer_lock immediately without deadlocking.
        assert trace_utils._writer_lock.acquire(blocking=False) is True
        trace_utils._writer_lock.release()
        # Inherited fd was closed in child.
        with pytest.raises(OSError):
            os.fstat(w_fd)
    finally:
        monkeypatch.setattr(trace_utils, "_writer", old_writer)
        monkeypatch.setattr(trace_utils, "_writer_lock", old_lock)


# ---- P1-7b: DyntraLBScheduler.schedule & AscendMultiModuleMTPSpeculator.propose covered -----------------


def test_p1_7b_trace_targets_cover_dyntra_lb_scheduler_and_multi_module_mtp_speculator():
    """P1-7b: Both ``DyntraLBScheduler.schedule`` and ``AscendMultiModuleMTPSpeculator.propose`` are
    registered in ``PLATFORM_TARGETS`` / ``WORKER_TARGETS`` and resolve to real methods."""
    platform_labels = {(t.module, t.class_name, t.function) for t in hooks.PLATFORM_TARGETS}
    worker_labels = {(t.module, t.class_name, t.function) for t in hooks.WORKER_TARGETS}

    dyntra_key = ("vllm_ascend.core.dyntra_lb_scheduler", "DyntraLBScheduler", "schedule")
    mtp_key = (
        "vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator",
        "AscendMultiModuleMTPSpeculator",
        "propose",
    )
    assert dyntra_key in platform_labels
    assert mtp_key in worker_labels

    for module_name, class_name, func_name in (dyntra_key, mtp_key):
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        assert callable(getattr(cls, func_name))


# ---- P1-6 / REPRO 9: Python 3.9 AST compatibility across all touched modules ----------------------------


def test_repro_9_py39_ast_compatibility_across_servingbench_diag_modules():
    """REPRO 9 / P1-6: Every non-test Python module touched by servingbench-diag must have zero
    Python 3.10+ runtime syntax/annotation violations (PEP 604 union without ``__future__``,
    ``match``/``case``, or ``isinstance(..., A | B)``)."""
    rel_paths = [
        "vllm_ascend/patch/platform/__init__.py",
        "vllm_ascend/patch/platform/patch_servingbench_diag.py",
        "vllm_ascend/patch/platform/patch_balance_schedule.py",
        "vllm_ascend/core/recompute_scheduler.py",
        "vllm_ascend/core/dyntra_lb_scheduler.py",
        "vllm_ascend/worker/v2/step_timing.py",
        "vllm_ascend/worker/v2/model_runner.py",
        "vllm_ascend/worker/worker.py",
        "vllm_ascend/observability/ms_metrics/handlers/step_stage.py",
        "vllm_ascend/distributed/kv_transfer/ascend_batch_stats.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/stats.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/push_worker.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_layerwise_connector.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/cann_mooncake_layerwise_connector.py",
        "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py",
        "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/cann/ascend_store_connector.py",
        "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/metrics.py",
        "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py",
        "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py",
        "vllm_ascend/trace/hooks.py",
        "vllm_ascend/trace/patcher.py",
        "vllm_ascend/trace/utils.py",
        "tools/trace/parse_logs.py",
    ]
    servingbench_owned = {
        "vllm_ascend/patch/platform/__init__.py",
        "vllm_ascend/patch/platform/patch_servingbench_diag.py",
        "vllm_ascend/worker/v2/step_timing.py",
        "vllm_ascend/observability/ms_metrics/handlers/step_stage.py",
        "vllm_ascend/distributed/kv_transfer/ascend_batch_stats.py",
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/stats.py",
        "vllm_ascend/trace/hooks.py",
        "vllm_ascend/trace/patcher.py",
        "vllm_ascend/trace/utils.py",
        "tools/trace/parse_logs.py",
    }
    violations: list[str] = []
    for rel in rel_paths:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        has_future = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "__future__"
            and any(a.name == "annotations" for a in n.names)
            for n in tree.body
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Match):
                violations.append(f"{rel}:{node.lineno}: match/case")
            if isinstance(node, ast.Call):
                fn = node.func
                fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fn_name in ("isinstance", "issubclass") and len(node.args) >= 2:
                    if any(
                        isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
                        for sub in ast.walk(node.args[1])
                    ):
                        violations.append(f"{rel}:{node.lineno}: {fn_name}(..., A | B)")
                for kw in node.keywords:
                    if fn_name == "dataclass" and kw.arg in ("slots", "kw_only", "match_args"):
                        violations.append(f"{rel}:{node.lineno}: dataclass({kw.arg}=...) requires Python 3.10+")
                    if rel in servingbench_owned and fn_name == "zip" and kw.arg == "strict":
                        violations.append(f"{rel}:{node.lineno}: zip(..., strict=...) requires Python 3.10+")
            if not has_future and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign)):
                if isinstance(node, ast.AnnAssign):
                    annots = [node.annotation]
                else:
                    all_args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                    annots = (
                        [a.annotation for a in all_args if a.annotation]
                        + ([node.args.vararg.annotation] if node.args.vararg and node.args.vararg.annotation else [])
                        + ([node.args.kwarg.annotation] if node.args.kwarg and node.args.kwarg.annotation else [])
                        + ([node.returns] if node.returns else [])
                    )
                for an in annots:
                    if an and any(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr) for sub in ast.walk(an)):
                        violations.append(f"{rel}:{node.lineno}: PEP604 union annotation without __future__")
                        break

    assert violations == [], f"Python 3.9 compatibility violations found: {violations}"


def test_adv_8_1_real_python39_imports_and_instantiates_step_timing():
    """ADV-8.1 / P1-D: Real Python 3.9 (``/usr/bin/python3``) must import ``step_timing.py`` and
    instantiate ``AscendModelRunnerOutput`` and ``_StepEvents`` without ``TypeError`` on ``slots=True``."""
    py39 = Path("/usr/bin/python3")
    if not py39.exists():
        pytest.skip("/usr/bin/python3 not available in this environment")
    probe = """
import importlib.util, sys, types
from dataclasses import dataclass
vllm_mod = types.ModuleType("vllm")
vllm_logger = types.ModuleType("vllm.logger")
vllm_logger.logger = types.SimpleNamespace(warning=lambda *a, **k: None, warning_once=lambda *a, **k: None)
vllm_v1 = types.ModuleType("vllm.v1")
vllm_outputs = types.ModuleType("vllm.v1.outputs")
@dataclass
class FakeMRO:
    req_ids: list
class FakeAsyncMRO:
    pass
vllm_outputs.ModelRunnerOutput = FakeMRO
vllm_outputs.AsyncModelRunnerOutput = FakeAsyncMRO
sys.modules.update({
    "vllm": vllm_mod, "vllm.logger": vllm_logger,
    "vllm.v1": vllm_v1, "vllm.v1.outputs": vllm_outputs,
})
spec = importlib.util.spec_from_file_location("step_timing_py39", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules["step_timing_py39"] = mod
spec.loader.exec_module(mod)
out = mod.AscendModelRunnerOutput.from_output(FakeMRO(req_ids=["r1"]), [1, 2, 3, 4, None], [(("r1",), 4000)])
ev = mod._StepEvents(events=[], tag="core0-step-1", req_ids=("r1",), head_us=[1, 2, 3, 4])
assert out.ascend_step_us == [1, 2, 3, 4, None]
assert out.ascend_backfilled_drafts == [(("r1",), 4000)]
assert ev.req_ids == ("r1",) and ev.head_us == [1, 2, 3, 4]
print("OK", sys.version_info[:2])
"""
    proc = subprocess.run(
        [str(py39), "-B", "-c", probe, str(REPO_ROOT / "vllm_ascend/worker/v2/step_timing.py")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Python 3.9 import failed: {proc.stderr}"
    assert proc.stdout.strip().startswith("OK ")
