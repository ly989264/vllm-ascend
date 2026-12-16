#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""The gate at the call sites of the two pending tables: exactly one side records, and a tripped group is skipped.

Only the paths that need no record are exercised here -- the gated-off path of a point and the bypass of a reader --
so the two diagnostics modules are loaded from their files with a stub in place of vllm.v1.metrics.pd_diagnostics
and of the vllm_ascend package. What each side actually writes is compared in the lab against a run with the
diagnostics patch alone (acceptance item P6), not here.
"""

import importlib.util
import os
import sys
import types

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
_GATE = os.path.join(_ROOT, "vllm_ascend", "pd_diag_gate.py")
_HYBRID = os.path.join(_ROOT, "vllm_ascend", "distributed", "kv_transfer", "kv_p2p",
                       "mooncake_hybrid_connector_pd_diag.py")
_POOL = os.path.join(_ROOT, "vllm_ascend", "distributed", "kv_transfer", "kv_pool", "ascend_store", "diagnostics.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _modules(hooked=None):
    """(gate, the module at `path` loaded against it), with the environment read while `hooked` is set."""
    gate = _load("pd_diag_gate_at_call_sites", _GATE)
    if hooked is None:
        os.environ.pop(gate.ENV_HOOKED, None)
    else:
        os.environ[gate.ENV_HOOKED] = hooked
    try:
        gate.hooked()
    finally:
        os.environ.pop(gate.ENV_HOOKED, None)

    diag = types.ModuleType("vllm.v1.metrics.pd_diagnostics")
    for package, child in (("vllm", "v1"), ("vllm.v1", "metrics"), ("vllm.v1.metrics", "pd_diagnostics")):
        sys.modules.setdefault(package, types.ModuleType(package))
    sys.modules["vllm.v1.metrics"].pd_diagnostics = diag
    sys.modules["vllm.v1"].metrics = sys.modules["vllm.v1.metrics"]
    sys.modules["vllm"].v1 = sys.modules["vllm.v1"]
    sys.modules["vllm.v1.metrics.pd_diagnostics"] = diag

    ascend = sys.modules.setdefault("vllm_ascend", types.ModuleType("vllm_ascend"))
    ascend.pd_diag_gate = gate
    sys.modules["vllm_ascend.pd_diag_gate"] = gate
    return gate


def _hybrid(hooked=None):
    gate = _modules(hooked)
    return gate, _load("hybrid_pd_diag_under_test", _HYBRID)


def _pool(hooked=None):
    gate = _modules(hooked)
    return gate, _load("pool_diagnostics_under_test", _POOL)


def test_the_queueing_point_hands_the_put_over_untouched():
    gate, hybrid = _hybrid("mooncake_hybrid_connector-04")
    put = lambda item: ("queued", item)  # noqa: E731
    assert hybrid.put_request(object(), "exec-1", put) is put, "the wrapper queues and notes it, the patch must not"
    assert not gate.records_in_patch("mooncake_hybrid_connector-04")


def test_the_queueing_point_keeps_the_put_while_the_patch_records():
    gate, hybrid = _hybrid(None)
    put = lambda item: ("queued", item)  # noqa: E731
    queued = hybrid.put_request(object(), "exec-1", put)
    assert queued is not put and gate.records_in_patch("mooncake_hybrid_connector-04")


def test_a_tripped_group_makes_the_in_place_readers_skip():
    gate, hybrid = _hybrid(None)
    req_meta = {"request_id": "r-1", "_pd_diag": {"open_stages": {}}}
    hybrid.stage_begin(req_meta, "meta_fetch")
    assert req_meta["_pd_diag"]["open_stages"], "the normal path records as before"
    for _ in range(gate.BREAKER_LIMIT):
        gate.failed("mooncake_hybrid_connector-13", "injected")
    req_meta["_pd_diag"]["open_stages"].clear()
    hybrid.stage_begin(req_meta, "prepare")
    hybrid.transfer_status(req_meta, "skipped")
    hybrid.mark_request_done(req_meta)
    assert req_meta["_pd_diag"] == {"open_stages": {}}, "a bypassed reader writes nothing and raises nothing"
    assert any(entry["event"] == "reader_bypassed" for entry in gate.selfcheck_records())


def test_the_in_place_readers_tolerate_a_task_that_was_never_created():
    _, hybrid = _hybrid("group:hybrid_request_tasks")
    req_meta = {"request_id": "r-1"}  # the wrapper queued this one and attached nothing here
    hybrid.stage_begin(req_meta, "meta_fetch")
    hybrid.stage_end(req_meta, "meta_fetch", failed=False)
    hybrid.transfer_status(req_meta, "skipped")
    hybrid.mark_request_done(req_meta)
    hybrid.set_outcome(req_meta, "succeeded")
    assert req_meta == {"request_id": "r-1"}


def test_the_submission_snapshot_is_taken_by_one_side_only():
    gate, pool = _pool("group:pool_pending")
    thread = types.SimpleNamespace(_fatal_error=None, tp_rank=0)
    pool.before_queue(thread, object())  # the wrapper takes the snapshot; nothing is created here
    assert not hasattr(thread, "_diagnostic_pending")
    assert not gate.records_in_patch_group(gate.GROUP_POOL_PENDING)


def test_the_dequeue_still_handles_the_request_when_the_wrapper_scopes_it():
    _, pool = _pool("kv_transfer-03")
    handled = []
    thread = types.SimpleNamespace(_fatal_error=None, tp_rank=0)
    pool.dispatch_call(thread, "request", handled.append)
    assert handled == ["request"], "the handler runs exactly once whichever side opens the task scope"
    assert not hasattr(thread, "_diagnostic_pending")


def test_the_fatal_error_is_set_whichever_side_clears_the_table():
    _, pool = _pool("group:pool_pending")
    thread = types.SimpleNamespace(_fatal_error=None, tp_rank=0)
    error = RuntimeError("the transfer thread died")
    pool.set_fatal_error(thread, error)
    assert thread._fatal_error is error, "the assignment is the thread's own work, never gated"


def test_a_tripped_group_leaves_the_pending_table_alone():
    gate, pool = _pool(None)
    thread = types.SimpleNamespace(_fatal_error=None, tp_rank=0)
    pool.pending_state(thread)._diagnostic_pending["kept"] = "not written as not_processed"
    for _ in range(gate.BREAKER_LIMIT):
        gate.failed("kv_transfer-04", "injected")
    pool.discard_pending(thread)
    assert thread._diagnostic_pending == {"kept": "not written as not_processed"}


if __name__ == "__main__":  # runnable without pytest, torch or vllm
    cases = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for case in cases:
        case()
        print("ok  %s" % case.__name__)
    print("%d cases passed" % len(cases))
