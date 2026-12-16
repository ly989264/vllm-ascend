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
_STORE = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"


def _counting_stage(entered):
    """A stand-in for the module's own `stage`, so a test can see whether a call was timed on this side."""
    import contextlib

    @contextlib.contextmanager
    def stage(name, retained=True):
        entered.append(name)
        yield

    return stage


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
    # A bypassed reader writes nothing, raises nothing, and takes the task's own state with it (audit 1-8).
    assert req_meta == {"request_id": "r-1"}
    assert any(entry["event"] == "reader_bypassed" for entry in gate.selfcheck_records())


def test_a_tripped_group_drops_the_request_summaries_in_flight():
    """Audit 1-8: a bypassed task never reaches the path that takes its request out of the summary table."""
    import threading

    gate, hybrid = _hybrid(None)
    receiver = types.SimpleNamespace(request_task_counts_lock=threading.Lock(),
                                     pd_request_tasks={"r-1": {"pending_tasks": 1}}, pd_diag_level=3)
    handled = []
    wrapped = hybrid.handle_request(lambda receiver, req_meta: handled.append(req_meta["request_id"]))
    for _ in range(gate.BREAKER_LIMIT):
        gate.failed("mooncake_hybrid_connector-13", "injected")
    wrapped(receiver, {"request_id": "r-2", "all_task_done": True})
    assert handled == ["r-2"], "the receive task runs as it always did"
    assert receiver.pd_request_tasks == {}, "nothing is left in flight"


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
    assert not gate.records_in_patch("kv_transfer-02", "kv_transfer-06")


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


def test_a_tripped_group_stops_the_producer_too():
    """B3: with the consumer and the cleanup bypassed, a snapshot taken here would never leave the table."""
    gate, pool = _pool(None)
    thread = types.SimpleNamespace(_fatal_error=None, tp_rank=0)
    for _ in range(gate.BREAKER_LIMIT):
        gate.failed("kv_transfer-02", "injected")
    pool.before_queue(thread, object())
    assert not hasattr(thread, "_diagnostic_pending"), "nothing is entered into the table once the group tripped"
    entries = [entry for entry in gate.selfcheck_records() if entry["event"] == "producer_bypassed"]
    assert entries and entries[-1]["reader"] == "before_queue"


def test_a_tripped_group_drops_what_is_waiting_in_the_pending_table():
    """Audit 1-8: the consumer and the cleanup are bypassed, so a snapshot left in the table would stay there for
    the life of the thread and mismatch once an id(request) is reused."""
    gate, pool = _pool(None)
    thread = types.SimpleNamespace(_fatal_error=None, tp_rank=0)
    state = pool.pending_state(thread)
    state._diagnostic_pending[id(thread)] = ["a snapshot taken before the breaker tripped"]
    state._diagnostic_layer_task = "an open layerwise task"
    for _ in range(gate.BREAKER_LIMIT):
        gate.failed("kv_transfer-04", "injected")
    assert pool.discard_pending(thread) == 1, "the count goes back to the caller, which has the lock"
    assert thread._diagnostic_pending == {}, "nothing is left waiting"
    assert thread._diagnostic_layer_task is None
    assert [entry for entry in gate.selfcheck_records() if entry.get("dropped")] == [], (
        "no self-check entry is written while the caller holds the diagnostic lock (audit P2-1)")


def test_the_fatal_error_path_writes_the_bypass_entry_after_the_lock():
    gate, pool = _pool(None)
    thread = types.SimpleNamespace(_fatal_error=None, tp_rank=0)
    pool.pending_state(thread)._diagnostic_pending[id(thread)] = ["waiting"]
    for _ in range(gate.BREAKER_LIMIT):
        gate.failed("kv_transfer-04", "injected")
    error = RuntimeError("the transfer thread died")
    pool.set_fatal_error(thread, error)
    assert thread._fatal_error is error, "the thread's own state is never gated"
    assert thread._diagnostic_pending == {}
    dropped = [entry for entry in gate.selfcheck_records() if entry.get("dropped")]
    assert dropped and dropped[-1]["reader"] == "discard_pending" and dropped[-1]["dropped"] == 1


def test_the_native_calls_are_handed_over_as_one_object():
    """kv_transfer-09/-11/-12 and pool_worker-08 are one wrapper on one store object (binding: instance), so the
    gate answers for them together; the call itself runs whichever side records it."""
    gate, pool = _pool("kv_transfer-11,pool_worker-05")
    calls = []

    class Store:
        def put(self, keys, addrs, sizes, **options):
            calls.append(("put", options))
            return [True]

        def get(self, keys, addrs, sizes):
            calls.append(("get", None))
            return [True]

    store = Store()
    assert pool.put(store, ["k"], [[1]], [[2]], memory_location="host") == [True]
    assert pool.get(store, ["k"], [[1]], [[2]]) == [True]
    assert calls == [("put", {"memory_location": "host"}), ("get", None)]
    for anchor in gate.NATIVE_PUT_ANCHORS:
        assert not gate.records_in_patch(anchor), anchor
    for anchor in gate.NATIVE_GET_ANCHORS:
        assert not gate.records_in_patch(anchor), anchor
    # The two objects are switched apart: a list that names only a write site leaves the read sites here.
    write_only = _pool("kv_transfer-09")[0]
    assert not write_only.records_in_patch("pool_worker-08")
    assert write_only.records_in_patch("kv_transfer-13"), "the read path is a different wrapper"


def test_the_store_result_hook_is_asked_for_its_own_anchor():
    gate, pool = _pool("kv_transfer-07")
    assert pool.store_result(False) is False, "the value the call site reads is never changed by the gate"
    assert not gate.records_in_patch("kv_transfer-07")


def test_a_tripped_group_drops_the_table_from_the_consumer_as_well():
    gate, pool = _pool(None)
    thread = types.SimpleNamespace(_fatal_error=None, tp_rank=0)
    pool.pending_state(thread)._diagnostic_pending[id(thread)] = ["waiting"]
    for _ in range(gate.BREAKER_LIMIT):
        gate.failed("kv_transfer-03", "injected")
    handled = []
    with pool.dispatch(thread, "request"):
        handled.append("the request is handled all the same")
    assert handled and thread._diagnostic_pending == {}


def _as(function, module, qualname):
    """The function as the decorator sees it where the anchor is: its module and qualified name are what the
    decorator reads to tell one anchor of a shared decorator from another."""
    function.__module__ = module
    function.__qualname__ = qualname
    return function


def test_a_shared_decorator_tells_its_anchors_apart():
    """One `timed` serves several anchors (audit 3-4): the anchor comes from the function it was applied to."""
    gate, pool = _pool("kv_transfer-05")
    entered = []
    pool.stage = _counting_stage(entered)

    def prepare_value(self):
        return "prepared"

    def lookup(self):
        return "looked up"

    prepare = pool.timed("prepare")(_as(prepare_value, _STORE + ".metadata", "ChunkedTokenDatabase.prepare_value"))
    looked = pool.timed("lookup")(_as(lookup, _STORE + ".kv_transfer", "KVTransferThread.lookup"))
    assert prepare(None) == "prepared"
    assert looked(None) == "looked up"
    assert entered == ["prepare"], "kv_transfer-05 is recorded on the node side, metadata-02 still here"
    assert not gate.records_in_patch("kv_transfer-05") and gate.records_in_patch("metadata-02")


def test_the_fence_of_both_pool_workers_answers_for_one_anchor():
    gate, pool = _pool("pool_worker-02")
    entered = []
    pool._save_fence = _counting_stage(entered)

    def wait_for_previous_save(self):
        return "waited"

    for module, qualname in ((_STORE + ".pool_worker", "BaseKVPoolWorker.wait_for_previous_save"),
                             (_STORE + ".layerwise.pool_worker", "LayerwiseKVPoolWorker.wait_for_previous_save")):
        fenced = pool.previous_save_fence(_as(wait_for_previous_save, module, qualname))
        assert fenced(None) == "waited"
    assert entered == [], "both definitions are one anchor, and it is recorded on the node side"
    assert not gate.records_in_patch("pool_worker-02")


def test_a_handed_over_iterator_point_stays_a_generator():
    import inspect

    gate, pool = _pool("metadata-04")
    entered = []
    pool.stage = _counting_stage(entered)

    def process_tokens(self):
        yield "one"
        yield "two"

    wrapped = pool.timed_iterator("build_key")(
        _as(process_tokens, _STORE + ".metadata", "ChunkedTokenDatabase.process_tokens")
    )
    assert inspect.isgeneratorfunction(wrapped), "the protocol is the same whichever side records"
    assert list(wrapped(None)) == ["one", "two"]
    assert entered == [], "the node side times the iteration"
    assert not gate.records_in_patch("metadata-04")


def _recompute(value):
    """The scheduler record module of RecomputeScheduler, with vLLM's scheduler hooks stubbed."""
    gate = _modules(value)
    hooks = types.ModuleType("vllm.v1.metrics.pd_hooks")
    calls = []
    def timed_lookup(sched, call):
        """vLLM's own lookup, as the image has it: the measured call adds to the scheduler's two counters, which
        the step record would otherwise have created (external_lookup.__exit__)."""

        def measured(*args, **kwargs):
            calls.append("lookup")
            try:
                return call(*args, **kwargs)
            finally:
                sched._pd_external_lookup_ns += 1000
                sched._pd_external_lookup_calls += 1

        return measured

    hooks.scheduler = types.SimpleNamespace(
        lookup=timed_lookup,
        schedule_scope=lambda schedule: (lambda *a, **k: calls.append("scope") or schedule(*a, **k)),
        after_schedule=lambda *a, **k: calls.append("after_schedule"),
    )
    hooks.request = types.SimpleNamespace(queue_transition=lambda *a, **k: calls.append("queue_transition"))
    sys.modules["vllm.v1.metrics"].pd_hooks = hooks
    sys.modules["vllm.v1.metrics.pd_hooks"] = hooks
    module = _load("recompute_diagnostics_under_test",
                   os.path.join(_ROOT, "vllm_ascend", "core", "recompute_diagnostics.py"))
    return gate, module, calls


def test_the_scheduler_record_asks_for_each_of_its_three_anchors():
    """recompute_scheduler-02, -04 and -06 share one module; -03 (queue_transition) stays in place for good."""
    gate, recompute, calls = _recompute("recompute_scheduler-04")

    def body(self, throttle_prefills=False):
        return "scheduled"

    assert recompute.schedule_scope(body)(None) == "scheduled"
    assert recompute.lookup(None, lambda n: n)(7) == 7, "the lookup itself runs whichever side times it"
    recompute.scheduled(None, None, {}, {}, 0, [])
    assert calls == ["scope", "after_schedule"], "only the lookup was handed over"
    assert not gate.records_in_patch("recompute_scheduler-04")
    assert gate.records_in_patch("recompute_scheduler-02") and gate.records_in_patch("recompute_scheduler-06")


def test_the_lookup_counters_exist_when_only_the_step_record_is_handed_over():
    """Audit P1-NEW-1: with recompute_scheduler-02 on the node side the method is not decorated here, so vLLM's step
    record never opens and never creates the two counters -- and the lookup that is still in place here adds to
    them on the next schedule(). Without the seeding this call raises AttributeError."""
    gate, recompute, calls = _recompute("recompute_scheduler-02")

    class RecomputeScheduler:  # as the image builds it: neither counter is set in __init__
        pass

    scheduler = RecomputeScheduler()
    assert not hasattr(scheduler, "_pd_external_lookup_ns")
    measured = recompute.lookup(scheduler, lambda tokens: (tokens, False))
    assert measured(7) == (7, False), "the lookup returns what the connector returned"
    assert calls == ["lookup"]
    assert scheduler._pd_external_lookup_ns == 1000 and scheduler._pd_external_lookup_calls == 1
    # A scheduler that already carries them keeps what it has: nothing is reset in the middle of a step.
    scheduler._pd_external_lookup_ns = 7000
    recompute.lookup(scheduler, lambda tokens: (tokens, False))(1)
    assert scheduler._pd_external_lookup_ns == 8000 and scheduler._pd_external_lookup_calls == 2


def test_the_handed_over_scheduler_scope_returns_the_method_untouched():
    gate, recompute, calls = _recompute("recompute_scheduler-02,recompute_scheduler-06")

    def body(self, throttle_prefills=False):
        return "scheduled"

    assert recompute.schedule_scope(body) is body, "no wrapper is put on the method at all"
    recompute.scheduled(None, None, {}, {}, 0, [])
    assert calls == [], "both points are recorded on the node side"
    assert gate.records_in_patch("recompute_scheduler-03"), "the permanently in-place point is untouched"


def test_nothing_is_switched_over_by_default():
    gate, pool = _pool(None)
    entered = []
    pool.stage = _counting_stage(entered)

    def prepare_value(self):
        return "prepared"

    prepare = pool.timed("prepare")(_as(prepare_value, _STORE + ".metadata", "ChunkedTokenDatabase.prepare_value"))
    assert prepare(None) == "prepared"
    assert entered == ["prepare"], "with no list every point is timed by the patch"
    assert gate.records_in_patch("metadata-02")


if __name__ == "__main__":  # runnable without pytest, torch or vllm
    cases = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for case in cases:
        case()
        print("ok  %s" % case.__name__)
    print("%d cases passed" % len(cases))
