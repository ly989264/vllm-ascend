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
"""vllm_ascend.pd_diag_gate: which side records a [PD_DIAG] point, and the group bypass of its breaker.

The module under test imports nothing but the standard library, so it is loaded here from its file instead of as
`vllm_ascend.pd_diag_gate`: the test then needs neither torch nor vllm and can also be run as a plain script
(`python3 tests/ut/test_pd_diag_gate.py`) on a machine without them.
"""

import importlib.util
import os

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                     "vllm_ascend", "pd_diag_gate.py")


def _gate():
    """A fresh instance of the module: the environment is read on first use and kept, so each case needs its own."""
    spec = importlib.util.spec_from_file_location("pd_diag_gate_under_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _with_env(value):
    gate = _gate()
    if value is None:
        os.environ.pop(gate.ENV_HOOKED, None)
    else:
        os.environ[gate.ENV_HOOKED] = value
    try:
        gate.hooked()  # read it here, while the variable is set
    finally:
        os.environ.pop(gate.ENV_HOOKED, None)
    return gate


def test_unset_leaves_every_point_with_the_patch():
    gate = _with_env(None)
    assert gate.hooked().source == "default"
    assert gate.records_in_patch("kv_transfer-03")
    assert gate.records_in_patch("mooncake_hybrid_connector-04")
    assert gate.records_in_patch("kv_transfer-02", "kv_transfer-06")


def test_malformed_value_leaves_every_point_with_the_patch():
    for raw in ("kv_transfer 03", "kv_transfer-03;kv_transfer-02", ",", "ещё"):
        gate = _with_env(raw)
        assert gate.hooked().source == "invalid", raw
        assert gate.records_in_patch("kv_transfer-03"), raw
        assert gate.records_in_patch("kv_transfer-02", "kv_transfer-06"), raw


def test_a_named_group_moves_every_member():
    gate = _with_env(gate_group := "group:pool_pending")
    assert gate.hooked().source == "env"
    assert gate.GROUP_POOL_PENDING == gate_group
    for member in ("kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06"):
        assert not gate.records_in_patch(member), member
    assert gate.point_hooked(group=gate.GROUP_POOL_PENDING)
    assert gate.hooked().partial_groups == ()
    # The other group is untouched, and so is every permanently in-place point.
    assert gate.records_in_patch("mooncake_hybrid_connector-04")
    assert gate.records_in_patch("mooncake_hybrid_connector-08")


def test_a_group_named_by_halves_leaves_the_rest_with_the_patch():
    """The state the audit reproduced as R4: the node side registers the one point the list names, so a sibling the
    list does not name has to keep recording here -- otherwise neither side records it."""
    gate = _with_env(" kv_transfer-03 ")
    assert gate.hooked().ids == frozenset({"kv_transfer-03"})
    assert gate.hooked().partial_groups == (gate.GROUP_POOL_PENDING,)
    assert not gate.records_in_patch("kv_transfer-03"), "the point the list names is handed over"
    for sibling in ("kv_transfer-02", "kv_transfer-04", "kv_transfer-06"):
        assert gate.records_in_patch(sibling), sibling
    assert gate.records_in_patch("kv_transfer-02", "kv_transfer-06"), "one wrapper over both submission sites"
    # Asking by group reports the half-named group and hands nothing over.
    assert not gate.point_hooked(anchor_id="kv_transfer-02", group=gate.GROUP_POOL_PENDING)
    events = [entry["event"] for entry in gate.selfcheck_records()]
    assert "gate_read" in events and "group_closure_partial" in events


def test_a_point_with_no_wrapper_counterpart_always_stays_with_the_patch():
    gate = _with_env("mooncake_hybrid_connector-08,group:hybrid_request_tasks")
    assert not gate.movable("mooncake_hybrid_connector-08")
    assert gate.records_in_patch("mooncake_hybrid_connector-08")
    assert not gate.records_in_patch("mooncake_hybrid_connector-05")


def test_the_list_is_keyed_by_anchor_and_group_and_reads_a_hook_id_as_its_anchor():
    """The cross-repository key of PD_DIAG_HOOKED is the anchor id and group:<name>; a hook id names its anchor."""
    gate = _with_env("H-kv_transfer-03-01")
    assert gate.hooked().ids == frozenset({"kv_transfer-03"})
    assert not gate.records_in_patch("kv_transfer-03")
    assert gate.hook_id("kv_transfer-03") == "H-kv_transfer-03-01"
    assert gate.hook_id("pool_worker-02", 2) == "H-pool_worker-02-02"
    assert gate.anchor_of_token("group:pool_pending") == "group:pool_pending"


def test_every_first_phase_movable_anchor_of_this_side_answers_from_batch_0():
    """C20: a batch's stage A needs node files and the variable, not a new image, so the gate answers for every
    anchor of the first phase -- the C32 whitelist of this side included -- from batch 0 on."""
    gate = _gate()
    whitelist = (
        "metadata-02", "metadata-03", "metadata-04", "metadata-05",
        "kv_transfer-05", "pool_worker-02", "pcp-02", "pcp-03",
    )
    for anchor in whitelist:
        assert gate.movable(anchor), anchor
    for anchor in whitelist:
        switched = _with_env(anchor)
        assert not switched.records_in_patch(anchor), anchor
        assert switched.records_in_patch("mooncake_hybrid_connector-08"), "an in-place point is untouched"


def test_the_group_table_carries_the_members_of_both_repositories():
    """C34: a list naming a cross-repository group resolves to the same set on either side (audit 3-3)."""
    gate = _gate()
    table = gate.group_members()
    assert table[gate.GROUP_ENGINE_STEP_FRAME] == frozenset({"V44", "V46", "V47", "V48", "V49", "V50"})
    assert "recompute_scheduler-05" in table["group:scheduler_output_execution_id"]
    assert "V19" in table["group:scheduler_output_execution_id"]
    assert "V22" in table["group:candidate_wait"]
    assert set(gate.provisional_groups()) <= set(table)
    settled = {gate.GROUP_ENGINE_STEP_FRAME, gate.GROUP_POOL_PENDING, gate.GROUP_HYBRID_REQUEST_TASKS}
    assert settled.isdisjoint(gate.provisional_groups()), "the three settled groups are not provisional"


def test_a_declared_group_replaces_the_provisional_one():
    gate = _gate()
    gate.declare_group("group:step_execution_id", "V19", "V24", "recompute_scheduler-05")
    table = gate.group_members()
    assert "group:scheduler_output_execution_id" not in table, "the provisional entry is dropped"
    assert table["group:step_execution_id"] == frozenset({"V19", "V24", "recompute_scheduler-05"})
    assert gate.group_of("recompute_scheduler-05") == "group:step_execution_id"


def test_a_handed_over_decorator_is_taken_off_the_class():
    """The two PCP points keep their decorator line and lose the wrapper where the list hands them over."""
    import functools

    gate = _with_env("pcp-03")

    def body(self):
        return "original"

    @functools.wraps(body)
    def decorated(self):
        return "recorded by the patch"

    decorated.__wrapped__ = body

    class Connector:
        _start_load_kv = decorated
        finish_forward = decorated

    undone = gate.ungate(Connector, {"_start_load_kv": "pcp-02", "finish_forward": "pcp-03"})
    assert undone == ("pcp-03",)
    assert Connector.finish_forward(None) == "original"
    assert Connector._start_load_kv(None) == "recorded by the patch"


def test_the_group_is_named_by_its_own_identifier_only():
    """The two tables are two groups, named as the node package names them; the number of C34 is not a gate token."""
    gate = _with_env("group-5")
    assert gate.hooked().ids == frozenset({"group-5"})
    for member in ("kv_transfer-03", "mooncake_hybrid_connector-04", "mooncake_hybrid_connector-05"):
        assert gate.records_in_patch(member), member
    gate = _with_env(gate.GROUP_HYBRID_REQUEST_TASKS)
    assert not gate.records_in_patch("mooncake_hybrid_connector-04")
    assert not gate.records_in_patch("mooncake_hybrid_connector-05")
    assert gate.records_in_patch("mooncake_hybrid_connector-13"), "a member with no wrapper point stays in place"
    assert gate.records_in_patch("kv_transfer-03"), "the other group is untouched"


def test_the_list_may_name_a_point_by_its_anchor_or_its_hook():
    gate = _with_env("kv_transfer-04")
    assert not gate.records_in_patch("kv_transfer-04")
    assert gate.point_hooked(anchor_id="kv_transfer-04")
    assert gate.point_hooked(hook_id="kv_transfer-04")
    assert not gate.point_hooked(group=gate.GROUP_POOL_PENDING), "a group named by halves hands nothing over"
    assert not gate.point_hooked(hook_id="mooncake_hybrid_connector-05")
    assert not gate.point_hooked()


def test_the_readers_of_a_group_step_aside_with_its_breaker():
    gate = _gate()
    reader = "mooncake_hybrid_connector-12"
    assert gate.group_of(reader) == gate.GROUP_HYBRID_REQUEST_TASKS
    assert not gate.bypassed(reader)
    for _ in range(gate.BREAKER_LIMIT - 1):
        gate.failed("mooncake_hybrid_connector-13", "a reason")
    assert not gate.bypassed(reader), "the group trips only at the limit"
    gate.failed("mooncake_hybrid_connector-13", "a reason")
    assert gate.bypassed_group(gate.GROUP_HYBRID_REQUEST_TASKS)
    assert gate.bypassed(reader) and gate.bypassed("mooncake_hybrid_connector-13")
    # The other group keeps recording.
    assert not gate.bypassed_group(gate.GROUP_POOL_PENDING)
    assert not gate.bypassed("kv_transfer-03")
    state = gate.breaker_state()
    assert state["tripped_anchors"] == ["mooncake_hybrid_connector-13"]
    assert state["tripped_groups"] == [gate.GROUP_HYBRID_REQUEST_TASKS]
    assert any(entry["event"] == "breaker_tripped" for entry in gate.selfcheck_records())


def test_only_the_write_paths_count_towards_the_breaker():
    """C4: a reader that finds no value writes a self-check entry and counts nothing, so the readers of a group's
    state can never trip the group whose state they read."""
    gate = _gate()
    for _ in range(gate.BREAKER_LIMIT * 2):
        gate.note("reader_bypassed", group=gate.GROUP_HYBRID_REQUEST_TASKS, reader="stage_begin")
    assert gate.breaker_state()["failures"] == {}
    assert not gate.bypassed_group(gate.GROUP_HYBRID_REQUEST_TASKS)
    assert not gate.bypassed("mooncake_hybrid_connector-12")


def test_a_run_of_failures_ends_with_one_success():
    gate = _gate()
    for _ in range(gate.BREAKER_LIMIT - 1):
        gate.failed("kv_transfer-03", "a reason")
    gate.succeeded("kv_transfer-03")
    gate.failed("kv_transfer-03", "a reason")
    assert not gate.bypassed("kv_transfer-03")
    assert not gate.bypassed_group(gate.GROUP_POOL_PENDING)


def test_the_node_package_registers_its_breaker_and_sink_in_its_own_signatures():
    gate = _gate()
    asked = []
    written = []

    def query(point, group=None):  # pd_diag_hooks.patchside.bypass_query
        asked.append((point, group))
        return point == "kv_transfer-04"

    def sink(point, reason=None):  # pd_diag_hooks.patchside.selfcheck_sink
        written.append((point, reason))

    gate.set_bypass_query(query)
    gate.set_selfcheck_sink(sink)
    assert gate.bypassed("kv_transfer-04")
    assert not gate.bypassed("kv_transfer-03")
    assert asked == [("kv_transfer-04", gate.GROUP_POOL_PENDING), ("kv_transfer-03", gate.GROUP_POOL_PENDING)]
    assert gate.bypassed_group(gate.GROUP_HYBRID_REQUEST_TASKS) is False
    assert asked[-1] == (None, gate.GROUP_HYBRID_REQUEST_TASKS), "a group is asked as a group"
    gate.note("hook_not_installed", anchor_id="kv_transfer-03", reason="symbol not found")
    assert written and written[-1][0] == "kv_transfer-03" and "hook_not_installed" in written[-1][1]


def test_a_failing_breaker_query_is_treated_as_not_tripped():
    gate = _gate()

    def raises(point, group=None):
        raise RuntimeError("the node package is mid-reload")

    gate.set_bypass_query(raises)
    assert not gate.bypassed("kv_transfer-03")


def test_the_startup_line_names_the_value_and_where_it_came_from():
    gate = _with_env("group:pool_pending")
    line = gate.startup_line()
    assert line.startswith("PD_DIAG_STARTUP hooked=")
    assert "source=env" in line
    assert _with_env(None).startup_line().endswith("hooked=none source=default")


if __name__ == "__main__":  # runnable without pytest, torch or vllm
    cases = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for case in cases:
        case()
        print("ok  %s" % case.__name__)
    print("%d cases passed" % len(cases))
