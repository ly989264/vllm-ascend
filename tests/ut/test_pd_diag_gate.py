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
    for raw in ("kv_transfer 03", "kv_transfer-03;kv_transfer-02", "ещё"):
        gate = _with_env(raw)
        assert gate.hooked().source == "invalid", raw
        assert gate.records_in_patch("kv_transfer-03"), raw
        assert gate.records_in_patch("kv_transfer-02", "kv_transfer-06"), raw


def test_a_value_of_separators_only_reads_as_unset():
    """"," and ",,": nothing is named, which all three sides answer as "default" rather than as a malformed value."""
    for raw in (",", ",,", " , "):
        gate = _with_env(raw)
        assert gate.hooked().source == "default", raw
        assert gate.hooked().ids == frozenset(), raw
        assert gate.records_in_patch("kv_transfer-03"), raw


def test_a_named_group_moves_every_member():
    gate = _with_env(gate_group := "group:pool_pending")
    assert gate.hooked().source == "env"
    assert gate.GROUP_POOL_PENDING == gate_group
    for member in ("kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06"):
        assert not gate.records_in_patch(member), member
    assert gate.point_hooked(group=gate.GROUP_POOL_PENDING)
    assert gate.hooked().closed_groups == ()
    # The other group is untouched, and so is every permanently in-place point.
    assert gate.records_in_patch("mooncake_hybrid_connector-04")
    assert gate.records_in_patch("mooncake_hybrid_connector-08")


def test_a_member_named_in_the_list_moves_its_whole_group():
    """C34: a coupling group is the smallest unit that can be moved, so naming one member moves the group -- which
    is what the node side and the vLLM side do with the same table, and what the cross-side check compares."""
    gate = _with_env(" kv_transfer-03 ")
    assert gate.hooked().ids == frozenset({"kv_transfer-03"})
    assert gate.hooked().closed_groups == (gate.GROUP_POOL_PENDING,)
    assert not gate.records_in_patch("kv_transfer-03"), "the point the list names is handed over"
    for sibling in ("kv_transfer-02", "kv_transfer-04", "kv_transfer-06"):
        assert not gate.records_in_patch(sibling), sibling
    assert not gate.records_in_patch("kv_transfer-02", "kv_transfer-06"), "one wrapper over both submission sites"
    assert gate.point_hooked(anchor_id="kv_transfer-02", group=gate.GROUP_POOL_PENDING)
    assert gate.records_in_patch("mooncake_hybrid_connector-05"), "the other group is untouched"
    events = [entry["event"] for entry in gate.selfcheck_records()]
    assert "gate_read" in events and "group_closure" in events
    closure = [entry for entry in gate.selfcheck_records() if entry["event"] == "group_closure"][0]
    assert closure["group"] == gate.GROUP_POOL_PENDING and closure["listed"] == ["kv_transfer-03"]


def test_a_closed_group_with_anchors_the_image_does_not_gate_is_reported():
    """The ruling's second item: group 2 is a second-phase group, so nothing switches it this round, but a list that
    reached it would leave its members recording here and a wrapper registered for one of them would record twice."""
    gate = _with_env("metadata-06")
    assert gate.point_hooked(anchor_id="metadata-07", group="group:pool_execution_id")
    assert gate.records_in_patch("metadata-07"), "the image does not gate this anchor, so the patch keeps recording"
    uncovered = [entry for entry in gate.selfcheck_records() if entry["event"] == "group_closure_uncovered"]
    assert uncovered and uncovered[0]["group"] == "group:pool_execution_id"
    assert "metadata-07" in uncovered[0]["uncovered"] and uncovered[0]["permanent"] == []


def test_the_permanently_in_place_members_are_named_as_such():
    gate = _with_env(gate_group := "group:hybrid_request_tasks")
    assert not gate.records_in_patch("mooncake_hybrid_connector-05")
    uncovered = [entry for entry in gate.selfcheck_records() if entry["event"] == "group_closure_uncovered"]
    assert uncovered[0]["group"] == gate_group
    assert uncovered[0]["permanent"] == ["mooncake_hybrid_connector-13", "mooncake_hybrid_connector-18"]
    assert uncovered[0]["uncovered"] == uncovered[0]["permanent"], "nothing else of this group is ungated"


def test_a_cross_repository_group_reports_only_the_members_of_this_repository():
    """Group 1 spans both repositories: the vLLM members are not this image's business, and the one member of this
    repository is permanently in place (C35), which the entry says in as many words."""
    gate = _with_env("V19")
    assert gate.point_hooked(anchor_id="V24", group="group:scheduler_output_execution_id")
    uncovered = [entry for entry in gate.selfcheck_records() if entry["event"] == "group_closure_uncovered"]
    assert uncovered[0]["uncovered"] == ["recompute_scheduler-05"] == uncovered[0]["permanent"]
    assert "V24" not in uncovered[0]["uncovered"], "a vLLM anchor is not asked of this image"


def test_a_point_with_no_wrapper_counterpart_always_stays_with_the_patch():
    gate = _with_env("mooncake_hybrid_connector-08,group:hybrid_request_tasks")
    assert not gate.movable("mooncake_hybrid_connector-08")
    assert gate.records_in_patch("mooncake_hybrid_connector-08")
    assert not gate.records_in_patch("mooncake_hybrid_connector-05")


def test_a_hook_id_in_the_list_names_no_point_on_either_side():
    """The key of PD_DIAG_HOOKED is the anchor id and group:<name>, and nothing else.

    The node package and the vLLM side read a hook id as a token they do not know, so a value holding one hands
    nothing over there. Reducing it to its anchor here would hand the whole group over on this side alone and leave
    the four points of the pool table recorded by neither (R4, audit P1-2).
    """
    gate = _with_env("H-kv_transfer-03-01")
    assert gate.hooked().ids == frozenset({"H-kv_transfer-03-01"})
    for anchor in ("kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06"):
        assert gate.records_in_patch(anchor), anchor
    assert not gate.point_hooked(anchor_id="kv_transfer-03", group=gate.GROUP_POOL_PENDING)
    # The hook id itself stays the name of the wrapper in the registration and the self-check record.
    assert gate.hook_id("kv_transfer-03") == "H-kv_transfer-03-01"
    assert gate.hook_id("pool_worker-02", 2) == "H-pool_worker-02-02"


def test_every_first_phase_movable_anchor_of_this_side_answers_from_batch_0():
    """C20: a batch's stage A needs node files and the variable, not a new image, so the gate answers for every
    anchor of the first phase -- the C32 whitelist of this side included -- from batch 0 on."""
    gate = _gate()
    whitelist = (  # the C32 whitelist of this side: 9 call sites, 8 anchor ids
        "metadata-02", "metadata-03", "metadata-04", "metadata-05",
        "kv_transfer-05", "pool_worker-02", "pcp-02", "pcp-03",
    )
    rest = (  # the remaining phase1_stage_b_deletable anchors that record something
        "kv_transfer-07", "kv_transfer-09", "kv_transfer-11", "kv_transfer-12", "kv_transfer-13",
        "pool_worker-05", "pool_worker-06", "pool_worker-08",
        "mooncake_hybrid_connector-06", "mooncake_hybrid_connector-07", "mooncake_hybrid_connector-19",
        "recompute_scheduler-02", "recompute_scheduler-04", "recompute_scheduler-06",
    )
    group_five = (  # the two pending tables, whose movable members are gated at their own call sites
        "kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06",
        "mooncake_hybrid_connector-04", "mooncake_hybrid_connector-05",
    )
    assert gate.MOVABLE_ANCHORS == frozenset(whitelist + rest + group_five)
    for anchor in whitelist + rest:
        assert gate.movable(anchor), anchor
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


def test_ungate_leaves_an_unwrapped_attribute_and_a_node_wrapper_alone():
    """Audit P1-3: a decorator of the other repository that read the same list returned the plain function, which is
    the state this call wanted -- not a failure; a wrapper the node package installed must never be taken off."""
    gate = _with_env("pcp-02,pcp-03")

    def plain(self):
        return "stepped aside already"

    def node_wrapper(self):
        return "recorded by the node package"

    node_wrapper.__wrapped__ = plain
    node_wrapper.__pd_diag_hook__ = "H-pcp-03-01"

    class Connector:
        _start_load_kv = plain
        finish_forward = node_wrapper

    assert gate.ungate(Connector, {"_start_load_kv": "pcp-02", "finish_forward": "pcp-03"}) == ()
    assert Connector.finish_forward(None) == "recorded by the node package"
    events = [entry["event"] for entry in gate.selfcheck_records()]
    assert "ungate_failed" not in events, "an attribute that wraps nothing is not a failure"
    assert "ungate_skipped" in events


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


def test_the_list_names_a_point_by_its_anchor():
    gate = _with_env("kv_transfer-04")
    assert not gate.records_in_patch("kv_transfer-04")
    assert gate.point_hooked(anchor_id="kv_transfer-04")
    assert gate.point_hooked(group=gate.GROUP_POOL_PENDING), "the group moves with the member the list names"
    assert not gate.point_hooked(anchor_id="mooncake_hybrid_connector-05")
    assert not gate.point_hooked(hook_id=gate.hook_id("kv_transfer-04")), "a hook id is not a key of the list"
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


def test_the_image_side_of_the_cross_side_matrix():
    """The scenarios of the cross-side check (p0_probe_rerun/xcheck_final.py), as this image answers them.

    Each row is a list value, the anchor asked about, and whether the patch in this image records it. The node side
    answers the opposite for every row that has a wrapper this round, which is what makes the two sides exclusive;
    the rows kept here are this side's half of that matrix, so a change in the closure cannot pass unnoticed.
    """
    pool = ("kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06")
    rows = []
    # a member names the group: the whole group is handed over (the four rows the cross-side check found double)
    rows += [("kv_transfer-02", anchor_id, False) for anchor_id in pool]
    # the group names itself: unchanged
    rows += [("group:pool_pending", anchor_id, False) for anchor_id in pool]
    # the Hybrid table, by a member and by the group
    rows += [
        ("mooncake_hybrid_connector-05", "mooncake_hybrid_connector-04", False),
        ("group:hybrid_request_tasks", "mooncake_hybrid_connector-04", False),
        ("group:hybrid_request_tasks", "mooncake_hybrid_connector-13", True),  # no wrapper: in place for good
    ]
    # nothing listed, and a value that names only the other repository: everything stays here
    rows += [(None, "kv_transfer-02", True), ("V19", "kv_transfer-02", True)]
    for listed, anchor_id, expected in rows:
        gate = _gate() if listed is None else _with_env(listed)
        assert gate.records_in_patch(anchor_id) is expected, (listed, anchor_id)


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
