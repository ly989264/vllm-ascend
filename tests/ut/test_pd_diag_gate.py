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
    assert gate.records_in_patch_group(gate.GROUP_POOL_PENDING)


def test_malformed_value_leaves_every_point_with_the_patch():
    for raw in ("kv_transfer 03", "kv_transfer-03;kv_transfer-02", ",", "ещё"):
        gate = _with_env(raw)
        assert gate.hooked().source == "invalid", raw
        assert gate.records_in_patch("kv_transfer-03"), raw
        assert gate.records_in_patch_group(gate.GROUP_POOL_PENDING), raw


def test_a_named_group_moves_every_member():
    gate = _with_env(gate_group := "group:pool_pending")
    assert gate.hooked().source == "env"
    assert gate.GROUP_POOL_PENDING == gate_group
    for member in ("kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06"):
        assert not gate.records_in_patch(member), member
    assert not gate.records_in_patch_group(gate.GROUP_POOL_PENDING)
    # The other group is untouched, and so is every permanently in-place point.
    assert gate.records_in_patch("mooncake_hybrid_connector-04")
    assert gate.records_in_patch("mooncake_hybrid_connector-08")


def test_one_named_member_closes_over_its_group():
    gate = _with_env(" kv_transfer-03 ")
    assert gate.hooked().partial_groups == (gate.GROUP_POOL_PENDING,)
    assert not gate.records_in_patch("kv_transfer-02")
    assert not gate.records_in_patch("kv_transfer-04")
    assert any(entry["event"] == "gate_read" for entry in gate.selfcheck_records())


def test_a_point_with_no_wrapper_counterpart_always_stays_with_the_patch():
    gate = _with_env("mooncake_hybrid_connector-08,group:hybrid_request_tasks")
    assert gate.hook_of("mooncake_hybrid_connector-08") is None
    assert gate.records_in_patch("mooncake_hybrid_connector-08")
    assert not gate.records_in_patch("mooncake_hybrid_connector-05")


def test_the_coupling_group_number_of_the_consensus_names_both_tables():
    gate = _with_env("group-5")
    for member in ("kv_transfer-03", "mooncake_hybrid_connector-04", "mooncake_hybrid_connector-05"):
        assert not gate.records_in_patch(member), member
    assert not gate.records_in_patch_group(gate.GROUP_POOL_PENDING)
    assert not gate.records_in_patch_group(gate.GROUP_HYBRID_REQUEST_TASKS)


def test_the_list_may_name_a_point_by_its_anchor_or_its_hook():
    gate = _with_env("kv_transfer-04")
    assert not gate.records_in_patch("kv_transfer-04")
    assert gate.point_hooked(anchor_id="kv_transfer-04")
    assert gate.point_hooked(hook_id="kv_transfer-04")
    assert gate.point_hooked(group=gate.GROUP_POOL_PENDING), "the group was closed over"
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


def test_a_run_of_failures_ends_with_one_success():
    gate = _gate()
    for _ in range(gate.BREAKER_LIMIT - 1):
        gate.failed("kv_transfer-03", "a reason")
    gate.succeeded("kv_transfer-03")
    gate.failed("kv_transfer-03", "a reason")
    assert not gate.bypassed("kv_transfer-03")
    assert not gate.bypassed_group(gate.GROUP_POOL_PENDING)


def test_the_plugin_package_can_register_its_own_breaker_and_sink():
    gate = _gate()
    asked = []
    written = []
    gate.set_bypass_query(lambda point: asked.append(point) or point == "kv_transfer-04")
    gate.set_selfcheck_sink(written.append)
    assert gate.bypassed("kv_transfer-04")
    assert not gate.bypassed("kv_transfer-03")
    assert asked == ["kv_transfer-04", "kv_transfer-03"]
    gate.note("hook_not_installed", anchor_id="kv_transfer-03", reason="symbol not found")
    assert written and written[-1]["event"] == "hook_not_installed"


def test_a_failing_breaker_query_is_treated_as_not_tripped():
    gate = _gate()

    def raises(point):
        raise RuntimeError("the plugin package is mid-reload")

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
