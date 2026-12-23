#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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

"""Regression tests for the offline trace tools (``tools/trace/parse_logs.py`` / ``process_trace_model.py``).

Every log set follows the runtime contract::

    <asctime> - <<<Action: <action>; Timestamp:<seconds>; RequestID:<request_id>; Role:<role>_<ip>
    <asctime> - profile: <role>_<ip>|<17 '|'-separated fields, last one = engine step key>

Records that feed the ``time_analysis`` sheet of ``process_trace_model.py`` (each column = end - start):

* ``tokenizer排队耗时(ms)``: end ``Get prefill engine request and start pickle``,
  start ``PD api server get request``
* ``tokenizer耗时(ms)``: end ``Finish process request in prefill engine``,
  start ``Get prefill engine request and start pickle``
* ``waiting队列耗时(ms)``: end ``Prefill add waiting queue``, start ``Start process request in prefill engine``
* ``schedule耗时(ms)``: end ``success add to seq groups``, start ``try to schedule in waiting queue``
* ``pull kv耗时(ms)``: end ``Finish pull kv``, start ``Start pull kv``
* ``pull kv排队耗时(ms)``: end ``Start pull kv``, start ``Add need pulling sequence``

The ``.xlsx`` round trips need ``pandas`` and ``openpyxl``; those tests skip with a clear reason when the
packages are not installed (the parsing / aggregation logic itself is tested without them).
"""

import copy
import importlib.util
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TRACE_TOOLS = REPO_ROOT / "tools" / "trace"
PARSE_LOGS = TRACE_TOOLS / "parse_logs.py"
PROCESS_MODEL = TRACE_TOOLS / "process_trace_model.py"

PREFILL_IP = "10.0.0.1"
DECODE_IP = "10.0.0.2"
T0 = 1_769_000_000.0  # 2026-01-21 18:26:40 UTC; every timestamp of a log set is T0 plus a small offset

ARRIVAL_P = "PD api server get request"
ARRIVAL_D = "Enter decode to generate"
RENDER_START = "Get prefill engine request and start pickle"
RENDER_END = "Finish process request in prefill engine"
ENGINE_START_P = "Start process request in prefill engine"
ENGINE_START_D = "Start to dispatch decode request"
ADD_WAITING_QUEUE = "Prefill add waiting queue"
PREFILL_DONE = "Finish prefill pickle and start response"
DECODE_DONE = "Finish decode pickle and start response"

# (action, offset in seconds) of the records one healthy request leaves in each process log.
P_API_RECORDS = [
    (ARRIVAL_P, 0.000),
    (RENDER_START, 0.020),
    (RENDER_END, 0.070),
]
P_ENGINE_RECORDS = [
    (ENGINE_START_P, 0.080),
    (ADD_WAITING_QUEUE, 0.085),
    ("try to schedule in waiting queue", 0.100),
    ("Prefill get new_blocks", 0.105),
    ("success add to seq groups", 0.110),
    ("Prefill start execute_model", 0.120),
    ("Prefill start execute main model", 0.125),
    ("Prefill done execute main model", 0.300),
    ("Prefill done execute_model", 0.310),
    ("Start to send output in prefill stage", 0.320),
    ("Client get prefill output", 0.330),
    ("Pop output queues", 0.340),
    (PREFILL_DONE, 0.350),
    ("Prefill free kv blocks", 0.900),
]
D_API_RECORDS = [
    (ARRIVAL_D, 0.005),
    ("First decode output token", 0.900),
    ("Second decode output token", 0.950),
    ("Third decode output token", 1.000),
    (DECODE_DONE, 1.100),
]
D_ENGINE_RECORDS = [
    (ENGINE_START_D, 0.090),
    ("try to schedule in waiting queue", 0.150),
    ("Add need pulling sequence", 0.400),
    ("Start pull kv", 0.410),
    ("Finish pull kv", 0.800),
    ("Start append running sequence for decode", 0.810),
    ("Start to send output", 0.820),
]

# group -> (log file, role, ip, records). The "api" groups are written by the API server and carry the
# id the client knows; the "engine" groups are written by the engine and carry the engine-side id.
LOG_GROUPS = {
    "p_api": ("prefill/log_pid_101_tid_1.log", "prefill", PREFILL_IP, P_API_RECORDS),
    "p_engine": ("prefill/log_pid_102_tid_1.log", "prefill", PREFILL_IP, P_ENGINE_RECORDS),
    "d_api": ("decode/log_pid_201_tid_1.log", "decode", DECODE_IP, D_API_RECORDS),
    "d_engine": ("decode/log_pid_202_tid_1.log", "decode", DECODE_IP, D_ENGINE_RECORDS),
}
ALL_GROUPS = tuple(LOG_GROUPS)
ENGINE_GROUPS = ("p_engine", "d_engine")
API_GROUPS = ("p_api", "d_api")
P_ENGINE_LOG = LOG_GROUPS["p_engine"][0]
D_ENGINE_LOG = LOG_GROUPS["d_engine"][0]
# Worker-level records only: no arrival and no engine start record at all.
WORKER_RECORDS = (
    "Prefill start execute main model",
    "Prefill done execute main model",
    "Start pull kv",
    "Finish pull kv",
    DECODE_DONE,
)

MISSING_XLSX_STACK = (
    "pandas/openpyxl are not installed in this environment (installation is not allowed here); "
    "the .xlsx round trip has to be verified in the integration environment"
)
# Engine step key written by the runtime: <stream tag>-<step index>-<content digest>.
STEP_KEY = "1234567890-0000000007-9f8e7d6c5a4b3c2d"


def _asctime(timestamp):
    moment = datetime.fromtimestamp(timestamp, tz=UTC)
    return moment.strftime("%Y-%m-%d %H:%M:%S") + f",{moment.microsecond // 1000:03d}"


def _add(files, path, timestamp, message):
    files.setdefault(path, []).append((timestamp, f"{_asctime(timestamp)} - {message}\n"))


def _request(
    files,
    request_id,
    start,
    *,
    groups=ALL_GROUPS,
    api_id=None,
    prefill_id=None,
    decode_id=None,
    actions=None,
    decode_arrival_offset=None,
    decode_clock_offset=0.0,
    prefill_ip=None,
    decode_ip=None,
):
    """Append the records of one request attempt to ``files``.

    The API-server records (``p_api`` / ``d_api``) carry ``api_id`` (default ``request_id``); the engine
    records carry ``prefill_id`` / ``decode_id`` (default ``request_id``). ``actions`` keeps only the
    named actions and ``decode_arrival_offset`` moves the decode arrival record. ``decode_clock_offset``
    shifts only the decode ``Timestamp:`` values (per-node monotonic clocks of #42 mode 2 leave the
    asctime prefixes aligned), and ``prefill_ip`` / ``decode_ip`` write the attempt on other nodes.
    """
    ids = {
        "p_api": api_id or request_id,
        "d_api": api_id or request_id,
        "p_engine": prefill_id or request_id,
        "d_engine": decode_id or request_id,
    }
    for group in groups:
        path, role, ip, records = LOG_GROUPS[group]
        if group.startswith("p_") and prefill_ip is not None:
            ip = prefill_ip
        if group.startswith("d_") and decode_ip is not None:
            ip = decode_ip
        for action, offset in records:
            if actions is not None and action not in actions:
                continue
            if action == ARRIVAL_D and decode_arrival_offset is not None:
                offset = decode_arrival_offset
            timestamp = start + offset
            stamp = timestamp + (decode_clock_offset if group.startswith("d_") else 0.0)
            _add(
                files,
                path,
                timestamp,
                f"<<<Action: {action}; Timestamp:{stamp}; RequestID:{ids[group]}; Role:{role}_{ip}",
            )


def _child_request(files, child_id, api_id, start):
    """Engine records of one child request; the API server only logs the parent ``api_id``."""
    _request(files, child_id, start, groups=ENGINE_GROUPS, api_id=api_id)


def _write_logs(root, files):
    for path, lines in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(line for _, line in sorted(lines, key=lambda item: item[0])), newline="\n")


def _profile_line(role, ip, start, core_key, *, decode=False):
    """One ``profile:`` record: ``<role>_<ip>`` + 17 '|'-separated fields (the last one is the step key)."""
    reqs_ids, bs_tokens = ("[]", "[]") if decode else ("['chatcmpl-x']", "[128]")
    fields = [
        start + 0.005,
        start + 0.105,
        100.0,
        1,
        128,
        0,
        reqs_ids,
        bs_tokens,
        start + 0.010,
        start + 0.100,
        90.0,
        0.1,
        1000,
        900,
        890,
        10,
        core_key,
    ]
    return f"profile: {role}_{ip}|" + "|".join(str(field) for field in fields)


def _load_tool(path):
    spec = importlib.util.spec_from_file_location(f"trace_tool_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def parse_logs():
    module = _load_tool(PARSE_LOGS)
    yield module
    sys.modules.pop(module.__name__, None)


@pytest.fixture
def process_model():
    module = _load_tool(PROCESS_MODEL)
    yield module
    sys.modules.pop(module.__name__, None)


def _records(parse_logs, root):
    return parse_logs.collect_trace_records(str(root))


def _first_timestamp(row):
    return min(value for value in row.values() if isinstance(value, float))


def _rows(records, request_id):
    """Rows of one request id, oldest attempt first (a reused id yields one row per attempt)."""
    return sorted((row for row in records.rows if row["RequestID"] == request_id), key=_first_timestamp)


def _xlsx_stack_available():
    try:
        import openpyxl  # noqa: F401
        import pandas  # noqa: F401
    except ImportError:
        return False
    return True


def _require_xlsx_stack():
    pytest.importorskip("pandas", reason=MISSING_XLSX_STACK)
    pytest.importorskip("openpyxl", reason=MISSING_XLSX_STACK)


def _ms(value):
    """Durations come from epoch timestamps (a float keeps ~0.2 us at that scale): allow 1 us."""
    return pytest.approx(value, abs=1e-3)


def _run(script, *args):
    return subprocess.run(
        [sys.executable, str(script), *(str(arg) for arg in args)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


# ---------------------------------------------------------------------------------------------
# C1 - 表一 #3: a reused X-Request-Id is one request instance per attempt
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("gap", [5.0, 3 * 3600.0], ids=["5s-apart", "hours-apart"])
def test_c1_reused_request_id_gives_one_row_per_attempt(tmp_path, parse_logs, gap):
    files = {}
    _request(files, "chatcmpl-reuse", T0)
    _request(files, "chatcmpl-reuse", T0 + gap)
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-reuse")

    assert len(rows) == 2
    for row, start in zip(rows, (T0, T0 + gap), strict=True):
        assert row["STATUS"] == "complete"
        assert row[ARRIVAL_P] == pytest.approx(start)
        assert row[RENDER_START] == pytest.approx(start + 0.020)
        assert row["Prefill start execute_model"] == pytest.approx(start + 0.120)
        assert row[DECODE_DONE] == pytest.approx(start + 1.100)
        # The arrival of one attempt is never subtracted from the execution of the next one.
        assert row[RENDER_START] - row[ARRIVAL_P] == pytest.approx(0.020)
        assert row["Prefill start execute_model"] - row[ARRIVAL_P] == pytest.approx(0.120)


def test_c1_retry_after_failed_attempt_has_no_fabricated_queue_delay(tmp_path, parse_logs):
    files = {}
    # the first attempt fails before it reaches the engine; the client retries with the same id 5 s later
    _request(files, "chatcmpl-retry", T0, groups=API_GROUPS, actions=(ARRIVAL_P, ARRIVAL_D))
    _request(files, "chatcmpl-retry", T0 + 5.0)
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-retry")

    assert [row["STATUS"] for row in rows] == ["api_only", "complete"]
    assert rows[0][ARRIVAL_P] == pytest.approx(T0)
    assert rows[0]["Prefill start execute_model"] == "-"
    assert rows[1][ARRIVAL_P] == pytest.approx(T0 + 5.0)
    assert rows[1]["Prefill start execute_model"] == pytest.approx(T0 + 5.120)


def test_c1_reuse_without_api_records_splits_on_repeated_engine_start(tmp_path, parse_logs):
    files = {}
    _request(files, "chatcmpl-reuse", T0, groups=ENGINE_GROUPS)
    _request(files, "chatcmpl-reuse", T0 + 5.0, groups=ENGINE_GROUPS)
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-reuse")

    assert len(rows) == 2
    for row, start in zip(rows, (T0, T0 + 5.0), strict=True):
        assert row[ENGINE_START_P] == pytest.approx(start + 0.080)
        assert row[ENGINE_START_D] == pytest.approx(start + 0.090)
        assert row["Prefill start execute_model"] == pytest.approx(start + 0.120)
        assert row["STATUS"] == "complete"


def test_c1_reuse_without_any_start_record_splits_after_finished_request(tmp_path, parse_logs):
    files = {}
    for start in (T0, T0 + 2 * 3600.0):
        _request(files, "chatcmpl-reuse", start, actions=WORKER_RECORDS)
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-reuse")

    assert len(rows) == 2
    for row, start in zip(rows, (T0, T0 + 2 * 3600.0), strict=True):
        assert row["Prefill start execute main model"] == pytest.approx(start + 0.125)
        assert row[DECODE_DONE] == pytest.approx(start + 1.100)


def test_c1_single_request_with_both_arrivals_stays_one_row(tmp_path, parse_logs):
    files = {}
    _request(files, "chatcmpl-single", T0)
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert [row["RequestID"] for row in rows] == ["chatcmpl-single"]
    assert rows[0]["STATUS"] == "complete"
    assert rows[0]["P_NODE"] == PREFILL_IP
    assert rows[0]["D_NODE"] == DECODE_IP
    assert rows[0][ARRIVAL_P] == pytest.approx(T0)
    assert rows[0][ARRIVAL_D] == pytest.approx(T0 + 0.005)


def test_c1_decode_arrival_stamped_before_prefill_arrival_stays_one_row(tmp_path, parse_logs):
    """Node clocks are not synchronised: the decode arrival may be stamped before the prefill one."""
    files = {}
    _request(files, "chatcmpl-skew", T0, decode_arrival_offset=-2.0)
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert [row["RequestID"] for row in rows] == ["chatcmpl-skew"]
    assert rows[0]["STATUS"] == "complete"
    assert rows[0][ARRIVAL_D] == pytest.approx(T0 - 2.0)
    assert rows[0][ARRIVAL_P] == pytest.approx(T0)


@pytest.mark.parametrize(
    "repeat_offset, group, actions",
    [
        (0.0, "p_engine", (ENGINE_START_P, ADD_WAITING_QUEUE)),  # a hook that fired twice at the same instant
        (0.5, "d_engine", (ENGINE_START_D,)),  # repeated 0.5 s later, before the decode side finished
    ],
    ids=["same-instant", "before-decode-finished"],
)
def test_c1_records_repeated_within_one_attempt_are_not_split(tmp_path, parse_logs, repeat_offset, group, actions):
    """A hook that fires twice within milliseconds (e.g. through a wrapped base class) is no new attempt."""
    files = {}
    _request(files, "chatcmpl-dup", T0)
    _request(files, "chatcmpl-dup", T0 + repeat_offset, groups=(group,), actions=actions)
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert [row["RequestID"] for row in rows] == ["chatcmpl-dup"]
    assert rows[0]["STATUS"] == "complete"


# ---------------------------------------------------------------------------------------------
# C2 - 表一 #4 (offline part): an 8-hex suffix is only stripped for a known API-level parent
# ---------------------------------------------------------------------------------------------


def test_c2_ids_ending_in_8_hex_digits_stay_separate_records(tmp_path, parse_logs):
    files = {}
    _request(files, "chatcmpl-job-00000001", T0)
    _request(files, "chatcmpl-job-00000002", T0 + 1.0)
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert sorted(row["RequestID"] for row in rows) == ["chatcmpl-job-00000001", "chatcmpl-job-00000002"]
    by_id = {row["RequestID"]: row for row in rows}
    for request_id, start in (("chatcmpl-job-00000001", T0), ("chatcmpl-job-00000002", T0 + 1.0)):
        assert by_id[request_id]["STATUS"] == "complete"
        assert by_id[request_id]["Prefill start execute_model"] == pytest.approx(start + 0.120)
        assert by_id[request_id]["Finish pull kv"] == pytest.approx(start + 0.800)


def test_c2_engine_ids_with_random_suffix_join_their_api_level_id(tmp_path, parse_logs):
    """vLLM 0.35.0 default: every engine rewrites the id it received into ``<id>-<8 random hex>``."""
    files = {}
    _request(
        files,
        "chatcmpl-job-00000001",
        T0,
        prefill_id="chatcmpl-job-00000001-1a2b3c4d",
        decode_id="chatcmpl-job-00000001-0a1b2c3d",
    )
    _request(
        files,
        "chatcmpl-job-00000002",
        T0 + 1.0,
        prefill_id="chatcmpl-job-00000002-9f8e7d6c",
        decode_id="chatcmpl-job-00000002-8e7d6f5a",
    )
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert sorted(row["RequestID"] for row in rows) == ["chatcmpl-job-00000001", "chatcmpl-job-00000002"]
    for row in rows:
        assert row["STATUS"] == "complete"
        assert row["Start pull kv"] == pytest.approx(row[ARRIVAL_P] + 0.410)


def test_c2_old_style_log_links_engine_suffix_to_api_id(tmp_path, parse_logs):
    files = {}
    _request(files, "chatcmpl-abc", T0, prefill_id="chatcmpl-abc-1a2b3c4d", decode_id="chatcmpl-abc-9f8e7d6c")
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-abc")

    assert len(rows) == 1
    assert rows[0]["STATUS"] == "complete"
    assert rows[0]["P_NODE"] == PREFILL_IP
    assert rows[0]["D_NODE"] == DECODE_IP
    assert rows[0][ARRIVAL_P] == pytest.approx(T0)
    assert rows[0][ADD_WAITING_QUEUE] == pytest.approx(T0 + 0.085)
    assert rows[0]["Finish pull kv"] == pytest.approx(T0 + 0.800)


def test_c2_suffix_without_api_level_parent_is_kept_whole(tmp_path, parse_logs):
    """Only engine records: nothing proves that ``chatcmpl-abc`` is a real id, so nothing is truncated."""
    files = {}
    _request(files, "chatcmpl-abc-1a2b3c4d", T0, groups=ENGINE_GROUPS)
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert [row["RequestID"] for row in rows] == ["chatcmpl-abc-1a2b3c4d"]
    assert rows[0]["STATUS"] == "complete"


# ---------------------------------------------------------------------------------------------
# C3 - 表一 #5: multi-prompt and n > 1 child requests
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "child_ids, expected_ids",
    [
        (("chatcmpl-family_0", "chatcmpl-family_1"), ("chatcmpl-family_0", "chatcmpl-family_1")),
        (("0_chatcmpl-family", "1_chatcmpl-family"), ("0_chatcmpl-family", "1_chatcmpl-family")),
        (
            ("chatcmpl-family_0-1a2b3c4d", "chatcmpl-family_1-9f8e7d6c"),
            ("chatcmpl-family_0", "chatcmpl-family_1"),
        ),
        (("0_chatcmpl-family-1a2b3c4d", "1_chatcmpl-family-9f8e7d6c"), ("0_chatcmpl-family", "1_chatcmpl-family")),
    ],
    ids=["suffix", "prefix", "suffix+hex", "prefix+hex"],
)
def test_c3_child_requests_inherit_api_records_and_get_one_complete_row_each(
    tmp_path, parse_logs, child_ids, expected_ids
):
    files = {}
    _request(files, "chatcmpl-family", T0, groups=API_GROUPS)
    for child_id in child_ids:
        _child_request(files, child_id, "chatcmpl-family", T0)
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    # the row id is the id the engine logged (without the random "-<8 hex>" suffix)
    assert [row["RequestID"] for row in rows] == list(expected_ids)
    for row in rows:
        assert row["STATUS"] == "complete"
        assert row["P_NODE"] == PREFILL_IP
        assert row["D_NODE"] == DECODE_IP
        # engine records of the child itself
        assert row[ADD_WAITING_QUEUE] == pytest.approx(T0 + 0.085)
        assert row["Start pull kv"] == pytest.approx(T0 + 0.410)
        # API-level records of the parent, inherited by every child
        assert row[ARRIVAL_P] == pytest.approx(T0)
        assert row[ARRIVAL_D] == pytest.approx(T0 + 0.005)
        assert row[RENDER_START] == pytest.approx(T0 + 0.020)
        assert row[RENDER_END] == pytest.approx(T0 + 0.070)
        assert row["First decode output token"] == pytest.approx(T0 + 0.900)
        assert row[DECODE_DONE] == pytest.approx(T0 + 1.100)


def test_c3_reused_id_with_child_requests_keeps_attempts_apart(tmp_path, parse_logs):
    files = {}
    for start in (T0, T0 + 5.0):
        _request(files, "chatcmpl-family", start, groups=API_GROUPS)
        _child_request(files, "chatcmpl-family_0", "chatcmpl-family", start)
        _child_request(files, "chatcmpl-family_1", "chatcmpl-family", start)
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert len(rows) == 4
    for row in rows:
        assert row[RENDER_START] - row[ARRIVAL_P] == pytest.approx(0.020)
        assert row["Prefill start execute_model"] - row[ARRIVAL_P] == pytest.approx(0.120)
        assert row["STATUS"] == "complete"
    assert sorted(round(row[ARRIVAL_P] - T0, 3) for row in rows) == [0.0, 0.0, 5.0, 5.0]


def test_c3_family_without_child_engine_records_keeps_the_parent_row(tmp_path, parse_logs):
    files = {}
    _request(files, "chatcmpl-family", T0, groups=API_GROUPS)
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert [row["RequestID"] for row in rows] == ["chatcmpl-family"]
    assert rows[0]["STATUS"] == "api_only"


def test_c3_api_level_id_that_looks_like_a_child_is_not_a_child(tmp_path, parse_logs):
    files = {}
    _request(files, "chatcmpl-parent", T0)
    _request(files, "chatcmpl-parent_1", T0 + 1.0)  # a second client request whose own id ends in "_1"
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert sorted(row["RequestID"] for row in rows) == ["chatcmpl-parent", "chatcmpl-parent_1"]
    assert {row["STATUS"] for row in rows} == {"complete"}


# ---------------------------------------------------------------------------------------------
# C4 - 表一 #6: no request is dropped, STATUS says what was recorded
# ---------------------------------------------------------------------------------------------


def test_c4_one_sided_and_api_only_requests_are_kept_with_status(tmp_path, parse_logs):
    files = {}
    _request(files, "chatcmpl-ok", T0)
    _request(files, "chatcmpl-prefill-only", T0 + 1.0, groups=("p_api", "p_engine"))
    _request(files, "chatcmpl-decode-only", T0 + 2.0, groups=("d_api", "d_engine"))
    _request(files, "chatcmpl-rejected", T0 + 3.0, groups=API_GROUPS, actions=(ARRIVAL_P, ARRIVAL_D))
    _write_logs(tmp_path, files)

    rows = {row["RequestID"]: row for row in _records(parse_logs, tmp_path).rows}

    assert sorted(rows) == ["chatcmpl-decode-only", "chatcmpl-ok", "chatcmpl-prefill-only", "chatcmpl-rejected"]
    assert rows["chatcmpl-ok"]["STATUS"] == "complete"
    assert rows["chatcmpl-ok"]["P_NODE"] == PREFILL_IP
    assert rows["chatcmpl-ok"]["D_NODE"] == DECODE_IP

    assert rows["chatcmpl-prefill-only"]["STATUS"] == "prefill_only"
    assert rows["chatcmpl-prefill-only"]["P_NODE"] == PREFILL_IP
    assert rows["chatcmpl-prefill-only"]["D_NODE"] == "-"
    assert rows["chatcmpl-prefill-only"][PREFILL_DONE] == pytest.approx(T0 + 1.350)
    assert rows["chatcmpl-prefill-only"]["Start pull kv"] == "-"

    assert rows["chatcmpl-decode-only"]["STATUS"] == "decode_only"
    assert rows["chatcmpl-decode-only"]["P_NODE"] == "-"
    assert rows["chatcmpl-decode-only"]["D_NODE"] == DECODE_IP
    assert rows["chatcmpl-decode-only"][ENGINE_START_D] == pytest.approx(T0 + 2.090)
    assert rows["chatcmpl-decode-only"][RENDER_START] == "-"

    assert rows["chatcmpl-rejected"]["STATUS"] == "api_only"
    assert rows["chatcmpl-rejected"][ARRIVAL_P] == pytest.approx(T0 + 3.0)
    assert rows["chatcmpl-rejected"][ARRIVAL_D] == pytest.approx(T0 + 3.005)
    assert rows["chatcmpl-rejected"][ADD_WAITING_QUEUE] == "-"


def test_c4_status_report_names_the_request_instead_of_none(tmp_path, parse_logs, capsys):
    files = {}
    _request(files, "chatcmpl-prefill-only", T0, groups=("p_api", "p_engine"))
    _write_logs(tmp_path, files)

    _records(parse_logs, tmp_path)

    out = capsys.readouterr().out
    assert "request_id: None" not in out
    assert "request_id: chatcmpl-prefill-only" in out
    assert "prefill_only" in out


def test_c4_records_without_role_are_kept(tmp_path, parse_logs):
    files = {}
    for action, offset in P_API_RECORDS + P_ENGINE_RECORDS:
        timestamp = T0 + offset
        _add(
            files,
            "prefill/log_pid_101_tid_1.log",
            timestamp,
            f"<<<Action: {action}; Timestamp:{timestamp}; RequestID:chatcmpl-norole",
        )
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert [row["RequestID"] for row in rows] == ["chatcmpl-norole"]
    assert rows[0]["STATUS"] == "unknown"
    assert rows[0]["P_NODE"] == "-"
    assert rows[0]["D_NODE"] == "-"
    assert rows[0][PREFILL_DONE] == pytest.approx(T0 + 0.350)


def test_c4_records_with_unknown_role_are_kept(tmp_path, parse_logs):
    files = {}
    for action, offset in P_ENGINE_RECORDS:
        timestamp = T0 + offset
        _add(
            files,
            P_ENGINE_LOG,
            timestamp,
            f"<<<Action: {action}; Timestamp:{timestamp}; RequestID:chatcmpl-noroleenv; Role:unknown_{PREFILL_IP}",
        )
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert [row["RequestID"] for row in rows] == ["chatcmpl-noroleenv"]
    assert rows[0]["STATUS"] == "unknown"
    assert rows[0]["P_NODE"] == "-"
    assert rows[0]["D_NODE"] == "-"
    assert rows[0][ADD_WAITING_QUEUE] == pytest.approx(T0 + 0.085)


# ---------------------------------------------------------------------------------------------
# C5 - 表一 #7 (offline part): role/ip split and per-line fault isolation
# ---------------------------------------------------------------------------------------------


def test_c5_unknown_role_line_does_not_abort_the_log_file(tmp_path, parse_logs):
    files = {}
    _add(
        files,
        P_ENGINE_LOG,
        T0 - 1.0,
        f"<<<Action: {ADD_WAITING_QUEUE}; Timestamp:{T0 - 1.0}; RequestID:chatcmpl-legacy;"
        f" Role:unknown_role_{PREFILL_IP}",
    )
    _request(files, "chatcmpl-after-legacy", T0)
    _request(files, "chatcmpl-second", T0 + 1.0)
    _write_logs(tmp_path, files)

    records = _records(parse_logs, tmp_path)

    # The legacy line is parsed (role "unknown_role" is neither prefill nor decode) ...
    legacy = _rows(records, "chatcmpl-legacy")
    assert len(legacy) == 1
    assert legacy[0][ADD_WAITING_QUEUE] == pytest.approx(T0 - 1.0)
    assert legacy[0]["STATUS"] == "unknown"
    # ... and every request logged after it in the same file is still there.
    others = [row for row in records.rows if row["RequestID"] != "chatcmpl-legacy"]
    assert sorted(row["RequestID"] for row in others) == ["chatcmpl-after-legacy", "chatcmpl-second"]
    assert {row["STATUS"] for row in others} == {"complete"}


def test_c5_role_without_ip_degrades_to_dash(tmp_path, parse_logs):
    files = {}
    _add(
        files,
        "decode/log_pid_201_tid_1.log",
        T0,
        f"<<<Action: {ARRIVAL_D}; Timestamp:{T0}; RequestID:chatcmpl-noip; Role:decode",
    )
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert [(row["RequestID"], row["D_NODE"], row["STATUS"]) for row in rows] == [("chatcmpl-noip", "-", "api_only")]


def test_c5_malformed_line_in_the_middle_does_not_lose_the_other_lines(tmp_path, parse_logs, capsys):
    files = {}
    _request(files, "chatcmpl-first", T0)
    _request(files, "chatcmpl-second", T0 + 5.0)
    # three malformed lines in the decode engine log, between the two requests (lines 8, 9 and 10)
    _add(
        files, D_ENGINE_LOG, T0 + 2.0, "profile_mainmodel: decode_10.0.0.2|not-a-number|1769000002.0|1.0|1-1769000002.0"
    )
    _add(
        files,
        D_ENGINE_LOG,
        T0 + 2.5,
        f"<<<Action: {ENGINE_START_D}; Timestamp:1.2.3.4; RequestID:chatcmpl-broken; Role:decode_{DECODE_IP}",
    )
    _add(files, D_ENGINE_LOG, T0 + 2.6, "profile: decode_10.0.0.2|only-two|fields")
    _write_logs(tmp_path, files)

    records = _records(parse_logs, tmp_path)

    # the records before and after the malformed lines are all there
    for request_id, start in (("chatcmpl-first", T0), ("chatcmpl-second", T0 + 5.0)):
        rows = _rows(records, request_id)
        assert len(rows) == 1
        assert rows[0][ENGINE_START_D] == pytest.approx(start + 0.090)
        assert rows[0]["STATUS"] == "complete"
    assert [row["RequestID"] for row in records.rows] == ["chatcmpl-first", "chatcmpl-second"]
    assert len(records.decode_engine_step_lines) == 0
    # one warning for the file, with the line numbers of the malformed lines
    out = capsys.readouterr().out
    log_path = str(tmp_path / D_ENGINE_LOG)
    warnings = [line for line in out.splitlines() if line.startswith(f"Warning: {log_path}")]
    assert len(warnings) == 1
    assert "3 malformed" in warnings[0]
    for line_no in (8, 9, 10):
        assert f"line {line_no}" in warnings[0]
    assert "Error reading" not in out


def test_c5_unreadable_log_file_does_not_stop_the_other_files(tmp_path, parse_logs, capsys):
    files = {}
    _request(files, "chatcmpl-first", T0)
    _write_logs(tmp_path, files)
    # a dangling symlink is listed as a file but cannot be opened
    try:
        os.symlink(str(tmp_path / "no-such-target"), tmp_path / "prefill" / "log_pid_103.log")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a dangling symlink here: {exc}")

    rows = _records(parse_logs, tmp_path).rows

    assert [row["RequestID"] for row in rows] == ["chatcmpl-first"]
    assert "Error reading" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# C6 - compatibility with process_trace_model.py, #42 Mode 2 and the command line
# ---------------------------------------------------------------------------------------------


def test_c6_profile_stages_lines_are_ignored_silently(tmp_path, parse_logs, capsys):
    files = {}
    _request(files, "chatcmpl-stages", T0)
    _add(files, P_ENGINE_LOG, T0 + 0.3, _profile_line("prefill", PREFILL_IP, T0, "7-1769000000.1"))
    _add(files, D_ENGINE_LOG, T0 + 0.3, _profile_line("decode", DECODE_IP, T0, "7-1769000000.1", decode=True))
    reference = copy.deepcopy(files)
    for stage in ("prepare", "transfer"):
        _add(files, P_ENGINE_LOG, T0 + 0.25, f"profile_stages: prefill_{PREFILL_IP}|{T0}|{T0 + 1}|{stage}|0.1|7")
    _write_logs(tmp_path / "reference", reference)
    _write_logs(tmp_path / "with_stages", files)

    expected = _records(parse_logs, tmp_path / "reference")
    actual = _records(parse_logs, tmp_path / "with_stages")

    assert actual.rows == expected.rows
    assert actual.engine_step_lines == expected.engine_step_lines
    assert actual.decode_engine_step_lines == expected.decode_engine_step_lines
    assert actual.malformed_lines == expected.malformed_lines == []
    output = capsys.readouterr().out
    assert "Error" not in output
    assert "Warning" not in output


def test_c6_parse_logs_cli_without_directory_prints_usage():
    result = _run(PARSE_LOGS)

    assert result.returncode == 0
    assert "Please input log directory" in result.stdout
    assert "Traceback" not in result.stderr


def test_c6_process_model_cli_shows_usage_without_pandas():
    result = _run(PROCESS_MODEL, "--help")

    assert result.returncode == 0
    assert "input_dir" in result.stdout
    assert "output_dir" in result.stdout
    assert "Traceback" not in result.stderr


def test_c6_process_model_cli_defaults_to_the_script_directory(process_model):
    assert process_model.default_paths() == tuple(
        str(TRACE_TOOLS / name)
        for name in ("engine_step.xlsx", "time_analysis.xlsx", "trace_model.xlsx", "trace_model_avg.xlsx")
    )


def test_c6_process_model_cli_reports_missing_workbooks(tmp_path):
    result = _run(PROCESS_MODEL, tmp_path / "missing")

    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    output = result.stdout + result.stderr
    assert str(tmp_path / "missing" / "engine_step.xlsx") in output
    assert str(tmp_path / "missing" / "time_analysis.xlsx") in output


def test_c6_process_model_cli_rejects_too_many_arguments(tmp_path):
    result = _run(PROCESS_MODEL, tmp_path, tmp_path, tmp_path)

    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_c6_parse_logs_cli_without_pandas_prints_a_clear_message(tmp_path):
    if _xlsx_stack_available():
        pytest.skip("pandas/openpyxl are installed: the missing-dependency message is not reachable")
    files = {}
    _request(files, "chatcmpl-nopandas", T0)
    _write_logs(tmp_path, files)

    result = _run(PARSE_LOGS, tmp_path)

    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    output = result.stdout + result.stderr
    assert "pandas" in output
    assert "openpyxl" in output


def test_c6_parse_logs_cli_writes_backward_compatible_workbook(tmp_path, parse_logs):
    _require_xlsx_stack()
    import pandas as pd

    files = {}
    _request(files, "chatcmpl-ok", T0)
    _request(files, "chatcmpl-prefill-only", T0 + 5.0, groups=("p_api", "p_engine"))
    _add(files, P_ENGINE_LOG, T0 + 0.3, _profile_line("prefill", PREFILL_IP, T0, f"7-{T0 + 0.010}"))
    _add(files, D_ENGINE_LOG, T0 + 0.3, _profile_line("decode", DECODE_IP, T0, f"7-{T0 + 0.010}", decode=True))
    _add(
        files,
        D_ENGINE_LOG,
        T0 + 0.3,
        f"profile_mainmodel: decode_{DECODE_IP}|{T0 + 0.125}|{T0 + 0.3}|175.0|7-{T0 + 0.010}",
    )
    _write_logs(tmp_path, files)

    result = _run(PARSE_LOGS, tmp_path)

    assert result.returncode == 0, result.stderr
    action_map = parse_logs._get_action_map()
    book = pd.ExcelFile(tmp_path / "time_analysis.xlsx")
    assert book.sheet_names == ["time_analysis", "Summary"]
    sheet = pd.read_excel(book, sheet_name="time_analysis")
    assert list(sheet.columns) == ["RequestID", "P_NODE", "D_NODE", *action_map, "STATUS"]
    assert sheet.iloc[0].fillna("").tolist() == ["", "", "", *action_map.values(), parse_logs.STATUS_LABEL]
    data = sheet.iloc[1:].reset_index(drop=True)
    assert data["RequestID"].tolist() == ["chatcmpl-ok", "chatcmpl-prefill-only"]
    assert data["STATUS"].tolist() == ["complete", "prefill_only"]
    assert data.loc[0, ARRIVAL_P] == pytest.approx(T0)
    assert data.loc[1, "Start pull kv"] == "-"

    summary = pd.read_excel(book, sheet_name="Summary")
    rows = _records(parse_logs, tmp_path).rows
    assert summary["RequestID"].tolist() == [row["RequestID"] for row in rows]
    assert summary["ActionCount"].tolist() == [sum(isinstance(value, float) for value in row.values()) for row in rows]

    steps = pd.ExcelFile(tmp_path / "engine_step.xlsx")
    assert steps.sheet_names == ["engine_step", "decode_engine_step", "decode_die_load"]
    engine_step = pd.read_excel(steps, sheet_name="engine_step")
    assert list(engine_step.columns) == parse_logs._get_engine_step_headers()
    assert engine_step.loc[0, "node"] == f"prefill_{PREFILL_IP}"
    assert engine_step.loc[0, "engine_core_str"] == f"7-{T0 + 0.010}"
    decode_step = pd.read_excel(steps, sheet_name="decode_engine_step")
    # the timing joined on the step key is written as a number, without the line terminator of the record
    assert decode_step.loc[0, "execute_main_model_cost_time"] == pytest.approx(175.0)
    # no profile_mtpmodel: record: the six timing columns are always filled, unknown ones with 0.0
    assert decode_step.loc[0, "execute_mtp_model_cost_time"] == 0.0

    # the one-sided row ("-" in its missing engine columns) must not break the modelling step
    modelled = _run(PROCESS_MODEL, tmp_path, tmp_path / "model")
    assert modelled.returncode == 0, modelled.stderr
    model = pd.read_excel(tmp_path / "model" / "trace_model.xlsx", sheet_name="time_analysis")
    assert model["request p_node"].tolist()[:2] == [PREFILL_IP, PREFILL_IP]
    assert model.loc[0, "tokenizer排队耗时(ms)"] == _ms(20.0)
    assert model.loc[1, "tokenizer排队耗时(ms)"] == _ms(20.0)  # the prefill-only request keeps its API records
    assert pd.isna(model.loc[1, "pull kv耗时(ms)"])


@pytest.mark.parametrize("engine_steps", [False, True], ids=["actions-only", "with-engine-steps"])
def test_c6_end_to_end_tokenizer_durations_are_real_numbers(tmp_path, engine_steps):
    """parse_logs.py -> process_trace_model.py keeps the tokenizer durations that were logged.

    ``tokenizer排队耗时(ms)`` = (``Get prefill engine request and start pickle`` - ``PD api server get
    request``) * 1000 and ``tokenizer耗时(ms)`` = (``Finish process request in prefill engine`` - ``Get
    prefill engine request and start pickle``) * 1000; the log set places these records 20 ms and 50 ms
    apart (see the module docstring for the other columns). With ``engine_steps`` the log set also holds
    the engine step records, joined on ``STEP_KEY`` and accompanied by a ``profile_stages:`` record that
    must be ignored; without them no ``engine_step.xlsx`` exists and the modelling must still succeed.
    """
    _require_xlsx_stack()
    import pandas as pd

    files = {}
    _request(files, "chatcmpl-e2e", T0)
    if engine_steps:
        _add_engine_step_records(files)
    _write_logs(tmp_path / "logs", files)

    parsed = _run(PARSE_LOGS, tmp_path / "logs")
    assert parsed.returncode == 0, parsed.stderr
    assert "Error" not in parsed.stdout
    assert "Warning" not in parsed.stdout
    assert (tmp_path / "logs" / "time_analysis.xlsx").is_file()

    modelled = _run(PROCESS_MODEL, tmp_path / "logs", tmp_path / "model")
    assert modelled.returncode == 0, modelled.stderr

    book = pd.ExcelFile(tmp_path / "model" / "trace_model.xlsx")
    expected_sheets = ["engine_step", "decode_engine_step", "time_analysis"] if engine_steps else ["time_analysis"]
    assert book.sheet_names == expected_sheets
    sheet = pd.read_excel(book, sheet_name="time_analysis")
    # the request row is kept next to the row with the averages
    assert sheet["request p_node"].tolist() == [PREFILL_IP, "平均值"]
    request = sheet[sheet["request p_node"] == PREFILL_IP]
    average = sheet[sheet["request p_node"] == "平均值"]
    expected = {
        "tokenizer排队耗时(ms)": 20.0,
        "tokenizer耗时(ms)": 50.0,
        "waiting队列耗时(ms)": 5.0,
        "schedule耗时(ms)": 10.0,
        "pull kv耗时(ms)": 390.0,
        "pull kv排队耗时(ms)": 10.0,
    }
    for column, value in expected.items():
        assert request.iloc[0][column] == _ms(value), column
        assert average.iloc[0][column] == _ms(value), column
    averages = pd.read_excel(tmp_path / "model" / "trace_model_avg.xlsx")
    assert averages.set_index("来源").loc["time_analysis", "tokenizer耗时(ms)"] == _ms(50.0)

    if not engine_steps:
        # a workbook without any sheet cannot be opened, so none is written
        assert not (tmp_path / "logs" / "engine_step.xlsx").exists()
        return

    steps_path = tmp_path / "logs" / "engine_step.xlsx"
    steps = pd.ExcelFile(steps_path)
    assert steps.sheet_names == ["engine_step", "decode_engine_step", "decode_die_load"]
    for sheet_name in ("engine_step", "decode_engine_step"):
        step = pd.read_excel(steps, sheet_name=sheet_name)
        # exactly one step (the profile_stages record was ignored) whose key carries no line terminator
        assert step["engine_core_str"].tolist() == [STEP_KEY]
    # the records keep their line terminator: read the last cells as they are stored
    assert _raw_cell(steps_path, "engine_step", row=2, column=18) == STEP_KEY
    assert _raw_cell(steps_path, "decode_engine_step", row=2, column=24) == "5.0"
    decode_step = pd.read_excel(steps, sheet_name="decode_engine_step")
    # profile_mainmodel: / profile_mtpmodel: were joined to the decode step on the key
    assert decode_step.loc[0, "execute_main_model_cost_time"] == pytest.approx(86.0)
    assert decode_step.loc[0, "execute_mtp_model_cost_time"] == pytest.approx(5.0)

    for sheet_name, node, total_tokens in (
        ("engine_step", f"prefill_{PREFILL_IP}", 128),
        ("decode_engine_step", f"decode_{DECODE_IP}", 16),
    ):
        step = pd.read_excel(book, sheet_name=sheet_name)
        assert step["node"].tolist() == [node, "平均值"]
        assert step.loc[0, "total_tokens"] == total_tokens
        assert step.loc[0, "engine step总耗时(ms)"] == pytest.approx(100.0)
        assert step.loc[0, "模型执行耗时(ms)"] == pytest.approx(90.0)
        assert step.loc[0, "前处理耗时(ms)"] == _ms(5.0)
        assert step.loc[0, "后处理耗时(ms)"] == _ms(5.0)


def test_c6_process_model_cli_without_arguments_uses_the_script_directory(tmp_path):
    _require_xlsx_stack()
    import pandas as pd

    script = tmp_path / PROCESS_MODEL.name
    shutil.copy(PROCESS_MODEL, script)
    _write_workbook(tmp_path / "time_analysis.xlsx", pd, {"time_analysis": _time_analysis_frame(pd)})
    _write_workbook(tmp_path / "engine_step.xlsx", pd, {"engine_step": _engine_step_frame(pd)})

    result = _run(script)

    assert result.returncode == 0, result.stderr
    # both reports are written next to the script, like the original script did
    assert (tmp_path / "trace_model.xlsx").is_file()
    assert (tmp_path / "trace_model_avg.xlsx").is_file()
    sheet = pd.read_excel(tmp_path / "trace_model.xlsx", sheet_name="time_analysis")
    assert sheet.loc[0, "tokenizer耗时(ms)"] == _ms(50.0)


def _raw_cell(path, sheet_name, row, column):
    """One cell exactly as it is stored (pandas turns numeric text into numbers when it reads)."""
    import openpyxl

    return openpyxl.load_workbook(path)[sheet_name].cell(row=row, column=column).value


def _add_engine_step_records(files):
    """Engine step records of one request: ``profile:`` (prefill and decode), ``profile_mainmodel:`` and
    ``profile_mtpmodel:`` that share ``STEP_KEY`` (their last field), plus one ``profile_stages:`` record
    (#42 Mode 2) that must not reach any sheet."""
    prefill_step = (
        f"profile: prefill_{PREFILL_IP}|{T0 + 0.005}|{T0 + 0.105}|100.0|1|128|0|['chatcmpl-e2e-1a2b3c4d']|[128]|"
        f"{T0 + 0.010}|{T0 + 0.100}|90.0|0.1|1000|900|890|10|{STEP_KEY}"
    )
    decode_step = (
        f"profile: decode_{DECODE_IP}|{T0 + 0.905}|{T0 + 1.005}|100.0|1|16|0|[]|[]|"
        f"{T0 + 0.910}|{T0 + 1.000}|90.0|0.1|1000|890|880|10|{STEP_KEY}"
    )
    main_model = f"profile_mainmodel: decode_{DECODE_IP}|{T0 + 0.912}|{T0 + 0.998}|86.0|{STEP_KEY}"
    mtp_model = f"profile_mtpmodel: decode_{DECODE_IP}|{T0 + 0.999}|{T0 + 1.004}|5.0|{STEP_KEY}"
    stages = f"profile_stages: decode_{DECODE_IP}|{T0 + 0.910}|{T0 + 1.000}|sample|5.0|{STEP_KEY}"
    for path, offset, record in (
        (P_ENGINE_LOG, 0.3, prefill_step),
        (D_ENGINE_LOG, 1.1, decode_step),
        (D_ENGINE_LOG, 1.1, main_model),
        (D_ENGINE_LOG, 1.1, mtp_model),
        (D_ENGINE_LOG, 1.0, stages),
    ):
        _add(files, path, T0 + offset, record)


def _time_analysis_frame(pd, **overrides):
    """Minimal ``time_analysis`` sheet: Chinese label row + one record with all time columns filled."""
    columns = [
        ARRIVAL_P,
        RENDER_START,
        RENDER_END,
        ADD_WAITING_QUEUE,
        ENGINE_START_P,
        "try to schedule in waiting queue",
        "success add to seq groups",
        ENGINE_START_D,
        "Add need pulling sequence",
        "Start pull kv",
        "Finish pull kv",
    ]
    label_row = {"RequestID": "", "P_NODE": "", "D_NODE": "", **{column: column for column in columns}}
    record = {
        "RequestID": "chatcmpl-a",
        "P_NODE": PREFILL_IP,
        "D_NODE": DECODE_IP,
        ARRIVAL_P: T0,
        RENDER_START: T0 + 0.020,
        RENDER_END: T0 + 0.070,
        ADD_WAITING_QUEUE: T0 + 0.085,
        ENGINE_START_P: T0 + 0.080,
        "try to schedule in waiting queue": T0 + 0.100,
        "success add to seq groups": T0 + 0.110,
        ENGINE_START_D: T0 + 0.090,
        "Add need pulling sequence": T0 + 0.400,
        "Start pull kv": T0 + 0.410,
        "Finish pull kv": T0 + 0.800,
        **overrides,
    }
    return pd.DataFrame([label_row, record])


def _engine_step_frame(pd):
    return pd.DataFrame(
        [
            {
                "node": f"decode_{DECODE_IP}",
                "engine_step start": T0 + 0.005,
                "engine_step end": T0 + 0.105,
                "execute time(ms)": 100.0,
                "running_reqs_num_after_step": 1,
                "total_tokens": 128,
                "waiting_reqs_num_after_step": 0,
                "execute_model_start_time": T0 + 0.010,
                "execute_model_end_time": T0 + 0.100,
                "execute_model_cost_time(ms)": 90.0,
            }
        ]
    )


def _write_workbook(path, pd, sheets, empty_sheets=()):
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
        for name in empty_sheets:
            writer.book.create_sheet(name)


@pytest.mark.parametrize(
    "scenario",
    ["empty_sheet", "header_only_sheet", "missing_decode_sheet", "missing_column", "nan_only_column"],
)
def test_c6_process_model_handles_degraded_workbooks(tmp_path, scenario):
    _require_xlsx_stack()
    import pandas as pd

    time_sheets = {"time_analysis": _time_analysis_frame(pd)}
    if scenario == "empty_sheet":
        time_sheets = {}
    elif scenario == "header_only_sheet":
        time_sheets["time_analysis"] = time_sheets["time_analysis"].iloc[:1]
    elif scenario == "missing_column":
        time_sheets["time_analysis"] = time_sheets["time_analysis"].drop(columns=["Finish pull kv"])
    elif scenario == "nan_only_column":
        time_sheets["time_analysis"] = _time_analysis_frame(pd, **{"Start pull kv": None})
    step_sheets = {"engine_step": _engine_step_frame(pd)}
    if scenario != "missing_decode_sheet":
        step_sheets["decode_engine_step"] = _engine_step_frame(pd)
    empty_sheets = ("time_analysis",) if scenario == "empty_sheet" else ()
    _write_workbook(tmp_path / "time_analysis.xlsx", pd, time_sheets, empty_sheets=empty_sheets)
    _write_workbook(tmp_path / "engine_step.xlsx", pd, step_sheets)

    result = _run(PROCESS_MODEL, tmp_path, tmp_path / "out")

    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    output = result.stdout + result.stderr
    # a sheet without any cell is skipped (and reported); a header-only sheet still gets its averages row
    expected_sheets = ["engine_step"]
    if scenario != "missing_decode_sheet":
        expected_sheets.append("decode_engine_step")
    if scenario != "empty_sheet":
        expected_sheets.append("time_analysis")
    book = pd.ExcelFile(tmp_path / "out" / "trace_model.xlsx")
    assert book.sheet_names == expected_sheets
    if scenario == "empty_sheet":
        assert "time_analysis" in output
        return
    sheet = pd.read_excel(book, sheet_name="time_analysis")
    if scenario == "header_only_sheet":
        assert sheet["request p_node"].tolist() == ["平均值"]
        assert "no data rows" in output
        return
    assert sheet["request p_node"].tolist() == [PREFILL_IP, "平均值"]
    assert sheet.loc[0, "tokenizer排队耗时(ms)"] == _ms(20.0)
    assert sheet.loc[0, "tokenizer耗时(ms)"] == _ms(50.0)
    if scenario == "missing_column":
        assert pd.isna(sheet.loc[0, "pull kv耗时(ms)"])
        assert "Finish pull kv" in output
    elif scenario == "nan_only_column":
        assert pd.isna(sheet.loc[0, "pull kv耗时(ms)"])
        assert pd.isna(sheet.iloc[-1]["pull kv耗时(ms)"])
    elif scenario == "missing_decode_sheet":
        assert "decode_engine_step" in output


# ---------------------------------------------------------------------------------------------
# C7 - review: per-side attempt splitting with cross-node clocks, ids and sheets
# ---------------------------------------------------------------------------------------------


def test_c7_cross_node_clock_offset_keeps_one_complete_row(tmp_path, parse_logs):
    """#42 mode 2 writes per-node monotonic ``Timestamp:`` values: with a 4000 s offset between
    the two nodes the request is still one complete row (the sides are paired through the
    asctime prefixes; it used to be torn into prefill_only + decode_only)."""
    files = {}
    _request(
        files,
        "chatcmpl-clock",
        T0,
        prefill_id="chatcmpl-clock-1a2b3c4d",
        decode_id="chatcmpl-clock-9f8e7d6c",
        decode_clock_offset=4000.0,
    )
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-clock")

    assert len(rows) == 1
    assert rows[0]["STATUS"] == "complete"
    assert rows[0]["P_NODE"] == PREFILL_IP
    assert rows[0]["D_NODE"] == DECODE_IP
    assert rows[0]["Start pull kv"] == pytest.approx(T0 + 4000.0 + 0.410)  # the decode side's own clock


def test_c7_long_prefill_over_one_minute_stays_one_complete_row(tmp_path, parse_logs):
    """A prefill that runs longer than the other-side arrival window is one complete row.

    It used to be split as soon as the decode arrival was stamped more than 60 s after the
    prefill arrival (single-machine clocks were compared against the window as well)."""
    files = {}
    long_seconds = 300.0
    p_records = [
        (ARRIVAL_P, 0.000),
        (RENDER_START, 0.020),
        (RENDER_END, 0.070),
        (ENGINE_START_P, 0.080),
        (ADD_WAITING_QUEUE, 0.085),
        ("try to schedule in waiting queue", 0.100),
        ("success add to seq groups", 0.110),
        ("Prefill start execute_model", 0.120),
        ("Prefill start execute main model", 0.125),
        ("Prefill done execute main model", long_seconds + 0.125),
        ("Prefill done execute_model", long_seconds + 0.310),
        ("Start to send output in prefill stage", long_seconds + 0.320),
        (PREFILL_DONE, long_seconds + 0.350),
        ("Prefill free kv blocks", long_seconds + 0.900),
    ]
    d_records = [
        (ARRIVAL_D, long_seconds + 0.005),
        (ENGINE_START_D, long_seconds + 0.090),
        ("Add need pulling sequence", long_seconds + 0.400),
        ("Start pull kv", long_seconds + 0.410),
        ("Finish pull kv", long_seconds + 0.800),
        ("Start to send output", long_seconds + 0.820),
        (DECODE_DONE, long_seconds + 1.100),
    ]
    for path, role, ip, records in (
        ("prefill/log_pid_102_tid_1.log", "prefill", PREFILL_IP, p_records),
        ("decode/log_pid_202_tid_1.log", "decode", DECODE_IP, d_records),
    ):
        for action, offset in records:
            timestamp = T0 + offset
            _add(
                files,
                path,
                timestamp,
                f"<<<Action: {action}; Timestamp:{timestamp}; RequestID:chatcmpl-long; Role:{role}_{ip}",
            )
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-long")

    assert len(rows) == 1
    assert rows[0]["STATUS"] == "complete"
    assert rows[0]["Prefill done execute main model"] == pytest.approx(T0 + long_seconds + 0.125)
    assert rows[0][DECODE_DONE] == pytest.approx(T0 + long_seconds + 1.100)


def test_c7_quick_failover_retry_is_two_rows_with_their_own_nodes(tmp_path, parse_logs):
    """表一 #3 retry: a request interrupted without any final record and retried 0.5 s later on
    another prefill/decode node pair is two attempts (it used to be merged into one row that
    kept the first attempt's nodes and polluted the tokenizer queue time to 520 ms)."""
    files = {}
    p_interrupted = (
        ARRIVAL_P,
        RENDER_START,
        RENDER_END,
        ENGINE_START_P,
        ADD_WAITING_QUEUE,
        "try to schedule in waiting queue",
        "Prefill start execute_model",
        "Prefill start execute main model",
    )
    d_interrupted = (ARRIVAL_D, ENGINE_START_D, "Add need pulling sequence", "Start pull kv")
    # first attempt on P1/D1: interrupted before any final record
    _request(
        files,
        "chatcmpl-failover",
        T0,
        groups=("p_api", "p_engine"),
        actions=p_interrupted,
        prefill_id="chatcmpl-failover-11111111",
        prefill_ip="10.0.1.1",
    )
    _request(
        files,
        "chatcmpl-failover",
        T0,
        groups=("d_api", "d_engine"),
        actions=d_interrupted,
        decode_id="chatcmpl-failover-aaaa0000",
        decode_ip="10.0.2.1",
    )
    # retry 0.5 s later on P2/D2 (less than the 1.0 s repeated-hook dedupe of the old parser)
    _request(
        files,
        "chatcmpl-failover",
        T0 + 0.5,
        prefill_id="chatcmpl-failover-22222222",
        decode_id="chatcmpl-failover-bbbb1111",
        prefill_ip="10.0.1.2",
        decode_ip="10.0.2.2",
    )
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-failover")

    assert len(rows) == 2
    assert [(row["P_NODE"], row["D_NODE"]) for row in rows] == [("10.0.1.1", "10.0.2.1"), ("10.0.1.2", "10.0.2.2")]
    for row in rows:
        assert row["STATUS"] == "complete"
        # the queue delay of the retry is measured from its own arrival (20 ms, not 520 ms)
        assert row[RENDER_START] - row[ARRIVAL_P] == pytest.approx(0.020)
        assert row["Prefill start execute_model"] - row[ARRIVAL_P] == pytest.approx(0.120)


def test_c7_late_prefill_free_kv_returns_to_its_own_attempt(tmp_path, parse_logs):
    """A late ``Prefill free kv blocks`` record of a finished attempt is routed back to the
    attempt its engine id was issued for (it used to be appended to the running retry, marking
    it finished and stealing the retry's own free-kv timestamp)."""
    files = {}
    every_action = {action for group in LOG_GROUPS.values() for action, _ in group[3]}
    _request(
        files,
        "chatcmpl-late",
        T0,
        prefill_id="chatcmpl-late-11111111",
        decode_id="chatcmpl-late-aaaa0000",
        actions=every_action - {"Prefill free kv blocks"},
    )
    _request(
        files,
        "chatcmpl-late",
        T0 + 5.0,
        prefill_id="chatcmpl-late-22222222",
        decode_id="chatcmpl-late-bbbb1111",
    )
    # the free-kv record of the FIRST attempt arrives after the retry already started
    _add(
        files,
        P_ENGINE_LOG,
        T0 + 5.5,
        f"<<<Action: Prefill free kv blocks; Timestamp:{T0 + 5.5}; RequestID:chatcmpl-late-11111111; "
        f"Role:prefill_{PREFILL_IP}",
    )
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-late")

    assert len(rows) == 2
    assert rows[0]["Prefill free kv blocks"] == pytest.approx(T0 + 5.5)  # its own late record
    assert rows[1]["Prefill free kv blocks"] == pytest.approx(T0 + 5.0 + 0.900)  # not stolen by attempt 1
    for row in rows:
        assert row["STATUS"] == "complete"


def test_c7_stream_false_decode_retry_is_two_rows(tmp_path, parse_logs):
    """A non-streaming decode request leaves no final record on the decode side and this
    attempt was interrupted before its prefill response: a retry with the same id 0.5 s later
    is still a new attempt (the old parser kept merging them: no final record anywhere and the
    sub-second repeat fell under the 1.0 s hook dedupe)."""
    files = {}
    interrupted = {
        ARRIVAL_P,
        RENDER_START,
        RENDER_END,
        ENGINE_START_P,
        ADD_WAITING_QUEUE,
        "try to schedule in waiting queue",
        "Prefill start execute_model",
        "Prefill start execute main model",
        "Prefill done execute main model",
        ARRIVAL_D,
        ENGINE_START_D,
        "Add need pulling sequence",
        "Start pull kv",
        "Finish pull kv",
    }
    _request(files, "chatcmpl-sf", T0, actions=interrupted)
    _request(files, "chatcmpl-sf", T0 + 0.5)
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-sf")

    assert len(rows) == 2
    assert [row["STATUS"] for row in rows] == ["complete", "complete"]
    assert rows[0][ARRIVAL_P] == pytest.approx(T0)
    assert rows[1][ARRIVAL_P] == pytest.approx(T0 + 0.5)
    assert rows[0][DECODE_DONE] == "-"  # interrupted / non-streaming first attempt
    assert rows[1][DECODE_DONE] == pytest.approx(T0 + 0.5 + 1.100)


def test_c7_child_row_prefers_its_own_engine_node(tmp_path, parse_logs):
    """A sub-request (multi-prompt child) reports the node its own engine records came from;
    the API-level records of the parent only fill the roles without a sub-request record."""
    files = {}
    _request(files, "chatcmpl-mp", T0, groups=API_GROUPS)
    for index, ip in enumerate(("10.0.3.1", "10.0.3.2")):
        _request(
            files,
            f"chatcmpl-mp_{index}",
            T0,
            groups=ENGINE_GROUPS,
            prefill_ip=ip,
            decode_ip=ip,
        )
    _write_logs(tmp_path, files)

    rows = _records(parse_logs, tmp_path).rows

    assert sorted(row["RequestID"] for row in rows) == ["chatcmpl-mp_0", "chatcmpl-mp_1"]
    by_id = {row["RequestID"]: row for row in rows}
    assert by_id["chatcmpl-mp_0"]["P_NODE"] == "10.0.3.1"
    assert by_id["chatcmpl-mp_1"]["P_NODE"] == "10.0.3.2"
    for row in rows:
        assert row["STATUS"] == "complete"
        # the API-level records of the parent are inherited
        assert row[ARRIVAL_P] == pytest.approx(T0)
        assert row[RENDER_START] == pytest.approx(T0 + 0.020)


def test_c7_decode_step_without_engine_core_digits_keeps_its_row(tmp_path, parse_logs):
    """A decode step whose ``engine_core_str`` is empty or carries no digit degrades to an
    ``unknown`` prefix and zero timings: the die-load sheet used to die in ``pd.concat``."""
    _require_xlsx_stack()
    import pandas as pd

    files = {}
    _request(files, "chatcmpl-nodigit", T0)
    fields = [
        T0 + 0.005,
        T0 + 0.105,
        100.0,
        1,
        128,
        0,
        "[]",
        "[]",
        T0 + 0.010,
        T0 + 0.100,
        90.0,
        0.1,
        1000,
        900,
        890,
        10,
    ]
    for core_str in ("no-digit-key", ""):
        record = f"profile: decode_{DECODE_IP}|" + "|".join(str(field) for field in fields + [core_str])
        _add(files, D_ENGINE_LOG, T0 + 0.3, record)
    _write_logs(tmp_path, files)

    result = _run(PARSE_LOGS, tmp_path)

    assert result.returncode == 0, result.stderr
    assert "Error" not in result.stdout, result.stdout
    steps = pd.ExcelFile(tmp_path / "engine_step.xlsx")
    assert "decode_die_load" in steps.sheet_names
    decode_step = pd.read_excel(steps, sheet_name="decode_engine_step")
    assert decode_step["execute_mtp_model_cost_time"].tolist() == [0.0, 0.0]
    die_load = pd.read_excel(steps, sheet_name="decode_die_load")
    assert len(die_load) == 2  # both records kept, under one "unknown" prefix group


def test_c7_unwritable_report_makes_the_cli_fail(tmp_path, parse_logs, monkeypatch):
    """A report that cannot be written makes ``parse_trace_logs`` return False (the CLI exits 1);
    it used to print the traceback and still report success."""
    _require_xlsx_stack()
    files = {}
    _request(files, "chatcmpl-broken", T0)
    _write_logs(tmp_path, files)

    def broken_final_df(pd, rows):
        raise RuntimeError("no report today")

    monkeypatch.setattr(parse_logs, "_get_final_df", broken_final_df)

    assert parse_logs.parse_trace_logs(str(tmp_path)) is False


# --------------------------------------------------------------------------
# review round 2: attempt pairing, the legacy split bucket and side ordering
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gap", [0.5, 1.0, 5.0], ids=["0.5s", "1.0s", "5.0s"])
def test_c8_retry_after_aborted_prefill_pairs_with_the_retry(tmp_path, parse_logs, gap):
    """P1 is interrupted without any final record and the id is retried ``gap`` seconds later:
    the decode of the retry belongs to the retry (the first-match pairing used to hand it to
    the aborted attempt and leave the retry prefill_only)."""
    files = {}
    p_interrupted = (
        ARRIVAL_P,
        RENDER_START,
        RENDER_END,
        ENGINE_START_P,
        ADD_WAITING_QUEUE,
    )
    _request(files, "chatcmpl-retry", T0, groups=("p_api", "p_engine"), actions=p_interrupted)
    _request(files, "chatcmpl-retry", T0 + gap)
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-retry")

    assert len(rows) == 2
    assert rows[0]["STATUS"] == "prefill_only"  # the aborted attempt keeps no decode
    assert rows[1]["STATUS"] == "complete"
    assert rows[0][ADD_WAITING_QUEUE] == pytest.approx(T0 + 0.085)
    assert rows[1][ARRIVAL_P] == pytest.approx(T0 + gap)
    assert rows[1]["Prefill start execute_model"] == pytest.approx(T0 + gap + 0.120)
    assert rows[1][DECODE_DONE] == pytest.approx(T0 + gap + 1.100)


def test_c8_retry_pairing_survives_a_shared_wall_clock(tmp_path, parse_logs):
    """P1 aborts early and the retry (and its decode arrival) are stamped within the same
    wall-clock millisecond: the decode must still join the retry, not the aborted attempt
    that happens to end exactly at the arrival's wall clock."""
    files = {}
    # attempt 1: interrupted right after the waiting queue, everything inside one millisecond
    for action, offset in (
        (ARRIVAL_P, 0.0),
        (RENDER_START, 0.0),
        (RENDER_END, 0.0),
        (ENGINE_START_P, 0.0),
        (ADD_WAITING_QUEUE, 0.0),
    ):
        _add(
            files,
            "prefill/log_pid_101_tid_1.log",
            T0 + offset,
            f"<<<Action: {action}; Timestamp:{T0 + offset}; RequestID:chatcmpl-same; Role:prefill_{PREFILL_IP}",
        )
    # the retry arrives in the same millisecond and really advances 0.4 s later
    _add(
        files,
        "prefill/log_pid_101_tid_1.log",
        T0 + 0.0001,
        f"<<<Action: {ARRIVAL_P}; Timestamp:{T0 + 0.0001}; RequestID:chatcmpl-same; Role:prefill_{PREFILL_IP}",
    )
    _add(
        files,
        "prefill/log_pid_102_tid_1.log",
        T0 + 0.0001,
        f"<<<Action: {ENGINE_START_P}; Timestamp:{T0 + 0.0001}; RequestID:chatcmpl-same; Role:prefill_{PREFILL_IP}",
    )
    for action, offset in (
        ("Prefill start execute_model", 0.4),
        ("Prefill done execute_model", 0.4),
        (PREFILL_DONE, 0.4),
    ):
        _add(
            files,
            "prefill/log_pid_102_tid_1.log",
            T0 + offset,
            f"<<<Action: {action}; Timestamp:{T0 + offset}; RequestID:chatcmpl-same; Role:prefill_{PREFILL_IP}",
        )
    # the decode of the retry arrives in that same millisecond as well
    _request(files, "chatcmpl-same", T0, groups=("d_api", "d_engine"), decode_arrival_offset=0.0002)
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-same")

    assert len(rows) == 2
    assert rows[0]["STATUS"] == "prefill_only"
    assert rows[1]["STATUS"] == "complete"  # the retry, not the aborted attempt
    assert rows[1]["Prefill start execute_model"] == pytest.approx(T0 + 0.4)
    assert rows[1][DECODE_DONE] == pytest.approx(T0 + 1.100)


def test_c8_engine_only_decode_attempt_pairs_by_wall_clock(tmp_path, parse_logs):
    """A decode attempt made of engine / worker records only has no arrival record, but its
    first record's asctime is a valid wall anchor: it pairs with the prefill attempt that was
    really running then (the missing arrival used to disable wall pairing for the whole
    family and the positional zip glued the decode to the interrupted first attempt)."""
    files = {}
    _request(files, "chatcmpl-engineonly", T0, groups=("p_api", "p_engine"))
    _request(files, "chatcmpl-engineonly", T0 + 119.5, groups=("p_api", "p_engine"))
    _request(files, "chatcmpl-engineonly", T0 + 120.0, groups=("d_engine",))
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-engineonly")

    assert len(rows) == 2
    assert rows[0]["STATUS"] == "prefill_only"
    assert rows[1]["STATUS"] == "complete"  # the engine-only decode joins the nearby retry
    assert rows[1]["Start pull kv"] == pytest.approx(T0 + 120.0 + 0.410)


def test_c8_mode2_complete_rows_sort_by_wall_clock(tmp_path, parse_logs):
    """#42 mode 2 writes per-node monotonic ``Timestamp:`` values: a complete (merged) row
    sorts by its wall clock like the one-sided rows, not by the monotonic value of its
    first event (it used to sort ~100 s before every epoch-keyed row)."""
    files = {}
    # request m2a: complete, but every ``Timestamp:`` is a small per-node monotonic value
    for path, role, ip, records, clock in (
        ("prefill/log_pid_101_tid_1.log", "prefill", PREFILL_IP, P_API_RECORDS, 100.0),
        ("prefill/log_pid_102_tid_1.log", "prefill", PREFILL_IP, P_ENGINE_RECORDS, 100.0),
        ("decode/log_pid_201_tid_1.log", "decode", DECODE_IP, D_API_RECORDS, 5000.0),
        ("decode/log_pid_202_tid_1.log", "decode", DECODE_IP, D_ENGINE_RECORDS, 5000.0),
    ):
        for action, offset in records:
            _add(
                files,
                path,
                T0 + 60.0 + offset,
                f"<<<Action: {action}; Timestamp:{clock + offset}; RequestID:chatcmpl-m2a; Role:{role}_{ip}",
            )
    # request m2b: prefill_only a minute earlier, plain epoch timestamps
    _request(files, "chatcmpl-m2b", T0, groups=("p_api", "p_engine"))
    _write_logs(tmp_path, files)

    records = _records(parse_logs, tmp_path)

    assert [row["RequestID"] for row in records.rows] == ["chatcmpl-m2b", "chatcmpl-m2a"]
    by_id = {row["RequestID"]: row for row in records.rows}
    assert by_id["chatcmpl-m2b"]["STATUS"] == "prefill_only"
    assert by_id["chatcmpl-m2a"]["STATUS"] == "complete"


def test_c8_unknown_role_api_retry_splits_instances(tmp_path, parse_logs):
    """Role ``unknown`` (ROLE unset / legacy single-node logs) splits on its API retries too:
    the legacy bucket used to compare the plain request id against stored ``(ip, id)`` tuples,
    so a sub-second retry never started a new instance."""
    files = {}
    for start in (T0, T0 + 0.5):
        for action, offset in (
            (ARRIVAL_P, 0.0),
            (ENGINE_START_P, 0.08),
            (ADD_WAITING_QUEUE, 0.085),
        ):
            _add(
                files,
                "unknown/log_pid_301_tid_1.log",
                start + offset,
                f"<<<Action: {action}; Timestamp:{start + offset}; RequestID:chatcmpl-u; Role:unknown_10.0.0.1",
            )
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-u")

    assert len(rows) == 2  # used to be one merged row
    assert rows[0][ARRIVAL_P] == pytest.approx(T0)
    assert rows[1][ARRIVAL_P] == pytest.approx(T0 + 0.5)
    assert rows[1][ENGINE_START_P] == pytest.approx(T0 + 0.5 + 0.08)


def test_c8_same_millisecond_records_of_one_node_keep_clock_order(tmp_path, parse_logs):
    """The api and the engine file of one node can stamp the same millisecond: the records
    must then follow the node's own clock, not the file-name order (the engine start of a
    retry used to be glued to the previous attempt and the retry was left api_only)."""
    files = {}
    api_log = "prefill/b_api.log"
    engine_log = "prefill/a_engine.log"  # sorts before the api file of the same node
    for path, moment, action, stamp in (
        (api_log, T0, ARRIVAL_P, T0),
        (engine_log, T0 + 0.08, ENGINE_START_P, T0 + 0.08),
        (engine_log, T0 + 0.085, ADD_WAITING_QUEUE, T0 + 0.085),
        # attempt 2: the arrival and the engine start share the wall-clock millisecond; the
        # node's own clock stamps the engine start 1 ms after the arrival
        (api_log, T0 + 0.5, ARRIVAL_P, T0 + 0.5),
        (engine_log, T0 + 0.5, ENGINE_START_P, T0 + 0.501),
        (engine_log, T0 + 0.5, ADD_WAITING_QUEUE, T0 + 0.502),
    ):
        _add(
            files,
            path,
            moment,
            f"<<<Action: {action}; Timestamp:{stamp}; RequestID:chatcmpl-ms; Role:prefill_{PREFILL_IP}",
        )
    _write_logs(tmp_path, files)

    rows = _rows(_records(parse_logs, tmp_path), "chatcmpl-ms")

    assert len(rows) == 2
    assert [row["STATUS"] for row in rows] == ["prefill_only", "prefill_only"]  # no api_only row
    assert rows[1][ARRIVAL_P] == pytest.approx(T0 + 0.5)
    assert rows[1][ENGINE_START_P] == pytest.approx(T0 + 0.501)
