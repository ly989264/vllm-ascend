# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# NOTE: This optional report parser writes .xlsx files through pandas/openpyxl.
# Install those packages in the log-analysis environment before running it.

import calendar
import os
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from typing import NamedTuple

import regex as re

STATUS_LABEL = "请求状态"
STATUS_ORDER = ("complete", "prefill_only", "decode_only", "api_only", "unknown")

# One trace record: "<asctime> - <<<Action: <action>; Timestamp:<seconds>; RequestID:<id>; Role:<role>_<ip>"
_ACTION_LINE_RE = re.compile(r"<<<Action: (.*?); Timestamp:([\d.]+); RequestID:([^;]+)(?:; Role:(\S+))?")
# The asctime prefix every logging setup writes before the record (``%(asctime)s``), e.g.
# ``2026-12-23 10:00:00,123 - ...``. The ``Timestamp:`` field may hold per-node monotonic values
# (mode 2 of #42), while this prefix is the node's wall clock and can align the two nodes.
_WALL_CLOCK_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}):(\d{2}):(\d{2})(?:[.,](\d{1,6}))?")

# vLLM V1 rewrites the id an engine received into "<external>-<8 hex>" (InputProcessor.assign_request_id).
_INTERNAL_SUFFIX_RE = re.compile(r"^(?P<base>.+)-[0-9a-fA-F]{8}$")
# Child requests of one API request: multi-prompt "<base>_<i>" and parallel sampling (n > 1) "<i>_<base>".
_CHILD_SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<index>\d+)$")
_CHILD_PREFIX_RE = re.compile(r"^(?P<index>\d+)_(?P<base>.+)$")

# Records the API server writes with the id the client knows. Only these ids prove that an engine id
# "<id>-<8 hex>" or "<id>_<i>" / "<i>_<id>" was derived from a real API request.
_API_LEVEL_ID_ACTIONS = frozenset(
    {
        "PD api server get request",
        "Enter decode to generate",
        "Get prefill engine request and start pickle",
        "Finish process request in prefill engine",
    }
)
# Everything the API server writes (the token records carry the API-level id as well).
_API_ACTIONS = _API_LEVEL_ID_ACTIONS | frozenset(
    {
        "First decode output token",
        "Second decode output token",
        "Third decode output token",
        "Finish decode pickle and start response",
    }
)
_API_ARRIVAL_ACTIONS = frozenset({"PD api server get request", "Enter decode to generate"})
# Records the engine writes exactly once per request attempt.
_ENGINE_START_ACTIONS = frozenset(
    {"Start process request in prefill engine", "Prefill add waiting queue", "Start to dispatch decode request"}
)
# Records that end a request on the node that writes them.
_FINAL_ACTIONS = frozenset(
    {"Finish prefill pickle and start response", "Finish decode pickle and start response", "Prefill free kv blocks"}
)
_STAGE_START_ACTIONS = frozenset(
    {
        "Prefill start execute_model",
        "Prefill start execute main model",
        "Prefill start execute mtp model",
        "Start pull kv",
        "Start to send output",
        "Start to send output in prefill stage",
    }
)

# The decode node receives the request while the prefill node is still working on it: a decode
# attempt whose arrival (asctime prefix!) falls into the prefill attempt's wall-clock window plus
# this slack belongs to it. The per-node ``Timestamp:`` values cannot be compared across nodes.
_OTHER_SIDE_ARRIVAL_WINDOW_S = 60.0
# A start record this close to the current request instance is a repeated hook, not a new attempt.
_MIN_INSTANCE_GAP_S = 1.0
# Without any start record, a stage that begins this long after the side finished is a new attempt.
_REUSE_GAP_S = 60.0

# Evidence that a side finished its part of the request, used by the worker-log reuse rule only.
_SIDE_DONE_ACTIONS = _FINAL_ACTIONS | frozenset(
    {
        "Prefill done execute_model",
        "Prefill done execute main model",
        "Prefill done execute mtp model",
        "Finish pull kv",
    }
)

# A "profile:" record is "<role>_<ip>" plus 17 '|'-separated fields; the last one is the engine step key.
_ENGINE_STEP_FIELD_NUM = 18

# Map role-sensitive actions to the field name used in time_analysis.xlsx.
# Actions not listed here keep their original names for every role.
_ACTION_ROLE_MAP: dict[str, dict[str, str]] = {
    "Add need pulling sequence": {
        "prefill": "prefill_Add need pulling sequence",
        "decode": "Add need pulling sequence",
    },
}


class ActionEvent(NamedTuple):
    timestamp: float
    request_id: str  # the id the record is aggregated under (engine suffix stripped for known ids)
    action: str
    role: str
    ip: str
    raw_request_id: str = ""  # the id exactly as logged; engine records carry the "-<8 hex>" suffix
    wall_ts: float | None = None  # epoch of the asctime prefix; None when the line has none


def _wall_clock(line):
    """Epoch of the line's asctime prefix, or None when the line does not carry one.

    The nodes of a disaggregated request write their own clocks into ``Timestamp:`` (mode 2 of
    #42 writes ``time.monotonic()`` values whose origins differ by hours), while the asctime
    prefix comes from the wall clock of each node's logging setup and aligns the two sides.
    """
    match = _WALL_CLOCK_RE.match(line.lstrip())
    if match is None:
        return None
    fraction = (match.group(5) or "").ljust(6, "0")
    try:
        moment = datetime.strptime(
            f"{match.group(1)} {match.group(2)}:{match.group(3)}:{match.group(4)}.{fraction}", "%Y-%m-%d %H:%M:%S.%f"
        )
    except ValueError:
        return None
    return calendar.timegm(moment.timetuple()) + moment.microsecond / 1_000_000


class TraceRecords(NamedTuple):
    """Everything the report is built from; no pandas is needed to collect it."""

    rows: list  # one dict per request instance (attempt) and engine id, keys = time_analysis columns
    engine_step_lines: list
    decode_engine_step_lines: list
    malformed_lines: list  # (log file, line number, reason) of every record that could not be parsed


def _split_role(role_str):
    """Split the "Role:<role>_<ip>" value into (role, ip).

    Old logs carry "unknown_role_10.0.0.1", so only the last "_" separates the ip. A value without "_"
    degrades to (value, "-") and a missing Role field to ("", "-").
    """
    if role_str and "_" in role_str:
        role, ip = role_str.rsplit("_", 1)
        return role, ip or "-"
    return role_str or "", "-"


def _map_action(action, role):
    """Role-sensitive action name; None when the record is not reported for that role."""
    role_action_map = _ACTION_ROLE_MAP.get(action)
    if role_action_map is None:
        return action
    return role_action_map.get(role)


def _child_base(request_id, api_level_ids):
    """The API-level id a child request (``<base>_<i>`` or ``<i>_<base>``) belongs to, else None."""
    for pattern in (_CHILD_SUFFIX_RE, _CHILD_PREFIX_RE):
        match = pattern.fullmatch(request_id)
        if match and match.group("base") in api_level_ids:
            return match.group("base")
    return None


def _child_index(request_id, base_id):
    for pattern in (_CHILD_SUFFIX_RE, _CHILD_PREFIX_RE):
        match = pattern.fullmatch(request_id)
        if match and match.group("base") == base_id:
            return int(match.group("index"))
    return -1


def _is_known_id(request_id, api_level_ids):
    return request_id in api_level_ids or _child_base(request_id, api_level_ids) is not None


def _normalize_request_id(request_id, api_level_ids):
    """Return the id this record has to be aggregated under.

    vLLM V1 appends "-<8 hex>" to the id an engine receives. The suffix is only removed when the text
    in front of it is an id this log set really contains (an API-level id or a child of one), so user
    ids such as "chatcmpl-job-00000001" and "chatcmpl-job-00000002" are never merged.
    """
    if request_id in api_level_ids:
        return request_id
    match = _INTERNAL_SUFFIX_RE.fullmatch(request_id)
    if match and _is_known_id(match.group("base"), api_level_ids):
        return match.group("base")
    return request_id


def _family_base(request_id, api_level_ids):
    """The API-level id whose request instance the record belongs to."""
    child_base = _child_base(request_id, api_level_ids)
    return request_id if child_base is None else child_base


def _iter_log_files(root_dir):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames.sort()
        for filename in sorted(filenames):
            if filename.endswith(".log"):
                yield os.path.join(dirpath, filename)


def _collect_engine_core_timing(root_dir):
    """
    First pass: scan ALL .log files under root_dir and merge profile_mainmodel /
    profile_mtpmodel timing into engine_core_info keyed by engine_core_str.

    Decode `profile:` lines and scheduler main/mtp lines are often in different
    processes and therefore different log files; a single linear pass would
    see `profile:` before worker lines and leave main/mtp timing as 0.
    """
    engine_core_info = {}
    for log_file_path in _iter_log_files(root_dir):
        try:
            with open(log_file_path, encoding="latin1") as file:
                for line in file:
                    try:
                        if "profile_mainmodel:" in line:
                            _get_main_model_info(engine_core_info, line)
                        elif "profile_mtpmodel:" in line:
                            _get_mtp_model_info(engine_core_info, line)
                    except Exception:
                        # The main scan reports the malformed line with its number.
                        continue
        except Exception as e:
            print(f"Error reading {log_file_path} in timing pre-scan: {str(e)}")
            print(traceback.print_exc())
    return engine_core_info


def _handle_trace_line(line, events, engine_step_lines, decode_engine_step_lines, engine_core_info):
    """Classify one log line; raises ValueError for a record that cannot be used."""
    # Stage records of the on-demand tracing mode (#42 Mode 2) are not part of the report.
    if "profile_stages:" in line:
        return
    # main model info
    if "profile_mainmodel:" in line:
        _get_main_model_info(engine_core_info, line)
        return
    # mtp model info
    if "profile_mtpmodel:" in line:
        _get_mtp_model_info(engine_core_info, line)
        return
    # for engine step
    if "profile: " in line:
        st_idx = line.find("profile: ") + len("profile: ")
        line = line[st_idx:]
        if len(line.rstrip().split("|")) < _ENGINE_STEP_FIELD_NUM:
            raise ValueError(f"engine step record has fewer than {_ENGINE_STEP_FIELD_NUM} '|' separated fields")
        # if "prefill" in line:
        if "[]" not in line:
            engine_step_lines.append(line)
        else:
            _set_decode_info(decode_engine_step_lines, engine_core_info, line)
        return
    # for time analysis
    if "<<<Action" in line:
        wall_ts = _wall_clock(line)
        st_idx = line.find("<<<Action")
        match = _ACTION_LINE_RE.match(line[st_idx:].strip())  # skip prefix if any
        if match is None:
            raise ValueError("action record does not match <<<Action: <action>; Timestamp:<seconds>; RequestID:<id>")
        action, timestamp, request_id, role_str = match.groups()
        action, timestamp, request_id = action.strip(), float(timestamp), request_id.strip()
        role, ip = _split_role(role_str)
        action = _map_action(action, role)
        if action is not None:
            events.append(ActionEvent(timestamp, request_id, action, role, ip, request_id, wall_ts))


def _report_malformed_lines(issues):
    if not issues:
        return
    log_file_path = issues[0][0]
    described = ", ".join(f"line {line_no} ({reason})" for _, line_no, reason in issues[:5])
    more = f", ... and {len(issues) - 5} more" if len(issues) > 5 else ""
    print(f"Warning: {log_file_path}: {len(issues)} malformed line(s) skipped: {described}{more}")


def _scan_trace_lines(root_dir, engine_core_info):
    """Second pass: collect the Action events and the engine step records of every .log file.

    A record that cannot be parsed is counted and skipped; the other lines of the file are kept.
    """
    events = []
    engine_step_lines = []
    decode_engine_step_lines = []
    malformed_lines = []
    for log_file_path in _iter_log_files(root_dir):
        print(f"Processing log file: {log_file_path}")
        reported = len(malformed_lines)
        try:
            with open(log_file_path, encoding="latin1") as file:
                for line_no, line in enumerate(file, 1):
                    try:
                        _handle_trace_line(line, events, engine_step_lines, decode_engine_step_lines, engine_core_info)
                    except Exception as e:
                        malformed_lines.append((log_file_path, line_no, str(e)))
        except Exception as e:
            print(f"Error reading {log_file_path}: {str(e)}")
            print(traceback.print_exc())
        _report_malformed_lines(malformed_lines[reported:])
    return events, engine_step_lines, decode_engine_step_lines, malformed_lines


class _RequestInstance:
    """All records of one attempt (one client request) of a request id."""

    def __init__(self, base_id):
        self.base_id = base_id
        self.events = []
        self.arrivals = set()  # arrival key of the arrival records seen so far on this side
        self.arrival_ids = set()  # arrival record ids without the node, for the legacy single-bucket split
        self.engine_starts = set()  # (ip, raw id) of the engine start records seen so far
        self.engine_ids = {}  # aggregated id -> raw id of the engine-side records of this attempt
        self.ips = set()  # node ips that wrote the records of this attempt ("-" excluded)
        self.wall_first = None
        self.wall_last = None
        self.arrival_wall = None

    def add(self, event):
        self.events.append(event)
        if event.action in _API_ARRIVAL_ACTIONS:
            self.arrivals.add((event.ip, event.request_id))
            self.arrival_ids.add(event.request_id)
        elif event.action in _ENGINE_START_ACTIONS:
            self.engine_starts.add((event.ip, event.raw_request_id, event.action))
        if event.action not in _API_ACTIONS:
            self.engine_ids.setdefault(event.request_id, event.raw_request_id)
        if event.ip != "-":
            self.ips.add(event.ip)
        if event.wall_ts is not None:
            self.wall_first = event.wall_ts if self.wall_first is None else min(self.wall_first, event.wall_ts)
            self.wall_last = event.wall_ts if self.wall_last is None else max(self.wall_last, event.wall_ts)
            if event.action in _API_ARRIVAL_ACTIONS and self.arrival_wall is None:
                self.arrival_wall = event.wall_ts


def _has_engine_progress(instance):
    """Whether any record of the instance went beyond the API level on this side."""
    return any(event.action not in _API_ACTIONS for event in instance.events)


class _SideSplitter:
    """Splits the records one role (one node type) wrote into the attempts of a request id.

    All records of a side share one clock, so instance boundaries are decided per side: a retry
    that lands on another node of the same role, or on the same node after the engine re-issued
    the request id with a new suffix, or after the side already made progress, starts a new
    attempt. ``cross_node=False`` keeps the legacy behaviour for logs whose role is neither
    prefill nor decode (both nodes then share the bucket and their ips must not split them).
    """

    def __init__(self, base_id, cross_node):
        self.base_id = base_id
        self.cross_node = cross_node
        self.instances = []
        self.engine_index = {}  # (ip, raw engine id) -> the instance they were issued for

    def split(self, events):
        for event in self._side_order(events):
            if self._route_back(event):
                continue
            if not self.instances or self._starts_new_instance(self.instances[-1], event):
                self.instances.append(_RequestInstance(self.base_id))
            instance = self.instances[-1]
            instance.add(event)
            if event.raw_request_id != event.request_id and event.action not in _API_ACTIONS:
                self.engine_index.setdefault((event.ip, event.raw_request_id), instance)
        return self.instances

    @staticmethod
    def _side_order(events):
        """Chronological order of one side: by the asctime prefix when every record has one
        (several nodes may share a role), else by the side's own ``Timestamp:`` clock.

        Same-millisecond records of one node keep the order of the node's own clock: the
        API and the EngineCore file of a node often stamp the same millisecond, and the
        file-name order would otherwise glue the engine start of a retry to the previous
        attempt. The node ip groups the records of one node together before that."""
        if events and all(event.wall_ts is not None for event in events):
            return sorted(events, key=lambda event: (event.wall_ts, event.ip, event.timestamp))
        return sorted(events, key=lambda event: event.timestamp)

    def _route_back(self, event):
        """Late engine records (e.g. ``Prefill free kv blocks``) belong to the attempt their
        engine id was issued for, not to the retry that is running by then."""
        key = (event.ip, event.raw_request_id)
        if event.raw_request_id == event.request_id or event.action in _API_ACTIONS:
            return False
        instance = self.engine_index.get(key)
        if instance is None:
            return False
        instance.add(event)
        return True

    def _starts_new_instance(self, current, event):
        if event.action in _API_ARRIVAL_ACTIONS:
            if self.cross_node:
                seen_before = (event.ip, event.request_id) in current.arrivals
            else:
                # the legacy bucket keeps the node out of the key, but the id type of the
                # query must match the stored one or a retry never splits this bucket
                seen_before = event.request_id in current.arrival_ids
            if seen_before:
                return self._finished_or_stale(current, event) or _has_engine_progress(current)
            return self._new_node(current, event)
        if (
            event.action in _ENGINE_START_ACTIONS
            and (event.ip, event.raw_request_id, event.action) in current.engine_starts
        ):
            return self._finished_or_stale(current, event)
        if event.action not in _API_ACTIONS:
            # the engine re-issued the aggregated id with another "-<8 hex>" suffix: a new attempt
            if current.engine_ids.get(event.request_id, event.raw_request_id) != event.raw_request_id:
                return True
            # the same request id on another node of this role is a retry; a first-time id (e.g.
            # another multi-prompt child of this request, possibly on another node) is not
            if self._new_node(current, event) and event.request_id in current.engine_ids:
                return True
        # no start record at all: a stage that begins long after the side finished is a new attempt
        return (
            not current.arrivals
            and not current.engine_starts
            and bool(current.events)
            and current.events[-1].action in _SIDE_DONE_ACTIONS
            and event.action in _STAGE_START_ACTIONS
            and event.timestamp - current.events[-1].timestamp > _REUSE_GAP_S
        )

    def _new_node(self, current, event):
        return self.cross_node and bool(current.ips) and event.ip not in current.ips and event.ip != "-"

    @staticmethod
    def _finished_or_stale(current, event):
        # Only the node that wrote the record can tell whether its part of the request already
        # ended, and every record of this bucket was written by the same node type.
        finished = any(known.action in _FINAL_ACTIONS for known in current.events)
        return finished or event.timestamp - current.events[0].timestamp > _MIN_INSTANCE_GAP_S


def _split_instances(base_id, events):
    """Split the records of one API-level id into its request instances (attempts).

    The prefill and decode records are split per side first (their clocks differ), then every
    decode attempt is paired with the prefill attempt it belongs to. Records of any other role
    are split the legacy way, as one sequence.
    """
    sides = defaultdict(list)
    for event in events:
        sides[event.role if event.role in ("prefill", "decode") else ""].append(event)
    prefill_attempts = _SideSplitter(base_id, cross_node=True).split(sides.pop("prefill", []))
    decode_attempts = _SideSplitter(base_id, cross_node=True).split(sides.pop("decode", []))
    other_attempts = _SideSplitter(base_id, cross_node=False).split(
        [event for events in sides.values() for event in events]
    )
    return _pair_attempts(prefill_attempts, decode_attempts) + other_attempts


def _prefill_progressed(prefill_attempt):
    """Whether the attempt went past entering the engine (an execution or response record).

    An early-interrupted prefill has arrival / engine-start records only; a prefill that
    really ran also left a stage-start or a side-done record."""
    return any(
        event.action in _STAGE_START_ACTIONS or event.action in _SIDE_DONE_ACTIONS for event in prefill_attempt.events
    )


def _pair_distance(candidate):
    """Best-match ordering of one (prefill, decode, decode wall anchor) candidate.

    The decode anchor's external distance to the prefill's wall-clock window comes first;
    ties then prefer a prefill that really advanced (an early-interrupted prefill must not
    steal the decode of the retry that produced it), then the anchor closest to the end of
    the window, then the later-started prefill (the retry that already began)."""
    prefill_attempt, decode_attempt, d_wall = candidate
    wall_first = prefill_attempt.wall_first
    wall_last = prefill_attempt.wall_last
    external_distance = max(wall_first - d_wall, d_wall - wall_last, 0.0)
    interrupted = 0 if _prefill_progressed(prefill_attempt) else 1
    return (external_distance, interrupted, abs(d_wall - wall_last), -wall_first)


def _pair_attempts(prefill_attempts, decode_attempts):
    """Join every decode attempt with the prefill attempt it belongs to.

    A decode attempt pairs with the prefill attempt whose asctime window (extended by the
    other-side arrival slack) contains its wall anchor: the arrival record's asctime when
    there is one, else the attempt's first record (decode attempts made of engine / worker
    logs only). All candidates of a family are ranked by ``_pair_distance`` and assigned
    greedily, so the decode of a retry joins the retry's prefill instead of the first
    attempt whose window also happens to contain it. A side without any wall clock falls
    back to pairing by attempt order. What is left over stays alone and becomes a
    prefill_only / decode_only row.
    """
    if not prefill_attempts:
        return list(decode_attempts)
    if not decode_attempts:
        return list(prefill_attempts)
    decode_anchors = [
        (
            decode_attempt,
            decode_attempt.arrival_wall if decode_attempt.arrival_wall is not None else decode_attempt.wall_first,
        )
        for decode_attempt in decode_attempts
    ]
    wall_pairing = any(anchor is not None for _, anchor in decode_anchors) and any(
        prefill_attempt.wall_first is not None for prefill_attempt in prefill_attempts
    )
    if wall_pairing:
        candidates = []
        for decode_attempt, d_wall in decode_anchors:
            if d_wall is None:
                continue
            for prefill_attempt in prefill_attempts:
                if prefill_attempt.wall_first is None:
                    continue
                window = _OTHER_SIDE_ARRIVAL_WINDOW_S
                if prefill_attempt.wall_first - window <= d_wall <= prefill_attempt.wall_last + window:
                    candidates.append((prefill_attempt, decode_attempt, d_wall))
        matched = {}
        taken = set()
        for prefill_attempt, decode_attempt, _ in sorted(candidates, key=_pair_distance):
            if id(prefill_attempt) in taken or id(decode_attempt) in matched:
                continue
            matched[id(decode_attempt)] = prefill_attempt
            taken.add(id(prefill_attempt))
        paired = []
        for prefill_attempt in prefill_attempts:
            decode_attempt = next(
                (d for d in decode_attempts if matched.get(id(d)) is prefill_attempt),
                None,
            )
            paired.append(
                _merge_pair(prefill_attempt, decode_attempt) if decode_attempt is not None else prefill_attempt
            )
        paired.extend(d for d in decode_attempts if id(d) not in matched)
        return paired
    paired = [_merge_pair(p, d) for p, d in zip(prefill_attempts, decode_attempts, strict=False)]
    paired.extend(prefill_attempts[len(decode_attempts) :])
    paired.extend(decode_attempts[len(prefill_attempts) :])
    return paired


def _merge_pair(prefill_attempt, decode_attempt):
    merged = _RequestInstance(prefill_attempt.base_id)
    merged.events = prefill_attempt.events + decode_attempt.events
    merged.arrivals = prefill_attempt.arrivals | decode_attempt.arrivals
    merged.arrival_ids = prefill_attempt.arrival_ids | decode_attempt.arrival_ids
    merged.engine_starts = prefill_attempt.engine_starts | decode_attempt.engine_starts
    merged.engine_ids = {**prefill_attempt.engine_ids, **decode_attempt.engine_ids}
    merged.ips = prefill_attempt.ips | decode_attempt.ips
    # the merged attempt spans both sides; without these the sort key of a complete row
    # fell back to a per-node ``Timestamp:`` value and Mode 2 rows lost the global order
    walls = [w for w in (prefill_attempt.wall_first, decode_attempt.wall_first) if w is not None]
    merged.wall_first = min(walls) if walls else None
    walls = [w for w in (prefill_attempt.wall_last, decode_attempt.wall_last) if w is not None]
    merged.wall_last = max(walls) if walls else None
    arrival_walls = [w for w in (prefill_attempt.arrival_wall, decode_attempt.arrival_wall) if w is not None]
    merged.arrival_wall = min(arrival_walls) if arrival_walls else None
    return merged


def _first_timestamps(events):
    """First (minimum) timestamp of every action, as the original report computed it."""
    first = {}
    for event in sorted(events, key=lambda event: event.timestamp):
        first.setdefault(event.action, event.timestamp)
    return first


def _node_ips(events):
    nodes = {}
    for event in sorted(events, key=lambda event: event.timestamp):
        if event.ip != "-":  # a record without an ip must not claim the node of a role
            nodes.setdefault(event.role, event.ip)
    return nodes


def _status(engine_roles):
    """Which sides left engine records: complete / prefill_only / decode_only / api_only / unknown."""
    if not engine_roles:
        return "api_only"
    if "prefill" in engine_roles and "decode" in engine_roles:
        return "complete"
    if "prefill" in engine_roles:
        return "prefill_only"
    if "decode" in engine_roles:
        return "decode_only"
    return "unknown"


def _instance_rows(instance):
    """One row per engine id of the attempt; the API-level records of base_id are shared by all of them."""
    base_events = [event for event in instance.events if event.request_id == instance.base_id]
    shared_actions = _first_timestamps(base_events)
    child_ids = sorted(
        {event.request_id for event in instance.events if event.request_id != instance.base_id},
        key=lambda request_id: (_child_index(request_id, instance.base_id), request_id),
    )
    identities = [
        (request_id, [event for event in instance.events if event.request_id == request_id]) for request_id in child_ids
    ]
    base_engine_events = [event for event in base_events if event.action not in _API_ACTIONS]
    if not identities or base_engine_events:
        identities.insert(0, (instance.base_id, base_engine_events))
    action_map = _get_action_map()
    rows = []
    for request_id, own_events in identities:
        actions = {**shared_actions, **_first_timestamps(own_events)}
        row_events = base_events + own_events
        # a sub-request (multi-prompt / n > 1) prefers its own engine node; the API-level records
        # of the parent only fill the roles the sub-request has no record of
        nodes = _node_ips(own_events)
        for role, ip in _node_ips(base_events).items():
            nodes.setdefault(role, ip)
        engine_roles = {event.role for event in row_events if event.action not in _API_ACTIONS}
        row = {"RequestID": request_id, "P_NODE": nodes.get("prefill", "-"), "D_NODE": nodes.get("decode", "-")}
        row.update({action: actions.get(action, "-") for action in action_map})
        row["STATUS"] = _status(engine_roles)
        rows.append(row)
    return rows


def _print_status_summary(rows):
    counts = Counter(row["STATUS"] for row in rows)
    summary = ", ".join(f"{status}={counts[status]}" for status in STATUS_ORDER if counts[status])
    print(f"Kept {len(rows)} request row(s): {summary}")
    reasons = {
        "prefill_only": "no decode engine record",
        "decode_only": "no prefill engine record",
        "api_only": "API records only",
        "unknown": "no prefill/decode role",
    }
    for row in rows:
        if row["STATUS"] in reasons:
            print(f"request_id: {row['RequestID']} STATUS={row['STATUS']} ({reasons[row['STATUS']]})")


def _build_request_rows(events):
    """Aggregate the Action events into the time_analysis rows."""
    api_level_ids = {event.request_id for event in events if event.action in _API_LEVEL_ID_ACTIONS}
    events = [event._replace(request_id=_normalize_request_id(event.request_id, api_level_ids)) for event in events]
    families = defaultdict(list)
    for event in events:
        families[_family_base(event.request_id, api_level_ids)].append(event)
    ordered = []
    for base_id, family_events in families.items():
        for instance in _split_instances(base_id, family_events):
            ordered.append((_instance_sort_key(instance), base_id, _instance_rows(instance)))
    ordered.sort(key=lambda item: item[:2])
    rows = [row for _, _, instance_rows in ordered for row in instance_rows]
    _print_status_summary(rows)
    return rows


def _instance_sort_key(instance):
    if not instance.events:
        return 0.0
    return instance.wall_first if instance.wall_first is not None else instance.events[0].timestamp


def collect_trace_records(root_dir):
    """Parse every .log file under root_dir into TraceRecords (the .xlsx part needs pandas/openpyxl)."""
    engine_core_info = _collect_engine_core_timing(root_dir)
    if engine_core_info:
        print(
            f"Pre-scan: merged main/mtp timing for {len(engine_core_info)} "
            "engine_core_str key(s) from profile_mainmodel / profile_mtpmodel."
        )
    events, engine_step_lines, decode_engine_step_lines, malformed_lines = _scan_trace_lines(root_dir, engine_core_info)
    return TraceRecords(_build_request_rows(events), engine_step_lines, decode_engine_step_lines, malformed_lines)


def _import_xlsx_stack():
    """pandas and openpyxl are only needed to write the reports: None (with a message) when absent."""
    try:
        import openpyxl  # noqa: F401
        import pandas as pd
    except ImportError as exc:
        print(f"Writing the .xlsx reports needs pandas and openpyxl ({exc}); no report was written.")
        return None
    return pd


def parse_trace_logs(root_dir):
    """Write time_analysis.xlsx and engine_step.xlsx under root_dir; False when that is not possible."""
    pd = _import_xlsx_stack()
    if pd is None:
        return False
    records = collect_trace_records(root_dir)

    time_analysis_path = os.path.join(root_dir, "time_analysis.xlsx")
    engine_step_path = os.path.join(root_dir, "engine_step.xlsx")
    try:
        # process time analysis
        if records.rows:
            df_final = _get_final_df(pd, records.rows)

            with pd.ExcelWriter(time_analysis_path, engine="openpyxl") as writer:
                df_final.to_excel(writer, sheet_name="time_analysis", index=False)
                summary_data = {
                    "RequestID": [row["RequestID"] for row in records.rows],
                    "ActionCount": [_action_count(row) for row in records.rows],
                }
                df_summary = pd.DataFrame(summary_data)
                df_summary.to_excel(writer, sheet_name="Summary", index=False)

            print(f"Successfully parsed time analysis files. Check {time_analysis_path}.")

        else:
            print("No valid action record found in any log files.")

        # Process engine_step_lines
        engine_step_headers = _get_engine_step_headers()
        if records.engine_step_lines or records.decode_engine_step_lines:
            with pd.ExcelWriter(engine_step_path, engine="openpyxl") as writer:
                # engine_step_sheet
                _engine_step_sheet(pd, records.engine_step_lines, engine_step_path, writer, engine_step_headers)

                _decode_engine_step_sheet(
                    pd, records.decode_engine_step_lines, engine_step_path, writer, engine_step_headers
                )
        else:
            # a workbook without any sheet cannot be opened; say so instead of writing one
            print(f"No engine step record found in any log files; {engine_step_path} was not written.")
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        traceback.print_exc()
        return False
    return True


def _action_count(row):
    return sum(isinstance(value, float) for value in row.values())


def _get_engine_step_headers():
    return [
        "node",
        "engine_step start",
        "engine_step end",
        "execute time(ms)",
        "running_reqs_num_after_step",
        "total_tokens",
        "waiting_reqs_num_after_step",
        "reqs_ids",
        "bs_tokens",
        "execute_model_start_time",
        "execute_model_end_time",
        "execute_model_cost_time(ms)",
        "kv_cache_usage",
        "kv_blocks_num",
        "start_free_block_num",
        "end_free_block_num",
        "cost_blocks_num",
        "engine_core_str",
    ]


def _get_final_df(pd, rows):
    action_map = _get_action_map()
    fieldnames = ["RequestID", "P_NODE", "D_NODE"] + list(action_map.keys()) + ["STATUS"]
    # chinese_row
    chinese_row = {"RequestID": "", "P_NODE": "", "D_NODE": "", **action_map, "STATUS": STATUS_LABEL}
    df_cn = pd.DataFrame([chinese_row], columns=fieldnames)
    df = pd.DataFrame(rows, columns=fieldnames)
    df_final = pd.concat([df.iloc[:0], df_cn, df.iloc[0:]], ignore_index=True)
    return df_final


def _decode_engine_step_sheet(pd, decode_engine_step_lines, engine_step_path, writer, engine_step_headers):
    if len(decode_engine_step_lines) != 0:
        mtp_model_main_model_headers = _get_mtp_model_main_model_headers()
        decode_data = []
        decode_engine_step_headers = engine_step_headers + mtp_model_main_model_headers
        for line in decode_engine_step_lines:
            # the record keeps its line terminator; no cell may carry it
            values = line.strip().split("|")
            values[-1] = values[-1].split("=")[-1]
            row = dict(zip(decode_engine_step_headers, values))
            decode_data.append(row)

        df_decode = pd.DataFrame(decode_data, columns=decode_engine_step_headers)
        # an engine_core_str without digits (or empty) degrades to "unknown" instead of a NaN
        # group key, which left the die-load sheet with nothing to concatenate
        df_decode["prefix"] = (
            df_decode["node"] + "_" + df_decode["engine_core_str"].str.extract(r"(\d+)", expand=False).fillna("unknown")
        )
        df_decode.to_excel(writer, sheet_name="decode_engine_step", index=False)

        print(f"Successfully parsed decode engine step logs. Added 'decode_engine_step' sheet to {engine_step_path}.")

        # dump die load and die time
        _decode_die_load_sheet(pd, engine_step_path, writer, df_decode)

    else:
        print("No valid decode engine step record found in log files.")


def _get_mtp_model_main_model_headers():
    return [
        "main_model_start_time",
        "main_model_end_time",
        "execute_main_model_cost_time",
        "mtp_model_start_time",
        "mtp_model_end_time",
        "execute_mtp_model_cost_time",
    ]


def _engine_step_sheet(pd, engine_step_lines, engine_step_path, writer, engine_step_headers):
    if len(engine_step_lines) != 0:
        engine_data = []
        for line in engine_step_lines:
            # the record keeps its line terminator; no cell may carry it
            values = line.strip().split("|")
            values[-1] = values[-1].split("=")[-1]
            row = dict(zip(engine_step_headers, values))
            engine_data.append(row)

        df_engine = pd.DataFrame(engine_data, columns=engine_step_headers)
        df_engine.to_excel(writer, sheet_name="engine_step", index=False)

        print(f"Successfully parsed engine step logs. Added 'engine_step' {engine_step_path}.")
    else:
        print("No valid engine step record found in log files.")


def _decode_die_load_sheet(pd, engine_step_path, writer, df_decode):
    decode_die_load_columns = _get_decode_die_load_columns()
    grouped = df_decode.groupby("prefix")
    wide_blocks = []

    for prefix, group in grouped:
        group = group.reset_index(drop=True)
        filtered = group[decode_die_load_columns].copy()

        # Rename columns with prefix
        filtered.columns = [f"{prefix}_{col}" for col in filtered.columns]

        # Reset index for alignment and add to list
        wide_blocks.append(filtered.reset_index(drop=True))
    if not wide_blocks:
        return
    final_df = pd.concat(wide_blocks, axis=1)
    final_df.to_excel(writer, sheet_name="decode_die_load", index=False)
    print(f"Successfully parsed decode die load. Added 'decode_die_load' sheet to {engine_step_path}.")


def _get_decode_die_load_columns():
    return [
        "execute_model_start_time",
        "total_tokens",
        "running_reqs_num_after_step",
        "waiting_reqs_num_after_step",
        "execute_model_cost_time(ms)",
        "start_free_block_num",
        "cost_blocks_num",
    ]


def _get_action_map() -> dict:
    return {
        "PD api server get request": "prefill api server收到请求",
        "Get prefill engine request and start pickle": "触发engine处理请求",
        "Finish process request in prefill engine": "engine结束tokennizer",
        "Start process request in prefill engine": "engine准备开始处理输入请求",
        "Prefill add waiting queue": "prefill 请求添加到waiting队列",
        "try to schedule in waiting queue": "首次尝试加入running队列",
        "fail to add result of kv insufficient": "首次kv不足加入失败",
        "prefill_Add need pulling sequence": "prefill添加到need pulling队列",
        "Prefill get new_blocks": "P侧申请完成KV",
        "success add to seq groups": "成功加入running队列",
        "Prefill start execute_model": "P开始execute model",
        "Prefill start execute main model": "P开始execute main model",
        "Prefill done execute main model": "P完成execute main model",
        "Prefill start execute mtp model": "P开始execute mtp model",
        "Prefill done execute mtp model": "P完成execute mtp model",
        "Prefill done execute_model": "P完成execute model",
        "Start to send output in prefill stage": "engine异步发送输出",
        "Client get prefill output": "client收到输出并入队",
        "Pop output queues": "client出队",
        "Finish prefill pickle and start response": "api server收到请求准备返回",
        "Enter decode to generate": "decode api server收到请求准备处理",
        "Start to dispatch decode request": "进入engine分发请求",
        "Add need pulling sequence": "添加到need pulling队列",
        "Start pull kv": "开始pull kv",
        "Finish pull kv": "结束pull kv",
        "Prefill free kv blocks": "P侧释放KV(和前后列时间戳可能存在时钟误差)",
        "Start append running sequence for decode": "pull kv结束添加到running队列",
        "Start to send output": "触发首个decode token执行",
        "First decode output token": "decoder返回第一个token",
        "Second decode output token": "decoder返回第二个token",
        "Third decode output token": "decoder返回第三个token",
        "Finish decode pickle and start response": "api server收到推理结果",
    }


_DECODE_TIMING_KEYS = (
    "main_model_start_time",
    "main_model_end_time",
    "execute_main_model_cost_time",
    "mtp_model_start_time",
    "mtp_model_end_time",
    "execute_mtp_model_cost_time",
)


def _set_decode_info(decode_engine_step_lines, engine_core_info, line):
    # Key must match _get_main_model_info / _get_mtp_model_info: last "|" field is
    # engine_core_str (f'{pid}-{execute_model_start_time}'). Regex search is unsafe
    # because reqs_ids / lists may contain digit-dash patterns.
    parts = line.rstrip().split("|")
    core_str = parts[-1].strip() if parts else ""
    # the six timing fields are appended for every record: an unknown engine core degrades to
    # zeros instead of shifting the columns of the sheet
    info = engine_core_info.get(core_str) if core_str else None
    line = line.strip() + "|" + "|".join(str((info or {}).get(key, 0.0)) for key in _DECODE_TIMING_KEYS) + "\n"
    decode_engine_step_lines.append(line)
    return line


def _get_mtp_model_info(engine_core_info, line):
    parts = line.split("|")
    if len(parts) >= 5:
        core_str = parts[-1].strip()
        mtp_start = float(parts[1])
        mtp_end = float(parts[2])
        mtp_cost = float(parts[3])
        if core_str not in engine_core_info:
            engine_core_info[core_str] = {}
        engine_core_info[core_str].update(
            {
                "mtp_model_start_time": mtp_start,
                "mtp_model_end_time": mtp_end,
                "execute_mtp_model_cost_time": mtp_cost,
            }
        )


def _get_main_model_info(engine_core_info, line):
    parts = line.split("|")
    if len(parts) >= 5:
        core_str = parts[-1].strip()
        main_start = float(parts[1])
        main_end = float(parts[2])
        main_cost = float(parts[3])
        if core_str not in engine_core_info:
            engine_core_info[core_str] = {}
        engine_core_info[core_str].update(
            {
                "main_model_start_time": main_start,
                "main_model_end_time": main_end,
                "execute_main_model_cost_time": main_cost,
            }
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please input log directory. e.g.: python parse_logs.py path/to/all_pd_logs_direcotry")
        exit()
    root_dir = sys.argv[1]
    sys.exit(0 if parse_trace_logs(root_dir) else 1)
