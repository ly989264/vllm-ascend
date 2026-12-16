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
"""Which side records each [PD_DIAG] point: the patch in this image, or the node-side wrapper package.

Panel 2 v5.2.4 moves the diagnostics of one point at a time out of this repository into wrappers that the node-side
plugin package installs by symbol name. While both implementations are present in one deployment the two sides must
agree, point by point, on which of them records: PD_DIAG_HOOKED lists the points and coupling groups the wrapper has
taken over, and every point it does not name stays with the patch. An unset, empty or malformed value leaves every
point with the patch, so a mistyped variable loses no records and never produces two.

The variable is read on first use and kept for the life of the process, the convention PD_DIAG_LEVEL already
follows: a change needs the instance restarted.

Three kinds of identifier are kept apart (C38): `anchor_id` names an edit this repository carries, `hook_id` names a
wrapper point of the plugin package (written H-<anchor_id>-<nn>, and used in the registration and the self-check
record only), `contract_id` names a contract assertion. PD_DIAG_HOOKED is keyed by anchor id and group id, which are
what both repositories share; a hook id in the list is read as the anchor it replaces.

The gate answers for every anchor of this repository that a wrapper point can take over in the first phase, from
batch 0 on (C20), so that a batch's stage A needs node files and the variable only and no new image.

Besides the gate the module holds the point-level circuit breaker of G5 and its group-level bypass (C35): a reader of
state that a tripped point or group produces skips silently instead of reading a half-written or absent table.

Nothing outside the standard library is imported, and no diagnostics record is written from here, so both the patch
modules and the plugin package can ask without any ordering constraint.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import deque
from typing import Any, Callable, NamedTuple

logger = logging.getLogger(__name__)

ENV_HOOKED = "PD_DIAG_HOOKED"
GROUP_PREFIX = "group:"
HOOK_PREFIX = "H-"
BREAKER_LIMIT = 5  # consecutive failures at one point before it stops recording (G5); the plugin package's
#                    pd_diag_hooks.breaker.FAILURE_THRESHOLD holds the same number
_SELFCHECK_KEPT = 256

# A token of PD_DIAG_HOOKED: an anchor id such as "kv_transfer-02", or a group id such as "group:pool_pending".
# A hook id (H-<anchor_id>-<nn>) is not a key of this list: the node package and the vLLM side do not read one
# either, so a value that holds one hands nothing over here -- the token is simply not an identifier any point has.
_TOKEN = re.compile(r"\A[A-Za-z0-9_.:-]+\Z")

# The coupling groups, copied from the node package's own table (pd_diag_hooks/groups.py), members included, so that
# a list naming a group resolves to the same points on both sides; a unit test compares the two tables in full. One
# group has exactly one identifier of the form group:<name>; the numbers of C34 are not gate tokens.
GROUP_ENGINE_STEP_FRAME = "group:engine_step_frame"
GROUP_POOL_PENDING = "group:pool_pending"
GROUP_HYBRID_REQUEST_TASKS = "group:hybrid_request_tasks"

_GROUP_MEMBERS: dict[str, frozenset[str]] = {
    # C34 group 6, on the vLLM side: {V44, V46, V48} with the in-place V49, V50 and the tier-3 V47 share _FRAME and
    # _pd_queued. Listed here as well, so that a list naming it resolves to the same set in both images.
    GROUP_ENGINE_STEP_FRAME: frozenset({"V44", "V46", "V47", "V48", "V49", "V50"}),
    # C34 group 5, one group per pending table, as the gate switches them separately.
    GROUP_POOL_PENDING: frozenset({"kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06"}),
    GROUP_HYBRID_REQUEST_TASKS: frozenset({
        "mooncake_hybrid_connector-04",
        "mooncake_hybrid_connector-05",
        "mooncake_hybrid_connector-13",
        "mooncake_hybrid_connector-18",
    }),
}

# The remaining coupling groups of C34, whose identifiers the node package has not settled yet. Their members are
# taken from C34 itself so that a list naming one of them resolves here too; the identifier of each is provisional
# and is replaced by `declare_group` as soon as the node package declares it (the comparison test says which ones are
# still provisional). Group 2's members span the metadata and pool scheduler anchors; group 1 and group 4 span both
# repositories, so the vLLM-side members are listed here as well.
_PROVISIONAL_GROUPS: dict[str, frozenset[str]] = {
    # C34 group 1: SchedulerOutput.pd_execution_id, its reader and the keyword argument that passes it.
    "group:scheduler_output_execution_id": frozenset({"V19", "V24", "recompute_scheduler-05"}),
    # C34 group 2: the execution id inherited onto the pool's connector metadata.
    "group:pool_execution_id": frozenset({
        "metadata-06", "metadata-07", "metadata-08", "metadata-09", "metadata-10", "metadata-11",
        "pool_scheduler-02", "pool_scheduler-03",
    }),
    # C34 group 3: the submission start of a streamed input.
    "group:submission_start": frozenset({"V36", "V55"}),
    # C34 group 4: the candidate wait of the recompute scheduler.
    "group:candidate_wait": frozenset({"V22", "recompute_scheduler-03"}),
    # C34 group 7: the harmony render timing and the boundary that reads it.
    "group:harmony_render": frozenset({"V13", "V14"}),
}
_GROUP_MEMBERS.update(_PROVISIONAL_GROUPS)

_GROUP_OF_ANCHOR: dict[str, str] = {
    anchor: group for group, members in _GROUP_MEMBERS.items() for anchor in members
}

# Every anchor of this repository that a node-side wrapper point can take over in the first phase: the gate answers
# for all of them from batch 0 on, so that a batch's stage A needs node files and the variable only, and no new
# image (C20). An anchor absent from this set has no wrapper point -- the permanently in-place ones -- and the patch
# always records it. Later batches add their anchors here and nowhere else.
MOVABLE_ANCHORS: frozenset[str] = frozenset({
    # the pending table of the pool (C34 group 5) and the Hybrid connector's receive tasks
    "kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06",
    "mooncake_hybrid_connector-04", "mooncake_hybrid_connector-05",
    # the C32 whitelist of this side: the shared decorators of the pool and the two PCP connector methods
    "metadata-02", "metadata-03", "metadata-04", "metadata-05",
    "kv_transfer-05", "pool_worker-02",  # 02:105 names both wait_for_previous_save definitions this way
    "pcp-02", "pcp-03",
    # the rest of this repository's first-phase deletable anchors (anchors_v524.json: phase1_stage_b_deletable),
    # each asked where the patch's own helper decides to record
    "kv_transfer-07", "kv_transfer-09", "kv_transfer-11", "kv_transfer-12", "kv_transfer-13",
    "pool_worker-05", "pool_worker-06", "pool_worker-08",
    "mooncake_hybrid_connector-06", "mooncake_hybrid_connector-07", "mooncake_hybrid_connector-19",
    "recompute_scheduler-02", "recompute_scheduler-04", "recompute_scheduler-06",
})

#: The anchors a single helper serves together: the node side binds one wrapper per object (anchors_v524.json gives
#: `binding: instance` for these), so that wrapper intercepts every call site of that object and the gate answers for
#: them as one. Naming any of them in the list hands all of them over.
NATIVE_PUT_ANCHORS = ("kv_transfer-09", "kv_transfer-11", "kv_transfer-12", "pool_worker-08")
NATIVE_GET_ANCHORS = ("kv_transfer-13", "pool_worker-05", "pool_worker-06")

#: One wrapper serves each of these sets, so the gate hands the whole set over as soon as the list names any of its
#: anchors -- the same closure a coupling group gets, for the same reason: naming one and not the others would leave
#: the rest recorded by both sides. They are not coupling groups of C34 (they share no process state), so they carry
#: no group identifier and the list cannot name them as a set.
_SHARED_BINDINGS: tuple[frozenset[str], ...] = (
    frozenset(NATIVE_PUT_ANCHORS),
    frozenset(NATIVE_GET_ANCHORS),
)

#: How an anchor of this repository is told from one of vLLM's: the file-by-file anchor tables of 02 number them
#: with these prefixes. Only this repository's anchors are the image gate's business.
_OWN_PREFIXES = (
    "kv_transfer-", "mooncake_hybrid_connector-", "mooncake_backend-", "metadata-",
    "pool_scheduler-", "pool_worker-", "recompute_scheduler-", "pcp-",
)

#: Anchors of this repository that stay in the patch for good (C35, 03:279): they have no wrapper counterpart, so
#: their absence from MOVABLE_ANCHORS is by definition and not a gap in the gate.
PERMANENT_ANCHORS: frozenset[str] = frozenset({
    "mooncake_hybrid_connector-13",
    "mooncake_hybrid_connector-18",
    "recompute_scheduler-03",
    "recompute_scheduler-05",
})


def _ours(anchor_id: str) -> bool:
    """Whether this anchor is an edit of this repository, as opposed to one of the vLLM side."""
    return anchor_id.startswith(_OWN_PREFIXES)


# A point that only reads state a coupling group produces is not a member of that group (C34: a one-way read of state
# that stays is no reason to keep a point in place), but it must step aside when the group's breaker trips. This map
# serves that bypass only: a reader that finds no value writes a self-check entry and never counts a failure (C4), so
# nothing here can trip a group.
_READS_GROUP: dict[str, str] = {
    "mooncake_hybrid_connector-%02d" % number: GROUP_HYBRID_REQUEST_TASKS for number in range(8, 19)
}


def hook_id(anchor_id: str, serial: int = 1) -> str:
    """The hook id of the wrapper point that replaces this anchor: H-<anchor_id>-<nn> (C38's three columns).

    It names the wrapper in the registration and in the self-check record; the gate itself answers by anchor id, and
    reads a hook id in the list as the anchor it replaces.
    """
    return "%s%s-%02d" % (HOOK_PREFIX, anchor_id, serial)


def anchor_of_token(token: str) -> str:
    """The anchor a list token names. Kept for the call sites' sake: a token is its own anchor id, and a hook id is
    not reduced to one -- the three sides read anchor ids and group ids only, so any other token names no point."""
    return token


def declare_group(group: str, *identifiers: str) -> None:
    """The node package declares a coupling group it knows, so both sides close over the same set (C34).

    Used for the groups whose identifier this table still carries provisionally: declaring the settled identifier
    adds it with its members, and the provisional entry is dropped when it holds the same members.
    """
    try:
        members = frozenset(value for value in identifiers if value)
        _GROUP_MEMBERS[group] = _GROUP_MEMBERS.get(group, frozenset()) | members
        for name, provisional in list(_PROVISIONAL_GROUPS.items()):
            if name != group and provisional and provisional <= _GROUP_MEMBERS[group]:
                _GROUP_MEMBERS.pop(name, None)
                _PROVISIONAL_GROUPS.pop(name, None)
        for anchor in _GROUP_MEMBERS[group]:
            _GROUP_OF_ANCHOR[anchor] = group
        _note("group_declared", group=group, members=sorted(_GROUP_MEMBERS[group]))
    except Exception:
        pass


class Hooked(NamedTuple):
    """What PD_DIAG_HOOKED named: the identifiers the wrapper records, and where the value came from.

    `ids` holds exactly what the value named, with nothing added; the coupling groups are resolved where the gate is
    read, not here. `closed_groups` names the groups the value reached through a member rather than through the
    group's own identifier: the whole group moves either way (C34), and the record says which member named it, so
    that a release list written point by point can be read back.
    """

    ids: frozenset[str]
    source: str  # "default" (unset or empty), "env", "invalid"
    closed_groups: tuple[str, ...] = ()


def parse_hooked(raw: str | None) -> Hooked:
    """PD_DIAG_HOOKED to the identifiers the wrapper records.

    Unset, empty, or holding separators only (","): nothing, "default" -- the answer the node package and the vLLM
    side give for the same value. A comma-separated list of anchor ids and group ids: exactly those, "env";
    surrounding blanks of a token are dropped, the way VLLM_PD_DEVICE_STAGES already reads a list. A token with a
    space or any other character outside the set: nothing, "invalid" -- every point stays with the patch.
    """
    if raw is None or raw.strip() == "":
        return Hooked(frozenset(), "default")
    tokens = [part.strip() for part in raw.split(",")]
    tokens = [token for token in tokens if token != ""]
    if not tokens:
        return Hooked(frozenset(), "default")  # "," or ",,": nothing named, the same answer all three sides give
    if any(_TOKEN.match(token) is None for token in tokens):
        return Hooked(frozenset(), "invalid")
    ids = frozenset(anchor_of_token(token) for token in tokens)
    closed: list[str] = []
    for group, members in _GROUP_MEMBERS.items():
        if group in ids:
            continue
        if any(member in ids for member in members):
            closed.append(group)
    return Hooked(ids, "env", tuple(sorted(closed)))


_hooked_read: list[Hooked] = []
_hooked_lock = threading.Lock()


def hooked() -> Hooked:
    """What this process runs with, read from the environment on first use and kept for its life.

    The self-check entry of that first read is written after the lock is released: the entry may reach a logger, and
    this function is reached from inside the transfer threads' own locks, so nothing here may hold a lock of its own
    while logging (audit 4-1).
    """
    first = None
    if not _hooked_read:
        with _hooked_lock:
            if not _hooked_read:
                first = parse_hooked(os.environ.get(ENV_HOOKED))
                _hooked_read.append(first)
    if first is not None:
        _note(
            "gate_read",
            source=first.source,
            anchors=sorted(first.ids),
            closed_groups=list(first.closed_groups),
        )
    return _hooked_read[0]


def records_in_patch(*anchor_ids: str) -> bool:
    """True when the patch in this image records these anchors, False when the node-side wrapper does.

    Several anchors are passed where one node-side wrapper takes over several of them at once -- the two
    `before_queue` call sites of the pool are one wrapper on one queue -- and the answer then holds for all of them.

    Exactly one side records a point at any moment. A point is handed over where the list names its anchor id (a
    hook id is read as its anchor), its coupling group's id, or any other member of that group: a coupling group is
    the smallest unit that can be moved (C34), so naming one member moves the whole group on both sides. The node
    side and the vLLM side close over a group the same way, and this is the decision the cross-side check compares.
    Never raises: anything unexpected leaves the point with the patch, the behaviour the image had before the gate.
    """
    try:
        ids = hooked().ids
        if not ids:
            return True
        for anchor_id in anchor_ids:
            if anchor_id not in MOVABLE_ANCHORS:
                continue  # no wrapper point: the patch records it whatever the list says
            if _handed_over(anchor_id, ids):
                return False
        return True
    except Exception:
        return True


def point_hooked(hook_id: str | None = None, anchor_id: str | None = None, group: str | None = None) -> bool:
    """Whether the node-side wrapper records the point these identifiers name: the question in the wording the
    plugin package (`pd_diag_hooks.is_hooked`) and the vLLM side (`pd_diagnostics.point_hooked`) use.

    Any one of the three being named in the list takes the point over, and so does any other member of its coupling
    group -- the closure of C34, in the same terms as `pd_diag_hooks.gate._closed_over` on the node side, whose table
    now carries the members of this repository's groups as well.
    Never raises: anything unexpected answers False, leaving the point with the patch.
    """
    try:
        ids = hooked().ids
        own = [anchor_of_token(name) if name and not name.startswith(GROUP_PREFIX) else name
               for name in (hook_id, anchor_id, group) if name]
        for name in own:
            if name in ids:
                return True
        if _closed_over(own, group, ids):
            return True
        return any(_handed_over(name, ids) for name in own if not name.startswith(GROUP_PREFIX))
    except Exception:
        return False


def _handed_over(anchor_id: str, listed: frozenset[str]) -> bool:
    """Whether the node side records this anchor: the list names it, its coupling group, or a sibling of either.

    "Sibling" covers both closures: a coupling group moves as a whole (C34), and so does a set of anchors that one
    wrapper serves, because one wrapper on one object intercepts every call site of that object.
    """
    if anchor_id in listed:
        return True
    if _closed_over([anchor_id], _GROUP_OF_ANCHOR.get(anchor_id), listed):
        return True
    for members in _SHARED_BINDINGS:
        if anchor_id not in members:
            continue
        named = sorted(member for member in members if member in listed)
        if named:
            _note("shared_binding_closure", anchor_id=anchor_id, listed=named)
            return True
    return False


def _closed_over(own: list[str], group: str | None, listed: frozenset[str]) -> bool:
    """Whether this point's coupling group hands it over: the list names the group, or names any of its members.

    Mirrors `pd_diag_hooks.gate._closed_over`: a coupling group is the smallest unit that can be moved (C34), so the
    whole group goes with any one of its members, and the two sides reach the same answer from the same table. A
    group named through a member leaves one self-check entry saying which member named it.

    Where a closed-over group holds anchors of this repository that the image gate does not cover, the entry is
    written at warning level: those anchors keep recording here whatever the list says, and a wrapper registered for
    one of them before the image gate reaches it would record twice.
    """
    resolved = group
    if resolved is None:
        for name in own:
            resolved = _GROUP_OF_ANCHOR.get(anchor_of_token(name)) or _READS_GROUP.get(name)
            if resolved:
                break
    if not resolved:
        return False
    members = _GROUP_MEMBERS.get(resolved, frozenset())
    named_members = sorted(member for member in members if member in listed)
    if resolved not in listed and not named_members:
        return False
    if named_members:
        _note("group_closure", group=resolved, listed=named_members, applied_to=own[0] if own else None)
    uncovered = sorted(member for member in members if _ours(member) and member not in MOVABLE_ANCHORS)
    if uncovered:
        _note(
            "group_closure_uncovered",
            group=resolved,
            uncovered=uncovered,
            permanent=sorted(member for member in uncovered if member in PERMANENT_ANCHORS),
            level="warn",
        )
    return True


def movable(anchor_id: str) -> bool:
    """Whether a node-side wrapper point can take this anchor over at all; False for an in-place point."""
    return anchor_id in MOVABLE_ANCHORS


def group_of(anchor_id: str) -> str | None:
    """The coupling group this anchor belongs to, or the one it reads from; None when it touches neither."""
    return _GROUP_OF_ANCHOR.get(anchor_id) or _READS_GROUP.get(anchor_id)


def group_members() -> dict[str, frozenset[str]]:
    """The whole table, for the test that compares it with the node package's own."""
    return dict(_GROUP_MEMBERS)


def provisional_groups() -> tuple[str, ...]:
    """The groups whose identifier the node package has not settled yet."""
    return tuple(sorted(_PROVISIONAL_GROUPS))


def ungate(owner: Any, anchors: dict[str, str]) -> tuple[str, ...]:
    """Take the in-place decorators off the attributes a node-side wrapper has taken over. Returns what it undid.

    `anchors` maps an attribute of `owner` to the anchor id its decorator stands for. Where the list hands that
    anchor over, the attribute is put back to the function the decorator wrapped (`__wrapped__`), so that exactly one
    side records and the anchor line itself stays as it is. Read once, when the module is first imported, which is
    the same "first use, then a restart to change it" the rest of the gate follows. Never raises.

    Two states are left alone: an attribute that wraps nothing (a decorator of the other repository read the same
    list and returned the plain function, so it has already stepped aside) and one the node package wrapped itself
    (`__pd_diag_hook__`), which this call must never undo. Neither counts as a failure.

    No call site of this repository needs it while the decorators of both repositories read the list themselves; it
    is kept for a deployment whose vLLM image predates that, and for the unit tests of this module.
    """
    undone = []
    for attribute, anchor_id in anchors.items():
        try:
            if records_in_patch(anchor_id):
                continue
            wrapper = getattr(owner, attribute, None)
            if hasattr(wrapper, "__pd_diag_hook__"):
                # The node package's own wrapper. Taking this one off would undo the hand-over itself.
                _note("ungate_skipped", anchor_id=anchor_id, reason="node-side wrapper on %s" % attribute)
                continue
            original = getattr(wrapper, "__wrapped__", None)
            if original is None:
                # Nothing was wrapped: a decorator of the vLLM side that read the same list and returned the plain
                # function. It has already stepped aside, which is the state this call wanted (audit P1-3).
                continue
            setattr(owner, attribute, original)
            undone.append(anchor_id)
            _note("ungated", anchor_id=anchor_id, attribute=attribute)
        except Exception as error:
            _note("ungate_failed", anchor_id=anchor_id, reason=type(error).__name__)
    return tuple(undone)


# ---------------------------------------------------------------- circuit breaker (G5) and its group bypass (C35)

_breaker_lock = threading.Lock()
_failures: dict[str, int] = {}
_tripped: set[str] = set()
_tripped_groups: set[str] = set()
_bypass_query: Callable[[str], bool] | None = None


def set_bypass_query(query: Callable[..., bool] | None) -> None:
    """Registration stub: the node package hands its breaker here, so both sides step aside at the same moment.

    The signature is the one `pd_diag_hooks.patchside` hands over: `query(point, group=None) -> bool`, answering
    whether that point or that coupling group must stop recording. It is asked before this module's own state; an
    error in it, or a signature that does not take the group, is treated as "not tripped".
    """
    global _bypass_query
    _bypass_query = query


def bypassed(anchor_id: str) -> bool:
    """True when this point must not record: its own breaker tripped, or the breaker of the coupling group whose
    state it produces or reads.

    A reader that is bypassed skips silently -- it writes no record and changes nothing about the work it observes.
    Never raises: anything unexpected answers False, leaving the normal path exactly as it was.
    """
    try:
        query = _bypass_query
        if query is not None:
            try:
                if query(anchor_id, group_of(anchor_id)):
                    return True
            except Exception:
                pass
        if anchor_id in _tripped:
            return True
        if not _tripped_groups:
            return False
        group = group_of(anchor_id)
        return group is not None and group in _tripped_groups
    except Exception:
        return False


def bypassed_group(group_id: str) -> bool:
    """True when the breaker of this coupling group has tripped: its readers skip silently (C35).

    A helper that several readers of one group's state reach asks this instead of naming one anchor. Never raises.
    """
    try:
        if group_id in _tripped_groups:
            return True
        query = _bypass_query
        if query is None:
            return False
        try:
            return bool(query(None, group_id))
        except Exception:
            return False
    except Exception:
        return False


def failed(anchor_id: str, reason: str) -> None:
    """One failure of a write path of the diagnostics: a record this point could not write.

    BREAKER_LIMIT failures in a row stop the point recording (G5), and with it the coupling group whose state it
    produces (C35). Only write paths count: a reader that finds no value writes a self-check entry and counts
    nothing (C4), so a group is never tripped by the readers of state it keeps -- a missing value is the silent class
    of C34, not a fault of the point that reads it. `anchor_id` may name a coupling group where one write path
    serves several anchors of it. Never raises."""
    try:
        with _breaker_lock:
            count = _failures.get(anchor_id, 0) + 1
            _failures[anchor_id] = count
            if count < BREAKER_LIMIT or anchor_id in _tripped:
                return
            _tripped.add(anchor_id)
            group = group_of(anchor_id)
            if group is not None:
                _tripped_groups.add(group)
        _note("breaker_tripped", anchor_id=anchor_id, failures=count, group=group, reason=reason)
    except Exception:
        pass


def succeeded(anchor_id: str) -> None:
    """A write path of this point wrote its record: the run of consecutive failures ends.

    Counted per record written, not per step of writing it, so a point that fails the same way every time reaches the
    limit instead of oscillating. A tripped point stays tripped for the life of the process. Never raises."""
    try:
        if _failures.get(anchor_id):
            with _breaker_lock:
                if anchor_id not in _tripped:
                    _failures.pop(anchor_id, None)
    except Exception:
        pass


def breaker_state() -> dict[str, Any]:
    """What the self-check script reads: the points and groups that stopped recording."""
    with _breaker_lock:
        return {
            "tripped_anchors": sorted(_tripped),
            "tripped_groups": sorted(_tripped_groups),
            "failures": dict(_failures),
        }


# ---------------------------------------------------------------- self-check records (G4, G5)

_selfcheck_lock = threading.Lock()
_selfcheck: deque[dict[str, Any]] = deque(maxlen=_SELFCHECK_KEPT)
_selfcheck_seen: set[str] = set()
_selfcheck_sink: Callable[[dict[str, Any]], None] | None = None


def set_selfcheck_sink(sink: Callable[..., None] | None) -> None:
    """Registration stub: the node package hands its self-check record sink here.

    The signature is the one `pd_diag_hooks.patchside` hands over: `sink(point, reason) -> None`, where a permanently
    in-place point reports a silent skip. Until it is registered the entries are kept in this process and can be read
    with selfcheck_records().
    """
    global _selfcheck_sink
    _selfcheck_sink = sink


def _default_state(event: str, fields: dict[str, Any]) -> bool:
    """Whether this entry only says that nothing is switched over: the state of an image without node files."""
    return event == "gate_read" and fields.get("source") == "default"


def _note(event: str, level: str = "info", **fields: Any) -> None:
    """One self-check entry. Never raises, and never writes the same event twice for the same point.

    `level` is "warn" for a state the lab has to see even in a deployment that writes nothing else: such an entry
    reaches the log whether or not the node package registered a sink for it.
    """
    try:
        entry = dict(fields, event=event)
        key = "%s/%s" % (event, fields.get("anchor_id") or fields.get("group") or "")
        with _selfcheck_lock:
            first = key not in _selfcheck_seen
            _selfcheck_seen.add(key)
            _selfcheck.append(entry)
        if level == "warn":
            if first:
                logger.warning("PD_DIAG_HOOKS gate %s", entry)
        sink = _selfcheck_sink
        if sink is not None:
            try:
                point = fields.get("anchor_id") or fields.get("group") or fields.get("reader") or "pd_diag_gate"
                sink(point, "%s %s" % (event, {name: value for name, value in fields.items() if name != "event"}))
                return
            except Exception:
                pass
        if level == "warn":
            return  # already written above
        # With no node files and nothing switched over, the image behaves as it did before the gate existed: the
        # entry is kept in this process and no line is written (audit 4-1).
        if first and not _default_state(event, fields):
            logger.info("PD_DIAG_HOOKS gate %s", entry)
    except Exception:
        pass


def note(event: str, **fields: Any) -> None:
    """A self-check entry from a call site: a point that did not install, a reader that stepped aside (G4)."""
    _note(event, **fields)


def selfcheck_records() -> tuple[dict[str, Any], ...]:
    with _selfcheck_lock:
        return tuple(_selfcheck)


def startup_line() -> str:
    """One line for the process's startup log, in the shape the PD_DIAG_STARTUP lines already use."""
    answer = hooked()
    ids = ",".join(sorted(answer.ids)) or "none"
    return "PD_DIAG_STARTUP hooked=%s source=%s" % (ids, answer.source)
