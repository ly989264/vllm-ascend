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
wrapper point of the plugin package, `contract_id` names a contract assertion. Call sites here pass their own
`anchor_id`; the table below maps it to the `hook_id` that would replace it, and PD_DIAG_HOOKED holds `hook_id`s and
group ids, never anchor ids.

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
BREAKER_LIMIT = 5  # consecutive failures at one point before it stops recording (G5); the plugin package's
#                    pd_diag_hooks.breaker.FAILURE_THRESHOLD holds the same number
_SELFCHECK_KEPT = 256

# A token of PD_DIAG_HOOKED: a hook id such as "kv_transfer-02", or a group id such as "group:pool_pending".
_TOKEN = re.compile(r"\A[A-Za-z0-9_.:-]+\Z")

# The coupling groups of this repository (C34 group 5): the two pending tables, each a smallest unit of migration.
# A group moves as a whole, so naming any one member in PD_DIAG_HOOKED moves all of them.
GROUP_POOL_PENDING = GROUP_PREFIX + "pool_pending"
GROUP_HYBRID_REQUEST_TASKS = GROUP_PREFIX + "hybrid_request_tasks"

_GROUP_MEMBERS: dict[str, tuple[str, ...]] = {
    # Pool `_diagnostic_pending`, keyed by id(request): entry, exit and cleanup.
    GROUP_POOL_PENDING: ("kv_transfer-02", "kv_transfer-03", "kv_transfer-04", "kv_transfer-06"),
    # Hybrid `pd_request_tasks`, keyed by request id: the producer and the paths that take entries out of it.
    GROUP_HYBRID_REQUEST_TASKS: (
        "mooncake_hybrid_connector-04",
        "mooncake_hybrid_connector-05",
        "mooncake_hybrid_connector-13",
        "mooncake_hybrid_connector-18",
    ),
}

_GROUP_OF_HOOK: dict[str, str] = {
    hook: group for group, members in _GROUP_MEMBERS.items() for hook in members
}

# C34 numbers the coupling groups; its group 5 is the two pending tables together, one on each side of this
# repository. A list written with that number names both groups of this module.
_GROUP_ALIASES: dict[str, tuple[str, ...]] = {
    "group-5": (GROUP_POOL_PENDING, GROUP_HYBRID_REQUEST_TASKS),
}

# anchor_id -> hook_id, for the anchors a wrapper point can take over. An anchor that is absent from this table has
# no wrapper counterpart -- the permanently in-place points -- so the patch always records it.
# Batch 0 fills in the minimal set batch 0 is verified against; the remaining anchors join it in each batch's stage A.
_HOOK_OF_ANCHOR: dict[str, str] = {
    "kv_transfer-02": "kv_transfer-02",
    "kv_transfer-03": "kv_transfer-03",
    "kv_transfer-04": "kv_transfer-04",
    "kv_transfer-06": "kv_transfer-06",
    "mooncake_hybrid_connector-04": "mooncake_hybrid_connector-04",
    "mooncake_hybrid_connector-05": "mooncake_hybrid_connector-05",
}

# A point that only reads state a coupling group produces is not a member of that group (C34: a one-way read of state
# that stays is no reason to keep a point in place), but it must step aside when the group's breaker trips.
_READS_GROUP: dict[str, str] = {
    "mooncake_hybrid_connector-%02d" % number: GROUP_HYBRID_REQUEST_TASKS for number in range(8, 19)
}


class Hooked(NamedTuple):
    """What PD_DIAG_HOOKED named: the hook ids the wrapper records, and where the value came from."""

    ids: frozenset[str]
    source: str  # "default" (unset or empty), "env", "invalid"
    partial_groups: tuple[str, ...] = ()  # groups the value named only part of, closed over by this module


def parse_hooked(raw: str | None) -> Hooked:
    """PD_DIAG_HOOKED to the set of hook ids the wrapper records.

    Unset or empty: nothing, "default". A comma-separated list of hook ids and group ids: those ids with every
    coupling group closed over, "env"; surrounding blanks of a token are dropped, the way VLLM_PD_DEVICE_STAGES
    already reads a list. Anything else (a token with a space or any other character outside the set, or a value
    with no token at all): nothing, "invalid" -- every point stays with the patch.
    """
    if raw is None or raw.strip() == "":
        return Hooked(frozenset(), "default")
    tokens = [part.strip() for part in raw.split(",")]
    tokens = [token for token in tokens if token != ""]
    if not tokens or any(_TOKEN.match(token) is None for token in tokens):
        return Hooked(frozenset(), "invalid")
    named = set(tokens)
    for alias, groups in _GROUP_ALIASES.items():
        if alias in named:
            named.update(groups)
    ids: set[str] = set(named)
    partial: list[str] = []
    for group, members in _GROUP_MEMBERS.items():
        if group in named:
            ids.update(members)
        elif any(member in named for member in members):
            # Half a coupling group on each side would leave its table silently empty or doubly written (R4), so the
            # group is closed over here -- its own id included, so that asking by group answers the same -- and the
            # self-check record says the value named only part of it.
            ids.update(members)
            ids.add(group)
            partial.append(group)
    return Hooked(frozenset(ids), "env", tuple(sorted(partial)))


_hooked_read: list[Hooked] = []
_hooked_lock = threading.Lock()


def hooked() -> Hooked:
    """What this process runs with, read from the environment on first use and kept for its life."""
    if not _hooked_read:
        with _hooked_lock:
            if not _hooked_read:
                answer = parse_hooked(os.environ.get(ENV_HOOKED))
                _hooked_read.append(answer)
                _note(
                    "gate_read",
                    source=answer.source,
                    hook_ids=sorted(answer.ids),
                    partial_groups=list(answer.partial_groups),
                )
    return _hooked_read[0]


def records_in_patch(anchor_id: str) -> bool:
    """True when the patch in this image records this anchor, False when the node-side wrapper does.

    Exactly one side records a point at any moment. The list may name the point by its anchor id or by the hook id
    that replaces it; either takes the point over, as on the vLLM side. Never raises: anything unexpected leaves the
    point with the patch, which is the behaviour the image had before the gate existed.
    """
    try:
        hook_id = _HOOK_OF_ANCHOR.get(anchor_id)
        if hook_id is None:
            return True
        ids = hooked().ids
        return anchor_id not in ids and hook_id not in ids
    except Exception:
        return True


def point_hooked(hook_id: str | None = None, anchor_id: str | None = None, group: str | None = None) -> bool:
    """Whether the node-side wrapper records the point these identifiers name: the question in the wording the
    plugin package (`pd_diag_hooks.is_hooked`) and the vLLM side (`pd_diagnostics.point_hooked`) use.

    Any one of the three being named in the list takes the point over. Never raises: anything unexpected answers
    False, leaving the point with the patch.
    """
    try:
        ids = hooked().ids
        return any(name is not None and name in ids for name in (hook_id, anchor_id, group))
    except Exception:
        return False


def records_in_patch_group(group_id: str) -> bool:
    """True when the patch in this image records the points of this coupling group.

    A coupling group switches as a whole (C34), so the answer holds for every member; a shared helper that several
    members of one group reach asks this instead of naming one of them.
    """
    try:
        ids = hooked().ids
        return not any(member in ids for member in _GROUP_MEMBERS.get(group_id, ()))
    except Exception:
        return True


def hook_of(anchor_id: str) -> str | None:
    """The wrapper point that can take this anchor over, or None for a permanently in-place point."""
    return _HOOK_OF_ANCHOR.get(anchor_id)


def group_of(anchor_id: str) -> str | None:
    """The coupling group this anchor belongs to, or the one it reads from; None when it touches neither."""
    hook_id = _HOOK_OF_ANCHOR.get(anchor_id, anchor_id)
    return _GROUP_OF_HOOK.get(hook_id) or _READS_GROUP.get(anchor_id)


# ---------------------------------------------------------------- circuit breaker (G5) and its group bypass (C35)

_breaker_lock = threading.Lock()
_failures: dict[str, int] = {}
_tripped: set[str] = set()
_tripped_groups: set[str] = set()
_bypass_query: Callable[[str], bool] | None = None


def set_bypass_query(query: Callable[[str], bool] | None) -> None:
    """The plugin package registers its own breaker here, so both sides step aside at the same moment.

    The query takes an anchor id and answers whether that point must not record. It is asked before this module's own
    state; an error in it is treated as "not tripped".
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
                if query(anchor_id):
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
            return bool(query(group_id))
        except Exception:
            return False
    except Exception:
        return False


def failed(anchor_id: str, reason: str) -> None:
    """One failure of the diagnostics at this point. BREAKER_LIMIT in a row stop it recording (G5), and with it the
    coupling group it produces or reads state for (C35). Never raises."""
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
    """The diagnostics at this point ran: the run of consecutive failures ends. A tripped point stays tripped for the
    life of the process. Never raises."""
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


def set_selfcheck_sink(sink: Callable[[dict[str, Any]], None] | None) -> None:
    """The plugin package registers its self-check record sink here; until it does, records are kept in this process
    and can be read with selfcheck_records()."""
    global _selfcheck_sink
    _selfcheck_sink = sink


def _note(event: str, **fields: Any) -> None:
    """One self-check entry. Never raises, and never writes the same event twice for the same point."""
    try:
        entry = dict(fields, event=event)
        key = "%s/%s" % (event, fields.get("anchor_id") or fields.get("group") or "")
        with _selfcheck_lock:
            first = key not in _selfcheck_seen
            _selfcheck_seen.add(key)
            _selfcheck.append(entry)
        sink = _selfcheck_sink
        if sink is not None:
            try:
                sink(entry)
                return
            except Exception:
                pass
        if first:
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
