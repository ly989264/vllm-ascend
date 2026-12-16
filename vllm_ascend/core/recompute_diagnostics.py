"""[PD_DIAG] scheduler record of RecomputeScheduler, for the hooks in recompute_scheduler.py.

RecomputeScheduler has its own schedule() body and never runs vLLM's, so the scheduler record that vLLM's
Scheduler.schedule() writes would be missing on a decode node. recompute_scheduler.py decorates its schedule() with
schedule_scope(), which opens that record around the whole call as vLLM's own Scheduler.schedule() has it, and calls
vLLM's scheduler hooks at the places where vLLM's Scheduler calls them: the queue transition of a request that
becomes a candidate, the external KV lookup, the step's execution id and the scheduled requests.
"""

from __future__ import annotations

import types
from functools import wraps
from typing import Any

from vllm.v1.metrics import pd_hooks

from vllm_ascend import pd_diag_gate as gate

#: The anchors of recompute_scheduler.py that a node-side wrapper can take over in the first phase. Each helper of
#: this module asks the gate for its own anchor, so that exactly one side records the call (C35); the one helper
#: that is not asked is `queue_transition`, which recompute_scheduler-03 keeps in place for good.
_ANCHOR_SCOPE = "recompute_scheduler-02"
_ANCHOR_LOOKUP = "recompute_scheduler-04"
_ANCHOR_SCHEDULED = "recompute_scheduler-06"

queue_transition = pd_hooks.request.queue_transition


def _lookup_counters(sched: Any) -> None:
    """Give the scheduler the two counters the timed lookup adds to, if nothing has yet.

    `_pd_external_lookup_ns` and `_pd_external_lookup_calls` are state this scheduler carries, not a record: vLLM's
    step record creates them when it opens, and RecomputeScheduler reaches that record only through
    `schedule_scope`. With recompute_scheduler-02 recorded on the node side the method is not decorated here at all,
    so the lookup that is still in place here would be the first to touch them (audit P1-NEW-1). Seeding them is
    this side's half of the same fix the vLLM side made in init_decode; a scheduler that already has them keeps its
    values, so nothing is ever reset mid-step.
    """
    if not hasattr(sched, "_pd_external_lookup_ns"):
        sched._pd_external_lookup_ns = 0
    if not hasattr(sched, "_pd_external_lookup_calls"):
        sched._pd_external_lookup_calls = 0


def lookup(sched: Any, get_num_new_matched_tokens: Any) -> Any:
    """`lookup(self, connector.get_num_new_matched_tokens)(...)`: one external KV lookup, timed.

    Handed over, the call is returned as it is, so the lookup runs exactly as it would without diagnostics.
    """
    if not gate.records_in_patch(_ANCHOR_LOOKUP):
        return get_num_new_matched_tokens
    _lookup_counters(sched)
    return pd_hooks.scheduler.lookup(sched, get_num_new_matched_tokens)


def schedule_scope(schedule):
    """Decorator of RecomputeScheduler.schedule: vLLM's scheduler record around the whole call."""
    if not gate.records_in_patch(_ANCHOR_SCOPE):
        return schedule  # the node-side wrapper opens the record around the same call
    scope = getattr(pd_hooks.scheduler, "schedule_scope", None)
    if scope is not None:
        return scope(schedule)

    # A vLLM patch whose hook is schedule(sched, throttle_prefills), running sched._schedule() as the body.
    @wraps(schedule)
    def scoped(self, throttle_prefills: bool = False):
        self._schedule = types.MethodType(schedule, self)
        return pd_hooks.scheduler.schedule(self, throttle_prefills)

    return scoped


def execution_id() -> Any:
    """The execution id of the step being scheduled."""
    return pd_hooks.diag.current().get("execution_id")


def scheduled(
    scheduler: Any,
    scheduler_output: Any,
    num_scheduled_tokens: dict[str, int],
    scheduled_spec_decode_tokens: dict[str, list[int]],
    total_num_scheduled_tokens: int,
    preempted_reqs: list[Any],
) -> None:
    """After the scheduler output is built, before _update_after_schedule(): vLLM's after_schedule hook."""
    if not gate.records_in_patch(_ANCHOR_SCHEDULED):
        return
    pd_hooks.scheduler.after_schedule(
        scheduler,
        num_scheduled_tokens,
        scheduled_spec_decode_tokens,
        scheduler_output,
        preempted_reqs,
        total_num_scheduled_tokens,
    )
