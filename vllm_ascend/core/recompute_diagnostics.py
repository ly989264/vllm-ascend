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

queue_transition = pd_hooks.request.queue_transition
lookup = pd_hooks.scheduler.lookup


def schedule_scope(schedule):
    """Decorator of RecomputeScheduler.schedule: vLLM's scheduler record around the whole call."""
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
    pd_hooks.scheduler.after_schedule(
        scheduler,
        num_scheduled_tokens,
        scheduled_spec_decode_tokens,
        scheduler_output,
        preempted_reqs,
        total_num_scheduled_tokens,
    )
