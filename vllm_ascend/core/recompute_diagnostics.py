"""[PD_DIAG] scheduler record of RecomputeScheduler, for the hooks in recompute_scheduler.py.

RecomputeScheduler has its own schedule() body and never runs vLLM's, so the scheduler record that vLLM's
Scheduler.schedule() writes would be missing on a decode node. recompute_scheduler.py runs its body as _schedule()
under vLLM's own Scheduler.schedule() (which opens the record), and calls the hooks below at the places where vLLM's
Scheduler fills the record in: the external KV lookup stage, the step's execution id, and the scheduled members.
Each hook reads what its call site passes and at most sets attributes on the objects passed.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any

from vllm.v1.metrics import pd_diagnostics as diag


def execution_id() -> Any:
    """The execution id of the step being scheduled."""
    return diag.current().get("execution_id")


@contextmanager
def external_lookup(scheduler: Any):
    """Around connector.get_num_new_matched_tokens(): the scheduler record's "lookup" stage and the scheduler's
    lookup counters."""
    lookup_start = time.monotonic_ns()
    lookup_status = "ok"
    lookup_error = None
    try:
        yield
    except BaseException as exc:
        lookup_status = (
            "cancelled"
            if isinstance(exc, (KeyboardInterrupt, GeneratorExit))
            or type(exc).__name__ == "CancelledError"
            else "error"
        )
        lookup_error = type(exc).__name__
        raise
    finally:
        lookup_end = time.monotonic_ns()
        scheduler._pd_external_lookup_ns += lookup_end - lookup_start
        scheduler._pd_external_lookup_calls += 1
        diag.current_batch().add_stage(
            "lookup",
            start_ns=lookup_start,
            end_ns=lookup_end,
            status=lookup_status,
            error_type=lookup_error,
        )


def scheduled(
    scheduler: Any,
    scheduler_output: Any,
    num_scheduled_tokens: dict[str, int],
    scheduled_spec_decode_tokens: dict[str, list[int]],
    total_num_scheduled_tokens: int,
    preempted_reqs: list[Any],
) -> None:
    """After the scheduler output is built, before _update_after_schedule(): each scheduled request's execution
    count, and the step's members, onto the scheduler record."""
    members = []
    for request_id, scheduled_tokens in num_scheduled_tokens.items():
        request = scheduler.requests[request_id]
        request.pd_execution_id = scheduler_output.pd_execution_id
        request.pd_executions += 1
        if scheduled_tokens > 0 and request.num_computed_tokens >= request.num_prompt_tokens:
            request.pd_decode_steps += 1
        members.append(
            {
                "request_id": request_id,
                "observation_id": request.pd_identity.get("observation_id"),
                "engine_id": scheduler._pd_engine_id,
                "scheduled_tokens": scheduled_tokens,
                "num_computed_tokens_before": request.num_computed_tokens,
                "num_output_tokens": request.num_output_tokens,
                "num_prompt_tokens": request.num_prompt_tokens,
                "num_tokens": request.num_tokens,
                "is_prefill_chunk": (
                    request.num_computed_tokens + scheduled_tokens
                    < request.num_tokens + request.num_output_placeholders
                ),
                "prefill_tokens_remaining_before": max(
                    request.num_prompt_tokens - request.num_computed_tokens, 0
                ),
                "num_spec_tokens": len(scheduled_spec_decode_tokens.get(request_id, ())),
                "execution_participation": request.pd_executions,
            }
        )
    diag.current_batch().update(
        request_ids=list(num_scheduled_tokens),
        members=members,
        no_forward=total_num_scheduled_tokens == 0,
        finished_request_ids=list(scheduler_output.finished_req_ids),
        preempted_request_ids=[request.request_id for request in preempted_reqs],
    )
