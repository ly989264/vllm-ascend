# SPDX-License-Identifier: Apache-2.0
"""PD_DIAG records of MooncakeConnectorV1 (kv_p2p/mooncake_connector.py): link, task and request_generation.

The connector calls the functions below at its timing points, each in a one- to three-line hook. They read the
values passed to them and set attributes or keys only on the objects passed: the receiving thread
(KVCacheRecvingThread), the scheduler side (MooncakeConnectorScheduler), the request metadata (ReqMeta) and
the dict queued for each receive task. Records are written through vllm.v1.metrics.pd_diagnostics.
"""

import contextlib
import threading
import time
from typing import Any

from vllm.v1.metrics import pd_diagnostics as diag

MAX_TRANSFER_NATIVE_CALLS = 64


def _pd_task(req_meta: dict[str, Any]) -> dict[str, Any] | None:
    """Diagnostics of a receive task; None when it was queued without them."""
    return req_meta.get("_pd_diag") or None


def _pd_record_stage(task: dict[str, Any], name: str, started: int, ended: int, failed: bool) -> None:
    metric = task["associated_stages"].setdefault(
        name, {"calls": 0, "duration_ns": 0, "exceptions": 0, "start_ns": started, "end_ns": ended, "status": "ok"}
    )
    metric["calls"] += 1
    metric["duration_ns"] += ended - started
    metric["end_ns"] = ended
    metric["exceptions"] += int(failed)
    if failed:
        metric["status"] = "exception"


@contextlib.contextmanager
def _pd_transfer_stage(req_meta: dict[str, Any], name: str):
    """Keep ancillary host timings within the owning receive task."""
    task = _pd_task(req_meta)
    if task is None:
        yield
        return
    started = time.monotonic_ns()
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        _pd_record_stage(task, name, started, time.monotonic_ns(), failed)


def _pd_stage_begin(req_meta: dict[str, Any], name: str) -> None:
    """Open an ancillary stage over a code block without re-indenting it."""
    task = _pd_task(req_meta)
    if task is not None:
        task.setdefault("open_stages", {})[name] = time.monotonic_ns()


def _pd_stage_end(req_meta: dict[str, Any], name: str | None = None, *, failed: bool) -> None:
    """Close one open stage, or with name=None every stage still open; the caller says whether it failed."""
    task = _pd_task(req_meta)
    if task is None:
        return
    open_stages = task.get("open_stages", {})
    ended = time.monotonic_ns()
    for key in [name] if name is not None else list(open_stages):
        started = open_stages.pop(key, None)
        if started is not None:
            _pd_record_stage(task, key, started, ended, failed)


def _pd_mark_request_done(req_meta: dict[str, Any]) -> None:
    """Note when the task tracker marked the request done: the end of the KV-load envelope. Never raises."""
    try:
        task = _pd_task(req_meta)
        if task is not None:
            task["request_done_ns"] = time.monotonic_ns()
    except Exception:
        pass


# Request-level fields left out at diagnostics level 1; the per-task records keep their own timings.
_PD_LEVEL2_REQUEST_FIELDS = (
    "task_max_queue_wait_ns",
    "task_max_meta_fetch_ns",
    "task_max_prepare_ns",
    "transfer_envelope_ns",
)


def _pd_diag_level() -> int:
    """This process's diagnostics level: pd_diagnostics.diag_level() when the vLLM patch has it, else 3.

    Only 1, 2 and 3 are levels; any other value, or any error, is 3. Call once at initialization and keep it.
    """
    try:
        level_of = getattr(diag, "diag_level", None)
        level = level_of() if callable(level_of) else 3
        return level if type(level) is int and level in (1, 2, 3) else 3
    except Exception:
        return 3


# ---------------------------------------------------------------- KVCacheRecvingThread


def _pd_add_request(
    receiver: Any,
    trans_info: dict[str, Any],
    request_id: str,
    remote_request_id: str,
    remote_engine_id: str,
    all_task_done: bool,
    pd_execution_id: str | None,
    pd_offset: int | None,
) -> None:
    """add_request: the identity and queue time of a receive task, and the request summary it counts towards."""
    context = diag.current()
    identity = {
        "request_id": request_id,
        "remote_request_id": remote_request_id,
        "remote_engine_id": remote_engine_id,
        "engine_id": receiver.local_engine_id,
        "connector_id": receiver.pd_connector_id,
        "task_id": diag.new_id("pd_transfer"),
        "execution_id": pd_execution_id if pd_execution_id is not None else context.get("execution_id"),
        "tp_rank": receiver.tp_rank,
        "dp_rank": receiver.vllm_config.parallel_config.data_parallel_rank,
        "direction": "read",
        "offset": pd_offset,
    }
    with receiver.request_task_counts_lock:
        summary = receiver.pd_request_tasks.get(request_id)
        if summary is None:
            summary = {
                "request_id": request_id,
                "tp_rank": receiver.tp_rank,
                "dp_rank": receiver.vllm_config.parallel_config.data_parallel_rank,
                "request_generation": diag.new_id("pd_request"),
                "pending_tasks": 0,
                "final_task_queued": False,
                "submitted_tasks": 0,
                "succeeded_tasks": 0,
                "failed_tasks": 0,
                "skipped_tasks": 0,
                "submitted_bytes": 0,
                "succeeded_bytes": 0,
                "failed_bytes": 0,
                "transfer_start_ns": None,
                "transfer_end_ns": None,
                "first_queued_ns": None,
                "request_done_ns": None,
                "task_max_queue_wait_ns": None,
                "task_max_meta_fetch_ns": None,
                "task_max_prepare_ns": None,
                "tracker_completed": False,
                "native_calls_dropped": 0,
            }
            receiver.pd_request_tasks[request_id] = summary
        summary["pending_tasks"] += 1
        summary["submitted_tasks"] += 1
        summary["final_task_queued"] |= all_task_done
        identity["request_generation"] = summary["request_generation"]
    trans_info["_pd_diag"] = {
        "identity": identity,
        "queued_ns": time.monotonic_ns(),
        "submitted_bytes": 0,
        "succeeded_bytes": 0,
        "failed_bytes": 0,
        "transfer_status": "not_submitted",
        "batch": diag.Batch("pd_transfer_summary", scope="task", **identity),
        "native_calls": [],
        "native_calls_dropped": 0,
        "associated_stages": {},
        "native_call_count": 0,
        "transfer_start_ns": None,
        "transfer_end_ns": None,
    }
    trans_info["_pd_diag"]["batch"].add_link("producer", request_id=remote_request_id, engine_id=remote_engine_id)


def _pd_mark_submitted(request_data: dict[str, Any]) -> None:
    """_submit_request: the moment the task is handed to its peer's queue."""
    if _pd_task(request_data) is not None:
        request_data["_pd_diag"]["submitted_ns"] = time.monotonic_ns()


def _pd_handle_request(receiver: Any, req_meta: dict[str, Any]) -> None:
    """_handle_request: run the original body (_handle_request_body) inside the task's diagnostics context."""
    outcome: dict[str, Any] = {"status": "interrupted", "error_type": None, "tracker_completed": False}
    task = _pd_task(req_meta)
    if task is None:
        receiver._handle_request_body(req_meta, outcome)
        return
    start_ns = time.monotonic_ns()
    with diag.scope(**task["identity"]), diag.collect(task["batch"]):
        task["batch"].update(
            start_ns=start_ns,
            queued_ns=task["queued_ns"],
            submitted_ns=task.get("submitted_ns"),
            queue_wait_ns=start_ns - task["queued_ns"],
            final_task=req_meta["all_task_done"],
        )
        try:
            receiver._handle_request_body(req_meta, outcome)
        except BaseException as exc:
            outcome["status"] = "cancelled" if type(exc).__name__ == "CancelledError" else "failed"
            outcome["error_type"] = type(exc).__name__
            raise
        finally:
            # A stage still open here was cut short by an exception that escaped the body; count it as
            # failed only when the task did not end as succeeded or skipped.
            _pd_receiver_finish_task(
                receiver,
                req_meta,
                outcome["status"],
                outcome["error_type"],
                start_ns,
                outcome["tracker_completed"],
                open_stage_failed=outcome["status"] not in ("succeeded", "skipped"),
            )


def _pd_set_outcome(outcome: dict[str, Any], status: str, exc: BaseException | None = None) -> None:
    """The task's status, and with exc the class name of the exception it failed with."""
    if exc is None:
        outcome["status"] = status
    else:
        outcome["status"], outcome["error_type"] = status, type(exc).__name__


def _pd_transfer_succeeded(req_meta: dict[str, Any], outcome: dict[str, Any]) -> None:
    """The transfer returned: succeeded, or skipped when it had nothing to read."""
    outcome["status"] = "succeeded"
    if (_pd_task(req_meta) or {}).get("transfer_status") in ("skipped", "no_work"):
        outcome["status"] = "skipped"


def _pd_transfer_failed(req_meta: dict[str, Any], outcome: dict[str, Any], exc: BaseException) -> None:
    """The transfer raised exc: close the stages it left open as failed, and mark the task failed."""
    _pd_stage_end(req_meta, failed=True)  # stages the transfer left open ended in this exception
    outcome["status"], outcome["error_type"] = "failed", type(exc).__name__


def _pd_tracker_completed(outcome: dict[str, Any], all_tasks_done: bool) -> None:
    """Whether this task was the one that completed its request in the task tracker."""
    outcome["tracker_completed"] = all_tasks_done


def _pd_transfer_status(req_meta: dict[str, Any], status: str) -> None:
    """An early return of the transfer: "skipped" (full prefix hit) or "no_work" (no read descriptors)."""
    if _pd_task(req_meta) is not None:
        req_meta["_pd_diag"]["transfer_status"] = status


def _pd_receiver_reformat_stage(receiver: Any, req_meta: dict[str, Any], request_id: str):
    """Time the post-pull reformat only when this request stashed reformat work."""
    with receiver.pending_reformat_lock:
        pending = bool(receiver.pending_reformat.get(request_id))
    return _pd_transfer_stage(req_meta, "reformat") if pending else contextlib.nullcontext()


def _pd_receiver_finish_task(
    receiver: Any,
    req_meta: dict[str, Any],
    status: str,
    error_type: str | None,
    start_ns: int,
    tracker_completed: bool,
    *,
    open_stage_failed: bool,
) -> None:
    """Write the task record, and the request summary after its last task.

    Runs in the finally block of _pd_handle_request: it must never raise, or it would replace the
    exception already propagating there.
    """
    try:
        _pd_stage_end(req_meta, failed=open_stage_failed)
        task = req_meta["_pd_diag"]
        end_ns = time.monotonic_ns()
        record = task["batch"]
        if not task["native_call_count"]:
            record.add_stage(
                "wait_for_transfer",
                calls=0,
                status=("skipped" if task["transfer_status"] in ("skipped", "no_work") else "unmeasured"),
            )
        record.finish(
            status=status,
            error_type=error_type,
            end_ns=end_ns,
            processing_duration_ns=end_ns - start_ns,
            timing_scope="task_processing_envelope",
            transfer_envelope_ns=(
                task["transfer_end_ns"] - task["transfer_start_ns"]
                if task["transfer_start_ns"] is not None
                else None
            ),
            transfer_timing_scope="native_read_envelope_not_call_sum",
            submitted_bytes=task["submitted_bytes"],
            succeeded_bytes=task["succeeded_bytes"],
            failed_bytes=task["failed_bytes"],
            transfer_status=task["transfer_status"],
            tracker_completed=tracker_completed,
            request_done_ns=task.get("request_done_ns"),
            native_calls=task["native_calls"],
            native_calls_limit=MAX_TRANSFER_NATIVE_CALLS,
            native_call_count=task["native_call_count"],
            native_calls_dropped=task["native_calls_dropped"],
            associated_stages=task["associated_stages"],
            incomplete=bool(task["native_calls_dropped"]),
            complete=not task["native_calls_dropped"],
        )
        completed = None
        with receiver.request_task_counts_lock:
            summary = receiver.pd_request_tasks.get(req_meta["request_id"])
            if summary is None:
                return
            summary["tracker_completed"] |= tracker_completed
            summary["pending_tasks"] -= 1
            result = status if status in ("succeeded", "skipped") else "failed"
            summary[f"{result}_tasks"] += 1
            for key in ("submitted_bytes", "succeeded_bytes", "failed_bytes"):
                summary[key] += task[key]
            summary["native_calls_dropped"] += task["native_calls_dropped"]
            # Envelope ends and per-task maxima, merged under the same lock as the counts above.
            if summary["first_queued_ns"] is None or task["queued_ns"] < summary["first_queued_ns"]:
                summary["first_queued_ns"] = task["queued_ns"]
            if task.get("request_done_ns") is not None:
                summary["request_done_ns"] = task["request_done_ns"]
            if receiver.pd_diag_level >= 2:
                stages = task["associated_stages"]
                for key, value in (
                    ("task_max_queue_wait_ns", start_ns - task["queued_ns"]),
                    ("task_max_meta_fetch_ns", (stages.get("meta_fetch") or {}).get("duration_ns")),
                    ("task_max_prepare_ns", (stages.get("prepare") or {}).get("duration_ns")),
                ):
                    if value is not None and (summary[key] is None or value > summary[key]):
                        summary[key] = value
            if summary["pending_tasks"] == 0 and summary["final_task_queued"]:
                completed = receiver.pd_request_tasks.pop(req_meta["request_id"])
        if completed is not None:
            request_status = (
                "failed"
                if completed["failed_tasks"]
                else ("skipped" if completed["skipped_tasks"] == completed["submitted_tasks"] else "succeeded")
            )
            # A request can span several executions and remote engines. Task events
            # carry those identities; do not attribute the whole request to the last.
            fields = dict(
                {
                    key: value
                    for key, value in completed.items()
                    if key not in ("transfer_start_ns", "transfer_end_ns", "first_queued_ns", "request_done_ns")
                },
                status=request_status,
                scope="request_generation",
                connector_id=receiver.pd_connector_id,
                engine_id=receiver.local_engine_id,
                remote_request_id=None,
                task_id=None,
                execution_id=None,
                observation_id=None,
                remote_engine_id=None,
                offset=None,
                transfer_envelope_ns=(
                    completed["transfer_end_ns"] - completed["transfer_start_ns"]
                    if completed["transfer_start_ns"] is not None
                    else None
                ),
                timing_scope="native_read_envelope_not_task_sum_or_pure_wait",
                kv_load_envelope_ns=(
                    completed["request_done_ns"] - completed["first_queued_ns"]
                    if completed["request_done_ns"] is not None and completed["first_queued_ns"] is not None
                    else None
                ),
                kv_load_timing_scope="first_task_queued_to_request_marked_done",
                complete=not completed["native_calls_dropped"],
                incomplete=bool(completed["native_calls_dropped"]),
            )
            if receiver.pd_diag_level < 2:
                for key in _PD_LEVEL2_REQUEST_FIELDS:
                    del fields[key]
            diag.emit("pd_transfer_summary", **fields)
    except Exception:
        pass


def _pd_receiver_transfer_batch(
    receiver: Any,
    req_meta: dict[str, Any],
    session_id: str,
    src_list: list[int],
    dst_list: list[int],
    length_list: list[int],
    req_start_time: float,
) -> int:
    """Observe one native batch without changing its return/exception behavior."""
    task = _pd_task(req_meta)
    if task is None:
        return receiver.engine.batch_transfer_sync_read(session_id, src_list, dst_list, length_list)
    submitted_bytes = sum(length_list)
    segments = len(length_list)
    task["submitted_bytes"] += submitted_bytes
    ret = None
    status = "failed"
    error_type = None
    native_tid = threading.get_native_id()
    start_wall_ns = time.time_ns()
    start_ns = time.monotonic_ns()
    try:
        ret = receiver.engine.batch_transfer_sync_read(session_id, src_list, dst_list, length_list)
        status = "failed" if ret < 0 else ("succeeded" if segments else "no_work")
        return ret
    except BaseException as exc:
        status = "cancelled" if type(exc).__name__ == "CancelledError" else "failed"
        error_type = type(exc).__name__
        raise
    finally:
        end_time = time.perf_counter()
        end_ns = time.monotonic_ns()
        end_wall_ns = time.time_ns()
        succeeded_bytes = submitted_bytes if status == "succeeded" else 0
        failed_bytes = submitted_bytes if status in ("failed", "cancelled") else 0
        task["succeeded_bytes"] += succeeded_bytes
        task["failed_bytes"] += failed_bytes
        task["transfer_status"] = status
        if task["transfer_start_ns"] is None:
            task["transfer_start_ns"] = start_ns
        task["transfer_end_ns"] = end_ns
        with receiver.request_task_counts_lock:
            summary = receiver.pd_request_tasks.get(req_meta["request_id"])
            if summary is not None and receiver.pd_diag_level >= 2:
                if summary["transfer_start_ns"] is None:
                    summary["transfer_start_ns"] = start_ns
                else:
                    summary["transfer_start_ns"] = min(summary["transfer_start_ns"], start_ns)
                summary["transfer_end_ns"] = max(summary["transfer_end_ns"] or end_ns, end_ns)
        task["native_call_count"] += 1
        task["batch"].add_stage(
            "wait_for_transfer",
            start_ns=start_ns,
            end_ns=end_ns,
            status=status,
            exceptions=int(error_type is not None),
            completion="native_read_return",
        )
        if len(task["native_calls"]) < MAX_TRANSFER_NATIVE_CALLS:
            local = time.localtime(start_wall_ns // 1_000_000_000)
            offset = getattr(local, "tm_gmtoff", -(time.altzone if local.tm_isdst > 0 else time.timezone))
            task["native_calls"].append(
                {
                    "call_id": diag.new_id("pd_read"),
                    "operation": "batch_transfer_sync_read",
                    "native_tid": native_tid,
                    "session_id": session_id,
                    "status": status,
                    "error_type": error_type,
                    "native_return": ret,
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_ns": end_ns - start_ns,
                    "start_wall_ns": start_wall_ns,
                    "end_wall_ns": end_wall_ns,
                    "wall_utc_offset_seconds": offset,
                    "transfer_scope_duration_ns": int((end_time - req_start_time) * 1_000_000_000),
                    "transfer_scope": "original_prepare_and_native_read",
                    "submitted_bytes": submitted_bytes,
                    "succeeded_bytes": succeeded_bytes,
                    "failed_bytes": failed_bytes,
                    "submitted_segments": segments,
                    "result_scope": "native_batch",
                    "per_segment_status": "unavailable",
                    "byte_semantics": "submitted_lengths_by_batch_status_not_wire_bytes",
                }
            )
        else:
            task["native_calls_dropped"] += 1


# ---------------------------------------------------------------- MooncakeConnectorScheduler


def _pd_consumer_link(scheduler: Any, meta: Any, req_id: str, scheduler_output: Any) -> None:
    """build_connector_meta (D): map request req_id to this step's execution and to its producer request."""
    try:  # diagnostics must never break scheduling
        req_meta = meta.requests[req_id]
        req_meta.pd_execution_id = getattr(scheduler_output, "pd_execution_id", None)
        link = diag.Batch(
            "pd_transfer_summary",
            scope="link",
            request_id=req_id,
            execution_id=req_meta.pd_execution_id,
            engine_id=scheduler.engine_id,
            dp_rank=scheduler.vllm_config.parallel_config.data_parallel_rank,
            transfer_role="consumer",
        )
        link.add_link("producer", request_id=req_meta.remote_request_id, engine_id=req_meta.remote_engine_id)
        link.finish(status="linked", complete=True, incomplete=False)
    except Exception:
        pass


def _pd_producer_offer(scheduler: Any, request: Any, delay_free_blocks: bool) -> None:
    """request_finished (P): the request offered to D."""
    try:  # diagnostics must never break scheduling
        offer = diag.Batch(
            "pd_transfer_summary",
            scope="link",
            request_id=request.request_id,
            engine_id=scheduler.engine_id,
            transfer_role="producer",
            dp_rank=scheduler.vllm_config.parallel_config.data_parallel_rank,
            delayed_free=delay_free_blocks,
        )
        offer.add_link("producer", request_id=request.request_id, engine_id=scheduler.engine_id)
        offer.finish(status="offered", complete=True, incomplete=False)
    except Exception:
        pass
