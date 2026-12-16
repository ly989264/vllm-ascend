# SPDX-License-Identifier: Apache-2.0
"""PD_DIAG records of the Mooncake hybrid connector (kv_p2p/mooncake_hybrid_connector.py): link, task and
request_generation.

The connector imports this module as pd_diag and calls the functions below at its timing points, each in a
one-line hook, or as the decorator of KVCacheRecvingThread._handle_request. They read the values passed to
them and set attributes or keys only on the objects passed: the receiving thread (KVCacheRecvingThread),
the scheduler side (MooncakeConnectorScheduler), the request metadata (ReqMeta) and the dict queued for each
receive task. Records are written through vllm.v1.metrics.pd_diagnostics; the per-task record is written about
one second after its task ends by the daemon thread pd_task_record_writer (see _TASK_WRITE_DELAY_S).
"""

import atexit
import contextlib
import functools
import sys
import threading
import time
from collections import deque
from typing import Any

from vllm.v1.metrics import pd_diagnostics as diag

from vllm_ascend import pd_diag_gate as gate

# The two anchors of this file that a node-side wrapper point can take over, asked of pd_diag_gate before the patch
# records them. The remaining anchors of this file (-08..-18) stay in place permanently; they only read the state of
# the request-task coupling group, so they step aside with that group's breaker instead (see _pd_task).
_ANCHOR_QUEUE = "mooncake_hybrid_connector-04"  # the receive task's identity and queue time
_ANCHOR_SCOPE = "mooncake_hybrid_connector-05"  # the task scope around _handle_request
_ANCHOR_DONE = "mooncake_hybrid_connector-08"
_ANCHOR_SUCCEEDED = "mooncake_hybrid_connector-06"
_ANCHOR_RAISED = "mooncake_hybrid_connector-07"
_ANCHOR_LINK = "mooncake_hybrid_connector-19"  # the end of the KV-load envelope
_ANCHOR_NATIVE = "mooncake_hybrid_connector-13"  # the native batch read, with -18 on the other path


def set_bypass_query(query: Any) -> None:
    """Registration stub of `pd_diag_hooks.patchside`: the node package's breaker, `query(point, group=None)`.

    The node files hand it to this module because the patch of this file is what the node package knows by name; the
    state it governs is kept in pd_diag_gate, which every gated point of this repository asks, so it is forwarded
    there (C35). Never raises: the process starts whether or not node files are present.
    """
    try:
        gate.set_bypass_query(query)
    except Exception:
        pass


def set_selfcheck_sink(sink: Any) -> None:
    """Registration stub of `pd_diag_hooks.patchside`: its self-check sink, `sink(point, reason)`. Forwarded as
    above, so a silent skip of a permanently in-place point appears in the hooking self-check record."""
    try:
        gate.set_selfcheck_sink(sink)
    except Exception:
        pass

MAX_TRANSFER_NATIVE_CALLS = 64
# The per-task record (pd_transfer_summary, scope task) is written this long after the task ends, by one daemon
# thread instead of the receiving thread, far inside the node filter's hold of candidate values (120 s). The
# receiving side runs on a pool of up to 32 threads, so enqueueing is thread-safe. A full queue writes its oldest
# record at once on the enqueueing thread; at process exit the rest is written, for at most _TASK_EXIT_WAIT_S.
_TASK_WRITE_DELAY_S = 1.0
_TASK_WRITE_QUEUE_MAX = 4096
_TASK_EXIT_WAIT_S = 5.0
_task_writes: deque = deque()
_task_writes_cv = threading.Condition()
_task_writer: threading.Thread | None = None
_task_exit_registered = False


def _finish_later(record: Any, fields: dict[str, Any]) -> None:
    global _task_writer, _task_exit_registered
    overflow = None
    with _task_writes_cv:
        if _task_writer is None or not _task_writer.is_alive():
            _task_writer = threading.Thread(target=_write_tasks, name="pd_task_record_writer", daemon=True)
            _task_writer.start()
        if not _task_exit_registered:
            atexit.register(_write_all_tasks)
            _task_exit_registered = True
        if len(_task_writes) >= _TASK_WRITE_QUEUE_MAX:
            overflow = _task_writes.popleft()
        _task_writes.append((time.monotonic() + _TASK_WRITE_DELAY_S, record, fields))
        _task_writes_cv.notify()
    if overflow is not None:
        _finish_now(overflow[1], overflow[2])


def _finish_now(record: Any, fields: dict[str, Any]) -> None:
    try:
        record.finish(**fields)
    except Exception:
        pass


def _write_tasks() -> None:
    while True:
        with _task_writes_cv:
            while not _task_writes:
                _task_writes_cv.wait()
            due, record, fields = _task_writes[0]
            wait = due - time.monotonic()
            if wait > 0:
                _task_writes_cv.wait(wait)
                continue
            _task_writes.popleft()
        _finish_now(record, fields)


def _write_all_tasks() -> None:
    """Process exit: write what is still queued, oldest first, until the queue is empty or the time is up."""
    deadline = time.monotonic() + _TASK_EXIT_WAIT_S
    while time.monotonic() < deadline:
        if not _task_writes_cv.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return
        try:
            if not _task_writes:
                return
            _, record, fields = _task_writes.popleft()
        finally:
            _task_writes_cv.release()
        _finish_now(record, fields)


def _receiver_level(receiver: Any) -> int:
    """This receiving thread's diagnostics level: what the queueing point wrote on it, else this process's own.

    With the queueing point recorded on the node side the attribute may not be there; falling back to the highest
    level would write the request fields that PD_DIAG_LEVEL=1 leaves out, so the process's own level is read instead
    (audit 4-2).
    """
    level = getattr(receiver, "pd_diag_level", None)
    return level if type(level) is int and level in (1, 2, 3) else _pd_diag_level()


def _drop_request_tasks(receiver: Any, reader: str) -> None:
    """Drop the request summaries a tripped group left behind, under the lock that guards them.

    A bypassed task writes no record and never reaches the path that takes its request out of the table, so the
    entries in flight at the moment the breaker tripped would stay there for the life of the thread (audit 1-8).
    Never raises.
    """
    try:
        summaries = getattr(receiver, "pd_request_tasks", None)
        if not summaries:
            return
        with receiver.request_task_counts_lock:
            dropped = len(summaries)
            summaries.clear()
        gate.note("reader_bypassed", group=gate.GROUP_HYBRID_REQUEST_TASKS, reader=reader, dropped=dropped)
    except Exception:
        pass


def _pd_task(req_meta: dict[str, Any], reader: str) -> dict[str, Any] | None:
    """Diagnostics of a receive task; None when it was queued without them.

    Also None once the breaker of the request-task coupling group has tripped: `reader` then steps aside silently and
    leaves one self-check entry (C35). Every caller treats None as "record nothing" and still does, unchanged, the
    work it observes.
    """
    if gate.bypassed_group(gate.GROUP_HYBRID_REQUEST_TASKS):
        gate.note("reader_bypassed", group=gate.GROUP_HYBRID_REQUEST_TASKS, reader=reader)
        if isinstance(req_meta, dict):
            req_meta.pop("_pd_diag", None)  # the task's own state goes with it, so nothing is left half written
        return None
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


def stage_begin(req_meta: dict[str, Any], name: str) -> None:
    """Open an ancillary stage over a code block without re-indenting it."""
    task = _pd_task(req_meta, "stage_begin")
    if task is not None:
        task.setdefault("open_stages", {})[name] = time.monotonic_ns()


def stage_end(req_meta: dict[str, Any], name: str | None = None, *, failed: bool) -> None:
    """Close one open stage, or with name=None every stage still open; the caller says whether it failed."""
    task = _pd_task(req_meta, "stage_end")
    if task is None:
        return
    open_stages = task.get("open_stages", {})
    ended = time.monotonic_ns()
    for key in [name] if name is not None else list(open_stages):
        started = open_stages.pop(key, None)
        if started is not None:
            _pd_record_stage(task, key, started, ended, failed)


def mark_request_done(req_meta: dict[str, Any]) -> None:
    """Note when the task tracker marked the request done: the end of the KV-load envelope. Never raises."""
    try:
        task = _pd_task(req_meta, "mark_request_done")
        if task is not None:
            task["request_done_ns"] = time.monotonic_ns()
            gate.succeeded(_ANCHOR_DONE)
    except Exception as error:
        gate.failed(_ANCHOR_DONE, type(error).__name__)


# Request-level fields left out at diagnostics level 1; the per-task records keep their own timings.
_PD_LEVEL2_REQUEST_FIELDS = (
    "task_max_queue_wait_ns",
    "task_max_meta_fetch_ns",
    "task_max_prepare_ns",
    "transfer_envelope_ns",
)


def _pd_diag_level() -> int:
    """This process's diagnostics level: pd_diagnostics.diag_level().level when the vLLM patch has it, else 3.

    Only 1, 2 and 3 are levels; any other value, or any error, is 3. Call once at initialization and keep it.
    """
    try:
        level_of = getattr(diag, "diag_level", None)
        answer = level_of() if callable(level_of) else 3
        level = getattr(answer, "level", answer)  # the vLLM side answers with (level, source)
        return level if type(level) is int and level in (1, 2, 3) else 3
    except Exception:
        return 3


def _pd_requests(receiver: Any) -> dict[str, dict[str, Any]]:
    """The receiving thread's request summaries, created with its diagnostics level on first use.

    The caller holds receiver.request_task_counts_lock.
    """
    requests = getattr(receiver, "pd_request_tasks", None)
    if requests is None:
        receiver.pd_diag_level = _pd_diag_level()
        requests = receiver.pd_request_tasks = {}
    return requests


def request_tasks(receiver: Any) -> dict[str, dict[str, Any]]:
    """The one `pd_request_tasks` table of this receiving thread, for the node-side wrapper package.

    The wrapper and the patch left in this image share a single in-process state instance (C35): a wrapper that takes
    over a point of this group reaches the table through here instead of creating a parallel one of its own. The
    caller holds receiver.request_task_counts_lock, as _pd_requests requires.
    """
    return _pd_requests(receiver)


# ---------------------------------------------------------------- KVCacheRecvingThread


def _pd_blocks(trans_info: dict[str, Any]) -> int | None:
    """The KV blocks D receives for the request, all KV cache groups together (every task of a request carries the
    same local_block_ids); None when the shape is not a list of per-group block lists."""
    try:
        return sum(len(group) for group in trans_info.get("local_block_ids") or [])
    except TypeError:
        return None


def add_request(receiver: Any, trans_info: dict[str, Any], pd_execution_id: str | None) -> None:
    """add_request: the identity and queue time of a receive task, and the request summary it counts towards."""
    request_id = trans_info["request_id"]
    remote_request_id = trans_info["remote_request_id"]
    remote_engine_id = trans_info["remote_engine_id"]
    all_task_done = trans_info["all_task_done"]
    context = diag.current()
    identity = {
        "request_id": request_id,
        "remote_request_id": remote_request_id,
        "remote_engine_id": remote_engine_id,
        "engine_id": receiver.local_engine_id,
        "task_id": diag.new_id("pd_transfer"),
        "execution_id": pd_execution_id if pd_execution_id is not None else context.get("execution_id"),
        "tp_rank": receiver.tp_rank,
        "dp_rank": receiver.vllm_config.parallel_config.data_parallel_rank,
        "direction": "read",
    }
    with receiver.request_task_counts_lock:
        requests = _pd_requests(receiver)
        summary = requests.get(request_id)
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
                "kv_blocks": _pd_blocks(trans_info),
                "transfer_start_ns": None,
                "transfer_end_ns": None,
                "first_queued_ns": None,
                "request_done_ns": None,
                "task_max_queue_wait_ns": None,
                "task_max_meta_fetch_ns": None,
                "task_max_prepare_ns": None,
                "native_calls_dropped": 0,
            }
            requests[request_id] = summary
        summary["pending_tasks"] += 1
        summary["submitted_tasks"] += 1
        summary["final_task_queued"] |= all_task_done
        identity["request_generation"] = summary["request_generation"]
    try:
        trans_info["_pd_diag"] = {
            "identity": identity,
            "queued_ns": time.monotonic_ns(),
            "submitted_bytes": 0,
            "succeeded_bytes": 0,
            "failed_bytes": 0,
            "status": "interrupted",
            "error_type": None,
            "transfer_status": "not_submitted",
            "batch": diag.Batch("pd_transfer_summary", scope="task", **identity),
            "native_calls_dropped": 0,
            "associated_stages": {},
            "native_call_count": 0,
            "transfer_start_ns": None,
            "transfer_end_ns": None,
        }
        trans_info["_pd_diag"]["batch"].add_link("producer", request_id=remote_request_id, engine_id=remote_engine_id)
    except Exception:
        # The task runs without diagnostics: take it out of the request summary again, so that the summary
        # does not wait for it (the request then has no request_generation record when nothing else is pending).
        trans_info.pop("_pd_diag", None)
        with receiver.request_task_counts_lock:
            summary["pending_tasks"] -= 1
            summary["submitted_tasks"] -= 1
            if summary["pending_tasks"] <= 0 and (summary["final_task_queued"] or not summary["submitted_tasks"]):
                requests.pop(request_id, None)
        raise


def put_request(receiver: Any, pd_execution_id: str | None, put: Any):
    """add_request: put (request_queue.put) of the receive task's dict, after add_request has noted it.

    Once the node-side wrapper has taken this point over (mooncake_hybrid_connector-04) the put is returned
    untouched: the task is queued exactly as upstream queues it and only the wrapper notes it.
    """
    if not gate.records_in_patch(_ANCHOR_QUEUE):
        return put

    def queue(trans_info: dict[str, Any]) -> Any:
        try:  # diagnostics must never stop the task from being queued
            add_request(receiver, trans_info, pd_execution_id)
        except Exception:
            trans_info.pop("_pd_diag", None)
        return put(trans_info)

    return queue


def handle_request(func):
    """Decorator of KVCacheRecvingThread._handle_request: run it inside the task's diagnostics context.

    The task's status is kept in req_meta["_pd_diag"] (set_outcome, transfer_succeeded, transfer_failed). Once the
    node-side wrapper has taken this point over (mooncake_hybrid_connector-05) the scope is opened there instead and
    this decorator only calls through, so the task is never scoped twice.
    """

    @functools.wraps(func)
    def wrapper(receiver: Any, req_meta: dict[str, Any]) -> None:
        if gate.bypassed_group(gate.GROUP_HYBRID_REQUEST_TASKS):
            _drop_request_tasks(receiver, "handle_request")
            return func(receiver, req_meta)
        task = _pd_task(req_meta, "handle_request") if gate.records_in_patch(_ANCHOR_SCOPE) else None
        if task is None:
            return func(receiver, req_meta)
        start_ns = time.monotonic_ns()
        context = contextlib.ExitStack()
        try:  # an error here leaves fields out of the task record; the read runs and the task is finished as usual
            context.enter_context(diag.scope(**task["identity"]))
            context.enter_context(diag.collect(task["batch"]))
            task["batch"].update(
                start_ns=start_ns,
                queued_ns=task["queued_ns"],
                queue_wait_ns=start_ns - task["queued_ns"],
                final_task=req_meta["all_task_done"],
            )
        except Exception:
            pass
        with context:
            try:
                func(receiver, req_meta)
            except BaseException as exc:
                task["status"] = "cancelled" if type(exc).__name__ == "CancelledError" else "failed"
                task["error_type"] = type(exc).__name__
                raise
            finally:
                # A stage still open here was cut short by an exception that escaped the body; count it as
                # failed only when the task did not end as succeeded or skipped.
                _pd_receiver_finish_task(
                    receiver,
                    req_meta,
                    task["status"],
                    task["error_type"],
                    start_ns,
                    open_stage_failed=task["status"] not in ("succeeded", "skipped"),
                )

    return wrapper


def set_outcome(req_meta: dict[str, Any], status: str, exc: BaseException | None = None) -> None:
    """The task's status, and with exc the class name of the exception it failed with."""
    task = _pd_task(req_meta, "set_outcome")
    if task is None:
        return
    if exc is None:
        task["status"] = status
    else:
        task["status"], task["error_type"] = status, type(exc).__name__


def transfer_succeeded(req_meta: dict[str, Any]) -> None:
    """The transfer returned: succeeded, or skipped when it had nothing to read."""
    if not gate.records_in_patch(_ANCHOR_SUCCEEDED):
        return
    task = _pd_task(req_meta, "transfer_succeeded")
    if task is not None:
        task["status"] = "skipped" if task.get("transfer_status") in ("skipped", "no_work") else "succeeded"


def transfer_failed(req_meta: dict[str, Any], exc: BaseException) -> None:
    """The transfer raised exc: close the stages it left open as failed, and mark the task failed."""
    stage_end(req_meta, failed=True)  # stages the transfer left open ended in this exception
    set_outcome(req_meta, "failed", exc)


def transfer_raised(req_meta: dict[str, Any]) -> None:
    """In an except block around the transfer: transfer_failed with the exception being handled."""
    if not gate.records_in_patch(_ANCHOR_RAISED):
        return
    exc = sys.exc_info()[1]
    if exc is not None:
        transfer_failed(req_meta, exc)


def transfer_status(req_meta: dict[str, Any], status: str) -> None:
    """An early return of the transfer: "skipped" (full prefix hit) or "no_work" (no read descriptors)."""
    task = _pd_task(req_meta, "transfer_status")
    if task is not None:
        task["transfer_status"] = status


def _pd_receiver_finish_task(
    receiver: Any,
    req_meta: dict[str, Any],
    status: str,
    error_type: str | None,
    start_ns: int,
    *,
    open_stage_failed: bool,
) -> None:
    """Write the task record, and the request summary after its last task.

    Runs in the finally block of handle_request: it must never raise, or it would replace the
    exception already propagating there.
    """
    try:
        stage_end(req_meta, failed=open_stage_failed)
        task = req_meta["_pd_diag"]
        end_ns = time.monotonic_ns()
        record = task["batch"]
        if not task["native_call_count"]:
            record.add_stage(
                "wait_for_transfer",
                calls=0,
                status=("skipped" if task["transfer_status"] in ("skipped", "no_work") else "unmeasured"),
            )
        fields = dict(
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
            request_done_ns=task.get("request_done_ns"),
            native_calls_limit=MAX_TRANSFER_NATIVE_CALLS,
            native_call_count=task["native_call_count"],
            native_calls_dropped=task["native_calls_dropped"],
            associated_stages=task["associated_stages"],
            incomplete=bool(task["native_calls_dropped"]),
            complete=not task["native_calls_dropped"],
        )
        # The request counts below never depend on the hand-over: when the delayed writer cannot take the record
        # (e.g. its thread cannot be started), the record is written here at once.
        try:
            _finish_later(record, fields)
        except Exception:
            _finish_now(record, fields)
        completed = None
        with receiver.request_task_counts_lock:
            # The summary table and the level belong to the queueing point (-04): absent once that point records on
            # the node side or its breaker has tripped, and this task record then stands on its own.
            summaries = getattr(receiver, "pd_request_tasks", None)
            summary = summaries.get(req_meta["request_id"]) if summaries is not None else None
            if summary is None:
                return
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
            if _receiver_level(receiver) >= 2:
                stages = task["associated_stages"]
                for key, value in (
                    ("task_max_queue_wait_ns", start_ns - task["queued_ns"]),
                    ("task_max_meta_fetch_ns", (stages.get("meta_fetch") or {}).get("duration_ns")),
                    ("task_max_prepare_ns", (stages.get("prepare") or {}).get("duration_ns")),
                ):
                    if value is not None and (summary[key] is None or value > summary[key]):
                        summary[key] = value
            if summary["pending_tasks"] == 0 and summary["final_task_queued"]:
                completed = summaries.pop(req_meta["request_id"])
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
                engine_id=receiver.local_engine_id,
                remote_request_id=None,
                task_id=None,
                execution_id=None,
                observation_id=None,
                remote_engine_id=None,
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
            if _receiver_level(receiver) < 2:
                for key in _PD_LEVEL2_REQUEST_FIELDS:
                    del fields[key]
            diag.emit("pd_transfer_summary", **fields)
        gate.succeeded(_ANCHOR_SCOPE)
    except Exception as error:
        gate.failed(_ANCHOR_SCOPE, type(error).__name__)


def transfer_batch(
    receiver: Any,
    req_meta: dict[str, Any],
    session_id: str,
    src_list: list[int],
    dst_list: list[int],
    length_list: list[int],
    req_start_time: float,
) -> int:
    """Observe one native batch without changing its return/exception behavior."""
    task = _pd_task(req_meta, "transfer_batch")
    if task is None:
        return receiver.engine.batch_transfer_sync_read(session_id, src_list, dst_list, length_list)
    submitted_bytes = sum(length_list)
    segments = len(length_list)
    task["submitted_bytes"] += submitted_bytes
    ret = None
    status = "failed"
    error_type = None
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
        end_ns = time.monotonic_ns()
        try:  # diagnostics must never replace the read's return value or exception
            succeeded_bytes = submitted_bytes if status == "succeeded" else 0
            failed_bytes = submitted_bytes if status in ("failed", "cancelled") else 0
            task["succeeded_bytes"] += succeeded_bytes
            task["failed_bytes"] += failed_bytes
            task["transfer_status"] = status
            if task["transfer_start_ns"] is None:
                task["transfer_start_ns"] = start_ns
            task["transfer_end_ns"] = end_ns
            with receiver.request_task_counts_lock:
                # The summary table belongs to the queueing point (-04). With that point recorded on the node side,
                # or once the group's breaker has tripped, the table and the level may not be on the thread at all;
                # this reader then leaves the native read's own timings as the only record of the batch.
                summaries = getattr(receiver, "pd_request_tasks", None)
                summary = summaries.get(req_meta["request_id"]) if summaries is not None else None
                if summary is not None and _receiver_level(receiver) >= 2:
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
            gate.succeeded(_ANCHOR_NATIVE)
        except Exception as error:
            gate.failed(_ANCHOR_NATIVE, type(error).__name__)


# ---------------------------------------------------------------- MooncakeConnectorScheduler


def consumer_link(scheduler: Any, meta: Any, req_id: str, scheduler_output: Any) -> None:
    """build_connector_meta (D): map request req_id to this step's execution and to its producer request."""
    try:  # diagnostics must never break scheduling
        req_meta = meta.requests[req_id]
        # The execution id travels with the request to the worker side, which reads it whichever side records the
        # link, so it is set before the gate is asked -- the same treatment the thread's _fatal_error gets.
        req_meta.pd_execution_id = getattr(scheduler_output, "pd_execution_id", None)
        if not gate.records_in_patch(_ANCHOR_LINK):
            return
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
