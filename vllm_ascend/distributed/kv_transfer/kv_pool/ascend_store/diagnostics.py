"""Host-only, task-scoped observations for the existing Pool transfer work."""

from __future__ import annotations

import contextvars
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from inspect import signature
from typing import Any

from vllm.v1.metrics import pd_diagnostics as diag

MAX_MEMBERS = 128
MAX_NATIVE_CALLS = 64
MAX_COMPLETIONS = 128
_RETAINED_STAGES = frozenset(("build_key", "lookup", "prepare", "sync", "put"))
_ID_FIELDS = (
    "execution_id",
    "observation_id",
    "remote_request_id",
    "remote_engine_id",
    "dp_rank",
    "pp_rank",
    "pcp_rank",
    "dcp_rank",
)
_active: contextvars.ContextVar[Task | None] = contextvars.ContextVar("pool_diagnostic_task", default=None)
_put_outcome: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar("pool_diagnostic_put", default=None)
FULL_LEVEL = 3
_level_read: list[int] = []


def level() -> int:
    """The granularity this process runs at, read once from the vLLM side: 3 records everything, 2 leaves out the
    native call list, 1 also leaves out the stages above. A vLLM build that does not offer one leaves this at the
    full level, so its behaviour is the one it had."""
    if not _level_read:
        value = FULL_LEVEL
        try:
            read = getattr(diag, "diag_level", None)
            # It answers with (level, source); the source is for the line the vLLM side prints, not for here.
            answer = FULL_LEVEL if read is None else read()
            got = getattr(answer, "level", answer)
            if isinstance(got, int) and not isinstance(got, bool) and 1 <= got <= FULL_LEVEL:
                value = got
        except Exception:
            value = FULL_LEVEL
        _level_read.append(value)
    return _level_read[0]


@dataclass(frozen=True)
class Snapshot:
    fields: tuple[tuple[str, Any], ...]
    members: tuple[tuple[tuple[str, Any], ...], ...]
    queued_ns: int | None
    members_dropped: int = 0


def capture(request: Any, operation: str, tp_rank: int | None = None, *, queued: bool = True) -> Snapshot:
    context = diag.current()
    fields = {name: context.get(name) for name in _ID_FIELDS}
    fields["request_id"] = None
    fields.update(task_id=diag.new_id("pool"), operation=operation)
    if tp_rank is not None:
        fields["tp_rank"] = tp_rank
    members: dict[tuple[Any, ...], tuple[tuple[str, Any], ...]] = {}
    members_dropped = 0

    def visit(item: Any) -> None:
        nonlocal members_dropped
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif hasattr(item, "req_id"):
            identity = {"request_id": item.req_id, "execution_id": getattr(item, "pd_execution_id", None)}
            for name in ("observation_id", "request_generation"):
                value = getattr(item, "pd_" + name, None)
                if value is None:
                    value = getattr(item, name, None)
                if value is not None:
                    identity[name] = value
            job = getattr(item, "store_job_id", None)
            if job is not None and job != -1:
                identity["store_job_id"] = job
            frozen = tuple(identity.items())
            key = tuple(identity.values())
            if key in members or len(members) < MAX_MEMBERS:
                members[key] = frozen
            else:
                members_dropped += 1
        elif hasattr(item, "block_ranges"):
            for block_range in item.block_ranges:
                visit(block_range.request)
        elif hasattr(item, "transfer_tasks"):
            visit(item.transfer_tasks)
        elif hasattr(item, "requests"):
            visit(item.requests)

    visit(request)
    if len(members) == 1 and not members_dropped:
        fields.update(dict(next(iter(members.values()))))
    elif members or members_dropped:
        fields["execution_id"] = None
    return Snapshot(
        tuple(fields.items()), tuple(members.values()), time.monotonic_ns() if queued else None, members_dropped
    )


class Task:
    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.started_ns = time.monotonic_ns()
        self.counters: dict[str, int] = defaultdict(int)
        self.stages: dict[str, dict[str, Any]] = {}
        self.associated_stages: dict[str, dict[str, Any]] = {}
        self.members = dict.fromkeys(snapshot.members)
        self.members_dropped = snapshot.members_dropped
        self.native_calls: list[dict[str, Any]] = []
        self.native_calls_dropped = 0
        self.completions: list[dict[str, Any]] = []
        self.completions_dropped = 0
        self.status = "unknown"
        self.finished = False

    def merge_members(self, snapshot: Snapshot) -> None:
        if snapshot is self.snapshot:
            return
        self.members_dropped += snapshot.members_dropped
        for member in snapshot.members:
            if member in self.members or len(self.members) < MAX_MEMBERS:
                self.members[member] = None
            else:
                self.members_dropped += 1

    def finish(self, incomplete: bool = False) -> None:
        if self.finished:
            return
        self.finished = True
        ended = time.monotonic_ns()
        fields = dict(self.snapshot.fields)
        if self.status == "unknown":
            submitted = sum(value for key, value in self.counters.items() if key.endswith("_submitted_keys"))
            failures = sum(
                value
                for key, value in self.counters.items()
                if key.endswith("_failed_keys") or key.endswith("_exceptions") or key.endswith("_batch_failed")
            )
            missing = sum(
                value
                for key, value in self.counters.items()
                if key.endswith("_unknown_result_keys")
                or key.endswith("_unreported_keys")
                or key.endswith("_extra_results")
            )
            if failures:
                self.status = "backend_failure"
            elif submitted:
                self.status = "unknown_result" if missing else "succeeded"
            elif self.counters.get("all_hit_groups"):
                self.status = "all_hit"
            elif "candidate_keys" in self.counters and self.counters["candidate_keys"] == 0:
                self.status = "no_task"
        if len(self.members) > 1 or self.members_dropped:
            fields["request_id"] = None
            executions = {dict(member).get("execution_id") for member in self.members}
            fields["execution_id"] = (
                next(iter(executions)) if len(executions) == 1 and not self.members_dropped else None
            )
            fields.pop("store_job_id", None)
            for name in ("observation_id", "request_generation"):
                values = {dict(member).get(name) for member in self.members}
                fields[name] = next(iter(values)) if len(values) == 1 and not self.members_dropped else None
        incomplete |= bool(self.members_dropped or self.native_calls_dropped or self.completions_dropped)
        if level() >= 2:  # at the lowest granularity these stages are not timed, so they are not filled in either
            for name in _RETAINED_STAGES:
                if name not in self.stages:
                    self.stages[name] = {
                        "calls": 0,
                        "status": ("skipped" if self.status in ("skipped", "no_task") else "unmeasured"),
                        "exceptions": 0,
                    }
        diag.emit(
            "pool_task",
            **fields,
            scope="task",
            start_ns=self.started_ns,
            end_ns=ended,
            duration_ns=ended - self.started_ns,
            queue_enter_ns=self.snapshot.queued_ns,
            status=self.status,
            incomplete=incomplete,
            complete=not incomplete,
            member_count=len(self.members),
            members=[dict(member) for member in self.members],
            members_limit=MAX_MEMBERS,
            members_dropped=self.members_dropped,
            members_count_semantics="retained_unique; dropped_occurrences",
            native_calls=self.native_calls,
            native_calls_limit=MAX_NATIVE_CALLS,
            native_call_count=len(self.native_calls) + self.native_calls_dropped,
            native_calls_dropped=self.native_calls_dropped,
            completions=self.completions,
            completions_limit=MAX_COMPLETIONS,
            completions_dropped=self.completions_dropped,
            counters=dict(self.counters),
            stages=self.stages,
            associated_stages=self.associated_stages,
            timing_scope="task_processing_envelope",
            timing_domain="host_monotonic",
        )


@contextmanager
def processing(snapshot: Snapshot, task: Task | None = None, final: bool = True):
    started = time.monotonic_ns()
    if task is None:
        task = Task(snapshot)
    task.merge_members(snapshot)
    token = _active.set(task)
    fields = {"request_id": None, "execution_id": None, **dict(task.snapshot.fields)}
    if snapshot.queued_ns is not None:
        task.counters["queue_entries"] += 1
        task.counters["queue_wait_ns"] += started - snapshot.queued_ns
    # Never inherit a later execution from the thread dispatching deferred work.
    try:
        with diag.scope(**fields):
            try:
                with stage("processing"):
                    yield task
            except BaseException:
                task.status = "exception"
                final = True
                raise
            finally:
                if final:
                    task.finish()
    finally:
        _active.reset(token)


def add(**counts: int) -> None:
    task = _active.get()
    if task is not None:
        for key, value in counts.items():
            task.counters[key] += value


def outcome(status: str) -> None:
    task = _active.get()
    if task is not None:
        task.status = status


@contextmanager
def stage(name: str):
    task = _active.get()
    # Only the retained names reach the record's stages; at the lowest granularity none of them is timed at all.
    retained = name in _RETAINED_STAGES
    if task is None or (retained and level() < 2):
        yield
        return
    started = time.monotonic_ns()
    failed = False
    try:
        yield
    except StopIteration:
        raise
    except BaseException:
        failed = True
        raise
    finally:
        ended = time.monotonic_ns()
        stages = task.stages if retained else task.associated_stages
        metric = stages.setdefault(
            name, {"calls": 0, "duration_ns": 0, "exceptions": 0, "start_ns": started, "end_ns": ended, "status": "ok"}
        )
        metric["calls"] += 1
        metric["duration_ns"] += ended - started
        metric["end_ns"] = ended
        metric["exceptions"] += int(failed)
        if failed:
            metric["status"] = "exception"


def timed(name: str):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with stage(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate


def in_task(snapshot: Snapshot, call: Any) -> Any:
    """call() as one task (the body of a `with processing(snapshot):` block)."""
    with processing(snapshot):
        return call()


def each_in_task(requests: Any, operation: str, tp_rank: int | None) -> Any:
    """`for request in each_in_task(requests, ...)`: each iteration's loop body is one task, as if the body were in
    `with processing(capture(request, operation, tp_rank, queued=False)):`. The task ends when the loop asks for the
    next request; a body that raises closes this generator while the exception unwinds the loop, so the task ends as
    an exception there. The loops this wraps have no break or return."""
    for request in requests:
        with processing(capture(request, operation, tp_rank, queued=False)):
            yield request


def in_stage(name: str, call: Any) -> Any:
    """call() timed as stage `name` (the body of a `with stage(name):` block)."""
    with stage(name):
        return call()


def wait_while_not(name: str, condition: Any) -> Any:
    """`for _ in wait_while_not(name, condition):` runs its body while condition() is false, the whole loop timed as
    stage `name`, as `with stage(name): while not condition(): ...` would. A body that raises ends the stage as an
    exception while the exception unwinds the loop. The loops this wraps have no break or return."""
    with stage(name):
        while not condition():
            yield


def timed_iterator(name: str):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            iterator = iter(function(*args, **kwargs))
            while True:
                try:
                    with stage(name):
                        value = next(iterator)
                except StopIteration:
                    return
                yield value

        return wrapped

    return decorate


class BackendCall:
    def __init__(self, operation: str, key_count: int, sizes: Any, mode: str):
        self.operation = operation
        self.key_count = key_count
        self.byte_sizes = (
            None if sizes is None else [sum(size) if isinstance(size, (list, tuple)) else int(size) for size in sizes]
        )
        self.mode = mode
        self.recorded = False
        self.result_status = "unknown_result"

    def result(self, values: Any) -> None:
        if values is None:
            return
        if isinstance(values, bool) and self.mode == "boolean":
            add(
                **{
                    self.operation + ("_succeeded_keys" if values else "_failed_keys"): self.key_count,
                    self.operation + "_batch_result": 1,
                }
            )
            if self.byte_sizes is not None:
                add(**{self.operation + ("_succeeded_bytes" if values else "_failed_bytes"): sum(self.byte_sizes)})
            self.recorded = True
            self.result_status = "succeeded" if values else "failed"
            return
        if not isinstance(values, (list, tuple)):
            return
        succeeded = 0
        failed = 0
        succeeded_bytes = 0
        failed_bytes = 0
        for index, value in enumerate(values):
            if index >= self.key_count:
                break
            ok = bool(value) if self.mode == "boolean" else (value >= 0 if self.mode == "nonnegative" else value == 0)
            succeeded += int(ok)
            failed += int(not ok)
            if self.byte_sizes is not None and index < len(self.byte_sizes):
                if ok:
                    succeeded_bytes += self.byte_sizes[index]
                else:
                    failed_bytes += self.byte_sizes[index]
        prefix = self.operation
        add(
            **{
                prefix + "_result_count": len(values),
                prefix + "_succeeded_keys": succeeded,
                prefix + "_failed_keys": failed,
                prefix + "_unreported_keys": max(0, self.key_count - len(values)),
                prefix + "_extra_results": max(0, len(values) - self.key_count),
            }
        )
        if self.byte_sizes is not None:
            add(**{prefix + "_succeeded_bytes": succeeded_bytes, prefix + "_failed_bytes": failed_bytes})
        self.recorded = True
        self.result_status = (
            "failed" if failed else ("unknown_result" if len(values) != self.key_count else "succeeded")
        )

    def batch_result(self, value: int) -> None:
        add(
            **{
                self.operation + "_batch_succeeded": int(value == 0),
                self.operation + "_batch_failed": int(value != 0),
                self.operation + "_unknown_result_keys": self.key_count,
            }
        )
        self.recorded = True
        self.result_status = "failed" if value != 0 else "unknown_result"


@contextmanager
def backend(operation: str, key_count: int, sizes: Any = None, mode: str = "zero"):
    if _active.get() is None:
        with processing(capture(None, operation)), backend(operation, key_count, sizes, mode) as call:
            yield call
        return
    call = BackendCall(operation, key_count, sizes, mode)
    counts = {operation + "_calls": 1, operation + "_submitted_keys": key_count}
    if call.byte_sizes is not None:
        counts[operation + "_submitted_bytes"] = sum(call.byte_sizes)
    add(**counts)
    task = _active.get()
    start_ns = time.monotonic_ns()
    start_wall_ns = time.time_ns()
    native_tid = threading.get_native_id()
    failed = False
    try:
        with stage("put" if operation in ("put", "batch_put_from_multi_buffer_ranges") else "backend_" + operation):
            yield call
    except BaseException:
        failed = True
        add(**{operation + "_exceptions": 1})
        raise
    finally:
        end_ns = time.monotonic_ns()
        end_wall_ns = time.time_ns()
        if not call.recorded:
            add(**{operation + "_unknown_result_keys": key_count})
        # put/get are Python wrappers; native evidence belongs to the actual
        # Mooncake call nested inside them, never to a duplicate outer range.
        # Below the full granularity the list is not kept; the counters it feeds are, so the
        # task's own duration and its status read the same.
        if operation not in ("put", "get") and level() >= FULL_LEVEL:
            if len(task.native_calls) < MAX_NATIVE_CALLS:
                local = time.localtime(start_wall_ns // 1_000_000_000)
                offset = getattr(local, "tm_gmtoff", -(time.altzone if local.tm_isdst > 0 else time.timezone))
                task.native_calls.append(
                    {
                        "call_id": diag.new_id("pool_call"),
                        "operation": operation,
                        "native_tid": native_tid,
                        "start_ns": start_ns,
                        "end_ns": end_ns,
                        "duration_ns": end_ns - start_ns,
                        "start_wall_ns": start_wall_ns,
                        "end_wall_ns": end_wall_ns,
                        "wall_utc_offset_seconds": offset,
                        "submitted_keys": key_count,
                        "submitted_bytes": counts.get(operation + "_submitted_bytes"),
                        "status": "exception" if failed else call.result_status,
                        "result_recorded": call.recorded,
                    }
                )
            else:
                task.native_calls_dropped += 1


def completion(**fields: Any) -> None:
    """Record bookkeeping completion separately from backend success."""
    task = _active.get()
    if fields.get("store_job_id") == -1:
        fields.pop("store_job_id")
    fields["completion_semantics"] = "bookkeeping_only"
    if task is not None:
        if len(task.completions) < MAX_COMPLETIONS:
            task.completions.append(fields)
        else:
            task.completions_dropped += 1
    else:
        diag.emit(
            "pool_task",
            task_id=diag.new_id("pool"),
            operation="store_completion",
            scope="bookkeeping",
            status="observed",
            complete=True,
            incomplete=False,
            members=[
                {
                    key: fields[key]
                    for key in ("request_id", "execution_id", "store_job_id", "observation_id", "request_generation")
                    if key in fields
                }
            ],
            completions=[fields],
            **fields,
        )


def task(operation: str):
    """Scope synchronous worker work; queued work is scoped by the dispatcher."""

    def decorate(function):
        self_name, request_name = tuple(signature(function).parameters)[:2]

        @wraps(function)
        def wrapped(*args, **kwargs):
            instance = args[0] if args else kwargs.get(self_name)
            request = args[1] if len(args) > 1 else kwargs.get(request_name)
            snapshot = capture(request, operation, getattr(instance, "tp_rank", None), queued=False)
            with processing(snapshot):
                return function(*args, **kwargs)

        return wrapped

    return decorate


def put(store: Any, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]):
    """store.put, timed as this task's "put". The per-key outcome comes from put_returned / put_failed when the
    backend reports one (MooncakeBackend.put); otherwise it is what store.put returned."""
    with backend("put", len(keys), sizes, mode="boolean") as call:
        reported: list[Any] = []
        token = _put_outcome.set(reported)
        try:
            result = store.put(keys, addrs, sizes)
        finally:
            _put_outcome.reset(token)
        call.result(reported[0] if reported else result)
        return result


def put_returned(results: Any) -> None:
    """MooncakeBackend.put, at the end of its try block: the per-key outcome of the batch (True where the native
    result is not negative) for the enclosing put(); MooncakeBackend.put itself returns what upstream returns."""
    reported = _put_outcome.get()
    if reported is None:
        return
    try:
        outcome: Any = [int(value) >= 0 for value in results]
    except Exception:
        outcome = False
    reported[:] = [outcome]


def put_failed() -> None:
    """MooncakeBackend.put, at the end of its except block: the whole batch failed."""
    reported = _put_outcome.get()
    if reported is not None:
        reported[:] = [False]


def native_call(operation: str, key_count: int, sizes: Any, mode: str, call: Any) -> Any:
    """call() timed as one native backend call (the body of a `with backend(...)` block that records the result)."""
    with backend(operation, key_count, sizes, mode) as recorded:
        result = call()
        recorded.result(result)
        return result


def get(store: Any, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]):
    with backend("get", len(keys), sizes) as call:
        result = store.get(keys, addrs, sizes)
        call.result(result)
        return result


# ---------------------------------------------------------------- hooks called from the upstream files
# Each hook holds what its call site in kv_transfer.py, pool_worker.py, pool_scheduler.py, metadata.py or
# backend/mooncake_backend.py would otherwise do inline. A hook reads what the call site passes and at most sets
# attributes on the objects passed; the upstream code around it runs unchanged.


def thread_init(thread: Any) -> None:
    """KVTransferThread.__init__: the state that pairs each submission's snapshot with its dequeue; the consumer
    pops under the same lock the producer registers under."""
    thread._diagnostic_lock = threading.Lock()
    thread._diagnostic_pending: dict[int, deque[tuple[Snapshot, bool]]] = {}
    thread._diagnostic_final_layer_id: int | None = None
    thread._diagnostic_layer_task: Task | None = None
    thread._diagnostic_layer_key: tuple | None = None


def before_queue(thread: Any, request: Any) -> None:
    """KVTransferThread.add_request and KVCacheStoreSendingThread.add_save_batch, right before a request is queued.
    After a fatal error of the thread no snapshot is taken."""
    if thread._fatal_error is None:
        with thread._diagnostic_lock:
            _capture_pending(thread, request)


def _layer_id(request: Any) -> Any:
    layers = getattr(request, "transfer_tasks", request)
    return (
        layers[0].layer_id
        if isinstance(layers, list) and layers and hasattr(layers[0], "layer_id")
        else getattr(request, "layer_id", None)
    )


def _capture_pending(thread: Any, request: Any) -> None:
    snapshot = capture(request, thread._diag_operation, thread.tp_rank)
    layer_id = _layer_id(request)
    final_layer_id = thread._diagnostic_final_layer_id
    if final_layer_id is None:
        final_layer_id = getattr(thread, "final_layer_id", None)
    # Freeze the actual queued tail at submission: the next step may prepare
    # a different layout before this consumer finishes the current one.
    final = layer_id is None or layer_id == final_layer_id
    thread._diagnostic_pending.setdefault(id(request), deque()).append((snapshot, final))


def set_fatal_error(thread: Any, error: BaseException) -> None:
    """KVTransferThread.run, in place of `self._fatal_error = e`: sets it under the thread's diagnostic lock and, in
    the same critical section, writes every queued snapshot as not processed (before_queue takes no snapshot once
    it is set)."""
    with thread._diagnostic_lock:
        thread._fatal_error = error
        discard_pending(thread)


def discard_pending(thread: Any) -> None:
    """KVTransferThread.run, after a fatal error, under the thread's diagnostic lock: every queued snapshot is written
    as a task that was not processed."""
    for pending in thread._diagnostic_pending.values():
        for snapshot, _ in pending:
            task = Task(snapshot)
            task.status = "not_processed"
            task.finish(incomplete=True)
    thread._diagnostic_pending.clear()


@contextmanager
def dispatch(thread: Any, request: Any):
    """KVTransferThread._dispatch_diagnostic_request: the task scope around one dequeued request's _handle_request.
    Layerwise requests of one queued batch share a task until its final layer."""
    with thread._diagnostic_lock:
        pending = thread._diagnostic_pending.get(id(request))
        entry = pending.popleft() if pending else None
        if pending is not None and not pending:
            thread._diagnostic_pending.pop(id(request), None)
    if entry is None:
        # Fences/control work and callers bypassing submission have no measured queue entry.
        yield
        return
    snapshot, final = entry
    layer_id = _layer_id(request)
    task = None
    if layer_id is not None:
        executions = tuple(sorted({str(dict(member).get("execution_id")) for member in snapshot.members}))
        key = (
            executions
            if executions != ("None",)
            else tuple(sorted(str(dict(member).get("request_id")) for member in snapshot.members))
        )
        if not snapshot.members and thread._diagnostic_layer_task is not None:
            # A reuse-only load still belongs to the preceding queued batch.
            key = thread._diagnostic_layer_key
        if thread._diagnostic_layer_task is not None and key != thread._diagnostic_layer_key:
            thread._diagnostic_layer_task.finish(incomplete=True)
            thread._diagnostic_layer_task = None
        if thread._diagnostic_layer_task is None:
            thread._diagnostic_layer_task = Task(snapshot)
            thread._diagnostic_layer_key = key
        task = thread._diagnostic_layer_task
    try:
        with processing(snapshot, task, final):
            yield
    except BaseException:
        final = True
        raise
    finally:
        if final and task is thread._diagnostic_layer_task:
            thread._diagnostic_layer_task = None


@contextmanager
def wait_for_put(req_ids: Any):
    """KVCacheStoreSendingThread.wait_for_requests_saved: the fence wait is recorded as this step's worker_summary
    stage "wait_for_put"; a step with nothing to wait for records 0."""
    batch = diag.current_batch()
    fence_start_ns = time.monotonic_ns()
    fence_status = "ok"
    try:
        yield
    except BaseException:
        fence_status = "error"
        raise
    finally:
        if batch is not None:
            batch.add_stage(
                "wait_for_put",
                start_ns=fence_start_ns,
                end_ns=time.monotonic_ns(),
                status=fence_status,
                released_requests=len(req_ids) if req_ids else 0,
                timing_scope="released_request_save_fence",
            )


def wait_for_put_fence(function):
    """Decorator of KVCacheStoreSendingThread.wait_for_requests_saved(self, req_ids): the whole call is the fence
    wait of wait_for_put()."""
    req_ids_name = tuple(signature(function).parameters)[1]

    @wraps(function)
    def wrapped(*args, **kwargs):
        req_ids = args[1] if len(args) > 1 else kwargs.get(req_ids_name)
        with wait_for_put(req_ids):
            return function(*args, **kwargs)

    return wrapped


def store_job_done(thread: Any, req_id: str, req_meta: Any, remaining: int | None) -> None:
    """KVCacheStoreSendingThread._handle_request, once the request's store-job count was decremented (on the
    TP-mismatch path _store_kv_tp_mismatch already decremented it)."""
    if remaining is not None:
        add(completed_store_jobs=1)
        completion(
            request_id=req_id,
            execution_id=req_meta.pd_execution_id,
            store_job_id=getattr(req_meta, "store_job_id", -1),
            tp_rank=thread.tp_rank,
            remaining_jobs=remaining,
        )


def note_final_layers(worker: Any) -> None:
    """KVPoolWorker.process_layer_data: the last actual queue entry is the completion fence, not necessarily the
    model's final layer (which may have no reachable transfer rows)."""
    if worker.kv_send_thread is not None:
        worker.kv_send_thread._diagnostic_final_layer_id = max(
            (layer_id for layer_id, tasks in enumerate(worker.layer_save_tasks) if tasks), default=-1
        )
    if worker.kv_recv_thread is not None:
        worker.kv_recv_thread._diagnostic_final_layer_id = max(
            (
                layer_id
                for layer_id, tasks in enumerate(worker.layer_load_tasks)
                if tasks or layer_id in worker.prefetch_layer_map
            ),
            default=-1,
        )


def save_wait_snapshot(worker: Any, connector_metadata: Any) -> Snapshot:
    """The snapshot of a layerwise save_wait task (KVPoolWorker.save_kv_layer)."""
    return capture(connector_metadata, "save_wait", getattr(worker, "tp_rank", None), queued=False)


def defer_save_snapshot(worker: Any, connector_metadata: Any) -> None:
    """KVPoolWorker.save_kv_layer when the final layer's save wait is deferred to the next step's start_load_kv."""
    worker._diagnostic_deferred_save_snapshot = save_wait_snapshot(worker, connector_metadata)


def take_deferred_save_snapshot(worker: Any) -> Snapshot:
    """KVPoolWorker._drain_deferred_last_save: the snapshot taken when the save wait was deferred, or a new one."""
    snapshot = getattr(worker, "_diagnostic_deferred_save_snapshot", None)
    worker._diagnostic_deferred_save_snapshot = None
    if snapshot is None:
        snapshot = capture(None, "save_wait", getattr(worker, "tp_rank", None), queued=False)
    return snapshot


def save_wait(snapshot: Snapshot, call: Any) -> None:
    """KVPoolWorker: one save_wait task around call() (its _wait_for_final_layer_save), the call timed as stage
    "save_wait"; a call that returns sets the status "wait_returned"."""
    with processing(snapshot):
        with stage("save_wait"):
            call()
        outcome("wait_returned")


def emit_load_links(scheduler: Any, meta: Any, scheduler_output: Any) -> None:
    """KVPoolScheduler._emit_load_links: one link record per request whose asynchronous pool load this step submits.

    Such a request waits for its load outside this step's scheduled requests, so this
    record is what ties it to the step's execution_id (same shape as the P/D consumer link).
    Synchronous and layerwise loads run inside the step that schedules the request and
    need no link.
    """
    try:
        if not scheduler.load_async or scheduler.use_layerwise:
            return
        transfer_config = scheduler.vllm_config.kv_transfer_config
        for req_meta in meta.requests:
            load_spec = req_meta.load_spec
            if load_spec is None or not load_spec.can_load:
                continue
            link = diag.Batch(
                "pd_transfer_summary",
                scope="link",
                request_id=req_meta.req_id,
                execution_id=scheduler_output.pd_execution_id,
                engine_id=getattr(transfer_config, "engine_id", None),
                dp_rank=scheduler.vllm_config.parallel_config.data_parallel_rank,
                transfer_role="pool_load",
                load_async=True,
                vllm_cached_tokens=load_spec.vllm_cached_tokens,
                kvpool_cached_tokens=load_spec.kvpool_cached_tokens,
            )
            link.finish(status="linked", complete=True, incomplete=False)
    except Exception:
        # Diagnostics must never change scheduling.
        pass


def inherit_execution_id(meta: Any, req_meta: Any) -> None:
    """AscendConnectorMetadata.add_request: a request without its own execution id takes the step's."""
    if req_meta.pd_execution_id is None:
        req_meta.pd_execution_id = meta.pd_execution_id


_SIZED_LAYERWISE_CALLS = ("batch_put_from_multi_buffer_ranges", "batch_get_into_multi_buffer_ranges")


def layerwise_call_shape(operation: str, args: tuple) -> tuple[Any, str]:
    """MooncakeBackend._call_layerwise_batch: (the sizes argument, the result mode) of one layerwise batch call."""
    sizes = args[1] if operation == "batch_put_session_start" else (
        args[2] if operation in _SIZED_LAYERWISE_CALLS else None
    )
    mode = "nonnegative" if operation in _SIZED_LAYERWISE_CALLS else "zero"
    return sizes, mode
