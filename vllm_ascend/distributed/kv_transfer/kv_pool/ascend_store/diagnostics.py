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

from vllm_ascend import pd_diag_gate as gate

# The anchors of the pending-table coupling group that the call sites below stand for. before_queue serves two of
# them: both queue onto the same queue.put, which one node-side wrapper takes over as a whole (02's table).
_ANCHOR_SUBMIT = ("kv_transfer-02", "kv_transfer-06")
_ANCHOR_DISPATCH = "kv_transfer-03"
_ANCHOR_FATAL = "kv_transfer-04"

# Which anchor each decorated function stands for. The decorators below are shared: one `timed("prepare")` serves
# metadata-02 and -03, `timed("lookup")` serves kv_transfer-05, and `previous_save_fence` serves the two
# wait_for_previous_save definitions. The gate answers per anchor (C35), so the anchor is resolved from the function
# the decorator was applied to -- its module and qualified name -- which leaves the anchor lines themselves untouched
# and the anchors.json hits unchanged.
_STORE = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"
_ANCHOR_OF_FUNCTION: dict[tuple[str, str], str] = {
    (_STORE + ".metadata", "ChunkedTokenDatabase.prepare_value"): "metadata-02",
    (_STORE + ".metadata", "ChunkedTokenDatabase.prepare_value_layer"): "metadata-03",
    (_STORE + ".metadata", "ChunkedTokenDatabase.process_tokens"): "metadata-04",
    (_STORE + ".metadata", "ChunkedTokenDatabase.process_token_key_strings_with_block_ids"): "metadata-05",
    (_STORE + ".kv_transfer", "KVTransferThread.lookup"): "kv_transfer-05",
    (_STORE + ".pool_worker", "BaseKVPoolWorker.wait_for_previous_save"): "pool_worker-02",
    (_STORE + ".layerwise.pool_worker", "LayerwiseKVPoolWorker.wait_for_previous_save"): "pool_worker-02",
}


def _patch_records(function: Any) -> Any:
    """Whether the patch records the anchor this decorated function stands for, asked once per process.

    The answer cannot change while the process runs -- the variable is read once and a change needs a restart -- so
    it is settled on the first call and kept, which keeps the decorated call paths as they were. A function that no
    anchor of the table names is recorded by the patch, as before the gate existed.
    """
    anchor_id = _ANCHOR_OF_FUNCTION.get(
        (getattr(function, "__module__", ""), getattr(function, "__qualname__", ""))
    )
    if anchor_id is None:
        return lambda: True
    decided: list[bool] = []

    def records() -> bool:
        if not decided:
            decided.append(gate.records_in_patch(anchor_id))
        return decided[0]

    return records


def set_bypass_query(query: Any) -> None:
    """Registration stub of `pd_diag_hooks.patchside`: the node package's breaker, `query(point, group=None)`.

    Forwarded to pd_diag_gate, where the state every gated point of this repository asks is kept (C35). Never raises.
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

MAX_MEMBERS = 128
MAX_NATIVE_CALLS = 64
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
            if self.counters.get("store_returned_false") and self.status in ("succeeded", "unknown", "unknown_result"):
                self.status = "failed"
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
        incomplete |= bool(self.members_dropped or self.native_calls_dropped)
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


def store_result(succeeded: Any) -> Any:
    """KVCacheStoreSendingThread._handle_request: the value _handle_stored_request returned. Anything but True is
    counted, so a save job that returned False without a failed backend call does not read as succeeded."""
    if succeeded is not True and gate.records_in_patch("kv_transfer-07"):
        add(store_returned_false=1)
    return succeeded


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
        records = _patch_records(function)

        @wraps(function)
        def wrapped(*args, **kwargs):
            if not records():  # the node-side wrapper times this call instead
                return function(*args, **kwargs)
            with stage(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate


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


def timed_iterator(name: str):
    def decorate(function):
        records = _patch_records(function)

        @wraps(function)
        def wrapped(*args, **kwargs):
            if not records():  # the node-side wrapper times the iteration instead
                yield from function(*args, **kwargs)
                return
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
        # "nested": the per-key outcome is counted by the native call inside this one, so this call records none.
        self.recorded = mode == "nested"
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


def native_call(operation: str, key_count: int, sizes: Any, mode: str, call: Any) -> Any:
    """call() timed as one native backend call (the body of a `with backend(...)` block that records the result)."""
    with backend(operation, key_count, sizes, mode) as recorded:
        result = call()
        recorded.result(result)
        return result


def put(store: Any, keys: list[str], addrs: list[list[int]], sizes: list[list[int]], **options: Any):
    """store.put, timed as this task's "put" stage. The per-key outcome is counted by the mooncake_put native call
    inside MooncakeBackend.put. `options` carries the call's own keyword arguments, such as memory_location.

    The call itself is the transfer's, and runs whichever side records it; only the timing is this side's.
    """
    if not gate.records_in_patch(*gate.NATIVE_PUT_ANCHORS):
        return store.put(keys, addrs, sizes, **options)
    with backend("put", len(keys), sizes, mode="nested"):
        return store.put(keys, addrs, sizes, **options)


def get(store: Any, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]):
    """store.get, with the call's returned per-key result counted for this task, which decides a load task's
    status."""
    if not gate.records_in_patch(*gate.NATIVE_GET_ANCHORS):
        return store.get(keys, addrs, sizes)
    with backend("get", len(keys), sizes) as call:
        result = store.get(keys, addrs, sizes)
        call.result(result)
        return result


# ---------------------------------------------------------------- hooks called from the upstream files
# Each hook holds what its call site in kv_transfer.py, pool_worker.py, pool_scheduler.py, metadata.py or
# backend/mooncake_backend.py would otherwise do inline. A hook reads what the call site passes and at most sets
# attributes on the objects passed; the upstream code around it runs unchanged.


_THREAD_STATE_LOCK = threading.Lock()
# The task operation of each transfer thread class; a subclass takes the entry of its nearest listed base.
_THREAD_OPERATIONS = {
    "KVCacheStoreSendingThread": "save",
    "KVCacheStoreKeyLayerSendingThread": "save",
    "KVCacheStoreLayerSendingThread": "save",
    "KVCacheStoreRecvingThread": "load",
    "KVCacheStoreKeyLayerRecvingThread": "load",
    "KVCacheStoreLayerRecvingThread": "load",
}


def _thread_state(thread: Any) -> Any:
    """The thread's diagnostic state, created on first use: the state that pairs each submission's snapshot with its
    dequeue; the consumer pops under the same lock the producer registers under."""
    if "_diagnostic_lock" not in thread.__dict__:
        with _THREAD_STATE_LOCK:
            if "_diagnostic_lock" not in thread.__dict__:
                thread._diagnostic_pending = {}
                thread._diagnostic_layer_task = None
                thread._diagnostic_layer_key = None
                thread.__dict__.setdefault("_diagnostic_final_layer_id", None)
                thread._diagnostic_lock = threading.Lock()  # last: the state is complete once this is there
    return thread


def pending_state(thread: Any) -> Any:
    """The one diagnostic state of this transfer thread, for the node-side wrapper package.

    The wrapper and the patch left in this image share a single in-process state instance (C35): a wrapper that takes
    over a point of the pending-table group reaches `_diagnostic_pending` and `_diagnostic_lock` through here, under
    the same first-use invariant, instead of creating a parallel table of its own.
    """
    return _thread_state(thread)


def _operation(thread: Any) -> str:
    """The task operation of a transfer thread, by its class: save for the sending threads, load for the receiving
    ones, unknown otherwise."""
    for cls in type(thread).__mro__:
        operation = _THREAD_OPERATIONS.get(cls.__name__)
        if operation is not None:
            return operation
    return "unknown"


def before_queue(thread: Any, request: Any) -> None:
    """KVTransferThread.add_request and KVCacheStoreSendingThread.add_save_batch, right before a request is queued.
    After a fatal error of the thread no snapshot is taken.

    Both call sites (kv_transfer-02, -06) are one wrapper on the node side -- the queue's own put -- so the hand-over
    covers them together: once the wrapper takes it, the snapshot is taken there and this notification does nothing,
    and one submission never enters the table twice.

    With the group's breaker tripped no snapshot is taken either: the consumer and the cleanup are bypassed as well,
    so a snapshot entered here would stay in the table, which grows without bound and mismatches once an id(request)
    is reused (C34's reverse consequence of this group).
    """
    if not gate.records_in_patch(*_ANCHOR_SUBMIT):
        return
    if gate.bypassed_group(gate.GROUP_POOL_PENDING):
        gate.note("producer_bypassed", group=gate.GROUP_POOL_PENDING, reader="before_queue")
        return
    if thread._fatal_error is None:
        with _thread_state(thread)._diagnostic_lock:
            _capture_pending(thread, request)


def _layer_id(request: Any) -> Any:
    layers = getattr(request, "transfer_tasks", request)
    return (
        layers[0].layer_id
        if isinstance(layers, list) and layers and hasattr(layers[0], "layer_id")
        else getattr(request, "layer_id", None)
    )


def _capture_pending(thread: Any, request: Any) -> None:
    snapshot = capture(request, _operation(thread), thread.tp_rank)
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
    dropped = None
    with _thread_state(thread)._diagnostic_lock:
        thread._fatal_error = error  # the thread's own state, never gated: the producer side reads it under this lock
        if gate.records_in_patch(_ANCHOR_FATAL):
            dropped = discard_pending(thread)
    if dropped is not None:  # the group was bypassed: the entry is written with no diagnostic lock held (P2-1)
        gate.note("reader_bypassed", group=gate.GROUP_POOL_PENDING, reader="discard_pending", dropped=dropped)


def _drop_pending(thread: Any) -> int:
    """Drop what the tripped group left waiting -- the queued snapshots and the open layerwise task -- and say how
    many entries that was.

    The caller holds the thread's diagnostic lock, so nothing here writes a self-check entry: that entry may reach a
    logger, and no record path of this module takes the logging lock while holding a diagnostic lock (audit P2-1).
    The caller writes it once this lock is released. Never raises.
    """
    try:
        table = getattr(thread, "_diagnostic_pending", None)
        waiting = sum(len(pending) for pending in table.values()) if table else 0
        if table:
            table.clear()
        if getattr(thread, "_diagnostic_layer_task", None) is not None:
            thread._diagnostic_layer_task = None
            thread._diagnostic_layer_key = None
        return waiting
    except Exception:
        return 0


def discard_pending(thread: Any) -> int | None:
    """KVTransferThread.run, after a fatal error, under the thread's diagnostic lock: every queued snapshot is written
    as a task that was not processed.

    With the group's breaker tripped nothing is written and what is waiting is dropped instead, and the number of
    dropped entries is returned so that the caller can write the self-check entry once it releases the lock (audit
    1-8, P2-1). None means the snapshots were written as usual.
    """
    if gate.bypassed_group(gate.GROUP_POOL_PENDING):
        return _drop_pending(thread)
    table = getattr(thread, "_diagnostic_pending", None)
    if table is None:  # nothing was ever registered on this thread: no snapshot can be waiting
        return
    for pending in table.values():
        for snapshot, _ in pending:
            task = Task(snapshot)
            task.status = "not_processed"
            task.finish(incomplete=True)
    table.clear()


def dispatch_call(thread: Any, request: Any, handle: Any) -> None:
    """KVTransferThread.run, in place of `self._handle_request(request_data)`: handle(request) in the task scope of
    dispatch().

    Once the node-side wrapper records this point (kv_transfer-03) it opens the task scope around the same call, so
    here the request is only handled -- exactly once either way, and the scope is never opened twice.
    """
    if not gate.records_in_patch(_ANCHOR_DISPATCH):
        handle(request)
        return
    with dispatch(thread, request):
        handle(request)


@contextmanager
def dispatch(thread: Any, request: Any):
    """The task scope around one dequeued request's _handle_request. Layerwise requests of one queued batch share a
    task until its final layer.

    With the pending-table group's breaker tripped the table is not read at all and the request is handled plainly,
    leaving one self-check entry (C35).
    """
    if gate.bypassed_group(gate.GROUP_POOL_PENDING):
        with _thread_state(thread)._diagnostic_lock:
            dropped = _drop_pending(thread)
        gate.note("reader_bypassed", group=gate.GROUP_POOL_PENDING, reader="dispatch", dropped=dropped)
        yield
        return
    with _thread_state(thread)._diagnostic_lock:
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
def _save_fence(timing_scope: str, released: int | None):
    """The main thread's wait for saves already submitted, as this step's worker_summary stage "wait_for_put".

    `released` is the number of requests the fence waits for, where the call names them, and None where it waits
    for a whole batch and names nothing; the stage then has no released_requests field.
    """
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
                timing_scope=timing_scope,
                **({} if released is None else {"released_requests": released}),
            )


@contextmanager
def wait_for_put(req_ids: Any):
    """The fence wait of a call that names the requests it waits for; a call with nothing to wait for records 0."""
    with _save_fence("released_request_save_fence", len(req_ids) if req_ids else 0):
        yield


def wait_for_put_fence(function):
    """Decorator of a fence method that takes the request ids as its second argument, as
    KVCacheStoreSendingThread.wait_for_requests_saved(self, req_ids) did: the whole call is the fence wait."""
    req_ids_name = tuple(signature(function).parameters)[1]

    @wraps(function)
    def wrapped(*args, **kwargs):
        req_ids = args[1] if len(args) > 1 else kwargs.get(req_ids_name)
        with wait_for_put(req_ids):
            return function(*args, **kwargs)

    return wrapped


def previous_save_fence(function):
    """Decorator of KVPoolWorker.wait_for_previous_save(self): the whole call is the fence wait of the previous
    save batch. The call names no requests, so the stage carries no released_requests field."""

    records = _patch_records(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        if not records():  # the node-side wrapper times the fence instead
            return function(*args, **kwargs)
        with _save_fence("previous_batch_save_fence", None):
            return function(*args, **kwargs)

    return wrapped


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


def emit_load_links(scheduler: Any, meta: Any, scheduler_output: Any) -> None:
    """Called at the end of KVPoolScheduler.build_connector_meta: one link record per request whose asynchronous pool
    load this step submits.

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
    execution_id = getattr(meta, "pd_execution_id", None)
    if execution_id is None or not hasattr(req_meta, "pd_execution_id"):
        return
    if req_meta.pd_execution_id is None:
        req_meta.pd_execution_id = execution_id


_SIZED_LAYERWISE_CALLS = ("batch_put_from_multi_buffer_ranges", "batch_get_into_multi_buffer_ranges")


def layerwise_call_shape(operation: str, args: tuple) -> tuple[Any, str]:
    """MooncakeBackend._call_layerwise_batch: (the sizes argument, the result mode) of one layerwise batch call."""
    sizes = args[1] if operation == "batch_put_session_start" else (
        args[2] if operation in _SIZED_LAYERWISE_CALLS else None
    )
    mode = "nonnegative" if operation in _SIZED_LAYERWISE_CALLS else "zero"
    return sizes, mode
