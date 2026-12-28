#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Output of the on-demand trace: records, their clock and the log writer.

Every timestamp of a trace record is read from the monotonic clock, so
differences between two records of one process do not move with the wall
clock; records of different processes or nodes are not comparable. Records
reach the log files through a bounded queue and one writer thread, never on
the calling thread: a caller never waits for the disk, a line is dropped and
counted when the queue is full, and the writer stops after one warning when
the files cannot be written. Nothing is created before the first record.
"""

from __future__ import annotations

import atexit
import logging
import os
import queue
import socket
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import suppress
from pathlib import Path
from typing import Any

import regex as re

PREFILL = "prefill"
# Lines a caller may leave to the writer before lines are dropped.
_MAX_PENDING_LINES = 65536
# Lines the writer takes from the queue before it flushes the files.
_WRITE_BATCH_LINES = 1024
# Maximum concurrent per-thread log file descriptors kept open by one TraceWriter.
_MAX_OPEN_FILES = 32
_CLOSE_TIMEOUT_S = 5.0
# Cap and sanitize user-supplied trace fields so HTTP headers/request IDs cannot forge trace lines.
_MAX_FIELD_LEN = 256
_UNSAFE_FIELD_CHARS_RE = re.compile(r"[\r\n;|]+")

_logger = logging.getLogger(__name__)
# Only strip vLLM's internal "-<8 hex>" suffix from vLLM-prefixed request IDs so plain user IDs
# such as "order-deadbeef" or "bench-00000001" are never truncated.
_VLLM_INTERNAL_REQUEST_ID_RE = re.compile(
    r"^(?P<external>(?:\d+_)?(?:chatcmpl|cmpl|batch|embd|rerank|score|classify|pool|resp)[-_].+)-[0-9a-fA-F]{8}$"
)


def _open_nofollow(path: str, flags: int) -> int:
    """Open a trace log file with 0o600 permissions without following symlinks."""
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)


def _sanitize_field(value: Any, *, max_len: int = _MAX_FIELD_LEN) -> str:
    """Replace record delimiters/newlines and cap length so untrusted input cannot forge trace lines."""
    return _UNSAFE_FIELD_CHARS_RE.sub("_", str(value))[:max_len]

trace_output_directory = os.getenv("TRACE_OUTPUT_DIRECTORY", "/tmp/trace_output_directory")


def trace_enabled() -> bool:
    """Whether the on-demand trace is switched on with ``VLLM_ASCEND_TRACE=1``."""
    return os.getenv("VLLM_ASCEND_TRACE", "0") == "1"


def now() -> float:
    """Seconds of the monotonic clock, the clock of every trace record."""
    return time.monotonic()


class TraceWriter:
    """Writes queued lines to ``log_pid_<pid>_tid_<tid>.log``, one file per producing thread."""

    def __init__(self, directory: str):
        self._directory = directory
        # The process that made the writer. A process forked from it inherits the object but not the
        # writer thread, and writes a file of its own (``_get_writer`` makes it one).
        self._pid = os.getpid()
        self._queue: queue.Queue[tuple[int, str] | threading.Event | None] = queue.Queue(maxsize=_MAX_PENDING_LINES)
        self._files: OrderedDict[int, Any] = OrderedDict()
        self._files_lock = threading.Lock()
        self.dropped_lines = 0
        self.stopped: str | None = None
        self.closed = False
        self._thread = threading.Thread(target=self._run, name="vllm-ascend-trace-writer", daemon=True)
        self._thread.start()
        atexit.register(self.close)

    @property
    def in_this_process(self) -> bool:
        """Whether this is the process that made the writer (threads are not inherited by a forked child)."""
        return os.getpid() == self._pid

    def write(self, line: str) -> None:
        """Queue one line; returns without waiting for the disk.

        A process forked from the one that made the writer inherits the object, not the thread: it
        writes nothing with it (its lines would sit in a queue nobody in that process reads; the forked
        process makes a writer of its own in ``_get_writer`` when it records).
        """
        if self.stopped is not None or self.closed or not self.in_this_process:
            return
        try:
            self._queue.put((threading.get_ident(), line), block=False)
        except queue.Full:
            if self.dropped_lines == 0:
                _logger.warning("Trace output is behind: lines are dropped until the writer catches up")
            self.dropped_lines += 1

    def flush(self) -> None:
        """Block until every line queued before the call reached its file.

        Returns at once when the writer stopped, when the writer was closed, when this is not the
        process that made it, or when the queue is full (the flush marker would wait behind every line
        the writer still has to write, and lines are being dropped anyway). A close that starts after
        the marker was queued is seen by the check behind it: its writer takes the marker before it
        stops, and one that already finished leaves nobody to set the marker, so the flush returns then
        instead of waiting the close timeout on it.
        """
        if self.stopped is not None or self.closed or not self.in_this_process:
            return
        done = threading.Event()
        try:
            self._queue.put(done, block=False)
        except queue.Full:
            return
        if self.closed:
            return
        done.wait(timeout=_CLOSE_TIMEOUT_S)

    def close(self) -> None:
        """Write what is queued and stop the writer (process exit); a second call does nothing.

        The writer of a process that was forked from the one which made it is not this process's to
        close: its files belong to the parent.
        """
        if self.closed or not self.in_this_process:
            self.closed = True
            return
        self.closed = True
        with suppress(queue.Full):
            self._queue.put(None, timeout=_CLOSE_TIMEOUT_S)
        self._thread.join(timeout=_CLOSE_TIMEOUT_S)
        self._close_files()

    def _run(self) -> None:
        written = 0
        while True:
            # Queue items: a line, an Event whose setter waits for a flush, or None to stop.
            item = self._queue.get()
            try:
                while item is not None:
                    if isinstance(item, threading.Event):
                        self._flush_files()
                        item.set()
                    else:
                        self._write(item)
                        written += 1
                        if written >= _WRITE_BATCH_LINES:
                            # A burst longer than a batch is not held in the file buffers until the queue
                            # runs dry: under a sustained load it never does.
                            self._flush_files()
                            written = 0
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                self._flush_files()
            except Exception as exc:  # the writer outlives a failed line or flush
                self._stop(exc)
            if item is None:
                self._close_files()
                return

    def _stop(self, exc: Exception) -> None:
        if self.stopped is None:
            self.stopped = f"{type(exc).__name__}: {exc}"
            _logger.warning("Trace output stopped: the log files cannot be written (%s)", self.stopped)

    def _evict_files_if_needed(self) -> None:
        """Bound open per-thread file descriptors by closing exited threads first, then LRU."""
        if len(self._files) < _MAX_OPEN_FILES:
            return
        alive_tids = {thread.ident for thread in threading.enumerate()}
        for tid in [tid for tid in self._files if tid not in alive_tids]:
            evicted = self._files.pop(tid)
            with suppress(Exception):
                evicted.flush()
                evicted.close()
        while len(self._files) >= _MAX_OPEN_FILES:
            _, evicted = self._files.popitem(last=False)
            with suppress(Exception):
                evicted.flush()
                evicted.close()

    def _write(self, item: tuple[int, str]) -> None:
        thread_id, line = item
        if self.stopped is not None:
            return
        try:
            with self._files_lock:
                file = self._files.get(thread_id)
                if file is not None:
                    self._files.move_to_end(thread_id)
                else:
                    self._evict_files_if_needed()
                    Path(self._directory).mkdir(mode=0o700, parents=True, exist_ok=True)
                    file = open(  # noqa: SIM115
                        os.path.join(self._directory, f"log_pid_{os.getpid()}_tid_{thread_id}.log"),
                        "a",
                        encoding="utf-8",
                        opener=_open_nofollow,
                    )
                    self._files[thread_id] = file
                file.write(line + "\n")
        except OSError as exc:
            self._stop(exc)

    def _flush_files(self) -> None:
        with self._files_lock:
            for file in self._files.values():
                with suppress(OSError):
                    file.flush()

    def _close_files(self) -> None:
        """Close the files of this process once: whichever of ``close`` and the writer gets here first
        takes them out of ``_files``, and the other one finds none left."""
        with self._files_lock:
            files, self._files = self._files, OrderedDict()
        for file in files.values():
            with suppress(Exception):
                file.flush()
                file.close()


_writer: TraceWriter | None = None
_writer_lock = threading.Lock()


def _after_fork_in_child() -> None:
    """Reset process-local writer lock and close inherited fds in a forked child without flushing parent buffers."""
    global _writer, _writer_lock
    old_writer = _writer
    _writer = None
    _writer_lock = threading.Lock()
    if old_writer is not None:
        old_writer.closed = True
        files = getattr(old_writer, "_files", None)
        if isinstance(files, dict):
            for file in list(files.values()):
                with suppress(Exception):
                    os.close(file.fileno())
            with suppress(Exception):
                files.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _get_writer() -> TraceWriter:
    global _writer
    with _writer_lock:
        if _writer is not None and not _writer.in_this_process:
            # A process forked from the one that made the writer inherited the object, not its thread.
            _writer = None
        if _writer is None:
            _writer = TraceWriter(trace_output_directory)
        return _writer


def flush_trace() -> None:
    """Wait until every record written so far reached its file.

    A process forked from the one that wrote them has no records of its own: it must not make a writer
    (with a thread of that process) just to flush an empty queue.
    """
    writer = _writer  # bound once: the writer of the check is the writer of the call
    if writer is not None and writer.in_this_process:
        writer.flush()


def _log_line(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S") + f",{int((time.time() % 1) * 1000):03d}"
    _get_writer().write(f"{stamp} - {message}")


_ip: str | None = None


def ip_str() -> str:
    """The local IP the records name, read once on first use from the route of a UDP socket (no packet is sent)."""
    global _ip
    if _ip is None:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("10.255.255.255", 1))
                _ip = sock.getsockname()[0]
        except Exception as exc:  # pragma: no cover - depends on host networking
            _ip = f"Error getting local IP: {exc}"
    return _ip


def get_role() -> str:
    """The role of this process (``prefill`` or ``decode``) from ``ROLE`` (default ``unknown`` without underscores)."""
    return os.getenv("ROLE", "unknown")


def _request_id_from_attrs(obj: Any, default: str = "unknown") -> str:
    for attr in ("external_req_id", "raw_request_id", "request_id", "req_id"):
        if (value := getattr(obj, attr, None)) is not None:
            return str(value)
    return default


def normalize_request_id(request_id: Any, default: str = "unknown") -> str:
    """The external request ID used to aggregate trace records; vLLM's internal suffix is dropped safely."""
    if not isinstance(request_id, str):
        external = getattr(request_id, "external_req_id", None)
        if external is not None:
            return _sanitize_field(external)
        fallback = str(request_id) if default == "unknown" else default
        request_id = _request_id_from_attrs(request_id, fallback)
    match = _VLLM_INTERNAL_REQUEST_ID_RE.fullmatch(request_id)
    if match:
        request_id = match.group("external")
    return _sanitize_field(request_id)


def request_id_from_obj(obj: Any, default: str = "unknown") -> str:
    return normalize_request_id(obj, default)


def log_action(action: str, request_id: Any, role: str | None = None) -> None:
    """Queue one action record of a request, in the format the ``tools/trace`` parser reads."""
    safe_action = _sanitize_field(action)
    safe_request_id = normalize_request_id(request_id)
    safe_role = _sanitize_field(role or get_role())
    _log_line(f"<<<Action: {safe_action}; Timestamp:{now()}; RequestID:{safe_request_id}; Role:{safe_role}_{ip_str()}")


def log_raw(message: str) -> None:
    """Queue one engine-step or worker record line as it is."""
    _log_line(message)


def _headers_get(raw_request: Any, key: str) -> str | None:
    try:
        headers = getattr(raw_request, "headers", None)
        if headers is None:
            return None
        value = headers.get(key)
        if value is not None:
            return value
        lowered = key.lower()
        for h_key, h_val in headers.items():
            if str(h_key).lower() == lowered:
                return h_val
        return None
    except Exception:
        return None


def get_or_set_chat_request_id(request: Any, raw_request: Any | None = None) -> str:
    """Resolve the request ID a chat request is aggregated under without mutating ``request``.

    Mirrors upstream ``OpenAIServingChat.create_chat_completion``:
    ``f"chatcmpl-{_base_request_id(raw_request, request.request_id)}"``, preferring
    ``raw_request.state.request_metadata.request_id`` if already assigned, then the
    ``X-Request-Id`` header (case-insensitive), then ``request.request_id``, then a fresh UUID.
    """
    state = getattr(raw_request, "state", None)
    metadata = getattr(state, "request_metadata", None)
    meta_request_id = getattr(metadata, "request_id", None)
    if isinstance(meta_request_id, str) and meta_request_id:
        return _sanitize_field(meta_request_id)
    base_id = _headers_get(raw_request, "X-Request-Id")
    if base_id is None:
        base_id = getattr(request, "request_id", None)
    if base_id is None:
        base_id = uuid.uuid4().hex
    safe_base = _sanitize_field(base_id)
    return f"chatcmpl-{safe_base}"[:_MAX_FIELD_LEN]


def record_step_stages(step_us: Any, step_key: Any = None) -> None:
    """Queue one worker record with the five device stages of a step (microseconds).

    Nothing is written while the trace is off, so the resident mode never
    writes a per-step record. The line is ``profile_stages: <role>_<ip>|<step
    key>|<prepare_inputs>|<forward>|<lm_head>|<sampling>|<draft>``; a stage
    without a value and a step without a key are written as ``-``. The step key
    is the engine core step string that the ``profile:`` lines carry.
    """
    if step_us is None or not trace_enabled():
        return
    stages = "|".join("-" if value is None else str(value) for value in step_us)
    log_raw(f"profile_stages: {get_role()}_{ip_str()}|{step_key or '-'}|{stages}")
