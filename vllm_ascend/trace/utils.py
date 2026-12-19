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

Every timestamp and duration in a trace record is read from the monotonic
clock, so differences between two records of one process do not move with the
wall clock. Records of different processes or nodes are not comparable.

Records do not reach the log files on the calling thread. ``log_action`` and
``log_raw`` put a line into a bounded queue; one writer thread drains the
queue, writes the lines to one file per producing thread and flushes them.
A caller never waits for the disk: when the queue is full the line is dropped
and counted, and when the files cannot be written the writer stops after one
warning. Nothing here is created until the first record is written, so a
process that does not trace pays nothing.
"""

import atexit
import logging
import os
import queue
import socket
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import regex as re

PREFILL = "prefill"
DECODE = "decode"

# Lines a caller may leave to the writer before lines are dropped.
_MAX_PENDING_LINES = 65536
# Lines the writer takes from the queue before it flushes the files.
_WRITE_BATCH_LINES = 1024
_CLOSE_TIMEOUT_S = 5.0

_logger = logging.getLogger(__name__)
_VLLM_INTERNAL_REQUEST_ID_RE = re.compile(r"^(?P<external>.+)-[0-9a-fA-F]{8}$")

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
        self._queue: queue.Queue[tuple[int, str] | None] = queue.Queue(maxsize=_MAX_PENDING_LINES)
        self._files: dict[int, Any] = {}
        self.dropped_lines = 0
        self.stopped: str | None = None
        self._thread = threading.Thread(target=self._run, name="vllm-ascend-trace-writer", daemon=True)
        self._thread.start()
        atexit.register(self.close)

    def write(self, line: str) -> None:
        """Queue one line; returns without waiting for the disk."""
        if self.stopped is not None:
            return
        try:
            self._queue.put((threading.get_ident(), line), block=False)
        except queue.Full:
            if self.dropped_lines == 0:
                _logger.warning("Trace output is behind: lines are dropped until the writer catches up")
            self.dropped_lines += 1

    def flush(self) -> None:
        """Block until every line queued before the call reached its file."""
        done = threading.Event()
        with suppress(queue.Full):
            self._queue.put(done, timeout=_CLOSE_TIMEOUT_S)
        done.wait(timeout=_CLOSE_TIMEOUT_S)

    def close(self) -> None:
        """Write what is queued and stop the writer (process exit)."""
        with suppress(queue.Full):
            self._queue.put(None, timeout=_CLOSE_TIMEOUT_S)
        self._thread.join(timeout=_CLOSE_TIMEOUT_S)
        for file in self._files.values():
            with suppress(Exception):
                file.flush()
                file.close()

    def _run(self) -> None:
        # Queue items: a line, an Event whose setter waits for a flush, or None to stop.
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._handle(item)
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    self._handle(item)
                self._flush_files()
            except Exception as exc:  # the writer outlives a failed line or flush
                self._stop(exc)

    def _stop(self, exc: Exception) -> None:
        if self.stopped is None:
            self.stopped = f"{type(exc).__name__}: {exc}"
            _logger.warning("Trace output stopped: the log files cannot be written (%s)", self.stopped)

    def _handle(self, item: Any) -> None:
        if isinstance(item, threading.Event):
            self._flush_files()
            item.set()
        else:
            self._write(item)

    def _write(self, item: tuple[int, str]) -> None:
        thread_id, line = item
        if self.stopped is not None:
            return
        try:
            file = self._files.get(thread_id)
            if file is None:
                Path(self._directory).mkdir(parents=True, exist_ok=True)
                file = open(  # noqa: SIM115
                    os.path.join(self._directory, f"log_pid_{os.getpid()}_tid_{thread_id}.log"), "a", encoding="utf-8"
                )
                self._files[thread_id] = file
            file.write(line + "\n")
        except OSError as exc:
            self._stop(exc)

    def _flush_files(self) -> None:
        for file in self._files.values():
            with suppress(OSError):
                file.flush()


_writer: TraceWriter | None = None
_writer_lock = threading.Lock()


def _get_writer() -> TraceWriter:
    global _writer
    with _writer_lock:
        if _writer is None:
            _writer = TraceWriter(trace_output_directory)
        return _writer


def flush_trace() -> None:
    """Wait until every record written so far reached its file."""
    if _writer is not None:
        _writer.flush()


def _log_line(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S") + f",{int((time.time() % 1) * 1000):03d}"
    _get_writer().write(f"{stamp} - {message}")


def get_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("10.255.255.255", 1))
        local_ip = sock.getsockname()[0]
        sock.close()
        return local_ip
    except Exception as exc:  # pragma: no cover - depends on host networking.
        return f"Error getting local IP: {exc}"


ip_str = get_ip()


def get_role() -> str:
    return os.getenv("ROLE", "unknown_role")


def _request_id_from_attrs(obj: Any, default: str = "unknown") -> str:
    for attr in ("external_req_id", "raw_request_id", "request_id", "req_id"):
        value = getattr(obj, attr, None)
        if value is not None:
            return str(value)
    return default


def normalize_request_id(request_id: Any, default: str = "unknown") -> str:
    """Return the external request ID used to aggregate trace records."""
    if isinstance(request_id, str):
        request_id_str = request_id
    else:
        fallback = str(request_id) if default == "unknown" else default
        request_id_str = _request_id_from_attrs(request_id, fallback)

    match = _VLLM_INTERNAL_REQUEST_ID_RE.fullmatch(request_id_str)
    if match:
        return match.group("external")
    return request_id_str


def log_action(action: str, request_id: Any, role: str | None = None) -> None:
    """Queue one action record of a request.

    The record keeps the report format the ``tools/trace`` parser reads; the
    timestamp is a monotonic-clock reading, so only differences between the
    records of one process are meaningful.
    """
    request_id = normalize_request_id(request_id)
    _log_line(f"<<<Action: {action}; Timestamp:{now()}; RequestID:{request_id}; Role:{role or get_role()}_{ip_str}")


def log_raw(message: str) -> None:
    """Queue one engine-step or worker record line as it is."""
    _log_line(message)


def get_or_set_chat_request_id(request: Any, raw_request: Any | None = None) -> str:
    base_id = _headers_get(raw_request, "X-Request-Id")
    if base_id is None:
        base_id = getattr(request, "request_id", None)
    if base_id is None:
        base_id = uuid.uuid4().hex
        with suppress(Exception):
            request.request_id = base_id

    request_id = str(base_id)
    if not request_id.startswith("chatcmpl-"):
        request_id = f"chatcmpl-{request_id}"
    with suppress(Exception):
        request.raw_request_id = request_id
    return request_id


def _headers_get(raw_request: Any, key: str) -> str | None:
    headers = getattr(raw_request, "headers", None)
    if headers is None:
        return None
    try:
        return headers.get(key)
    except Exception:
        return None


def request_id_from_obj(obj: Any, default: str = "unknown") -> str:
    return normalize_request_id(_request_id_from_attrs(obj, default))


def record_step_stages(step_us: Any, step_key: Any = None) -> None:
    """Queue one worker record with the five device stages of a step (microseconds).

    Nothing is written while the trace is off, so the resident mode never
    writes a per-step record.

    The line is ``profile_stages: <role>_<ip>|<step key>|<prepare_inputs>|
    <forward>|<lm_head>|<sampling>|<draft>``; a stage without a value and a
    step without a key are written as ``-``. The step key is the engine core
    step string that the ``profile:`` and ``profile_mainmodel:`` lines carry.
    """
    if step_us is None or not trace_enabled():
        return
    stages = "|".join("-" if value is None else str(value) for value in step_us)
    log_raw(f"profile_stages: {get_role()}_{ip_str}|{step_key or '-'}|{stages}")
