#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Request-id helpers and the fail-open trace log sink.

The sink keeps one background writer per (process, output directory): callers only put lines on a
bounded queue and the writer thread appends them to ``log_pid_<pid>.log``. Nothing in here blocks or
raises into the inference path: a full queue drops lines (counted, reported once), an I/O error is
reported once and then circuit-broken, and pending lines are flushed when the interpreter exits.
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
from typing import Any

logger = logging.getLogger(__name__)

PREFILL = "prefill"
DECODE = "decode"

_QUEUE_SIZE = 16384
_IO_RETRY_INTERVAL = 60.0
_CLOSE_TIMEOUT = 2.0


def _format_asctime(created: float) -> str:
    """Return logging's default ``%(asctime)s`` for ``created``, e.g. ``2026-12-23 10:00:00,123``."""
    seconds, fraction = divmod(created, 1)
    return f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(seconds))},{int(fraction * 1000):03d}"


def _open_log_file(directory: str, owner_pid: int) -> int:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"log_pid_{owner_pid}.log")
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)


def _write_line(fd: int, line: bytes) -> None:
    while line:
        line = line[os.write(fd, line) :]


class _LogWriter:
    """Appends queued lines to one log file from a single daemon thread."""

    def __init__(self, directory: str) -> None:
        self.owner_pid = os.getpid()
        self._directory = directory
        self._queue: queue.Queue[tuple[float, str] | None] = queue.Queue(maxsize=_QUEUE_SIZE)
        self._drop_lock = threading.Lock()
        self._dropped = 0
        self._closed = False
        self._fd: int | None = None
        self._retry_at = 0.0
        self._thread = threading.Thread(
            target=self._run, name=f"vllm-ascend-trace-writer-{self.owner_pid}", daemon=True
        )
        self._thread.start()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def dropped(self) -> int:
        return self._dropped

    def write(self, message: str, timestamp: float | None = None) -> None:
        """Queue one line; when the queue is full the line is dropped instead of blocking.

        ``timestamp`` is the moment the line stands for; it becomes the line's asctime
        prefix instead of the moment the line is queued."""
        if self._closed:
            return
        try:
            self._queue.put_nowait((time.time() if timestamp is None else timestamp, message))
        except queue.Full:
            with self._drop_lock:
                self._dropped += 1
                first_drop = self._dropped == 1
            if first_drop:
                _warn_once(
                    f"queue-full:{self._directory}",
                    "Trace log queue for %s is full; trace lines are dropped until the writer catches up.",
                    self._directory,
                )

    def close(self, timeout: float | None = None) -> None:
        """Flush the queue, close the file and stop the thread. Never raises.

        The sentinel is first put without waiting, so a ``timeout`` of zero still delivers
        it; only a full queue enters the deadline loop below. A full queue must not keep
        the sentinel from reaching the writer thread either: when the queue stays full, one
        queued line is dropped to make room, so the file descriptor is still closed and no
        second writer thread is started for the same file.
        """
        self._closed = True
        timeout = _CLOSE_TIMEOUT if timeout is None else timeout
        deadline = time.monotonic() + timeout
        with suppress(Exception):
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        # every attempt gets a short slice, so a full queue still leaves time to
                        # make room and try again before the deadline
                        self._queue.put(None, timeout=min(0.1, remaining))
                        break
                    except queue.Full:
                        with suppress(Exception):
                            self._queue.get_nowait()  # make room for the sentinel
        with suppress(Exception):
            self._thread.join(timeout=max(0.0, deadline - time.monotonic()))

    def abandon(self) -> None:
        """Detach a writer inherited from a parent process; its thread does not exist any more."""
        self._closed = True
        self._close_file()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._close_file()
                return
            if time.time() < self._retry_at:
                continue
            created, message = item
            try:
                line = f"{_format_asctime(created)} - {message}\n".encode("utf-8", "replace")
            except Exception:
                continue
            try:
                if self._fd is None:
                    self._fd = _open_log_file(self._directory, self.owner_pid)
                _write_line(self._fd, line)
            except Exception as exc:
                self._close_file()
                self._retry_at = time.time() + _IO_RETRY_INTERVAL
                _warn_once(
                    f"io-error:{self._directory}",
                    "Writing trace logs to %s failed (%s: %s); trace lines are dropped and writing"
                    " is retried every %s seconds.",
                    self._directory,
                    type(exc).__name__,
                    exc,
                    _IO_RETRY_INTERVAL,
                )

    def _close_file(self) -> None:
        if self._fd is not None:
            with suppress(OSError):
                os.close(self._fd)
            self._fd = None


_WRITERS: dict[str, _LogWriter] = {}
_WRITERS_LOCK = threading.Lock()
_WARNED: set[str] = set()
_WARNED_LOCK = threading.Lock()


def _warn_once(key: str, message: str, *args: Any) -> None:
    """Emit ``message`` the first time ``key`` is seen in this process."""
    if key in _WARNED:
        return
    with _WARNED_LOCK:
        if key in _WARNED:
            return
        _WARNED.add(key)
    with suppress(Exception):
        logger.warning(message, *args)


def _get_writer(directory: str) -> _LogWriter | None:
    """Return this process's writer for ``directory``, creating it (or re-creating it after a fork)."""
    pid = os.getpid()
    writer = _WRITERS.get(directory)
    if writer is not None and writer.owner_pid == pid and not writer.closed:
        return writer
    with _WRITERS_LOCK:
        writer = _WRITERS.get(directory)
        if writer is None or writer.owner_pid != pid or writer.closed:
            if writer is not None:
                writer.abandon()
            try:
                writer = _LogWriter(directory)
            except Exception as exc:
                _warn_once(
                    f"writer-start:{directory}",
                    "Trace log writer for %s could not be started; tracing to it is disabled (%s).",
                    directory,
                    exc,
                )
                return None
            _WRITERS[directory] = writer
    return writer


def _forget_writers_after_fork() -> None:
    """In a forked child the writer threads are gone: drop the inherited writers and the locks."""
    global _WRITERS_LOCK, _WARNED_LOCK
    _WRITERS_LOCK = threading.Lock()
    _WARNED_LOCK = threading.Lock()
    writers = list(_WRITERS.values())
    _WRITERS.clear()
    for writer in writers:
        writer.abandon()


def close_trace_writers(timeout: float | None = None) -> None:
    """Flush and close every writer of this process; the next log call starts a new writer."""
    # the registry is cleared under the lock, so a concurrent ``safe_print`` either still sees
    # this process's writer (and its close) or starts a fresh one; it can never resurrect a
    # writer that is already closing
    with _WRITERS_LOCK:
        writers = list(_WRITERS.values())
        _WRITERS.clear()
    for writer in writers:
        with suppress(Exception):
            writer.close(timeout)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_writers_after_fork)
atexit.register(close_trace_writers)


def safe_print(directory: str, message: str, timestamp: float | None = None) -> None:
    """Append ``"<asctime> - <message>"`` to the process log file under ``directory``.

    ``timestamp`` is the moment the line stands for (the asctime prefix); the default is
    the moment the line is written. Never raises."""
    with suppress(Exception):
        writer = _get_writer(directory)
        if writer is not None:
            writer.write(message, timestamp=timestamp)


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
trace_output_directory = os.getenv("TRACE_OUTPUT_DIRECTORY", "/tmp/trace_output_directory")


def get_role() -> str:
    """Return ``ROLE`` (read at call time) normalised for the ``<role>_<ip>`` log field, ``unknown`` if unset.

    Underscores are replaced by dashes and surrounding whitespace and dashes are removed, so the role
    never contains the ``_`` that separates it from the IP; ``prefill_`` is reported as ``prefill``.
    """
    role = (os.getenv("ROLE") or "").strip().replace("_", "-").strip("-")
    return role or "unknown"


def _request_id_from_attrs(obj: Any, default: str = "unknown") -> str:
    for attr in ("external_req_id", "raw_request_id", "request_id", "req_id"):
        value = getattr(obj, attr, None)
        if value is not None:
            return str(value)
    return default


def normalize_request_id(request_id: Any, default: str = "unknown") -> str:
    """Return the request ID used to aggregate trace records.

    IDs are returned unchanged: vLLM 0.35.0 does not append an internal suffix to request IDs, so a
    user id ending in eight hex digits (``chatcmpl-job-00000001``) must not be truncated.
    """
    if isinstance(request_id, str):
        return request_id
    fallback = str(request_id) if default == "unknown" else default
    return _request_id_from_attrs(request_id, fallback)


def log_action(action: str, request_id: Any, role: str | None = None, timestamp: float | None = None) -> None:
    """Append one Action record; ``timestamp`` overrides the moment the record stands for.

    The fallback record of ``create_chat_completion`` is written when the API call returns,
    but it stands for the call's arrival: the namelist snippet passes the entry time here.
    The override also reaches the line's asctime prefix, so the prefix and the
    ``Timestamp:`` field never disagree on a long-running call."""
    with suppress(Exception):
        request_id = normalize_request_id(request_id)
        safe_print(
            trace_output_directory,
            f"<<<Action: {action}; Timestamp:{time.time() if timestamp is None else timestamp}; "
            f"RequestID:{request_id}; Role:{role or get_role()}_{ip_str}",
            timestamp=timestamp,
        )


def log_raw(message: str) -> None:
    with suppress(Exception):
        safe_print(trace_output_directory, message)


def _headers_get(raw_request: Any, key: str) -> str | None:
    headers = getattr(raw_request, "headers", None)
    if headers is None:
        return None
    try:
        return headers.get(key)
    except Exception:
        return None


def get_or_set_chat_request_id(request: Any, raw_request: Any | None = None) -> str:
    """Return the trace ID of ``request``; the request object itself is never modified.

    The ID mirrors the one vLLM 0.35.0 uses for the engine request,
    ``chatcmpl-<X-Request-Id header or request.request_id>``. A trace-local ID is generated when
    neither exists. The function name is kept for compatibility only: nothing is set any more.
    """
    try:
        base_id = _headers_get(raw_request, "X-Request-Id")
        if base_id is None:
            base_id = getattr(request, "request_id", None)
        if base_id is None:
            return f"chatcmpl-{uuid.uuid4().hex}"
        return f"chatcmpl-{base_id}"
    except Exception:
        return f"chatcmpl-{uuid.uuid4().hex}"


def request_id_from_obj(obj: Any, default: str = "unknown") -> str:
    return normalize_request_id(_request_id_from_attrs(obj, default))
