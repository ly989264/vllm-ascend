"""Device-event timing of the V1 runner's steps, for the [PD_DIAG] worker_summary records.

On tp_rank 0 only, each step records a pair of NPU events, on the current compute stream, right around the target
model call ("forward") and around the sampler call ("sampling"). The step's two worker_summary records (phase
"execute" and "sample") are held open with vLLM's pd_claim_finish() and written, strictly in step order, once the
events are read; the value goes into stages.<name> as device_duration_ns, next to the unchanged host duration_ns.
Reading never waits: query() both events first, elapsed_time() only when both completed.

Three optional stages cover the rest of the step -- "prepare_inputs", "lm_head" (execute), "draft" (sample) --
through stage(), which opens the host span and the device events together. They are written only on a PD decode node
(is_pd_decode()) and only for the stages VLLM_PD_DEVICE_STAGES leaves on, so a prefill node's
records stay unchanged. The five stages run one after another on the same compute stream, so
their device intervals do not overlap and may be summed.

Where the events are read:
  - synchronous runs (P): when sample_tokens returns; the sampled tokens were already copied to the host there;
  - asynchronous runs (D): in the async output's get_output(), after its copy to the host completed (the copy stream
    waited for the compute stream, so the step's events completed too); that is the thread that consumes the output;
  - fallback: at the start of the next execute_model, and at process exit.
A step whose events are not done SLOTS steps later, or that hits any error, is written without device_duration_ns;
its event pairs are parked (at most _PARKED_MAX steps) until they complete, and its slot gets new events.
Nothing here raises into inference; on an unexpected error the timing switches itself off and writes what it holds.

VLLM_PD_DEVICE_EVENTS=0 (also off, false, no; read once at startup, per container) records no events at all: the
records are written as with the timing off, the startup line shows device_timing=off with the stages chosen.
A step without scheduled tokens and vLLM's dummy runs record no events; they only read the steps still open.

Locks: _lock guards the steps, slots and events; the records collected under it are written after it is released,
under _write_lock, which is taken before _lock is left so that records leave in collection order. The order is
always _lock, then _write_lock; at exit both are taken with a time limit (_EXIT_WAIT_S).
"""

from __future__ import annotations

import atexit
import functools
import math
import os
import threading
import time
import weakref
from collections import deque
from contextlib import contextmanager
from typing import Any

SLOTS = 4  # event pairs kept per stage; also the number of steps a read may lag
_PARKED_MAX = 8  # event dicts of given-up steps kept until their events complete
_WRITE_WAIT_S = 5.0  # error path: how long a writer waits for the write lock
_EXIT_WAIT_S = 5.0  # release_all at exit: how long it waits for either lock
# The order the stages run in within one step; also the order the startup line lists them.
STAGE_ORDER = ("forward", "sampling", "prepare_inputs", "lm_head", "draft")
# These two are always measured; VLLM_PD_DEVICE_STAGES never touches them.
BASE_STAGES = ("forward", "sampling")
# The optional stages; each one can be switched off, and all of them are off unless this is a decode node.
OPTIONAL_STAGES = ("prepare_inputs", "lm_head", "draft")
_PHASE_OF_STAGE = {
    "forward": "execute",
    "sampling": "sample",
    "prepare_inputs": "execute",
    "lm_head": "execute",
    "draft": "sample",
}
_ENV_EVENTS = "VLLM_PD_DEVICE_EVENTS"      # 0/off/false/no: no device events; the optional stages' host spans stay
_ENV_STAGES = "VLLM_PD_DEVICE_STAGES"      # unset: all three; a comma-separated subset; "none": base stages only


def _parse_stages(raw: str | None) -> tuple[tuple[str, ...], str]:
    """(stages to measure, where that came from). Unknown names are ignored; the startup line shows what took
    effect. forward/sampling are not switchable, so naming them here does nothing."""
    if raw is None:
        return OPTIONAL_STAGES, "default"
    wanted = {part.strip() for part in raw.split(",")}
    if "none" in {part.lower() for part in wanted}:
        return (), "env"
    return tuple(name for name in OPTIONAL_STAGES if name in wanted), "env"


def _events_off(raw: str | None) -> bool:
    """VLLM_PD_DEVICE_EVENTS: unset or anything else keeps the device events on."""
    return raw is not None and raw.strip().lower() in ("0", "off", "false", "no")


class _Step:
    __slots__ = ("seq", "execution_id", "slot", "claims", "recorded", "repeated", "settled", "broken")

    def __init__(self, seq: int, execution_id: Any, slot: int | None):
        self.seq = seq
        self.execution_id = execution_id
        self.slot = slot
        self.claims: dict[str, Any] = {}
        self.recorded: set[str] = set()
        self.repeated: set[str] = set()
        self.settled = False
        self.broken = False


class DeviceTiming:
    def __init__(self, *, enabled: bool, new_event=None, current_stream=None, capturing=None, claim_finish=None,
                 current_context=None, stages: tuple[str, ...] = (), stages_source: str = "default",
                 decode_node: bool = False):
        self.enabled = enabled
        self._new_event = new_event
        self._current_stream = current_stream
        self._capturing = capturing
        self._claim_finish = claim_finish
        self._current_context = current_context
        # Independent of enabled: with the device events switched off (VLLM_PD_DEVICE_EVENTS) a decode node keeps its
        # optional stages' host spans and the graph mode, and the startup line still lists them.
        self.decode_node = bool(decode_node)
        self.stages = frozenset(stages) if self.decode_node else frozenset()
        self._stages_source = stages_source
        self._phase_of = _PHASE_OF_STAGE
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()  # lock order: _lock, then _write_lock; never the other way
        self._parked: deque[dict[str, tuple[Any, Any]]] = deque()
        self._parked_dropped = 0
        self._steps: deque[_Step] = deque()
        self._events: list[dict[str, tuple[Any, Any]]] = [{} for _ in range(SLOTS)]
        self._owner: list[_Step | None] = [None] * SLOTS
        self._seq = 0
        if enabled:
            atexit.register(self.release_all)

    @property
    def runner_stages(self) -> tuple[str, ...]:
        """What the Worker startup line lists, in step order. Empty on anything but a decode node, so the line --
        and the records -- stay unchanged there. On a decode node it always lists at least
        forward and sampling, so "switched off here" (forward,sampling) reads differently from "not a decode node"
        (no runner_stages on the line at all)."""
        if not self.decode_node:
            return ()
        return tuple(name for name in STAGE_ORDER if name in BASE_STAGES or name in self.stages)

    @property
    def stages_source(self) -> str:
        return self._stages_source

    @classmethod
    def switches(cls, diag: Any, vllm_config: Any) -> tuple[tuple[str, ...], str, bool]:
        """What this process measures beyond the two base stages: (stages, where it came from, is this a decode
        node). A prefill node -- or no way to tell -- measures none of it, whatever the environment says."""
        stages, source = _parse_stages(os.environ.get(_ENV_STAGES))
        if not _is_decode_node(diag, vllm_config):
            return (), source, False
        return stages, source, True

    @classmethod
    def for_runner(cls, tp_rank: int, vllm_config: Any = None) -> DeviceTiming:
        if tp_rank != 0:
            return cls(enabled=False)
        try:
            import torch
            from vllm.v1.metrics import pd_diagnostics as diag
            from vllm.v1.metrics.pd_hooks.worker import pd_claim_finish

            stages, source, decode = cls.switches(diag, vllm_config)
            if _events_off(os.environ.get(_ENV_EVENTS)):
                return cls(enabled=False, stages=stages, stages_source=source, decode_node=decode)
            npu = torch.npu
            return cls(
                enabled=True,
                new_event=lambda: npu.Event(enable_timing=True),
                current_stream=npu.current_stream,
                capturing=npu.is_current_stream_capturing,
                claim_finish=pd_claim_finish,
                current_context=diag.current,
                stages=stages,
                stages_source=source,
                decode_node=decode,
            )
        except Exception:  # no NPU events or no claim interface: host timing only
            return cls(enabled=False)

    # ---- called by the runner (main thread) ----------------------------------------------------------------------
    def begin_execute(self) -> None:
        """Start of execute_model: fallback read, then hold this step's execute record."""
        if not self.enabled:
            return
        pending, held, failed = [], False, False
        try:
            with self._lock:
                for step in self._steps:  # a new step: no sample record joins an earlier one
                    step.settled = True
                self._seq += 1  # counts this step, so a step SLOTS older gives up its slot before it is reused
                self._collect_locked(pending)
                held = self._hold_write_locked(pending)
                if self._capturing():
                    return
                claim = self._claim_finish()
                if claim is None:
                    return
                index = self._seq % SLOTS
                slot = index if self._owner[index] is None else None
                step = _Step(self._seq, self._execution_id(), slot)
                if slot is not None:
                    self._owner[slot] = step
                step.claims["execute"] = claim
                self._steps.append(step)
        except Exception:
            failed = True
        finally:
            self._flush(pending, held)
        if failed:
            self._disable()

    @contextmanager
    def measure(self, stage: str):
        """Around the call this stage times. The two record() calls are what the step pays on the host for it."""
        pair = None
        if self.enabled:
            try:
                pair = self._pair(stage)
                if pair is not None:
                    pair[0].record(self._current_stream())
            except Exception:
                pair = None
                self._mark_broken()
        yield
        if pair is not None:
            try:
                pair[1].record(self._current_stream())
                with self._lock:
                    step = self._current_step_locked()
                    if step is not None:
                        step.recorded.add(stage)
            except Exception:
                self._mark_broken()

    def begin_sample(self) -> None:
        """Start of sample_tokens' main path: hold this step's sample record."""
        if not self.enabled:
            return
        try:
            with self._lock:
                step = self._current_step_locked()
                if step is None or step.settled or "sample" in step.claims:
                    return
                claim = self._claim_finish()
                if claim is not None:
                    step.claims["sample"] = claim
        except Exception:
            self._disable()

    def end_sample(self, read_now: bool) -> None:
        """sample_tokens is returning. read_now: the host already waited for this step (synchronous runs)."""
        if not self.enabled:
            return
        pending, held, failed = [], False, False
        try:
            with self._lock:
                step = self._current_step_locked()
                if step is not None:
                    step.settled = True
                if read_now:
                    self._collect_locked(pending)
                    held = self._hold_write_locked(pending)
        except Exception:
            failed = True
        finally:
            self._flush(pending, held)
        if failed:
            self._disable()

    # ---- called from the thread that consumes the async output, or anywhere ---------------------------------------
    def collect(self) -> None:
        """Read completed steps and write their records in step order."""
        if not self.enabled:
            return
        pending, held, failed = [], False, False
        try:
            with self._lock:
                self._collect_locked(pending)
                held = self._hold_write_locked(pending)
        except Exception:
            failed = True
        finally:
            self._flush(pending, held)
        if failed:
            self._disable()

    def release_all(self) -> None:
        """Write every held record without device values (process exit, or after an unexpected error)."""
        pending, held = [], False
        try:
            if not self._lock.acquire(timeout=_EXIT_WAIT_S):
                return  # another thread is stuck inside; vLLM's pd_release_claims writes what has returned
            try:
                while self._steps:
                    self._release_locked(self._steps[0], pending)
                if pending:
                    held = self._write_lock.acquire(timeout=_EXIT_WAIT_S)
            finally:
                self._lock.release()
        except Exception:
            pass
        self._flush(pending, held, wait=False)

    # ---- internals -------------------------------------------------------------------------------------------------
    def _execution_id(self):
        try:
            return (self._current_context() or {}).get("execution_id")
        except Exception:
            return None

    def _current_step_locked(self) -> _Step | None:
        if not self._steps:
            return None
        step = self._steps[-1]
        return step if step.execution_id == self._execution_id() else None

    def _pair(self, stage: str):
        if self._capturing():
            return None
        with self._lock:
            step = self._current_step_locked()
            if step is None or step.slot is None or step.broken or step.settled:
                return None
            if stage in step.recorded or stage in step.repeated:
                # Called twice in one step: the host value sums both calls; one pair cannot, so no device value.
                step.repeated.add(stage)
                step.recorded.discard(stage)
                return None
            events = self._events[step.slot]
            if stage not in events:
                events[stage] = (self._new_event(), self._new_event())
            return events[stage]

    def _mark_broken(self) -> None:
        try:
            with self._lock:
                step = self._current_step_locked()
                if step is not None:
                    step.broken = True
        except Exception:
            pass

    @staticmethod
    def _duration_ns(start: Any, end: Any) -> int | None:
        ms = start.elapsed_time(end)
        if isinstance(ms, (int, float)) and not isinstance(ms, bool) and math.isfinite(ms) and ms >= 0:
            return int(round(ms * 1_000_000))
        return None

    def _collect_locked(self, pending: list) -> None:
        self._reap_parked_locked()
        while self._steps:
            step = self._steps[0]
            if not step.settled:
                return
            values: dict[str, int] = {}
            done = True
            if not step.broken and step.slot is not None:
                try:
                    events = self._events[step.slot]
                    for stage in sorted(step.recorded):
                        start, end = events[stage]
                        if not (end.query() and start.query()):
                            done = False
                            break
                        value = self._duration_ns(start, end)
                        if value is not None:
                            values[stage] = value
                except Exception:
                    step.broken = True
            if not done and not step.broken and self._seq - step.seq < SLOTS:
                return  # not yet; a later read point takes it
            if done and not step.broken:
                for stage, ns in values.items():
                    claim = step.claims.get(self._phase_of[stage])
                    if claim is not None:
                        try:
                            claim.set_stage_fields(stage, device_duration_ns=ns)
                        except Exception:
                            pass
            if step.slot is not None and (not done or step.broken):
                self._park_locked(step.slot)
            self._release_locked(step, pending)

    def _release_locked(self, step: _Step, pending: list) -> None:
        self._steps.popleft()
        if step.slot is not None and self._owner[step.slot] is step:
            self._owner[step.slot] = None
        for phase in ("execute", "sample"):
            claim = step.claims.get(phase)
            if claim is not None:
                pending.append(claim)

    def _park_locked(self, slot: int) -> None:
        """A step given up before its events completed: the next step on this slot gets new event objects, and the
        old ones wait here until they complete (a full queue drops the oldest and counts it)."""
        self._parked.append(self._events[slot])
        self._events[slot] = {}
        if len(self._parked) > _PARKED_MAX:
            self._parked.popleft()
            self._parked_dropped += 1

    def _reap_parked_locked(self) -> None:
        for _ in range(len(self._parked)):
            events = self._parked.popleft()
            try:
                done = all(end.query() and start.query() for start, end in events.values())
            except Exception:  # never let a parked event switch the timing off
                done = False
            if not done:
                self._parked.append(events)

    def _hold_write_locked(self, pending: list) -> bool:
        """Called holding _lock: take the write lock before leaving it, so records leave in collection order."""
        if not pending:
            return False
        self._write_lock.acquire()
        return True

    def _flush(self, pending: list, held: bool, wait: bool = True) -> None:
        """Called holding no lock. held is false with records only on an error path or at exit."""
        if not pending:
            return
        if not held and wait:
            held = self._write_lock.acquire(timeout=_WRITE_WAIT_S)
        try:
            for claim in pending:
                try:
                    claim.release()
                except Exception:
                    pass
        finally:
            if held:
                self._write_lock.release()

    def _disable(self) -> None:
        self.enabled = False
        self.release_all()


# ---- runner hooks: one call per site, never raising ------------------------------------------------------------------
_DISABLED = DeviceTiming(enabled=False)


def _is_decode_node(diag: Any, vllm_config: Any) -> bool:
    """vllm-ascend's own condition, through the vLLM patch's shared function. Also requires the
    three spans to be registered there, so an older vLLM patch leaves this at the base behaviour instead of a half-on
    state (the Worker startup line then lists no runner_stages, which the upgrade check catches)."""
    try:
        is_pd_decode = getattr(diag, "is_pd_decode", None)
        if is_pd_decode is None or not is_pd_decode(vllm_config):
            return False
        spans = getattr(diag, "_SPANS", {})
        return all("runner." + name in spans for name in OPTIONAL_STAGES)
    except Exception:
        return False


def _timing(runner, create: bool = False) -> DeviceTiming:
    timing = getattr(runner, "_pd_device_timing", None)
    if timing is not None or not create:
        return timing or _DISABLED
    try:
        from vllm.v1.metrics import pd_diagnostics as diag

        tp_rank = diag.current().get("tp_rank")
    except Exception:
        return _DISABLED
    if tp_rank is None:  # outside a worker_summary step: decide later
        return _DISABLED
    timing = DeviceTiming.for_runner(tp_rank, getattr(runner, "vllm_config", None))
    try:
        runner._pd_device_timing = timing
    except Exception:
        return _DISABLED
    return timing


def begin_execute(runner) -> None:
    try:
        _timing(runner, create=True).begin_execute()
    except Exception:
        pass


def execution(method):
    """Decorator of the runner's execute_model: vLLM's pd_execution (the step's execute record and context) around
    the whole call, and begin_execute() at its start, inside that context."""
    from vllm.v1.metrics.pd_hooks.worker import pd_execution

    @functools.wraps(method)
    def begun(self, *args, **kwargs):
        try:
            scheduler_output = args[0]
            dummy_run = kwargs.get("dummy_run", args[2] if len(args) > 2 else False)
            real = not dummy_run and scheduler_output.total_num_scheduled_tokens > 0
        except Exception:
            real = True
        if real:
            begin_execute(self)
        else:
            _timing(self).collect()  # read finished steps only: no new step, no forced release
        return method(self, *args, **kwargs)

    return pd_execution(begun)


def sample(method):
    """Decorator of the runner's sample_tokens: vLLM's pd_sample (the step's sample record)."""
    from vllm.v1.metrics.pd_hooks.worker import pd_sample

    return pd_sample(method)


def measure(runner, stage: str):
    try:
        return _timing(runner).measure(stage)
    except Exception:
        return _DISABLED.measure(stage)


@contextmanager
def stage(runner, name: str):
    """An optional stage: the host span and the device events together, or nothing at all when this stage is off. Off is
    the whole stage, so a node that does not measure it writes the same record as without the optional stages."""
    span = None
    measured = None
    try:
        timing = _timing(runner)
        if name in timing.stages:
            measured = timing.measure(name)
            from vllm.v1.metrics import pd_diagnostics as diag

            span = diag.span("runner." + name)
    except Exception:
        span = None
    if span is None and measured is None:
        yield
        return
    if span is None:  # measured, but the host span could not be opened
        with measured:
            yield
        return
    if measured is None:
        with span:
            yield
        return
    with span, measured:
        yield


def forward(runner, run: Any) -> Any:
    """run (the runner's `partial(self.model, ...)`) such that each call is the step's forward point: the
    runner.forward span and the "forward" device events around the model call."""
    from vllm.v1.metrics import pd_diagnostics as diag

    @functools.wraps(run)
    def timed_run(*args, **kwargs):
        with diag.span("runner.forward", completion="host_return"), measure(runner, "forward"):
            return run(*args, **kwargs)

    return timed_run


def sampling(runner, algorithm: str, call: Any) -> Any:
    """call() (the sampler or rejection sampler call) as the step's sampling point: the runner.sampling span and the
    "sampling" device events around it."""
    from vllm.v1.metrics import pd_diagnostics as diag

    with diag.span("runner.sampling", algorithm=algorithm, completion="host_return"), measure(runner, "sampling"):
        return call()


def staged_function(runner, name: str):
    """Decorator: every call of the decorated function is the optional stage `name`, as if its whole body were in
    `with stage(runner, name):`. For the runner's local closures, decorated where they are defined."""

    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            with stage(runner, name):
                return function(*args, **kwargs)

        return wrapped

    return decorate


def note_cudagraph_mode(runner, stats: Any = None, mode: Any = None) -> None:
    """The graph mode this step's target model actually ran in, onto the open execute record. Same gate as the optional
    stages, so a node that measures none of them writes the same record as without them."""
    try:
        if not _timing(runner).stages:
            return
        value = getattr(stats, "runtime_mode", None)
        if value is None:
            value = getattr(mode, "name", None)
        if value is None:
            return
        from vllm.v1.metrics import pd_diagnostics as diag

        batch = diag.current_batch()
        if batch is not None:
            batch.update(cudagraph_runtime_mode=str(value))
    except Exception:
        pass


def begin_sample(runner) -> None:
    try:
        _timing(runner).begin_sample()
    except Exception:
        pass


def end_sample(runner, read_now: bool, async_output=None) -> None:
    try:
        timing = _timing(runner)
        if async_output is not None and timing.enabled:
            async_output.pd_device_timing = timing
        timing.end_sample(read_now)
    except Exception:
        pass


_ASYNC_CLASSES: dict[type, type] = {}


def async_output_class(base: type) -> type:
    """base (vLLM's AsyncGPUModelRunnerOutput) with get_output() also reading this step's events afterwards."""
    cls = _ASYNC_CLASSES.get(base)
    if cls is None:

        class PdAsyncModelRunnerOutput(base):  # type: ignore[valid-type, misc]
            pd_device_timing = None

            def get_output(self):
                output = super().get_output()
                try:
                    timing = self.pd_device_timing
                    if timing is not None:
                        timing.collect()
                except Exception:
                    pass
                return output

        cls = _ASYNC_CLASSES[base] = PdAsyncModelRunnerOutput
    return cls


# ---- the V2 runner (vllm_ascend/worker/v2/model_runner.py over vLLM's gpu/model_runner.py) ---------------------------
# vLLM's V2 runner calls the timed stages itself (pd_hooks.worker: forward, sampling, device_stage, stage_begin and
# stage_end); it reaches this module only through the hooks installed on the runner here, so vLLM imports nothing of
# vllm-ascend. lm_head runs in sample_tokens on V2, so its device value goes into the sample record.
_PHASE_OF_STAGE_V2 = {**_PHASE_OF_STAGE, "lm_head": "sample"}


def begin_stage(runner, name: str):
    """Start of the stage `name` without a with block: (start of the host span, the open device measure), or None
    when this stage is off. A token never passed to end_stage() writes nothing."""
    try:
        timing = _timing(runner)
        if name not in timing.stages:
            return None
        start = time.monotonic_ns()
        measured = timing.measure(name)
        measured.__enter__()
        return name, start, measured
    except Exception:
        return None


def end_stage(runner, token) -> None:
    """End of the stage begin_stage() started: the device end event, then the host span runner.<name>, as stage()
    writes it."""
    try:
        name, start, measured = token
        measured.__exit__(None, None, None)
        end = time.monotonic_ns()
        from vllm.v1.metrics import pd_diagnostics as diag

        event = "runner." + name
        batch = diag.current_batch()
        if batch is not None and event in getattr(diag, "_SPANS", {}):
            batch.capture(event, start_ns=start, status="ok", end_ns=end, duration_ns=end - start)
    except Exception:
        pass


def _install_v2(runner) -> None:
    """The hooks vLLM's V2 runner looks up, and the V2 stage-to-record map on this runner's timing."""
    try:
        timing = getattr(runner, "_pd_device_timing", None)
        if timing is not None and timing is not _DISABLED and timing._phase_of is not _PHASE_OF_STAGE_V2:
            timing._phase_of = _PHASE_OF_STAGE_V2
        if getattr(runner, "_pd_device_stage", None) is None:
            runner._pd_device_measure = functools.partial(measure, runner)
            runner._pd_device_stage = functools.partial(stage, runner)
            runner._pd_device_begin = functools.partial(begin_stage, runner)
            runner._pd_device_end = functools.partial(end_stage, runner)
    except Exception:
        pass


def execution_v2(method):
    """Decorator of the V2 runner's execute_model: execution(), and the hooks installed once the timing exists."""

    @functools.wraps(method)
    def hooked(self, *args, **kwargs):
        _install_v2(self)
        return method(self, *args, **kwargs)

    return execution(hooked)


def _read_after_output(timing: DeviceTiming, output: Any) -> None:
    """The Worker calls get_output() on the V2 runner's AsyncOutput for synchronous and asynchronous runs alike: read
    this step's events after it, on that instance (vLLM creates the object).

    The replacement holds the class's method and a weak reference to the instance, so the instance does not refer to
    itself through it: the object is freed by reference counting as soon as the Worker drops it, as without the patch.
    An instance that already carries its own get_output, or cannot be weakly referenced, is left as it is."""
    method = getattr(type(output), "get_output", None)
    if method is None or "get_output" in getattr(output, "__dict__", {}):
        return
    try:
        ref = weakref.ref(output)
    except TypeError:
        return

    def get_output_then_read():
        instance = ref()
        if instance is None:  # the caller holds the instance while it calls this; kept for safety
            raise ReferenceError("AsyncOutput already released")
        result = method(instance)
        timing.collect()
        return result

    output.get_output = get_output_then_read


def sample_v2(method):
    """Decorator of the V2 runner's sample_tokens: sample(), the step's sample record held at the start, and the
    events read after the returned output's get_output()."""

    @functools.wraps(method)
    def held(self, *args, **kwargs):
        begin_sample(self)
        output = method(self, *args, **kwargs)
        try:
            timing = _timing(self)
            timing.end_sample(False)
            if timing.enabled and output is not None:
                _read_after_output(timing, output)
        except Exception:
            pass
        return output

    return sample(held)
