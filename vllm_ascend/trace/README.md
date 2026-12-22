# vLLM Ascend Trace

This directory provides the on-demand timeline tracing used to analyze
vLLM-Ascend disaggregated prefill/decode requests. It is the **Mode 2**
diagnostic of the execution plane: it runs only when it is switched on and
is not meant to stay on in production. The resident mode never writes a
per-step record.

## What Mode 2 records

- Every timestamp and duration is read from the monotonic clock
  (`time.monotonic()`). Differences between two records of one process are
  exact; records of different processes or nodes are not comparable.
- The device time of the model execution stages comes from the step stage
  event ring of the model runner (`vllm_ascend/worker/v2/step_timing.py`).
  It needs the additional configuration key `enable_step_stage_timing`,
  whose default is `true` (`--additional-config '{"enable_step_stage_timing": false}'`
  switches it off).
- Records reach the log files through a writer thread. The calling thread
  only queues a line and never waits for the disk. The queue is bounded:
  when it is full, lines are dropped and a warning is logged once. When the
  files cannot be written, the writer stops after one warning.
- The timeline points are typed Python hooks in
  `vllm_ascend/trace/hooks.py`. Nothing is compiled from a string, and no
  attribute of a vLLM object is replaced by a logging stand-in:
  `Request.status` and `Scheduler.running` keep what vLLM defines. Requests
  that join the running queue, or that start waiting for a remote KV
  transfer, are logged from the scheduler's own state around
  `Scheduler.schedule()`.
- The `schedule()` boundary is wrapped on `Scheduler` and on
  `RecomputeScheduler` only. `DyntraLBScheduler`
  (`vllm_ascend/core/dyntra_lb_scheduler.py`) replaces `schedule()` with an
  implementation of its own that the trace does not wrap (F-40). With that
  scheduler the records of this boundary are missing: `try to schedule in
  waiting queue`, `Add need pulling sequence`, `success add to seq groups`,
  `Start append running sequence for decode`, `Prefill start execute_model`
  and `Start to send output`. The steps carry no step key then, so the
  `profile_stages` lines of the worker name the step as `-`.

## Enable Trace

Trace is disabled by default. Enable it with:

```bash
export VLLM_ASCEND_TRACE=1
```

The legacy `OMNI_NPU_VLLM_PATCHES` switch is not used by vLLM-Ascend trace.
It can remain in an old launch script, but it does not enable this trace path.

## Environment Variables

Required:

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=prefill        # or decode
```

Optional but recommended:

```bash
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace
```

`PROFILING_NAMELIST` and the YAML namelist are no longer read. The timeline
points are the hooks in `vllm_ascend/trace/hooks.py`.

## Example: Prefill Node

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=prefill
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace/prefill

vllm serve ...
```

## Example: Decode Node

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=decode
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace/decode

vllm serve ...
```

## Patch Scope

`platform` trace targets cover the chat completion request and its streamed
chunks in the API server, the engine core input and output queues, the
scheduler and the KV cache manager.

`worker` trace targets cover NPU model runner, the MTP speculator and the
MooncakeHybrid KV transfer worker.

If a target module, class, or function is not available in the current runtime,
the target is skipped with a warning and service startup continues.

When a scope has been applied, the patcher logs one startup line for it:
`ascend_diag_selfcheck item=trace.<scope> result=<ok|degraded> mounted=<n> expected=<m>`.
It is INFO with `result=ok` when every target of the scope is wrapped, and a
WARNING with `result=degraded` when some are missing. An optional target of a
component this build does not have is skipped without a message of its own, so
this line is the only signal that the point is missing.

## Output

Trace logs are written under `TRACE_OUTPUT_DIRECTORY`, one log file per
process/thread:

```text
log_pid_<pid>_tid_<tid>.log
```

Action records keep the original report format. The timestamp is a
monotonic-clock reading in seconds:

```text
<<<Action: <action>; Timestamp:<seconds>; RequestID:<request_id>; Role:<role>_<ip>
```

Engine-step records use:

```text
profile: ...
profile_mainmodel: ...
profile_mtpmodel: ...
profile_stages: ...
```

`profile_stages` is one line per timed step with the five device stages in
microseconds, in the fixed order prepare_inputs, forward, lm_head, sampling,
draft. The second field is the step key that the `profile:` and
`profile_mainmodel:` lines of the same step carry; a stage without a value
is `-`:

```text
profile_stages: <role>_<ip>|<step key>|<prepare_inputs>|<forward>|<lm_head>|<sampling>|<draft>
```

## Parse Logs

The parser is located at:

```text
tools/trace/parse_logs.py
```

It is an optional log-analysis tool. The analysis environment needs `pandas`
and `openpyxl` installed because the report is written as `.xlsx`.

Run:

```bash
python tools/trace/parse_logs.py /path/to/all_pd_logs_directory
```

Reports are generated in the input log directory:

```text
time_analysis.xlsx
engine_step.xlsx
```

The parser reads the action records and the `profile`, `profile_mainmodel`
and `profile_mtpmodel` lines; `profile_stages` lines are left to a separate
analysis and do not disturb the reports.
