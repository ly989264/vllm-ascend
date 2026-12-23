# vLLM Ascend Trace

This directory provides the lightweight timeline tracing used to analyze
vLLM-Ascend disaggregated prefill/decode requests.

## Enable Trace

Trace is disabled by default. Enable it with:

```bash
export VLLM_ASCEND_TRACE=1
```

The legacy `OMNI_NPU_VLLM_PATCHES` switch is not used by vLLM-Ascend trace.
It can remain in an old launch script, but it does not enable this trace path.

### Switch behavior

Everything in this directory is gated by `VLLM_ASCEND_TRACE`. Unless the
variable is set to `1`:

- importing `vllm_ascend.patch.platform.patch_trace` does not replace
  `vllm.v1.request.Request.status` nor
  `OpenAIServingChat.chat_completion_stream_generator`, and no namelist target
  is wrapped;
- importing `vllm_ascend.patch.worker.patch_trace` does not wrap any worker
  target.

In other words, a service started without the switch runs the unmodified vLLM
code paths.

## Environment Variables

Required:

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=prefill        # or decode
```

If `ROLE` is not set, action records are written with the role `unknown`
(`Role:unknown_<ip>`); no underscore is added to the role name, so the role
and the IP stay separable. The `profile:`, `profile_mainmodel:` and
`profile_mtpmodel:` records use `get_role()` (same normalization, `unknown`
when unset), so `ROLE` should always be set on both node types.

Optional but recommended:

```bash
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace
export PROFILING_NAMELIST=/path/to/tracelogger_namelist.yml
```

If `PROFILING_NAMELIST` is not set, vLLM-Ascend uses the packaged default:

```text
vllm_ascend/trace/tracelogger_namelist.yml
```

If `PROFILING_NAMELIST` is set, the custom YAML is loaded first and the
packaged default YAML is loaded afterwards. A target that has already been
wrapped is skipped, so duplicate wrapping is avoided.

## Example: Prefill Node

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=prefill
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace/prefill
export PROFILING_NAMELIST=/path/to/vllm_ascend/trace/tracelogger_namelist.yml

vllm serve ...
```

## Example: Decode Node

```bash
export VLLM_ASCEND_TRACE=1
export ROLE=decode
export TRACE_OUTPUT_DIRECTORY=/tmp/vllm_ascend_trace/decode
export PROFILING_NAMELIST=/path/to/vllm_ascend/trace/tracelogger_namelist.yml

vllm serve ...
```

## YAML Format

The YAML format follows the original omni trace style:

```yaml
type: marker
targets:
  - module: "vllm.v1.core.sched.scheduler:Scheduler"
    trace_scope: platform
    function_name: schedule
    entry_operation: |
      ...
    exit_operation: |
      ...
```

Supported fields:

- `type`: currently `marker` and `timer` are supported.
- `targets[].module`: module path, optionally followed by `:ClassName`.
- `targets[].function_name`: function or method to wrap.
- `targets[].entry_operation`: Python snippet executed before the function.
- `targets[].exit_operation`: Python snippet executed after the function returns normally.
- `targets[].finally_operation`: Python snippet executed after the function returns OR
  raises / is cancelled; meant for cleanup (releasing a re-entry guard, forgetting a
  remembered request) that must not be skipped by a failure.
- `targets[].trace_scope`: optional `platform` or `worker`.

If `trace_scope` is missing, vLLM-Ascend falls back to module-prefix filtering
for compatibility with old YAML files.

The snippets of one call share one namespace: a variable assigned by the entry
snippet (for example a start time) is read back by the exit snippet of the same
call with `globals().get(...)`. Timings are therefore never stored on the
wrapped object, and steps that overlap each other (asynchronous scheduling)
cannot overwrite the timing of another step.

## Patch Scope

`platform` trace targets cover the API server, OpenAI serving, engine core,
scheduler, KV cache manager, and request status.

`worker` trace targets cover the NPU model runner, the MTP speculator, and the
Mooncake KV transfer workers.

If a target module, class, or function is not available in the current runtime,
the target is skipped with a warning and service startup continues.

### Targets adapted to vLLM 0.35.0

- Render / tokenize: `OpenAIServingChat.render_chat_request` is the entry of
  the chat render step in vLLM 0.35.0. Its hooks produce
  `Get prefill engine request and start pickle` and
  `Finish process request in prefill engine`, from which the offline tool
  derives the tokenizer queue time and the tokenizer time. Both records carry
  the request id exactly as vLLM uses it in the engine
  (`chatcmpl-<X-Request-Id header or request.request_id>`), read-only.
- `create_chat_completion`: the request object is never modified. Requests
  without an `X-Request-Id` header get their API-level record when vLLM has
  created the request, under the id vLLM assigned.
- Scheduler: hooks whose overrides call `super()` (`update_from_output`,
  `add_request`, `_update_from_kv_xfer_finished`) are installed on vLLM's own
  `Scheduler` class, exposed as
  `vllm_ascend.patch.platform.patch_trace:UpstreamScheduler`. `schedule()` is
  installed on every class that overrides it without calling `super()`:
  the default scheduler (`vllm.v1.core.sched.scheduler:Scheduler`),
  `RecomputeScheduler`, and `DyntraLBScheduler`. The upstream entry also covers
  every scheduler that does not override `schedule()` at all, notably
  `AsyncScheduler`, `LayerwiseOffloadAsyncScheduler`, and
  `ShortRequestFirstAsyncScheduler` (never setattr on `AsyncScheduler` itself:
  it would shadow the `RecomputeScheduler` / `DyntraLBScheduler` entries in a
  multiple-inheritance MRO). Every scheduler class therefore runs each hook
  exactly once per call.
- Mooncake: `MooncakePullConnectorWorker.start_load_kv` /
  `get_transfer_results` produce `Start pull kv` / `Finish pull kv`; this is
  the path vLLM 0.35.0 uses (`get_transfer_results`). The layerwise push
  worker (`MooncakePushConnectorWorker`) produces the additional records
  `Start push kv` / `Finish push kv` on the prefill side and the pull records
  on the decode side. The legacy `MooncakeHybridConnector` worker keeps its
  own hooks.

## Engine-step records and the step key

The scheduler process writes one `profile:` record per non-empty step; the
worker processes write `profile_mainmodel:` (main model) and
`profile_mtpmodel:` (MTP draft model) for the same step. The records are joined
on their last field, the step key.

The key cannot travel inside `SchedulerOutput`: msgspec only serializes the
declared fields of the dataclass, so an attribute attached at runtime is lost
on the way to the workers. The scheduler side and the worker side therefore
compute the same key, `<stream tag>-<step index>-<content digest>`:

- the content digest hashes the request ids and the scheduled token counts of
  the step (fields that survive the transfer);
- the step index counts the non-empty steps of the process. vLLM hands every
  `schedule()` result to `execute_model()` exactly once, so the index advances
  in lockstep on both sides. Steady decode steps have identical content, which
  is why the index is required;
- the stream tag is derived from the first non-empty step of the process and
  keeps the keys of different engine-core processes (for example DP ranks)
  apart. It replaces the process id of the previous format.

The MTP record carries the key of the step whose tokens are being sampled:
`propose()` always runs right after the `execute_model()` call of its own step
inside the same worker process.

Limitations:

- Dummy batches, profiling runs, the synthetic steps of the kernel warmup
  (`_warmup*` / `_dummy_req_*` request ids) and empty steps do not get a key.
  A worker that is restarted (or that otherwise misses steps) counts from zero
  again, so its records no longer join the scheduler records of that engine.
- All TP and PP ranks of one step compute the same key, because they execute
  the same `SchedulerOutput`. The offline tool keeps one record per key.
- The step start time and the free-block count are carried on the
  `SchedulerOutput` object from `schedule()` to `update_from_output()` inside
  the engine-core process only; they are not needed by the workers.

## Fail-open behavior

A tracing failure never changes the inference behavior:

- the request status is stored before the trace record is written, and a
  failing record is dropped silently;
- the stream wrapper yields every chunk unchanged, even when a record cannot
  be written;
- the scheduler running queue is appended to before the record is written, and
  the engine-core input / output queue hooks return the original result of the
  queue operation;
- inside the snippets, timings and the step key are computed before any record
  is written, so a failing record cannot skip them.

## Output

Trace logs are written under `TRACE_OUTPUT_DIRECTORY`, one log file per
process, shared by every thread of the process (a forked child writes its own
file under its own pid):

```text
log_pid_<pid>.log
```

Action records keep the original report format:

```text
<<<Action: <action>; Timestamp:<seconds>; RequestID:<request_id>; Role:<role>_<ip>
```

The stream wrapper counts only chunks that carry generated content (text,
reasoning, or tool-call arguments) for `First decode output token`,
`Second decode output token`, and `Third decode output token`; role-only,
empty, usage-only, and malformed chunks are skipped.

Engine-step records use:

```text
profile: ...
profile_mainmodel: ...
profile_mtpmodel: ...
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
