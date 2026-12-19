# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Symbols of vLLM and vllm-ascend that the step timing and the trace rely on.

A vLLM sync that renames or moves one of them turns this test red, so the
adaptation is made in the sync's own change instead of silently losing a
stage value or a timeline point.
"""

import dataclasses
import importlib
import inspect

import pytest
import regex as re

from vllm_ascend import envs
from vllm_ascend.trace.hooks import PLATFORM_TARGETS, WORKER_TARGETS


def _params(function) -> set[str]:
    return set(inspect.signature(function).parameters)


def _names(function) -> set[str]:
    return {field.name for field in dataclasses.fields(function)}


def test_step_timing_relies_on_these_vllm_symbols():
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker.gpu.async_utils import AsyncOutput, StepTimingCollector
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    from vllm_ascend.worker.v2 import step_timing as st

    # The output subclass copies the upstream fields and is sent like the base class.
    assert dataclasses.is_dataclass(ModelRunnerOutput) and "sampled_token_ids" in _names(ModelRunnerOutput)
    assert issubclass(st.AscendModelRunnerOutput, ModelRunnerOutput)
    assert {"self"} <= _params(AsyncModelRunnerOutput.get_output)

    # The async output keeps the step's ModelRunnerOutput until get_output().
    assert "self.model_runner_output = model_runner_output" in inspect.getsource(AsyncOutput.__init__)
    assert "return self.model_runner_output" in inspect.getsource(AsyncOutput.get_output)

    # The forward boundary is the collector hook the runner calls before the model.
    assert st.StepTimingCollector is StepTimingCollector
    assert {"self"} <= _params(StepTimingCollector.forward_start)
    runner_init = inspect.getsource(GPUModelRunner.__init__)
    assert "self.step_timing = StepTimingCollector()" in runner_init
    assert "self.step_timing.forward_start()" in inspect.getsource(GPUModelRunner.execute_model)

    # The logits boundary: the sample path asks the model state, then samples.
    assert {"self", "hidden_states"} <= _params(ModelState.compute_sample_logits)
    sample_source = inspect.getsource(GPUModelRunner.sample)
    assert "compute_sample_logits(" in sample_source and "self.sampler(" in sample_source

    # The output of the last pipeline stage's TP rank 0 is the one the engine consumes.
    assert "return self.model_runner_output" in inspect.getsource(AsyncOutput.get_output)


def test_stage_timing_switch_is_a_bool_env_defaulting_to_on(monkeypatch):
    read = envs.env_variables["VLLM_ASCEND_STEP_STAGE_TIMING"]

    monkeypatch.delenv("VLLM_ASCEND_STEP_STAGE_TIMING", raising=False)
    assert read() is True
    monkeypatch.setenv("VLLM_ASCEND_STEP_STAGE_TIMING", "0")
    assert read() is False
    monkeypatch.setenv("VLLM_ASCEND_STEP_STAGE_TIMING", "1")
    assert read() is True
    monkeypatch.setenv("VLLM_ASCEND_STEP_STAGE_TIMING", "yes")
    with pytest.raises(ValueError, match="VLLM_ASCEND_STEP_STAGE_TIMING"):
        read()
    assert envs.env_variables["VLLM_ASCEND_STEP_STAGE_TIMING"].__name__ == "<lambda>"


@pytest.mark.parametrize(
    "target",
    [*PLATFORM_TARGETS, *WORKER_TARGETS],
    ids=lambda target: f"{target.class_name}.{target.function}",
)
def test_every_trace_target_resolves_and_its_hooks_read_named_parameters(target):
    try:
        owner = importlib.import_module(target.module)
        if target.class_name is not None:
            owner = getattr(owner, target.class_name)
        function = getattr(owner, target.function)
    except (ImportError, AttributeError):
        assert target.optional, f"{target.module}:{target.class_name}.{target.function} is missing"
        return

    parameters = _params(function)
    if target.on_item is not None:
        assert inspect.isasyncgenfunction(function), f"{target.function} is no longer an async generator"
    for hook in (target.on_enter, target.on_exit, target.on_item):
        if hook is None:
            continue
        reads = set(re.findall(r'arguments(?:\[|\.get\()"(\w+)"', inspect.getsource(hook)))
        assert reads <= parameters, f"{hook.__name__} reads {reads - parameters}, which {target.function} does not take"


def test_connector_stats_reach_the_loggers_through_the_upstream_channel():
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.metrics.stats import SchedulerStats

    assert {"aggregate", "is_empty", "reduce", "reset", "to_dict"} <= set(dir(KVConnectorStats))
    assert "data" in _names(KVConnectorStats)
    assert "kv_connector_stats" in _names(SchedulerStats)
    # The scheduler merges the worker and scheduler stats, then puts their dict on SchedulerStats.
    # The patched scheduler of this branch replaces the name; read the upstream base.
    upstream = next(cls for cls in Scheduler.__mro__ if cls.__module__ == "vllm.v1.core.sched.scheduler")
    scheduler_source = inspect.getsource(upstream)
    assert "self.connector.get_kv_connector_stats()" in scheduler_source
    assert "kv_connector_stats.to_dict()" in scheduler_source
    # The trace reads the waiting queue and the request status around schedule():
    # a request starts waiting for a remote KV inside that call, by status.
    assert "RequestStatus.WAITING_FOR_REMOTE_KVS" in inspect.getsource(upstream.schedule)
    assert "self.waiting" in inspect.getsource(upstream.__init__)
    assert "status" not in vars(__import__("vllm.v1.request", fromlist=["Request"]).Request)

    from vllm.v1.metrics import loggers

    logging_source = inspect.getsource(loggers.LoggingStatLogger.record)
    assert "if kv_connector_stats := scheduler_stats.kv_connector_stats:" in logging_source
    assert "self.kv_connector_logging.observe(kv_connector_stats)" in logging_source


def test_platform_trace_patch_mounts_the_platform_scope_and_nothing_else():
    # The platform package imports this module when the trace is on.
    import vllm_ascend.patch.platform.patch_trace as platform_patch
    import vllm_ascend.trace as trace

    assert callable(trace.apply_trace_patches)
    assert 'apply_trace_patches("platform")' in inspect.getsource(platform_patch)
    assert [name for name in vars(platform_patch) if not name.startswith("__")] == ["apply_trace_patches"]
