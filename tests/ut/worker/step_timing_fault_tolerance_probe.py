"""Print the step timing ``Worker.sample_tokens`` returns with and without fault tolerance.

``test_step_stage_timing.py`` runs this module in a process of its own:
``vllm_ascend.worker.worker`` imports vLLM's CUDA memory allocator, which
needs ``libcuda``, and patches vLLM classes when it is imported; neither
belongs into the test process. The allocator is replaced by an empty
stand-in (the device library layer); sleep mode is not under test.

Two JSON lines are printed, for fault tolerance off and on: whether the
output is an ``AscendAsyncOutput``, whether a failing upstream ``get_output``
surfaces as the fault barrier's error, the five stages the output carries, and
how many dynamic classes the step timing makes. A third line is the output of
a step whose timed class carries no barrier while the worker has fault
tolerance on: its class and the stages it carries. A fourth line is a plain
``AsyncOutput`` of a rank that does not time, with fault tolerance on: the
worker must re-class it with the barrier.
"""

import contextlib
import json
import sys
import types
from types import SimpleNamespace

import tests.ut.conftest  # noqa: F401  (the NPU stand-ins of the unit tests)


def _without_cuda_memory_allocator() -> None:
    class _Allocator:
        @classmethod
        def get_instance(cls):
            return cls()

        def use_memory_pool(self, tag):
            return contextlib.nullcontext()

    cumem = types.ModuleType("vllm.device_allocator.cumem")
    cumem.CuMemAllocator = _Allocator
    sys.modules["vllm.device_allocator.cumem"] = cumem


def _stub_ascend_config() -> None:
    # What the autouse fixture of tests/ut/worker does for a bare runner.
    from vllm_ascend import ascend_config

    ascend_config._ASCEND_CONFIG = SimpleNamespace(
        finegrained_tp_config=ascend_config.FinegrainedTPConfig(),
        ascend_compilation_config=object(),
        eplb_config=ascend_config.EplbConfig(),
        ascend_warmup_config=SimpleNamespace(enable_early_kernel_warmup=False, enable_early_nz_warmup=False),
    )


def main() -> None:
    _without_cuda_memory_allocator()
    _stub_ascend_config()
    from tests.ut.worker import test_step_stage_timing as timing

    with timing.upstream_model_execution_patches():
        for enable_fault_tolerance in (False, True):
            print(json.dumps(timing.worker_sample_tokens_step_us(enable_fault_tolerance)))
        print(json.dumps(timing.worker_keeps_the_class_of_a_subclassed_output()))
        print(json.dumps(timing.worker_reclasses_a_plain_output_with_fault_tolerance()))


if __name__ == "__main__":
    main()
