"""Two configurations that change which of the five stages a step reports,
pinned to the upstream code that causes them (contract I1, calibration
register R-40 and R-18; coverage gaps of direction I, rows 4 and 8):

* batch-sharded sampling: ``GPUModelRunner.sample`` takes the logits from
  ``compute_logits_local`` and the vocabulary all-to-all, so the boundary
  vllm-ascend binds to ``compute_sample_logits`` is never recorded;
  ``lm_head`` and ``sampling`` are ``None``, the other stages are timed;
* the full ACL graph: it captures the target model's forward alone. The
  logits and the sampling run in Python after the replay, where vllm-ascend
  records their boundaries, so a replayed step is timed on every stage like
  an eager one. The precision of an event recorded across a replay is for
  the 910B measurement; what is pinned here is where the boundaries are.
"""

import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from tests.ut.worker.test_step_stage_timing import (
    _DEVICE,
    _event_us,
    _record_step,
    _ring,
    _run_step,
    _timed_runner,
    upstream_model_execution_patches,
)
from vllm_ascend.worker.v2 import step_timing as st
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@pytest.fixture(autouse=True)
def _device():
    _DEVICE.reset()
    yield
    _DEVICE.reset()


@pytest.fixture
def upstream_model_execution():
    """The upstream bodies and the device layer the runner tests replace
    (``test_step_stage_timing``), as that module's fixture of the same name."""
    with upstream_model_execution_patches():
        yield


def _calls(node: ast.AST, name: str) -> int:
    """How often ``node`` calls a function or method ``name``."""
    return sum(
        1
        for inner in ast.walk(node)
        if isinstance(inner, ast.Call)
        and (
            (isinstance(inner.func, ast.Attribute) and inner.func.attr == name)
            or (isinstance(inner.func, ast.Name) and inner.func.id == name)
        )
    )


def test_upstream_sharded_sampling_path_does_not_call_compute_sample_logits():
    """``GPUModelRunner.sample`` under ``--enable-batch-sharded-sampling``
    (vLLM v0.35.0): the branch taken when ``batch_sharder`` is set computes
    the local logits and exchanges the vocabulary shards; only the other
    branch asks ``model_state.compute_sample_logits``, the call whose
    wrapper records the ``lm_head``/``sampling`` boundary
    (``step_timing.bind_logits_boundary``)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(GPUModelRunner.sample)))
    branches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "self.batch_sharder is not None"
    ]
    assert len(branches) == 1
    sharded, plain = branches[0].body, branches[0].orelse
    assert _calls(ast.Module(body=sharded, type_ignores=[]), "compute_logits_local") == 1
    assert _calls(ast.Module(body=sharded, type_ignores=[]), "all_to_all_vocab_shards") == 1
    assert _calls(ast.Module(body=sharded, type_ignores=[]), "compute_sample_logits") == 0
    assert _calls(ast.Module(body=plain, type_ignores=[]), "compute_sample_logits") == 1


def _sharded_sample(self, hidden_states, input_batch, grammar_output):
    """The upstream ``sample`` of that branch, reduced to what the timing
    sees: no call of ``compute_sample_logits``; the sampler still runs."""
    self.model.compute_logits_local(hidden_states)
    return SimpleNamespace(num_sampled=1, num_rejected=0), 1, 0


def test_batch_sharded_sampling_leaves_lm_head_and_sampling_untimed(upstream_model_execution):
    """R-40: the logits boundary is never recorded, so ``lm_head`` and
    ``sampling`` cannot be separated from the step and are ``None``;
    ``prepare_inputs``, ``forward`` and the sampling end are timed as
    usual, and the step is not dropped or delayed."""
    runner = _timed_runner({st.FORWARD_START: 100.0, st.FORWARD_END: 5000.0, st.SAMPLING_END: 650.0})
    runner.model = SimpleNamespace(compute_logits_local=lambda hidden: "local logits")

    with patch.object(GPUModelRunner, "sample", _sharded_sample):
        output = _run_step(runner)
    _DEVICE.complete_to(_DEVICE.enqueue_us)

    assert output.get_output().ascend_step_us == pytest.approx([100, 5000, None, None, None], abs=1)
    # The 650 us of sampling belong to no stage: the boundary before them is missing.
    assert runner._step_ring.tripped is None and runner._step_ring.enabled is True


def test_full_graph_captures_the_model_forward_and_replays_hidden_states():
    """R-18's premise, corrected for vLLM v0.35.0 on vllm-ascend 42814612d:
    the FULL graph records ``model(**model_inputs)`` and the copy of its
    output into a persistent buffer, nothing else. The replay returns the
    hidden states; the logits (``compute_sample_logits``) and the sampler
    run afterwards in ``GPUModelRunner.sample``, called from
    ``sample_tokens``: outside the graph. So ``lm_head`` and ``sampling``
    are not swallowed by the graph capture and do not become ``None`` on a
    replayed step."""
    capture = inspect.getsource(ModelCudaGraphManager.capture)
    assert "model_output = model(**model_inputs)" in capture
    assert "store_capture_output(num_tokens, model_output)" in capture
    assert "compute_sample_logits" not in capture and "compute_logits" not in capture
    assert ".sample(" not in capture

    replay = inspect.getsource(ModelCudaGraphManager.run_fullgraph)
    assert "super().run_fullgraph(desc)" in replay
    assert "return hidden_states" in replay
    assert ".replay()" in inspect.getsource(CudaGraphManager.run_fullgraph)

    execute = inspect.getsource(GPUModelRunner.execute_model)
    assert "self.cudagraph_manager.run_fullgraph(batch_desc)" in execute
    assert "self.sample(" in inspect.getsource(GPUModelRunner.sample_tokens)

    # vllm-ascend replays that graph and computes nothing more in the replay.
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    ascend = inspect.getsource(ModelAclGraphManager.run_fullgraph)
    assert "super().run_fullgraph(desc)" in ascend
    assert "compute_sample_logits" not in ascend and "compute_logits" not in ascend


def test_replayed_step_records_its_boundaries_outside_the_graph():
    """Where vllm-ascend records the boundaries of a FULL-graph step:
    ``prepare_inputs`` at the entry of ``NPUModelRunner.execute_model``,
    ``forward`` around the upstream ``execute_model`` (which replays the
    graph), ``lm_head``/``sampling`` around ``compute_sample_logits`` in
    ``NPUModelRunner.sample`` — all after the replay returned, never inside
    the captured region."""
    execute = inspect.getsource(NPUModelRunner.execute_model)
    assert execute.index("timing.mark(step_timing.PREPARE_START)") < execute.index("super().execute_model(")
    assert execute.index("super().execute_model(") < execute.index("timing.mark(step_timing.FORWARD_END)")
    sample = inspect.getsource(NPUModelRunner.sample)
    assert "timing.mark(step_timing.SAMPLING_END)" in sample
    # The logits boundary is bound once the model state exists: at the end of load_model(), after the
    # upstream load created it. ``__init__`` binds nothing: it has no model state yet, and ``sample()``
    # only binds a model state that appeared since (a sleep/wake-up creates a new one).
    create = inspect.getsource(NPUModelRunner._create_step_timing)
    assert "bind_logits_boundary" not in create
    load_model = inspect.getsource(NPUModelRunner.load_model)
    assert load_model.index("super().load_model(") < load_model.index("step_timing.bind_logits_boundary(")
    assert "step_timing.bind_logits_boundary(self.model_state, timing)" in sample


def test_a_replayed_step_is_timed_on_every_stage():
    """A replayed step is not a capture (``capturing`` is false) and records
    the whole chain: the ring reports all five stages, as for an eager step.
    The event precision across a replay is left to the 910B measurement."""
    ring = _ring()
    _DEVICE.capturing = False
    durations = [120.4, 90050.0, 1830.6, 410.2, 7700.9]
    step = _record_step(ring, durations)
    _DEVICE.complete_to(_event_us(step, st.DRAFT_END))

    assert ring.read(step) == pytest.approx(durations, abs=1)
    assert sum(ring.read(step)) == pytest.approx(ring.span_us(step, st.PREPARE_START, st.DRAFT_END), abs=3)
