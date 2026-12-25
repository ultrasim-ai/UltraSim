# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A Megatron firing with pipeline parallelism, costed on hand-built stages: its report, a program
for each micro-batch count, and what it refuses before any trace."""

import dataclasses
import json
import types

import pytest

from tests import builders
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.training.batch import Batch, equal_rows
from ultrasim.frontend.training.megatron.engine import MegatronEngine, TracedPipeline

ROWS = equal_rows(1, 16)


class FakePricer:
    """`operator_cost.RecordingOpCallPricer`: every op call takes 1 ms and launches one kernel, on
    a machine that declares no compute capability. Attributes: `price`, `op_call_pricer`."""

    op_call_pricer = types.SimpleNamespace(accelerator=None)

    def price(self, op_call, mode: str) -> tuple[float, int, str]:
        return 1.0, 1, "measured"


def record_nothing(*_):
    """The engine's record step; every trace is given."""


def read_tiny_model(tmp_path, family: str) -> dict:
    config = builders.tiny_hf_config(tmp_path, family) / "config.json"
    return {"config": json.loads(config.read_text(encoding="utf-8"))}


def create_engine(tmp_path, *, train: bool = True) -> MegatronEngine:
    """A tiny dense model on two stages of one rank each on a full mesh, whose host takes 100 ns an
    operation and 1,000 ns a collective, a transfer and a drain."""
    categories = [
        ("launch", "megatron", f"{name} call", 100)
        for name in ("framework_forward", "framework_backward", "autograd_pass_start", "aten.mm")
    ]
    cuda_terms = [
        ("nccl_enqueue", "all_reduce", "call", 1_000, "measured"),
        ("sync", "device", "call", 1_000, "measured"),
    ]
    return MegatronEngine(
        read_tiny_model(tmp_path, "llama"),
        {
            "world_size": 2,
            "tensor_parallel": 1,
            "pipeline_parallel": 2,
            "expert_parallel": 1,
            "expert_tensor_parallel": 1,
        },
        train,
        "kernel_only",
        builders.sim_config_file(tmp_path, 2),
        3,
        0.0,
        "train",
        record_nothing,
        pricer=FakePricer(),
        host_profile=HostProfile(*builders.host_tables(tmp_path, categories, cuda_rows=cuda_terms)),
        eager_kernel_gap_ns=0.0,
    )


def hold_trace(engine: MegatronEngine, micro_batch_count: int) -> None:
    stages = builders.build_pipeline_stages(2, micro_batch_count)
    engine.traces[engine.trace_key(ROWS, micro_batch_count)] = TracedPipeline(stages, 0.0)


def test_pipeline_report_covers_mini_batches(tmp_path):
    engine = create_engine(tmp_path)
    hold_trace(engine, 2)

    report = engine.cost(Batch(ROWS, (2, 2, 2), 1), None)

    (sim_call,) = report["sim_calls"]
    assert report["engine_launches"] == ((3, sim_call.finish_ns / 1e9),)
    # each stage: two micro-batches of two 1 ms passes, and two 1 ms closing computes
    assert [stage.compute_s for stage in sim_call.stage_times] == [0.006, 0.006]
    for stage in sim_call.stage_times:
        assert min(stage.exposed_wait_s, stage.other_idle_s) >= 0
    # stage 1 waits for stage 0's first forward pass, 1 ms long
    assert sim_call.stage_times[1].exposed_wait_s > 0.001
    assert report["mini_batch"] == {
        name: {"finish_ns": 0} for name in ("gradient_zeroing", "gradient_sync", "optimizer_step")
    }
    # a micro-batch is 3,000 FLOPs on stage 0 and 6,000 on stage 1; six of their mean
    assert report["micro_batch_hardware_flops"] == report["micro_batch_model_flops"] == 27_000
    # one rank of each stage, six micro-batches
    assert report["micro_batch_operator_to_ms"] == {"aten::mm": 12.0, "aten::mm_backward": 12.0}
    assert report["micro_batch_label_to_ms"] == {"measured": 24.0}
    # one mini-batch's closing parts
    assert report["mini_batch_operator_to_ms"] == {"aten::zero_": 2.0, "aten::_fused_adam_": 2.0}
    assert report["mini_batch_label_to_ms"] == {"measured": 4.0}
    assert report["parameters"]["dense"] == 200
    assert {"cuda nccl_enqueue send", "cuda nccl_enqueue recv"} <= engine.host_profile.unmeasured


def test_pipeline_cost_groups_micro_batch_counts(tmp_path):
    engine = create_engine(tmp_path)
    hold_trace(engine, 2)
    hold_trace(engine, 4)

    report = engine.cost(Batch(ROWS, (2, 4, 2), 1), None)

    assert [count for count, _ in report["engine_launches"]] == [2, 1]
    short, long = report["sim_calls"]
    assert [short.stage_times[0].compute_s, long.stage_times[0].compute_s] == [0.006, 0.010]
    # eight micro-batches of a mean of 4,500 FLOPs
    assert report["micro_batch_hardware_flops"] == 36_000


@pytest.mark.parametrize(
    ("option", "loads", "condition"),
    [
        pytest.param("overlap_grad_reduce", None, "overlap_grad_reduce", id="overlap"),
        pytest.param("optimizer_cpu_offload", None, "optimizer_cpu_offload", id="offload"),
        pytest.param("expert_parallel", None, "expert_model_parallel_size 2", id="expert_parallel"),
        pytest.param("moe_model", None, "model of 2 MoE layers", id="moe_model"),
        pytest.param(None, ((1, 3),), "MoE loads", id="loads"),
    ],
)
def test_pipeline_cost_rejects_engine_option(tmp_path, monkeypatch, option, loads, condition):
    """An engine that no experiment's options were checked for."""
    monkeypatch.setenv("ULTRASIM_CACHE_DIR", str(tmp_path / "cache"))
    engine = create_engine(tmp_path)
    option_to_fields = {
        "overlap_grad_reduce": {"parallelism": {**engine.parallelism, "overlap_grad_reduce": True}},
        "optimizer_cpu_offload": {"optimizer_offload_fraction": 1.0},
        "expert_parallel": {"parallelism": {**engine.parallelism, "expert_parallel": 2}},
        "moe_model": {"model": read_tiny_model(tmp_path, "qwen3_moe")},
        None: {},
    }
    engine = dataclasses.replace(engine, **option_to_fields[option])

    with pytest.raises(NotImplementedError, match=f"{condition}.*pipeline_model_parallel_size 2"):
        engine.cost(Batch(ROWS, (2,), 1), loads)
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    ("train", "envelopes", "first_issue_ns", "condition"),
    [
        pytest.param(False, (), None, "forward-only pass", id="forward_only"),
        pytest.param(True, (ROWS, ROWS), None, "Batch.envelopes", id="envelopes"),
        pytest.param(True, (), {"micro_batch": [1]}, "first_issue_ns", id="first_issue"),
    ],
)
def test_pipeline_cost_rejects_before_trace(
    tmp_path, monkeypatch, train, envelopes, first_issue_ns, condition
):
    monkeypatch.setenv("ULTRASIM_CACHE_DIR", str(tmp_path / "cache"))
    engine = create_engine(tmp_path, train=train)
    batch = dataclasses.replace(Batch(ROWS, (2,), 1), envelopes=envelopes)

    with pytest.raises(NotImplementedError, match=f"{condition}.*pipeline_model_parallel_size 2"):
        engine.cost(batch, None, first_issue_ns)
    assert not (tmp_path / "cache").exists()
