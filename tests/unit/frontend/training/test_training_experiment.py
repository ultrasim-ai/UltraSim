# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The training experiment's option defaults, busiest server, task result and Megatron's chain, and
the FLOPs, operator times and launch counts a Megatron firing reports."""

import dataclasses

import pytest

from tests import builders
from tests.fakes import FakeLauncher, FakeOperation, FakeTimeline
from ultrasim.frontend.host_cost import HostProfile, Phase, Term
from ultrasim.frontend.task import TaskResult, issue_launch
from ultrasim.frontend.training.batch import Batch, equal_rows
from ultrasim.frontend.training.experiment import (
    busiest_server_ranks,
    calculate_utilization,
    check_pipeline_options,
    format_operator_section,
    mini_batch_chain,
    option,
    task_result,
)
from ultrasim.frontend.training.megatron.engine import (
    MegatronEngine,
    count_flops,
    merged_reports,
    sum_operator_ms,
    tally_launches,
)

pytestmark = pytest.mark.cpu_only


def test_training_option_default_and_declared():
    declared = dataclasses.make_dataclass(
        "MegatronFields", [("micro_batch_size", int, 1), ("x", int, 7)]
    )
    fields = {field.name: field for field in dataclasses.fields(declared)}

    with pytest.raises(ValueError):
        option({}, "micro_batch_size", fields)
    assert option({"micro_batch_size": 2}, "micro_batch_size", fields) == 2
    assert option({}, "x", fields) == 7


# megatron-core's fields that a pipeline's options are read from, at its defaults
pipeline_fields = {
    field.name: field
    for field in dataclasses.fields(
        dataclasses.make_dataclass(
            "PipelineFields",
            [
                ("virtual_pipeline_model_parallel_size", int | None, None),
                ("expert_model_parallel_size", int, 1),
                ("overlap_grad_reduce", bool, False),
                ("optimizer_cpu_offload", bool, False),
            ],
        )
    )
}


@pytest.mark.parametrize(
    ("options", "layer_count", "expert_layer_count", "message"),
    [
        pytest.param(
            {"virtual_pipeline_model_parallel_size": 2},
            *(8, 0),
            "virtual_pipeline_model_parallel_size 2 .*only the 1F1B schedule",
            id="virtual_stages",
        ),
        pytest.param(
            {"expert_model_parallel_size": 4},
            *(8, 0),
            "expert_model_parallel_size 4",
            id="expert_parallel",
        ),
        pytest.param({}, 8, 6, "model of 6 MoE layers", id="moe_model"),
        pytest.param({"overlap_grad_reduce": True}, 8, 0, "overlap_grad_reduce True", id="overlap"),
        pytest.param(
            {"optimizer_cpu_offload": True}, 8, 0, "optimizer_cpu_offload True", id="offload"
        ),
        pytest.param({}, 7, 0, "does not divide the model's 7 layers", id="uneven_layers"),
    ],
)
def test_pipeline_options_reject_unmodelled(options, layer_count, expert_layer_count, message):
    with pytest.raises(NotImplementedError, match=message) as error:
        check_pipeline_options(options, pipeline_fields, 2, layer_count, expert_layer_count)
    assert "training.options.pipeline_model_parallel_size 2" in str(error.value)
    # without a pipeline each is another path's to accept
    check_pipeline_options(options, pipeline_fields, 1, layer_count, expert_layer_count)


def test_pipeline_options_accept_dense_model():
    options = {"virtual_pipeline_model_parallel_size": 1}
    check_pipeline_options(options, pipeline_fields, 4, 8, 0)


def test_busiest_server_ranks_two_servers(tmp_path):
    config = builders.sim_config_file(tmp_path, 16, server_count=2)

    assert busiest_server_ranks(config, 12) == 8
    assert busiest_server_ranks(config, 4) == 4


def test_task_result_uses_launch_counts():
    report = {
        "sim_calls": (builders.sim_call(uses=7), builders.sim_call(finish_ns=2_000, uses=7)),
        "engine_launches": ((1, 0.001), (5, 0.002)),
        "pricer": None,
        "micro_batch_label_to_ms": {"measured": 6.0, "fallback_efficiency": 1.5},
        "mini_batch_label_to_ms": {"measured": 0.5},
        "micro_batch_hardware_flops": 0,
        "micro_batch_model_flops": 0,
        "micro_batch_operator_to_ms": {},
        "mini_batch_operator_to_ms": {},
    }

    result = task_result(report, (), None, 2)

    assert [call.uses for call in result.sim_calls] == [1, 5]
    assert [call.finish_ns for call in result.sim_calls] == [1_000, 2_000]
    # the micro-batches' priced ms as the report weighs them, each mini-batch scope once a
    # mini-batch
    assert result.label_to_ms == {"measured": 7.0, "fallback_efficiency": 1.5}


def test_count_flops_skips_recomputed():
    operations = [
        FakeOperation("mm.default", flops=100),
        FakeOperation("mm.default", flops=20, recomputed=True),
        FakeOperation("bmm.default", flops=3),
    ]

    # (hardware, model): the recomputed 20 are in the first alone
    assert count_flops(operations) == (123, 103)


def test_sum_operator_ms_names_regions():
    region = "bias_dropout_add_fused_train"
    operations = [
        FakeOperation("mm.default"),
        FakeOperation("add.Tensor", fused=region),
        FakeOperation("mul.Tensor", fused=region),
        FakeOperation("generic_gemm", op_name="te::generic_gemm", fused=region),
        FakeOperation("all_reduce", collective="all_reduce"),
        FakeOperation("mm.out"),
    ]

    operator_to_ms = sum_operator_ms(
        operations, [1_000_000, 2_000_000, 500_000, 4_000_000, 0, 3_000_000]
    )

    assert operator_to_ms == {"aten::mm": 4.0, region: 2.5, "te::generic_gemm": 4.0}


def build_utilization_report(
    hardware_flops: int, model_flops: int, operator_to_ms: dict, launch_count: int
) -> dict:
    """A micro-batch group's report: `launch_count` launches of one micro-batch, its FLOP sums and
    operator ms over them, and an optimizer step of 0.5 ms a mini-batch."""
    return {
        "sim_calls": (builders.sim_call(),),
        "engine_launches": ((launch_count, 0.001),),
        "pricer": None,
        "micro_batch_label_to_ms": {},
        "mini_batch_label_to_ms": {},
        "micro_batch_hardware_flops": hardware_flops,
        "micro_batch_model_flops": model_flops,
        "micro_batch_operator_to_ms": operator_to_ms,
        "mini_batch_operator_to_ms": {"aten::mm": 0.5, "aten::_foreach_add_": 2.0},
    }


# two micro-batch groups of one firing
utilization_reports = (
    build_utilization_report(1_000, 800, {"aten::mm": 6.0, "aten::add": 1.0}, 4),
    build_utilization_report(50, 40, {"aten::mm": 0.25, "aten::mul": 3.0}, 2),
)


def test_merged_reports_sums_utilization():
    merged = merged_reports(list(utilization_reports))

    assert merged["micro_batch_hardware_flops"] == 1_050
    assert merged["micro_batch_model_flops"] == 840
    assert merged["micro_batch_operator_to_ms"] == {
        "aten::mm": 6.25,
        "aten::add": 1.0,
        "aten::mul": 3.0,
    }
    # a mini-batch's closing parts run once a mini-batch, not once a group
    assert merged["mini_batch_operator_to_ms"] == {"aten::mm": 0.5, "aten::_foreach_add_": 2.0}


def test_task_result_carries_utilization():
    result = task_result(merged_reports(list(utilization_reports)), (), None, 3)

    # the micro-batches' ms as reported, the closing parts' three times
    assert result.operator_to_ms == {
        "aten::mm": 7.75,
        "aten::add": 1.0,
        "aten::mul": 3.0,
        "aten::_foreach_add_": 6.0,
    }
    assert (result.rank_hardware_flops, result.rank_model_flops) == (1_050, 840)


def test_calculate_utilization_scales_by_ranks():
    # one phase of 2 s on 4 ranks at a peak of 1,000 FLOPs a second: 8,000 FLOPs at the peak
    phases = (Phase("step", "gpu", (Term("engine", "simulated", 1, 2.0),)),)
    result = TaskResult(phases, (), None, None, {}, rank_hardware_flops=500, rank_model_flops=400)

    assert calculate_utilization(result, 4, 1_000.0) == {
        "model_flops": 1_600,
        "hardware_flops": 2_000,
        "peak_flops_per_s": 1_000.0,
        "mfu": 0.2,
        "hfu": 0.25,
    }


@pytest.mark.parametrize(
    ("has_pipeline_stages", "sentence"),
    [
        pytest.param(
            False, "The five operators with the most device time on the traced rank.", id="one_rank"
        ),
        pytest.param(
            True,
            "The five operators with the most device time, summed over one rank of each pipeline "
            "stage.",
            id="pipeline",
        ),
    ],
)
def test_format_operator_section_orders_top_five(has_pipeline_stages, sentence):
    operator_to_ms = {
        "aten::sum": 300.0,
        "te::rmsnorm_fwd": 1_000.0,
        "te::generic_gemm": 4_000.0,
        "aten::mul": 800.0,
        "aten::copy_": 400.0,
        "aten::mm": 2_500.0,
        "aten::add": 1_000.0,
    }

    # each share is of all seven operators' 10 s, and the two of 1 s are in name order
    assert format_operator_section(operator_to_ms, has_pipeline_stages) == f"""
## Operators

{sentence}

| operator | device_s | share |
| --- | --- | --- |
| `te::generic_gemm` | 4.0000 | 0.400 |
| `aten::mm` | 2.5000 | 0.250 |
| `aten::add` | 1.0000 | 0.100 |
| `te::rmsnorm_fwd` | 1.0000 | 0.100 |
| `aten::mul` | 0.8000 | 0.080 |
"""


@pytest.mark.parametrize(
    ("has_first", "is_split", "launch_counts", "closing_launch_count"),
    [
        pytest.param(False, False, [5], 5, id="plain"),
        pytest.param(True, False, [1, 4], 5, id="first_launch"),
        # one closing micro-batch a mini-batch, the other three not closing
        pytest.param(False, True, [2, 3], 2, id="split"),
    ],
)
def test_tally_launches_counts_match(
    tmp_path, has_first, is_split, launch_counts, closing_launch_count
):
    config = builders.sim_config_file(tmp_path, 2)

    def issue(finish_ns: int):
        launcher = FakeLauncher(timeline=FakeTimeline(finish_ns))
        return issue_launch(builders.compute_chain([40]), config, launcher)

    micro_batches = (2, 3)
    engine_launches, sim_calls, _, closing_launches = tally_launches(
        micro_batches,
        issue(1_000),
        issue(2_000) if has_first else None,
        issue(3_000) if is_split else None,
        is_split,
    )

    # the step time's counts and the counts the FLOPs and operator ms are multiplied by both cover
    # the five micro-batches
    non_closing_launches = sum(micro_batches) - closing_launches
    assert sum(count for count, _ in engine_launches) == closing_launches + non_closing_launches
    assert [count for count, _ in engine_launches] == launch_counts
    assert closing_launches == closing_launch_count
    assert len(sim_calls) == len(engine_launches)


# two mini-batches of two micro-batches, one 16-token row each
chain_batch = Batch(equal_rows(1, 16), (2, 2), 1)
# a training firing's report: four micro-batch launches of 2 us each, a gradient buffer of 1,024
# elements, and its mini-batch parts' launches, the gradient zeroing's 3 us, the gradient sync's
# 5 us and the optimizer step's 7 us
chain_report = {
    "parameters": {"expert": 0, "dense": 1_000, "gradient_elements": 1_024},
    "engine_launches": ((4, 2e-6),),
    "mini_batch": {
        "gradient_zeroing": {"finish_ns": 3_000},
        "gradient_sync": {"finish_ns": 5_000},
        "optimizer_step": {"finish_ns": 7_000},
    },
}


def report_without(part: str) -> dict:
    """`chain_report` with the mini-batch part `part` not recorded."""
    return {
        **chain_report,
        "mini_batch": {
            name: launch for name, launch in chain_report["mini_batch"].items() if name != part
        },
    }


def record_nothing(*_):
    """The engine's record step; the chain never traces."""


def create_chain_engine(tmp_path, **parallelism) -> MegatronEngine:
    """A training engine of four ranks at data parallel 4, two optimizer steps, its optimizer on
    the GPU, at `parallelism`'s extra settings; it only traces."""
    return MegatronEngine(
        {"config": {}},
        {
            "world_size": 4,
            "tensor_parallel": 1,
            "pipeline_parallel": 1,
            "expert_parallel": 1,
            "expert_tensor_parallel": 1,
            **parallelism,
        },
        True,
        "kernel_only",
        builders.sim_config_file(tmp_path, 4),
        2,
        0.0,
        "train",
        record_nothing,
    )


def create_chain_profile(tmp_path) -> HostProfile:
    """A host profile whose Megatron launch costs 1 ns a byte."""
    return HostProfile(
        *builders.host_tables(
            tmp_path,
            [("launch", "megatron", "byte", 1)],
            cuda_rows=[("copy", "d2h_pinned", "byte", 1, "measured")],
        )
    )


def test_mini_batch_chain_launches_each_part_once_a_mini_batch(tmp_path):
    phases = mini_batch_chain(
        chain_report, create_chain_engine(tmp_path), chain_batch, create_chain_profile(tmp_path)
    )

    # prepare issues 1,024 bf16 elements of buckets a mini-batch, 2 mini-batches at 1 ns a byte
    assert {phase.name: phase.seconds for phase in phases} == pytest.approx(
        {
            "gradient_zeroing": 6e-6,
            "prepare": 4_096e-9,
            "forward_backward": 8e-6,
            "gradient_sync": 10e-6,
            "gpu_optimizer_step": 14e-6,
        }
    )


def test_mini_batch_chain_issues_no_bucket_under_overlap_grad_reduce(tmp_path):
    engine = create_chain_engine(tmp_path, overlap_grad_reduce=True)

    phases = mini_batch_chain(chain_report, engine, chain_batch, create_chain_profile(tmp_path))

    # the closing micro-batch's launches issue the buckets with their own host time
    assert "prepare" not in {phase.name for phase in phases}


@pytest.mark.parametrize("part", ["gradient_zeroing", "gradient_sync", "optimizer_step"])
def test_mini_batch_chain_rejects_missing_part(tmp_path, part):
    engine = create_chain_engine(tmp_path)

    with pytest.raises(KeyError, match=part):
        mini_batch_chain(report_without(part), engine, chain_batch, create_chain_profile(tmp_path))


def test_mini_batch_chain_forward_only_needs_no_parts(tmp_path):
    engine = dataclasses.replace(create_chain_engine(tmp_path), train=False)
    report = {**chain_report, "mini_batch": {}}

    phases = mini_batch_chain(report, engine, chain_batch, create_chain_profile(tmp_path))

    # four micro-batch launches of 2 us each, no mini-batch
    assert {phase.name: phase.seconds for phase in phases} == pytest.approx(
        {"forward_backward": 8e-6}
    )


def test_mini_batch_chain_host_step_keeps_gpu_part(tmp_path):
    host_stepped = dataclasses.replace(
        create_chain_engine(tmp_path), optimizer_offload_fraction=1.0
    )

    phases = mini_batch_chain(
        chain_report, host_stepped, chain_batch, create_chain_profile(tmp_path)
    )

    # the host steps the whole shard; the gradient norm and the parameter all-gather stay on the
    # GPU: 2 mini-batches x 7 us
    assert {phase.name: phase.seconds for phase in phases}["gpu_optimizer_step"] == pytest.approx(
        14e-6
    )
