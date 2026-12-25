# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A training `Experiment` (no `serving`, no `rl`) as Megatron's one firing on the experiment's
GPUs, its train step (`train_step`): a `MegatronTrainingTask` run of Megatron's own step
(`megatron.step.megatron_record`) on an engine derived from the model's Hugging Face config, the
`training` section's Megatron options (an unset one takes megatron-core's default, refused where it
has none) and the workload. The firing is Megatron's chain (`mini_batch_chain`): its host phases,
the engine's launches and its optimizer's copies and steps."""

from __future__ import annotations

import dataclasses
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from ultrasim.frontend.serving.experiment import model_config
from ultrasim.frontend.task import TaskResult, write_outputs
from ultrasim.workload import read_workload

from .batch import Batch, equal_rows
from .megatron.engine import (
    MegatronEngine,
    build_megatron_parallelism,
    copy_term,
    does_step_locally,
    gradient_bucket_bytes,
    host_counts,
    main_element_bytes,
    offloaded_step_term,
    optimizer_shard,
)
from .megatron.model import megatron_overrides, megatron_provider, moe_layer_count

training_mode = "kernel_only"
firings = {"train_step": True}  # firing → whether it trains
# Read by the derivation, with no megatron-core field: Megatron-LM's batch arguments
# (`micro_batch_size` sequences a micro-batch).
own_options = ("global_batch_size", "micro_batch_size")
MAX_OPERATOR_ROWS = 5  # the rows of `breakdown.md`'s operator table, which its text states


def megatron_fields() -> dict:
    """Every field of megatron-core's TransformerConfig, DistributedDataParallelConfig and
    OptimizerConfig, by name."""
    from megatron.core.distributed.distributed_data_parallel_config import (
        DistributedDataParallelConfig,
    )
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

    fields = {}
    for config in (TransformerConfig, DistributedDataParallelConfig, OptimizerConfig):
        fields.update({field.name: field for field in dataclasses.fields(config)})
    return fields


def option(options: dict, name: str, fields: dict):
    """The declared value, else megatron-core's default; refused where it has none. A null is
    unset."""
    if options.get(name) is not None:
        return options[name]
    field = (
        None if name in own_options else fields.get(name)
    )  # a megatron-core default is not the trainer's choice
    if field is None or field.default is dataclasses.MISSING:
        raise ValueError(
            f"training.options.{name} is unset and megatron-core has no default for it"
        )
    return field.default


class TrainingFiring(NamedTuple):
    """One firing of a training task: its work and its MoE loads ([MoE layer][expert] tokens;
    None: uniform routing)."""

    batch: Batch
    loads: object


class MegatronTrainingTask:
    """Megatron's training step: a firing's micro-batch groups costed on `engine`
    (`MegatronEngine.cost`), in the mini-batch chain (`mini_batch_chain`)."""

    def __init__(self, engine: MegatronEngine):
        self.engine = engine

    def run(self, firing: TrainingFiring) -> TaskResult:
        engine = self.engine
        report = engine.cost(firing.batch, firing.loads)
        phases = mini_batch_chain(report, engine, firing.batch, engine.host_profile)
        counts = host_counts(engine.train, engine.optimizer_steps, firing.batch.micro_batches)
        return task_result(report, phases, engine.host_profile, counts["mini_batches"])


def task_result(report: dict, phases: tuple, host_profile, mini_batch_count: int) -> TaskResult:
    """A firing's result from its merged report (`MegatronEngine.cost`): each launch, of a
    micro-batch or with pipeline parallelism of a whole mini-batch, used as many times as its
    engine launch entry counts, the pricer and `host_profile` read; the device ms priced at each
    label and of each operator, the micro-batches' (`micro_batch_label_to_ms`,
    `micro_batch_operator_to_ms`) and each mini-batch scope's run `mini_batch_count` times; and a
    rank's FLOPs, the micro-batches' alone. `TaskResult` states the ranks each covers."""
    charged = zip(report["sim_calls"], report["engine_launches"], strict=True)
    sim_calls = tuple(dataclasses.replace(call, uses=count) for call, (count, _) in charged)
    label_to_ms = Counter(report["micro_batch_label_to_ms"])
    for label, ms in report["mini_batch_label_to_ms"].items():
        label_to_ms[label] += ms * mini_batch_count
    operator_to_ms = Counter(report["micro_batch_operator_to_ms"])
    for operator, ms in report["mini_batch_operator_to_ms"].items():
        operator_to_ms[operator] += ms * mini_batch_count
    return TaskResult(
        phases,
        sim_calls,
        report["pricer"],
        host_profile,
        dict(label_to_ms),
        rank_hardware_flops=report["micro_batch_hardware_flops"],
        rank_model_flops=report["micro_batch_model_flops"],
        operator_to_ms=dict(operator_to_ms),
    )


def busiest_server_ranks(config: Path, world_size: int) -> int:
    """The most of the `world_size` training ranks one server of the config's machine holds: the
    ranks that share that server's host and PCIe. Rank r is on the config's r-th GPU, so a job of
    fewer ranks than the config's GPUs counts only the GPUs its ranks hold. Every server's ranks
    copy and step their equal shards at once, so the server with the most of them finishes last;
    servers may hold unequal counts."""
    from ultrasim.engine.config.physical_topology import resolve_physical_topology
    from ultrasim.engine.config.sim_config import SimConfig

    topology = SimConfig.from_path(config).physical_topology
    servers = resolve_physical_topology(topology).gpu_servers[:world_size].tolist()
    return max(Counter(servers).values())


def mini_batch_chain(report: dict, engine, batch, profile) -> tuple:
    """Megatron's chain of a training firing (`train_step`) of `engine` on `batch`, each phase
    Σ count × unit (`profile`, the `HostProfile`) over the firing's counts (`host_counts`,
    `optimizer_shard`): prepare (each buffer's bucket issue over its gradient bytes, none under
    `overlap_grad_reduce`, whose bucket launches the trace holds with their host time) →
    forward_backward (the engine's launches, `report`'s, an `ultrasim` term) → gradient_copy (the
    host share's fp32 gradients to pinned memory, at the rate of every training GPU of the node
    copying at once, `copy_term`) → cpu_adam (the host share's elements)
    → gpu_optimizer_step (the traced optimizer step a mini-batch, without the calls the host takes
    over when it steps the whole shard, `engine.read_operations`) → parameter_copy (the fp32
    parameters back from pageable memory), cpu_adam and parameter_copy at the rates of every
    training rank of the node stepping at once, at the local arm when the node's NUMA node holds
    the ranks' state and the remote arm when not (`does_step_locally`, `offloaded_step_term`), the
    node being the server of `engine.config` that holds the most of its ranks
    (`busiest_server_ranks`), a term with no count and a phase with no work left out;
    gradient_zeroing before prepare and gradient_sync after forward_backward, each a mini-batch
    (megatron-core 0.16.1
    training.py:1612-1619). The three mini-batch parts are the engine's launches of their traced
    scopes (`report["mini_batch"]`); a training firing whose report holds no gradient zeroing,
    gradient sync or optimizer step raises `KeyError`. With pipeline parallelism an engine launch
    of forward_backward is a whole mini-batch with these three parts in it, so each part's own
    phase reads 0 s, and `report["parameters"]` are those of the stage with the most. Host phases
    are on `train_host`, copies on `train_pcie`, the engine's on its `gpu_set`. An optimizer split
    between the host and the GPU is refused. Returns `tuple[Phase, ...]`."""
    from ultrasim.frontend.host_cost import Phase, Term

    fraction = engine.optimizer_offload_fraction
    counts = host_counts(engine.train, engine.optimizer_steps, batch.micro_batches)
    offloaded_bytes, _ = optimizer_shard(report["parameters"], engine.parallelism, fraction)
    mini_batches = counts["mini_batches"]
    host, pcie, gpus = "train_host", "train_pcie", engine.gpu_set
    if engine.train and 0 < fraction < 1:
        raise NotImplementedError(
            f"optimizer_offload_fraction {fraction}: HybridDeviceOptimizer's split between the "
            f"host and the GPU is not traced (its CPU sub-optimizers' ops would trace as GPU ops)"
        )
    mini_batch_s = {
        name: launch["finish_ns"] / 1e9 for name, launch in report["mini_batch"].items()
    }
    server_ranks = busiest_server_ranks(engine.config, engine.parallelism["world_size"])
    shard_elements = offloaded_bytes // main_element_bytes
    local = does_step_locally(server_ranks, shard_elements, profile)
    elements = shard_elements * mini_batches
    # under `overlap_grad_reduce` the bucket reduces are launches of the closing micro-batch, each
    # issued at its own host time: the trace owns their issue
    gradient_bytes = 0
    if not engine.parallelism.get("overlap_grad_reduce", False):
        gradient_bytes = (
            gradient_bucket_bytes(report["parameters"], engine.parallelism) * mini_batches
        )
    # a training pass traces all three parts: a part missing from the report is a renamed or
    # dropped scope, and a forward pass has none
    gradient_zeroing_s = mini_batch_s["gradient_zeroing"] if mini_batches else 0.0
    gradient_sync_s = mini_batch_s["gradient_sync"] if mini_batches else 0.0
    optimizer_step_s = mini_batch_s["optimizer_step"] if mini_batches else 0.0
    chain = [
        Phase(
            "gradient_zeroing",
            gpus,
            (
                Term(
                    "ultrasim",
                    "engine_launch",
                    mini_batches,
                    gradient_zeroing_s,
                ),
            ),
        ),
        Phase(
            "prepare", host, (profile.category("launch", "megatron", "byte", gradient_bytes, host),)
        ),
        Phase(
            "forward_backward",
            gpus,
            tuple(
                Term("ultrasim", "engine_launch", launches, unit_s)
                for launches, unit_s in report["engine_launches"]
            ),
        ),
        Phase(
            "gradient_sync",
            gpus,
            (
                Term(
                    "ultrasim",
                    "engine_launch",
                    mini_batches,
                    gradient_sync_s,
                ),
            ),
        ),
        Phase(
            "gradient_copy",
            pcie,
            (
                profile.cuda(
                    *copy_term("d2h_pinned", server_ranks), offloaded_bytes * mini_batches, pcie
                ),
            ),
        ),
        Phase(
            "cpu_adam",
            host,
            (
                profile.cuda(
                    *offloaded_step_term("cpu_adam_step", server_ranks, local), elements, host
                ),
            ),
        ),
        Phase(
            "gpu_optimizer_step",
            gpus,
            (
                Term(
                    "ultrasim",
                    "engine_launch",
                    mini_batches,
                    optimizer_step_s,
                ),
            ),
        ),
        Phase(
            "parameter_copy",
            pcie,
            (
                profile.cuda(
                    *offloaded_step_term("h2d_pageable_under_adam", server_ranks, local),
                    offloaded_bytes * mini_batches,
                    pcie,
                ),
            ),
        ),
    ]
    phases = []
    for phase in chain:
        terms = tuple(term for term in phase.terms if term.count)
        if terms:
            phases.append(Phase(phase.name, phase.resource, terms))
    return tuple(phases)


def optimizer_placement(options: dict, fields: dict) -> tuple[float, bool]:
    """The share of the optimizer the options step on the host, and whether the optimizer is
    precision-aware: unset, it is where a share is offloaded, as the calibration's driver runs an
    offloaded optimizer."""
    offload_fraction = 0.0
    if option(options, "optimizer_cpu_offload", fields):
        offload_fraction = option(options, "optimizer_offload_fraction", fields)
    if not 0 <= offload_fraction <= 1:
        raise ValueError(
            f"training.options.optimizer_offload_fraction is {offload_fraction}, outside [0, 1]"
        )
    is_precision_aware = options.get("use_precision_aware_optimizer")
    if is_precision_aware is None:
        is_precision_aware = offload_fraction > 0
    return offload_fraction, is_precision_aware


def check_pipeline_options(
    options: dict,
    fields: dict,
    pipeline_parallel_size: int,
    layer_count: int,
    expert_layer_count: int,
) -> None:
    """Refuse what the time model does not carry with `pipeline_model_parallel_size` above 1, for a
    model of `layer_count` layers, `expert_layer_count` of them MoE layers: Megatron's 1F1B schedule
    of a dense model is simulated, without virtual stages and with as many layers on each stage."""
    if pipeline_parallel_size == 1:
        return
    pipeline = f"training.options.pipeline_model_parallel_size {pipeline_parallel_size}"
    virtual_stage_count = option(options, "virtual_pipeline_model_parallel_size", fields)
    if virtual_stage_count is not None and virtual_stage_count > 1:
        raise NotImplementedError(
            f"training.options.virtual_pipeline_model_parallel_size {virtual_stage_count} with "
            f"{pipeline}: only the 1F1B schedule without virtual stages is modelled"
        )
    expert_parallel_size = option(options, "expert_model_parallel_size", fields)
    if expert_parallel_size > 1:
        raise NotImplementedError(
            f"training.options.expert_model_parallel_size {expert_parallel_size} with {pipeline}: "
            f"expert parallelism is not modelled across pipeline stages"
        )
    if expert_layer_count:
        raise NotImplementedError(
            f"a model of {expert_layer_count} MoE layers with {pipeline}: only a dense model is "
            f"modelled across pipeline stages"
        )
    for name in ("overlap_grad_reduce", "optimizer_cpu_offload"):
        value = option(options, name, fields)
        if value:
            raise NotImplementedError(
                f"training.options.{name} {value} with {pipeline}: the option is not modelled "
                f"across pipeline stages"
            )
    if layer_count % pipeline_parallel_size:
        raise NotImplementedError(
            f"{pipeline} does not divide the model's {layer_count} layers "
            f"(training.options.num_layers, else the model's own count): an uneven split is not "
            f"modelled"
        )


def training_firing(
    experiment,
    config: Path,
    train: bool,
    pricer,
    host_profile,
    launcher=None,
    eager_kernel_gap_ns: float | None = None,
) -> tuple[MegatronEngine, TrainingFiring]:
    """A firing's engine (`train` or not) on Megatron's own step (`megatron.step.megatron_record`),
    costed on `pricer` (`operator_cost.RecordingOpCallPricer`), `host_profile` and
    `eager_kernel_gap_ns` (None: an engine that only traces) with its programs on `launcher`, and
    its firing at uniform routing: one micro-batch's rows and each optimizer step's
    micro-batches."""
    from .megatron.step import megatron_record

    training = experiment.training
    if training.engine != "megatron":
        raise ValueError(f"training.engine {training.engine!r}: the firing carries megatron")
    fields = megatron_fields()
    options = training.options
    tensor_parallel = option(options, "tensor_model_parallel_size", fields)
    pipeline_parallel = option(options, "pipeline_model_parallel_size", fields)
    expert_parallel = option(options, "expert_model_parallel_size", fields)
    expert_tensor_parallel = option(options, "expert_tensor_parallel_size", fields)
    if expert_tensor_parallel is None:
        expert_tensor_parallel = tensor_parallel  # ModelParallelConfig.__post_init__'s rule
    world_size = len(training.gpus)
    if world_size % (tensor_parallel * pipeline_parallel):
        raise ValueError(
            f"{world_size} GPUs are not a whole number of TP {tensor_parallel} x PP "
            f"{pipeline_parallel}"
        )
    data_parallel = world_size // (tensor_parallel * pipeline_parallel)
    global_batch_size = option(options, "global_batch_size", fields)
    steps = read_workload(experiment.workload.file).steps
    step_sequences = len(steps[0].sequences)
    if step_sequences != global_batch_size:
        raise ValueError(
            f"{experiment.workload.file}: a step holds {step_sequences} sequences, not "
            f"training.options.global_batch_size {global_batch_size}"
        )
    lengths = {
        sequence.prompt_length + sequence.response_length
        for step in steps
        for sequence in step.sequences
    }
    if len(lengths) != 1:
        raise ValueError(
            f"{experiment.workload.file}: sequences of {len(lengths)} lengths; the training firing "
            f"carries one"
        )
    sequence_tokens = lengths.pop()
    if global_batch_size % data_parallel:
        raise ValueError(
            f"training.options.global_batch_size {global_batch_size} does not split over data "
            f"parallel {data_parallel}"
        )
    optimizer_steps = len(steps)
    offload_fraction, is_optimizer_precision_aware = optimizer_placement(options, fields)
    rank_sequences = global_batch_size // data_parallel
    sequences = option(options, "micro_batch_size", fields)
    if rank_sequences % sequences:
        raise ValueError(
            f"training.options.global_batch_size {global_batch_size} is not "
            f"training.options.micro_batch_size {sequences} x data parallel {data_parallel} x a "
            f"whole number of micro-batches"
        )
    micro_batches = rank_sequences // sequences
    hf_config = json.loads(model_config(experiment.model).read_text(encoding="utf-8"))
    if pipeline_parallel > 1:
        layer_count = options.get("num_layers")
        if layer_count is None:
            layer_count = megatron_provider({"config": hf_config}).num_layers
        check_pipeline_options(
            options, fields, pipeline_parallel, layer_count, moe_layer_count(hf_config)
        )
    parallelism = build_megatron_parallelism(
        tensor_parallel_size=tensor_parallel,
        pipeline_parallel_size=pipeline_parallel,
        expert_parallel_size=expert_parallel,
        expert_tensor_parallel_size=expert_tensor_parallel,
        world_size=world_size,
        overlap_grad_reduce=option(options, "overlap_grad_reduce", fields),
        gradient_bucket_element_count=options.get("bucket_size"),
    )
    model = {"config": hf_config, "overrides": megatron_overrides(options)}
    engine = MegatronEngine(
        model,
        parallelism,
        train,
        training_mode,
        config,
        optimizer_steps,
        offload_fraction,
        "train",
        megatron_record,
        pricer=pricer,
        host_profile=host_profile,
        launcher=launcher,
        eager_kernel_gap_ns=eager_kernel_gap_ns,
        is_optimizer_precision_aware=is_optimizer_precision_aware,
    )
    rows = equal_rows(sequences, sequence_tokens)
    batch = Batch(rows, (micro_batches,) * optimizer_steps, sequences)
    return engine, TrainingFiring(batch, None)


def sim_config(experiment, profile) -> dict:
    """The `ultrasim.config.v1` config of the training GPUs (`MachineProfile.sim_config`)."""
    gpus = list(experiment.training.gpus)
    if experiment.hardware.gpus != len(gpus):
        raise ValueError(
            f"hardware.gpus {experiment.hardware.gpus}; training.gpus names {len(gpus)}"
        )
    config = profile.sim_config(gpus)
    profile.check_gpu(experiment.hardware.gpu, config["machine"])
    return config


def calculate_utilization(result: TaskResult, world_size: int, peak_flops_per_s: float) -> dict:
    """The FLOPs of `result`'s forward and backward passes on `world_size` ranks, whose mean work
    is `result`'s, and their fractions of what the ranks' accelerators compute at
    `peak_flops_per_s` in the result's time, host phases included. A fraction above 1 is a
    calibration defect, reported as it is."""
    hardware_flops = result.rank_hardware_flops * world_size
    model_flops = result.rank_model_flops * world_size
    capacity_flops = peak_flops_per_s * world_size * result.seconds
    return {
        "model_flops": model_flops,
        "hardware_flops": hardware_flops,
        "peak_flops_per_s": peak_flops_per_s,
        "mfu": model_flops / capacity_flops,
        "hfu": hardware_flops / capacity_flops,
    }


def format_operator_section(operator_to_ms: Mapping[str, float], has_pipeline_stages: bool) -> str:
    """The `breakdown.md` section of the operators with the most device time, equal times in name
    order; a share is of every operator's time, the unlisted ones' included. `operator_to_ms` is
    the traced rank's, or with `has_pipeline_stages` the sum over one rank of each stage, and the
    section says which."""
    covered_ranks = " on the traced rank"
    if has_pipeline_stages:
        covered_ranks = ", summed over one rank of each pipeline stage"
    total_ms = sum(operator_to_ms.values())
    rows = sorted(operator_to_ms.items(), key=lambda row: (-row[1], row[0]))[:MAX_OPERATOR_ROWS]
    lines = [
        "",
        "## Operators",
        "",
        f"The five operators with the most device time{covered_ranks}.",
        "",
        "| operator | device_s | share |",
        "| --- | --- | --- |",
    ]
    lines += [f"| `{operator}` | {ms / 1e3:.4f} | {ms / total_ms:.3f} |" for operator, ms in rows]
    return "\n".join(lines) + "\n"


def run_training(experiment, profile, out: Path, launcher) -> dict:
    """The firing, its programs on `launcher`; `out` gets `metrics.json` and `breakdown.md`. Needs
    megatron-core, torch and a GPU."""
    from ultrasim.frontend import require
    from ultrasim.frontend.memory import format_memory_section, report_memory
    from ultrasim.frontend.memory.scratch import calculate_peak_with_scratch
    from ultrasim.frontend.operator_cost import build_recording_pricer

    if experiment.training.engine == "torchtitan":
        from .torchtitan.experiment import run_torchtitan_training

        return run_torchtitan_training(experiment, profile, out, launcher)
    require("training")
    pricer = build_recording_pricer(profile, experiment.hardware.gpu)
    host_profile = profile.host_profile()
    work = Path(tempfile.mkdtemp(prefix="ultrasim-train-"))
    try:
        config = work / "config.json"
        config.write_text(json.dumps(sim_config(experiment, profile)), encoding="utf-8")
        results = {}
        for name, train in firings.items():
            engine, firing = training_firing(
                experiment,
                config,
                train,
                pricer,
                host_profile,
                launcher=launcher,
                eager_kernel_gap_ns=profile.eager_kernel_gap_ns,
            )
            batch = firing.batch
            print(
                f"RUN firing {name} sequences {batch.sequences} micro_batches "
                f"{batch.micro_batches} "
                f"optimizer_steps {engine.optimizer_steps}",
                flush=True,
            )
            results[name] = MegatronTrainingTask(engine).run(firing)
            recording = engine.record_memory(batch.rows, max(batch.micro_batches))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    non_torch_bytes, is_non_torch_measured = experiment.memory.trainer_non_torch_bytes, True
    if non_torch_bytes is None:
        non_torch_bytes, is_non_torch_measured = profile.get_trainer_non_torch_bytes()
    peak_memory = calculate_peak_with_scratch(
        recording, pricer.op_call_pricer, profile.workspace_bytes
    )
    metrics = {f"{name}_s": result.seconds for name, result in results.items()}
    train_step = results["train_step"]
    peak_flops_per_s = profile.accelerator()["peak_tflops_mm"] * 1e12
    metrics |= calculate_utilization(train_step, engine.parallelism["world_size"], peak_flops_per_s)
    metrics |= report_memory(peak_memory, non_torch_bytes, profile.gpu_memory_bytes)
    return write_outputs(
        out,
        metrics,
        results,
        profile.is_calibrated,
        is_non_torch_measured,
        format_operator_section(
            train_step.operator_to_ms,
            any(len(call.stage_times) > 1 for call in train_step.sim_calls),
        )
        + format_memory_section(peak_memory, non_torch_bytes),
    )
