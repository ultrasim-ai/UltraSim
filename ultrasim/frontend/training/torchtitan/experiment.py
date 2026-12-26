# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A training `Experiment` whose `training.engine` is `torchtitan`: torchtitan's own train step
(`step.run_train_steps`) recorded as rank 0 of the experiment's GPUs (`tracing.Tracing`) and its one
program simulated. The workload's steps are the train steps, a step's sequences torchtitan's
global batch, and a sequence's tokens its `training.seq_len`."""

from __future__ import annotations

import json
from pathlib import Path

from ultrasim.frontend.task import firing_table
from ultrasim.workload import read_workload

# The fake tensors' device: the simulated GPU of the recorded rank.
_DEVICE = "cuda"


def build_step_job(experiment):
    """torchtitan's job config of the experiment's train steps (`step.build_job_config`), and the
    count of steps. Raises `ValueError` for a workload whose sequences differ in length from
    `training.seq_len`."""
    from ultrasim.frontend import require

    require("torchtitan")
    from .step import build_job_config

    steps = read_workload(experiment.workload.file).steps
    job = build_job_config(experiment.model, experiment.training.options, len(steps[0].sequences))
    lengths = {
        sequence.prompt_length + sequence.response_length
        for step in steps
        for sequence in step.sequences
    }
    if lengths != {job.training.seq_len}:
        raise ValueError(
            f"{experiment.workload.file}: sequences of {sorted(lengths)} tokens, not "
            f"training.options training.seq_len {job.training.seq_len}"
        )
    return job, len(steps)


def get_train_step_op_calls(experiment) -> list:
    """The op calls the experiment's train steps price, as a simulation reads them: the steps
    recorded as rank 0 (`tracing.record`) and each compute operation's op call
    (`build_operation_op_calls`)."""
    from ultrasim.frontend.operator_cost import build_operation_op_calls
    from ultrasim.frontend.tracing import record

    from .step import build_trainer, initialize_distributed, run_train_steps

    job, step_count = build_step_job(experiment)
    world_size = len(experiment.training.gpus)
    with initialize_distributed(job, world_size) as dims:
        with record(world_size=world_size, device=_DEVICE) as recording:
            with build_trainer(job, dims) as trainer:
                run_train_steps(trainer, step_count)
    return list(build_operation_op_calls(recording.operations).values())


def run_torchtitan_training(experiment, profile, out: Path, launcher) -> dict:
    """The experiment's train steps recorded and simulated, its program on `launcher`; `out` gets
    `metrics.json` and `breakdown.md`. Needs torchtitan, torch and a GPU. Raises `ValueError` as
    `build_step_job` and `step.build_trainer` do."""
    from ultrasim.engine import run_resolved
    from ultrasim.frontend.tracing import Tracing
    from ultrasim.frontend.training.experiment import sim_config

    from .step import build_trainer, initialize_distributed, run_train_steps

    training = experiment.training
    sim_config(experiment, profile)
    job, step_count = build_step_job(experiment)
    world_size = len(training.gpus)
    with initialize_distributed(job, world_size) as dims:
        with Tracing(
            profile, world_size, 0, None, _DEVICE, gpus=training.gpus, is_block_code_recorded=False
        ) as traces:
            with build_trainer(job, dims) as trainer:
                print(
                    f"RUN firing train_step sequences {job.training.local_batch_size} "
                    f"micro_batches {trainer.gradient_accumulation_steps} "
                    f"optimizer_steps {step_count}",
                    flush=True,
                )
                run_train_steps(trainer, step_count)
    metrics = dict(run_resolved(traces, out, launcher).metrics)
    metrics["train_step_s"] = metrics["program_finish_ns"] / 1e9
    metrics["firings"] = {
        "train_step": {
            "launches": 1,
            "compute_s": metrics["compute_ns"] / 1e9,
            "collective_s": metrics["collective_ns"] / 1e9,
            "phases": {"train_step": metrics["train_step_s"]},
        }
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    (out / "breakdown.md").write_text(
        firing_table(metrics["firings"]) + traces.memory_section, encoding="utf-8"
    )
    return metrics
