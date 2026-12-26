# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A serving or training `Experiment` run into its output directory: `experiment.resolved.yaml`,
`metrics.json`, `breakdown.md` and, for a serving simulation, `timeline.jsonl` (`run_resolved`, as
`ultrasim.kinds` runs it). A custom torch model traced into a `Traces` (`trace`)."""

from __future__ import annotations

from pathlib import Path

from ultrasim.experiment import Experiment
from ultrasim.machine_profile import MachineProfile
from ultrasim.result import Result


def run_resolved(experiment: Experiment, out: Path, launcher) -> Result:
    """One resolved serving or training experiment run into `out`, its programs executed by
    `launcher`, its metrics holding `calibrated` and `unmeasured_points`; one whose GPU no
    calibration run holds prints `warn_uncalibrated`'s line first."""
    from .compute_capability import parse_compute_capability, set_compute_capability
    from .serving.experiment import run_serving
    from .training.experiment import run_training

    profile = machine_profile(experiment)
    (out / "experiment.resolved.yaml").write_text(experiment.to_yaml(), encoding="utf-8")
    set_compute_capability(
        parse_compute_capability(profile.accelerator()),
        does_trace_vllm=experiment.serving is not None,
    )
    warn_uncalibrated(profile.is_calibrated)
    if experiment.serving is not None:
        return Result(out, run_serving(experiment, profile, out, launcher))
    return Result(out, run_training(experiment, profile, out, launcher))


def machine_profile(experiment: Experiment) -> MachineProfile:
    """The machine profile `hardware` names, with its calibrations."""
    if experiment.hardware.machine_profile is None:
        raise ValueError("hardware.machine_profile is unset; detection is not carried yet")
    return MachineProfile.from_path(
        experiment.hardware.machine_profile, experiment.hardware.calibrations
    )


def kernel_config(experiment: Experiment):
    """The config a resolved experiment's programs execute on less the `serving` section, which no
    engine reads: the machine whole for serving, cut to `training.gpus` for training. Their cubin
    is built from it alone, so it is read here without a framework."""
    from ultrasim.engine.config.sim_config import SimConfig, config_format

    profile = machine_profile(experiment)
    if experiment.serving is None:
        declared = profile.sim_config(experiment.training.gpus)
    else:
        declared = {"format": config_format, **profile.config()}
    return SimConfig.from_dict(declared, profile.path / "machine.json")


def warn_uncalibrated(calibrated: bool, has_caller_pricer: bool = False) -> None:
    """One `WARNING` line for a simulation whose GPU no calibration run holds: its op call times
    are datasheet estimates, or with `has_caller_pricer` those of the pricer passed to `trace`."""
    from ultrasim.machine_profile import CALLER_PRICER_HINT, calibrate_hint

    if not calibrated:
        print(f"WARNING {CALLER_PRICER_HINT if has_caller_pricer else calibrate_hint}", flush=True)


def trace(
    *,
    machine: MachineProfile,
    world_size: int,
    rank: int = 0,
    model=None,
    device="cpu",
    pricer=None,
):
    """Record a custom torch model's step as rank `rank` of `world_size` on `machine`'s first
    `world_size` GPUs, as a `with` block (`with ultrasim.trace(...) as traces:`) or a decorator on
    the step (each call returns a `Traces`); `model`, built outside on the meta device, runs on fake
    tensors on `device` (`tracing.record`). Every operation the block runs on the device is
    recorded, in a module or not: the block is the step that is simulated. A `world_size` above the
    machine's GPUs is refused. A `machine` whose GPU no calibration run holds prints
    `warn_uncalibrated`'s line first. `rank` is
    the recorded rank; `device` is the fake tensors' device. `pricer` (`ultrasim.Pricer`) gives each
    operation that launches a GPU kernel its time on the device; None is the built-in GPU pricing.
    The host time, the memory report and the network are `machine`'s under either. Returns the
    object that is the `with` block or the decorator. Raises `MissingExtraError` (an `ImportError`)
    when the `serving` and `training` extras' frameworks are both absent, and `ValueError` for a
    `world_size` above the machine's GPUs; the end of the block, or the decorated step, raises
    `ValueError` for a time of `pricer` that is no finite number of 0 or more, and
    `NotImplementedError` for a recording with a compiled region."""
    from . import require

    require("serving", "training")
    from .tracing import Tracing

    warn_uncalibrated(machine.is_calibrated, has_caller_pricer=pricer is not None)
    return Tracing(
        machine, world_size, rank, model, device, pricer=pricer, is_block_code_recorded=True
    )
