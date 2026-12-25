# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What one `Task.run` call produced: the work a framework step executed, in the simulator's
terms."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar

from ultrasim.engine.lowering.op_graph import OpGraphBytes, read_op_graph
from ultrasim.frontend.host_cost import Phase

Work = TypeVar("Work", contravariant=True)


@dataclass(frozen=True)
class StageTimes:
    """One pipeline stage's split of the program's finish, read on one rank of the stage: its GPU
    compute operations, its exposed wait (from the moment the rank asks for each message to its
    arrival) and the rest, which holds the waits on collectives and sends and the host's time."""

    compute_s: float
    exposed_wait_s: float
    other_idle_s: float

    @classmethod
    def read(cls, graph, timeline, rank: int) -> StageTimes:
        """`rank`'s times in `timeline`, a launch of the decoded `graph`. The timeline holds a send
        and a receive alike, as compute operations of no duration; `graph` tells which is which."""
        compute_ns = graph.gpu_compute_ns(rank)
        receive_spans = [
            timeline.compute_times[rank, position]
            for position, operation in enumerate(graph.operations(rank))
            if operation.action == "receive"
        ]
        exposed_wait_ns = sum(finish_ns - start_ns for start_ns, finish_ns in receive_spans)
        other_idle_ns = timeline.program_finish_ns - compute_ns - exposed_wait_ns
        return cls(compute_ns / 1e9, exposed_wait_ns / 1e9, other_idle_ns / 1e9)


@dataclass(frozen=True)
class SimCall:
    """One simulate call: `workload` on `config`, the program's finish, rank 0's operator and
    collective time, the walls, `uses`, the times the task charges it, and `stage_times`, one entry
    a pipeline stage (empty: the workload has no stages to report). A serving step cost
    keeps no `workload` (None): nothing reads it after `read`, and the engine keeps one cost a
    step shape for the whole simulation (`VllmEngine.costs`), so workloads kept would grow with
    every shape it meets."""

    workload: OpGraphBytes | None
    config: Path
    finish_ns: int
    compute_s: float
    collective_s: float
    trace_s: float
    lower_s: float
    launch_s: float
    kernel_device_s: float
    uses: int
    stage_times: tuple[StageTimes, ...] = ()

    @classmethod
    def read(
        cls,
        workload: OpGraphBytes,
        config: Path,
        timeline,
        trace_s: float,
        lower_s: float,
        launch_s: float,
        uses: int,
        stage_ranks: Sequence[int] = (),
    ) -> SimCall:
        """`timeline` of `workload`: compute is rank 0's GPU compute durations; collectives are
        rank 0's spans in the timeline, since no workload holds them. `stage_ranks`: the first rank
        of each pipeline stage, in stage order, whose `StageTimes` are read."""
        graph = read_op_graph(workload)
        compute_ns = graph.gpu_compute_ns(0)
        spans = timeline.collective_times.items()
        collective_ns = sum(
            finish_ns - start_ns for (rank, _), (start_ns, finish_ns) in spans if rank == 0
        )
        return cls(
            workload,
            config,
            timeline.program_finish_ns,
            compute_ns / 1e9,
            collective_ns / 1e9,
            trace_s,
            lower_s,
            launch_s,
            timeline.kernel_device_time_ns / 1e9,
            uses,
            tuple(StageTimes.read(graph, timeline, rank) for rank in stage_ranks),
        )


@dataclass(frozen=True)
class TaskResult:
    """One `Task.run` call's work: its chain of phases, each on one resource; the simulation calls
    its framework step charges, each once with its uses; the pricer of its op calls (None: it
    prices none); the host profile it read (None: it reads none); and the device ms priced at each
    pricing label (`label_to_ms`), each price counted as many times as the work runs it, so the ms
    at a label is the device time that label contributed. A Megatron training firing also carries
    the traced rank's recorded FLOPs over its forward and backward passes, with the operations run
    again inside activation recomputation (`rank_hardware_flops`) and without them
    (`rank_model_flops`), and that rank's device ms by operator name (`operator_to_ms`), the closing
    parts' among them; other work leaves these empty. With pipeline parallelism one rank of each
    stage is traced: the FLOPs are the mean of these ranks, and the device ms their sum."""

    phases: tuple[Phase, ...]
    sim_calls: tuple[SimCall, ...]
    pricer: object | None
    host_profile: object | None
    label_to_ms: Mapping[str, float]
    rank_hardware_flops: int = 0
    rank_model_flops: int = 0
    operator_to_ms: Mapping[str, float] = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return sum(phase.seconds for phase in self.phases)


class Task(Protocol[Work]):
    """One framework's work timed: work in, phases and simulation calls out."""

    def run(self, work: Work) -> TaskResult: ...


@dataclass(frozen=True, eq=False)
class PendingLaunch:
    """One launch of `workload` on `config`, issued at `issued_s` (`time.perf_counter`), its
    timeline pending; `stage_ranks` as `SimCall.read` takes them. `result()` waits for it."""

    config: Path
    workload: OpGraphBytes
    trace_s: float
    issued_s: float
    timeline: Future
    figures: dict
    stage_ranks: tuple[int, ...]

    def result(self):
        """The timeline, the workload launched, and the launch as one `SimCall` used once; the
        launch's error is raised here."""
        timeline = self.timeline.result()
        figures = self.figures
        sim_call = SimCall.read(
            self.workload,
            self.config,
            timeline,
            self.trace_s,
            figures["lower_s"],
            figures["launch_s"],
            1,
            self.stage_ranks,
        )
        return timeline, self.workload, sim_call


def issue_launch(
    workload: OpGraphBytes,
    config: Path,
    launcher=None,
    trace_s: float = 0.0,
    stage_ranks: Sequence[int] = (),
) -> PendingLaunch:
    """`workload` issued once on `config` with `launcher.submit`, in this process when no
    launcher is given (`_InProcessLauncher`). Whatever order launches complete in, each caller
    collects its own with `result()`, in its code's order. `stage_ranks`: the first rank of each
    pipeline stage, for the `SimCall`'s `stage_times`.

    A launcher's `submit(workload, sim_config, figures, trace_s)` returns a `Future` of the
    timeline, holding the launch's error if it fails, and fills `figures` (`lower_s`, `launch_s`)
    by the time it is done; a launch it executes on another thread runs in a copy of its caller's
    `contextvars` context, as must any thread that launches."""
    issued_s = time.perf_counter()
    launcher = launcher or _in_process
    figures = {}
    timeline = launcher.submit(workload, _sim_config(config), figures, trace_s)
    return PendingLaunch(config, workload, trace_s, issued_s, timeline, figures, tuple(stage_ranks))


def launched(
    workload: OpGraphBytes,
    config: Path,
    launcher=None,
    trace_s: float = 0.0,
    stage_ranks: Sequence[int] = (),
):
    """`issue_launch(...)` waited for: the timeline, the workload launched and the launch as one
    `SimCall` used once."""
    return issue_launch(workload, config, launcher, trace_s, stage_ranks).result()


def completed_call(call, *arguments) -> Future:
    """`call(*arguments)` made now, its value or its error held in a done `Future`: the `submit`
    of a launcher that executes each launch before it returns."""
    done = Future()
    try:
        done.set_result(call(*arguments))
    except Exception as error:
        done.set_exception(error)
    return done


class _InProcessLauncher:
    """The launcher when none is given: each launch lowered and executed in this process, one at a
    time process-wide, before `submit` returns."""

    def submit(self, workload, config, figures: dict, trace_s: float = 0.0) -> Future:
        return completed_call(self._execute, workload, config, figures)

    @staticmethod
    def _execute(workload, config, figures: dict):
        from ultrasim.engine.lowering.program import SimProgram, in_process_launch_lock
        from ultrasim.engine.simulation.launch import execute_program

        with in_process_launch_lock:
            started = time.perf_counter()
            program = SimProgram.compile(workload, config)
            lowered = time.perf_counter()
            timeline = execute_program(program)
        figures.update(lower_s=lowered - started, launch_s=time.perf_counter() - lowered)
        return timeline


_in_process = _InProcessLauncher()


_one_config_per_file: dict = {}


def _sim_config(config: Path):
    """One `SimConfig` a config file, so every launch on it shares one object; the
    threads of one firing ask at once, and `setdefault` hands each the first one built."""
    from ultrasim.engine.config.sim_config import SimConfig

    if config not in _one_config_per_file:
        _one_config_per_file.setdefault(config, SimConfig.from_path(config))
    return _one_config_per_file[config]


def firing_metrics(result: TaskResult) -> dict:
    """A firing's engine launches, rank 0's compute and collective seconds over them, and its
    phases' seconds."""
    calls = result.sim_calls
    return {
        "launches": sum(call.uses for call in calls),
        "compute_s": sum(call.compute_s * call.uses for call in calls),
        "collective_s": sum(call.collective_s * call.uses for call in calls),
        "phases": {phase.name: phase.seconds for phase in result.phases},
    }


def firing_table(firings: dict) -> str:
    """One row a firing (`metrics["firings"]`), in seconds: the firing, its engine's compute and
    collectives and each phase of its chain."""
    names = list(dict.fromkeys(phase for firing in firings.values() for phase in firing["phases"]))
    header = ["firing", "seconds", "compute_s", "collective_s", "launches", *names]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for name, firing in firings.items():
        seconds = firing["phases"]
        cells = [
            name,
            f"{sum(seconds.values()):.4f}",
            *(f"{firing[key]:.4f}" for key in ("compute_s", "collective_s")),
            str(firing["launches"]),
            *(f"{seconds.get(phase, 0.0):.4f}" for phase in names),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def format_stage_section(stage_times: Sequence[StageTimes]) -> str:
    """The `breakdown.md` section of one launch's pipeline stages, one row a stage in stage order,
    in seconds."""
    lines = [
        "",
        "## Pipeline stages",
        "",
        "The time of one simulated mini-batch on the first rank of each stage.",
        "",
        "| stage | compute_s | exposed_wait_s | other_idle_s |",
        "| --- | --- | --- | --- |",
    ]
    lines += [
        f"| {stage} | {times.compute_s:.4f} | {times.exposed_wait_s:.4f} "
        f"| {times.other_idle_s:.4f} |"
        for stage, times in enumerate(stage_times)
    ]
    return "\n".join(lines) + "\n"


def write_outputs(
    out: Path,
    metrics: dict,
    results: dict[str, TaskResult],
    is_calibrated: bool,
    are_memory_units_measured: bool,
    section: str,
) -> dict:
    """`metrics` with `firings` (one `firing_metrics` a firing) and how its times were priced
    (`build_pricing_report` over the results' pricers, host profiles and `label_to_ms`) added,
    written to `out`/metrics.json; breakdown.md holds the firing table, the stages of each
    simulation call with more than one pipeline stage, and the workflow's own `section`."""
    import json

    from ultrasim.frontend.compute_modeling.pricing import build_pricing_report

    metrics["firings"] = {name: firing_metrics(result) for name, result in results.items()}
    # `update` adds, so a label whose sum is at most 0 stays (`+` would drop it)
    label_to_ms = Counter()
    for result in results.values():
        label_to_ms.update(result.label_to_ms)
    metrics.update(
        build_pricing_report(
            is_calibrated,
            [result.pricer for result in results.values() if result.pricer is not None],
            [result.host_profile for result in results.values() if result.host_profile is not None],
            label_to_ms,
            are_memory_units_measured,
        )
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    stage_sections = "".join(
        format_stage_section(call.stage_times)
        for result in results.values()
        for call in result.sim_calls
        if len(call.stage_times) > 1
    )
    (out / "breakdown.md").write_text(
        firing_table(metrics["firings"]) + stage_sections + section, encoding="utf-8"
    )
    return metrics
