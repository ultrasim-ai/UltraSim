# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A firing's metrics: each launch's seconds weighted by its uses, and each phase's seconds; the
share of the device time at each pricing label, summed over the firings; and the times of each
pipeline stage, read from the timeline and written to breakdown.md."""

import json

import pytest

from tests.builders import GPU_STREAM, gpu_lane, sim_config_file, timed_sim_call
from tests.fakes import FakeLauncher, FakeTimeline
from ultrasim.engine.lowering import OpGraphBuilder
from ultrasim.frontend.host_cost import Phase, Term
from ultrasim.frontend.task import TaskResult, firing_metrics, issue_launch, write_outputs

pytestmark = pytest.mark.cpu_only


def test_firing_metrics_weight_uses():
    result = TaskResult(
        phases=(
            Phase("a", "cpu", (Term("e", "m", 1, 3e-3),)),
            Phase("b", "cpu", (Term("e", "m", 1, 1e-3),)),
        ),
        sim_calls=(
            timed_sim_call(compute_s=1.0, collective_s=0.5, uses=2),
            timed_sim_call(compute_s=0.25, collective_s=0.0, uses=1),
        ),
        pricer=None,
        host_profile=None,
        label_to_ms={},
    )
    assert firing_metrics(result) == {
        "launches": 3,
        "compute_s": 2.25,
        "collective_s": 1.0,
        "phases": {"a": 3e-3, "b": 1e-3},
    }


def test_outputs_keep_label_summed_below_zero(tmp_path):
    # an excess read on two token lines is kept below 0, since it is data: its label's share too
    results = {
        "prefill": TaskResult((), (), None, None, {"measured": 2.0, "interpolated": -0.5}),
        "decode": TaskResult((), (), None, None, {"measured": 1.0}),
    }

    write_outputs(tmp_path, {}, results, True, True, "")

    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    # of 3.0 - 0.5 = 2.5 ms
    assert metrics["label_to_time_fraction"] == {
        "interpolated": pytest.approx(-0.2),
        "measured": pytest.approx(1.2),
    }


MS = 1_000_000  # ns


def _launch_two_stages(tmp_path, stage_ranks):
    """The `SimCall` of two stages of two ranks each, whose first ranks 0 and 2 exchange one
    message each way; it finishes at 1,000 ms."""
    builder = OpGraphBuilder(4)
    forward = builder.add_message(0, 2, 4096)
    backward = builder.add_message(2, 0, 4096)
    builder.add_compute(0, "forward_pass", GPU_STREAM, 100 * MS)
    builder.add_send(0, "send_forward", gpu_lane(1), forward, after=[0])
    builder.add_receive(0, "receive_backward", GPU_STREAM, backward, after=[0])
    builder.add_compute(0, "backward_pass", GPU_STREAM, 200 * MS, after=[2])
    builder.add_receive(2, "receive_forward", GPU_STREAM, forward)
    builder.add_compute(2, "both_passes", GPU_STREAM, 400 * MS, after=[0])
    builder.add_send(2, "send_backward", gpu_lane(1), backward, after=[1])
    timeline = FakeTimeline(
        1_000 * MS,
        compute_times={
            (0, 0): (0, 100 * MS),
            # a send's span is given a length here, so a stage time that counts it is wrong
            (0, 1): (100 * MS, 130 * MS),
            (0, 2): (100 * MS, 700 * MS),
            (0, 3): (700 * MS, 900 * MS),
            (2, 0): (0, 150 * MS),
            (2, 1): (150 * MS, 550 * MS),
            (2, 2): (550 * MS, 580 * MS),
        },
    )
    config = sim_config_file(tmp_path, 4)
    launcher = FakeLauncher(timeline=timeline)
    _, _, sim_call = issue_launch(
        builder.build(), config, launcher, stage_ranks=stage_ranks
    ).result()
    return sim_call


def test_stage_times_split_program_finish(tmp_path):
    sim_call = _launch_two_stages(tmp_path, stage_ranks=(0, 2))

    stage_times = [
        (stage.compute_s, stage.exposed_wait_s, stage.other_idle_s)
        for stage in sim_call.stage_times
    ]
    # stage 0: 100 + 200 of compute, 700 - 100 of wait, 1,000 - 300 - 600 of other idle;
    # stage 1: 400 of compute, 150 - 0 of wait, 1,000 - 400 - 150 of other idle
    assert stage_times == [
        pytest.approx((0.3, 0.6, 0.1)),
        pytest.approx((0.4, 0.15, 0.45)),
    ]


@pytest.mark.parametrize(
    ("stage_ranks", "stage_rows"),
    [
        pytest.param(
            (0, 2),
            ["| 0 | 0.3000 | 0.6000 | 0.1000 |", "| 1 | 0.4000 | 0.1500 | 0.4500 |"],
            id="two stages",
        ),
        pytest.param((0,), [], id="one stage"),
        pytest.param((), [], id="no stage"),
    ],
)
def test_breakdown_lists_pipeline_stages(tmp_path, stage_ranks, stage_rows):
    sim_call = _launch_two_stages(tmp_path, stage_ranks)
    results = {"train_step": TaskResult((), (sim_call,), None, None, {})}

    write_outputs(tmp_path, {}, results, True, True, "\nmemory\n")

    # the firing table is a header, a rule and one row; the workflow's own section ends the file
    lines = (tmp_path / "breakdown.md").read_text(encoding="utf-8").splitlines()
    assert lines[-2:] == ["", "memory"]
    stage_lines = lines[3:-2]
    assert [line for line in stage_lines if line[:3] in ("| 0", "| 1")] == stage_rows
    assert bool(stage_lines) == bool(stage_rows)
