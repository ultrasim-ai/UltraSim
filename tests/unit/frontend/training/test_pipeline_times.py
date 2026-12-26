# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The times of one mini-batch of a pipeline in the kernel: when each stage starts each pass, what
each stage waits, and when the mini-batch finishes, against times worked out by hand from the 1F1B
order. The stages are hand-built and each pass is given its duration, so a time depends only on
the order of the passes and on the transfers between the stages."""

import pytest

from tests.builders import build_pipeline_stages, mesh_config
from tests.common import kernel_result
from ultrasim.engine.lowering.op_graph import read_op_graph
from ultrasim.engine.lowering.program import SimProgram
from ultrasim.frontend.task import StageTimes
from ultrasim.frontend.training.pipeline import (
    EventHostCost,
    PricedOperations,
    StageProgram,
    assemble_stage,
    build_op_graph,
)

MS = 1_000_000  # ns
# A transfer of 4,096 bytes and a collective of 1,024 bytes or less each take microseconds, and a
# mini-batch here holds at most 56 of them: the times are compared to half a millisecond.
TOLERANCE_MS = 0.5
NO_EVENT_COST = EventHostCost(send_ns=0, receive_ns=0, drain_ns=0)
GIBIBYTE = 1 << 30


def price_closing_part(operations) -> PricedOperations:
    """A closing part that takes no time."""
    count = len(operations)
    return PricedOperations(tuple(operations), (0,) * count, (0,) * count)


def simulate_stages(
    stage_pass_ms,
    micro_batch_count: int,
    *,
    tensor_parallel_size: int = 1,
    boundary_bytes: int = 4096,
    pass_host_ms: int = 0,
    event_cost: EventHostCost = NO_EVENT_COST,
):
    """One mini-batch of `micro_batch_count` micro-batches on the mesh of 100 Gb/s wires:
    `stage_pass_ms[s]` is stage s's forward and backward pass in ms, and the host takes
    `pass_host_ms` to issue each pass. Returns the decoded `OpGraph` and its timeline."""
    stages = build_pipeline_stages(
        len(stage_pass_ms),
        micro_batch_count,
        tensor_parallel_size=tensor_parallel_size,
        boundary_bytes=boundary_bytes,
    )
    programs = []
    for stage, (forward_ms, backward_ms) in zip(stages, stage_pass_ms, strict=True):
        operations = stage.workload.operations
        is_pass = [
            operation.collective is None and operation.waited_launch_id is None
            for operation in operations
        ]
        device_ns = [
            is_pass[index] * (backward_ms if operation.backward else forward_ms) * MS
            for index, operation in enumerate(operations)
        ]
        host_ns = [pass_host_ms * MS * is_pass[index] for index in range(len(operations))]
        scopes = stage.workload.scopes
        programs.append(
            StageProgram(
                price_closing_part(scopes["gradient_zeroing"].operations),
                assemble_stage(stage, device_ns, host_ns),
                price_closing_part(scopes["gradient_sync"].operations),
                price_closing_part(scopes["optimizer_step"].operations),
            )
        )
    op_graph = build_op_graph(programs, tensor_parallel_size, event_cost)
    rank_count = len(stage_pass_ms) * tensor_parallel_size
    timeline = kernel_result(SimProgram.compile(op_graph, mesh_config(rank_count)))
    return read_op_graph(op_graph), timeline


def list_pass_spans_ms(graph, timeline, rank: int) -> list[tuple[float, float]]:
    """The start and the finish of each pass of `rank`, in issue order, in ms."""
    return [
        tuple(ns / MS for ns in timeline.compute_times[rank, position])
        for position, operation in enumerate(graph.operations(rank))
        if operation.name.endswith(("mm.default", "mm_backward.default"))
    ]


def read_stage_times_ms(graph, timeline, rank: int) -> tuple[float, float, float]:
    times = StageTimes.read(graph, timeline, rank)
    return (times.compute_s * 1e3, times.exposed_wait_s * 1e3, times.other_idle_s * 1e3)


def assert_spans_equal(spans, expected) -> None:
    assert len(spans) == len(expected)
    for span, expected_span in zip(spans, expected):
        assert span == pytest.approx(expected_span, abs=TOLERANCE_MS)


# Two stages, two micro-batches. Stage 0 runs F0 F1 B0 B1 and stage 1 runs F0 B0 F1 B1. A forward
# pass of stage 1 starts when stage 0's forward pass of that micro-batch has finished, and a
# backward pass of stage 0 when stage 1's backward pass of it has.
@pytest.mark.parametrize(
    ("stage_pass_ms", "first_spans", "last_spans", "finish_ms", "first_times", "last_times"),
    [
        # Stage 1 is the slow one. Stage 0: F0 0-10, F1 10-20. Stage 1: F0 from 10 to 50, B0 to
        # 130, F1 to 170, B1 to 250. Stage 0: B0 from 130 to 150, B1 from 250 to 270.
        # Stage 0 asks for the first gradient at 20 and for the second at 150, so it waits
        # 110 + 100. Stage 1 asks for the first tensor at 0, and the second has arrived when it
        # asks at 130: it waits 10, and from 250 to 270 it only waits for stage 0 to finish.
        pytest.param(
            [(10, 20), (40, 80)],
            [(0, 10), (10, 20), (130, 150), (250, 270)],
            [(10, 50), (50, 130), (130, 170), (170, 250)],
            270,
            (60, 210, 0),
            (240, 10, 20),
            id="last stage slow",
        ),
        # Stage 0 is the slow one. Stage 0: F0 0-40, F1 40-80. Stage 1: F0 40-50, B0 50-70, then
        # it waits for the second tensor until 80: F1 80-90, B1 90-110. Stage 0 holds each
        # gradient before it asks for it: B0 80-160, B1 160-240, and it waits nothing. Stage 1
        # waits 40 + 10, and is idle from 110 to 240.
        pytest.param(
            [(40, 80), (10, 20)],
            [(0, 40), (40, 80), (80, 160), (160, 240)],
            [(40, 50), (50, 70), (80, 90), (90, 110)],
            240,
            (240, 0, 0),
            (60, 50, 130),
            id="first stage slow",
        ),
    ],
)
def test_pass_starts_follow_slower_stage(
    stage_pass_ms, first_spans, last_spans, finish_ms, first_times, last_times
):
    graph, timeline = simulate_stages(stage_pass_ms, 2)

    assert_spans_equal(list_pass_spans_ms(graph, timeline, 0), first_spans)
    assert_spans_equal(list_pass_spans_ms(graph, timeline, 1), last_spans)
    assert timeline.program_finish_ns / MS == pytest.approx(finish_ms, abs=TOLERANCE_MS)
    assert read_stage_times_ms(graph, timeline, 0) == pytest.approx(first_times, abs=TOLERANCE_MS)
    assert read_stage_times_ms(graph, timeline, 1) == pytest.approx(last_times, abs=TOLERANCE_MS)


def test_host_time_delays_each_pass():
    # One micro-batch; the host takes 100 to issue a pass, 10 a send, 20 a receive and 40 a drain,
    # and a drain follows each exchange.
    # Stage 0: issues F by 100, F runs to 101; issues the send by 110; drains by 150; issues the
    # receive of the gradient by 170.
    # Stage 1: issues the receive by 20; the tensor arrives at 110; drains by 150; issues F by
    # 250, F runs to 254; issues B by 350, B runs to 358; issues the send by 360.
    # Stage 0: the gradient arrives at 360; drains by 400; issues B by 500, B runs to 502.
    # Stage 0 waits from 170 to 360 and stage 1 from 20 to 110.
    graph, timeline = simulate_stages(
        [(1, 2), (4, 8)],
        1,
        pass_host_ms=100,
        event_cost=EventHostCost(send_ns=10 * MS, receive_ns=20 * MS, drain_ns=40 * MS),
    )

    assert_spans_equal(list_pass_spans_ms(graph, timeline, 0), [(100, 101), (500, 502)])
    assert_spans_equal(list_pass_spans_ms(graph, timeline, 1), [(250, 254), (350, 358)])
    assert timeline.program_finish_ns / MS == pytest.approx(502, abs=TOLERANCE_MS)
    assert read_stage_times_ms(graph, timeline, 0) == pytest.approx((3, 190, 309), abs=TOLERANCE_MS)
    assert read_stage_times_ms(graph, timeline, 1) == pytest.approx((12, 90, 400), abs=TOLERANCE_MS)


# Every pass of every stage takes 10. The last stage starts its first pass once each stage before
# it has run one forward pass, then runs its micro-batches one after another, 20 each, and the
# last gradient passes back through each stage before it: 20 x (micro-batches + stages - 1).
@pytest.mark.parametrize(
    ("stage_count", "micro_batch_count", "finish_ms"),
    [
        pytest.param(2, 2, 60, id="pp2 of 2"),
        pytest.param(2, 4, 100, id="pp2 of 4"),
        pytest.param(4, 4, 140, id="pp4 of 4"),
        pytest.param(4, 8, 220, id="pp4 of 8"),
    ],
)
def test_like_stages_finish_by_stage_and_micro_batch_count(
    stage_count, micro_batch_count, finish_ms
):
    graph, timeline = simulate_stages([(10, 10)] * stage_count, micro_batch_count)

    assert timeline.program_finish_ns / MS == pytest.approx(finish_ms, abs=TOLERANCE_MS)
    for rank in range(stage_count):
        compute_ms, exposed_wait_ms, other_idle_ms = read_stage_times_ms(graph, timeline, rank)
        assert compute_ms == pytest.approx(20 * micro_batch_count)
        # the passes and the waits of a stage fill the mini-batch
        assert compute_ms + exposed_wait_ms + other_idle_ms == pytest.approx(
            finish_ms, abs=TOLERANCE_MS
        )


def test_block_ranks_share_stage_times():
    graph, timeline = simulate_stages([(10, 20), (40, 80)], 2, tensor_parallel_size=2)

    def list_rank_spans(rank: int) -> list:
        return [
            timeline.compute_times.get((rank, position))
            for position in range(len(graph.operations(rank)))
        ]

    # ranks 0 and 1 are stage 0's block, ranks 2 and 3 stage 1's
    assert list_rank_spans(1) == list_rank_spans(0)
    assert list_rank_spans(3) == list_rank_spans(2)
    # the all-reduce of each pass adds microseconds to the times of two stages of one rank each
    assert_spans_equal(
        list_pass_spans_ms(graph, timeline, 0), [(0, 10), (10, 20), (130, 150), (250, 270)]
    )
    assert_spans_equal(
        list_pass_spans_ms(graph, timeline, 2), [(10, 50), (50, 130), (130, 170), (170, 250)]
    )


def test_boundary_transfer_delays_next_stage():
    # 1 GiB at 100 Gb/s takes 85.9 ms or more on the wire, and under 100 ms. One micro-batch:
    # stage 0's F runs to 1, the tensor is on the wire, stage 1's F and B take 12, the gradient is
    # on the wire, and stage 0's B takes 2.
    graph, timeline = simulate_stages([(1, 2), (4, 8)], 1, boundary_bytes=GIBIBYTE)

    (last_forward_start_ms, _), _ = list_pass_spans_ms(graph, timeline, 1)
    assert 1 + 85.9 <= last_forward_start_ms <= 1 + 100
    assert 15 + 2 * 85.9 <= timeline.program_finish_ns / MS <= 15 + 2 * 100
    # stage 0 asks for the gradient once its own send has left, so it waits stage 1's passes and
    # one transfer; stage 1 waits stage 0's pass and one transfer
    _, first_wait_ms, _ = read_stage_times_ms(graph, timeline, 0)
    _, last_wait_ms, _ = read_stage_times_ms(graph, timeline, 1)
    assert 12 + 85.9 <= first_wait_ms <= 12 + 100
    assert 1 + 85.9 <= last_wait_ms <= 1 + 100
