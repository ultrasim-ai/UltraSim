# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The assembly of one pipeline stage: its one traced micro-batch copied into each pass start of
its stage schedule. The stages here are hand-built."""

import pytest

from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend import tracing
from ultrasim.frontend.training.pipeline import (
    Drain,
    PassStart,
    StageTrace,
    Transfer,
    TransferWait,
    assemble_stage,
    split_passes,
)

FORWARD = PassStart(is_backward=False)
BACKWARD = PassStart(is_backward=True)


def compute(name: str, *, backward: bool = False) -> tracing.Operation:
    return tracing.Operation(name=name, backward=backward)


def launch(launch_id: int, *, backward: bool = False) -> tracing.Operation:
    return tracing.Operation(
        name="all_reduce",
        collective=CollectiveKind.ALL_REDUCE,
        bytes=1 << 20,
        group_ranks=(0, 1),
        launch_id=launch_id,
        backward=backward,
    )


def wait(launch_id: int, *, backward: bool = False) -> tracing.Operation:
    return tracing.Operation(name="all_reduce_wait", waited_launch_id=launch_id, backward=backward)


def build_stage_trace(operations: list[tracing.Operation], schedule: tuple) -> StageTrace:
    return StageTrace(
        stage_index=1, workload=tracing.Trace(2, operations), parameters={}, schedule=schedule
    )


def assemble_unpriced(operations: list[tracing.Operation], schedule: tuple):
    unpriced_ns = [0] * len(operations)
    return assemble_stage(build_stage_trace(operations, schedule), unpriced_ns, unpriced_ns)


def test_pass_starts_place_their_segments():
    operations = [compute("embed"), compute("loss"), compute("loss_grad", backward=True)]
    schedule = (
        Transfer(is_send=False, peer_stage=0, payload_bytes=4096),
        TransferWait(0),
        Drain(),
        FORWARD,
        FORWARD,
        BACKWARD,
        Transfer(is_send=True, peer_stage=0, payload_bytes=4096),
        BACKWARD,
    )

    assembled = assemble_unpriced(operations, schedule)

    assert [operation.name for operation in assembled.operations] == [
        *("embed", "loss"),
        *("embed", "loss"),
        "loss_grad",
        "loss_grad",
    ]
    assert assembled.schedule == schedule
    # the operations before each event
    assert assembled.event_positions == (0, 0, 0, 0, 2, 4, 5, 5)


def test_copied_wait_names_own_launch():
    operations = [
        launch(3),
        wait(3),
        launch(8, backward=True),
        launch(9, backward=True),
        wait(9, backward=True),
        wait(8, backward=True),
    ]

    copies = assemble_unpriced(operations, (FORWARD, FORWARD, BACKWARD, BACKWARD)).operations

    launch_id_to_position = {
        operation.launch_id: position
        for position, operation in enumerate(copies)
        if operation.launch_id is not None
    }
    waited_positions = {
        position: launch_id_to_position[operation.waited_launch_id]
        for position, operation in enumerate(copies)
        if operation.waited_launch_id is not None
    }
    # six launches, no id shared by two copies
    assert sorted(launch_id_to_position.values()) == [0, 2, 4, 5, 8, 9]
    assert waited_positions == {1: 0, 3: 2, 6: 5, 7: 4, 10: 9, 11: 8}


def test_assembly_rejects_wait_outside_segment():
    operations = [launch(0), compute("loss_grad", backward=True), wait(0, backward=True)]
    with pytest.raises(
        ValueError, match=r"stage 1: .*operation 2 \(all_reduce_wait\) .*waits launch id 0"
    ):
        assemble_unpriced(operations, (FORWARD, BACKWARD))


def test_assembly_rejects_repeated_launch_id():
    operations = [launch(0), launch(0), wait(0), compute("loss_grad", backward=True)]
    with pytest.raises(ValueError, match=r"stage 1: .*launch id 0 of operation 1 .*used twice"):
        assemble_unpriced(operations, (FORWARD, BACKWARD))


def test_assembly_rejects_forward_after_backward():
    operations = [compute("embed"), compute("loss_grad", backward=True), compute("late_forward")]
    with pytest.raises(ValueError, match=r"stage 1: .*operation 2 \(late_forward\)"):
        assemble_unpriced(operations, (FORWARD, BACKWARD))


@pytest.mark.parametrize(("backward", "absent_pass"), [(False, "backward"), (True, "forward")])
def test_pass_split_rejects_absent_pass(backward, absent_pass):
    with pytest.raises(ValueError, match=f"no {absent_pass} operation"):
        split_passes([compute("matmul", backward=backward)])


def test_copies_carry_operation_prices():
    operations = [compute("embed"), compute("loss"), compute("loss_grad", backward=True)]
    stage = build_stage_trace(operations, (FORWARD, FORWARD, BACKWARD, BACKWARD))

    assembled = assemble_stage(stage, [10, 20, 30], [1, 2, 3])

    assert assembled.device_ns == (10, 20, 10, 20, 30, 30)
    assert assembled.host_ns == (1, 2, 1, 2, 3, 3)


@pytest.mark.parametrize("waited_event", [1, 2, 9, -1], ids=["pass", "later", "absent", "negative"])
def test_assembly_rejects_wait_without_transfer(waited_event):
    receive = Transfer(is_send=False, peer_stage=0, payload_bytes=4096)
    schedule = (receive, FORWARD, TransferWait(waited_event), receive, BACKWARD)
    operations = [compute("embed"), compute("loss_grad", backward=True)]
    with pytest.raises(ValueError, match=f"stage 1: event 2 waits event {waited_event}"):
        assemble_unpriced(operations, schedule)
