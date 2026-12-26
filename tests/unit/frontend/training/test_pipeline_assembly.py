# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""One mini-batch of a pipeline as one `OpGraph`: its messages, the collectives inside a stage and
the one that spans stages, its closing parts, and what is refused. The stages are hand-built."""

import collections
import dataclasses

import pytest

from tests.builders import build_pipeline_stages
from tests.common import collective_groups, op_graph_records, rank_operations
from ultrasim.engine.lowering import CollectiveKind, HardwareKind
from ultrasim.engine.lowering.op_graph import read_op_graph
from ultrasim.frontend import tracing
from ultrasim.frontend.training.pipeline import (
    EventHostCost,
    PricedOperations,
    StageProgram,
    StageTrace,
    Transfer,
    assemble_stage,
    build_op_graph,
)

MICRO_BATCH_COUNT = 4
BOUNDARY_BYTES = 4096
EVENT_COST = EventHostCost(send_ns=7, receive_ns=8, drain_ns=9)
CLOSING_PARTS = ("gradient_zeroing", "gradient_sync", "optimizer_step")


def price_operations(operations, device_ns: int = 10, host_ns: int = 1) -> PricedOperations:
    count = len(operations)
    return PricedOperations(tuple(operations), (device_ns,) * count, (host_ns,) * count)


def build_program(stage: StageTrace) -> StageProgram:
    count = len(stage.workload.operations)
    gradient_zeroing, gradient_sync, optimizer_step = (
        price_operations(stage.workload.scopes[name].operations) for name in CLOSING_PARTS
    )
    return StageProgram(
        gradient_zeroing,
        assemble_stage(stage, [10] * count, [1] * count),
        gradient_sync,
        optimizer_step,
    )


def build_records(stages, block_size: int) -> list:
    """The records of the stages' `OpGraph`, which the lowering's own decoder accepts."""
    op_graph = build_op_graph([build_program(stage) for stage in stages], block_size, EVENT_COST)
    read_op_graph(op_graph)
    return op_graph_records(op_graph)


def list_messages(records) -> list:
    return [record.message for record in records if record.WhichOneof("entry") == "message"]


def list_collectives(records) -> list:
    return [record.collective for record in records if record.WhichOneof("entry") == "collective"]


def replace_scope(stage: StageTrace, name: str, operations: list) -> StageTrace:
    scopes = {
        **stage.workload.scopes,
        name: tracing.Trace(stage.workload.world_size, operations),
    }
    return dataclasses.replace(stage, workload=dataclasses.replace(stage.workload, scopes=scopes))


@pytest.fixture(name="stage_count", params=[2, 4], ids=["pp2", "pp4"])
def _stage_count(request):
    return request.param


@pytest.fixture(name="records")
def _records(stage_count):
    """Tensor parallel 2 and data parallel 2 on each stage."""
    stages = build_pipeline_stages(
        stage_count,
        MICRO_BATCH_COUNT,
        tensor_parallel_size=2,
        data_parallel_size=2,
        boundary_bytes=BOUNDARY_BYTES,
    )
    return build_records(stages, 4)


def test_pipeline_messages_count_and_bytes(stage_count, records):
    messages = list_messages(records)

    # four pipelines, one for each tensor-parallel rank of each data-parallel replica
    assert len(messages) == 2 * (stage_count - 1) * MICRO_BATCH_COUNT * 4
    assert {message.bytes for message in messages} == {BOUNDARY_BYTES}


def test_pipeline_messages_end_at_neighbour(stage_count, records):
    # the rank order is tensor parallel, then data parallel, then the pipeline, outermost
    coordinates_to_rank = {
        (stage, replica, tensor_rank): tensor_rank + 2 * replica + 4 * stage
        for stage in range(stage_count)
        for replica in range(2)
        for tensor_rank in range(2)
    }
    expected = collections.Counter()
    for (stage, replica, tensor_rank), rank in coordinates_to_rank.items():
        for neighbour in (stage - 1, stage + 1):
            peer = coordinates_to_rank.get((neighbour, replica, tensor_rank))
            if peer is not None:
                expected[rank, peer] = MICRO_BATCH_COUNT
    messages = list_messages(records)
    assert (
        collections.Counter((message.source, message.destination) for message in messages)
        == expected
    )

    # both ends take the messages between two ranks in one order
    pair_to_sent = collections.defaultdict(list)
    pair_to_received = collections.defaultdict(list)
    for rank in coordinates_to_rank.values():
        for operation in rank_operations(records, rank):
            action = operation.WhichOneof("action")
            if action == "send":
                message = messages[operation.send.message]
                assert message.source == rank
                pair_to_sent[rank, message.destination].append(operation.send.message)
            elif action == "receive":
                message = messages[operation.receive]
                assert message.destination == rank
                pair_to_received[message.source, rank].append(operation.receive)
    assert pair_to_sent == pair_to_received
    assert set(pair_to_sent) == set(expected)


def test_pipeline_receive_precedes_later_work(stage_count, records):
    for rank in range(4 * stage_count):
        operations = rank_operations(records, rank)
        receives = {
            position
            for position, operation in enumerate(operations)
            if operation.WhichOneof("action") == "receive"
        }
        assert receives
        for position in receives:
            resource = operations[position].hardware_resource
            # the stream is the GPU's first lane
            assert (resource.kind, resource.lane) == (HardwareKind.GPU, 0)
            assert any(position in operation.after for operation in operations[position + 1 :])
        waited = {
            launch
            for operation in operations
            if operation.WhichOneof("action") == "wait"
            for launch in operation.wait.launches
        }
        assert not waited & receives


def test_stage_collectives_stay_in_block(stage_count, records):
    groups = collective_groups(records)
    group_to_payloads = collections.defaultdict(list)
    for group, collective in zip(groups, list_collectives(records), strict=True):
        if len(group) == 2:
            group_to_payloads[tuple(group)].append(collective.bytes)

    expected = {}
    for stage in range(stage_count):
        first = 4 * stage
        for tensor_group in ((first, first + 1), (first + 2, first + 3)):
            # one all-reduce a pass, a forward and a backward pass a micro-batch
            expected[tensor_group] = [1_024] * (2 * MICRO_BATCH_COUNT)
        for data_group in ((first, first + 2), (first + 1, first + 3)):
            # the gradient sync, of the stage's own bytes
            expected[data_group] = [1_000 * (stage + 1)]
    assert group_to_payloads == expected


def test_spanning_collective_appears_once(stage_count, records):
    world = list(range(4 * stage_count))
    spanning = [index for index, group in enumerate(collective_groups(records)) if len(group) != 2]

    (index,) = spanning
    assert collective_groups(records)[index] == world
    assert list_collectives(records)[index].bytes == 4
    for rank in world:
        launches = [
            operation.collective
            for operation in rank_operations(records, rank)
            if operation.WhichOneof("action") == "collective"
        ]
        assert launches.count(index) == 1


def test_rank_mini_batch_follows_step_order():
    first, last = build_pipeline_stages(2, 1)
    records = build_records((first, last), 1)

    def list_steps(rank: int) -> list[str]:
        """The operations but the host's issues, without their positions in the list."""
        return [
            operation.name.lstrip("0123456789").removeprefix("_")
            for operation in rank_operations(records, rank)
            if not operation.name.endswith(":host")
        ]

    # the last stage: receive the forward tensor, both passes, send the gradient back
    assert list_steps(1) == [
        "zero_.default",
        *("receive_0", "drain_2"),
        *("mm.default", "mm_backward.default"),
        *("send_5", "send_5_wait", "drain_7"),
        *("all_reduce", "all_reduce_wait", "_fused_adam_.default"),
    ]


def test_events_carry_host_cost():
    records = build_records(build_pipeline_stages(2, 1), 1)

    name_to_ns = {
        operation.name: operation.compute.duration_ns
        for operation in rank_operations(records, 1)
        if operation.hardware_resource.kind == HardwareKind.CPU
    }
    assert name_to_ns["receive_0:host"] == 8
    assert name_to_ns["drain_2"] == 9
    assert name_to_ns["send_5:host"] == 7


def test_one_block_equals_trace_graph():
    (stage,) = build_pipeline_stages(1, 3, tensor_parallel_size=2, data_parallel_size=2)
    program = build_program(stage)

    records = op_graph_records(build_op_graph([program], 4, EVENT_COST))

    # the parts in a row, each launch id moved past those of the parts before it
    operations = []
    for part in (
        program.gradient_zeroing,
        program.micro_batches,
        program.gradient_sync,
        program.optimizer_step,
    ):
        offset = 100 * len(operations)
        for operation in part.operations:
            if operation.launch_id is not None:
                operation = dataclasses.replace(operation, launch_id=operation.launch_id + offset)
            elif operation.waited_launch_id is not None:
                operation = dataclasses.replace(
                    operation, waited_launch_id=operation.waited_launch_id + offset
                )
            operations.append(operation)
    count = len(operations)
    expected = tracing.Trace(4, operations).op_graph([10] * count, [1] * count, {})
    assert records == op_graph_records(expected)


def test_pipeline_rejects_unpaired_transfer():
    first, last = build_pipeline_stages(2, 2)
    extra = Transfer(is_send=True, peer_stage=1, payload_bytes=BOUNDARY_BYTES)
    first = dataclasses.replace(first, schedule=(*first.schedule, extra))
    with pytest.raises(
        ValueError, match="stage 0 issues 3 sends to stage 1, which issues 2 receives .*transfer 2"
    ):
        build_records((first, last), 1)


def test_pipeline_rejects_unequal_transfer_bytes():
    first, _ = build_pipeline_stages(2, 2, boundary_bytes=4096)
    _, last = build_pipeline_stages(2, 2, boundary_bytes=8192)
    with pytest.raises(
        ValueError, match="transfer 0 from pipeline stage 0 to stage 1 is sent as 4096 bytes"
    ):
        build_records((first, last), 1)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        pytest.param({"bytes": 8}, "launch 0 .* of 8 bytes on pipeline stage 1", id="bytes"),
        pytest.param(
            {"collective": CollectiveKind.BROADCAST}, r"launch 0 .*\(BROADCAST\)", id="kind"
        ),
        pytest.param({"group_ranks": (1, 0)}, "no translate of a group", id="group"),
    ],
)
def test_pipeline_rejects_unlike_spanning_launch(changed, message):
    first, last = build_pipeline_stages(2, 2)
    launch, *rest = last.workload.scopes["optimizer_step"].operations
    last = replace_scope(last, "optimizer_step", [dataclasses.replace(launch, **changed), *rest])
    with pytest.raises(ValueError, match=message):
        build_records((first, last), 1)


@pytest.mark.parametrize("absent_stage", [0, 1])
def test_pipeline_rejects_absent_spanning_launch(absent_stage):
    stages = list(build_pipeline_stages(2, 2))
    stages[absent_stage] = replace_scope(stages[absent_stage], "optimizer_step", [])
    with pytest.raises(ValueError, match="pipeline stage 1 launches"):
        build_records(stages, 1)


def test_pipeline_rejects_unlinked_wait():
    first, last = build_pipeline_stages(2, 2)
    unlinked = [tracing.Operation(name="all_reduce_wait", waited_launch_id=5)]
    last = replace_scope(last, "gradient_sync", unlinked)
    with pytest.raises(ValueError, match="pipeline stage 1: .*waits launch id 5"):
        build_records((first, last), 1)
