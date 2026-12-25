# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""One pipeline stage of a training mini-batch: its work, traced once on one micro-batch, and its
stage schedule, the order in which the framework runs the mini-batch's passes and transfers.
`assemble_stage` joins the two into the operations one rank of the stage runs, and `build_op_graph`
joins the stages into the mini-batch's one `OpGraph`.

The ranks are in contiguous blocks of one size, a block a stage in stage order, and every rank of a
block runs its stage's operations. A micro-batch is taken to do the same work wherever it is in the
mini-batch. The module names no framework: an adapter records the work and the schedule."""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ultrasim.engine.lowering.op_graph import OpGraphBuilder, OpGraphBytes
    from ultrasim.frontend import tracing


@dataclass(frozen=True)
class PassStart:
    """The stage starts the forward or the backward pass of its next micro-batch."""

    is_backward: bool


@dataclass(frozen=True)
class Transfer:
    """The stage issues a send to, or a receive from, the same position of stage `peer_stage`."""

    is_send: bool
    peer_stage: int
    payload_bytes: int


@dataclass(frozen=True)
class TransferWait:
    """The stage waits on an earlier transfer; `transfer_index` is that `Transfer`'s index among all
    the events of the schedule."""

    transfer_index: int


@dataclass(frozen=True)
class Drain:
    """The host waits for the device work issued before it."""


ScheduleEvent = PassStart | Transfer | TransferWait | Drain


@dataclass(frozen=True)
class StageTrace:
    """One stage's work and order: `workload` the trace of one micro-batch, a forward pass then its
    backward pass, on the first rank of stage `stage_index`; `parameters` that rank's parameter
    counts as its adapter reports them; `schedule` the mini-batch's events in issue order."""

    stage_index: int
    workload: tracing.Trace
    parameters: dict
    schedule: tuple[ScheduleEvent, ...]


@dataclass(frozen=True)
class AssembledStage:
    """The operations one rank of a stage runs in a mini-batch. `device_ns` and `host_ns` hold one
    entry an operation. `event_positions` holds one entry an event of `schedule`: how many
    operations precede it, so the event is placed before the operation at that index (after the
    last one where they are equal in number). Launch ids are unique over `operations`; groups are
    as the stage's first rank recorded them."""

    operations: tuple[tracing.Operation, ...]
    device_ns: tuple[int, ...]
    host_ns: tuple[int, ...]
    schedule: tuple[ScheduleEvent, ...]
    event_positions: tuple[int, ...]


@dataclass(frozen=True)
class PricedOperations:
    """One closing part of a mini-batch on one rank of a stage: `device_ns` and `host_ns` hold one
    entry an operation."""

    operations: tuple[tracing.Operation, ...]
    device_ns: tuple[int, ...]
    host_ns: tuple[int, ...]


@dataclass(frozen=True)
class EventHostCost:
    """The host's ns of a stage schedule's events: to issue a send, to issue a receive, and to
    drain an idle device."""

    send_ns: int
    receive_ns: int
    drain_ns: int


@dataclass(frozen=True)
class StageProgram:
    """What one rank of a stage runs in a mini-batch, in this order."""

    gradient_zeroing: PricedOperations
    micro_batches: AssembledStage
    gradient_sync: PricedOperations
    optimizer_step: PricedOperations


def split_passes(
    operations: Sequence[tracing.Operation],
) -> tuple[list[tracing.Operation], list[tracing.Operation]]:
    """The forward and the backward segment of one micro-batch's operations. A list that is not one
    forward pass followed by one backward pass is refused."""
    forward = [operation for operation in operations if not operation.backward]
    backward = [operation for operation in operations if operation.backward]
    for pass_name, segment in (("forward", forward), ("backward", backward)):
        if not segment:
            raise ValueError(
                f"the micro-batch holds no {pass_name} operation: a stage is traced on one "
                "forward pass followed by one backward pass"
            )
    for index, operation in enumerate(operations[len(forward) :], start=len(forward)):
        if not operation.backward:
            raise ValueError(
                f"operation {index} ({operation.name}) is a forward operation after a backward "
                "one: a stage is traced on one forward pass followed by one backward pass"
            )
    return forward, backward


def _check_segment_links(segment: Sequence[tracing.Operation], first_index: int) -> None:
    """Refuse a launch id used twice in `segment` and a wait whose launch is not earlier in it: a
    copy could not tell which launch such a wait names. `first_index` is the segment's first
    operation in the micro-batch."""
    launch_ids: set[int] = set()
    for index, operation in enumerate(segment, start=first_index):
        if operation.launch_id is not None:
            if operation.launch_id in launch_ids:
                raise ValueError(
                    f"launch id {operation.launch_id} of operation {index} ({operation.name}) "
                    "is used twice"
                )
            launch_ids.add(operation.launch_id)
        waited = operation.waited_launch_id
        if waited is not None and waited not in launch_ids:
            raise ValueError(
                f"operation {index} ({operation.name}) waits launch id {waited}, which no "
                "earlier launch of its own pass holds"
            )


def _copy_segment(
    segment: Sequence[tracing.Operation], first_position: int
) -> list[tracing.Operation]:
    """`segment` placed at `first_position` of the stage's operations: each launch's id is its
    position there, and a wait names the launch of this copy."""
    launch_id_to_copied_id: dict[int, int] = {}
    copies = []
    for position, operation in enumerate(segment, start=first_position):
        if operation.launch_id is not None:
            launch_id_to_copied_id[operation.launch_id] = position
            operation = dataclasses.replace(operation, launch_id=position)
        elif operation.waited_launch_id is not None:
            operation = dataclasses.replace(
                operation, waited_launch_id=launch_id_to_copied_id[operation.waited_launch_id]
            )
        copies.append(operation)
    return copies


def _check_transfer_waits(schedule: Sequence[ScheduleEvent]) -> None:
    """Refuse a wait that names no earlier transfer of `schedule`."""
    for index, event in enumerate(schedule):
        if isinstance(event, TransferWait) and not (
            0 <= event.transfer_index < index
            and isinstance(schedule[event.transfer_index], Transfer)
        ):
            raise ValueError(
                f"event {index} waits event {event.transfer_index}, which is no earlier transfer "
                "of the stage schedule"
            )


def assemble_stage(
    stage: StageTrace, device_ns: Sequence[int], host_ns: Sequence[int]
) -> AssembledStage:
    """`stage`'s mini-batch: a copy of the forward or the backward segment at each pass start of its
    schedule. `device_ns` and `host_ns` price the whole micro-batch, one entry an operation of
    `stage.workload`, and each copy carries the prices of its operations. A micro-batch or a
    schedule that cannot be placed is refused with the stage in the message."""
    recorded = stage.workload.operations
    if not len(device_ns) == len(host_ns) == len(recorded):
        raise ValueError(
            f"pipeline stage {stage.stage_index}: {len(recorded)} operations are priced by "
            f"{len(device_ns)} device_ns and {len(host_ns)} host_ns entries; supply one of each "
            "an operation"
        )
    try:
        forward, backward = split_passes(recorded)
        _check_segment_links(forward, 0)
        _check_segment_links(backward, len(forward))
        _check_transfer_waits(stage.schedule)
    except ValueError as error:
        raise ValueError(f"pipeline stage {stage.stage_index}: {error}") from error

    forward_slice = slice(0, len(forward))
    backward_slice = slice(len(forward), len(recorded))
    operations: list[tracing.Operation] = []
    placed_device_ns: list[int] = []
    placed_host_ns: list[int] = []
    event_positions: list[int] = []
    for event in stage.schedule:
        event_positions.append(len(operations))
        if isinstance(event, PassStart):
            segment = backward if event.is_backward else forward
            priced = backward_slice if event.is_backward else forward_slice
            operations += _copy_segment(segment, len(operations))
            placed_device_ns += device_ns[priced]
            placed_host_ns += host_ns[priced]
    return AssembledStage(
        operations=tuple(operations),
        device_ns=tuple(placed_device_ns),
        host_ns=tuple(placed_host_ns),
        schedule=tuple(stage.schedule),
        event_positions=tuple(event_positions),
    )


# (sending stage, receiving stage) -> for each transfer between them in issue order, its message at
# each position of the two blocks
_StageMessages = dict[tuple[int, int], list[list[int]]]
# a process group as the stage's first rank recorded it -> each rank's own translate of it
_GroupTranslates = dict[tuple[int, ...], dict[int, tuple[int, ...]]]
# (operation index, process group) -> the collective call that operation launches there
_CollectiveCalls = dict[tuple[int, tuple[int, ...]], int]

# the lane key of the communicator every transfer of a rank runs on. It is no tuple of ranks: a
# collective over the same ranks runs on another communicator, so on another lane
_PIPELINE_COMMUNICATOR = "pipeline"


def _join_parts(stage_index: int, program: StageProgram, world_size: int) -> AssembledStage:
    """The mini-batch of one rank of stage `stage_index` as one list: `program`'s parts in order,
    launch ids unique over all of them."""
    from ultrasim.frontend import tracing

    operations: list[tracing.Operation] = []
    device_ns: list[int] = []
    host_ns: list[int] = []
    for part in (
        program.gradient_zeroing,
        program.micro_batches,
        program.gradient_sync,
        program.optimizer_step,
    ):
        try:
            tracing.Trace(world_size, list(part.operations))._check_launch_links()
        except ValueError as error:
            raise ValueError(f"pipeline stage {stage_index}: {error}") from error
        operations += _copy_segment(part.operations, len(operations))
        device_ns += part.device_ns
        host_ns += part.host_ns
    zeroing_count = len(program.gradient_zeroing.operations)
    return AssembledStage(
        operations=tuple(operations),
        device_ns=tuple(device_ns),
        host_ns=tuple(host_ns),
        schedule=program.micro_batches.schedule,
        event_positions=tuple(
            zeroing_count + position for position in program.micro_batches.event_positions
        ),
    )


def _add_messages(
    builder: OpGraphBuilder, stages: Sequence[AssembledStage], block_size: int
) -> _StageMessages:
    """The message of every transfer: the k-th send of a position of one block to another stage is
    received by the k-th receive from it at the same position of that stage's block. Two stages
    whose sends and receives differ in count or bytes are refused."""
    sent_bytes: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    received_bytes: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for stage_index, stage in enumerate(stages):
        for event in stage.schedule:
            if not isinstance(event, Transfer):
                continue
            if event.is_send:
                sent_bytes[stage_index, event.peer_stage].append(event.payload_bytes)
            else:
                received_bytes[event.peer_stage, stage_index].append(event.payload_bytes)
    messages: _StageMessages = {}
    for source, destination in dict.fromkeys([*sent_bytes, *received_bytes]):
        sent = sent_bytes[source, destination]
        received = received_bytes[source, destination]
        if len(sent) != len(received):
            raise ValueError(
                f"pipeline stage {source} issues {len(sent)} sends to stage {destination}, which "
                f"issues {len(received)} receives from it: transfer "
                f"{min(len(sent), len(received))} has no counterpart"
            )
        for k, (source_bytes, destination_bytes) in enumerate(zip(sent, received)):
            if source_bytes != destination_bytes:
                raise ValueError(
                    f"transfer {k} from pipeline stage {source} to stage {destination} is sent as "
                    f"{source_bytes} bytes and received as {destination_bytes}"
                )
        messages[source, destination] = [
            [
                builder.add_message(
                    source * block_size + position,
                    destination * block_size + position,
                    payload_bytes,
                )
                for position in range(block_size)
            ]
            for payload_bytes in sent
        ]
    return messages


def _list_spanning_launches(
    stage: AssembledStage, block: tracing.RankBlock
) -> dict[tuple[int, ...], list[int]]:
    """The indices of `stage`'s collective launches over each group that holds a rank outside
    `block`, in issue order."""
    group_to_indices: dict[tuple[int, ...], list[int]] = {}
    for index, operation in enumerate(stage.operations):
        if any(rank not in block.ranks for rank in operation.group_ranks):
            group_to_indices.setdefault(operation.group_ranks, []).append(index)
    return group_to_indices


def _check_spanning_launches(
    stages: Sequence[AssembledStage],
    launches: Sequence[dict[tuple[int, ...], list[int]]],
    stage_index: int,
    stage_group: tuple[int, ...],
    first_group: tuple[int, ...],
) -> None:
    """Refuse a stage whose launches over `stage_group` are not those of stage 0 over
    `first_group`, of which `stage_group` is a translate: one process group's n-th launch is one
    call on all its ranks."""
    stage_launches = [
        stages[stage_index].operations[i] for i in launches[stage_index].get(stage_group, [])
    ]
    first_launches = [stages[0].operations[i] for i in launches[0][first_group]]
    if len(stage_launches) != len(first_launches):
        raise ValueError(
            f"pipeline stage {stage_index} launches {len(stage_launches)} collectives over ranks "
            f"{list(stage_group)}, and stage 0 {len(first_launches)}: a group that spans stages "
            "launches the same collectives on each"
        )
    for n, (operation, first) in enumerate(zip(stage_launches, first_launches)):
        if (operation.collective, operation.bytes) != (first.collective, first.bytes):
            raise ValueError(
                f"launch {n} over ranks {list(stage_group)} is {operation.name} "
                f"({operation.collective.name}) of {operation.bytes} bytes on pipeline stage "
                f"{stage_index} and {first.name} ({first.collective.name}) of {first.bytes} bytes "
                "on stage 0"
            )


def _add_spanning_calls(
    builder: OpGraphBuilder, stages: Sequence[AssembledStage], blocks: Sequence[tracing.RankBlock]
) -> tuple[list[_GroupTranslates], list[_CollectiveCalls]]:
    """The collectives whose group spans stages, each added once: every stage's trace holds its own
    launch of them. Stage 0's recorded group is translated over the world, and another stage's
    must be the translate that holds its own first rank. Returns each stage's groups and calls."""
    from ultrasim.frontend import tracing

    world = tracing.RankBlock(0, sum(block.size for block in blocks))
    launches = [_list_spanning_launches(stage, block) for stage, block in zip(stages, blocks)]
    first_group_to_translates = {group: tracing._translates(group, world) for group in launches[0]}
    stage_groups: list[_GroupTranslates] = []
    for stage_index, (stage, block) in enumerate(zip(stages, blocks)):
        groups = {
            translates[block.first_rank]: translates
            for translates in first_group_to_translates.values()
        }
        for group, indices in launches[stage_index].items():
            if group not in groups:
                raise ValueError(
                    f"pipeline stage {stage_index} launches {stage.operations[indices[0]].name} "
                    f"over ranks {list(group)}, which span stages and are no translate of a group "
                    "stage 0 launches over"
                )
        stage_groups.append(groups)

    stage_calls: list[_CollectiveCalls] = [{} for _ in stages]
    for first_group, translates in first_group_to_translates.items():
        group_calls = [
            {
                group: builder.add_collective(first.collective, first.bytes, group)
                for group in dict.fromkeys(translates.values())
            }
            for first in (stages[0].operations[index] for index in launches[0][first_group])
        ]
        for stage_index, block in enumerate(blocks):
            stage_group = translates[block.first_rank]
            _check_spanning_launches(stages, launches, stage_index, stage_group, first_group)
            for index, group_to_call in zip(launches[stage_index][stage_group], group_calls):
                for group, call in group_to_call.items():
                    stage_calls[stage_index][index, group] = call
    return stage_groups, stage_calls


def _add_transfer(
    lanes: tracing.RankLanes, transfer: Transfer, name: str, message: int, issue_ns: int
) -> int:
    """One rank's send or receive of `message`, issued by the host in `issue_ns`: its position. A
    send holds the pipeline communicator's lane; a receive names the stream and holds no lane."""
    from ultrasim.frontend import tracing

    lanes.add_host_issue(name, issue_ns)
    if transfer.is_send:
        lane = lanes.get_communicator_lane(_PIPELINE_COMMUNICATOR)
        return lanes.builder.add_send(
            lanes.rank, name, lane, message, after=lanes.issue_predecessors
        )
    return lanes.builder.add_receive(
        lanes.rank, name, tracing._STREAM, message, after=lanes.issue_predecessors
    )


def _add_rank_mini_batch(
    lanes: tracing.RankLanes,
    stage: AssembledStage,
    block: tracing.RankBlock,
    groups: _GroupTranslates,
    calls: _CollectiveCalls,
    messages: _StageMessages,
    event_cost: EventHostCost,
) -> None:
    """One rank's mini-batch: `stage`'s operations, and its schedule's transfers, waits and drains
    where the schedule has them. A wait on a send is a wait of the stream; a receive whose work is
    waited on becomes one of the positions the stream follows, since it finishes at its message's
    arrival."""
    from ultrasim.frontend import tracing

    stage_index = block.first_rank // block.size
    block_position = lanes.rank - block.first_rank
    transfer_counts: collections.Counter = collections.Counter()
    event_index_to_position: dict[int, int] = {}
    added_count = 0

    def add_operations_before(end: int) -> None:
        tracing._add_rank_operations(
            lanes,
            stage.operations,
            range(added_count, end),
            groups,
            calls,
            stage.device_ns,
            stage.host_ns,
        )

    for event_index, (event, operation_count) in enumerate(
        zip(stage.schedule, stage.event_positions, strict=True)
    ):
        add_operations_before(operation_count)
        added_count = operation_count
        if isinstance(event, Transfer):
            stage_pair = (stage_index, event.peer_stage)
            name = f"send_{event_index}"
            issue_ns = event_cost.send_ns
            if not event.is_send:
                stage_pair = (event.peer_stage, stage_index)
                name = f"receive_{event_index}"
                issue_ns = event_cost.receive_ns
            message = messages[stage_pair][transfer_counts[stage_pair]][block_position]
            transfer_counts[stage_pair] += 1
            event_index_to_position[event_index] = _add_transfer(
                lanes, event, name, message, issue_ns
            )
        elif isinstance(event, TransferWait):
            position = event_index_to_position[event.transfer_index]
            if stage.schedule[event.transfer_index].is_send:
                lanes.add_launch_wait(f"send_{event.transfer_index}_wait", position)
            else:
                lanes.stream = sorted({*lanes.stream, position})
        elif isinstance(event, Drain):
            lanes.add_host_sync(f"drain_{event_index}", event_cost.drain_ns)
    add_operations_before(len(stage.operations))


def build_op_graph(
    programs: Sequence[StageProgram],
    block_size: int,
    event_cost: EventHostCost,
) -> OpGraphBytes:
    """One mini-batch of the pipeline as one `OpGraph`: `programs[s]` on each of the `block_size`
    ranks of stage s's block. A group inside a block is translated inside the block, and a
    collective whose group spans stages is one call over all its ranks. `event_cost` is the host's
    time for each transfer and drain. Transfers that do not pair across two stages are refused, and
    a stage whose collectives over a group that spans stages are not stage 0's."""
    from ultrasim.engine.lowering.op_graph import OpGraphBuilder
    from ultrasim.frontend import tracing

    world_size = len(programs) * block_size
    stages = [
        _join_parts(stage_index, program, world_size)
        for stage_index, program in enumerate(programs)
    ]
    blocks = [
        tracing.RankBlock(stage_index * block_size, block_size)
        for stage_index in range(len(programs))
    ]
    builder = OpGraphBuilder(world_size)
    messages = _add_messages(builder, stages, block_size)
    stage_groups, stage_calls = _add_spanning_calls(builder, stages, blocks)
    for stage, block, groups, calls in zip(stages, blocks, stage_groups, stage_calls):
        block_groups = {
            operation.group_ranks: tracing._translates(operation.group_ranks, block)
            for operation in stage.operations
            if operation.collective is not None and operation.group_ranks not in groups
        }
        calls |= tracing._add_calls(builder, stage.operations, block_groups, {})
        groups |= block_groups
        for rank in block.ranks:
            _add_rank_mini_batch(
                tracing.RankLanes(builder, rank),
                stage,
                block,
                groups,
                calls,
                messages,
                event_cost,
            )
    return builder.build()
