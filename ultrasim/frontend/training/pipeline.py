# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""One pipeline stage of a training mini-batch: its work, traced once on one micro-batch, and its
stage schedule, the order in which the framework runs the mini-batch's passes and transfers.
`assemble_stage` joins the two into the operations one rank of the stage runs.

A micro-batch is taken to do the same work wherever it is in the mini-batch. The module imports no
framework: an adapter records the work and the schedule."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
    """The stage waits on an earlier transfer; `transfer` is that `Transfer`'s index among all the
    events of the schedule."""

    transfer: int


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
            0 <= event.transfer < index and isinstance(schedule[event.transfer], Transfer)
        ):
            raise ValueError(
                f"event {index} waits event {event.transfer}, which is no earlier transfer of "
                "the stage schedule"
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
