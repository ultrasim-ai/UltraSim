# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The shared builders that need a framework (torch, pandas), each read by the product entry that
takes its output; on the CPU, in the full environment."""

import pytest
import torch

from tests import builders
from tests.common import op_graph_records, rank_operations
from ultrasim.frontend import tracing


@pytest.mark.parametrize(
    ("group", "collective_count"), [(None, 0), ((0, 1), 2)], ids=["plain", "all_reduce"]
)
def test_toy_layer_model_traces(group, collective_count):
    """Two blocks, each one linear and, with an all-reduce over the ranks (0, 1), one all-reduce
    of its 32 x 64 fp32 output: 8,192 bytes."""
    with torch.device("meta"):
        model = builders.toy_layer_model(64, has_all_reduce=group is not None, group=group)
    with tracing.record(world_size=2, model=model) as workload:
        model(torch.randn(32, 64))
    operation_count = len(workload.operations)
    records = op_graph_records(workload.op_graph([1] * operation_count, [0] * operation_count, {}))

    # one call a block's all-reduce, its ranks (0, 1) one group, launched by both
    collective_sizes = [
        record.collective.bytes for record in records if record.WhichOneof("entry") == "collective"
    ]
    assert collective_sizes == [8192] * collective_count
    for rank in (0, 1):
        launches = [
            operation.collective
            for operation in rank_operations(records, rank)
            if operation.WhichOneof("action") == "collective"
        ]
        assert launches == list(range(collective_count))
    assert {operation.module for operation in workload.operations if operation.module} >= {
        "Sequential.0.linear",
        "Sequential.1.linear",
    }


def test_stage_schedule_follows_1f1b():
    """The middle of three stages on three micro-batches, its events written out by hand: F and B
    a pass, `>` and `<` a send and a receive with the peer stage, w a wait and d a drain."""
    from ultrasim.frontend.training import pipeline

    def format_event(event) -> str:
        if isinstance(event, pipeline.PassStart):
            return "B" if event.is_backward else "F"
        if isinstance(event, pipeline.Transfer):
            return f"{'>' if event.is_send else '<'}{event.peer_stage}"
        return "w" if isinstance(event, pipeline.TransferWait) else "d"

    schedule = builders.build_stage_schedule(1, 3, 3, 4096)

    assert " ".join(format_event(event) for event in schedule) == (
        "<0 w d F >2 w d "
        "<0 w d F >2 <2 w w d B >0 <0 w w d "
        "F >2 <2 w w d B >0 w d "
        "<2 w d B >0 w d"
    )
    waited = [
        event.transfer_index for event in schedule if isinstance(event, pipeline.TransferWait)
    ]
    assert waited == [
        index for index, event in enumerate(schedule) if isinstance(event, pipeline.Transfer)
    ]
