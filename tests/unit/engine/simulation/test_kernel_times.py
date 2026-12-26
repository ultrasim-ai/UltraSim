# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The kernel's times on small workloads: a compute operation's and a receive's start, a
collective's and a send's time against the fluid `FlowEngine`, a send's hold of its lane, and a
message's packets. A launch that seals a failure or leaves an operation or a flow unsettled
raises, so every passing launch had `failure == 0`."""

import pytest

from tests import builders
from tests.common import assert_matches_flow, kernel_result
from ultrasim.engine.flow.engine import FlowEngine
from ultrasim.engine.lowering import CollectiveKind, OpGraphBuilder
from ultrasim.engine.lowering.program import SimProgram


@pytest.mark.parametrize(
    ("workload", "compute_times", "finish_ns"),
    [
        pytest.param(
            builders.compute_chain([5_000, 7_000]),
            {0: (0, 5_000), 1: (5_000, 12_000)},
            12_000,
            id="compute chain",
        ),
        # Issue i ends at issue i-1's end plus host_ns[i]: k0 at 30, k1 at its issue 80 (k0 ended
        # at 40), k2 at its issue 100; the sync at k2's end 1,100 + 5, k4's issue 1,112.
        pytest.param(
            builders.issue_chain([30, 50, 20, 5, 7]),
            {1: (30, 40), 3: (80, 90), 5: (100, 1_100), 8: (1_112, 1_113)},
            1_113,
            id="issue chain",
        ),
    ],
)
def test_kernel_start_follows_issue_and_predecessor(workload, compute_times, finish_ns):
    timeline = kernel_result(SimProgram.compile(workload, builders.mesh_config(2)))

    for rank in (0, 1):
        assert {
            position: timeline.compute_times[rank, position] for position in compute_times
        } == compute_times
    assert timeline.rank_finish_ns == (finish_ns, finish_ns)
    assert timeline.program_finish_ns == finish_ns


# vLLM's one-stage custom all-reduce is the direct realization: below 512 KiB on four GPUs.
@pytest.mark.parametrize(
    ("kind", "payload_bytes", "uses_vllm_all_reduce"),
    [
        pytest.param(CollectiveKind.ALL_REDUCE, 1 << 20, False, id="ring all-reduce"),
        pytest.param(CollectiveKind.ALL_REDUCE, 1 << 18, True, id="direct all-reduce"),
        pytest.param(CollectiveKind.ALL_GATHER, 1 << 20, False, id="all-gather"),
        pytest.param(CollectiveKind.BROADCAST, 1 << 20, False, id="broadcast"),
    ],
)
def test_kernel_collectives_match_flow(kind, payload_bytes, uses_vllm_all_reduce):
    workload = builders.collective(
        kind, 4, payload_bytes, uses_vllm_all_reduce=uses_vllm_all_reduce
    )

    kernel, flow = assert_matches_flow(SimProgram.compile(workload, builders.mesh_config(4)), 0.05)

    assert set(kernel.collective_times) == set(flow.collective_times)


def test_kernel_send_matches_flow():
    program = SimProgram.compile(builders.send_pair(1 << 20, 1_000), builders.mesh_config(2))

    kernel_fct_ns = kernel_result(program).flow_fct_ns[0]
    flow_fct_ns = FlowEngine().simulate(program).flow_fct_ns[0]

    # Within 5 % either way, so never below the fluid time less 5 %.
    assert kernel_fct_ns == pytest.approx(flow_fct_ns, rel=0.05)


def test_kernel_send_holds_lane_until_sent():
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, 1 << 20)
    builder.add_send(0, "send", builders.gpu_lane(1), message, launch_latency_ns=1_000)
    builder.add_compute(0, "after_send", builders.gpu_lane(1), 100)
    builder.add_receive(1, "receive", builders.gpu_lane(0), message)

    timeline = kernel_result(SimProgram.compile(builder.build(), builders.mesh_config(2)))

    # 1 MiB at 100 Gb/s leaves the NIC 83,886 ns or more after its 1 us launch latency, and
    # reaches rank 1 a 1 us wire after it has left
    start_ns, finish_ns = timeline.compute_times[0, 1]
    assert 1_000 + 83_886 < start_ns <= timeline.compute_times[1, 0][1] - 1_000
    assert finish_ns == start_ns + 100


@pytest.mark.parametrize(
    ("compute_ns", "min_wait_ns", "max_wait_ns"),
    [
        # 1 MiB at 100 Gb/s arrives 83,886 ns or more after 0, and before 1 ms
        pytest.param(5_000, 83_886 - 5_000, 1_000_000 - 5_000, id="message arrives later"),
        pytest.param(1_000_000, 0, 0, id="message arrived earlier"),
    ],
)
def test_kernel_receive_starts_after_predecessor(compute_ns, min_wait_ns, max_wait_ns):
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, 1 << 20)
    builder.add_send(0, "send", builders.gpu_lane(1), message, launch_latency_ns=1_000)
    compute = builder.add_compute(1, "compute", builders.GPU_STREAM, compute_ns)
    receive = builder.add_receive(1, "receive", builders.GPU_STREAM, message, after=[compute])

    timeline = kernel_result(SimProgram.compile(builder.build(), builders.mesh_config(2)))

    start_ns, finish_ns = timeline.compute_times[1, receive]
    assert start_ns == compute_ns
    assert min_wait_ns <= finish_ns - start_ns <= max_wait_ns


@pytest.mark.parametrize(
    ("payload_mtu_bytes", "packet_count"),
    [
        pytest.param(1_000, 3, id="2,500 B at 1,000 B"),
        pytest.param(4_096, 1, id="2,500 B at 4,096 B"),
    ],
)
def test_kernel_packets_follow_mtu(payload_mtu_bytes, packet_count):
    program = SimProgram.compile(
        builders.send_pair(2_500, 1_000),
        builders.mesh_config(2, payload_mtu_bytes=payload_mtu_bytes),
    )

    assert kernel_result(program, mode="debug").packet_rtt_ns.size == packet_count
