# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim.Pricer`: a pricer passed to `ultrasim.trace` gives each priced operation its time on
the device and changes nothing else, and with none passed the built-in GPU pricing gives it."""

import json
import math

import pytest
import torch
import torch.distributed as dist

import ultrasim
from tests.builders import fake_calibration, machine_profile_dir
from tests.common import op_graph_records, rank_operations
from tests.fakes import fake_data_dir, fake_modules
from ultrasim.frontend import tracing
from ultrasim.frontend.operator_cost import (
    GpuPricer,
    build_operation_op_calls,
    cost,
    price_operations,
)
from ultrasim.frontend.tracing import Operation, TensorMetadata
from ultrasim.machine_profile import MachineProfile

HOST_SUFFIX = ":host"


class LabelledOpCalls:
    """A GPU pricing that reads each op call's ms and label by its op directory, in the eager mode
    alone."""

    def price(self, op_call, mode):
        assert mode == "kernel_only"
        return {
            "aten.mm": (0.25, 1, "measured"),
            "aten.silu": (0.0000026, 1, "fallback_efficiency"),
        }[op_call.op_directory]


class CallablePricer:
    """A pricer that returns `calculate_ms` of each operation and keeps the operations."""

    def __init__(self, calculate_ms):
        self.calculate_ms = calculate_ms
        self.operations = []

    def price(self, operation):
        self.operations.append(operation)
        return self.calculate_ms(operation)


class ReducedLinear(torch.nn.Module):
    """Records `addmm.default`, `max.dim`, `clone.default` of a contiguous tensor, an all-reduce
    and its wait."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 32)

    def forward(self, activations):
        highest = torch.max(self.linear(activations), dim=1).values.clone()
        dist.all_reduce(highest)
        return highest


def scale_rows(activations):
    return activations * 2


class ScaledRows(torch.nn.Module):
    def forward(self, activations):
        return scale_rows(activations)


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A two-GPU H20 machine on a fake default calibration that holds a run of the H20."""
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    return MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=2))


@pytest.fixture
def uncalibrated_machine(machine):
    """`machine` with GPUs that no calibration run holds."""
    path = machine.path / "machine.json"
    declared = json.loads(path.read_text(encoding="utf-8"))
    for node in declared["machine"]["topology"]["nodes"]:
        if node["type"] == "gpu":
            node["gpu_type"] = "B200"
    path.write_text(json.dumps(declared), encoding="utf-8")
    return MachineProfile.from_path(machine.path)


def trace_reduced_linear(machine, pricer=None):
    with torch.device("meta"):
        model = ReducedLinear()
    with ultrasim.trace(machine=machine, world_size=2, model=model, pricer=pricer) as traces:
        model(torch.randn(16, 64))
    return traces


def read_compute_ns(traces) -> dict[str, int]:
    """Rank 0's compute operations, a host operation's name ending in `HOST_SUFFIX`, to their ns."""
    return {
        operation.name: operation.compute.duration_ns
        for operation in rank_operations(op_graph_records(traces.workload), 0)
        if operation.WhichOneof("action") == "compute"
    }


def read_device_ns(traces) -> dict[str, int]:
    name_to_ns = read_compute_ns(traces)
    return {name: ns for name, ns in name_to_ns.items() if not name.endswith(HOST_SUFFIX)}


def read_host_ns(traces) -> dict[str, int]:
    name_to_ns = read_compute_ns(traces)
    return {name: ns for name, ns in name_to_ns.items() if name.endswith(HOST_SUFFIX)}


def test_gpu_pricer_matches_cost():
    matrix = TensorMetadata((64, 64), torch.bfloat16, None, (64, 1))
    operations = [
        Operation("mm.default", arguments=((matrix, matrix), {})),
        Operation("clone.default", arguments=((matrix,), {}), features=(("contiguous", 1),)),
        Operation("silu.default", arguments=((matrix,), {})),
        Operation("mm.default", arguments=((matrix, matrix), {})),
    ]
    gpu_pricer = GpuPricer(LabelledOpCalls())

    device_ns, total_ms = price_operations(
        operations, build_operation_op_calls(operations), gpu_pricer
    )
    charged = cost(operations, LabelledOpCalls(), None, "kernel_only")

    assert device_ns == list(charged.device_ns) == [250_000, 0, 3, 250_000]
    assert gpu_pricer.label_to_ms == charged.label_to_ms
    assert charged.label_to_ms == {"measured": 0.5, "fallback_efficiency": 0.0000026}
    assert total_ms == pytest.approx(0.5000026, rel=1e-12)


def test_pricer_sets_device_time(machine):
    traces = trace_reduced_linear(machine, CallablePricer(lambda operation: 2.5))

    assert read_device_ns(traces) == {
        "0_randn.default": 2_500_000,
        "1_addmm.default": 2_500_000,
        "2_max.dim": 2_500_000,
        "3_clone.default": 0,
    }
    assert traces.pricing["label_to_time_fraction"] == {"custom": 1.0}


def test_pricer_receives_each_priced_operation(machine):
    pricer = CallablePricer(lambda operation: 1.0)

    trace_reduced_linear(machine, pricer)

    # the block's own input, then the model's; neither the contiguous copy nor the all-reduce and
    # its wait
    assert [operation.name for operation in pricer.operations] == [
        "randn.default",
        "addmm.default",
        "max.dim",
    ]


def test_pricer_reads_output_shapes(machine):
    elements_per_ms = 1_000
    pricer = CallablePricer(
        lambda operation: math.prod(operation.output_shapes[0]) / elements_per_ms
    )

    device_ns = read_device_ns(trace_reduced_linear(machine, pricer))

    # 16 x 32 elements, then 16
    assert device_ns["1_addmm.default"] == 512_000
    assert device_ns["2_max.dim"] == 16_000


def test_pricer_receives_documented_fields(machine):
    pricer = CallablePricer(lambda operation: 1.0)

    trace_reduced_linear(machine, pricer)

    product = pricer.operations[1]
    positional, keywords = product.arguments
    assert product.name == "addmm.default"
    assert product.op_name == ""
    assert [(tensor.dtype, tensor.shape, tensor.stride) for tensor in positional] == [
        (torch.float32, (32,), (1,)),
        (torch.float32, (16, 64), (64, 1)),
        # the weight, (32, 64), transposed
        (torch.float32, (64, 32), (1, 64)),
    ]
    assert keywords == {}
    assert product.output_shapes == ((16, 32),)
    # a multiply and an add for each of 16 x 64 x 32
    assert product.flops == 65_536
    # 4 bytes for each of 32 + 1024 + 2048 read and 512 written
    assert product.bytes == 14_464
    assert product.backward is False
    assert product.module == "ReducedLinear.linear"


def test_pricer_keeps_host_and_memory(machine):
    priced = trace_reduced_linear(machine, CallablePricer(lambda operation: 2.5))
    default = trace_reduced_linear(machine)

    host_ns = read_host_ns(priced)
    assert host_ns == read_host_ns(default)
    # the one launch row of the fake calibration, and its all-reduce row
    assert host_ns == {
        "0_randn.default:host": 1_000,
        "1_addmm.default:host": 1_000,
        "2_max.dim:host": 1_000,
        "3_clone.default:host": 1_000,
        "4_allreduce_:host": 5_000,
    }
    assert priced.memory == default.memory
    assert priced.memory_section == default.memory_section
    assert priced.pricing["calibrated"] == default.pricing["calibrated"]
    # the GPU pricing estimates the three priced op calls; a caller's pricer leaves it unasked
    assert default.pricing["unmeasured_points"] - priced.pricing["unmeasured_points"] == 3
    assert default.pricing["label_to_time_fraction"] == {"fallback_efficiency": 1.0}


def test_pricer_returns_zero(machine):
    traces = trace_reduced_linear(machine, CallablePricer(lambda operation: 0))

    assert set(read_device_ns(traces).values()) == {0}
    assert traces.pricing["label_to_time_fraction"] == {}


@pytest.mark.parametrize(
    "returned, text",
    [
        # rounds to 0 ns
        (-1e-9, "-1e-09"),
        (math.nan, "nan"),
        (math.inf, "inf"),
        ("1.0", "'1.0'"),
        (None, "None"),
        # no float holds it
        (10**400, "1" + "0" * 400),
        # 1e309 ns, a float product that is infinite
        (1e303, "1e+303"),
        # 1e20 ns, above the uint64 the `OpGraph` holds
        (1e14, "100000000000000.0"),
    ],
    ids=[
        "negative",
        "nan",
        "infinity",
        "string",
        "none",
        "beyond_float",
        "infinite_ns",
        "beyond_uint64",
    ],
)
def test_trace_rejects_wrong_time(machine, returned, text):
    pricer = CallablePricer(lambda operation: returned if operation.name == "max.dim" else 1.0)
    with torch.device("meta"):
        model = ReducedLinear()

    with pytest.raises(ValueError) as refusal:
        with ultrasim.trace(machine=machine, world_size=2, model=model, pricer=pricer) as traces:
            model(torch.randn(16, 64))

    assert f"returned {text} for operation 2 (max.dim)" in str(refusal.value)
    assert traces.raised
    assert traces.workload is None


def test_trace_warns_by_time_source(machine, uncalibrated_machine, capsys):
    pricer = CallablePricer(lambda operation: 1.0)

    ultrasim.trace(machine=uncalibrated_machine, world_size=1)
    default_warning = capsys.readouterr().out
    ultrasim.trace(machine=uncalibrated_machine, world_size=1, pricer=pricer)
    pricer_warning = capsys.readouterr().out

    assert default_warning.startswith("WARNING this simulation is uncalibrated: ")
    assert "every op call time is a datasheet estimate" in default_warning
    assert pricer_warning == (
        "WARNING this simulation is uncalibrated: no calibration holds a run of its GPU. Its "
        "operation times come from the pricer passed to ultrasim.trace; the scratch bytes of its "
        "GPU kernels are unmeasured and count 0\n"
    )


def test_trace_calibrated_prints_nothing(machine, capsys):
    ultrasim.trace(machine=machine, world_size=1)
    ultrasim.trace(machine=machine, world_size=1, pricer=CallablePricer(lambda operation: 1.0))

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("has_pricer", [True, False])
def test_trace_rejects_compiled_region(machine, has_pricer):
    pricer = CallablePricer(lambda operation: 1.0)
    model = ScaledRows()

    with pytest.raises(NotImplementedError) as refusal:
        with ultrasim.trace(
            machine=machine, world_size=1, model=model, pricer=pricer if has_pricer else None
        ):
            with tracing.compiled_regions((f"{__name__}.scale_rows",)):
                model(torch.randn(16, 64))

    assert "operation 1 (mul.Tensor)" in str(refusal.value)
    assert "compiled region scale_rows" in str(refusal.value)
    assert pricer.operations == []
