# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim.trace`: a custom torch model's step as a `with` block and as a decorated step."""

import json

import numpy as np
import torch
import torch.distributed as dist

import ultrasim
from tests.builders import (
    fake_calibration,
    machine_profile_dir,
    toy_layer_model,
    write_profiling_run,
)
from tests.common import op_graph_records, rank_operations
from tests.fakes import fake_data_dir, fake_modules
from ultrasim.engine import Traces
from ultrasim.frontend import tracing
from ultrasim.frontend.compute_modeling.pricing import ProfiledOpCall
from ultrasim.machine_profile import MachineProfile


def test_trace_forms_give_equal_workloads(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=2))
    with torch.device("meta"):
        model = toy_layer_model(64, has_all_reduce=True)

    def step():
        model(torch.randn(32, 64))

    with ultrasim.trace(machine=machine, world_size=2, model=model) as block:
        step()
    decorated = ultrasim.trace(machine=machine, world_size=2, model=model)(step)()
    assert isinstance(decorated, Traces)
    assert np.array_equal(block.workload.stream, decorated.workload.stream)


def test_trace_holds_the_memory_of_the_traced_rank(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=1))
    with torch.device("meta"):
        model = torch.nn.Linear(1024, 1024, bias=False)

    with ultrasim.trace(machine=machine, world_size=1, model=model) as traces:
        model(torch.randn(2048, 1024))

    assert traces.memory["holder_to_peak_bytes"] == {
        "parameters": 4 * 1024 * 1024,
        # the input and the output
        "activations": 2 * 4 * 2048 * 1024,
    }
    assert traces.memory["peak_memory_bytes"] == 20 * 2**20
    gpu_memory_bytes = machine.gpu_memory_bytes
    assert traces.memory["memory_headroom_bytes"] == gpu_memory_bytes - 2**30 - 20 * 2**20
    assert traces.memory["memory_fit"] == "ok"


def test_peak_counts_what_a_kernel_takes_inside_itself(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    data_directory = fake_data_dir(monkeypatch, tmp_path)
    fake_calibration(data_directory)
    mib = 2**20
    calibration = data_directory / "calibrations" / "h20-node"
    key = (
        '["mm.default",[["tensor","float32",[2048,1024],[1024,1]],'
        '["tensor","float32",[1024,1024],[1,1024]]],[]]'
    )
    product = ProfiledOpCall(
        key, 0, 0, 2 * 2048 * 2**20, 20 * mib, {"kernel_only": (0.1, 1)}, scratch_bytes=3 * mib
    )
    write_profiling_run(calibration, "h20", "20260102T000000Z-scratch", {"aten.mm": [product]})
    units = {"trainer_non_torch_bytes": 2**30, "workspace_bytes": 9 * mib}
    (calibration / "non_torch_units.json").write_text(json.dumps(units), encoding="utf-8")
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=1), [calibration])
    with torch.device("meta"):
        model = torch.nn.Linear(1024, 1024, bias=False)

    with ultrasim.trace(machine=machine, world_size=1, model=model) as traces:
        model(torch.randn(2048, 1024))

    assert traces.memory["holder_to_peak_bytes"] == {
        "parameters": 4 * mib,
        "activations": 16 * mib,
        "kernel_scratch": 3 * mib,
        "other": 9 * mib,
    }
    assert traces.memory["peak_memory_bytes"] == 32 * mib


def test_step_that_runs_again_frees_the_input_and_its_gradient(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=1))
    with torch.device("meta"):
        model = torch.nn.Linear(1024, 1024, bias=False)

    def trace_steps(step_count):
        with ultrasim.trace(machine=machine, world_size=1, model=model) as traces:
            for _ in range(step_count):
                model(torch.randn(2048, 1024, requires_grad=True)).sum().backward()
        return traces.memory["peak_memory_bytes"]

    assert trace_steps(4) == trace_steps(2)


def run_step_with_block_code(model):
    """A step whose activation and all-reduce are the block's own code, outside any module."""
    activations = torch.nn.functional.silu(model(torch.randn(32, 64)))
    dist.all_reduce(activations)


def read_device_operation_names(traces) -> list[str]:
    return [
        operation.name
        for operation in rank_operations(op_graph_records(traces.workload), 0)
        if not operation.name.endswith(":host")
    ]


def test_trace_records_block_code_outside_modules(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=2))
    with torch.device("meta"):
        model = torch.nn.Linear(64, 64, bias=False)

    with ultrasim.trace(machine=machine, world_size=2, model=model) as traces:
        run_step_with_block_code(model)

    assert read_device_operation_names(traces) == [
        "0_randn.default",
        "1_mm.default",
        "2_silu.default",
        "3_allreduce_",
        "4_allreduce__wait",
    ]


def test_tracing_leaves_adapter_block_code_unrecorded(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=2))
    with torch.device("meta"):
        model = torch.nn.Linear(64, 64, bias=False)

    # an adapter's block also holds its framework's setup, so only a module's operations count
    with tracing.Tracing(machine, 2, 0, model, "cpu") as traces:
        run_step_with_block_code(model)

    assert read_device_operation_names(traces) == ["0_mm.default"]
