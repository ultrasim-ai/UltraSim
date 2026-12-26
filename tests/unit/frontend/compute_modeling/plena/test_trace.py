# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import torch

import ultrasim
from tests.builders import fake_calibration, machine_profile_dir
from tests.common import op_graph_records, rank_operations
from tests.fakes import fake_data_dir, fake_modules
from ultrasim.frontend.compute_modeling.plena import PlenaPricer
from ultrasim.machine_profile import MachineProfile
from ultrasim.paths import data_dir


def test_trace_records_plena_time(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    data_directory = fake_data_dir(monkeypatch, tmp_path)
    fake_calibration(data_directory)
    (data_directory / "plena").symlink_to(data_dir() / "plena")
    pricer = PlenaPricer()
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=1))
    with torch.device("meta"):
        model = torch.nn.Linear(2048, 8192, bias=False)

    with ultrasim.trace(machine=machine, world_size=1, model=model, pricer=pricer) as traces:
        model(torch.randn(1024, 2048))

    (product,) = [
        operation
        for operation in rank_operations(op_graph_records(traces.workload), 0)
        if operation.name.endswith("_mm.default")
    ]
    # 8 x 1 x 64 blocks x 128 cycles, at 1 ns per cycle
    assert product.compute.duration_ns == 65_536
