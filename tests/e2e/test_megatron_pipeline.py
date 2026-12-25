# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The stages of a tiny dense Megatron model under pipeline parallelism, traced by real Megatron:
each stage's work on one micro-batch, its order for a whole mini-batch from Megatron's own
schedule, and the two assembled against a direct trace of the whole mini-batch."""

import itertools
import json
import re
from pathlib import Path

import pytest
import torch
from megatron.core.pipeline_parallel import schedules
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator

import ultrasim
from tests.builders import machine_profile_dir, tiny_hf_config, workload_file
from ultrasim.experiment import Experiment
from ultrasim.frontend.training.batch import Batch, equal_rows
from ultrasim.frontend.training.experiment import TrainingFiring
from ultrasim.frontend.training.megatron.engine import (
    MegatronEngine,
    build_megatron_parallelism,
    get_firing_op_calls,
    pretrace,
)
from ultrasim.frontend.training.megatron.model import megatron_provider
from ultrasim.frontend.training.megatron.step import megatron_record
from ultrasim.frontend.training.megatron.trace import (
    PipelinePeer,
    megatron_micro_batch,
    megatron_pipeline_stages,
    record_stage_schedule,
)
from ultrasim.frontend.training.pipeline import (
    Drain,
    PassStart,
    Transfer,
    TransferWait,
    assemble_stage,
)

LAYER_COUNT = 6
MICRO_BATCH_COUNT = 4
ROWS = equal_rows(2, 256)
# 512 tokens of 64 hidden units in bf16
BOUNDARY_BYTES = 512 * 64 * 2
# 1F1B on four micro-batches, F a forward and B a backward pass, by the count of stages after the
# stage: that many forward passes warm it up, and as many backward passes end it
FOLLOWING_STAGES_TO_PASS_ORDER = {0: "FBFBFBFB", 1: "FFBFBFBB", 2: "FFFBFBBB"}
COMPARED_FIELDS = (
    *("name", "op_name", "arguments", "shapes", "features", "flops", "backward"),
    *("collective", "group_ranks", "bytes"),
)


def build_model(directory) -> dict:
    config = tiny_hf_config(directory, "llama", layer_count=LAYER_COUNT) / "config.json"
    return {"config": json.loads(config.read_text(encoding="utf-8")), "overrides": {}}


def build_parallelism(stage_count: int) -> dict:
    """Tensor parallel 2 and data parallel 2 in each stage, so its micro-batch and its gradient sync
    both hold collectives."""
    return build_megatron_parallelism(
        tensor_parallel_size=2,
        pipeline_parallel_size=stage_count,
        expert_parallel_size=1,
        expert_tensor_parallel_size=1,
        world_size=4 * stage_count,
    )


def build_engine(directory, *, train: bool = True) -> MegatronEngine:
    """An engine that only traces, on two stages."""
    return MegatronEngine(
        build_model(directory),
        build_parallelism(2),
        train,
        "kernel_only",
        Path(),
        1,
        0.0,
        "train",
        megatron_record,
    )


@pytest.fixture(scope="module", params=[2, 3], ids=["pp2", "pp3"])
def stage_count(request):
    return request.param


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return build_model(tmp_path_factory.mktemp("model"))


@pytest.fixture(scope="module")
def stages(model, stage_count):
    return megatron_pipeline_stages(
        model, build_parallelism(stage_count), ROWS, megatron_record, MICRO_BATCH_COUNT
    )


def format_pass_order(schedule) -> str:
    return "".join(
        "B" if event.is_backward else "F" for event in schedule if isinstance(event, PassStart)
    )


def select_transfers(stage, *, is_send: bool, peer_stage: int) -> list[Transfer]:
    return [
        event
        for event in stage.schedule
        if isinstance(event, Transfer)
        and event.is_send == is_send
        and event.peer_stage == peer_stage
    ]


def merge_repeats(values) -> list:
    return [value for value, _ in itertools.groupby(values)]


def assert_operations_equal(operations, expected_operations) -> None:
    for name in COMPARED_FIELDS:
        assert [getattr(operation, name) for operation in operations] == [
            getattr(operation, name) for operation in expected_operations
        ], name


def test_assembled_stages_equal_direct_trace(model, stage_count, stages):
    peer = PipelinePeer()
    for stage in stages:
        direct, _ = megatron_micro_batch(
            model,
            build_parallelism(stage_count),
            ROWS,
            True,
            megatron_record,
            None,
            MICRO_BATCH_COUNT,
            stage=stage.stage_index,
            peer=peer,
        )
        assert any(operation.collective for operation in direct.operations)
        unpriced_ns = [0] * len(stage.workload.operations)
        assembled = assemble_stage(stage, unpriced_ns, unpriced_ns).operations

        assert_operations_equal(assembled, direct.operations)
        # recorded after the order run, which leaves them as they are
        for name in ("gradient_sync", "optimizer_step", "gradient_zeroing"):
            assert_operations_equal(
                stage.workload.scopes[name].operations, direct.scopes[name].operations
            )
        # two forward passes in a row are one run of forward operations
        assert merge_repeats(
            "B" if operation.backward else "F" for operation in direct.operations
        ) == merge_repeats(format_pass_order(stage.schedule))


def test_stage_layers_sum_to_model(stage_count, stages):
    assert [stage.stage_index for stage in stages] == list(range(stage_count))
    for stage in stages:
        layers = {
            match.group(1)
            for operation in stage.workload.operations
            if (match := re.search(r"decoder\.layers\.(\d+)", operation.module))
        }
        assert len(layers) == LAYER_COUNT // stage_count

    # one tensor-parallel rank's: half of each matrix, and the norms whole
    embedding = 1024 * 64 // 2
    # query 64 x 64, key and value 64 x 32 each, projection 64 x 64; the gated MLP's three 64 x 256
    # matrices; two norms
    layer = (64 * (64 + 2 * 32) + 64 * 64 + 3 * 64 * 256) // 2 + 2 * 64
    # the embedding, the layers, the last norm and the output layer
    model_elements = embedding + LAYER_COUNT * layer + 64 + embedding
    assert sum(stage.parameters["dense"] for stage in stages) == model_elements


def test_stage_schedules_follow_1f1b(stage_count, stages):
    for stage in stages:
        following_stages = stage_count - 1 - stage.stage_index
        order = format_pass_order(stage.schedule)
        assert order == FOLLOWING_STAGES_TO_PASS_ORDER[following_stages]


def test_stage_transfers_pair_across_boundary(stage_count, stages):
    transfers = [
        event for stage in stages for event in stage.schedule if isinstance(event, Transfer)
    ]
    sends = [transfer for transfer in transfers if transfer.is_send]
    assert len(sends) == 2 * (stage_count - 1) * MICRO_BATCH_COUNT
    assert len(transfers) == 2 * len(sends)

    boundary = [BOUNDARY_BYTES] * MICRO_BATCH_COUNT
    for lower, upper in itertools.pairwise(stages):
        for sender, receiver in ((lower, upper), (upper, lower)):
            sent = select_transfers(sender, is_send=True, peer_stage=receiver.stage_index)
            received = select_transfers(receiver, is_send=False, peer_stage=sender.stage_index)
            assert [transfer.payload_bytes for transfer in sent] == boundary
            assert [transfer.payload_bytes for transfer in received] == boundary


def test_stage_schedule_waits_each_transfer(stages):
    for stage in stages:
        waited = [event.transfer for event in stage.schedule if isinstance(event, TransferWait)]
        assert waited == [
            index for index, event in enumerate(stage.schedule) if isinstance(event, Transfer)
        ]
        # Megatron drains the device once it has waited a call's transfers, before it goes on
        for event, following in itertools.pairwise(stage.schedule):
            if isinstance(event, TransferWait):
                assert isinstance(following, (TransferWait, Drain))
            assert isinstance(event, TransferWait) or not isinstance(following, Drain)


def trace_with_order_run(model, order_run) -> None:
    """Stage 0 of two traced, with `order_run(forward, provider)` called where its order run is
    made: after its recorded micro-batch, in the same trace."""

    def record(stack, forward, provider, *arguments):
        megatron_record(stack, forward, provider, *arguments)
        order_run(forward, provider)

    megatron_micro_batch(model, build_parallelism(2), ROWS, True, record)


@pytest.mark.parametrize("micro_batch_count", [MICRO_BATCH_COUNT, None], ids=["ends", "raises"])
def test_order_run_restores_megatron(model, micro_batch_count):
    held = []

    def read_patched(provider) -> tuple:
        return (
            schedules.forward_step,
            schedules.backward_step,
            P2PCommunicator._communicate,
            torch.distributed.batch_isend_irecv,
            torch.cuda.synchronize,
            provider.variable_seq_lengths,
        )

    def order_run(forward, provider):
        held.append(read_patched(provider))
        try:
            record_stage_schedule(forward, provider, ROWS, (512, 1, 64), micro_batch_count)
        except TypeError:
            # Megatron's schedule cannot count to None
            assert micro_batch_count is None
        else:
            assert micro_batch_count is not None
        held.append(read_patched(provider))

    trace_with_order_run(model, order_run)

    before, after = held
    assert before == after
    assert before[-1] is True


def test_order_run_rejects_gradient_finalize(model, monkeypatch):
    provider = megatron_provider(model, build_parallelism(2))
    monkeypatch.setattr(provider, "finalize_model_grads_func", lambda *_, **__: None)

    def order_run(forward, provider):
        with pytest.raises(ValueError, match="finalize_model_grads_func"):
            record_stage_schedule(forward, provider, ROWS, (512, 1, 64), MICRO_BATCH_COUNT)

    trace_with_order_run(model, order_run)


def test_pipeline_trace_caches_per_count(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRASIM_CACHE_DIR", str(tmp_path / "cache"))
    pretrace([(build_engine(tmp_path), ROWS, 4)])
    pretraced = list((tmp_path / "cache" / "traces").iterdir())
    assert len(pretraced) == 1

    engine = build_engine(tmp_path)
    four = engine.trace(ROWS, 4)
    assert list((tmp_path / "cache" / "traces").iterdir()) == pretraced
    two = engine.trace(ROWS, 2)

    assert [format_pass_order(stage.schedule) for stage in four.stages] == ["FFBFBFBB", "FBFBFBFB"]
    assert [format_pass_order(stage.schedule) for stage in two.stages] == ["FFBB", "FBFB"]


def test_pipeline_trace_rejects_undeclared_count(tmp_path):
    with pytest.raises(ValueError, match="micro_batch_count"):
        build_engine(tmp_path).trace(ROWS)


def test_pipeline_trace_rejects_forward_only(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRASIM_CACHE_DIR", str(tmp_path / "cache"))
    with pytest.raises(NotImplementedError, match="pipeline_model_parallel_size 2"):
        build_engine(tmp_path, train=False).trace(ROWS, MICRO_BATCH_COUNT)


def test_pipeline_experiment_reports_stages(tmp_path):
    """Two stages of one rank each, one step of four one-sequence micro-batches."""
    experiment = Experiment.from_dict(
        {
            "model": str(tiny_hf_config(tmp_path, "llama")),
            "hardware": {
                "gpu": "H20",
                "gpus": 2,
                "machine_profile": str(
                    machine_profile_dir(tmp_path, gpu_count=2, leaf_switch=True)
                ),
            },
            "training": {
                "engine": "megatron",
                "options": {
                    "tensor_model_parallel_size": 1,
                    "pipeline_model_parallel_size": 2,
                    "global_batch_size": MICRO_BATCH_COUNT,
                    "micro_batch_size": 1,
                },
                "gpus": [0, 1],
            },
            "workload": {
                "file": str(
                    workload_file(
                        tmp_path, [{"sequences": [{"prompt_length": 64}] * MICRO_BATCH_COUNT}]
                    )
                )
            },
        }
    )

    ultrasim.simulate(experiment, out=tmp_path / "out")

    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["train_step_s"] > 0
    breakdown = (tmp_path / "out" / "breakdown.md").read_text(encoding="utf-8")
    stage_section = breakdown.split("## Pipeline stages")[1].split("## Operators")[0]
    stage_rows = re.findall(r"^\| (\d+) \|(.*)\|$", stage_section, flags=re.MULTILINE)
    assert [stage for stage, _ in stage_rows] == ["0", "1"]
    for _, cells in stage_rows:
        assert all(float(cell) >= 0 for cell in cells.split("|"))


def test_calibration_calls_reject_pipeline(tmp_path):
    firing = TrainingFiring(Batch(ROWS, (MICRO_BATCH_COUNT,), 2), None)
    with pytest.raises(NotImplementedError, match="pipeline_model_parallel_size 2"):
        get_firing_op_calls([(build_engine(tmp_path), firing)])
