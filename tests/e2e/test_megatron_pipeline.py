# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The stages of a tiny dense Megatron model under pipeline parallelism, traced by real Megatron:
each stage's work on one micro-batch, its order for a whole mini-batch from Megatron's own
schedule, and the two assembled against a direct trace of the whole mini-batch. Then whole
experiments at each combination of pipeline, tensor and data parallelism: the program each one
launches, read against counts worked out by hand, and what an experiment is refused for."""

import collections
import itertools
import json
import re
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
from megatron.core.pipeline_parallel import schedules
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator

import ultrasim
from tests.builders import machine_profile_dir, tiny_hf_config, workload_file
from tests.common import collective_groups, op_graph_records, rank_operations
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.engine.simulation.launch_scheduler import start_launch_scheduler
from ultrasim.experiment import Experiment
from ultrasim.frontend.api import kernel_config, run_resolved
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
        waited = [
            event.transfer_index for event in stage.schedule if isinstance(event, TransferWait)
        ]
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


class PipelineShape(NamedTuple):
    """The parallel sizes of an experiment, the micro-batches of its one mini-batch, and
    whether each tensor-parallel rank holds its own part of the sequence between the layers."""

    stage_count: int
    tensor_parallel_size: int
    data_parallel_size: int
    micro_batch_count: int
    is_sequence_parallel: bool = False

    @property
    def world_size(self) -> int:
        return self.stage_count * self.tensor_parallel_size * self.data_parallel_size

    @property
    def server_count(self) -> int:
        """Servers of at most eight GPUs, the most whose concurrent host copies are measured."""
        return -(-self.world_size // 8)

    def get_rank(self, tensor_rank: int, replica: int, stage: int) -> int:
        """Megatron's rank order `tp-cp-ep-dp-pp`: tensor parallel innermost, the pipeline
        outermost."""
        return tensor_rank + self.tensor_parallel_size * (replica + self.data_parallel_size * stage)

    def get_stage(self, rank: int) -> int:
        return rank // (self.tensor_parallel_size * self.data_parallel_size)

    def list_tensor_groups(self, stage: int) -> list[tuple[int, ...]]:
        """The tensor-parallel group of each replica of `stage`."""
        return [
            tuple(self.get_rank(t, replica, stage) for t in range(self.tensor_parallel_size))
            for replica in range(self.data_parallel_size)
        ]

    def list_data_groups(self, stage: int) -> list[tuple[int, ...]]:
        """The data-parallel group of each tensor-parallel rank of `stage`."""
        return [
            tuple(self.get_rank(t, replica, stage) for replica in range(self.data_parallel_size))
            for t in range(self.tensor_parallel_size)
        ]


EXPERIMENT_LAYER_COUNT = 4
# the hidden state of a micro-batch: two 64-token sequences, 64 hidden units, bf16
EXPERIMENT_HIDDEN_BYTES = 64 * 2 * 64 * 2
# tensor parallel size -> one rank's elements of the embedding (and of the output layer, its equal)
# and of a layer: the split matrices, 8,192 + 4,096 + 49,152 whole, and two norms of 64
TENSOR_PARALLEL_TO_ELEMENTS = {1: (65_536, 61_440 + 128), 2: (32_768, 30_720 + 128)}
FINAL_NORM_ELEMENTS = 64


def build_experiment(
    directory,
    shape: PipelineShape,
    *,
    family: str = "llama",
    layer_count: int = EXPERIMENT_LAYER_COUNT,
    model_fields: dict | None = None,
    **options,
) -> Experiment:
    """One step of a tiny `family` model of `layer_count` layers at `shape`, with `model_fields`
    written over its config and `options` added; its inputs are written in `directory`."""
    model = tiny_hf_config(directory, family, layer_count=layer_count)
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    (model / "config.json").write_text(
        json.dumps({**config, **(model_fields or {})}), encoding="utf-8"
    )
    sequence_count = 2 * shape.micro_batch_count * shape.data_parallel_size
    sequences = [{"prompt_length": 64}] * sequence_count
    return Experiment.from_dict(
        {
            "model": str(model),
            "hardware": {
                "gpu": "H20",
                "gpus": shape.world_size,
                "machine_profile": str(
                    machine_profile_dir(
                        directory,
                        gpu_count=shape.world_size,
                        server_count=shape.server_count,
                        leaf_switch=True,
                    )
                ),
            },
            "training": {
                "engine": "megatron",
                "options": {
                    "tensor_model_parallel_size": shape.tensor_parallel_size,
                    "pipeline_model_parallel_size": shape.stage_count,
                    "global_batch_size": sequence_count,
                    "micro_batch_size": 2,
                    "sequence_parallel": shape.is_sequence_parallel,
                    **options,
                },
                "gpus": list(range(shape.world_size)),
            },
            "workload": {"file": str(workload_file(directory, [{"sequences": sequences}]))},
        }
    )


class KeepingLauncher:
    """A launcher that keeps each workload it hands to `launcher`."""

    def __init__(self, launcher):
        self.launcher = launcher
        self.workloads = []

    def submit(self, workload, config, figures: dict, trace_s: float = 0.0):
        self.workloads.append(workload)
        return self.launcher.submit(workload, config, figures, trace_s)


class PipelineRun(NamedTuple):
    """A finished experiment: its output directory and the records of each program it launched."""

    shape: PipelineShape
    out: Path
    programs: list[list]

    @property
    def records(self) -> list:
        (records,) = self.programs
        return records

    def list_entries(self, entry: str) -> list:
        """The records' `message` or `collective` entries, in index order."""
        return [
            getattr(record, entry) for record in self.records if record.WhichOneof("entry") == entry
        ]

    def list_collectives(self) -> list[tuple[tuple[int, ...], object]]:
        """Each collective call with its ranks, in index order."""
        groups = [tuple(group) for group in collective_groups(self.records)]
        return list(zip(groups, self.list_entries("collective"), strict=True))


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(PipelineShape(2, 1, 1, 2), id="pp2"),
        pytest.param(PipelineShape(4, 1, 1, 4), id="pp4"),
        pytest.param(PipelineShape(2, 2, 1, 2), id="pp2_tp2"),
        pytest.param(PipelineShape(2, 1, 2, 2), id="pp2_dp2"),
        pytest.param(PipelineShape(2, 2, 2, 2), id="pp2_tp2_dp2"),
        pytest.param(PipelineShape(4, 2, 2, 4), id="pp4_tp2_dp2"),
        pytest.param(
            PipelineShape(2, 2, 1, 2, is_sequence_parallel=True), id="pp2_tp2_sequence_parallel"
        ),
        # more micro-batches than a pipeline of two stages and one more has in flight
        pytest.param(PipelineShape(2, 1, 1, 5), id="pp2_five_micro_batches"),
    ],
)
def pipeline_run(request, tmp_path_factory) -> PipelineRun:
    """The experiment run as `ultrasim.simulate` runs it, on a launcher that keeps its programs."""
    directory = tmp_path_factory.mktemp("pipeline_run")
    experiment = build_experiment(directory, request.param)
    out = directory / "out"
    out.mkdir()
    with start_launch_scheduler([kernel_config(experiment)], 1) as scheduler:
        launcher = KeepingLauncher(scheduler)
        run_resolved(experiment, out, launcher)
    programs = [op_graph_records(workload) for workload in launcher.workloads]
    return PipelineRun(request.param, out, programs)


def read_metrics(out) -> dict:
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def read_stage_rows(out) -> list[list[float]]:
    """The three times of each stage row of `breakdown.md`, whose stages count from 0."""
    breakdown = (out / "breakdown.md").read_text(encoding="utf-8")
    section = breakdown.split("## Pipeline stages")[1].split("## Operators")[0]
    rows = re.findall(r"^\| (\d+) \|(.*)\|$", section, flags=re.MULTILINE)
    assert [int(stage) for stage, _ in rows] == list(range(len(rows)))
    return [[float(cell) for cell in cells.split("|")] for _, cells in rows]


def test_pipeline_run_reports_each_stage(pipeline_run):
    assert read_metrics(pipeline_run.out)["train_step_s"] > 0
    # the whole mini-batch is one program
    assert len(pipeline_run.programs) == 1

    rows = read_stage_rows(pipeline_run.out)
    assert len(rows) == pipeline_run.shape.stage_count
    assert all(len(row) == 3 and min(row) >= 0 for row in rows)
    # each stage's times split the one finish, each printed to 0.1 ms
    assert max(map(sum, rows)) - min(map(sum, rows)) < 4e-4


def test_pipeline_run_messages_hold_boundary(pipeline_run):
    shape = pipeline_run.shape
    messages = pipeline_run.list_entries("message")

    boundary_count = 2 * (shape.stage_count - 1) * shape.micro_batch_count
    assert len(messages) == boundary_count * shape.data_parallel_size * shape.tensor_parallel_size
    message_bytes = EXPERIMENT_HIDDEN_BYTES
    if shape.is_sequence_parallel:
        message_bytes //= shape.tensor_parallel_size
    assert {message.bytes for message in messages} == {message_bytes}


def test_pipeline_run_messages_link_neighbours(pipeline_run):
    shape = pipeline_run.shape
    expected = collections.Counter()
    for tensor_rank in range(shape.tensor_parallel_size):
        for replica in range(shape.data_parallel_size):
            for stage in range(shape.stage_count - 1):
                lower = shape.get_rank(tensor_rank, replica, stage)
                upper = shape.get_rank(tensor_rank, replica, stage + 1)
                expected[lower, upper] = expected[upper, lower] = shape.micro_batch_count
    messages = pipeline_run.list_entries("message")
    pairs = [(message.source, message.destination) for message in messages]
    assert collections.Counter(pairs) == expected

    sent = []
    received = []
    stage_to_source_stages = collections.defaultdict(set)
    for rank in range(shape.world_size):
        for operation in rank_operations(pipeline_run.records, rank):
            action = operation.WhichOneof("action")
            if action == "send":
                sent.append(operation.send.message)
                assert messages[operation.send.message].source == rank
            elif action == "receive":
                received.append(operation.receive)
                message = messages[operation.receive]
                assert message.destination == rank
                stage_to_source_stages[shape.get_stage(rank)].add(shape.get_stage(message.source))
    # each message is sent once and received once
    assert sorted(sent) == sorted(received) == list(range(len(messages)))
    # no backward tensor reaches the last stage, and no forward one stage 0
    assert stage_to_source_stages[shape.stage_count - 1] == {shape.stage_count - 2}
    assert stage_to_source_stages[0] == {1}


def test_pipeline_run_tensor_collectives_stay(pipeline_run):
    shape = pipeline_run.shape
    stages = range(shape.stage_count)
    data_groups = {group for stage in stages for group in shape.list_data_groups(stage)}
    world = tuple(range(shape.world_size))
    group_to_hidden_count = collections.Counter()
    for group, collective in pipeline_run.list_collectives():
        if group != world and group not in data_groups:
            group_to_hidden_count[group] += collective.bytes == EXPERIMENT_HIDDEN_BYTES

    expected = {}
    if shape.tensor_parallel_size > 1:
        for stage in stages:
            # a layer reduces the hidden state after its attention and its MLP, and so does the
            # embedding; it reduces the gradient before each, and so does the output layer
            output_reduction_count = 2 * EXPERIMENT_LAYER_COUNT // shape.stage_count + (stage == 0)
            input_reduction_count = 2 * EXPERIMENT_LAYER_COUNT // shape.stage_count
            input_reduction_count += stage == shape.stage_count - 1
            count = output_reduction_count + input_reduction_count
            if shape.is_sequence_parallel:
                # an output is reduce-scattered and its gradient gathered; an input is gathered,
                # gathered again for the weight's gradient, and its own gradient reduce-scattered
                count = 2 * output_reduction_count + 3 * input_reduction_count
            for group in shape.list_tensor_groups(stage):
                expected[group] = count * shape.micro_batch_count
    assert group_to_hidden_count == expected


def test_pipeline_run_gradient_sync_bytes(pipeline_run):
    shape = pipeline_run.shape
    embedding, layer = TENSOR_PARALLEL_TO_ELEMENTS[shape.tensor_parallel_size]
    expected = {}
    for stage in range(shape.stage_count):
        elements = EXPERIMENT_LAYER_COUNT // shape.stage_count * layer
        if stage == 0:
            elements += embedding
        if stage == shape.stage_count - 1:
            elements += FINAL_NORM_ELEMENTS + embedding
        # Megatron ends its gradient buffer at a multiple of 128 elements; the gradients are bf16
        buffer_bytes = -(-elements // 128) * 128 * 2
        if shape.data_parallel_size > 1:
            for group in shape.list_data_groups(stage):
                expected[group] = [buffer_bytes]

    # with sequence parallelism these groups reduce-scatter the hidden state
    hidden_groups = set()
    if shape.is_sequence_parallel:
        for stage in range(shape.stage_count):
            hidden_groups.update(shape.list_tensor_groups(stage))
    group_to_synced_bytes = collections.defaultdict(list)
    for group, collective in pipeline_run.list_collectives():
        if collective.kind == CollectiveKind.REDUCE_SCATTER and group not in hidden_groups:
            group_to_synced_bytes[group].append(collective.bytes)
    assert group_to_synced_bytes == expected


def test_pipeline_run_spanning_collective_once(pipeline_run):
    shape = pipeline_run.shape
    spanning = [
        (index, group, collective)
        for index, (group, collective) in enumerate(pipeline_run.list_collectives())
        if len({shape.get_stage(rank) for rank in group}) > 1
    ]

    ((spanning_index, group, collective),) = spanning
    assert group == tuple(range(shape.world_size))
    # the squared gradient norm, one fp32 number
    assert (collective.kind, collective.bytes) == (CollectiveKind.ALL_REDUCE, 4)
    for rank in group:
        launched = [
            operation.collective
            for operation in rank_operations(pipeline_run.records, rank)
            if operation.WhichOneof("action") == "collective"
        ]
        assert launched.count(spanning_index) == 1


@pytest.mark.parametrize(
    ("stage_count", "tensor_parallel_size", "data_parallel_size"),
    [pytest.param(2, 1, 1, id="pp2"), pytest.param(4, 2, 2, id="pp4_tp2_dp2")],
)
def test_pipeline_step_grows_by_one_micro_batch(
    tmp_path, stage_count, tensor_parallel_size, data_parallel_size
):
    """A micro-batch more than the stages hold in flight repeats the passes and the transfers of
    the one before it, so each adds the same time to the step and to a stage's compute."""
    step_ns = []
    compute_ns = []
    for micro_batch_count in range(stage_count + 1, stage_count + 4):
        directory = tmp_path / str(micro_batch_count)
        directory.mkdir()
        shape = PipelineShape(
            stage_count, tensor_parallel_size, data_parallel_size, micro_batch_count
        )
        ultrasim.simulate(build_experiment(directory, shape), out=directory / "out")
        metrics = read_metrics(directory / "out")
        step_ns.append(round(metrics["train_step_s"] * 1e9))
        compute_ns.append(round(metrics["firings"]["train_step"]["compute_s"] * 1e9))

    assert step_ns[2] - step_ns[1] == step_ns[1] - step_ns[0] > 0
    assert compute_ns[2] - compute_ns[1] == compute_ns[1] - compute_ns[0] > 0


def test_pipeline_experiment_writes_memory(tmp_path):
    """Through the public entry, on its own launcher."""
    experiment = build_experiment(tmp_path, PipelineShape(2, 1, 1, 2))

    ultrasim.simulate(experiment, out=tmp_path / "out")

    metrics = read_metrics(tmp_path / "out")
    assert metrics["train_step_s"] > 0
    assert len(read_stage_rows(tmp_path / "out")) == 2
    assert metrics["memory_fit"] == "ok"
    holder_to_bytes = metrics["holder_to_peak_bytes"]
    assert set(holder_to_bytes) >= {"parameters", "gradients", "optimizer_state", "activations"}
    breakdown = (tmp_path / "out" / "breakdown.md").read_text(encoding="utf-8")
    memory_table = breakdown.split("| memory holder | GiB |")[1]
    holders = re.findall(r"^\| (\w+) \| [\d.]+ \|$", memory_table, flags=re.MULTILINE)
    assert holders == [*holder_to_bytes, "non_torch"]


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        pytest.param(
            {"virtual_pipeline_model_parallel_size": 2},
            NotImplementedError,
            "virtual_pipeline_model_parallel_size 2 .*only the 1F1B schedule",
            id="virtual_stages",
        ),
        pytest.param(
            {"expert_model_parallel_size": 2},
            NotImplementedError,
            "expert_model_parallel_size 2",
            id="expert_parallel",
        ),
        pytest.param(
            {"family": "qwen3_moe"}, NotImplementedError, "model of 4 MoE layers", id="moe_model"
        ),
        pytest.param(
            {"overlap_grad_reduce": True},
            NotImplementedError,
            "overlap_grad_reduce True",
            id="overlap",
        ),
        pytest.param(
            {"optimizer_cpu_offload": True},
            NotImplementedError,
            "optimizer_cpu_offload True",
            id="offload",
        ),
        pytest.param(
            {"layer_count": 3}, NotImplementedError, "the model's 3 layers", id="uneven_layers"
        ),
        pytest.param(
            {"model_fields": {"tie_word_embeddings": True}},
            ValueError,
            "tied embeddings",
            id="tied_embeddings",
        ),
    ],
)
def test_pipeline_experiment_rejects_unmodelled(tmp_path, monkeypatch, changes, error, message):
    monkeypatch.setenv("ULTRASIM_CACHE_DIR", str(tmp_path / "cache"))
    experiment = build_experiment(tmp_path, PipelineShape(2, 1, 1, 2), **changes)
    (tmp_path / "out").mkdir()

    with pytest.raises(error, match=message) as raised:
        run_resolved(experiment, tmp_path / "out", None)
    assert "pipeline_model_parallel_size 2" in str(raised.value)
    assert not (tmp_path / "cache" / "traces").exists()


def test_calibration_calls_reject_pipeline(tmp_path):
    firing = TrainingFiring(Batch(ROWS, (MICRO_BATCH_COUNT,), 2), None)
    with pytest.raises(NotImplementedError, match="pipeline_model_parallel_size 2"):
        get_firing_op_calls([(build_engine(tmp_path), firing)])
