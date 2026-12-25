# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Megatron as a training engine: a micro-batch of the model traced once
(`trace.megatron_micro_batch`; with pipeline parallelism each stage's,
`trace.megatron_pipeline_stages`) and cached (`MegatronEngine.trace`), each op call priced on the
GPU's profiling table and the host profile (`firing_cost`) and the collectives by the
engine, launched once and multiplied by the firing's micro-batches, with pipeline parallelism by
its mini-batches (`MegatronEngine.cost`); and
Megatron's facts the host chain counts on (`optimizer_shard`, `ddp_buffers`,
`gradient_bucket_bytes`, `host_counts`); and the closed table of the options a `training` section
sets (`megatron_options`). Nothing here imports torch, vLLM or Megatron at module top.
"""

from __future__ import annotations

import collections
import contextvars
import dataclasses
import functools
import hashlib
import inspect
import json
import math
import multiprocessing
import os
import pickle
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from pathlib import Path

from ultrasim.frontend.compute_capability import parse_compute_capability, set_compute_capability
from ultrasim.frontend.compute_modeling.inductor import is_extern_directory
from ultrasim.frontend.compute_modeling.op_registry import REGISTERING_MODULES
from ultrasim.frontend.compute_modeling.pricing import (
    OpCall,
    get_op_directory_name,
    get_recorded_op_name,
)
from ultrasim.frontend.operator_cost import (
    OperatorCost,
    build_operation_op_calls,
    cost,
    price_drain_ns,
    price_transfer_ns,
)
from ultrasim.frontend.task import PendingLaunch, issue_launch
from ultrasim.frontend.training.pipeline import (
    EventHostCost,
    PricedOperations,
    StageProgram,
    StageTrace,
    assemble_stage,
    build_op_graph,
)

from .model import megatron_provider, moe_layer_count


@dataclass(frozen=True)
class Traced:
    """One micro-batch of the model traced once (`trace.megatron_micro_batch`); `trace_s` is the
    tracing's wall."""

    workload: object
    model_parameters: object
    trace_s: float


@dataclass(frozen=True)
class TracedPipeline:
    """The stages of a training mini-batch at pipeline parallel > 1, in stage order, traced together
    (`trace.megatron_pipeline_stages`); `trace_s` is the tracing's wall. Each stage's schedule is
    that of the mini-batch's micro-batch count."""

    stages: tuple[StageTrace, ...]
    trace_s: float


# the offloaded optimizer's main parameters and gradients are fp32
main_element_bytes = 4
# the offloaded optimizer's state a rank holds in host memory an element: the fp32 main parameter
# and Adam's two fp32 moments
optimizer_state_element_bytes = 3 * main_element_bytes

# The options `training.options` may set (name to type): megatron-core's TransformerConfig,
# DistributedDataParallelConfig and OptimizerConfig fields as megatron-core types them, and
# Megatron-LM's batch arguments; a user adds an option by adding its row.
megatron_options: dict[str, type] = {
    "global_batch_size": int,
    "micro_batch_size": int,
    "num_layers": int,
    "tensor_model_parallel_size": int,
    "pipeline_model_parallel_size": int,
    "virtual_pipeline_model_parallel_size": int | None,
    "expert_model_parallel_size": int,
    "expert_tensor_parallel_size": int | None,
    "sequence_parallel": bool,
    "recompute_granularity": str | None,
    "recompute_method": str | None,
    "recompute_num_layers": int | None,
    "apply_rope_fusion": bool,
    "bias_activation_fusion": bool,
    "bias_dropout_fusion": bool,
    "masked_softmax_fusion": bool,
    "softmax_type": str,
    "persist_layer_norm": bool,
    "gradient_accumulation_fusion": bool,
    "grad_reduce_in_fp32": bool,
    "overlap_grad_reduce": bool,
    "bucket_size": int | None,
    "moe_grouped_gemm": bool,
    "moe_permute_fusion": bool,
    "moe_token_dispatcher_type": str,
    "moe_router_load_balancing_type": str,
    "moe_router_force_load_balancing": bool,
    "moe_shared_expert_overlap": bool,
    "optimizer_cpu_offload": bool,
    "optimizer_offload_fraction": float,
    "use_precision_aware_optimizer": bool,
}


def build_megatron_parallelism(
    *,
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    expert_parallel_size: int,
    expert_tensor_parallel_size: int,
    world_size: int | None = None,
    overlap_grad_reduce: bool = False,
    gradient_bucket_element_count: int | None = None,
) -> dict:
    """The flat parallelism `MegatronEngine` and its trace key read. The parallel sizes are always
    in it, `world_size` only when given, and `overlap_grad_reduce` with
    `gradient_bucket_element_count` (megatron-core's DDP `bucket_size`, None: megatron-core's own
    default) only where the option is on: the dictionary is the trace key's input, so a caller that
    has never carried a key keeps its key's value."""
    parallelism = {
        "tensor_parallel": tensor_parallel_size,
        "expert_parallel": expert_parallel_size,
        "expert_tensor_parallel": expert_tensor_parallel_size,
        "pipeline_parallel": pipeline_parallel_size,
    }
    if world_size is not None:
        parallelism["world_size"] = world_size
    if overlap_grad_reduce:
        parallelism["overlap_grad_reduce"] = True
        if gradient_bucket_element_count is not None:
            parallelism["gradient_bucket_element_count"] = gradient_bucket_element_count
    return parallelism


@dataclass(frozen=True)
class MegatronEngine:
    """Megatron on one task's settings: `model` (the Hugging Face config and the launch's overrides,
    `model.megatron_provider`), `parallelism`, `train`, `mode` (the profiling mode its op calls are
    read in), `config` (the engine's config file), `optimizer_steps`, `optimizer_offload_fraction`
    (the share of the optimizer stepped on the host), `is_optimizer_precision_aware` (whether the
    optimizer keeps the fp32 main parameters itself, megatron-core's
    `use_precision_aware_optimizer`; only `record_memory` reads it), `gpu_set` (the GPU set's
    name), `record` (the step `trace.megatron_micro_batch` traces); costed on `pricer`
    (`operator_cost.RecordingOpCallPricer`), `host_profile` and `eager_kernel_gap_ns` (the machine's
    eager kernel gap, `MachineProfile.eager_kernel_gap_ns`), its programs on `launcher`; an engine
    that only traces holds None for them. `traces` (by trace key) and `costs` (by trace key,
    micro-batches, loads, first launch) hold what one engine traced and costed; a copy
    (`dataclasses.replace`) starts empty."""

    model: dict
    parallelism: dict
    train: bool
    mode: str
    config: Path
    optimizer_steps: int
    optimizer_offload_fraction: float
    gpu_set: str
    record: Callable
    pricer: object = None
    host_profile: object = None
    launcher: object = None
    eager_kernel_gap_ns: float | None = None
    is_optimizer_precision_aware: bool = False
    traces: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    costs: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    # one lock a trace key, held while that key is traced, and the lock that adds them
    _trace_locks: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _trace_locks_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def trace_key(self, rows, micro_batch_count: int | None = None) -> str:
        """The sha256 of what a micro-batch of `rows` traces on: the model, the parallelism, the
        rows, `train`, `record`'s qualified name and the machine's compute capability, from which
        a framework chooses its kernels. At pipeline parallel > 1 also `micro_batch_count`, the
        mini-batch's micro-batches, which each stage's schedule depends on; without a pipeline it
        is not read."""
        record = f"{self.record.__module__}.{self.record.__qualname__}"
        capability = _parse_engine_compute_capability(self)
        values = [self.model, self.parallelism, rows, self.train, record, capability]
        pipeline_parallel = self.parallelism.get("pipeline_parallel", 1)
        if pipeline_parallel > 1:
            if micro_batch_count is None:
                raise ValueError(
                    f"pipeline_model_parallel_size {pipeline_parallel}: the trace holds the "
                    f"schedule of a whole mini-batch; supply micro_batch_count"
                )
            values.append(micro_batch_count)
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

    def trace(self, rows, micro_batch_count: int | None = None) -> Traced | TracedPipeline:
        """A micro-batch of `rows`, at pipeline parallel > 1 every stage of a mini-batch of
        `micro_batch_count` of them, traced once a trace key (`trace_key`), whatever the threads
        asking: from `traces`, else from disk (`trace_path`), else traced and written. Off the main
        thread it is traced in a spawned process (`pretrace`), since tracing patches classes,
        Megatron's process groups and the default device process-wide; that prints
        `OFF-THREAD TRACE wall_s <s> trace_s <s>`."""
        key = self.trace_key(rows, micro_batch_count)
        with self._trace_locks_lock:
            key_lock = self._trace_locks.setdefault(key, threading.Lock())
        with key_lock:
            if key not in self.traces:
                self.traces[key] = self._traced(rows, micro_batch_count)
            return self.traces[key]

    def record_memory(self, rows, micro_batch_count: int):
        """The recording (`Trace`) whose `peak_memory` is a rank's on micro-batches of `rows`,
        `micro_batch_count` of them an optimizer step: the micro-batch's own trace, or, where the
        time model traces another run, a recording of this one
        (`trace.megatron_stage_micro_batches`). It traces another run under pipeline parallelism,
        where the recording is that of the stage that peaks highest, and with the optimizer
        offloaded or precision-aware, whose host part it prices apart (`offloaded_calls`)."""
        optimizer_options = {}
        if self.optimizer_offload_fraction > 0:
            optimizer_options = {
                "optimizer_cpu_offload": True,
                "optimizer_offload_fraction": self.optimizer_offload_fraction,
            }
        if self.is_optimizer_precision_aware:
            optimizer_options["use_precision_aware_optimizer"] = True
        if self.parallelism.get("pipeline_parallel", 1) == 1 and not (
            self.train and optimizer_options
        ):
            return self.trace(rows).workload
        set_compute_capability(_parse_engine_compute_capability(self))
        from .trace import megatron_stage_micro_batches

        workloads = megatron_stage_micro_batches(
            self.model,
            self.parallelism,
            rows,
            self.train,
            self.record,
            optimizer_options,
            micro_batch_count,
        )
        return max(workloads, key=lambda workload: workload.peak_memory.total_bytes)

    def _traced(self, rows, micro_batch_count: int | None) -> Traced | TracedPipeline:
        arguments = trace_arguments(self, rows, micro_batch_count)
        path = arguments[0]
        if threading.current_thread() is threading.main_thread() or path.exists():
            return cached_trace(*arguments)
        started = time.perf_counter()
        pretrace([(self, rows, micro_batch_count)])
        traced = cached_trace(*arguments)
        print(
            f"OFF-THREAD TRACE wall_s {time.perf_counter() - started:.2f} "
            f"trace_s {traced.trace_s:.2f}",
            flush=True,
        )
        return traced

    def _trace_non_closing(self, rows, micro_batches: tuple[int, ...]) -> Traced | None:
        """The micro-batch of `rows` traced with `overlap_grad_reduce` off, which is every
        micro-batch of a mini-batch but its closing one, the only one that issues the gradient
        buckets (megatron-core 0.16.1 `register_grad_ready`); None where the option is off or each
        mini-batch of `micro_batches` holds one micro-batch."""
        if not self.parallelism.get("overlap_grad_reduce", False):
            return None
        if sum(micro_batches) == len(micro_batches):
            return None
        overlap_keys = ("overlap_grad_reduce", "gradient_bucket_element_count")
        parallelism = {
            name: value for name, value in self.parallelism.items() if name not in overlap_keys
        }
        return dataclasses.replace(self, parallelism=parallelism).trace(rows)

    def _check_pipeline_firing(self, batch, loads, first_issue_ns: dict | None) -> None:
        """Refuse what one program of a whole training mini-batch does not carry."""
        pipeline = f"pipeline_model_parallel_size {self.parallelism['pipeline_parallel']}"
        if not self.train:
            raise NotImplementedError(
                f"a forward-only pass at {pipeline}: only a training mini-batch's stage schedule "
                f"is simulated"
            )
        if batch.envelopes:
            raise NotImplementedError(
                f"packed micro-batches (Batch.envelopes) at {pipeline}: a mini-batch is one "
                f"program of micro-batches of equal rows"
            )
        if first_issue_ns:
            raise NotImplementedError(
                f"a first launch's extra host issue (first_issue_ns) at {pipeline}: a mini-batch "
                f"is one program, whose first micro-batch is not launched apart"
            )
        if self.parallelism.get("overlap_grad_reduce", False):
            raise NotImplementedError(
                f"overlap_grad_reduce at {pipeline}: every micro-batch of a stage is a copy of "
                f"one, and with the option the closing one differs"
            )
        if self.optimizer_offload_fraction > 0:
            raise NotImplementedError(
                f"optimizer_cpu_offload (optimizer_offload_fraction "
                f"{self.optimizer_offload_fraction}) at {pipeline}: the host's phases run between "
                f"the gradient sync and the optimizer step, which are one program"
            )
        expert_parallel = self.parallelism.get("expert_parallel", 1)
        if expert_parallel > 1:
            raise NotImplementedError(
                f"expert_model_parallel_size {expert_parallel} at {pipeline}: expert parallelism "
                f"is not modelled across pipeline stages"
            )
        if loads:
            raise NotImplementedError(
                f"measured MoE loads of {len(loads)} layers at {pipeline}: only a dense model is "
                f"modelled across pipeline stages"
            )
        expert_layer_count = moe_layer_count(self.model["config"])
        if expert_layer_count:
            raise NotImplementedError(
                f"a model of {expert_layer_count} MoE layers at {pipeline}: only a dense model is "
                f"modelled across pipeline stages"
            )

    def cost(
        self,
        batch,
        loads,
        first_issue_ns: dict[str, list[int]] | None = None,
    ) -> dict:
        """A firing's micro-batch groups (`Batch.groups`) costed at the MoE `loads` (`firing_cost`),
        each group once for the life of `costs`, the firing's new groups at once, each its own
        programs on `launcher`, in flight together; `first_issue_ns`: the extra host ns of the
        first group's first launch, by part (`firing_cost`), a function of that group's trace since
        `costs` is one engine's. Each group's thread launches in a copy of the caller's
        `contextvars` context. Returns the merged report (`merged_reports`). At pipeline
        parallel > 1 a group is the mini-batches of one micro-batch count, since each count has a
        schedule of its own; a forward-only pass, packed micro-batches, `first_issue_ns`,
        `overlap_grad_reduce`, an offloaded optimizer, expert parallelism, a model with MoE layers
        and `loads` are refused there before any trace."""
        groups = batch.groups()
        pipeline_parallel = self.parallelism.get("pipeline_parallel", 1)
        if pipeline_parallel > 1:
            self._check_pipeline_firing(batch, loads, first_issue_ns)
            groups = tuple(
                (batch.rows, (micro_batch_count,) * mini_batch_count)
                for micro_batch_count, mini_batch_count in collections.Counter(
                    batch.micro_batches
                ).items()
            )
        keys = []
        missing = {}
        if self.parallelism.get("overlap_grad_reduce", False) and (
            batch.envelopes or first_issue_ns
        ):
            raise NotImplementedError(
                "overlap_grad_reduce with packed micro-batches (Batch.envelopes) or a first "
                "launch's extra host issue (first_issue_ns): neither is traced for the closing "
                "micro-batch"
            )
        for index, (rows, micro_batches) in enumerate(groups):
            first = index == 0 and bool(first_issue_ns)
            micro_batch_count = micro_batches[0] if pipeline_parallel > 1 else None
            key = (self.trace_key(rows, micro_batch_count), micro_batches, loads, first)
            keys.append(key)
            if key not in self.costs:
                issue_ns = first_issue_ns if first else None
                missing[key] = (
                    self.trace(rows, micro_batch_count),
                    micro_batches,
                    issue_ns,
                    self._trace_non_closing(rows, micro_batches),
                )
        if missing:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(len(missing)) as pool:
                futures = {
                    key: pool.submit(
                        contextvars.copy_context().run,
                        firing_cost,
                        traced,
                        self,
                        micro_batches,
                        loads,
                        self.launcher,
                        issue_ns,
                        non_closing,
                    )
                    for key, (traced, micro_batches, issue_ns, non_closing) in missing.items()
                }
            for key, future in futures.items():
                self.costs[key] = future.result()
        group_costs = [self.costs[key] for key in keys]
        return merged_reports([report for report, _, _ in group_costs])


def merged_reports(reports: list[dict]) -> dict:
    """One firing's report over its micro-batch groups' (`Batch.groups`): their engine
    launches and simulation calls joined, their micro-batches' device ms (`micro_batch_label_to_ms`,
    `micro_batch_operator_to_ms`) and FLOPs summed, the rest the first (largest) micro-batch's."""
    if len(reports) == 1:
        return reports[0]
    merged = dict(reports[0])
    merged["engine_launches"] = tuple(
        entry for report in reports for entry in report["engine_launches"]
    )
    merged["sim_calls"] = tuple(call for report in reports for call in report["sim_calls"])
    for key in ("micro_batch_label_to_ms", "micro_batch_operator_to_ms"):
        summed_ms = collections.Counter()
        for report in reports:
            summed_ms.update(report[key])
        merged[key] = dict(summed_ms)
    for key in ("micro_batch_hardware_flops", "micro_batch_model_flops"):
        merged[key] = sum(report[key] for report in reports)
    return merged


def trace_directory() -> Path:
    """The trace cache, `traces/` under the cache root: one file a trace key."""
    from ultrasim.paths import cache_dir

    return cache_dir() / "traces"


# every module of this package but this one: a costing edit here leaves the trace cache valid
_megatron_sources = sorted(
    f"frontend/training/megatron/{path.name}"
    for path in Path(__file__).parent.glob("*.py")
    if path.name != Path(__file__).name
)
# the op class registry and every module that registers into it: a trace counts each call's flops
# and bytes by its op's class
_op_class_sources = sorted(
    {
        "frontend/compute_modeling/op_registry.py",
        *(
            module.removeprefix("ultrasim.").replace(".", "/") + ".py"
            for module in REGISTERING_MODULES
        ),
    }
    - set(_megatron_sources)
)
tracer_sources = (
    "frontend/tracing.py",
    "frontend/fake_collectives.py",
    "frontend/fakification.py",
    "frontend/memory",
    # a pipeline's cached trace pickles its records
    "frontend/training/pipeline.py",
    *_op_class_sources,
    *_megatron_sources,
    "engine/lowering/op_graph.py",
)


@functools.cache
def tracer_digest(record) -> str:
    """The sha256 of `tracer_sources`' bytes, each directory's `.py` files in name order, then
    `record`'s source file's."""
    root = Path(__file__).parents[3]
    digest = hashlib.sha256()
    for source in tracer_sources:
        path = root / source
        files = sorted(path.glob("*.py")) if path.is_dir() else [path]
        for file in files:
            digest.update(file.read_bytes())
    digest.update(Path(inspect.getsourcefile(record)).read_bytes())
    return digest.hexdigest()


def trace_path(engine: MegatronEngine, rows, micro_batch_count: int | None = None) -> Path:
    key = tracer_digest(engine.record) + engine.trace_key(rows, micro_batch_count)
    return trace_directory() / f"{hashlib.sha256(key.encode()).hexdigest()}.pkl"


def _parse_engine_compute_capability(engine: MegatronEngine) -> tuple[int, int] | None:
    """The compute capability of the machine `engine`'s pricer prices; nothing for an engine
    with no pricer or a machine that declares none."""
    pricer = engine.pricer
    return parse_compute_capability(None if pricer is None else pricer.op_call_pricer.accelerator)


def trace_arguments(engine: MegatronEngine, rows, micro_batch_count: int | None = None) -> tuple:
    """What `cached_trace` reads of `engine` for `rows`; a worker gets these, not the engine,
    whose launcher does not pickle."""
    return (
        trace_path(engine, rows, micro_batch_count),
        engine.model,
        engine.parallelism,
        rows,
        engine.train,
        engine.record,
        _parse_engine_compute_capability(engine),
        micro_batch_count,
    )


def cached_trace(
    path: Path,
    model,
    parallelism,
    rows,
    train,
    record,
    capability: tuple[int, int] | None,
    micro_batch_count: int | None = None,
) -> Traced | TracedPipeline:
    """The trace at `path`, else traced at the machine's compute `capability` and written there: the
    micro-batch (`trace.megatron_micro_batch`), or at pipeline parallel > 1 every stage of a
    training mini-batch of `micro_batch_count` micro-batches (`trace.megatron_pipeline_stages`)."""
    if path.exists():
        return pickle.loads(path.read_bytes())
    pipeline_parallel = parallelism.get("pipeline_parallel", 1)
    if pipeline_parallel > 1 and not train:
        raise NotImplementedError(
            f"a forward-only pass at pipeline_model_parallel_size {pipeline_parallel}: a stage's "
            f"schedule is a training mini-batch's"
        )
    set_compute_capability(capability)
    from .trace import megatron_micro_batch, megatron_pipeline_stages

    started = time.perf_counter()
    if pipeline_parallel > 1:
        stages = megatron_pipeline_stages(model, parallelism, rows, record, micro_batch_count)
        traced = TracedPipeline(stages, time.perf_counter() - started)
    else:
        workload, model_parameters = megatron_micro_batch(model, parallelism, rows, train, record)
        traced = Traced(workload, model_parameters, time.perf_counter() - started)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        pickle.dump(traced, handle)
    os.replace(handle.name, path)
    return traced


def _traced_alone(*arguments) -> float:
    return cached_trace(*arguments).trace_s


def pretrace(groups: list[tuple]) -> float:
    """Every distinct trace key of `groups`, each an (engine, rows, micro_batch_count) as
    `MegatronEngine.trace` takes them, not on disk traced and written, one process a key (a
    pipeline's stages are one key), as many at once as the node's free cores hold; prints
    `TRACED <i>/<n>` a key and returns the wall."""
    started = time.perf_counter()
    missing = {}
    for engine, rows, micro_batch_count in groups:
        key = engine.trace_key(rows, micro_batch_count)
        if not trace_path(engine, rows, micro_batch_count).exists():
            missing.setdefault(key, trace_arguments(engine, rows, micro_batch_count))
    if not missing:
        return time.perf_counter() - started
    free_cores = len(os.sched_getaffinity(0)) - math.ceil(os.getloadavg()[0])
    processes = max(1, min(len(missing), free_cores))
    print(f"PRETRACE keys {len(missing)} processes {processes} free_cores {free_cores}", flush=True)
    # spawned, not forked: the parent may hold a CUDA context
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(processes, mp_context=context) as pool:
        futures = [pool.submit(_traced_alone, *arguments) for arguments in missing.values()]
        for index, future in enumerate(as_completed(futures), 1):
            print(
                f"TRACED {index}/{len(futures)} trace_s {future.result():.1f} wall "
                f"{time.perf_counter() - started:.1f}",
                flush=True,
            )
    return time.perf_counter() - started


def get_firing_op_calls(pairs: list) -> list[OpCall]:
    """The op calls every micro-batch group of every firing (`pairs`, each an engine and its
    `TrainingFiring`) prices, each group traced first (`pretrace`), read as `operator_reads` reads
    them: the micro-batch's at the firing's MoE loads, then each charged scope's. Pipeline
    parallel > 1 is refused before any trace."""
    for engine, _ in pairs:
        pipeline_parallel = engine.parallelism.get("pipeline_parallel", 1)
        if pipeline_parallel > 1:
            raise NotImplementedError(
                f"pipeline_model_parallel_size {pipeline_parallel}: the op calls of a firing are "
                f"read from one stage's trace; supply an experiment without pipeline parallelism"
            )
    groups = [
        (engine, rows, firing.loads)
        for engine, firing in pairs
        for rows, _ in firing.batch.groups()
    ]
    # without a pipeline a trace holds one micro-batch, whatever the mini-batch's count
    pretrace([(engine, rows, None) for engine, rows, _ in groups])
    calls = []
    for engine, rows, loads in groups:
        for _, operations, hot_tokens in read_operations(engine.trace(rows), engine, loads):
            calls += build_operation_op_calls(operations, hot_tokens).values()
    return calls


@dataclass(frozen=True)
class Reads:
    """A traced micro-batch's operator cost (`operator_reads`): the micro-batch's and each charged
    scope's by name."""

    micro_batch: OperatorCost
    scopes: dict[str, OperatorCost]


def read_operations(traced, engine, loads) -> list[tuple[str | None, list, dict | None]]:
    """(scope, operations, hot tokens) of what `operator_reads` reads: the micro-batch's operations
    at the MoE `loads`' hot tokens (`routing.hot_tokens_per_expert`, scope None), then each charged
    scope's at uniform routing, the optimizer step without the calls the host takes over
    (`offloaded_calls`) where the engine holds no optimizer shard on the GPU."""
    from .routing import hot_tokens_per_expert

    workload = traced.workload
    peers = engine.parallelism.get("expert_parallel", 1)
    hot_tokens = hot_tokens_per_expert(workload.operations, loads, peers)
    found = [(None, workload.operations, hot_tokens)]
    for name, scope in workload.scopes.items():
        operations = scope.operations
        if name == "optimizer_step":
            _, gpu_elements = optimizer_shard(
                traced.model_parameters, engine.parallelism, engine.optimizer_offload_fraction
            )
            if not gpu_elements:
                operations = [
                    operation
                    for operation in operations
                    if operation.host_call not in offloaded_calls
                ]
        found.append((name, operations, None))
    return found


# The optimizer step's host calls a HybridDeviceOptimizer stepping the whole shard on the host takes
# over: FusedAdam's step (the host's `cpu_adam`) and the copy back to the model's parameters (its
# step hook's, `parameter_copy`). The rest of the step, the gradient norm and the parameter
# all-gather among it, stays on the GPU.
offloaded_calls = ("fused_adam_call", "model_parameter_copy")


def _in_scope(scope_operations, operations, charged: OperatorCost) -> OperatorCost:
    """`charged`, the cost of `operations` (a part of `scope_operations`), one entry an operation of
    the scope: an operation outside the part charged nothing."""
    position = {id(operation): index for index, operation in enumerate(operations)}

    def spread(values):
        return tuple(
            values[position[id(operation)]] if id(operation) in position else 0
            for operation in scope_operations
        )

    return OperatorCost(
        spread(charged.device_ns),
        spread(charged.host_ns),
        spread(charged.operation_kernels),
        charged.label_to_ms,
    )


def eager_device_ns(charged: OperatorCost, eager_kernel_gap_ns: float) -> list[int]:
    """Each operation's device ns launched eagerly, one entry an operation of `charged`: its
    tables' kernel time plus the eager kernel gap before each kernel it launches: a kernel-only
    point times the kernels alone, and a traced training step launches every kernel outside a
    CUDA graph."""
    return [
        ns + round(eager_kernel_gap_ns * kernels)
        for ns, kernels in zip(charged.device_ns, charged.operation_kernels, strict=True)
    ]


def operator_reads(traced, engine, loads) -> Reads:
    """`traced`'s operations and charged scopes (`read_operations`) charged on the engine's
    pricer and host profile (`cost`) at the MoE `loads`, the micro-batch's operations each with
    its framework time (`framework_issue_ns`), nothing launched."""
    pricer, host = engine.pricer, engine.host_profile
    (_, operations, hot_tokens), *scopes = read_operations(traced, engine, loads)
    micro_batch = cost(operations, pricer, host, engine.mode, hot_tokens, framework_issue=True)
    scope_costs = {
        name: _in_scope(
            traced.workload.scopes[name].operations,
            scope_operations,
            cost(scope_operations, pricer, host, engine.mode),
        )
        for name, scope_operations, _ in scopes
    }
    return Reads(micro_batch, scope_costs)


def issue_non_closing(non_closing: Traced, engine, loads, peers, issue):
    """The launch of the micro-batch traced with `overlap_grad_reduce` off (`issue`: the firing's
    launcher) and its reads."""
    from .routing import all_to_all_splits

    reads = operator_reads(non_closing, engine, loads)
    workload = non_closing.workload
    pending = issue(
        workload.op_graph(
            eager_device_ns(reads.micro_batch, engine.eager_kernel_gap_ns),
            list(reads.micro_batch.host_ns),
            all_to_all_splits(workload.operations, loads, peers),
        ),
        non_closing.trace_s,
    )
    return pending, reads


def label_to_ms_by_launch(reads_to_launches) -> collections.Counter:
    """The ms of each label over launches: each `(Reads | None, launch count)` pair's micro-batch
    labels times its count."""
    label_to_ms = collections.Counter()
    for reads, count in reads_to_launches:
        for label, ms in (reads.micro_batch.label_to_ms if reads else {}).items():
            label_to_ms[label] += ms * count
    return label_to_ms


def get_operator_name(operation) -> str:
    """The name `operation`'s device time is reported under: its compiled region's
    (`Operation.fused`), whose operations run as fused kernels, else its qualified op name
    (`get_recorded_op_name`); an extern call in a region (`is_extern_directory`) keeps its own name,
    as it keeps its own kernel."""
    op_name = get_recorded_op_name(operation)
    if operation.fused and not is_extern_directory(get_op_directory_name(op_name)):
        return operation.fused
    return op_name


def count_flops(operations) -> tuple[int, int]:
    """(hardware FLOPs, model FLOPs) of one run of `operations`, as recorded: every operation's, and
    those of the operations not run again inside activation recomputation. An operator whose op
    class has no FLOP formula counts 0."""
    hardware_flops = sum(operation.flops for operation in operations)
    model_flops = sum(operation.flops for operation in operations if not operation.recomputed)
    return hardware_flops, model_flops


def sum_operator_ms(operations, device_ns) -> collections.Counter:
    """The device ms of each operator (`get_operator_name`) over one run of `operations`, whose
    device ns is `device_ns`, one entry an operation. An operation of 0 ns launches no priced kernel
    of its own (a collective, a fused group's later members) and adds no operator."""
    operator_to_ms = collections.Counter()
    for operation, ns in zip(operations, device_ns, strict=True):
        if ns:
            operator_to_ms[get_operator_name(operation)] += ns / 1e6
    return operator_to_ms


def sum_micro_batch_work(launched_micro_batches) -> dict:
    """The report's FLOPs and operator ms of a firing's micro-batches, summed over
    `launched_micro_batches`: each `(operations, device ns, launch count)` traced micro-batch's
    (`count_flops`, `sum_operator_ms`) times its count. The sums are the traced rank's, or, where
    the micro-batches are those of every pipeline stage, one rank of each stage's together."""
    hardware_flops = model_flops = 0
    operator_to_ms = collections.Counter()
    for operations, device_ns, launch_count in launched_micro_batches:
        run_hardware_flops, run_model_flops = count_flops(operations)
        hardware_flops += run_hardware_flops * launch_count
        model_flops += run_model_flops * launch_count
        for operator, ms in sum_operator_ms(operations, device_ns).items():
            operator_to_ms[operator] += ms * launch_count
    return {
        "micro_batch_hardware_flops": hardware_flops,
        "micro_batch_model_flops": model_flops,
        "micro_batch_operator_to_ms": dict(operator_to_ms),
    }


def tally_launches(micro_batches, warm, first, other, is_split: bool):
    """A firing's `(engine_launches, sim_calls, engine_report, closing_launches)` (`firing_cost`)
    from its collected launches: the closing (`warm`, with `first` before it when the first launch
    carries extra host time) and `other` (is_split: `other` runs the rest of the micro-batches)."""
    launch, engine_report = launch_report(warm)
    launches = sum(micro_batches)
    closing_launches = len(micro_batches) if is_split else launches
    engine_launches = ((closing_launches, launch["finish_ns"] / 1e9),)
    sim_calls = (launch["sim_call"],)
    if first is not None:
        first_launch = launch_report(first)[0]
        engine_launches = (
            (1, first_launch["finish_ns"] / 1e9),
            (launches - 1, launch["finish_ns"] / 1e9),
        )
        sim_calls = (first_launch["sim_call"], launch["sim_call"])
    if other is not None:
        other_launch = launch_report(other)[0]
        engine_launches += ((launches - closing_launches, other_launch["finish_ns"] / 1e9),)
        sim_calls += (other_launch["sim_call"],)
    return engine_launches, sim_calls, engine_report, closing_launches


def price_stage(stage: StageTrace, reads: Reads, eager_kernel_gap_ns: float) -> StageProgram:
    """`stage`'s mini-batch at the prices of its `reads`: its micro-batch, priced whole, copied into
    each pass of its schedule, and its closing parts."""

    def price_part(name: str) -> PricedOperations:
        scope_cost = reads.scopes[name]
        return PricedOperations(
            tuple(stage.workload.scopes[name].operations),
            tuple(eager_device_ns(scope_cost, eager_kernel_gap_ns)),
            scope_cost.host_ns,
        )

    return StageProgram(
        price_part("gradient_zeroing"),
        assemble_stage(
            stage,
            eager_device_ns(reads.micro_batch, eager_kernel_gap_ns),
            reads.micro_batch.host_ns,
        ),
        price_part("gradient_sync"),
        price_part("optimizer_step"),
    )


def pipeline_firing_cost(
    traced: TracedPipeline, engine: MegatronEngine, micro_batches: tuple[int, ...], loads, launcher
) -> tuple[dict, object, object]:
    """`firing_cost` at pipeline parallel > 1: a mini-batch of every stage, its closing parts among
    it, is one program (`pipeline.build_op_graph`), launched once and charged once a mini-batch of
    `micro_batches`, which all hold the micro-batch count `traced`'s schedules have. The closing
    parts under `mini_batch` read 0 s, since the program holds them. The FLOPs are the mean of the
    stages' ranks, a rank's as elsewhere (every stage has as many ranks), the device ms the sum of
    one rank of each stage, and the parameters those of the stage with the most."""
    gap_ns = engine.eager_kernel_gap_ns
    stages = traced.stages
    stage_reads = [
        operator_reads(Traced(stage.workload, stage.parameters, traced.trace_s), engine, loads)
        for stage in stages
    ]
    host = engine.host_profile
    block_size = stages[0].workload.world_size // len(stages)
    op_graph = build_op_graph(
        [price_stage(stage, reads, gap_ns) for stage, reads in zip(stages, stage_reads)],
        block_size,
        EventHostCost(
            send_ns=price_transfer_ns(host, is_send=True),
            receive_ns=price_transfer_ns(host, is_send=False),
            drain_ns=price_drain_ns(host),
        ),
    )
    stage_ranks = range(0, len(stages) * block_size, block_size)
    pending = issue_launch(op_graph, Path(engine.config), launcher, traced.trace_s, stage_ranks)
    launch, engine_report = launch_report(pending)

    launched_micro_batches = [
        (stage.workload.operations, eager_device_ns(reads.micro_batch, gap_ns), sum(micro_batches))
        for stage, reads in zip(stages, stage_reads)
    ]
    work = sum_micro_batch_work(launched_micro_batches)
    for key in ("micro_batch_hardware_flops", "micro_batch_model_flops"):
        work[key] = round(work[key] / len(stages))
    mini_batch_label_to_ms = collections.Counter()
    mini_batch_operator_to_ms = collections.Counter()
    for stage, reads in zip(stages, stage_reads):
        for name, scope_cost in reads.scopes.items():
            operations = stage.workload.scopes[name].operations
            # `update` adds, so a label whose sum is at most 0 stays (`+` would drop it)
            mini_batch_label_to_ms.update(scope_cost.label_to_ms)
            mini_batch_operator_to_ms.update(
                sum_operator_ms(operations, eager_device_ns(scope_cost, gap_ns))
            )
    report = {
        "micro_batch_label_to_ms": dict(
            label_to_ms_by_launch((reads, sum(micro_batches)) for reads in stage_reads)
        ),
        "mini_batch_label_to_ms": dict(mini_batch_label_to_ms),
        **work,
        "mini_batch_operator_to_ms": dict(mini_batch_operator_to_ms),
        "engine_launches": ((len(micro_batches), launch["finish_ns"] / 1e9),),
        "sim_calls": (launch["sim_call"],),
        "operations": sum(len(stage.workload.operations) for stage in stages),
        "parameters": max(
            (stage.parameters for stage in stages),
            key=lambda parameters: parameters["expert"] + parameters["dense"],
        ),
        "pricer": engine.pricer,
        "mini_batch": {name: {"finish_ns": 0} for name in stage_reads[0].scopes},
    }
    return report, pending.workload, engine_report


def _check_eager_kernel_gap(engine: MegatronEngine) -> None:
    """Refuse to cost an engine that only traces."""
    if engine.eager_kernel_gap_ns is None:
        raise ValueError(
            "the engine holds no eager kernel gap: pass eager_kernel_gap_ns "
            "(MachineProfile.eager_kernel_gap_ns) to cost its launches"
        )


def firing_cost(
    traced,
    engine: MegatronEngine,
    micro_batches: tuple[int, ...],
    loads,
    launcher,
    first_issue_ns: dict[str, list[int]] | None = None,
    non_closing: Traced | None = None,
) -> tuple[dict, object, object]:
    """The engine's report of a traced micro-batch of `engine`, launched once a micro-batch of
    `micro_batches` on `launcher`, on the engine's pricer and host profile, at one step's MoE
    `loads` ([MoE layer][expert] tokens; None: uniform routing): the grouped GEMMs at the hot rank's
    tokens per expert, the EP all-to-alls split by load, each kernel after the eager kernel gap
    (`eager_device_ns`), and each traced part of a training mini-batch (`workload.scopes`: the
    gradient sync, the optimizer step, the gradient zeroing) launched on its own, its report under
    `mini_batch`, the optimizer step only when the GPU steps part of the shard; the closing launch's
    workload (`OpGraphBytes`) and its report. Every launch carries the host's time to issue each
    operation. `first_issue_ns` (by part, `micro_batch` or a scope's name: each operation's extra
    host ns on the firing's first launch): the first micro-batch and each part named are launched
    again with the ns added to their host issue, `engine_launches` then `((1, first_s), (n − 1,
    warm_s))`, `sim_calls` in its order, and `mini_batch["<part>_first"]` beside the warm part. An
    op call the profiling table lacks and a host row the host profile lacks are estimated
    (`operator_reads`). Under `overlap_grad_reduce` `traced` is the closing micro-batch of a
    mini-batch, which issues the gradient buckets, and `non_closing` the micro-batch traced with the
    option off, launched for every other micro-batch (None: each mini-batch holds one):
    `engine_launches` then counts the closing program once a mini-batch and the other for the rest.
    A traced part with no operation, the gradient sync once the buckets were issued in backward, is
    launched nowhere and reported at 0 s. The report also holds the traced rank's FLOPs and operator
    ms over the micro-batches' launches (`sum_micro_batch_work`) and the operator ms of the
    mini-batch parts, each run once (`mini_batch_operator_to_ms`). Every launch is issued
    (`issue_launch`) before any is collected, and every one issued has ended before the first error
    is raised; they are collected in this order whatever order they complete in. A `TracedPipeline`
    is costed as one program (`pipeline_firing_cost`).
    """
    from .routing import all_to_all_splits

    _check_eager_kernel_gap(engine)
    if isinstance(traced, TracedPipeline):
        return pipeline_firing_cost(traced, engine, micro_batches, loads, launcher)
    workload = traced.workload
    peers = engine.parallelism.get("expert_parallel", 1)
    reads = operator_reads(traced, engine, loads)
    config = Path(engine.config)
    issued: list[PendingLaunch] = []

    def issue(op_graph, trace_s: float = 0.0) -> PendingLaunch:
        issued.append(issue_launch(op_graph, config, launcher, trace_s))
        return issued[-1]

    scopes = {}
    mini_batch_operator_to_ms = collections.Counter()
    first_issue_ns = first_issue_ns or {}
    first = other = other_reads = None
    try:
        for name, scope_cost in reads.scopes.items():
            scope = workload.scopes[name]
            if not scope.operations:
                continue
            scope_ns = eager_device_ns(scope_cost, engine.eager_kernel_gap_ns)
            mini_batch_operator_to_ms.update(sum_operator_ms(scope.operations, scope_ns))
            scope_host_ns = list(scope_cost.host_ns)
            scopes[name] = issue(scope.op_graph(scope_ns, scope_host_ns, {}))
            if name in first_issue_ns:
                first_host_ns = [
                    ns + extra_ns
                    for ns, extra_ns in zip(scope_host_ns, first_issue_ns[name], strict=True)
                ]
                scopes[f"{name}_first"] = issue(scope.op_graph(scope_ns, first_host_ns, {}))
        splits = all_to_all_splits(workload.operations, loads, peers)
        durations_ns = eager_device_ns(reads.micro_batch, engine.eager_kernel_gap_ns)
        issue_ns = list(reads.micro_batch.host_ns)
        warm = issue(workload.op_graph(durations_ns, issue_ns, splits), traced.trace_s)
        if first_issue_ns:
            first_host_ns = [
                ns + extra_ns
                for ns, extra_ns in zip(issue_ns, first_issue_ns["micro_batch"], strict=True)
            ]
            first = issue(workload.op_graph(durations_ns, first_host_ns, splits))
        if non_closing is not None:
            other, other_reads = issue_non_closing(non_closing, engine, loads, peers, issue)
    finally:
        # every launch issued ends before any error is raised, so none outlives the firing
        wait([pending.timeline for pending in issued])
    mini_batch = {name: launch_report(pending)[0] for name, pending in scopes.items()}
    mini_batch |= {
        name: {"finish_ns": 0} for name, scope in workload.scopes.items() if not scope.operations
    }
    engine_launches, sim_calls, engine_report, closing_launches = tally_launches(
        micro_batches, warm, first, other, is_split=non_closing is not None
    )
    other_launches = sum(micro_batches) - closing_launches
    micro_batch_label_to_ms = label_to_ms_by_launch(
        ((reads, closing_launches), (other_reads, other_launches))
    )
    launched_micro_batches = [(workload.operations, durations_ns, closing_launches)]
    if non_closing is not None:
        other_ns = eager_device_ns(other_reads.micro_batch, engine.eager_kernel_gap_ns)
        launched_micro_batches.append((non_closing.workload.operations, other_ns, other_launches))
    # `update` adds, so a label whose sum is at most 0 stays (`+` would drop it)
    mini_batch_label_to_ms = collections.Counter()
    for scope in reads.scopes.values():
        mini_batch_label_to_ms.update(scope.label_to_ms)
    report = {
        "micro_batch_label_to_ms": dict(micro_batch_label_to_ms),
        "mini_batch_label_to_ms": dict(mini_batch_label_to_ms),
        **sum_micro_batch_work(launched_micro_batches),
        "mini_batch_operator_to_ms": dict(mini_batch_operator_to_ms),
        "engine_launches": engine_launches,
        "sim_calls": sim_calls,
        "operations": len(workload.operations),
        "parameters": traced.model_parameters,
        "pricer": engine.pricer,
        "mini_batch": mini_batch,
    }
    return report, warm.workload, engine_report


def optimizer_shard(
    model_parameters: dict, parallelism: dict, optimizer_offload_fraction: float
) -> tuple[int, int]:
    """The rank's distributed-optimizer shard (megatron-core 0.16.1, its experts over the expert
    data parallel width and its dense parameters over the data parallel width): the fp32 bytes of
    its share stepped on the host (`HybridDeviceOptimizer`, `optimizer_offload_fraction`) and the
    elements stepped on the GPU. `model_parameters` is the rank's traced parameter count, expert and
    dense."""
    model_parallel = parallelism["tensor_parallel"] * parallelism["pipeline_parallel"]
    expert_parallel = (
        parallelism["expert_parallel"]
        * parallelism["expert_tensor_parallel"]
        * parallelism["pipeline_parallel"]
    )
    world_size = parallelism["world_size"]
    shard_elements = model_parameters["expert"] // (
        world_size // expert_parallel
    ) + model_parameters["dense"] // (world_size // model_parallel)
    offloaded_bytes = int(main_element_bytes * shard_elements * optimizer_offload_fraction)
    gpu_elements = shard_elements - int(shard_elements * optimizer_offload_fraction)
    return offloaded_bytes, gpu_elements


def copy_term(direction: str, world_size: int) -> tuple[str, str]:
    """The CUDA term (term, variant) of a copy every training GPU of the node makes at once, as an
    offloaded optimizer step's ranks do: one GPU's own copy alone, else the copy measured with the
    next GPU count up copying together (`benchmarks.concurrent_gpus`), erring slow."""
    from ultrasim.frontend.host_spans.benchmarks import concurrent_gpus

    if world_size == 1:
        return "copy", direction
    count = next((each for each in concurrent_gpus if each >= world_size), None)
    if count is None:
        raise ValueError(
            f"{world_size} training GPUs copy at once; the node's copy rates are measured at "
            f"{concurrent_gpus} GPUs"
        )
    return "concurrent_copy", f"{direction}_{count}_gpus"


def offloaded_step_term(part: str, world_size: int, local: bool = False) -> tuple[str, str]:
    """The machine term (term, variant) of a part of the offloaded optimizer step every training
    rank of the node takes at once, one process a GPU: `cpu_adam_step` (the host's Adam, ns an
    element) or `h2d_pageable_under_adam` (the parameter copy back while the other ranks still
    step, ns a byte), measured with the next rank count up stepping together
    (`benchmarks.offloaded_ranks`), erring slow; `local`: at the local arm, the ranks' state on
    the node they step on (`benchmarks.offloaded_local_ranks`), else at the remote arm."""
    from ultrasim.frontend.host_spans.benchmarks import offloaded_local_ranks, offloaded_ranks

    counts, suffix = (offloaded_local_ranks, "_local") if local else (offloaded_ranks, "")
    count = next((each for each in counts if each >= world_size), None)
    if count is None:
        raise ValueError(
            f"{world_size} training ranks step at once; the node's offloaded step is measured at "
            f"{counts} ranks"
        )
    return "offloaded_step", f"{part}_{count}_ranks{suffix}"


def does_step_locally(world_size: int, shard_elements: int, profile) -> bool:
    """Whether the ranks of the node step their offloaded optimizer shards at the local arm: they
    share a NUMA node (`benchmarks.offloaded_local_ranks` is its ranks) and their total state
    (`optimizer_state_element_bytes` an element) is at most the rank pages the node holds
    (`profile.numa_rank_pages_bytes`); else the pages spill to the other node and the steps are
    priced at the remote arm."""
    from ultrasim.frontend.host_spans.benchmarks import offloaded_local_ranks

    capacity = profile.numa_rank_pages_bytes()
    state_bytes = world_size * shard_elements * optimizer_state_element_bytes
    if capacity is None:
        return False
    return world_size <= max(offloaded_local_ranks) and state_bytes <= capacity


def ddp_buffers(model: dict, parallelism: dict) -> int:
    """Megatron DDP's gradient buffers: one for the dense parameters and, at expert parallel > 1,
    one for the experts' (megatron-core 0.16.1 sets an expert parameter's `allreduce = not
    (expert_model_parallel_size > 1)`, so at expert parallel 1 it joins the dense buffer;
    `_allocate_buffers_for_parameters`, one a dtype pair, every parameter bf16 here), each stepped
    by its own optimizer, built only for a non-empty buffer. DistributedDataParallelConfig's
    `overlap_grad_reduce` defaults off, so `bucket_size` is None and a buffer is one bucket."""
    experts = megatron_provider({"config": model["config"]}).num_moe_experts
    return 2 if experts and parallelism["expert_parallel"] > 1 else 1


def gradient_bucket_bytes(model_parameters: dict, parallelism: dict) -> int:
    """A mini-batch's bucket issues: every gradient buffer of the rank once (one bucket a buffer,
    `ddp_buffers`), each at its padded elements (`model_parameters["gradient_elements"]`,
    `gradient_buffer_elements`), 4 bytes an element under `grad_reduce_in_fp32`, else 2."""
    element_bytes = 4 if parallelism.get("grad_reduce_in_fp32", False) else 2
    return model_parameters["gradient_elements"] * element_bytes


def gradient_buffer_elements(numels: list[int], data_parallel: int) -> int:
    """Megatron-core 0.16.1's gradient buffer of `numels` under the distributed optimizer, one
    bucket (param_and_grad_buffer.py:635-686): each parameter starts 64-element aligned, the bucket
    ends padded to lcm(data parallel, 128) elements. Both pads are multiples of 64, so the order of
    the parameters does not move it.
    """
    if not numels:
        return 0
    aligned = sum(-(-numel // 64) * 64 for numel in numels)
    divisor = math.lcm(data_parallel, 128)
    return -(-aligned // divisor) * divisor


def host_counts(train: bool, optimizer_steps: int, micro_batches) -> dict[str, float]:
    """A firing's counts of Megatron's host mechanisms: a pass a mini-batch (`optimizer_steps`), its
    micro-batches (`micro_batches`, each mini-batch's); a training pass also its mini-batches. A
    forward pass steps no optimizer."""
    return {
        "mini_batches": optimizer_steps if train else 0,
        "micro_batches": sum(micro_batches),
    }


def launch_report(pending: PendingLaunch) -> tuple[dict, object]:
    """The `pending` launch waited for: the program's finish, the host's issue past the device's
    last finish (`boundary_ns`: what a launch boundary holds back), rank 0's compute, collective
    and all-to-all ns, the lowering and launch walls, the wall from its issue less its device time
    (`host_s`), the launch as one `SimCall` used once, and the engine's report; the launch raises
    on any failure the kernel seals."""
    from ultrasim.engine.simulation.report import SimReport

    timeline, workload, sim_call = pending.result()
    report = SimReport.from_timeline(workload, timeline)
    all_to_all_ns = sum(
        row["duration_ns"]
        for row in report.collectives
        if "alltoall" in row["name"].replace("_", "")
    )
    kernel_device_s = timeline.kernel_device_time_ns / 1e9
    device_spans = [*timeline.compute_times.values(), *timeline.collective_times.values()]
    device_finish_ns = max((finish for _, finish in device_spans), default=0)
    return {
        "finish_ns": timeline.program_finish_ns,
        "boundary_ns": timeline.program_finish_ns - device_finish_ns,
        "compute_ns": report.compute_ns,
        "collective_ns": report.collective_ns,
        "all_to_all_ns": all_to_all_ns,
        "collective_names": sorted({row["name"] for row in report.collectives}),
        "kernel_device_s": kernel_device_s,
        "host_s": time.perf_counter() - pending.issued_s - kernel_device_s,
        "lower_s": sim_call.lower_s,
        "launch_s": sim_call.launch_s,
        "sim_call": sim_call,
    }, timeline
