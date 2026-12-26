# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Trace one rank of an SPMD workload into the `OpGraph` UltraSim simulates.

    with tracing.record(world_size=8) as workload:
        model = Model(dtype=torch.bfloat16)
        model(torch.randn(1024, 4096, dtype=torch.bfloat16))
    durations_ns = list(cost(workload.operations, pricer, None, "kernel_only").device_ns)
    config = SimConfig.from_path("examples/configs/8gpu_tp8_h20.json")
    op_graph = workload.op_graph(durations_ns, [0] * len(durations_ns), {})
    timeline = SimProgram.compile(op_graph, config).simulate()

`cost` (`ultrasim.frontend.operator_cost`) prices each compute operation's op call on the GPU's
profiling table (`operator_cost.build_recording_pricer`).

The block runs under a `FakeTensorMode`, the caller's if one is active and a fresh one
otherwise: an operator dispatches for its shapes and nothing computes, so the model needs
neither device memory nor a GPU. As in torch's own `RuntimeEstimator`, a module built inside
takes its dtype at construction (`dtype=`), because a fake parameter cannot be converted in
place by `.to()`. A model built outside, on the meta device, is handed in as `model=` and
traced with fake parameters in place of its own.

Collectives run on torch's fake process group, set up for the block unless the caller set one
up, and `fake_collectives` reads each one's kind, bytes, group and where it is waited on.
Every rank runs the captured rank's forward, its groups the captured ones' translates.

A block run at a symbolic token count records with its own recorder (`symbolic_tracing`), a
subclass of this one; `first_difference` compares two recordings in every field.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import importlib
import json
import math
import weakref
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Iterator, NamedTuple

import torch
import torch.distributed as dist
from torch._guards import active_fake_mode
from torch._prims_common import is_non_overlapping_and_dense
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, unset_fake_temporarily
from torch.autograd.graph import register_multi_grad_hook
from torch.distributed._tools.mod_tracker import ModTracker
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._sharding_prop import ShardingPropagator
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nested._internal.nested_tensor import NestedTensor
from torch.utils._python_dispatch import (
    TorchDispatchMode,
    _disable_current_modes,
    _get_current_dispatch_mode_stack,
)
from torch.utils._pytree import tree_leaves, tree_map
from torch.utils.weak import WeakIdKeyDictionary

from ultrasim.engine.lowering.op_graph import (
    CollectiveKind,
    HardwareKind,
    HardwareResource,
    OpGraphBuilder,
    OpGraphBytes,
)

from . import fake_collectives
from .compute_modeling.op_registry import get_op_class, list_registered_non_aten_ops
from .fakification import fakify
from .memory import PeakMemory
from .memory.tracker import MemoryTracker, StorageType

aten = torch.ops.aten
# Operators that move no data or only make the inputs: `torch.utils._runtime_estimation`'s,
# and the allocations that write nothing.
_ignored_operators = {
    aten.lift_fresh,
    aten.t,
    aten.transpose,
    aten.view,
    aten.detach,
    aten._unsafe_view,
    aten.split,
    aten.adjoint,
    aten.as_strided,
    aten.diagonal,
    aten.expand,
    aten.expand_as,
    aten.movedim,
    aten.permute,
    aten.select,
    aten.squeeze,
    aten.mT,
    aten.mH,
    aten.real,
    aten.imag,
    aten.view_as,
    aten.unflatten,
    aten.unfold,
    aten.unbind,
    aten.unsqueeze,
    aten.vsplit,
    aten.hsplit,
    aten.split_with_sizes,
    aten.swapaxes,
    aten.swapdims,
    aten.chunk,
    aten.empty,
    aten.empty_strided,
    aten.empty_like,
    aten.new_empty,
    aten.new_empty_strided,
    aten.resolve_conj,
    aten.resolve_neg,
    aten.record_stream,
}
# The CUDA caching allocator's block rounding, and its small pool's largest allocation: a larger one
# is the large pool's, which grows by whole segment handles
cuda_block_bytes = 512
small_pool_bytes = 2**20
# The copies: each carries whether it is a memcpy, which launches no kernel, and whether it is a
# relayout (`_copy_features`); a reduction carries its input's element size (`make_reduction` casts
# one not its accumulation dtype first); a zeroing carries the element size it writes; any other
# compute op the element size of its largest tensor (`_element_bytes`).
_copies = {aten.copy_, aten._to_copy, aten.clone}
_pointwise_copies = {aten._to_copy, aten.clone}
_reductions = {aten.sum, aten.argmax}
_fills = {aten.zero_}
# The ops whose first argument the call does not read whole. An index read reads its source only at
# the elements it gathers, as many as its output holds; an overwrite never reads its target, which
# it writes once as its output; an index write moves its target's indexed rows alone
# (`_calculate_moved_bytes`, `_calculate_index_write_bytes`).
_INDEX_READS = {aten.gather, aten.embedding, aten.index_select, aten.index}
_OVERWRITES = {
    aten.copy_,
    aten.zero_,
    aten.fill_,
    aten.exponential_,
    aten.uniform_,
    aten.normal_,
    aten.random_,
}


def calculate_op_flops(func, args, kwargs):
    """One dispatched call's flops: its op's class (`op_registry.get_op_class`) on the call's
    arguments in its schema's order, defaults filled; 0 for an op with no class."""
    schema = func._schema
    bound = {argument.name: argument.default_value for argument in schema.arguments}
    bound.update(zip((argument.name for argument in schema.arguments), args))
    bound.update(kwargs)
    op = get_op_class(func._overloadpacket._qualified_op_name)
    return op.calculate_flops(*(bound[argument.name] for argument in schema.arguments))


def calculate_recorded_call_flops(op_name: str, recorded: tuple[tuple, dict]) -> int:
    """The flops of one call of `op_name`, an op outside aten: its class
    (`op_registry.get_op_class`) on the call as recorded (`call_arguments`)."""
    positional, keywords = recorded
    return get_op_class(op_name).calculate_flops(*positional, **keywords)


@functools.cache
def get_custom_op_name(packet) -> str:
    """`packet`'s qualified name when it is a registered custom op (`flash_attn::...`), which the
    recorder keeps with its arguments by name; empty for any other dispatcher op."""
    name = packet._qualified_op_name
    return name if name in list_registered_non_aten_ops() else ""


def block_rounded(nbytes: int) -> int:
    """`nbytes` rounded up to whole CUDA allocator blocks (integer ceiling division)."""
    return -(-nbytes // cuda_block_bytes) * cuda_block_bytes


@dataclass(frozen=True)
class Operation:
    """One recorded operator. Compute carries flops, bytes and the shapes of its input tensors
    then its output tensors; a collective's launch its kind, bytes, the captured rank's group and
    its `launch_id`; its wait that id as `waited_launch_id`. Compute and launches name the
    innermost module they ran in, whether they ran in its backward, and the compiled region
    (`compiled_regions`) they ran in, if any. `reads` and `writes` are the tensors it reads and
    writes, each as (its storage's id in the trace, its offset, its bytes).

    `output_shapes` is the shape of each tensor a compute call returns, in order: an in-place or
    `out=` call returns the tensor it wrote. It is empty for a call that writes into its arguments
    and returns nothing (the written tensors are in `arguments`), and for a collective, a wait and
    a host sync.
    """

    name: str
    flops: int = 0
    bytes: int = 0
    collective: CollectiveKind | None = None
    group_ranks: tuple[int, ...] = ()
    # a launch's id, unique in its `Trace`; a wait's `waited_launch_id` is the launch it waits on
    launch_id: int | None = None
    waited_launch_id: int | None = None
    module: str = ""
    backward: bool = False
    shapes: tuple[tuple[int, ...], ...] = ()
    output_shapes: tuple[tuple[int, ...], ...] = ()
    # the qualified name of an op outside aten (a registered custom op, or a function or Triton
    # kernel `fakify` records); empty for a dispatcher op `name` alone names
    op_name: str = ""
    # a compute op's arguments as called (`call_arguments`), which a sweep replays
    arguments: tuple = field(default=(), compare=False)
    features: tuple[tuple[str, int], ...] = ()
    fused: str = ""
    # the host call (`host_call`) it ran in, the engine whose host profile row measures it, and
    # whether it is that call's first operation
    host_call: str = ""
    host_engine: str = ""
    host_call_start: bool = False
    # the host waits here for the device work before it (`.item()`, a blocking copy to the host, a
    # synchronize)
    host_sync: bool = False
    # a forward operator re-run inside the backward (Megatron's `CheckpointFunction` recompute)
    recomputed: bool = False
    # the most live large-pool bytes of the block (`live_bytes`) since the operation before it, its
    # outputs among them
    live_peak_bytes: int = 0
    reads: tuple[tuple[int, int, int], ...] = ()
    writes: tuple[tuple[int, int, int], ...] = ()
    pointwise: bool = (
        # an elementwise op that writes a new tensor (Inductor may recompute it in its readers)
        False
    )


@dataclass(frozen=True)
class TensorMetadata:
    """A recorded call's tensor, without its storage: its shape and dtype, a real tensor's values
    (a framework's metadata, its sequence lengths and offsets; None for a fake tensor), and its
    strides, which a replay lays its tensor out by (None: unrecorded; no part of its identity)."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    values: tuple | None = None
    stride: tuple[int, ...] | None = field(default=None, compare=False)

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape)

    def is_floating_point(self) -> bool:
        return self.dtype.is_floating_point

    def __len__(self) -> int:
        return self.shape[0]


def _children(value) -> list[tuple[str, object]] | None:
    """The named parts a value is compared by, or None for a leaf. A dataclass yields every
    field, also those declared `compare=False` (`Operation.arguments`, `TensorMetadata.stride`)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [(f".{f.name}", getattr(value, f.name)) for f in dataclasses.fields(value)]
    if isinstance(value, (tuple, list)):
        return [(f"[{index}]", item) for index, item in enumerate(value)]
    if isinstance(value, dict):
        return [(f"[{key!r}]", item) for key, item in value.items()]
    return None


def _first_field_difference(left, right, path: str) -> str | None:
    """The path of the first field where `left` and `right` differ in full, or None."""
    one, other = _children(left), _children(right)
    if type(left) is not type(right) or (one is None) != (other is None):
        return path
    if one is None:
        return None if left == right else path
    if [name for name, _ in one] != [name for name, _ in other]:
        return f"{path}.keys"
    for (name, left_item), (_, right_item) in zip(one, other):
        found = _first_field_difference(left_item, right_item, path + name)
        if found is not None:
            return found
    return None


def first_difference(left: list[Operation], right: list[Operation]) -> tuple[int, str] | None:
    """(index, field path) of the first difference between two operation lists over every field,
    or None when they match in full; lists of different length differ at the shorter's length."""
    for index, (one, other) in enumerate(zip(left, right)):
        found = _first_field_difference(one, other, "")
        if found is not None:
            return index, found.lstrip(".")
    if len(left) != len(right):
        return min(len(left), len(right)), "len"
    return None


@dataclass(frozen=True)
class ObjectMetadata:
    """A recorded call's argument of no plain type (a framework's enum, a quantizer, a generator):
    its type's name and its own `name`, if it has one."""

    type_name: str
    name: str | None = None


_plain_types = (
    bool,
    int,
    float,
    str,
    type(None),
    torch.dtype,
    torch.device,
    torch.layout,
    torch.memory_format,
)


def _metadata(value, should_read_values: bool = True):
    if isinstance(value, torch.Tensor):
        values = None
        if (
            should_read_values
            and not isinstance(value, FakeTensor)
            and value.dtype in (torch.int32, torch.int64)
        ):
            # read with every dispatch mode off, so the read is not traced
            with _disable_current_modes():
                values = tuple(value.tolist())
        return TensorMetadata(tuple(value.shape), value.dtype, values, tuple(value.stride()))
    if isinstance(value, torch.Size):
        return tuple(value)
    if isinstance(value, _plain_types):
        return value
    name = getattr(value, "name", None)
    return ObjectMetadata(type(value).__name__, name if isinstance(name, str) else None)


def call_arguments(
    arguments, keywords, schema=None, should_read_values: bool = True
) -> tuple[tuple, dict]:
    """A call's arguments as recorded, (positional, keywords), no tensor kept (`TensorMetadata`,
    `ObjectMetadata`); a dispatcher op's keywords hold every argument of its `schema` by name, a
    default where the call passes none, and its positional part is empty; without
    `should_read_values` no real tensor's values are read.
    """
    if schema is not None:
        bound = {argument.name: argument.default_value for argument in schema.arguments}
        bound.update(zip((argument.name for argument in schema.arguments), arguments))
        arguments, keywords = (), {**bound, **keywords}
    return tree_map(
        functools.partial(_metadata, should_read_values=should_read_values),
        (tuple(arguments), dict(keywords)),
    )


def _active_recorder():
    return next(
        (
            mode
            for mode in reversed(_get_current_dispatch_mode_stack())
            if isinstance(mode, _Recorder)
        ),
        None,
    )


def record_operator(op_name: str, arguments, outputs) -> None:
    """One call of `op_name`, which `fakify` ran in its kernel's place, as one compute `Operation`
    on the active recorder (the dispatch-mode stack), `arguments` its (positional, keywords)
    recorded (`call_arguments`), after waiting on the collectives they read and under the same
    outside-a-module skip; its flops its op's on the recorded call
    (`calculate_recorded_call_flops`), its bytes its arguments' and outputs' tensor bytes.
    """
    recorder = _active_recorder()
    if recorder is None or recorder.is_propagating:
        return
    recorder._wait_on_arguments(arguments)
    if recorder._is_outside_model():
        return
    recorded = call_arguments(*arguments)
    recorder.add_operation(
        Operation(
            name=op_name,
            flops=calculate_recorded_call_flops(op_name, recorded),
            op_name=op_name,
            arguments=recorded,
            bytes=_tensor_bytes(arguments) + _tensor_bytes(outputs),
            output_shapes=_tensor_shapes(outputs),
            reads=recorder.tensors(arguments),
            writes=recorder.tensors(outputs),
            **recorder._attribution(),
        )
    )


def live_bytes() -> int:
    """The active recorder's live large-pool bytes: each storage over 1 MiB the block made on its
    device while recording (the CUDA caching allocator's large pool), rounded up to 512 bytes, until
    it is freed.
    """
    return _active_recorder().live_bytes


def _zero_value(dtype: torch.dtype):
    if dtype == torch.bool:
        return False
    return 0.0 if dtype.is_floating_point else 0


@contextlib.contextmanager
def scope(name: str) -> Iterator["Trace"]:
    """The block's operations, outside any module (an optimizer step, a gradient sync), recorded as
    their own `Trace` under module `name`: its launch ids its own, every launch waited
    inside it; a launch from before the scope is waited at the end of the rank, as unscoped."""
    recorder = _active_recorder()
    workload = Trace(dist.get_world_size(), [])
    held = recorder.operations, recorder.operation_memory, recorder.pending, recorder.scope
    recorder.operations, recorder.operation_memory = workload.operations, workload.operation_memory
    recorder.pending, recorder.scope = {}, name
    try:
        with recorder.part_peak() as read_peak_memory:
            yield workload
            recorder.wait_pending()
        workload.peak_memory = read_peak_memory()
    finally:
        recorder.operations, recorder.operation_memory, recorder.pending, recorder.scope = held


def track_as(storage_type: StorageType, values) -> None:
    """The tensors in `values` counted in the recording's memory as `storage_type`
    (`MemoryTracker.track_as`), for an adapter whose framework holds a gradient or a KV cache where
    no torch fact tells it."""
    _active_recorder().memory_tracker.track_as(storage_type, values)


def part_peak() -> contextlib.AbstractContextManager:
    """The peak of what the recording runs inside alone (`MemoryTracker.part_peak`)."""
    return _active_recorder().part_peak()


@contextlib.contextmanager
def host_call(name: str, engine: str) -> Iterator[None]:
    """The block's operations, one host call or loop of the framework (`FusedAdam.step`, a
    per-parameter copy loop), each recorded with `host_call = name` and `host_engine = engine` (the
    engine of its host profile row), the first also with `host_call_start`: its host time is
    measured on the call, not per operator."""
    recorder = _active_recorder()
    held = recorder.host_call, recorder.host_engine, recorder.has_host_call_started
    recorder.host_call, recorder.host_engine, recorder.has_host_call_started = name, engine, False
    try:
        yield
    finally:
        recorder.host_call, recorder.host_engine, recorder.has_host_call_started = held


def host_called(name: str, engine: str, function):
    """`function` run inside `host_call(name, engine)` when a recorder is active."""

    def call(*arguments, **keywords):
        if _active_recorder() is None:
            return function(*arguments, **keywords)
        with host_call(name, engine):
            return function(*arguments, **keywords)

    return call


@contextlib.contextmanager
def framework_code(name: str) -> Iterator[None]:
    """The block's operations outside any module (a framework's own code around the model: a
    trainer's `forward_step`) recorded in the block's operation list, each under module `name` while
    no module is open."""
    recorder = _active_recorder()
    held = recorder.framework
    recorder.framework = name
    try:
        yield
    finally:
        recorder.framework = held


def pending_launch_labels() -> tuple[str, ...]:
    """Every collective launch of the block not yet waited on, in issue order, as its operation
    name and launch id (`allreduce_#3`); none while the block runs unrecorded (`unrecorded`)."""
    recorder = _active_recorder()
    if recorder.is_propagating:
        return ()
    launches = recorder.pending_launch_ids()
    return tuple(f"{recorder.operations[launch].name}#{launch}" for launch in launches)


def wait_pending_launches() -> None:
    """Every collective launch of the block not yet waited on, waited here, in issue order. A
    launch is waited where a read overlaps its output's byte range, else here, else at the end of
    the rank; a trainer's gradient finalize waits here the gradient buckets `overlap_grad_reduce`
    issued during backward, whose wait no read leaves. Nothing is waited while the block runs
    unrecorded (`unrecorded`), which records no launch."""
    recorder = _active_recorder()
    if not recorder.is_propagating:
        recorder.wait_pending()


@contextlib.contextmanager
def unrecorded() -> Iterator[None]:
    """The block's operations run as recorded ones do, the real ones on real tensors, and none
    recorded (a warm-up call)."""
    recorder = _active_recorder()
    recorder.is_propagating = True
    try:
        yield
    finally:
        recorder.is_propagating = False


@contextlib.contextmanager
def synchronizations() -> Iterator[None]:
    """`torch.cuda.synchronize`, `Stream.synchronize` and `Event.synchronize` recorded as host syncs
    on the active recorder, each named for its call (`device_synchronize`, `stream_synchronize`,
    `event_synchronize`), never run: they are not dispatched operators, and the trace has no device
    work to wait for."""

    def synchronizing(name: str):
        def synchronize(*arguments, **keywords):
            recorder = _active_recorder()
            if recorder is not None:
                recorder.synchronize((), name)

        return synchronize

    held = {
        (torch.cuda, "synchronize"): "device_synchronize",
        (torch.cuda.Stream, "synchronize"): "stream_synchronize",
        (torch.cuda.Event, "synchronize"): "event_synchronize",
    }
    originals = [getattr(owner, attribute) for owner, attribute in held]
    try:
        for (owner, attribute), name in held.items():
            setattr(owner, attribute, synchronizing(name))
        yield
    finally:
        for (owner, attribute), original in zip(held, originals):
            setattr(owner, attribute, original)


@contextlib.contextmanager
def compiled_regions(
    targets: tuple[str, ...], buffered_targets: tuple[str, ...] = ()
) -> Iterator[None]:
    """Each `torch.compile`-wrapped function `targets` names (dotted import paths) made a region
    boundary: under the trace it runs eagerly and every operator recorded while its body runs
    carries `fused = <its name>`; so does every operator of the autograd nodes its body created,
    when they run in the backward. Those also in `buffered_targets` hold, compiled, one buffer of
    their first argument's size beside their outputs, which the boundary makes and frees. Restored
    on exit.
    """
    held = []
    for target in targets:
        path, _, name = target.rpartition(".")
        module = importlib.import_module(path)
        held.append((module, name, getattr(module, name), target in buffered_targets))
    try:
        for module, name, function, is_buffered in held:
            setattr(module, name, _region_boundary(name, function, is_buffered))
        yield
    finally:
        for module, name, function, _ in held:
            setattr(module, name, function)


def _region_boundary(name: str, function, is_buffered: bool):
    def call(*arguments, **keywords):
        recorder = _active_recorder()
        if recorder is None:
            return function(*arguments, **keywords)
        inputs = {
            leaf.grad_fn
            for leaf in tree_leaves((arguments, keywords))
            if isinstance(leaf, torch.Tensor) and leaf.grad_fn is not None
        }
        outer = recorder.region
        recorder.region = name
        try:
            outputs = function(*arguments, **keywords)
            if is_buffered:
                # beside the outputs: compiled, the buffer is freed after the last one is made
                torch.empty_like(arguments[0])
        finally:
            recorder.region = outer
        for node in _region_nodes(outputs, inputs):
            recorder.region_hooks.append(
                node.register_prehook(lambda grads: setattr(recorder, "region", name))
            )
            recorder.region_hooks.append(
                node.register_hook(
                    lambda grad_inputs, grad_outputs: setattr(recorder, "region", "")
                )
            )
        return outputs

    return call


def _region_nodes(outputs, inputs: set) -> list:
    """The autograd nodes a region's body created: reachable from its outputs' `grad_fn`, short of
    its inputs' nodes and the leaves' accumulators."""
    nodes = []
    pending = [
        leaf.grad_fn
        for leaf in tree_leaves(outputs)
        if isinstance(leaf, torch.Tensor) and leaf.grad_fn is not None
    ]
    while pending:
        node = pending.pop()
        if node in nodes or node in inputs or node.name().endswith("AccumulateGrad"):
            continue
        nodes.append(node)
        pending.extend(next_node for next_node, _ in node.next_functions if next_node is not None)
    return nodes


def _read_keywords(func, kwargs: dict) -> dict:
    """`kwargs` without the `out=` tensors an op writes (its schema's keyword-only arguments it
    writes): such a tensor is its output, which the op never reads."""
    written = {
        argument.name
        for argument in func._schema.arguments
        if argument.kwarg_only and argument.alias_info is not None and argument.alias_info.is_write
    }
    return {name: value for name, value in kwargs.items() if name not in written}


def _calculate_moved_bytes(func, packet, args, kwargs, output, tensor_bytes) -> int:
    """The bytes a call moves: the tensors it reads (`_read_keywords`) and its output, each as
    `tensor_bytes` counts them (`_tensor_bytes`, or the symbolic recorder's). An index read's
    source counts at its output's elements, and an overwrite's target only as its output
    (`_INDEX_READS`, `_OVERWRITES`); an index write's by `_calculate_index_write_bytes`. The one
    rule of both recorders."""
    if packet is aten.index_put_:
        return _calculate_index_write_bytes(tensor_bytes, *args, **kwargs)
    read = args[1:] if packet in _INDEX_READS or packet in _OVERWRITES else args
    moved = tensor_bytes((read, _read_keywords(func, kwargs))) + tensor_bytes(output)
    if packet in _INDEX_READS:
        moved += tensor_bytes(output)
    return moved


def _calculate_index_write_bytes(tensor_bytes, target, indices, values, accumulate=False) -> int:
    """The bytes an `index_put_` moves: its indices and values read, and its target's indexed
    elements written (and read first under `accumulate`). A one-element value under one boolean
    mask runs `masked_fill_` (a Python `target[mask] = 0`, whose scalar is a CPU tensor), which
    reads and writes the whole target; any other mask selects a count of rows only the data knows,
    bounded by the whole target written."""
    read_bytes = tensor_bytes((indices, values))
    target_bytes = tensor_bytes(target)
    defined = [index for index in indices if index is not None]
    if any(index.dtype in (torch.bool, torch.uint8) for index in defined):
        is_masked_fill = len(defined) == 1 and values.numel() == 1
        return read_bytes + (2 if is_masked_fill else 1) * target_bytes
    unindexed = [size for size, index in zip(target.shape, indices) if index is None]
    unindexed += target.shape[len(indices) :]
    elements = math.prod(torch.broadcast_shapes(*(index.shape for index in defined)))
    written_bytes = elements * math.prod(unindexed) * target.element_size()
    return read_bytes + (2 if accumulate else 1) * written_bytes


def _build_meta_argument(value):
    """A recorded key argument (`pricing.format_op_call_key`) on the meta device: a tensor at its
    dtype, shape and strides, a dtype, layout or memory format by name, a device the meta one, a
    list part by part."""
    if isinstance(value, list) and value[:1] == ["tensor"]:
        _, dtype, shape, stride = value
        return torch.empty_strided(shape, stride, dtype=getattr(torch, dtype), device="meta")
    if isinstance(value, list):
        return [_build_meta_argument(each) for each in value]
    if isinstance(value, str):
        named = getattr(torch, value, None)
        if isinstance(named, (torch.dtype, torch.layout, torch.memory_format)):
            return named
        if value == "cpu" or value.startswith("cuda"):
            return torch.device("meta")
    return value


def calculate_aten_call_counts(key: str) -> tuple[int, int]:
    """The flops and bytes the trace counts for the aten call a key records (`[overload,
    positional, keywords]`), the call run on meta tensors for its output (`calculate_op_flops`,
    `_calculate_moved_bytes`). Raises `ValueError` for a key that names no aten call meta tensors
    run.
    """
    try:
        overload, positional, keywords = json.loads(key)
        packet_name, _, overload_name = overload.partition(".")
        packet = getattr(torch.ops.aten, packet_name)
        func = getattr(packet, overload_name or "default")
        args = [_build_meta_argument(value) for value in positional]
        kwargs = {name: _build_meta_argument(value) for name, value in dict(keywords).items()}
        output = func(*args, **kwargs)
        return int(calculate_op_flops(func, args, kwargs)), _calculate_moved_bytes(
            func, packet, args, kwargs, output, _tensor_bytes
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"{key[:200]}: no aten call meta tensors run ({error})") from error


def _tensor_shapes(values) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(leaf.shape) for leaf in tree_leaves(values) if isinstance(leaf, torch.Tensor)
    )


def _copy_features(func, args, output) -> tuple[tuple[str, int], ...]:
    """A copy's facts, and its input's and output's element sizes. `contiguous`: a memcpy — torch
    copies a tensor into one of the same dtype, shape and strides, both dense, with
    `cudaMemcpyAsync`, no kernel (Copy.cu's `memcpy_eligible`). `strided`: a relayout — the two ends
    in different layouts, or one not dense — torch's legacy elementwise kernel, its 32-bit indexing
    split per operand. A cast between one layout is neither: one vectorized kernel."""
    source = args[1] if func._overloadpacket is aten.copy_ else args[0]
    target = args[0] if func._overloadpacket is aten.copy_ else output
    if not isinstance(source, torch.Tensor) or not isinstance(target, torch.Tensor):
        return (("contiguous", 0), ("strided", 0))
    dense = is_non_overlapping_and_dense(source) and is_non_overlapping_and_dense(target)
    same_layout = dense and source.shape == target.shape and source.stride() == target.stride()
    return (
        ("contiguous", int(same_layout and source.dtype == target.dtype)),
        ("strided", int(not same_layout)),
        ("input_element_bytes", source.element_size()),
        ("output_element_bytes", target.element_size()),
    )


class _Modules(ModTracker):
    """torch's tracker, its backward hooks placed by `_gradient_nodes`: on every input and output
    tensor that has a gradient node — a view without one (made under `no_grad` of a tensor that
    requires grad, as Megatron's checkpoint forward makes) is skipped where torch's own hook raises
    — and also when a module's forward runs inside a backward (Megatron's `CheckpointFunction`
    re-running a chunk), so the recomputed graph's backward is entered and left like the original's.
    `recomputing` counts the module forwards open inside a backward.
    """

    def __init__(self) -> None:
        super().__init__()
        self.recomputing = 0

    def _fw_pre_hook(self, mod, input):
        if self.is_bw:
            self.recomputing += 1
        name = self._get_mod_name(mod)
        w_mod = weakref.ref(mod)
        self._get_append_fn(w_mod, name, False)()
        tensors = _gradient_nodes(input)
        if tensors:
            _call_at_gradients(tensors, self._get_pop_fn(w_mod, name, True))
        elif not self.is_bw:
            self._post_bw_callbacks_to_enqueue.append(self._get_pop_fn(w_mod, name, True))

    def _fw_post_hook(self, mod, input, output):
        if self.recomputing:
            self.recomputing -= 1
        name = self._get_mod_name(mod)
        w_mod = weakref.ref(mod)
        self._get_pop_fn(w_mod, name, False)()
        tensors = _gradient_nodes(output)
        if tensors:
            register_multi_grad_hook(tensors, self._get_append_fn(w_mod, name, True), mode="any")


def _call_at_gradients(tensors: list[torch.Tensor], function) -> None:
    """`function` called once the gradient of each of `tensors` is made. torch's own hook for
    several tensors keeps their gradient nodes, which keep the hook: a cycle Python cannot collect,
    that holds a leaf and its gradient after a real step has freed them, until the hook is
    removed."""
    if len(tensors) == 1:
        tensors[0].register_hook(lambda gradient: function())
        return

    def call_once(gradients) -> None:
        handle.remove()
        function()

    handle = register_multi_grad_hook(tensors, call_once)


def _gradient_nodes(values) -> list:
    """The tensors in `values` a gradient will reach: requiring grad, with a node (`grad_fn`) or a
    true leaf — a view without a node was made under `no_grad` (Megatron's checkpoint forward) and
    no gradient flows through it.
    """
    return [
        leaf
        for leaf in tree_leaves(values)
        if isinstance(leaf, torch.Tensor)
        and leaf.requires_grad
        and (leaf.grad_fn is not None or not leaf._is_view())
    ]


def _tensor_bytes(values) -> int:
    """The bytes the tensors in `values` touch: a broadcast dimension is read once."""
    total = 0
    for leaf in tree_leaves(values):
        if isinstance(leaf, torch.Tensor):
            elements = math.prod(size for size, stride in zip(leaf.shape, leaf.stride()) if stride)
            total += elements * leaf.element_size()
    return total


class _ByteRange(NamedTuple):
    """The bytes of its storage a tensor can touch: from its first element's first byte to its last
    element's last byte, the gaps of a strided view included; a tensor of no element spans none."""

    offset_bytes: int
    span_bytes: int

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "_ByteRange":
        offset_bytes = tensor.storage_offset() * tensor.element_size()
        if tensor.numel() == 0:
            return cls(offset_bytes, 0)
        last_element_offset = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        return cls(offset_bytes, (last_element_offset + 1) * tensor.element_size())

    def does_overlap(self, other: "_ByteRange") -> bool:
        return bool(
            self.span_bytes
            and other.span_bytes
            and self.offset_bytes < other.offset_bytes + other.span_bytes
            and other.offset_bytes < self.offset_bytes + self.span_bytes
        )


@dataclass(frozen=True, eq=False)
class _PendingLaunch:
    """A collective launch not yet waited on, as one tensor it writes: the tensor, held so its
    storage stays alive, its byte range, and the launch's index."""

    output: torch.Tensor
    byte_range: _ByteRange
    launch_id: int


def _element_bytes(values) -> int:
    """The element size of the largest tensor in `values`, the widest of a tie (0 with none): the
    size most of an elementwise kernel's bytes move at, not a wrapped scalar's or an index's."""
    sizes = [
        (leaf.numel(), leaf.element_size())
        for leaf in tree_leaves(values)
        if isinstance(leaf, torch.Tensor)
    ]
    return max(sizes, default=(0, 0))[1]


def _is_off_device(values, device: torch.device) -> bool:
    tensors = [leaf for leaf in tree_leaves(values) if isinstance(leaf, torch.Tensor)]
    return bool(tensors) and all(leaf.device.type != device.type for leaf in tensors)


def _copy_source(func, args):
    """A copy's source: `copy_`'s second argument, `_to_copy`'s and `clone`'s first."""
    return args[1] if func._overloadpacket is aten.copy_ else args[0]


def _non_blocking(func, args, kwargs) -> bool:
    """Whether a copy was asked not to block the host (`non_blocking`), by keyword or in its
    schema's place."""
    if "non_blocking" in kwargs:
        return bool(kwargs["non_blocking"])
    names = [argument.name for argument in func._schema.arguments]
    if "non_blocking" in names and names.index("non_blocking") < len(args):
        return bool(args[names.index("non_blocking")])
    return False


class _Recorder(TorchDispatchMode):
    """Records the operators a module's forward and backward dispatch, and under `framework_code`
    or `scope` those outside any module; otherwise building the model and its inputs is not the
    workload. Every collective launch it keeps is waited on: where it waits at once, where its
    output is first read, or at the end of the rank."""

    def __init__(
        self,
        operations: list[Operation],
        modules: ModTracker,
        device: torch.device,
        memory_tracker: MemoryTracker | None = None,
    ) -> None:
        super().__init__()
        self.operations = operations
        # what the block's device held while each operation ran, one an operation
        self.operation_memory: list[PeakMemory] = []
        self.memory_tracker = memory_tracker
        self.modules = modules
        self.device = device
        # Set while DTensor runs an operator on global-shape fake tensors to learn its output's
        # shape, which is nothing a rank executes.
        self.is_propagating = False
        # The compiled region (`compiled_regions`) whose body or backward node is running, else "".
        self.region = ""
        # The scope (`scope`) being recorded, else "".
        self.scope = ""
        # The module owning the parameter whose gradient is being accumulated (its AccumulateGrad
        # node and the hooks on it, DDP's `main_grad` accumulation among them), else "": these
        # operations are the module's backward work whether or not the tracker still holds the
        # module.
        self.accumulating = ""
        self._parameter_hooks: dict[int, tuple] = {}
        # The launches not yet waited on, by the storage of the output each writes.
        self.pending: dict[StorageWeakRef, list[_PendingLaunch]] = {}
        # the region hooks on the autograd nodes `compiled_regions` tagged, removed when the trace
        # closes
        self.region_hooks: list = []
        # The host call (`host_call`) being recorded and its engine, else "", and whether it has
        # recorded an operation yet.
        self.host_call = ""
        self.host_engine = ""
        self.has_host_call_started = False
        # The framework code (`framework_code`) being recorded, else "".
        self.framework = ""
        # The block's live large-pool bytes (`live_bytes`), the most since the last recorded
        # operation, and each counted storage with the reference that uncounts it when freed.
        self.live_bytes = 0
        self.live_peak_bytes = 0
        self._live_storages = WeakIdKeyDictionary()
        # each live storage's id in the trace (`tensors`), with the reference that tells when it
        # died
        self.storage_ids: dict[StorageWeakRef, tuple[int, StorageWeakRef]] = {}
        self.storages_seen = 0

    def part_peak(self) -> contextlib.AbstractContextManager:
        return self.memory_tracker.part_peak()

    def add_operation(self, operation: Operation) -> None:
        self.operations.append(operation)
        if self.memory_tracker is not None:
            self.operation_memory.append(self.memory_tracker.live_memory())

    @contextlib.contextmanager
    def unrecorded_sharding_propagation(self) -> Iterator[None]:
        propagate = ShardingPropagator._propagate_tensor_meta_non_cached

        def quiet(propagator, *args, **kwargs):
            self.is_propagating = True
            try:
                return propagate(propagator, *args, **kwargs)
            finally:
                self.is_propagating = False

        ShardingPropagator._propagate_tensor_meta_non_cached = quiet
        try:
            yield
        finally:
            ShardingPropagator._propagate_tensor_meta_non_cached = propagate

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # As in torch's `MemTracker`: a DTensor first runs as the operators on its local shard,
        # which come back here; so does a nested tensor, as the operators on its values and offsets.
        if DTensor in types or NestedTensor in types:
            return NotImplemented
        kwargs = kwargs or {}
        output, tensors = self._run(func, args, kwargs)
        if func is aten._local_scalar_dense.default:
            return output
        if not self.is_propagating and not self._is_outside_model():
            self._count_live(output, tensors)
        # below autograd (a nested tensor's own operators, `tolist` in them) a copy reaches the
        # modes as `to` itself
        if func._overloadpacket is aten.to:
            if output is args[0]:
                return output
            if _non_blocking(func, args, kwargs):
                kwargs = {**kwargs, "non_blocking": True}
            func = aten._to_copy.default
        # `torch.tensor(data, device=...)` copies its host data to the device and blocks, below the
        # modes: what reaches them is the lift of the copied tensor.
        if self._is_host_data_lift(func, output):
            self._record_compute(aten._to_copy.default, aten._to_copy, args, kwargs, output)
            self.synchronize((), "copy_to_device_sync")
            return output
        if self._is_passthrough(func, args, output):
            return output
        collective = fake_collectives.is_collective(func)
        packet = func._overloadpacket
        # A query such as `prim.device` returns no tensor and reads no data; an operator that
        # writes only into its `out=` arguments returns nothing yet moves their bytes; a registered
        # custom op's output may be an empty data dependency (vLLM's `unified_kv_cache_update`).
        if (
            not collective
            and not _tensor_bytes(output)
            and func._schema.returns
            and not get_custom_op_name(packet)
        ):
            return output
        self._wait_on_arguments((args, kwargs))
        self._record_operator(func, packet, args, kwargs, output, collective)
        return output

    def _run(self, func, args, kwargs) -> tuple:
        """`func`'s output, run outside the fake mode when it reads only real tensors, and the
        tensors it reads.

        A host read of a fake scalar, which FakeTensorMode refuses, takes the branch of a zero:
        the optimizer's gradient norm under its clip, the branch the profiled steps take. A real
        one (a framework's metadata) reads its value. Read off the device, it is a host sync."""
        if func is aten._local_scalar_dense.default:
            if args[0].device.type == self.device.type:
                self.synchronize(args, "item_sync")
            if isinstance(args[0], FakeTensor):
                return _zero_value(args[0].dtype), []
        # torch has no fake for it; a pinned tensor is a host copy
        if func is aten._pin_memory.default and isinstance(args[0], FakeTensor):
            func, args, kwargs = aten.clone.default, args[:1], {}
        tensors = [leaf for leaf in tree_leaves((args, kwargs)) if isinstance(leaf, torch.Tensor)]
        with contextlib.ExitStack() as real:
            # A meta tensor holds no data to read, so an op on one stays fake: placing a meta
            # model on the device (`Module.to_empty`) allocates nothing.
            if tensors and not any(
                isinstance(leaf, FakeTensor) or leaf.device.type == "meta" for leaf in tensors
            ):
                real.enter_context(unset_fake_temporarily())
            output = func(*args, **kwargs)
        return output, tensors

    def _is_host_data_lift(self, func, output) -> bool:
        """Whether `func` lifts host data copied to the block's device inside the model."""
        return (
            func._overloadpacket is aten.lift_fresh
            and not isinstance(output, FakeTensor)
            and not self.is_propagating
            and output.device.type == self.device.type
            and not self._is_outside_model()
        )

    def _is_passthrough(self, func, args, output) -> bool:
        """Whether `func` is no rank's work (sharding propagation, a profiler marker, an ignored
        operator) or only a collective's wait or alias, handled here."""
        # A `record_function` marker is the profiler's, and no rank executes it.
        if self.is_propagating or func.namespace == "profiler":
            return True
        if func in fake_collectives.waits:
            self._wait_on_arguments(args)
            return True
        if func in fake_collectives.aliases:
            for launch in self._find_overlapping_launch_ids(args[0]):
                self._add_pending_launch(output, launch)
            return True
        return func in fake_collectives.ignored or func._overloadpacket in _ignored_operators

    def _record_operator(self, func, packet, args, kwargs, output, collective: bool) -> None:
        """Records `func` as a collective launch or a compute operator on the block's device, with
        the host sync of a blocking copy from the host; an operator off the device or outside
        the model is not recorded."""
        # an operator whose every output lies off the block's device runs there (a 0-d CPU tensor's
        # zero, filled on the host), no kernel on the block's device; the wait on what it reads
        # stays.
        if not collective and _is_off_device(output, self.device):
            self._record_off_device(func, packet, args, kwargs, output)
            return
        if self._is_outside_model():
            return
        if collective:
            self._launch(func, args, kwargs, output)
            return
        self._record_compute(func, packet, args, kwargs, output)
        if self._does_copy_to_device(func, packet, args, kwargs):
            self.synchronize((), "copy_to_device_sync")

    def _record_off_device(self, func, packet, args, kwargs, output) -> None:
        """A copy from the device to the host is the device's copy, and when it blocks the host's
        wait for it."""
        if (
            packet in _copies
            and _copy_source(func, args).device.type == self.device.type
            and not self._is_outside_model()
        ):
            self._record_compute(func, packet, args, kwargs, output)
            if not _non_blocking(func, args, kwargs):
                self.synchronize((), "copy_to_host_sync")

    def _does_copy_to_device(self, func, packet, args, kwargs) -> bool:
        """Whether `func` is a blocking copy from the host to the block's device."""
        return (
            packet in _copies
            and _is_off_device(_copy_source(func, args), self.device)
            and not _non_blocking(func, args, kwargs)
        )

    def _count_live(self, output, inputs) -> None:
        """Each new storage of `output` over 1 MiB on the block's device counted live until it is
        freed or resized to 0; one its operator's `inputs` already hold (a view, an in-place write,
        a detach) was not allocated by it.
        """
        held = {StorageWeakRef(tensor.untyped_storage()) for tensor in inputs}
        for leaf in tree_leaves(output):
            if not isinstance(leaf, torch.Tensor) or leaf.device.type != self.device.type:
                continue
            storage = leaf.untyped_storage()
            size = math.ceil(storage.nbytes() / cuda_block_bytes) * cuda_block_bytes
            if (
                size <= small_pool_bytes
                or storage in self._live_storages
                or StorageWeakRef(storage) in held
            ):
                continue
            self._live_storages[storage] = weakref.ref(
                storage, functools.partial(self._uncount_live, size)
            )
            self.live_bytes += size
            self.live_peak_bytes = max(self.live_peak_bytes, self.live_bytes)

    def _uncount_live(self, size: int, _reference) -> None:
        self.live_bytes -= size

    @contextlib.contextmanager
    def uncounted_resizes(self) -> Iterator[None]:
        """A counted storage resized to 0 (a recompute backward frees a checkpoint's inputs so)
        leaves the live count as the allocator frees its block; dropping its entry drops the
        reference that would uncount it again.
        """
        resize = torch.UntypedStorage.resize_

        def resized(storage, size):
            if size == 0 and storage in self._live_storages:
                self.live_bytes -= math.ceil(storage.nbytes() / cuda_block_bytes) * cuda_block_bytes
                del self._live_storages[storage]
            return resize(storage, size)

        torch.UntypedStorage.resize_ = resized
        try:
            yield
        finally:
            torch.UntypedStorage.resize_ = resize

    def _record_compute(self, func, packet, args, kwargs, output) -> None:
        op_name = get_custom_op_name(packet)
        if op_name:
            recorded = call_arguments(args, kwargs, func._schema)
            flops = calculate_recorded_call_flops(op_name, recorded)
            identity = {"op_name": op_name, "arguments": recorded}
        else:
            flops = calculate_op_flops(func, args, kwargs)
            if packet in _copies:
                features = _copy_features(func, args, output)
            elif packet in _reductions:
                features = (("input_element_bytes", args[0].element_size()),)
            elif packet in _fills:
                features = (("element_bytes", args[0].element_size()),)
            else:
                features = (("element_bytes", _element_bytes((args, kwargs, output))),)
            # an aten op's call as made, which a replay runs on seeded values: reading a real
            # tensor's would synchronize the trace at every op
            arguments = call_arguments(args, kwargs, should_read_values=False)
            identity = {"features": features, "arguments": arguments}
        pointwise = packet in _pointwise_copies or (
            torch.Tag.pointwise in func.tags and not func._schema.is_mutable
        )
        self.add_operation(
            Operation(
                name=func.__name__,
                flops=int(flops),
                bytes=_calculate_moved_bytes(func, packet, args, kwargs, output, _tensor_bytes),
                shapes=_tensor_shapes((args, _read_keywords(func, kwargs)))
                + _tensor_shapes(output),
                output_shapes=_tensor_shapes(output),
                reads=self.tensors((args, kwargs)),
                writes=self.tensors(output),
                pointwise=pointwise,
                **identity,
                **self._attribution(),
            )
        )

    def synchronize(self, values, name: str) -> None:
        """The host waits for the device: after the collectives `values` read, one host sync named
        for its cause."""
        if self.is_propagating:
            return
        self._wait_on_arguments(values)
        if self._is_outside_model():
            return
        self.add_operation(Operation(name=name, host_sync=True, **self._attribution()))

    def tensors(self, values) -> tuple[tuple[int, int, int], ...]:
        """Each tensor in `values` as (its storage's id in the trace, its offset, the bytes it
        touches); a storage allocated where a dead one was gets a new id."""
        tensors = []
        for leaf in tree_leaves(values):
            if not isinstance(leaf, torch.Tensor):
                continue
            storage = StorageWeakRef(leaf.untyped_storage())
            held = self.storage_ids.get(storage)
            if held is None or held[1].expired():
                held = (self.storages_seen, storage)
                self.storages_seen += 1
                self.storage_ids[storage] = held
            tensors.append((held[0], leaf.storage_offset(), _tensor_bytes(leaf)))
        return tuple(tensors)

    def _launch(self, func, args, kwargs, output) -> None:
        group_ranks = fake_collectives.group_ranks(func, args)
        # one rank moves no bytes, and the lowering refuses a collective of fewer than two
        if len(group_ranks) == 1:
            return
        launch_id = len(self.operations)
        self.add_operation(
            Operation(
                name=func._overloadpacket.__name__,
                collective=fake_collectives.kind(func),
                bytes=fake_collectives.buffer_bytes(func, args, kwargs, output),
                group_ranks=group_ranks,
                reads=self.tensors((args, kwargs)),
                writes=self.tensors(output),
                launch_id=launch_id,
                **self._attribution(),
            )
        )
        if fake_collectives.does_wait_at_once(func, args, kwargs):
            self._append_wait(launch_id)
            return
        # A c10d collective writes into its first argument; a functional one returns its output.
        written = (args[0], output) if func.namespace == "c10d" else output
        for leaf in tree_leaves(written):
            if isinstance(leaf, torch.Tensor):
                self._add_pending_launch(leaf, launch_id)

    def _add_pending_launch(self, tensor: torch.Tensor, launch_id: int) -> None:
        """The launch `launch_id` pending on `tensor`'s byte range, beside any earlier launch
        on its storage."""
        self.pending.setdefault(StorageWeakRef(tensor.untyped_storage()), []).append(
            _PendingLaunch(tensor, _ByteRange.from_tensor(tensor), launch_id)
        )

    def _find_overlapping_launch_ids(self, tensor: torch.Tensor) -> set[int]:
        """The id of each pending launch whose byte range overlaps `tensor`'s in its storage."""
        read = _ByteRange.from_tensor(tensor)
        return {
            pending.launch_id
            for pending in self.pending.get(StorageWeakRef(tensor.untyped_storage()), ())
            if pending.byte_range.does_overlap(read)
        }

    def _is_outside_model(self) -> bool:
        return (
            not self.scope
            and not self.framework
            and len(self.modules.parents) == 1
            and not self.accumulating
        )

    def _attribution(self) -> dict:
        called = {"live_peak_bytes": max(self.live_peak_bytes, self.live_bytes)}
        self.live_peak_bytes = 0
        if self.host_call:
            called.update(
                host_call=self.host_call,
                host_engine=self.host_engine,
                host_call_start=not self.has_host_call_started,
            )
            self.has_host_call_started = True
        if self.scope:
            return {"module": self.scope, "backward": False, "fused": self.region, **called}
        innermost = self.accumulating or max(
            sorted(self.modules.parents), key=lambda name: name.count(".")
        )
        if self.framework and len(self.modules.parents) == 1 and not self.accumulating:
            innermost = self.framework
        return {
            "module": innermost,
            "backward": self.modules.is_bw,
            "recomputed": self.modules.recomputing > 0,
            "fused": self.region,
            **called,
        }

    def follow_parameters(self, module: torch.nn.Module, inputs) -> None:
        """A module forward pre-hook: each of the module's own parameters, on its first forward,
        gets hooks on its AccumulateGrad node naming the module as `accumulating` while the node and
        its hooks run."""
        for parameter in module.parameters(recurse=False):
            if not parameter.requires_grad or id(parameter) in self._parameter_hooks:
                continue
            try:
                with torch.enable_grad():
                    node = parameter.view_as(parameter).grad_fn.next_functions[0][0]
            except RuntimeError:
                # torch refuses the view of one DTensor parameter, torchtitan's token embedding
                # under FSDP with tensor parallelism; its accumulation keeps the innermost
                # module's name.
                continue
            owner = self.modules._get_mod_name(module)
            # the node is held with its hooks: torch keeps a parameter's AccumulateGrad node only
            # while something does
            self._parameter_hooks[id(parameter)] = (
                node,
                node.register_prehook(
                    lambda grads, owner=owner: setattr(self, "accumulating", owner)
                ),
                node.register_hook(
                    lambda grad_inputs, grad_outputs: setattr(self, "accumulating", "")
                ),
            )

    def _wait_on_arguments(self, values) -> None:
        """Wait, in issue order, on each pending collective whose output's byte range a tensor in
        `values` overlaps."""
        launches = set()
        for leaf in tree_leaves(values):
            if isinstance(leaf, torch.Tensor):
                launches |= self._find_overlapping_launch_ids(leaf)
        for launch in sorted(launches):
            self._append_wait(launch)

    def _append_wait(self, launch_id: int) -> None:
        self.pending = {
            storage: kept
            for storage, launches in self.pending.items()
            if (kept := [pending for pending in launches if pending.launch_id != launch_id])
        }
        # the wait runs in its collective's pass: a backward collective's wait issues backward time
        self.add_operation(
            Operation(
                name=f"{self.operations[launch_id].name}_wait",
                waited_launch_id=launch_id,
                backward=self.operations[launch_id].backward,
            )
        )

    def pending_launch_ids(self) -> list[int]:
        """The id of each launch not yet waited on, in issue order."""
        return sorted(
            {pending.launch_id for launches in self.pending.values() for pending in launches}
        )

    def wait_pending(self) -> None:
        for launch in self.pending_launch_ids():
            self._append_wait(launch)

    def close(self) -> None:
        """A launch nothing read is waited on at the end of the rank; the region and parameter hooks
        come off."""
        self.wait_pending()
        for handle in self.region_hooks:
            handle.remove()
        self.region_hooks.clear()
        for _, *handles in self._parameter_hooks.values():
            for handle in handles:
                handle.remove()
        self._parameter_hooks.clear()


@dataclass
class Trace:
    """What one block recorded; `op_graph` spells it as the `OpGraph` UltraSim lowers."""

    world_size: int
    operations: list[Operation]
    # the most the block's device held at one instant, all the block ran among it, an unrecorded
    # warm-up included; empty for a symbolic recording, which keeps operations only
    peak_memory: PeakMemory = field(default_factory=lambda: PeakMemory({}))
    # what the block's device held while each operation ran, its outputs among it, one an operation;
    # empty for a symbolic recording
    operation_memory: list[PeakMemory] = field(default_factory=list)
    # a training micro-batch's mini-batch parts, each recorded by `scope`, by name
    scopes: dict[str, "Trace"] = field(default_factory=dict)
    # a training micro-batch's live large-pool bytes at its end (`live_bytes`), before its
    # mini-batch parts
    live_end_bytes: int = 0

    def op_graph(
        self,
        durations_ns: list[int],
        host_ns: list[int],
        split_bytes: dict[int, tuple[int, ...]],
    ) -> OpGraphBytes:
        """Every rank's operations as one `OpGraph`: each compute operation lasting its entry of
        `durations_ns` (one an operation; a collective's and a wait's are not read); each
        operation's entry of `host_ns` (one an operation) is the host's time to issue it, a host
        operation of its own where above 0; a collective whose index is in `split_bytes` carries
        that row-major peers x peers matrix, the same on every rank."""
        self._check_launch_links()
        world = RankBlock(0, self.world_size)
        groups = {
            operation.group_ranks: _translates(operation.group_ranks, world)
            for operation in self.operations
            if operation.collective is not None
        }
        builder = OpGraphBuilder(self.world_size)
        calls = _add_calls(builder, self.operations, groups, split_bytes)
        for rank in range(self.world_size):
            _add_rank_operations(
                RankLanes(builder, rank),
                self.operations,
                range(len(self.operations)),
                groups,
                calls,
                durations_ns,
                host_ns,
            )
        return builder.build()

    def _check_launch_links(self) -> None:
        """Refuse a launch id used twice and a wait whose id no earlier launch holds."""
        launch_ids: set[int] = set()
        for position, operation in enumerate(self.operations):
            if operation.launch_id is not None:
                if operation.launch_id in launch_ids:
                    raise ValueError(
                        f"launch id {operation.launch_id} of operation {position} "
                        f"({operation.name}) is used twice"
                    )
                launch_ids.add(operation.launch_id)
            waited = operation.waited_launch_id
            if waited is not None and waited not in launch_ids:
                raise ValueError(
                    f"operation {position} ({operation.name}) waits launch id "
                    f"{waited}, which no earlier launch holds"
                )

    def __str__(self) -> str:
        compute = [
            operation
            for operation in self.operations
            if operation.collective is None
            and operation.waited_launch_id is None
            and not operation.host_sync
        ]
        collectives = [
            operation for operation in self.operations if operation.collective is not None
        ]
        lines = [
            f"{len(compute)} compute operations, "
            f"{sum(operation.flops for operation in compute) / 1e9:.1f} GFLOP; "
            f"{len(collectives)} collectives across {self.world_size} ranks"
        ]
        alike = collections.Counter(
            (operation.name, operation.group_ranks, operation.bytes) for operation in collectives
        )
        lines += [
            f"  {count} x {name} over ranks {list(group)}: {size / 2**20:.1f} MiB"
            for (name, group, size), count in alike.items()
        ]
        return "\n".join(lines)


class RankBlock(NamedTuple):
    """The contiguous ranks that run one recording: the world, or one pipeline stage's share of
    it. The recording is of the block's first rank."""

    first_rank: int
    size: int

    @property
    def ranks(self) -> range:
        return range(self.first_rank, self.first_rank + self.size)


def _translates(group: tuple[int, ...], block: RankBlock) -> dict[int, tuple[int, ...]]:
    """Each rank's group in the partition of `block` into translates of `group`, which its first
    rank recorded: how an SPMD block lays out its tensor-, data- and expert-parallel groups."""
    by_rank: dict[int, tuple[int, ...]] = {}
    for base in block.ranks:
        if base in by_rank:
            continue
        translate = tuple(rank - block.first_rank + base for rank in group)
        if any(rank not in block.ranks or rank in by_rank for rank in translate):
            raise ValueError(
                f"the {block.size} ranks from rank {block.first_rank} are not a partition into "
                f"translates of the group {list(group)}"
            )
        by_rank.update(dict.fromkeys(translate, translate))
    return by_rank


# The lanes of one rank: the stream runs compute and rejoins at a wait; each communicator is a
# lane above it; the host issues on a CPU lane.
_STREAM = HardwareResource(HardwareKind.GPU, 0)
_HOST = HardwareResource(HardwareKind.CPU, 0)


@dataclass
class RankLanes:
    """The lanes of `rank` while its operations are added to `builder` in issue order. The next
    operation of the stream follows the positions `stream`, and every compute and launch the
    positions `host` too, the host's latest operation; `launch_id_to_position` holds the
    collective launches added so far."""

    builder: OpGraphBuilder
    rank: int
    stream: list[int] = field(default_factory=list)
    host: list[int] = field(default_factory=list)
    launch_id_to_position: dict[int, int] = field(default_factory=dict)
    _communicator_to_lane: dict[Hashable, HardwareResource] = field(default_factory=dict)

    @property
    def issue_predecessors(self) -> list[int]:
        """What a compute or a launch issued now is after."""
        return sorted({*self.stream, *self.host})

    def get_communicator_lane(self, communicator: Hashable) -> HardwareResource:
        """The lane of `communicator`, a new one above the stream at its first launch."""
        return self._communicator_to_lane.setdefault(
            communicator,
            HardwareResource(HardwareKind.GPU, len(self._communicator_to_lane) + 1),
        )

    def add_host_issue(self, name: str, issue_ns: int) -> list[int]:
        """The host operation that issues the operation `name`, where its time is above 0: its
        position, or none."""
        if issue_ns <= 0:
            return []
        self.host = [self.builder.add_compute(self.rank, f"{name}:host", _HOST, issue_ns)]
        return self.host

    def add_host_sync(self, name: str, sync_ns: int) -> None:
        """The host waits for the stream's work so far."""
        self.host = [self.builder.add_compute(self.rank, name, _HOST, sync_ns, after=self.stream)]

    def add_launch_wait(self, name: str, launch: int, issued: Iterable[int] = ()) -> None:
        """The stream waits for the launch at position `launch`, after the host operations
        `issued`."""
        self.stream = [
            self.builder.add_wait(
                self.rank, name, _STREAM, [launch], after=sorted({*self.stream, launch, *issued})
            )
        ]


def _add_calls(
    builder: OpGraphBuilder,
    operations: Sequence[Operation],
    groups: dict[tuple[int, ...], dict[int, tuple[int, ...]]],
    split_bytes: dict[int, tuple[int, ...]],
) -> dict[tuple[int, tuple[int, ...]], int]:
    """(operation index, group) -> its call: one call a collective operation and translate of its
    group, every rank of that translate launching it. `groups` holds each recorded group's
    translates in the ranks that run `operations` (`_translates`); a collective whose group it
    lacks is left to the caller."""
    calls = {}
    for index, operation in enumerate(operations):
        if operation.collective is None or operation.group_ranks not in groups:
            continue
        for group in dict.fromkeys(groups[operation.group_ranks].values()):
            calls[index, group] = builder.add_collective(
                operation.collective,
                operation.bytes,
                group,
                split_bytes=split_bytes.get(index, ()),
            )
    return calls


def _add_rank_operations(
    lanes: RankLanes,
    operations: Sequence[Operation],
    indices: range,
    groups: dict[tuple[int, ...], dict[int, tuple[int, ...]]],
    calls: dict[tuple[int, tuple[int, ...]], int],
    durations_ns: Sequence[int],
    host_ns: Sequence[int],
) -> None:
    """The operations at `indices` of one rank's `operations`, added to its `lanes` after what they
    hold. Compute and waits are on the stream, which a wait rejoins; each
    communicator runs its launches in order on a lane of its own (NCCL's one queue a
    communicator), so a launch whose communicator has an earlier launch in flight starts when that
    one ends, and the stream does not wait for it. The host issues every operation in order on its
    own lane: an operation with a host time takes a host operation of that time, and every compute
    and launch is after the latest host operation. A host sync is itself a host operation, after
    the stream's work so far; what follows it waits for it through the host. A wait with a host
    time is after its host operation, but the host does not wait for the collective."""
    builder, rank = lanes.builder, lanes.rank
    for index in indices:
        operation = operations[index]
        name = f"{index}_{operation.name}"
        if operation.host_sync:
            lanes.add_host_sync(name, host_ns[index])
            continue
        issued = lanes.add_host_issue(name, host_ns[index])
        if operation.waited_launch_id is not None:
            launch = lanes.launch_id_to_position[operation.waited_launch_id]
            lanes.add_launch_wait(name, launch, issued)
        elif operation.collective is not None:
            group = groups[operation.group_ranks][rank]
            lanes.launch_id_to_position[operation.launch_id] = builder.add_launch(
                rank,
                name,
                lanes.get_communicator_lane(group),
                calls[index, group],
                after=lanes.issue_predecessors,
            )
        else:
            lanes.stream = [
                builder.add_compute(
                    rank, name, _STREAM, durations_ns[index], after=lanes.issue_predecessors
                )
            ]


@contextlib.contextmanager
def _fake_parameters(
    model: torch.nn.Module | None, fake_mode: FakeTensorMode, device: torch.device
) -> Iterator[None]:
    """`model` with a fake tensor on `device` in place of each parameter and buffer, so tracing
    allocates no weight; its own tensors are put back after."""

    def fake(tensor: torch.Tensor) -> torch.Tensor:
        with fake_mode:
            return torch.empty_strided(
                tuple(tensor.shape), tuple(tensor.stride()), dtype=tensor.dtype, device=device
            )

    held = []
    for module in model.modules() if model is not None else ():
        held.append((module, module._parameters, module._buffers))
        module._parameters = {
            name: (
                None
                if value is None
                else torch.nn.Parameter(fake(value), requires_grad=value.requires_grad)
            )
            for name, value in module._parameters.items()
        }
        module._buffers = {
            name: None if value is None else fake(value) for name, value in module._buffers.items()
        }
    try:
        yield
    finally:
        for module, parameters, buffers in held:
            module._parameters, module._buffers = parameters, buffers


@contextlib.contextmanager
def record(
    *,
    world_size: int,
    rank: int = 0,
    model: torch.nn.Module | None = None,
    device: torch.device | str = "cpu",
) -> Iterator[Trace]:
    """Record the block's forward, and its backward when it runs one, as rank `rank` of a
    `world_size`-rank SPMD workload.

    `model`, built outside the block (on the meta device), runs on fake tensors on `device`,
    which is where the block's inputs are made and what `workload.peak_memory` is of, set when the
    block ends. A kernel a fake tensor cannot run is recorded and skipped (`fakify`), so a
    library that holds one is imported before the block.
    """
    workload = Trace(world_size, [])
    caller_mode = active_fake_mode()
    fake_mode = caller_mode or FakeTensorMode(allow_non_fake_inputs=True)
    modules = _Modules()
    memory_tracker = MemoryTracker(modules, torch.device(device))
    recorder = _Recorder(workload.operations, modules, torch.device(device), memory_tracker)
    recorder.operation_memory = workload.operation_memory
    with contextlib.ExitStack() as stack:
        stack.enter_context(fakify())
        stack.enter_context(fake_collectives.fake_process_group(world_size, rank))
        stack.enter_context(fake_collectives.deferred_functional_waits())
        stack.enter_context(fake_collectives.replicated_objects())
        stack.enter_context(_fake_parameters(model, fake_mode, torch.device(device)))
        memory_tracker.track_external(model)
        if caller_mode is None:
            stack.enter_context(fake_mode)
        stack.enter_context(modules)
        # after the tracker's own hooks, so a module is named before its parameters are followed
        stack.callback(
            torch.nn.modules.module.register_module_forward_pre_hook(
                recorder.follow_parameters
            ).remove
        )
        stack.enter_context(memory_tracker)
        stack.enter_context(recorder)
        stack.enter_context(recorder.unrecorded_sharding_propagation())
        stack.enter_context(recorder.uncounted_resizes())
        stack.enter_context(synchronizations())
        yield workload
    recorder.close()
    workload.peak_memory = memory_tracker.peak_memory()


BLOCK_MODULE = "block"


class Tracing:
    """`ultrasim.trace`'s object. As a `with` block it yields an empty `Traces` and fills it on
    exit; as a decorator each call of the step records it anew and returns a new `Traces`. On exit
    `pricer` (`ultrasim.Pricer`) gives each operation that launches a GPU kernel its device time:
    the caller's, or when None the built-in GPU pricing (`operator_cost.GpuPricer`), which reads the
    machine's profiling tables in the eager `kernel_only` mode and estimates an op call they lack.
    Whichever it is, each operation takes its host issue time from the machine's host profile, a row
    it lacks estimated, and the memory report is the machine's; the config is the machine cut to
    `gpus`, the first `world_size` GPUs when unset. `Traces.pricing` records how the times were
    priced. A recording with a compiled region (`compiled_regions`) is refused.

    `is_block_code_recorded`: whether the block's operations outside any module are recorded, under
    the module `BLOCK_MODULE` (`framework_code`). True for a caller's own step, all of which is the
    workload; false for a block that also holds a framework's setup."""

    def __init__(
        self,
        machine,
        world_size: int,
        rank: int,
        model: torch.nn.Module | None,
        device: torch.device | str,
        gpus=None,
        pricer=None,
        *,
        is_block_code_recorded: bool,
    ) -> None:
        from ultrasim.engine.config.sim_config import SimConfig

        config = machine.sim_config(range(world_size) if gpus is None else gpus)
        self.machine = machine
        self.pricer = pricer
        self.is_block_code_recorded = is_block_code_recorded
        self.gpu = next(
            node["gpu_type"]
            for node in config["machine"]["topology"]["nodes"]
            if node["type"] == "gpu"
        )
        self.config = SimConfig.from_dict(config, machine.path / "machine.json")
        self.recorded = functools.partial(
            record, world_size=world_size, rank=rank, model=model, device=device
        )

    def __enter__(self):
        from ultrasim.engine import Traces

        with contextlib.ExitStack() as block:
            self.recording = block.enter_context(self.recorded())
            if self.is_block_code_recorded:
                block.enter_context(framework_code(BLOCK_MODULE))
            self.block = block.pop_all()
        self.traces = Traces(None, None)
        return self.traces

    def __exit__(self, kind, error, traceback) -> bool:
        # a refusal from `_fill` leaves the Traces raised too
        self.traces.raised = True
        suppressed = self.block.__exit__(kind, error, traceback)
        if kind is None:
            self._fill(self.traces, self.recording)
            self.traces.raised = False
        return suppressed

    def __call__(self, step):
        @functools.wraps(step)
        def traced(*arguments, **keywords):
            with self as traces:
                step(*arguments, **keywords)
            return traces

        return traced

    def _fill(self, traces, recording: Trace) -> None:
        from ultrasim.frontend.compute_modeling.pricing import build_pricing_report
        from ultrasim.frontend.memory import format_memory_section, report_memory
        from ultrasim.frontend.memory.scratch import calculate_peak_with_scratch
        from ultrasim.frontend.operator_cost import (
            GpuPricer,
            build_operation_op_calls,
            build_recording_pricer,
            calculate_host_ns,
            price_operations,
        )

        operations = recording.operations
        for index, operation in enumerate(operations):
            if operation.fused:
                raise NotImplementedError(
                    f"ultrasim.trace prices each operation alone, and operation {index} "
                    f"({operation.name}) is in the compiled region {operation.fused}, whose "
                    "operations are priced as one fused kernel"
                )
        machine = self.machine
        # built under a caller's pricer too: the memory report reads its scratch bytes
        recording_pricer = build_recording_pricer(machine, self.gpu)
        gpu_pricer = GpuPricer(recording_pricer)
        pricer = gpu_pricer if self.pricer is None else self.pricer
        host = machine.host_profile()
        calls = build_operation_op_calls(operations)
        device_ns, total_ms = price_operations(operations, calls, pricer)
        host_ns = calculate_host_ns(operations, calls, host)
        label_to_ms = gpu_pricer.label_to_ms if self.pricer is None else {"custom": total_ms}
        traces.workload = recording.op_graph(device_ns, host_ns, {})
        traces.config = self.config
        non_torch_bytes, is_non_torch_measured = machine.get_trainer_non_torch_bytes()
        peak_memory = calculate_peak_with_scratch(
            recording, recording_pricer.op_call_pricer, machine.workspace_bytes
        )
        traces.memory = report_memory(peak_memory, non_torch_bytes, machine.gpu_memory_bytes)
        traces.memory_section = format_memory_section(peak_memory, non_torch_bytes)
        traces.pricing = build_pricing_report(
            machine.is_calibrated,
            [recording_pricer],
            [host],
            label_to_ms,
            is_non_torch_measured,
        )
