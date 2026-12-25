# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A recording's operator cost: each operation's op call (`build_operation_op_calls`) priced on its
GPU (`OpCallPricer`) and its host-issue ns from the machine's host profile (`HostProfile`); a call
no profiled point prices is estimated (`OpCallPricer.price`), a host row the profile lacks too
(`HostProfile.row_ns`, `highest_issue_ns`).

    charged = cost(recording.operations, pricer, host, "kernel_only")
    op_graph = recording.op_graph(list(charged.device_ns), list(charged.host_ns), {})
"""

from __future__ import annotations

import collections
import dataclasses
import math
import numbers
import re
from collections.abc import Mapping
from dataclasses import dataclass

from ultrasim.frontend.compute_modeling import inductor
from ultrasim.frontend.compute_modeling.op_registry import get_op_class
from ultrasim.frontend.compute_modeling.pricer import Pricer
from ultrasim.frontend.compute_modeling.pricing import (
    OpCall,
    OpCallPricer,
    does_launch_gpu_kernel,
    format_op_call_key,
    get_op_call_key,
    get_op_directory_name,
    get_recorded_op_name,
)
from ultrasim.frontend.host_cost import kind_unit


@dataclass(frozen=True)
class OperatorCost:
    """A recording's operator cost, one entry an operation in `device_ns`, `host_ns` and
    `operation_kernels` (the kernels its op call launches); the device ms its op calls priced at
    each pricing label (`label_to_ms`), each call once, as one run of the operations charges
    them."""

    device_ns: tuple[int, ...]
    host_ns: tuple[int, ...]
    operation_kernels: tuple[float, ...]
    label_to_ms: Mapping[str, float]


@dataclass
class RecordingOpCallPricer:
    """Prices a recording's op calls on one GPU (`OpCallPricer`) at no request count: a training
    call's key is fixed by the experiment, so it is read as a point, except a call whose op names
    the tokens its key's token line is read at (`OpCall.tokens`, an op's `get_line_tokens`)."""

    op_call_pricer: OpCallPricer

    def price(self, op_call: OpCall, mode: str) -> tuple[float, int, str]:
        """(ms, kernels, pricing label) of `op_call` in `mode`."""
        return self.op_call_pricer.price(
            op_call.op_directory,
            format_op_call_key(op_call.key),
            op_call.tokens,
            0,
            op_call.flops,
            op_call.moved_bytes,
            mode,
        )


class GpuPricer:
    """The `Pricer` of the built-in GPU pricing, what `ultrasim.trace` uses when its caller passes
    none: a `RecordingOpCallPricer` asked for one operation's op call in the eager `kernel_only`
    mode. `label_to_ms` holds the ms it has returned at each pricing label, so one `GpuPricer`
    serves one recording. The recording holds no compiled region, whose operations share one op
    call."""

    def __init__(self, recording_pricer: RecordingOpCallPricer) -> None:
        self.recording_pricer = recording_pricer
        self.label_to_ms: dict[str, float] = collections.Counter()

    def price(self, operation) -> float:
        op_call = _build_op_call(operation, None)
        ms, _, pricing_label = self.recording_pricer.price(op_call, "kernel_only")
        self.label_to_ms[pricing_label] += ms
        return ms


def build_recording_pricer(profile, gpu: str) -> RecordingOpCallPricer:
    """The pricer of a recording on the machine `profile`'s GPU type `gpu`: the GPU's profiling
    table (`MachineProfile.list_profiling_runs`), else the default calibration's at its GPU's peaks
    (`machine_profile.list_default_calibration_runs`)."""
    from ultrasim.frontend.compute_modeling.pricing import ProfilingTable
    from ultrasim.machine_profile import (
        list_default_calibration_runs,
        read_default_calibration_accelerator,
    )

    runs = profile.list_profiling_runs(gpu)
    default_accelerator = None
    if not runs:
        runs, default_accelerator = (
            list_default_calibration_runs(),
            read_default_calibration_accelerator(),
        )
    table = ProfilingTable.from_run_directories(runs)
    return RecordingOpCallPricer(OpCallPricer(table, profile.accelerator(), default_accelerator))


def cost(
    operations,
    pricer: RecordingOpCallPricer,
    host,
    mode: str,
    hot_tokens: dict[int, dict[int, int]] | None = None,
    framework_issue: bool = False,
) -> OperatorCost:
    """`operations` charged on `pricer` in `mode` (each operation's op call, a grouped GEMM's at
    the MoE `hot_tokens`, `build_operation_op_calls`) and on the host profile `host`
    (`calculate_host_ns`; None: no host issue); a host row the profile lacks is estimated and
    recorded in `host.unmeasured`. `framework_issue`: each operation also issues its framework time
    (`framework_issue_ns`), as a training micro-batch's do."""
    calls = build_operation_op_calls(operations, hot_tokens)
    device_ns, operation_kernels, label_to_ms = _device_ns(operations, calls, pricer, mode)
    host_ns = [0] * len(operations)
    if host is not None:
        host_ns = calculate_host_ns(operations, calls, host)
        if framework_issue:
            host_ns = [
                ns + extra_ns
                for ns, extra_ns in zip(host_ns, framework_issue_ns(operations, host), strict=True)
            ]
    return OperatorCost(
        tuple(device_ns),
        tuple(host_ns),
        tuple(operation_kernels),
        label_to_ms,
    )


def price_transfer_ns(host, is_send: bool) -> int:
    """The host's ns to issue one point-to-point send or receive on the host profile `host` (None:
    no host issue), as the CUDA term `nccl_enqueue`. No framework operator issues a transfer, so it
    has no framework time."""
    if host is None:
        return 0
    return round(_HostCharge(host).cuda_unit("nccl_enqueue", "send" if is_send else "recv"))


def price_drain_ns(host) -> int:
    """The host's ns to wait for the whole device (`torch.cuda.synchronize`) on the host profile
    `host` (None: no host issue), once the device is idle."""
    if host is None:
        return 0
    return round(_HostCharge(host).cuda_unit("sync", "device"))


def framework_issue_ns(operations, host) -> list[int]:
    """Each operation's framework time on the host profile `host`, one entry an operation: the host
    time an eager training step spends between its operations' call rows (Megatron's modules and
    hooks, autograd's node dispatch), one call a traced operation by direction (`launch, megatron,
    framework_forward call`, `framework_backward call`; a recomputed forward runs in the
    backward)."""
    charge = _HostCharge(host)
    forward_ns = charge.issue("framework_forward")
    backward_ns = charge.issue("framework_backward")
    return [round(backward_ns if operation.backward else forward_ns) for operation in operations]


def build_operation_op_calls(
    operations, hot_tokens: dict[int, dict[int, int]] | None = None
) -> dict[int, OpCall]:
    """Each compute operation's op call, by its index: none for a call that launches no kernel
    (`does_launch_gpu_kernel`); a grouped GEMM's at its MoE layer's hot tokens (`hot_tokens`, its
    op's `get_call_at_hot_tokens`); each compiled region's call charged by Inductor's rule
    (`_fuse_compiled_regions`)."""
    calls = {}
    for index, operation in enumerate(operations):
        is_launch_or_wait = (
            operation.collective is not None or operation.waited_launch_id is not None
        )
        if is_launch_or_wait or operation.host_sync:
            continue
        if does_launch_gpu_kernel(operation):
            calls[index] = _build_op_call(operation, hot_tokens)
    _fuse_compiled_regions(operations, calls)
    return calls


def _build_op_call(operation, hot_tokens: dict[int, dict[int, int]] | None) -> OpCall:
    """One operation's op call: its op directory, key, flops and bytes, and what Inductor's rule
    reads of a compiled region's member."""
    from ultrasim.frontend.training.megatron.routing import decoder_layer_index

    op = get_op_class(get_recorded_op_name(operation))
    traced_to_hot_tokens = None
    if hot_tokens is not None and hasattr(op, "get_call_at_hot_tokens"):
        traced_to_hot_tokens = hot_tokens.get(decoder_layer_index(operation.module))
    flops, moved_bytes = operation.flops, operation.bytes
    if traced_to_hot_tokens:
        arguments, added_bytes = op.get_call_at_hot_tokens(
            *operation.arguments, traced_to_hot_tokens
        )
        operation = dataclasses.replace(operation, arguments=arguments)
        flops = op.calculate_flops(*arguments[0], **arguments[1])
        moved_bytes += added_bytes
    key = get_op_call_key(operation)
    if hasattr(op, "build_attention_parts"):
        key += op.build_attention_parts(*operation.arguments[0], **operation.arguments[1])
    return OpCall(
        get_op_directory_name(get_recorded_op_name(operation)),
        key,
        flops,
        moved_bytes,
        operation.module,
        reads=tuple(operation.reads),
        writes=tuple(operation.writes),
        pointwise_sources=inductor.pointwise_sources([operation]) if operation.fused else (),
        is_reduction=bool(operation.fused) and inductor.is_reduction_op(operation.name),
        output_elements=math.prod(operation.shapes[-1]) if operation.shapes else 0,
        tokens=op.get_line_tokens(*operation.arguments) if hasattr(op, "get_line_tokens") else 0,
    )


def _fuse_compiled_regions(operations, calls: dict[int, OpCall]) -> None:
    """Each compiled region's call (its operators tagged with one region in one direction, `fused`)
    charged by Inductor's rule (`inductor.fused_groups`): each fused group of its op calls between
    two extern calls (`inductor.is_extern`) one fused kernel over the fused group's boundary bytes
    on the fused group's first operation (no call when Inductor stores none of its writes,
    `inductor.inlined`), the fused group's others no call; an extern call keeps its own. Every call
    and collective after a fused group counts for the bytes it reads of the fused group's
    writes."""
    sequence = []
    positions = []
    call_id_to_region = {}
    for index, operation in enumerate(operations):
        op_call = calls.get(index)
        if op_call is None:
            if operation.collective is None:
                continue
            op_call = OpCall("collective", (), 0, 0, operation.module, reads=tuple(operation.reads))
        elif operation.fused and not inductor.is_extern(op_call):
            call_id_to_region[id(op_call)] = (operation.fused, operation.backward)
        sequence.append(op_call)
        positions.append(index)
    cursor = 0
    for members, moved_bytes in inductor.fused_groups(
        sequence, lambda op_call: call_id_to_region.get(id(op_call))
    ):
        if not isinstance(members, list):
            cursor += 1
            continue
        group = positions[cursor : cursor + len(members)]
        for index in group:
            del calls[index]
        if moved_bytes is not None:
            calls[group[0]] = inductor.build_fused_kernel(members, moved_bytes)
        cursor += len(members)


def _device_ns(operations, calls: dict[int, OpCall], pricer, mode: str):
    durations_ns = [0] * len(operations)
    operation_kernels = [0.0] * len(operations)
    label_to_ms: dict[str, float] = collections.Counter()
    for index, op_call in calls.items():
        ms, launched, pricing_label = pricer.price(op_call, mode)
        label_to_ms[pricing_label] += ms
        durations_ns[index] = round(ms * 1e6)
        operation_kernels[index] = launched
    return durations_ns, operation_kernels, dict(label_to_ms)


def price_operations(
    operations, calls: Mapping[int, OpCall], pricer: Pricer
) -> tuple[list[int], float]:
    """The device ns of each of `operations`, one entry an operation, and the sum of the ms
    `pricer` returned. It is asked about each operation that `calls` (`build_operation_op_calls`)
    holds an op call of, in order; any other has 0 ns. Raises `ValueError` for a returned value
    that is no finite real number of 0 or more, or is 2**64 ns or more."""
    device_ns = [0] * len(operations)
    total_ms = 0.0
    for index in sorted(calls):
        operation = operations[index]
        ms = pricer.price(operation)
        try:
            # the `OpGraph` holds a duration as a uint64 of ns
            is_time = isinstance(ms, numbers.Real) and 0 <= float(ms) * 1e6 < 2**64
        except OverflowError:  # an integer no float holds
            is_time = False
        if not is_time:
            raise ValueError(
                f"the pricer returned {ms!r} for operation {index} ({operation.name}); an "
                "operation's time is a finite number of milliseconds, 0 or more and under 2**64 ns"
            )
        # a NumPy scalar of low precision would round, or overflow, in the product with 1e6
        ms = float(ms)
        device_ns[index] = round(ms * 1e6)
        total_ms += ms
    return device_ns, total_ms


region_direction_to_mechanism = {
    ("bias_dropout_add_fused_train", False): "bias_dropout_add_fused_train",
    ("bias_dropout_add_fused_inference", False): "bias_dropout_add_fused_inference",
    ("weighted_swiglu", False): "weighted_swiglu",
    ("weighted_swiglu_back", True): "weighted_swiglu_back",
}
host_loops = ("main_gradient_cast", "model_parameter_copy")
sync_name_to_variant = {
    "item_sync": "item",
    "event_synchronize": "event",
    "copy_to_host_sync": "blocking_copy",
    "copy_to_device_sync": "blocking_copy",
}
framework_categories = {
    "microbatch_preparation_call": ("prepare_inputs", "micro-batch"),
    "tensordict_to_call": ("prepare_inputs", "micro-batch"),
    "tensordict_to_byte": ("prepare_inputs", "byte"),
    **{
        name: (category, kind_unit(name, unit))
        for name, (category, unit) in {
            "preprocess_thd_engine_call": ("prepare_inputs", "sample"),
            "preprocess_thd_engine_rolled_call": ("prepare_inputs", "sample"),
            "postprocess_thd_engine_call": ("process_outputs", "micro-batch"),
            "no_padding_2_padding_call": ("process_outputs", "micro-batch"),
            "tensordict_to_padded_tensor_call": ("process_outputs", "micro-batch"),
            "main_gradient_cast": ("optimizer_host", "tensor"),
            "model_parameter_copy": ("optimizer_host", "tensor"),
            "fused_adam_call": ("optimizer_host", "step"),
            "fused_adam_tensor": ("optimizer_host", "tensor"),
        }.items()
    },
}
sequence_call = re.compile(r"(\w+)_(\d+)_sequences")


def region_call_starts(operations) -> set[int]:
    """The index of each compiled-region call's first operator: a call is the trace's run of
    operators tagged with one region (`fused`) in one direction, a collective, a launch or a host
    sync inside it skipped."""
    starts = set()
    region_call = None
    for index, operation in enumerate(operations):
        is_launch_or_wait = (
            operation.collective is not None or operation.waited_launch_id is not None
        )
        if is_launch_or_wait or operation.host_sync:
            continue
        if not operation.fused:
            region_call = None
            continue
        if (operation.fused, operation.backward) != region_call:
            region_call = (operation.fused, operation.backward)
            starts.add(index)
    return starts


class _HostCharge:
    """The host profile's rows an operation is charged at; a row the profile lacks is estimated
    (`HostProfile.row_ns`, `HostProfile.cuda_ns`)."""

    def __init__(self, profile) -> None:
        self.profile = profile

    def unit(self, key: tuple) -> float:
        return self.profile.row_ns(key)

    def cuda_unit(self, term: str, variant: str) -> float:
        return self.profile.cuda_ns(term, variant)

    def issue(self, name: str) -> float:
        return self.unit(("launch", "megatron", f"{name} call"))

    def category(self, framework: str, name: str, count: int = 1) -> float:
        """A framework call's row by its category (`framework_categories`); a call no category
        holds is priced at the highest row of a framework call, erring slow."""
        sequences = sequence_call.fullmatch(name)
        if sequences is not None:
            name = sequences.group(1)
        if name not in framework_categories:
            self.profile.unmeasured.add(f"host {framework} {name}")
            return count * max(
                self.unit((category_name, framework, unit_name))
                for category_name, unit_name in framework_categories.values()
            )
        category_name, unit_name = framework_categories[name]
        if sequences is not None and unit_name.endswith(" sample"):
            count *= int(sequences.group(2))
        return count * self.unit((category_name, framework, unit_name))


# the row every elementwise aten call's launch reads (`_get_issue_row`)
ELEMENTWISE_ISSUE_ROW = "elementwise"


def _get_issue_row(operation, is_backward_node: bool) -> tuple[str, int, int]:
    """The host profile row an operation's launch is charged at (`launch, megatron, <row> call`),
    the times it is charged, and the tensors it is charged for besides (`launch, megatron,
    tensor`): its op's (`get_host_issue`); an elementwise aten call's (`inductor.is_pointwise_op`)
    `elementwise` once, every one issuing one elementwise kernel through the same dispatch; else
    its op directory's once. A copy is elementwise only in name: its launch reads its own row, as
    its layout decides its kernel."""
    op_name = get_recorded_op_name(operation)
    op = get_op_class(op_name)
    directory = get_op_directory_name(op_name)
    if hasattr(op, "get_host_issue"):
        return op.get_host_issue(directory, *operation.arguments, is_backward_node)
    if (
        not operation.op_name
        and inductor.is_pointwise_op(operation.name)
        and not _is_copy(operation)
    ):
        return ELEMENTWISE_ISSUE_ROW, 1, 0
    return directory, 1, 0


def spanned_operations(operations) -> set[int]:
    """The operations a span charges nothing (an op's `host_span_end`: the op whose call ends one
    host call that launches several, TE's `moe_permute`): after a forward call whose op names a span
    end, every operation up to and with that op's next forward call, collectives included; a span
    that never ends charges its operations as they are."""
    spanned = set()
    start = None
    for index, operation in enumerate(operations):
        is_backward_node = operation.backward and not operation.recomputed
        if operation.collective is not None or operation.waited_launch_id is not None:
            op_name = ""
        else:
            op_name = get_recorded_op_name(operation)
        if start is not None:
            end, first = start
            if op_name == end and not is_backward_node:
                spanned.update(range(first + 1, index + 1))
                start = None
            continue
        end = getattr(get_op_class(op_name), "host_span_end", None) if op_name else None
        if end is not None and not is_backward_node:
            start = (end, index)
    return spanned


def calculate_host_ns(operations, calls: dict[int, OpCall], profile) -> list[int]:
    """The host's time to issue each of `operations`, one entry an operation, from the host profile
    `profile` and their op calls `calls` (`build_operation_op_calls`)."""
    region_starts = region_call_starts(operations)
    spanned = spanned_operations(operations)
    charge = _HostCharge(profile)
    issue_ns = [0] * len(operations)
    has_backward_started = False
    framework_calls = framework_call_charges(operations)
    for index, operation in enumerate(operations):
        if operation.waited_launch_id is not None or index in spanned:
            continue
        if operation.backward and not has_backward_started:
            has_backward_started = True
            issue_ns[index] += round(charge.issue("autograd_pass_start"))
        if index in framework_calls:
            issue_ns[index] += round(_framework_call_ns(charge, *framework_calls[index]))
        host_ns = _host_call_ns(charge, operation)
        if host_ns is not None:
            issue_ns[index] += round(host_ns)
            continue
        is_backward_node = operation.backward and not operation.recomputed
        if operation.fused:
            if index in region_starts:
                issue_ns[index] += round(_fused_region_ns(charge, operation, is_backward_node))
            continue
        if index in calls or dict(operation.features).get("contiguous"):
            # a contiguous copy launches no kernel, yet its host call is a copy's
            issue_ns[index] += round(_compute_ns(charge, operation, is_backward_node))
    return issue_ns


def _framework_call_ns(charge: _HostCharge, engine: str, call: str) -> float:
    """A framework call's charge; a `<call>_<bytes>_bytes` call adds its bytes' copy."""
    if call.endswith("_bytes"):
        mechanism, copied_bytes, _ = call.rsplit("_", 2)
        byte_mechanism = mechanism.removesuffix("_call") + "_byte"
        byte_ns = charge.category(engine, byte_mechanism, int(copied_bytes))
        return charge.category(engine, mechanism) + byte_ns
    return charge.category(engine, call)


def _is_copy(operation) -> bool:
    """Whether a call is a copy: the trace records a copy's layout (`tracing._copy_features`)."""
    return "strided" in dict(operation.features)


def _is_cast(operation) -> bool:
    """Whether a copy changes its element size (`tracing._copy_features`)."""
    features = dict(operation.features)
    return features.get("input_element_bytes", 0) != features.get("output_element_bytes", 0)


def _host_call_ns(charge: _HostCharge, operation) -> float | None:
    """A host operation's charge — a host call's member, a host sync, a host loop's cast, a
    `FusedAdam.step`, a collective's enqueue —, 0 when it is free; None when it is not one.
    `FusedAdam.step` is one call's row at its first operation and a tensor's row for each tensor
    its `multi_tensor_adam` launches step (`_get_issue_row`): the step loops over its parameters on
    the host."""
    if (
        operation.host_call
        and operation.host_call not in host_loops
        and operation.host_call != "fused_adam_call"
    ):
        return 0
    if operation.host_sync:
        variant = sync_name_to_variant.get(operation.name, operation.name)
        return charge.cuda_unit("sync", variant)
    if operation.host_call in host_loops:
        if does_launch_gpu_kernel(operation) and _is_cast(operation):
            return charge.category("megatron", operation.host_call)
        return 0
    if operation.host_call == "fused_adam_call":
        call_ns = charge.category("megatron", "fused_adam_call") if operation.host_call_start else 0
        _, _, tensors = _get_issue_row(operation, False)
        if tensors:
            call_ns += charge.category("megatron", "fused_adam_tensor", tensors)
        return call_ns
    if operation.collective is not None:
        kind = operation.collective.name.lower()
        return charge.cuda_unit("nccl_enqueue", kind)
    return None


def _fused_region_ns(charge: _HostCharge, operation, is_backward_node: bool) -> float:
    """A compiled-region call's charge, at its first operator; a region with no row of its own at
    the highest issue row of one kernel (`highest_issue_ns`), erring slow."""
    region = region_direction_to_mechanism.get((operation.fused, is_backward_node))
    if region is None:
        charge.profile.unmeasured.add(
            f"host {operation.fused} ({'backward' if is_backward_node else 'forward'})"
        )
        return highest_issue_ns(charge.profile)
    return charge.issue(region)


def _compute_ns(charge: _HostCharge, operation, is_backward_node: bool) -> float:
    """A compute call's launch charge: its issue row (`_get_issue_row`) times its count, and the
    tensor row for each tensor it is charged for; a call whose row the profile lacks at the highest
    issue row of one kernel (`highest_issue_ns`), erring slow."""
    row, count, tensors = _get_issue_row(operation, is_backward_node)
    key = ("launch", "megatron", f"{row} call")
    if not _has_row(charge.profile, key):
        charge.profile.unmeasured.add("host " + " ".join(key))
        issued = highest_issue_ns(charge.profile)
    else:
        issued = charge.unit(key)
    issued *= count
    if tensors:
        issued += charge.unit(("launch", "megatron", "tensor")) * tensors
    return issued


def _has_row(profile, key: tuple[str, str, str]) -> bool:
    """Whether the host profile or the default calibration's holds the row `key`."""
    default_host_profile = profile.default_host_profile
    return key in profile.values or (
        default_host_profile is not None and key in default_host_profile.values
    )


def highest_issue_ns(profile) -> float:
    """The highest launch row of an aten op (`launch, megatron, aten.<op> call`: one kernel a
    call), which a call with no row of its own is estimated at, erring slow; the default
    calibration's rows when the profile has none."""
    for values in (
        profile.values,
        profile.default_host_profile.values if profile.default_host_profile else {},
    ):
        rows = [
            value
            for (category, framework, unit), value in values.items()
            if (category, framework) == ("launch", "megatron")
            and unit.startswith("aten.")
            and unit.endswith(" call")
        ]
        if rows:
            return max(rows)
    raise LookupError("the host profile holds no launch row of an aten op")


def framework_call_charges(operations) -> dict[int, tuple[str, str]]:
    """Each framework call's (`host_call`, not a host loop or `FusedAdam.step`) charged operation,
    to its engine (`host_engine`) and name: the first after the call's last host sync, that sync
    when nothing of the call follows it, else the call's first."""
    charges = {}
    calls = []
    open_calls = {}
    for index, operation in enumerate(operations):
        name = operation.host_call
        if not name or name in host_loops or name == "fused_adam_call":
            continue
        if operation.host_call_start or name not in open_calls:
            open_calls[name] = []
            calls.append((name, open_calls[name]))
        open_calls[name].append(index)
    for name, indices in calls:
        syncs = [position for position, index in enumerate(indices) if operations[index].host_sync]
        position = 0
        if syncs:
            position = min(syncs[-1] + 1, len(indices) - 1)
        charges[indices[position]] = operations[indices[0]].host_engine, name
    return charges
