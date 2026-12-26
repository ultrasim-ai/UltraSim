# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`MSKEngine`: the launch of the phase engine and the timeline it returns; `LaunchSlot`: the whole
GPU or one green-context partition of it, kept open across programs.

A program's sim image is built by `build_sim_image`, in `libmsk.so`, into three memories, each
its own allocation; the kernel reads them through typed views the host places in constant memory,
and the program's results and counters come back in the SimResult.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import resource
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, assert_never

import numpy as np

from ultrasim.engine.config.device_protocol import (
    DCQCN_PROTOCOL,
    FABRIC_SWITCH,
    HOST_NIC,
    UNCONGESTED_PROTOCOL,
    TransportProtocol,
)
from ultrasim.engine.config.sim_config import SimConfig, only_configuration
from ultrasim.engine.kernel import kernelgen
from ultrasim.engine.kernel.compile import (
    KernelSpec,
    _write_record,
    compile_cubin,
    cubin_entry_name,
    cubin_record,
    refuse_spec_that_differs,
    spec_fields,
)
from ultrasim.engine.kernel.compile import target_sm as configured_target_sm
from ultrasim.engine.lowering.library import default_launch_mode
from ultrasim.engine.lowering.program_types import OperationKind, canonical_trace_hash

from .launching_process import connection_limit
from .sim_timeline import SemanticTrace, SimTimeline
from .slot_layout import (
    EqualPartitions,
    EqualSlots,
    GranuleFallback,
    GranuleSlots,
    ProcessSlots,
    SlotLayout,
    SplitRefused,
    partition_choice,
    whole_gpu_layout,
)

if TYPE_CHECKING:
    from ultrasim.engine.lowering.program import SimProgram


def program_protocol(program: SimProgram) -> TransportProtocol:
    """The transport protocol this program declares. A program with no congestion rule
    declares the uncongested one rather than none, so nothing else spells a name."""
    if program.congestion is None:
        return UNCONGESTED_PROTOCOL
    return program.congestion.protocol


class KernelUnavailableError(RuntimeError):
    """This machine or this launch shape cannot run the Mega simulation kernel."""


class KernelExecutionError(RuntimeError):
    """The Mega simulation kernel did not seal a complete result."""


class SlotTooSmallError(KernelUnavailableError):
    """A launch slot's sim image budget cuts a program's control pool or refuses its sim
    image, and a slot of a larger budget may hold it whole: the program goes to a slot of the
    largest budget instead."""


class DryRunEndError(Exception):
    """A dry run's answer for one program, raised in place of its launch: `does_fit` says whether
    the launch slot's sim image budget holds the program's sim image, and `detail` names the
    program and the bytes, or the refusal."""

    def __init__(self, does_fit: bool, detail: str) -> None:
        super().__init__(does_fit, detail)
        self.does_fit = does_fit
        self.detail = detail

    def __str__(self) -> str:
        return self.detail


class DeviceError(KernelExecutionError):
    """The GPU executes nothing more in this process: its context took an error every later call
    returns, or the process that held it ended."""


# The results after which the driver documents the context as unusable until its process ends.
_sticky_results = frozenset({700, 702, 710, 714, 715, 716, 717, 718, 719})


@dataclass(frozen=True)
class KernelQualification:
    target_sm: str
    device_name: str
    multiprocessor_count: int
    max_threads_per_block: int
    registers_per_thread: int
    shared_memory_bytes: int
    local_memory_bytes_per_thread: int
    cooperative_resident_blocks: int
    global_entry_count: int
    cooperative: bool


class _DeviceResource(ctypes.Structure):
    """`CUdevResource` (cuda.h): its kind, the driver's own bytes, then an SM resource's count."""

    _fields_ = [
        ("kind", ctypes.c_int),
        ("_internal", ctypes.c_ubyte * 92),
        ("sm_count", ctypes.c_uint),
        ("_beyond", ctypes.c_ubyte * 44),
    ]


class _Driver:
    def __init__(self) -> None:
        library = ctypes.util.find_library("cuda") or "libcuda.so.1"
        try:
            self.lib = ctypes.CDLL(library)
        except OSError as exc:
            raise KernelUnavailableError("the CUDA Driver is unavailable") from exc
        self._bind()
        self._declare_argtypes()

    def _function(self, *names: str):
        for name in names:
            function = getattr(self.lib, name, None)
            if function is not None:
                return function
        raise KernelUnavailableError(f"the CUDA Driver is missing {names[0]}")

    def _bind(self) -> None:
        self.init = self._function("cuInit")
        self.device_get = self._function("cuDeviceGet")
        self.device_uuid = self._function("cuDeviceGetUuid_v2", "cuDeviceGetUuid")
        self.device_name = self._function("cuDeviceGetName")
        self.device_attribute = self._function("cuDeviceGetAttribute")
        self.primary_context = self._function("cuDevicePrimaryCtxRetain")
        self.context_set = self._function("cuCtxSetCurrent")
        self.context_get = self._function("cuCtxGetCurrent")
        self.context_synchronize = self._function("cuCtxSynchronize")
        self.set_limit = self._function("cuCtxSetLimit")
        self.module_load = self._function("cuModuleLoadData")
        self.module_function = self._function("cuModuleGetFunction")
        self.module_global = self._function("cuModuleGetGlobal_v2", "cuModuleGetGlobal")
        self.function_attribute = self._function("cuFuncGetAttribute")
        self.occupancy = self._function("cuOccupancyMaxActiveBlocksPerMultiprocessor")
        self.mem_alloc = self._function("cuMemAlloc_v2", "cuMemAlloc")
        self.copy_to_device = self._function("cuMemcpyHtoD_v2", "cuMemcpyHtoD")
        self.copy_to_host = self._function("cuMemcpyDtoH_v2", "cuMemcpyDtoH")
        self.copy_to_device_async = self._function("cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync")
        self.memset_async = self._function("cuMemsetD8Async")
        self.copy_to_host_async = self._function("cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync")
        self.stream_create = self._function("cuStreamCreate")
        self.stream_synchronize = self._function("cuStreamSynchronize")
        self.stream_destroy = self._function("cuStreamDestroy_v2", "cuStreamDestroy")
        self.host_register = self._function("cuMemHostRegister_v2", "cuMemHostRegister")
        self.host_unregister = self._function("cuMemHostUnregister")
        self.event_create = self._function("cuEventCreate")
        self.event_record = self._function("cuEventRecord")
        self.event_synchronize = self._function("cuEventSynchronize")
        self.event_elapsed_time = self._function("cuEventElapsedTime")
        self.event_destroy = self._function("cuEventDestroy_v2", "cuEventDestroy")
        self.launch = self._function("cuLaunchCooperativeKernel")
        self.mem_free = self._function("cuMemFree_v2", "cuMemFree")
        self.mem_info = self._function("cuMemGetInfo_v2", "cuMemGetInfo")
        self.module_unload = self._function("cuModuleUnload")
        self.device_count = self._function("cuDeviceGetCount")
        self.can_access_peer = self._function("cuDeviceCanAccessPeer")
        self.peer_attribute = self._function("cuDeviceGetP2PAttribute")
        self.enable_peer_access = self._function("cuCtxEnablePeerAccess")

    def _declare_argtypes(self) -> None:
        self.device_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.device_name.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        self.device_attribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        self.device_uuid.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self.primary_context.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        self.context_set.argtypes = [ctypes.c_void_p]
        self.context_get.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.context_synchronize.argtypes = []
        self.set_limit.argtypes = [ctypes.c_int, ctypes.c_size_t]
        self.module_load.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.module_function.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.module_global.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.function_attribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.occupancy.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
        ]
        self.mem_alloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.mem_info.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.copy_to_device.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.copy_to_host.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.copy_to_device_async.argtypes = [
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        self.memset_async.argtypes = [
            ctypes.c_uint64,
            ctypes.c_ubyte,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        self.copy_to_host_async.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        self.stream_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self.stream_synchronize.argtypes = [ctypes.c_void_p]
        self.stream_destroy.argtypes = [ctypes.c_void_p]
        self.host_register.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        self.host_unregister.argtypes = [ctypes.c_void_p]
        self.event_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self.event_record.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.event_synchronize.argtypes = [ctypes.c_void_p]
        self.event_elapsed_time.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.event_destroy.argtypes = [ctypes.c_void_p]
        self.launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.mem_free.argtypes = [ctypes.c_uint64]
        self.module_unload.argtypes = [ctypes.c_void_p]
        self.device_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.can_access_peer.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        self.peer_attribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.enable_peer_access.argtypes = [ctypes.c_void_p, ctypes.c_uint]

    def bind_partitions(self) -> None:
        """Binds the green-context calls a GPU's split into partitions makes. They are bound only
        for that split: a driver before CUDA 12.5 has none of them, and executes whole-GPU slots."""
        resource_pointer = ctypes.POINTER(_DeviceResource)
        self.device_resource = self._function("cuDeviceGetDevResource")
        self.split_resource = self._function("cuDevSmResourceSplitByCount")
        self.resource_describe = self._function("cuDevResourceGenerateDesc")
        self.green_create = self._function("cuGreenCtxCreate")
        self.context_from_green = self._function("cuCtxFromGreenCtx")
        self.green_stream_create = self._function("cuGreenCtxStreamCreate")
        self.green_destroy = self._function("cuGreenCtxDestroy")
        self.device_resource.argtypes = [ctypes.c_int, resource_pointer, ctypes.c_int]
        self.split_resource.argtypes = [
            resource_pointer,
            ctypes.POINTER(ctypes.c_uint),
            resource_pointer,
            resource_pointer,
            ctypes.c_uint,
            ctypes.c_uint,
        ]
        self.resource_describe.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            resource_pointer,
            ctypes.c_uint,
        ]
        self.green_create.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        self.context_from_green.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.green_stream_create.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
        ]
        self.green_destroy.argtypes = [ctypes.c_void_p]

    def initialize(self) -> None:
        """`cuInit`. A driver that initializes no GPU is this machine's lack, not a kernel's
        failure, so its message says what a simulation needs."""
        result = self.init(0)
        if result != 0:
            raise KernelUnavailableError(
                f"the CUDA Driver initializes no GPU (cuInit result {result}): a simulation needs "
                "an NVIDIA GPU this process sees (CUDA_VISIBLE_DEVICES) and its driver"
            )

    @staticmethod
    def check(result: int, action: str) -> None:
        if result != 0:
            error = DeviceError if result in _sticky_results else KernelExecutionError
            raise error(f"CUDA Driver action {action} failed with result {result}")

    def attribute(self, device: int, attribute: int) -> int:
        value = ctypes.c_int()
        self.check(self.device_attribute(ctypes.byref(value), attribute, device), "attribute")
        return value.value

    def function_resource(self, function: ctypes.c_void_p, attribute: int) -> int:
        value = ctypes.c_int()
        self.check(
            self.function_attribute(ctypes.byref(value), attribute, function), "function attribute"
        )
        return value.value


class MSKEngine:
    """Lower a workload and run it on the device in one cooperative launch."""

    def __init__(
        self,
        cubin: Path | None = None,
        *,
        target_sm: str | None = None,
        profile: bool = False,
    ) -> None:
        built_target_sm = configured_target_sm()
        if target_sm not in (None, built_target_sm):
            raise KernelUnavailableError(
                f"the kernel is built for {built_target_sm} (ULTRASIM_TARGET_SM), not {target_sm}"
            )
        self._cubin = cubin
        self._target_sm = built_target_sm
        self._profile = profile
        self.host_figures: dict = {}

    def simulate(self, program: SimProgram, config) -> SimTimeline:
        """The lowered program on the device.

        The configuration rides the seam for the reference, which reads its declared profile
        again when it exports a scenario; everything this engine reads of it the lowering has
        already folded into the program.
        """
        return self.execute(program)

    def execute(
        self,
        program: SimProgram,
        *,
        mode: str = default_launch_mode,
    ) -> SimTimeline:
        return execute_program(
            program,
            cubin=self._cubin,
            profile=self._profile,
            mode=mode,
            host_figures=self.host_figures,
        )


def execute_program(
    program,
    *,
    cubin: Path | None = None,
    profile: bool = False,
    mode: str = default_launch_mode,
    host_figures: dict | None = None,
) -> list[SimTimeline]:
    """One program in one launch, its timeline. `host_figures`, when given, takes what the launch
    cost the host beside its device time."""
    _refuse_congestion_rules_kernel_does_not_model(program)
    result = run_kernel(
        program, cubin=cubin, profile=profile, sections=_timeline_sections, mode=mode
    )
    if host_figures is not None:
        first = result
        host_figures.clear()
        host_figures.update(
            {
                name: first[name]
                for name in (
                    "mode",
                    "sim_image_seconds",
                    "upload_bytes",
                    "upload_seconds",
                    "download_bytes",
                    "reset_seconds",
                    "host_peak_rss_bytes",
                    "layer_bytes",
                )
            }
            | {"download_seconds": first["launches"][-1]["download_seconds"]}
        )
    return _timeline(program, result, profile)


# What the timeline is built from, beside the words `run_kernel` returns of its own.
_timeline_sections = (
    "result.operations.finish_ns",
    "result.packet_rtt_ns",
    "result.flows.start_ns",
    "result.flows.finish_ns",
    "result.flows.fct_ns",
)


def _refuse_congestion_rules_kernel_does_not_model(program: SimProgram) -> None:
    """Refuse a program that is not DCQCN over a lossless network.

    The kernel models no drop, so a program PFC does not keep lossless would answer where the
    reference drops and look like an answer; the configuration that does run is named here
    instead (CONTEXT, "Fail loudly, never default"). A program that moves no bytes, or moves
    them through no fabric switch, cannot drop and runs as it is; a program of registry modules
    alone declares its own rules.
    """
    if program.flow_count == 0:
        return
    if not {HOST_NIC.kind, FABRIC_SWITCH.kind} & set(program.node_device_kinds):
        return
    protocol = program_protocol(program)
    if protocol is not DCQCN_PROTOCOL:
        raise KernelUnavailableError(f"this program declares {protocol.name}; {only_configuration}")
    if FABRIC_SWITCH.kind not in program.node_device_kinds:
        return
    if not does_arm_pfc(program):
        raise KernelUnavailableError(f"this program arms no PFC; {only_configuration}")
    if program.ack_high_priority:
        raise KernelUnavailableError(
            "this program arms PFC and serves queue zero ahead of every queue pair at its "
            "switches; the pause frame's arrival rests on a reverse egress that carries no "
            "traffic of its own, which that queue would break"
        )


def does_arm_pfc(program: SimProgram) -> bool:
    """Whether this program arms PFC on any port."""
    memory = program.switch_memory
    return memory is not None and any(shift >= 0 for shift in memory.link_threshold_shift)


def layer_bytes(sim_image) -> dict[str, int]:
    """What each of the launch's three memories is allocated on the gpu; the initial images
    stay in the host's words."""
    from ultrasim.engine.lowering.library import memory_layers

    return {
        layer: int(sim_image.layers[layer][1] * sim_image.words.itemsize) for layer in memory_layers
    }


def _shortfall(sim_image, free_bytes: int, total_bytes: int) -> str | None:
    """Why this gpu cannot hold this mode's three allocations, or nothing where it can."""
    from ultrasim.engine.lowering.library import debug_only_sections

    wanted = layer_bytes(sim_image)
    needed = sum(wanted.values())
    if needed <= free_bytes:
        return None
    memories = ", ".join(f"{layer} {value:,} B" for layer, value in wanted.items())
    refusal = (
        f"a {sim_image.mode} launch wants {needed:,} bytes ({memories}) and the gpu has "
        f"{free_bytes:,} of {total_bytes:,} free: {needed - free_bytes:,} short"
    )
    charged: dict[str, int] = {}
    for name in debug_only_sections:
        words = sim_image.sections.get(name, (0, 0))[1]
        if words:
            charged[name] = int(words * sim_image.words.itemsize)
    if not charged:
        return refusal
    named = sorted(charged.items(), key=lambda pair: -pair[1])
    return refusal + (
        "; the arrays only this mode keeps are "
        + ", ".join(f"{name} {value:,} B" for name, value in named)
        + f", and dropping {named[0][0]} alone "
        + ("would fit" if needed - named[0][1] <= free_bytes else "would not fit")
    )


def _refuse_past_gpu(driver: _Driver, sim_image) -> tuple[int, int]:
    """Name the three allocations and the shortfall where this gpu cannot hold them, and
    answer what the gpu holds free and in total.

    The driver answers an allocation past its memory with a code and no figures, so the simulation
    is priced against what the gpu says it has free before anything is asked for.
    """
    free = ctypes.c_size_t()
    total = ctypes.c_size_t()
    driver.check(driver.mem_info(ctypes.byref(free), ctypes.byref(total)), "read device memory")
    refusal = _shortfall(sim_image, free.value, total.value)
    if refusal:
        raise KernelUnavailableError(refusal)
    return free.value, total.value


# `CU_LIMIT_STACK_SIZE`.
_stack_size_limit = 0


def _free_bytes(driver: _Driver) -> int:
    free = ctypes.c_size_t()
    total = ctypes.c_size_t()
    driver.check(driver.mem_info(ctypes.byref(free), ctypes.byref(total)), "read device memory")
    return free.value


def _load_cubins(driver: _Driver, cubins: list[Path], modules: list) -> tuple[list, int, int]:
    """Load each cubin into the current context, appending its module to `modules`, and set the
    stack to the largest local size their entries take, which the driver reserves at the call and
    a launch at or under it does not grow; answer the entries, the bytes the gpu then reports
    free, which are the sim image's budget, and the device bytes pinning one GiB of host words
    takes, which the driver takes at the pin, after the budget is read."""
    functions = []
    for cubin in cubins:
        module = ctypes.c_void_p()
        function = ctypes.c_void_p()
        buffer = ctypes.create_string_buffer(cubin.read_bytes())
        driver.check(driver.module_load(ctypes.byref(module), buffer), "load cubin")
        modules.append(module)
        driver.check(
            driver.module_function(
                ctypes.byref(function), module, cubin_entry_name(cubin).encode()
            ),
            "load entry",
        )
        functions.append(function)
    local_bytes = max(driver.function_resource(function, 3) for function in functions)
    driver.check(driver.set_limit(_stack_size_limit, local_bytes), "set the stack size")
    scratch = np.empty(1 << 30, dtype=np.uint8)
    unpinned_bytes = _free_bytes(driver)
    driver.check(driver.host_register(_host_at(scratch, 0), scratch.nbytes, 0), "pin a scratch GiB")
    pinned_bytes = _free_bytes(driver)
    driver.check(driver.host_unregister(_host_at(scratch, 0)), "unpin the scratch GiB")
    return functions, _free_bytes(driver), unpinned_bytes - pinned_bytes


def free_device_bytes(cubin: Path) -> tuple[int, int]:
    """The budget a simulation of `cubin` gets on gpu 0: what it reports free with the context up
    and the cubin loaded, and the device bytes pinning one GiB of host words takes."""
    driver = _Driver()
    driver.initialize()
    device = ctypes.c_int()
    driver.check(driver.device_get(ctypes.byref(device), 0), "get device")
    context = ctypes.c_void_p()
    driver.check(driver.primary_context(ctypes.byref(context), device.value), "retain context")
    driver.check(driver.context_set(context), "set context")
    modules = []
    try:
        _functions, free_bytes, pin_bytes_per_gib = _load_cubins(driver, [cubin], modules)
    finally:
        for module in modules:
            driver.module_unload(module)
    return free_bytes, pin_bytes_per_gib


def _timeline(
    program: SimProgram,
    result: dict,
    profile: bool = False,
) -> SimTimeline:
    """The launch's settled words as the timeline its callers read.

    A simulation is complete when the kernel sealed no failure and every operation and every
    flow came back settled; anything else is the stop and the words it left behind.
    """
    from ultrasim.engine.lowering.library import failure_names

    sections = result["sections"]
    finish = sections["result.operations.finish_ns"]
    flow_fct_ns = sections["result.flows.fct_ns"]
    unfinished = int((finish < 0).sum())
    transport_obligations = int((flow_fct_ns < 0).sum())
    failure = result["failure"]
    if failure or unfinished or transport_obligations:
        raise KernelExecutionError(
            f"the kernel sealed {failure_names.get(failure, failure) if failure else 'no failure'}"
            f" (detail {result['failure_detail']}) with {unfinished} of "
            f"{program.operation_count} operations and {transport_obligations} of "
            f"{program.flow_count} flows unsettled after {result['epochs']:,} epochs"
        )
    ranks = np.asarray(program.op_ranks, dtype=np.int64)
    # A rank with no operation at all finishes at zero.
    latest = np.where(np.bincount(ranks, minlength=program.world_size), -1, 0)
    np.maximum.at(latest, ranks, finish)
    # NVLS's virtual NICs are ranks past the world; they are not the program's.
    latest = latest[: program.world_size]
    # This kernel carries no semantic trace.
    trace = SemanticTrace(
        **{column: np.zeros(0, dtype=np.int64) for column in SemanticTrace.columns}
    )
    counters = {
        "profile": int(profile),
        "sim_kernel_launches": 1,
        "final_synchronizations": 1,
        "kernel_device_time_ns": result["kernel_device_time_ns"],
        "launch_grid_blocks": result["blocks"],
        "launch_block_threads": result["block_threads"],
        "epochs": result["epochs"],
        "transport_finish_ns": result["transport_finish_ns"],
        "transport_obligations": transport_obligations,
        **result["congestion"],
        **result["epoch"],
    }
    collective_times, compute_times = _operation_times(program, finish)
    return SimTimeline(
        program_finish_ns=result["program_finish_ns"],
        sim_finish_ns=max(result["program_finish_ns"], result["transport_finish_ns"]),
        rank_finish_ns=tuple(latest.tolist()),
        counters=counters,
        trace=trace,
        trace_hash=canonical_trace_hash(trace),
        packet_rtt_ns=sections["result.packet_rtt_ns"],
        flow_start_ns=sections["result.flows.start_ns"],
        flow_finish_ns=sections["result.flows.finish_ns"],
        flow_fct_ns=flow_fct_ns,
        collective_times=collective_times,
        compute_times=compute_times,
    )


def _operation_times(program: SimProgram, finish: np.ndarray) -> tuple[dict, dict]:
    """Each collective, then each compute operation, by rank and position, as (start, finish)
    in ns. A collective starts when its last predecessor finished, and finishes when its output is
    ready on the rank, which is when its first wait completes. A launch completes at once, so its
    own finish is not that. A compute operation ran for its duration up to its finish; one of no
    duration starts when its last predecessor finished, so a receive, which the lowering makes such
    an operation, spans its wait for the message."""

    def owners_and_targets(table) -> tuple[np.ndarray, np.ndarray]:
        offsets, targets = (
            np.asarray(column, dtype=np.int64) for column in (table.offsets, table.indices)
        )
        if not targets.size:
            return targets, targets
        return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets)), targets

    start = np.zeros_like(finish)
    predecessors, successors = owners_and_targets(program.successors)
    np.maximum.at(start, successors, finish[predecessors])
    ready = np.full_like(finish, np.iinfo(np.int64).max)
    collectives, waits = owners_and_targets(program.waiters)
    np.minimum.at(ready, collectives, finish[waits])
    ready = np.where(ready == np.iinfo(np.int64).max, finish, ready)
    kinds = np.asarray(program.op_kinds)
    collective = ~np.isin(
        kinds,
        (int(OperationKind.COMPUTE), int(OperationKind.COLLECTIVE_WAIT), int(OperationKind.HOST)),
    )
    compute = (kinds == int(OperationKind.COMPUTE)) & (
        np.asarray(program.op_ranks) < program.world_size
    )
    duration_ns = np.asarray(program.op_duration_ns, dtype=np.int64)
    compute_start = np.where(duration_ns == 0, start, finish - duration_ns)

    def keyed(mask: np.ndarray, began: np.ndarray, ended: np.ndarray) -> dict:
        return {
            (int(rank), int(node)): (int(first), int(last))
            for rank, node, first, last in zip(
                np.asarray(program.op_ranks)[mask],
                np.asarray(program.op_positions)[mask],
                began[mask],
                ended[mask],
            )
        }

    return keyed(collective, start, ready), keyed(compute, compute_start, finish)


def _host_peak_rss_bytes() -> int:
    """The most this process has held resident, which is what the build is priced by."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _host_at(words: np.ndarray, offset: int) -> ctypes.c_void_p:
    return ctypes.c_void_p(words.ctypes.data + offset * words.itemsize)


def _device_at(sim_image, allocations: dict[str, int], layer: str, offset: int) -> int:
    """Where a section the buffer holds at `offset` stands in its own allocation."""
    return allocations[layer] + (offset - sim_image.layers[layer][0]) * sim_image.words.itemsize


def _place_views(
    driver: _Driver, module: ctypes.c_void_p, views: dict[str, np.ndarray], stream
) -> None:
    """Each view at its own `__constant__` symbol, queued on `stream`, refused where the kernel's
    struct is not the size the layout says it is."""
    for symbol, words in views.items():
        at = ctypes.c_uint64()
        size = ctypes.c_size_t()
        driver.check(
            driver.module_global(ctypes.byref(at), ctypes.byref(size), module, symbol.encode()),
            f"find the {symbol} view",
        )
        if size.value != words.nbytes:
            raise KernelUnavailableError(
                f"the cubin's {symbol} view is {size.value} bytes and the layout's is "
                f"{words.nbytes}: the cubin was built against another layout"
            )
        driver.check(
            driver.copy_to_device_async(at.value, _host_at(words, 0), words.nbytes, stream),
            f"place the {symbol} view",
        )


# `CUDA_ERROR_NOT_FOUND`: a module with no State defines no `ultrasim_state_<Name>`.
_symbol_not_found = 500


def _module_state_views(
    driver: _Driver, module: ctypes.c_void_p, modules: list[str]
) -> dict[str, tuple[int, int]]:
    """Each declared module's State view in the cubin, by module: the symbol's address and the
    words a record takes, read off its initial value. A module with no State has none."""
    views = {}
    for name in modules:
        at = ctypes.c_uint64()
        size = ctypes.c_size_t()
        found = driver.module_global(
            ctypes.byref(at),
            ctypes.byref(size),
            module,
            f"ultrasim_state_{name.partition('<')[0]}".encode(),
        )
        if found == _symbol_not_found:
            continue
        driver.check(found, f"find the {name} State view")
        initial = np.zeros(3, dtype=np.int64)
        driver.check(
            driver.copy_to_host(_host_at(initial, 0), at.value, initial.nbytes),
            f"read the {name} State view",
        )
        views[name] = (at.value, int(initial[0]))
    return views


def _place_module_states(
    driver: _Driver,
    sim_image,
    allocations: dict[str, int],
    views: dict[str, tuple[int, int]],
    stream,
) -> None:
    """Each module State's view at its section: its words a record, first word and records."""
    from ultrasim.engine.lowering.library import global_state_layer

    for name, (at, words_each) in views.items():
        offset, count, head = sim_image.module_state[name]
        view = np.array(
            [
                words_each,
                _device_at(sim_image, allocations, global_state_layer, offset),
                (count - head) // words_each,
            ],
            dtype=np.uint64,
        ).view(np.int64)
        driver.check(
            driver.copy_to_device_async(at, _host_at(view, 0), view.nbytes, stream),
            f"place the {name} State view",
        )


def _reset_device_state(driver: _Driver, sim_image, allocations: dict[str, int], stream) -> None:
    """Put the GlobalState and the SimResult back where the build left them, on the device, queued
    on `stream`.

    An arm that launches five times reads five launches of one program rather than one
    launch and four continuations. A section that starts at zero is memset; one whose
    every byte otherwise starts the same is memset to that byte; one the host sim image
    content into is copied from its image in the host's words, which no launch writes.
    """
    from ultrasim.engine.lowering import library
    from ultrasim.engine.lowering.library import sim_image_layer

    stride = sim_image.words.itemsize
    fills = sim_image.fills or {}
    for name, (offset, count) in sim_image.sections.items():
        layer = sim_image.section_layer[name]
        if layer == sim_image_layer or count == 0:
            continue
        at = _device_at(sim_image, allocations, layer, offset)
        if name in sim_image.images:
            image, _ = sim_image.images[name]
            driver.check(
                driver.copy_to_device_async(
                    at, _host_at(sim_image.words, image), count * stride, stream
                ),
                f"reset {name} from its image",
            )
        else:
            driver.check(
                driver.memset_async(at, fills.get(name, 0), count * stride, stream),
                f"reset {name}",
            )
    # A State's head, its objects, is uploaded with the sim image and never written by the
    # kernel.
    for name, (offset, count, head) in sim_image.module_state.items():
        at = _device_at(sim_image, allocations, library.global_state_layer, offset + head)
        driver.check(
            driver.memset_async(at, 0, (count - head) * stride, stream), f"reset the {name} State"
        )


# The congestion words the sim image build reads, in the order `sim_image.cc` takes them.
_sim_image_congestion_words = (
    "ecn_kmin_bytes",
    "ecn_kmax_bytes",
    "ecn_pmax_ppm",
    "minimum_rate_bps",
    "ewma_gain_bits",
    "rate_ai_bps",
    "rate_hai_bps",
    "rp_timer_ns",
    "rate_decrease_interval_ns",
    "alpha_resume_interval_ns",
    "fast_recovery_times",
    "clamp_target_rate",
    "sender_window",
)


# The module States one workload's options carry (`sim_image.cc`'s `modules_most`).
_modules_most = 4


def _sim_image_options(
    program: SimProgram,
    epoch_limit: int,
    profile: bool,
    mode: str,
    state_words: tuple[int, ...] = (),
) -> list[int]:
    """One workload's row of the options `sim_image.cc` reads: what the lowering does not hold,
    and each declared module State's words a record, in fold order."""
    from ultrasim.engine.lowering import library

    congestion = program.congestion.words if program.congestion is not None else {}
    memory = program.switch_memory
    options = [
        epoch_limit,
        profile,
        mode == library.normal_mode,
        program.payload_mtu_bytes,
        program.data_header_bytes,
        program.ack_wire_bytes,
        program.ack_high_priority,
        program.world_size,
        program.congestion is not None,
        # The spec's two switch-memory words are the config's whether or not a switch meters,
        # so the header's spec is `kernel_spec`'s on every topology.
        program.config.switch_reserve_bytes,
        program.config.switch_resume_offset_bytes,
        memory.pause_wire_bytes if memory else 0,
    ]
    for name in _sim_image_congestion_words:
        options += [name in congestion, congestion.get(name, 0)]
    options.append(program.config.launch_latency_floor_ns or 0)
    options.append(int(program.config.launch_latency_lift_to_quantum))
    options += [*state_words, *[0] * (_modules_most - len(state_words))]
    return options


def build_sim_image(
    program: SimProgram,
    *,
    epoch_limit: int = 1 << 28,
    profile: bool = False,
    mode: str = default_launch_mode,
    state_words: tuple[int, ...] = (),
    device_bytes: int,
    pin_bytes_per_gib: int,
):
    """The program's sim image, built in `libmsk.so`
    (`ultrasim_build_sim_image`) off the lowering the program holds, for a gpu with
    `device_bytes` free whose pin of a GiB of host words takes `pin_bytes_per_gib`. The wrapper
    flattens what the lowering does not hold and wraps the words it gets back; `state_words` are
    each declared module State's words a record, as the cubin declares them."""
    from ultrasim.engine.lowering import library

    if mode not in library.launch_modes:
        raise library.SimImageError(
            f"a launch is {' or '.join(library.launch_modes)}, not {mode!r}"
        )
    modules = kernelgen.device_modules(kernelgen.node_types(program.config))
    options = [_sim_image_options(program, epoch_limit, profile, mode, state_words)]
    try:
        buffers = library.build_sim_image(
            [program.lowered],
            np.array(options, dtype=np.int64),
            device_bytes,
            pin_bytes_per_gib,
        )
    except library.LoweringRefusedError as refusal:
        raise (ValueError if refusal.kind == 1 else library.SimImageError)(str(refusal)) from None
    return _sim_image(buffers, mode, modules, kernelgen.device_directory(program.config))


def _sim_image(
    buffers: list, mode: str, modules: tuple[list[str], list[str]], device_directory: str | None
):
    from ultrasim.engine.lowering import library

    words, sections, images, fills, layers, cta_count, *_rest = buffers
    names = library.all_sections
    return library.SimImage(
        words=words,
        sections={
            names[index]: (offset, count)
            for index, offset, count in sections.reshape(-1, 3).tolist()
        },
        guards=library.section_guard_base + np.arange(len(names), dtype=np.int64),
        cta_count=int(cta_count[0]),
        pin_bytes=int(buffers[library.SIM_IMAGE_BUDGET][0]),
        memories_budget_bytes=int(buffers[library.SIM_IMAGE_BUDGET][1]),
        control_chunks_cut=int(buffers[library.SIM_IMAGE_BUDGET][2]),
        layers={
            layer: (base, count)
            for layer, (base, count) in zip(library.memory_layers, layers.reshape(-1, 2).tolist())
        },
        images={
            names[index]: (offset, count) for index, offset, count in images.reshape(-1, 3).tolist()
        },
        fills={names[index]: byte for index, byte in fills.reshape(-1, 2).tolist()},
        mode=mode,
        modules=modules[0],
        module_classes=modules[1],
        device_directory=device_directory,
        module_state={
            modules[0][place]: (offset, count, head)
            for place, offset, count, head in buffers[library.SIM_IMAGE_MODULE_STATE]
            .reshape(-1, 4)
            .tolist()
        },
        section_layer=library.section_layers(mode),
    )


@dataclass(frozen=True)
class Parts:
    """One program cut by pod into num_gpus parts (`ultrasim_build_parts`): a sim image a part,
    every id the whole sim image's; the links whose pusher is on another gpu; each part's own
    counts and bytes."""

    sim_images: tuple
    # A row a cut link: link, pusher's part, home part, the delay line's first slot in the home
    # part, latency in ns.
    cut_links: np.ndarray
    node_part: np.ndarray
    spine: np.ndarray
    counts: tuple[dict[str, int], ...]
    part_bytes: tuple[int, ...]
    pod_count: int
    least_num_gpus: int
    budget_bytes: int


_part_count_names = (
    "nodes",
    "links",
    "delay_line_slots",
    "switch_ports",
    "nics",
    "flows",
    "operations",
)


def build_parts(
    program: SimProgram,
    num_gpus: int,
    *,
    device_bytes: int,
    pin_bytes_per_gib: int,
    epoch_limit: int = 1 << 28,
    profile: bool = False,
    mode: str = default_launch_mode,
) -> Parts:
    """The program's topology cut by pod into `num_gpus` parts, built in `libmsk.so`; one GPU is
    `build_sim_image`'s sim image."""
    from ultrasim.engine.lowering import library

    if mode not in library.launch_modes:
        raise library.SimImageError(
            f"a launch is {' or '.join(library.launch_modes)}, not {mode!r}"
        )
    modules = kernelgen.device_modules(kernelgen.node_types(program.config))
    options = np.array(_sim_image_options(program, epoch_limit, profile, mode), dtype=np.int64)
    try:
        sim_images, columns = library.build_parts(
            program.lowered, options, num_gpus, device_bytes, pin_bytes_per_gib
        )
    except library.LoweringRefusedError as refusal:
        raise (ValueError if refusal.kind == 1 else library.SimImageError)(str(refusal)) from None
    cut_links, node_part, spine, counts, part_bytes, scalars = columns
    pod_count, least_num_gpus, budget_bytes = scalars.tolist()
    return Parts(
        sim_images=tuple(
            _sim_image(buffers, mode, modules, kernelgen.device_directory(program.config))
            for buffers in sim_images
        ),
        cut_links=cut_links.reshape(-1, 5),
        node_part=node_part,
        spine=spine,
        counts=tuple(
            dict(zip(_part_count_names, row)) for row in counts.reshape(num_gpus, -1).tolist()
        ),
        part_bytes=tuple(part_bytes.tolist()),
        pod_count=pod_count,
        least_num_gpus=least_num_gpus,
        budget_bytes=budget_bytes,
    )


def kernel_spec(config: SimConfig, num_gpus: int = 1) -> KernelSpec:
    """The spec a cubin is built for, from the config's topology, the config and the simulation
    alone (`simulation_kernel_spec`, the modules `kernelgen`'s): what `sim_image_spec` reads off
    the header of any workload's sim image on them."""
    from ultrasim.engine.config.physical_topology import resolve_physical_topology
    from ultrasim.engine.lowering import library

    document = resolve_physical_topology(config.physical_topology)
    link_wire = document.link_columns[library.LINK_WIRE_DELAY - library.LINK_SOURCE_ID]
    settings = [
        config.launch_latency_floor_ns or 0,
        1,
        config.payload_mtu_bytes,
        config.data_header_bytes,
        config.ack_wire_bytes,
        config.switch_reserve_bytes,
        config.switch_resume_offset_bytes,
        num_gpus,
    ]
    words = library.kernel_spec(link_wire, np.array(settings, dtype=np.int64))
    modules, module_classes = kernelgen.device_modules(kernelgen.node_types(config))
    spec = dict(zip(KernelSpec.__annotations__, words.tolist())) | {
        "modules": modules,
        "module_classes": module_classes,
    }
    return _with_device_directory(spec, kernelgen.device_directory(config))


def sim_image_spec(sim_image) -> KernelSpec:
    """The spec a cubin is built for: the header fields (`compile.spec_fields`), its GPUs and its
    device modules."""
    spec = {name: sim_image.header(name) for name in spec_fields} | {
        "num_gpus": sim_image.header("num_gpus"),
        "modules": sim_image.modules,
        "module_classes": sim_image.module_classes,
    }
    return _with_device_directory(spec, sim_image.device_directory)


def _with_device_directory(spec: KernelSpec, device_directory: str | None) -> KernelSpec:
    """The spec, with the device directory a key only where the machine declares one, so a spec
    without custom devices keeps its digest and cache key."""
    if device_directory is None:
        return spec
    return spec | {"device_directory": device_directory}


def ensure_cubin(spec: KernelSpec, *, profile: bool = False) -> tuple[Path, str]:
    """The cubin to launch and the entry to look up, compiled on first use."""
    cubin = compile_cubin(spec, profile=profile)
    return cubin, cubin_entry_name(cubin)


def _real_rows(name: str, program: SimProgram) -> int | None:
    """The rows of a section that are this program's own, where the sim image pads it."""
    if name.startswith("result.flows"):
        return program.flow_count
    if name.startswith("result.operations"):
        return program.operation_count
    if name.startswith("result.packet_rtt_ns"):
        return program.data_packet_count
    return None


class _CubinResources(NamedTuple):
    """What the driver reads off the last cubin of a launch, which each workload's result
    reports."""

    threads: int
    registers: int
    shared_bytes: int
    local_bytes: int
    resident: int
    dynamic_bytes: int


def _check_arguments(program, cubin, cubins, profile, sections, mode) -> list[Path]:
    """The cubins to launch, once the mode and the sections are checked: `cubins`, else `cubin`,
    else the one built for the program's config."""
    from ultrasim.engine.lowering.library import (
        launch_modes,
        section_layers,
        sim_result_layer,
        split_path,
    )

    if mode not in launch_modes:
        raise KernelUnavailableError(f"a launch is {' or '.join(launch_modes)}, not {mode!r}")
    withheld = [
        name for name in sections if section_layers(mode)[split_path(name)[0]] != sim_result_layer
    ]
    if withheld:
        raise KernelUnavailableError(
            f"a {mode} launch downloads the SimResult alone and {', '.join(withheld)} is "
            f"not in it"
        )
    if cubins is None:
        if cubin is None:
            cubin, _ = ensure_cubin(kernel_spec(program.config), profile=profile)
        cubins = [cubin]
    return cubins


def _retain_device_context(ordinal: int = 0) -> tuple[_Driver, int, ctypes.c_void_p]:
    """The driver, initialized, the device of this ordinal and its primary context, current in
    the calling thread."""
    driver = _Driver()
    driver.initialize()
    device = ctypes.c_int()
    driver.check(driver.device_get(ctypes.byref(device), ordinal), "get device")
    context = ctypes.c_void_p()
    driver.check(driver.primary_context(ctypes.byref(context), device.value), "retain context")
    driver.check(driver.context_set(context), "set context")
    return driver, device.value, context


def visible_gpu_count() -> int:
    """The GPUs this process sees, with no context made on any."""
    driver = _Driver()
    driver.initialize()
    count = ctypes.c_int()
    driver.check(driver.device_count(ctypes.byref(count)), "count devices")
    return count.value


def gpu_uuid(ordinal: int) -> str:
    """The uuid of the visible GPU of this ordinal, as `CUDA_VISIBLE_DEVICES` takes it."""
    driver = _Driver()
    driver.initialize()
    device = ctypes.c_int()
    driver.check(driver.device_get(ctypes.byref(device), ordinal), "get device")
    raw = ctypes.create_string_buffer(16)
    driver.check(driver.device_uuid(raw, device.value), "read the gpu's uuid")
    return f"GPU-{uuid.UUID(bytes=raw.raw)}"


def _pin_words(driver, words: np.ndarray) -> tuple[np.ndarray | None, float]:
    """The words, pinned, or None where the driver will not take the pages; the pin's wall
    seconds. Pinned, because the sim image is uploaded whole once and a slice of it a launch; a
    driver that will not take the pages is not a reason to refuse the simulation."""
    pinning = time.perf_counter()
    registered = driver.host_register(_host_at(words, 0), words.nbytes, 0)
    pinned = words if registered == 0 else None
    return pinned, time.perf_counter() - pinning


def _check_cubin_against_sim_image(driver, cubins, functions, sim_image) -> _CubinResources:
    """Refuses a cubin whose spec differs from the sim image's; records a cubin's blocks a SM at
    its first launch beside the line its compile recorded. The last cubin's resources."""
    from ultrasim.engine.lowering.library import threads_per_block

    spec = sim_image_spec(sim_image)
    for cubin in cubins:
        refuse_spec_that_differs(
            cubin_record(cubin).get("spec"), spec, f"the launch of {cubin.name}"
        )
    for cubin, function in zip(cubins, functions):
        threads = driver.function_resource(function, 0)
        registers = driver.function_resource(function, 4)
        dynamic_bytes = 0
        record = cubin_record(cubin)
        shared_bytes = driver.function_resource(function, 1)
        local_bytes = driver.function_resource(function, 3)
        resident = ctypes.c_int()
        driver.check(
            driver.occupancy(ctypes.byref(resident), function, threads_per_block, dynamic_bytes),
            "occupancy",
        )
        # The build line is a record, never a guard: the grid takes the driver's blocks a SM.
        line = dict(record.get("line") or {})
        if "blocks_per_sm" not in line:
            line["blocks_per_sm"] = resident.value
            _write_record(
                cubin,
                record["key"],
                record["entry"],
                record.get("nvcc"),
                record.get("spec"),
                line,
            )
    return _CubinResources(
        threads, registers, shared_bytes, local_bytes, resident.value, dynamic_bytes
    )


def _grid_blocks(resident: int, multiprocessors: int, grid_blocks: int | None) -> int:
    """The blocks to launch on `multiprocessors` SMs: every resident block unless `grid_blocks`
    names fewer."""
    from ultrasim.engine.lowering.library import blocks_most

    ceiling = resident * multiprocessors
    grid = ceiling if grid_blocks is None else grid_blocks
    if not 0 < grid <= ceiling:
        raise KernelUnavailableError(
            f"this simulation wants {grid} co-resident blocks and the device keeps {ceiling}"
        )
    if grid > blocks_most:
        raise KernelUnavailableError(
            f"this simulation wants {grid} blocks and the kernel keeps a word for {blocks_most}"
        )
    return grid


def _allocate_layers(driver, sim_image, allocations: dict[str, int]) -> None:
    """Allocates each memory into `allocations`, which the caller frees."""
    from ultrasim.engine.lowering.library import memory_layers

    for layer in memory_layers:
        handle = ctypes.c_uint64()
        driver.check(
            driver.mem_alloc(
                ctypes.byref(handle), sim_image.layers[layer][1] * sim_image.words.itemsize
            ),
            f"allocate the {layer}",
        )
        allocations[layer] = handle.value


def _upload_sim_image(
    driver, sim_image, allocations: dict[str, int], modules, module_views, stream
) -> float:
    """Uploads the sim image into `allocations` and places every module's views, queued on
    `stream`; the wall seconds of queueing them."""
    from ultrasim.engine.lowering.library import constant_views, memory_layers

    words = sim_image.words
    uploading = time.perf_counter()
    for layer in memory_layers:
        offset, count = sim_image.layers[layer]
        driver.check(
            driver.copy_to_device_async(
                allocations[layer], _host_at(words, offset), count * words.itemsize, stream
            ),
            f"upload the {layer}",
        )
    for module, views in zip(modules, module_views):
        _place_views(driver, module, constant_views(sim_image, allocations), stream)
        _place_module_states(driver, sim_image, allocations, views, stream)
    return time.perf_counter() - uploading


def _launch_once(
    driver, sim_image, allocations, function, grid, dynamic_bytes, start_event, stream
) -> float:
    """Resets the device state, records the start and launches once, all on `stream`; the wall
    seconds until the reset and everything queued before it settled. The caller records the stop."""
    from ultrasim.engine.lowering.library import threads_per_block

    resetting = time.perf_counter()
    _reset_device_state(driver, sim_image, allocations, stream)
    driver.check(driver.stream_synchronize(stream), "settle reset")
    reset_seconds = time.perf_counter() - resetting
    driver.check(driver.event_record(start_event, stream), "record start")
    driver.check(
        driver.launch(function, grid, 1, 1, threads_per_block, 1, 1, dynamic_bytes, stream, None),
        "cooperative launch",
    )
    return reset_seconds


def _launch_words(
    driver, sim_image, allocations, events, program, sections, cubin_index, reset_seconds, stream
) -> dict:
    """One settled launch: its device time between `events` (start, stop), its SimResult
    downloaded on `stream`, and the program's `sections`."""
    from ultrasim.engine.lowering.library import sim_result_layer

    start_event, stop_event = events
    words = sim_image.words
    result_offset, result_words = sim_image.layers[sim_result_layer]
    elapsed = ctypes.c_float()
    driver.check(
        driver.event_elapsed_time(ctypes.byref(elapsed), start_event, stop_event),
        "measure kernel device time",
    )
    downloading = time.perf_counter()
    driver.check(
        driver.copy_to_host_async(
            _host_at(words, result_offset),
            allocations[sim_result_layer],
            result_words * words.itemsize,
            stream,
        ),
        "download SimResult",
    )
    driver.check(driver.stream_synchronize(stream), "settle download")
    download_seconds = time.perf_counter() - downloading
    return {
        "cubin": cubin_index,
        "kernel_device_time_ns": round(elapsed.value * 1_000_000),
        "reset_seconds": reset_seconds,
        "download_seconds": download_seconds,
        "sections": {
            name: sim_image.section(name)[: _real_rows(name, program)].copy() for name in sections
        },
        "phase_ns": sim_image.section("result.phase_ns").tolist(),
    }


def _program_result(program, sim_image, every_launch: list[dict], facts: dict, host: dict) -> dict:
    """The program's dict: the last launch's words and every launch's own, beside the `facts`
    (driver, device, mode, grid, resources, multiprocessors) and `host` figures (walls, pinning,
    the gpu's free and total bytes)."""
    from ultrasim.engine.lowering.library import (
        run_result_field,
        run_result_words,
        sim_result_layer,
        threads_per_block,
    )

    driver = facts["driver"]
    resources = facts["resources"]
    words = sim_image.words
    result_words = sim_image.layers[sim_result_layer][1]
    placed_bytes = sum(layer_bytes(sim_image).values())
    run = sim_image.section("result.run").reshape(-1, run_result_words)[0]
    released = sim_image.section("result.flows.release")
    histogram = sim_image.section("result.pass_histogram")
    return {
        "kernel_device_time_ns": every_launch[-1]["kernel_device_time_ns"],
        "launches": every_launch,
        "phase_ns": every_launch[-1]["phase_ns"],
        "sim_image_seconds": host["sim_image_seconds"],
        "pin_seconds": host["pin_seconds"],
        "pinned": host["pinned"],
        "upload_seconds": host["upload_seconds"],
        "upload_bytes": placed_bytes,
        "download_bytes": int(result_words * words.itemsize),
        "mode": facts["mode"],
        "layer_bytes": layer_bytes(sim_image),
        "byte_account": sim_image.byte_account(),
        "host_peak_rss_bytes": _host_peak_rss_bytes(),
        "failure": int(run[run_result_field["failure"]]),
        "failure_detail": int(run[run_result_field["failure_detail"]]),
        "epochs": int(run[run_result_field["epochs"]]),
        "sections": every_launch[-1]["sections"],
        "state_bytes": placed_bytes,
        "free_bytes": host["free_bytes"],
        "total_bytes": host["total_bytes"],
        "flows": int(program.flow_count),
        "released": int((released[: program.flow_count] & 1).sum()),
        "congestion": {
            name: int(run[run_result_field[name]])
            for name in (
                "ce_marked",
                "cnp_sent",
                "rate_decreases",
                "rate_increases",
                "pfc_pauses",
                "pfc_resumes",
            )
        },
        "epoch": {name: int(run[run_result_field[name]]) for name in ("port_epochs", "nic_epochs")},
        "pass_histogram": histogram.copy(),
        "program_finish_ns": int(run[run_result_field["program_finish_ns"]]),
        "transport_finish_ns": int(run[run_result_field["transport_finish_ns"]]),
        "blocks": int(facts["grid"]),
        "block_threads": int(threads_per_block),
        "reset_seconds": every_launch[-1]["reset_seconds"],
        "clock_khz": driver.attribute(facts["device"], 13),
        "registers": resources.registers,
        "shared_bytes": resources.shared_bytes,
        "local_bytes": resources.local_bytes,
        "max_threads": resources.threads,
        "resident_blocks": resources.resident,
        "multiprocessors": facts["multiprocessors"],
    }


def run_kernel(
    program,
    *,
    cubin: Path | None = None,
    cubins: list[Path] | None = None,
    profile: bool = False,
    grid_blocks: int | None = None,
    epoch_limit: int = 1 << 28,
    sections: tuple[str, ...] = (),
    launches: int = 1,
    mode: str = default_launch_mode,
) -> list[dict]:
    """Launches of the phase engine on one program, and its words.

    The grid is every block the device keeps resident (SMs x blocks a SM) unless `grid_blocks`
    names a smaller one; items are assigned over the grid and read only what earlier phases wrote,
    so the grid changes no result. The launch is cooperative because every phase ends at a grid
    barrier.

    `sections` names the settled sections a caller wants back beside the counters. The sim image
    is built and uploaded once; every launch resets the GlobalState and the SimResult on the
    device, launches, and downloads the SimResult alone. The dict is the last launch's, with every
    launch's own device time and its settled sections under `launches`.

    `mode` is what the launch answers with: a `debug` SimResult adds every packet's round
    trip, a `normal` one keeps the per-flow and per-operation instants and the counters.

    `cubins` launches several cubins of one spec on the one allocation, each a module with its own
    views: every round runs each in the order given, and each launch carries its cubin's index.
    """
    cubins = _check_arguments(program, cubin, cubins, profile, sections, mode)
    module_names = (cubin_record(cubins[0]).get("spec") or {}).get("modules", [])
    driver, device, _context = _retain_device_context()

    modules = []
    allocations: dict[str, int] = {}
    pinned = None
    start_event = ctypes.c_void_p()
    stop_event = ctypes.c_void_p()
    # Whether work is queued on the device that no synchronization has yet waited for.
    is_unsettled = False
    try:
        functions, device_bytes, pin_bytes_per_gib = _load_cubins(driver, cubins, modules)
        module_views = [_module_state_views(driver, module, module_names) for module in modules]
        building = time.perf_counter()
        sim_image = build_sim_image(
            program,
            epoch_limit=epoch_limit,
            profile=profile,
            mode=mode,
            state_words=tuple(module_views[0].get(name, (0, 0))[1] for name in module_names),
            device_bytes=device_bytes,
            pin_bytes_per_gib=pin_bytes_per_gib,
        )
        sim_image_seconds = time.perf_counter() - building
        resources = _check_cubin_against_sim_image(driver, cubins, functions, sim_image)
        multiprocessors = driver.attribute(device, 16)
        grid = _grid_blocks(resources.resident, multiprocessors, grid_blocks)
        free_bytes, total_bytes = _refuse_past_gpu(driver, sim_image)
        pinned, pin_seconds = _pin_words(driver, sim_image.words)
        _allocate_layers(driver, sim_image, allocations)
        is_unsettled = True
        upload_seconds = _upload_sim_image(
            driver, sim_image, allocations, modules, module_views, None
        )
        driver.check(driver.event_create(ctypes.byref(start_event), 0), "start event")
        driver.check(driver.event_create(ctypes.byref(stop_event), 0), "stop event")
        every_launch = []
        for _ in range(launches):
            for index, function in enumerate(functions):
                is_unsettled = True
                reset_seconds = _launch_once(
                    driver,
                    sim_image,
                    allocations,
                    function,
                    grid,
                    resources.dynamic_bytes,
                    start_event,
                    None,
                )
                driver.check(driver.event_record(stop_event, None), "record stop")
                driver.check(driver.event_synchronize(stop_event), "synchronize")
                is_unsettled = False
                every_launch.append(
                    _launch_words(
                        driver,
                        sim_image,
                        allocations,
                        (start_event, stop_event),
                        program,
                        sections,
                        index,
                        reset_seconds,
                        None,
                    )
                )
    finally:
        if is_unsettled:
            try:
                driver.context_synchronize()
            except Exception:
                pass
        for event in (stop_event, start_event):
            if event.value:
                driver.event_destroy(event)
        for allocation in allocations.values():
            driver.mem_free(allocation)
        if pinned is not None:
            driver.host_unregister(_host_at(pinned, 0))
        for module in modules:
            driver.module_unload(module)

    facts = {
        "driver": driver,
        "device": device,
        "mode": mode,
        "grid": grid,
        "resources": resources,
        "multiprocessors": multiprocessors,
    }
    host = {
        "sim_image_seconds": sim_image_seconds,
        "pin_seconds": pin_seconds,
        "pinned": pinned is not None,
        "upload_seconds": upload_seconds,
        "free_bytes": free_bytes,
        "total_bytes": total_bytes,
    }
    return _program_result(program, sim_image, every_launch, facts, host)


# `CU_STREAM_NON_BLOCKING`: a stream that neither waits on the legacy stream nor holds it.
_non_blocking_stream = 1
# What a `cuMemAlloc` rounds its bytes up to; the sim image build keeps one of the budget a
# memory.
_allocation_granule_bytes = 2 << 20
# The share of the free bytes a launch slot leaves for its one allocation's page tables: the driver
# keeps them in device memory, which it reports free until the allocation takes it, at most an
# 8-byte entry each 64 KiB page.
_page_table_share = (64 << 10) // 8


def slot_allocatable_bytes(free_bytes: int) -> int:
    """What one allocation may take of the `free_bytes` a GPU reports: all but its page tables."""
    return free_bytes - -(-free_bytes // _page_table_share)


# What a word-aligned memory carved from one allocation is aligned to, as `cuMemAlloc` aligns.
_carved_alignment_bytes = 256
# `CU_DEV_RESOURCE_TYPE_SM`: the resource a GPU splits into partitions.
_sm_resource = 1
# `CU_GREEN_CTX_DEFAULT_STREAM`: the flag `cuGreenCtxCreate` requires.
_green_default_stream = 1


@dataclass(frozen=True)
class _SlotPlace:
    """Where a launch slot executes: the context it makes current, the stream it queues on, the
    SMs its grid fills, and the green context of a partition, which the slot destroys at close."""

    context: ctypes.c_void_p
    stream: ctypes.c_void_p
    multiprocessors: int
    green: ctypes.c_void_p | None = None


def _whole_place(driver: _Driver, device: int) -> _SlotPlace:
    """The whole GPU: its primary context, current, a non-blocking stream of it, and every SM."""
    context = ctypes.c_void_p()
    driver.check(driver.context_get(ctypes.byref(context)), "read the current context")
    stream = ctypes.c_void_p()
    driver.check(
        driver.stream_create(ctypes.byref(stream), _non_blocking_stream),
        "create the slot's stream",
    )
    return _SlotPlace(context, stream, driver.attribute(device, 16))


# The flags of a `cuDevSmResourceSplitByCount` that keeps the driver's SM co-scheduling.
_coscheduled_split = 0
# `CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING`: each SM apart from its hierarchy, so a finer
# granule; its partitions give up large thread-block clusters, which no launch here uses.
_ignore_coscheduling_split = 1


def _split(driver: _Driver, groups, count: int, source, least_sms: int, action: str, *, flags: int):
    """`cuDevSmResourceSplitByCount` of `source` with `flags` into at most `count` groups of at
    least `least_sms` SMs each, written to `groups`, or, for a count of 0 and no groups, the count
    it makes: the count made and the SMs that remain."""
    made = ctypes.c_uint(count)
    remaining = _DeviceResource()
    driver.check(
        driver.split_resource(
            groups,
            ctypes.byref(made),
            ctypes.byref(source),
            ctypes.byref(remaining),
            flags,
            least_sms,
        ),
        action,
    )
    return made.value, remaining


def _granule_split(driver: _Driver, device: int, flags: int = _coscheduled_split):
    """The GPU's SMs as the driver's resource, and the SMs of its granule for a split with
    `flags`: the driver rounds a group's SMs up to it, so a group of one SM is one granule."""
    whole = _DeviceResource()
    driver.check(
        driver.device_resource(device, ctypes.byref(whole), _sm_resource), "read the GPU's SMs"
    )
    granule = (_DeviceResource * 1)()
    _split(driver, granule, 1, whole, 1, "read the SM granule", flags=flags)
    return whole, granule[0].sm_count


def _equal_resources(driver: _Driver, device: int, count: int):
    """`count` partitions of one SM count, the most SMs in whole granules that each of them takes;
    the SMs past them stay idle. The driver decides how many partitions of a size it makes, which
    can be fewer than the SMs over the size: a count it does not make is refused, never made with
    fewer partitions."""
    driver.bind_partitions()
    whole, granule_sms = _granule_split(driver, device)
    group_sms = max(granule_sms, whole.sm_count // count // granule_sms * granule_sms)
    groups = (_DeviceResource * count)()
    made, _remaining = _split(
        driver, groups, count, whole, group_sms, "split the GPU's SMs", flags=_coscheduled_split
    )
    if made < count:
        raise KernelUnavailableError(
            f"gpu {device} of {whole.sm_count} SMs splits into {made} partitions of "
            f"{group_sms} SMs, not {count}"
        )
    return list(groups)[:made]


def _granule_resources(driver: _Driver, device: int):
    """Every equal group of one SM granule the driver makes, and one more of the SMs those groups
    leave, where any are left; a driver without green contexts, or one that makes a single group
    and leaves nothing, gives the whole GPU (None)."""
    try:
        driver.bind_partitions()
    except KernelUnavailableError:
        return None
    whole, granule_sms = _granule_split(driver, device)
    count, _remaining = _split(
        driver, None, 0, whole, granule_sms, "count the SM groups", flags=_coscheduled_split
    )
    if count == 0:
        return None
    groups = (_DeviceResource * count)()
    made, remaining = _split(
        driver, groups, count, whole, granule_sms, "split the GPU's SMs", flags=_coscheduled_split
    )
    resources = list(groups)[:made]
    if remaining.sm_count:
        resources.append(remaining)
    return resources if len(resources) > 1 else None


def _ignoring_coscheduling(driver: _Driver, device: int):
    """The GPU's SMs as the driver's resource, and the partitions its split that ignores SM
    co-scheduling makes at each whole-granule SM count, or the split refused and why."""
    try:
        driver.bind_partitions()
        whole, granule_sms = _granule_split(driver, device, _ignore_coscheduling_split)
        made = {
            sms: _split(
                driver,
                None,
                0,
                whole,
                sms,
                f"count the partitions of {sms} SMs",
                flags=_ignore_coscheduling_split,
            )[0]
            for sms in range(granule_sms, whole.sm_count + 1, granule_sms)
        }
    except DeviceError:
        raise
    except KernelUnavailableError as error:
        return None, SplitRefused(f"the driver has no green contexts ({error})")
    except KernelExecutionError as error:
        return None, SplitRefused(
            f"the driver refuses the split that ignores SM co-scheduling ({error})"
        )
    return whole, made


def _process_resources(driver: _Driver, device: int, processes: int):
    """The partitions `partition_choice` gives `processes` experiment processes alive at once,
    and the reason it gives the default layout instead, if it does."""
    whole, made = _ignoring_coscheduling(driver, device)
    match partition_choice(made, processes, connection_limit):
        case EqualPartitions(count=count, multiprocessors=multiprocessors):
            groups = (_DeviceResource * count)()
            split, _remaining = _split(
                driver,
                groups,
                count,
                whole,
                multiprocessors,
                "split the GPU's SMs",
                flags=_ignore_coscheduling_split,
            )
            if split < count:
                raise KernelUnavailableError(
                    f"gpu {device} of {whole.sm_count} SMs splits into {split} partitions of "
                    f"{multiprocessors} SMs, not the {count} it counted"
                )
            return list(groups), None
        case GranuleSlots():
            return _granule_resources(driver, device), None
        case GranuleFallback(reason=reason):
            return _granule_resources(driver, device), reason
        case choice:
            assert_never(choice)


def _slot_resources(driver: _Driver, device: int, layout: SlotLayout):
    """The SMs of each launch slot of the GPU that `layout` requests, as the driver's resources,
    or None for the whole GPU as one slot; and the reason the default layout replaces the one
    requested, if it does."""
    match layout:
        case EqualSlots(count=1):
            return None, None
        case EqualSlots(count=count):
            return _equal_resources(driver, device, count), None
        case GranuleSlots():
            return _granule_resources(driver, device), None
        case ProcessSlots(processes=processes):
            return _process_resources(driver, device, processes)
        case _:
            assert_never(layout)


def slot_multiprocessors(ordinal: int, layout: SlotLayout) -> list[int]:
    """The SMs of each launch slot `create_launch_slots` makes with `layout` on the visible GPU of
    this ordinal, read with no context made on it; where the default layout replaces the one
    requested, one line says why."""
    driver = _Driver()
    driver.initialize()
    device = ctypes.c_int()
    driver.check(driver.device_get(ctypes.byref(device), ordinal), "get device")
    resources, fallback = _slot_resources(driver, device.value, layout)
    if fallback is not None:
        print(f"SLOT-LAYOUT gpu {ordinal} takes the default layout: {fallback}", flush=True)
    if resources is None:
        return [driver.attribute(device.value, 16)]
    return [resource.sm_count for resource in resources]


def _partition_places(driver: _Driver, device: int, resources: list) -> list[_SlotPlace]:
    """A green-context partition of each of `resources`, each with its own stream."""
    places = []
    for index, group in enumerate(resources):
        description = ctypes.c_void_p()
        driver.check(
            driver.resource_describe(ctypes.byref(description), ctypes.byref(group), 1),
            f"describe partition {index}",
        )
        green = ctypes.c_void_p()
        driver.check(
            driver.green_create(ctypes.byref(green), description, device, _green_default_stream),
            f"create the green context of partition {index}",
        )
        context = ctypes.c_void_p()
        driver.check(
            driver.context_from_green(ctypes.byref(context), green),
            f"read the context of partition {index}",
        )
        stream = ctypes.c_void_p()
        driver.check(
            driver.green_stream_create(ctypes.byref(stream), green, _non_blocking_stream, 0),
            f"create the stream of partition {index}",
        )
        places.append(_SlotPlace(context, stream, group.sm_count, green))
    return places


def budgets_by_multiprocessors(shared_bytes: int, multiprocessors: list[int]) -> list[int]:
    """Each launch slot's sim image budget on one GPU: `shared_bytes` split over its slots by
    their SMs, so a slot's share of the memory is its share of the SMs. Equal slots take equal
    shares, and the slot of the SMs the driver's equal groups leave, the largest where they leave
    more than a group, holds the largest programs."""
    total = sum(multiprocessors)
    return [shared_bytes * count // total for count in multiprocessors]


def _own_budgets(free_bytes: int, multiprocessors: list[int]) -> tuple[list[int], int]:
    budgets = budgets_by_multiprocessors(free_bytes, multiprocessors)
    return budgets, max(budgets)


def create_launch_slots(
    cubins: list[Path],
    *,
    device: int = 0,
    layout: SlotLayout = whole_gpu_layout,
    sim_image_budget: Callable[[int, list[int]], tuple[list[int], int]] | None = None,
) -> list[LaunchSlot]:
    """The launch slots of one GPU that `layout` requests (`_slot_resources`), a slot each: the
    whole GPU for one equal slot, green-context partitions of equal SMs for more, the driver's
    equal groups of one SM granule and the SMs they leave for `GranuleSlots`, and for
    `ProcessSlots` the equal partitions `partition_choice` gives, or else the `GranuleSlots` ones.

    Every slot loads its cubins before any allocates, so the sim image budgets are fixed
    together: what `sim_image_budget` gives for the bytes one allocation may take of what the GPU
    reports free once every slot's cubins are loaded (`slot_allocatable_bytes`) and the slots' SMs,
    each slot's budget and the largest budget of any slot the programs may go to; else those bytes
    split by SMs (`budgets_by_multiprocessors`). A program's sim image, and so its result, is the
    one any slot whose budget holds its whole control pool builds, and no slot executes one whose
    pool its budget cuts (`LaunchSlot._sim_image`).
    """
    driver, ordinal, _context = _retain_device_context(device)
    resources, _fallback = _slot_resources(driver, ordinal, layout)
    places = (
        [_whole_place(driver, ordinal)]
        if resources is None
        else _partition_places(driver, ordinal, resources)
    )
    slots = [LaunchSlot(driver, ordinal, place, cubins) for place in places]
    free_bytes = slot_allocatable_bytes(min(slot.free_bytes for slot in slots))
    multiprocessors = [place.multiprocessors for place in places]
    budgets, largest_bytes = (sim_image_budget or _own_budgets)(free_bytes, multiprocessors)
    for slot, budget_bytes in zip(slots, budgets, strict=True):
        slot._allocate(budget_bytes, is_largest=budget_bytes >= largest_bytes)
    return slots


class LaunchSlot:
    """One place of a GPU, the whole GPU or one green-context partition, that executes one program
    after another with no call in a program's path that waits for the whole device. Each cubin it
    may launch is loaded when it opens and kept, the stack limit is set then to the largest any
    of their entries takes, and its device memory and timing events are made then; a program's
    copies, resets, launch and waits are all queued on the slot's own stream, which does not wait
    on the legacy stream. Its context is made current in the thread that calls it, so each slot of
    a GPU may execute in its own thread.

    `create_launch_slots` opens it and fixes its sim image budget, and whether that budget is the
    largest of any slot its programs may go to. The memory is one allocation of the budget less
    the granules the build keeps for three allocations' rounding beyond the first, which the
    driver keeps for its own pages; each program's three memories are carved from it.
    """

    def __init__(self, driver: _Driver, device: int, place: _SlotPlace, cubins: list[Path]) -> None:
        self._driver = driver
        self._device = device
        self._place = place
        driver.check(driver.context_set(place.context), "set the slot's context")
        self._modules: list = []
        functions, self.free_bytes, self._pin_bytes_per_gib = _load_cubins(
            driver, cubins, self._modules
        )
        self._loaded = {}
        for cubin, module, function in zip(cubins, self._modules, functions):
            names = (cubin_record(cubin).get("spec") or {}).get("modules", [])
            views = _module_state_views(driver, module, names)
            self._loaded[cubin] = (module, function, names, views)
        free = ctypes.c_size_t()
        total = ctypes.c_size_t()
        driver.check(driver.mem_info(ctypes.byref(free), ctypes.byref(total)), "read device memory")
        self._total_bytes = total.value
        self._events = (ctypes.c_void_p(), ctypes.c_void_p())
        for event in self._events:
            driver.check(driver.event_create(ctypes.byref(event), 0), "create the slot's events")

    @property
    def multiprocessors(self) -> int:
        """The SMs the slot's grid fills."""
        return self._place.multiprocessors

    def _allocate(self, budget_bytes: int, *, is_largest: bool = True) -> None:
        """Fixes the sim image budget at `budget_bytes`, `is_largest` where no slot a program may
        go to has a larger one, and allocates the slot's memory from it."""
        driver = self._driver
        self.budget_bytes = budget_bytes
        self.is_largest_budget = is_largest
        driver.check(driver.context_set(self._place.context), "set the slot's context")
        memory = ctypes.c_uint64()
        driver.check(
            driver.mem_alloc(ctypes.byref(memory), budget_bytes - 2 * _allocation_granule_bytes),
            "allocate the slot's memory",
        )
        self._memory = memory.value

    def __enter__(self) -> LaunchSlot:
        return self

    def __exit__(self, *_exception) -> None:
        self.close()

    def _carved(self, sim_image) -> dict[str, int]:
        """Each of the sim image's three memories at its place in the slot's one allocation."""
        from ultrasim.engine.lowering.library import memory_layers

        places = {}
        at = self._memory
        for layer in memory_layers:
            places[layer] = at
            memory_bytes = sim_image.layers[layer][1] * sim_image.words.itemsize
            at += -(-memory_bytes // _carved_alignment_bytes) * _carved_alignment_bytes
        return places

    def _sim_image(self, program, **options):
        """The program's sim image at the slot's budget. A slot of a budget smaller than the
        largest refuses, as too small, a sim image whose control pool its budget cuts or whose
        bytes it refuses, so the program goes to a slot of the largest budget. That slot executes a
        sim image whose pool it cuts, since no slot holds the pool whole, and prints the cut: a
        cut pool gives the whole pool's result until it runs out, and then the kernel seals
        control_full and the launch raises (forced cuts of 50 and 90 % settled to the whole pool's
        digest). The pool is sized for every flow's window in flight at once."""
        from ultrasim.engine.lowering.library import SimImageError

        try:
            sim_image = build_sim_image(
                program,
                **options,
                device_bytes=self.budget_bytes,
                pin_bytes_per_gib=self._pin_bytes_per_gib,
            )
        except SimImageError as refusal:
            if self.is_largest_budget:
                raise
            raise SlotTooSmallError(
                f"a slot of {self.budget_bytes:,} sim image budget bytes: {refusal}"
            ) from None
        if sim_image.control_chunks_cut:
            cuts = (
                f"{self.budget_bytes:,} sim image budget bytes cut "
                f"{sim_image.control_chunks_cut} chunks of the control pool"
            )
            if not self.is_largest_budget:
                raise SlotTooSmallError(f"a slot of {cuts}")
            print(
                f"CONTROL-POOL-CUT gpu {self._device} {gpu_uuid(self._device)}: a program of "
                f"{program.world_size} ranks and {program.flow_count} flows executes with the "
                f"largest slot's {cuts}",
                flush=True,
            )
        return sim_image

    def _format_dry_run_detail(self, program, verdict: str) -> str:
        """A dry run's line for `program` in this slot, ending in `verdict`."""
        return (
            f"a program of {program.world_size} ranks and {program.flow_count} flows on gpu "
            f"{self._device} {gpu_uuid(self._device)}, in a launch slot of "
            f"{self.budget_bytes:,} sim image budget bytes: {verdict}"
        )

    def execute(
        self,
        program,
        cubin: Path,
        *,
        profile: bool = False,
        grid_blocks: int | None = None,
        epoch_limit: int = 1 << 28,
        sections: tuple[str, ...] = (),
        mode: str = default_launch_mode,
        is_dry_run: bool = False,
    ) -> dict:
        """One launch of `cubin`, which the slot loaded when it opened, on a program, and its
        words, in the shape `run_kernel` gives them. A dry run builds the sim image, launches
        nothing and raises `DryRunEndError`; a slot of a budget smaller than the largest sends it
        on, as too small, so the answer is the largest budget's."""
        from ultrasim.engine.lowering.library import SimImageError

        if is_dry_run and not self.is_largest_budget:
            raise SlotTooSmallError(
                "a dry run is answered by a slot of the largest sim image budget"
            )
        driver = self._driver
        stream = self._place.stream
        # A context is current in the thread that set it; a program may come from another.
        driver.check(driver.context_set(self._place.context), "set the slot's context")
        module, function, names, views = self._loaded[cubin]
        building = time.perf_counter()
        try:
            sim_image = self._sim_image(
                program,
                epoch_limit=epoch_limit,
                profile=profile,
                mode=mode,
                state_words=tuple(views.get(name, (0, 0))[1] for name in names),
            )
        except SimImageError as refusal:
            if is_dry_run:
                raise DryRunEndError(
                    False, self._format_dry_run_detail(program, str(refusal))
                ) from None
            raise
        if is_dry_run:
            sim_image_bytes = sum(layer_bytes(sim_image).values())
            raise DryRunEndError(
                True,
                self._format_dry_run_detail(
                    program,
                    f"its sim image takes {sim_image_bytes:,} bytes, "
                    f"{sim_image_bytes / self.budget_bytes:.1%} of the budget",
                ),
            )
        sim_image_seconds = time.perf_counter() - building
        resources = _check_cubin_against_sim_image(driver, [cubin], [function], sim_image)
        grid = _grid_blocks(resources.resident, self._place.multiprocessors, grid_blocks)
        allocations = self._carved(sim_image)
        is_unsettled = True
        try:
            upload_seconds = _upload_sim_image(
                driver, sim_image, allocations, [module], [views], stream
            )
            reset_seconds = _launch_once(
                driver,
                sim_image,
                allocations,
                function,
                grid,
                resources.dynamic_bytes,
                self._events[0],
                stream,
            )
            driver.check(driver.event_record(self._events[1], stream), "record stop")
            driver.check(driver.event_synchronize(self._events[1]), "synchronize")
            is_unsettled = False
            launch = _launch_words(
                driver,
                sim_image,
                allocations,
                self._events,
                program,
                sections,
                0,
                reset_seconds,
                stream,
            )
        finally:
            # The next program reuses the memory, so nothing of this one may still be queued.
            if is_unsettled:
                driver.stream_synchronize(stream)
        facts = {
            "driver": driver,
            "device": self._device,
            "mode": mode,
            "grid": grid,
            "resources": resources,
            "multiprocessors": self._place.multiprocessors,
        }
        host = {
            "sim_image_seconds": sim_image_seconds,
            "pin_seconds": 0.0,
            "pinned": False,
            "upload_seconds": upload_seconds,
            "free_bytes": self.budget_bytes,
            "total_bytes": self._total_bytes,
        }
        return _program_result(program, sim_image, [launch], facts, host)

    def simulate(
        self, program: SimProgram, *, mode: str = default_launch_mode, is_dry_run: bool = False
    ) -> SimTimeline:
        """One program executed in the slot in launch `mode`, answered as `execute_program`
        answers it; a dry run raises `DryRunEndError` in place of the launch."""
        _refuse_congestion_rules_kernel_does_not_model(program)
        cubin, _entry = ensure_cubin(kernel_spec(program.config))
        return _timeline(
            program,
            self.execute(
                program, cubin, sections=_timeline_sections, mode=mode, is_dry_run=is_dry_run
            ),
        )

    def close(self) -> None:
        """Releases what the slot made, its stream and then a partition's green context last."""
        driver = self._driver
        place = self._place
        driver.context_set(place.context)
        for event in self._events:
            driver.event_destroy(event)
        driver.mem_free(self._memory)
        for module in self._modules:
            driver.module_unload(module)
        driver.stream_destroy(place.stream)
        if place.green is not None:
            driver.green_destroy(place.green)


# What a gpu's `peers` row holds, in `PeerViews`' order (layout.h): the sections of that gpu
# another gpu writes into or reads a flow's rows from.
peer_sections = (
    "global_state.workloads",
    "result.run",
    "global_state.nics",
    "global_state.flows",
    "global_state.ring_entries",
    "global_state.ring_words",
    "global_state.member_bits",
    "global_state.live_words",
    "global_state.slot_tags",
    "global_state.slot_packets",
    "global_state.peer_flags",
    "global_state.slot_spills",
    "global_state.spill_next",
    "global_state.spill_pool",
    "global_state.spill_packets",
    "sim_image.flows",
    "sim_image.flow_sent",
    "result.flows",
)
# The operation graph's counts have one home, the first gpu: a drain on any gpu counts them
# down by atomics, and nothing reads them but a drain.
_first_gpu_sections = (
    "global_state.operation_predecessors_left",
    "global_state.operation_release_ns",
    "global_state.operation_wait_joins_left",
    "global_state.operation_wait_join_ns",
    "global_state.operation_outputs_left",
    "global_state.operation_output_ns",
)
# `CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED`, `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED`.
_native_peer_atomics = 3
_peer_access_already_enabled = 704


def _refuse_gpus_without_peer_access(driver: _Driver, devices: list[int]) -> None:
    """Every gpu must reach every other's memory, atomics included, before anything is placed."""
    for one in devices:
        for other in devices:
            if one == other:
                continue
            can = ctypes.c_int()
            atomics = ctypes.c_int()
            driver.check(driver.can_access_peer(ctypes.byref(can), one, other), "ask peer access")
            driver.check(
                driver.peer_attribute(ctypes.byref(atomics), _native_peer_atomics, one, other),
                "ask peer atomics",
            )
            if not can.value or not atomics.value:
                raise KernelUnavailableError(
                    f"gpu {one} cannot reach gpu {other}'s memory "
                    f"({'no peer access' if not can.value else 'no native peer atomics'}); "
                    f"a simulation across gpus needs both between every pair"
                )


def _merged_section(sim_images, name: str) -> np.ndarray:
    """A SimResult section of the simulation, merged by id: a flow's row is its home part's alone,
    in id order there; any other id's words are written on one gpu and every other gpu's copy holds
    its starting value, which is below every written one."""
    from ultrasim.engine.lowering.library import layout, split_path

    array, _path = split_path(name)
    if array == "result.flows":
        homes = sim_images[0].section("sim_image.flow_places") >> layout().scalars["flow_row_bits"]
        merged = None
        for part, sim_image in enumerate(sim_images):
            own = homes == part
            words = sim_image.section(name).reshape(int(own.sum()), -1)
            if merged is None:
                merged = np.empty((len(homes), words.shape[1]), dtype=words.dtype)
            merged[own] = words
        return merged.reshape(-1)
    if array == "result.pass_histogram":
        return sum(sim_image.section(name) for sim_image in sim_images)
    if array == "result.phase_ns":
        return sim_images[0].section(name).copy()
    return np.maximum.reduce([sim_image.section(name) for sim_image in sim_images])


def _retain_gpu_contexts(driver: _Driver, num_gpus: int) -> tuple[list[int], list[ctypes.c_void_p]]:
    """The first `num_gpus` devices and their primary contexts, each with access to every other."""
    driver.initialize()
    count = ctypes.c_int()
    driver.check(driver.device_count(ctypes.byref(count)), "count devices")
    if count.value < num_gpus:
        raise KernelUnavailableError(
            f"this simulation spans {num_gpus} GPUs and the process sees {count.value}"
        )
    devices = []
    contexts = []
    for gpu in range(num_gpus):
        device = ctypes.c_int()
        driver.check(driver.device_get(ctypes.byref(device), gpu), "get device")
        context = ctypes.c_void_p()
        driver.check(driver.primary_context(ctypes.byref(context), device.value), "retain context")
        devices.append(device.value)
        contexts.append(context)
    _refuse_gpus_without_peer_access(driver, devices)
    for gpu, context in enumerate(contexts):
        driver.check(driver.context_set(context), "set context")
        for other, peer in enumerate(contexts):
            if other != gpu:
                enabled = driver.enable_peer_access(peer, 0)
                if enabled not in (0, _peer_access_already_enabled):
                    driver.check(enabled, f"enable gpu {gpu}'s access to gpu {other}")
    return devices, contexts


def _allocate_and_upload(
    driver: _Driver,
    devices: list[int],
    contexts: list[ctypes.c_void_p],
    functions: list,
    sim_images,
    grid_blocks: int | None,
    allocations: list[dict[str, int]],
    events: list[tuple[ctypes.c_void_p, ctypes.c_void_p]],
) -> int:
    """Each gpu's grid checked, its part's layers allocated and uploaded and its events created;
    the grid is the last gpu's."""
    from ultrasim.engine.lowering.library import blocks_most, memory_layers, threads_per_block

    grid = 0
    for gpu, (context, sim_image) in enumerate(zip(contexts, sim_images)):
        driver.check(driver.context_set(context), "set context")
        resident = ctypes.c_int()
        driver.check(
            driver.occupancy(ctypes.byref(resident), functions[gpu], threads_per_block, 0),
            "occupancy",
        )
        ceiling = resident.value * driver.attribute(devices[gpu], 16)
        grid = ceiling if grid_blocks is None else grid_blocks
        if not 0 < grid <= min(ceiling, blocks_most):
            raise KernelUnavailableError(
                f"this simulation wants {grid} co-resident blocks and gpu {gpu} keeps {ceiling}"
            )
        _refuse_past_gpu(driver, sim_image)
        for layer in memory_layers:
            handle = ctypes.c_uint64()
            driver.check(
                driver.mem_alloc(
                    ctypes.byref(handle),
                    sim_image.layers[layer][1] * sim_image.words.itemsize,
                ),
                f"allocate gpu {gpu}'s {layer}",
            )
            allocations[gpu][layer] = handle.value
        for layer in memory_layers:
            offset, length = sim_image.layers[layer]
            driver.check(
                driver.copy_to_device(
                    allocations[gpu][layer],
                    _host_at(sim_image.words, offset),
                    length * sim_image.words.itemsize,
                ),
                f"upload gpu {gpu}'s {layer}",
            )
        for event in events[gpu]:
            driver.check(driver.event_create(ctypes.byref(event), 0), "create event")
    return grid


def _place_peer_views(
    driver: _Driver,
    contexts: list[ctypes.c_void_p],
    modules: list[list],
    sim_images,
    allocations: list[dict[str, int]],
) -> None:
    """Each gpu's views, with every gpu's `peers` row and the first gpu's operation counts."""
    from ultrasim.engine.lowering.library import (
        constant_views,
        global_state_layer,
        memory_path,
        memory_sections,
        view_symbol,
    )

    def address(gpu: int, name: str) -> int:
        sim_image = sim_images[gpu]
        return _device_at(
            sim_image,
            allocations[gpu],
            sim_image.section_layer[name],
            sim_image.sections[name][0],
        )

    state_names = [
        f"{memory_path[global_state_layer]}.{name}"
        for name, _element, _unit in memory_sections[global_state_layer]
    ]
    peer_rows = np.zeros((len(contexts), len(peer_sections)), dtype=np.uint64)
    for gpu in range(len(contexts)):
        peer_rows[gpu] = [address(gpu, name) for name in peer_sections]
    for gpu, context in enumerate(contexts):
        driver.check(driver.context_set(context), "set context")
        views = constant_views(sim_images[gpu], allocations[gpu])
        state_view = views[view_symbol[global_state_layer]].view(np.uint64)
        for name in _first_gpu_sections:
            state_view[2 * state_names.index(name)] = address(0, name)
        views["peers"] = peer_rows.reshape(-1).view(np.int64)
        _place_views(driver, modules[gpu][0], views, None)


def _launch_all(
    driver: _Driver,
    contexts: list[ctypes.c_void_p],
    functions: list,
    sim_images,
    allocations: list[dict[str, int]],
    events: list[tuple[ctypes.c_void_p, ctypes.c_void_p]],
    grid: int,
    launched: list[int],
) -> list[int]:
    """Each gpu reset, then one launch a gpu, then each gpu's device time and SimResult;
    `launched` holds the gpus launched and not yet synchronized."""
    from ultrasim.engine.lowering.library import sim_result_layer, threads_per_block

    for gpu, (context, sim_image) in enumerate(zip(contexts, sim_images)):
        driver.check(driver.context_set(context), "set context")
        _reset_device_state(driver, sim_image, allocations[gpu], None)
        driver.check(driver.context_synchronize(), "settle reset")
    for gpu, context in enumerate(contexts):
        driver.check(driver.context_set(context), "set context")
        driver.check(driver.event_record(events[gpu][0], None), "record start")
        driver.check(
            driver.launch(functions[gpu], grid, 1, 1, threads_per_block, 1, 1, 0, None, None),
            f"cooperative launch on gpu {gpu}",
        )
        launched.append(gpu)
        driver.check(driver.event_record(events[gpu][1], None), "record stop")
    device_times = []
    for gpu, context in enumerate(contexts):
        driver.check(driver.context_set(context), "set context")
        driver.check(driver.event_synchronize(events[gpu][1]), "synchronize")
        elapsed = ctypes.c_float()
        driver.check(
            driver.event_elapsed_time(ctypes.byref(elapsed), *events[gpu]),
            "measure kernel device time",
        )
        device_times.append(round(elapsed.value * 1_000_000))
    launched.clear()
    for gpu, (context, sim_image) in enumerate(zip(contexts, sim_images)):
        driver.check(driver.context_set(context), "set context")
        offset, length = sim_image.layers[sim_result_layer]
        driver.check(
            driver.copy_to_host(
                _host_at(sim_image.words, offset),
                allocations[gpu][sim_result_layer],
                length * sim_image.words.itemsize,
            ),
            f"download gpu {gpu}'s SimResult",
        )
    return device_times


def _close_gpus(
    driver: _Driver,
    contexts: list[ctypes.c_void_p],
    events: list[tuple[ctypes.c_void_p, ctypes.c_void_p]],
    allocations: list[dict[str, int]],
    modules: list[list],
    launched: bool,
) -> None:
    """Each gpu settled while a launch still runs, then its events, memory and modules freed."""
    for gpu, context in enumerate(contexts):
        driver.context_set(context)
        if launched:
            try:
                driver.context_synchronize()
            except Exception:
                pass
        for event in events[gpu]:
            if event.value:
                driver.event_destroy(event)
        for allocation in allocations[gpu].values():
            driver.mem_free(allocation)
        for module in modules[gpu]:
            driver.module_unload(module)


def _part_results(
    program: SimProgram,
    parts,
    device_times: list[int],
    sections: tuple[str, ...],
    mode: str,
    num_gpus: int,
    sim_image_seconds: float,
    grid: int,
) -> dict:
    """The simulation's dict from every part's SimResult: flows merged by id, counters summed,
    finishes the latest."""
    from ultrasim.engine.lowering.library import (
        run_result_field,
        run_result_words,
        threads_per_block,
    )

    sim_images = parts.sim_images
    runs = [
        sim_image.section("result.run").reshape(-1, run_result_words)[0] for sim_image in sim_images
    ]
    failing = next((run for run in runs if run[run_result_field["failure"]]), runs[0])
    gpu_epochs = [int(run[run_result_field["epochs"]]) for run in runs]

    def summed(name: str) -> int:
        return sum(int(run[run_result_field[name]]) for run in runs)

    def latest(name: str) -> int:
        return max(int(run[run_result_field[name]]) for run in runs)

    merged = {
        name: _merged_section(sim_images, name)[: _real_rows(name, program)] for name in sections
    }
    return {
        "kernel_device_time_ns": max(device_times),
        "gpu_device_time_ns": device_times,
        "launches": [{"kernel_device_time_ns": max(device_times), "sections": merged}],
        "sections": merged,
        "num_gpus": num_gpus,
        "sim_image_seconds": sim_image_seconds,
        "part_bytes": list(parts.part_bytes),
        "cut_links": int(len(parts.cut_links)),
        "mode": mode,
        "failure": int(failing[run_result_field["failure"]]),
        "failure_detail": int(failing[run_result_field["failure_detail"]]),
        "epochs": gpu_epochs[0],
        "gpu_epochs": gpu_epochs,
        "flows": int(program.flow_count),
        "released": int(
            (_merged_section(sim_images, "result.flows.release")[: program.flow_count] & 1).sum()
        ),
        "congestion": {
            name: summed(name)
            for name in (
                "ce_marked",
                "cnp_sent",
                "rate_decreases",
                "rate_increases",
                "pfc_pauses",
                "pfc_resumes",
            )
        },
        "epoch": {name: summed(name) for name in ("port_epochs", "nic_epochs")},
        "program_finish_ns": latest("program_finish_ns"),
        "transport_finish_ns": latest("transport_finish_ns"),
        "blocks": int(grid),
        "block_threads": int(threads_per_block),
    }


def run_parts(
    program: SimProgram,
    num_gpus: int,
    *,
    cubin: Path | None = None,
    grid_blocks: int | None = None,
    epoch_limit: int = 1 << 28,
    sections: tuple[str, ...] = (),
    mode: str = default_launch_mode,
) -> dict:
    """One launch of one program cut by pod over `num_gpus` gpus of this node (`build_parts`): a
    cooperative kernel a gpu on its part, the cut links' records written straight into the
    reading gpu's delay lines, one cross-gpu barrier at each epoch's end, and the SimResults
    merged by id. The device time is the slowest gpu's."""
    from ultrasim.engine.lowering.library import launch_modes

    if mode not in launch_modes:
        raise KernelUnavailableError(f"a launch is {' or '.join(launch_modes)}, not {mode!r}")
    if num_gpus < 2:
        raise KernelUnavailableError(
            f"a simulation across gpus takes 2 GPUs or more, not {num_gpus}"
        )
    if cubin is None:
        cubin, _ = ensure_cubin(kernel_spec(program.config, num_gpus=num_gpus))
    record = cubin_record(cubin)

    driver = _Driver()
    devices, contexts = _retain_gpu_contexts(driver, num_gpus)
    modules: list[list] = [[] for _ in range(num_gpus)]
    functions = []
    allocations: list[dict[str, int]] = [{} for _ in range(num_gpus)]
    events = [(ctypes.c_void_p(), ctypes.c_void_p()) for _ in range(num_gpus)]
    launched: list[int] = []
    try:
        free_bytes = []
        pin_costs = []
        for gpu, context in enumerate(contexts):
            driver.check(driver.context_set(context), "set context")
            (function,), free, pin_bytes_per_gib = _load_cubins(driver, [cubin], modules[gpu])
            functions.append(function)
            free_bytes.append(free)
            pin_costs.append(pin_bytes_per_gib)
            # ponytail: a module State is placed on one GPU's sim image alone; parts place it
            # when a cell across GPUs runs one.
            if _module_state_views(
                driver, modules[gpu][0], (record.get("spec") or {}).get("modules", [])
            ):
                raise KernelUnavailableError(
                    f"{cubin.name} declares a module State and a simulation across GPUs places none"
                )
        building = time.perf_counter()
        parts = build_parts(
            program,
            num_gpus,
            epoch_limit=epoch_limit,
            mode=mode,
            device_bytes=min(free_bytes),
            pin_bytes_per_gib=max(pin_costs),
        )
        sim_image_seconds = time.perf_counter() - building
        sim_images = parts.sim_images
        for part, sim_image in enumerate(sim_images):
            refuse_spec_that_differs(
                record.get("spec"),
                sim_image_spec(sim_image),
                f"part {part}'s launch of {cubin.name}",
            )
        grid = _allocate_and_upload(
            driver,
            devices,
            contexts,
            functions,
            sim_images,
            grid_blocks,
            allocations,
            events,
        )
        _place_peer_views(driver, contexts, modules, sim_images, allocations)
        device_times = _launch_all(
            driver, contexts, functions, sim_images, allocations, events, grid, launched
        )
    finally:
        _close_gpus(driver, contexts, events, allocations, modules, bool(launched))
    return _part_results(
        program, parts, device_times, sections, mode, num_gpus, sim_image_seconds, grid
    )
