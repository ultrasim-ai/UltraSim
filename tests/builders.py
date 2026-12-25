# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The inputs tests build: `OpGraph` workloads, Chakra nodes, machine sections, configs, experiment
files, calibration files and small models. A builder writes only into the `tmp_path` it is given or
into memory, and reads no shipped file. A builder that needs torch, pandas or another framework
imports it inside itself, so a `cpu_only` module imports this one in the base install."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from ultrasim.engine.config.sim_config import SimConfig, config_format
from ultrasim.engine.lowering import (
    CollectiveKind,
    HardwareKind,
    HardwareResource,
    OpGraphBuilder,
    OpGraphBytes,
    chakra,
)
from ultrasim.engine.lowering.chakra_schema import et_def_pb2 as et

# ---------------------------------------------------------------------------------------------
# OpGraph workloads
#
# Each operation runs on a lane of its own, so its order is the `after` it states, unless the
# scenario is a queue (one host's issues, one stream).

GPU_STREAM = HardwareResource(HardwareKind.GPU, 0)
HOST = HardwareResource(HardwareKind.CPU, 0)


def gpu_lane(lane: int) -> HardwareResource:
    """`GPU` lane `lane`."""
    return HardwareResource(HardwareKind.GPU, lane)


def compute_chain(durations_ns: Sequence[int], *, rank_count: int = 2) -> OpGraphBytes:
    """Every rank the same chain of computes on the GPU stream: position i lasts
    `durations_ns[i]` and follows position i - 1."""
    builder = OpGraphBuilder(rank_count)
    for rank in range(rank_count):
        for position, duration_ns in enumerate(durations_ns):
            after = [position - 1] if position else []
            builder.add_compute(rank, f"compute_{position}", GPU_STREAM, duration_ns, after=after)
    return builder.build()


def issue_chain(host_ns: Sequence[int]) -> OpGraphBytes:
    """Two ranks, each: kernels k0 (10 ns), k1 (10 ns, after k0), k2 (1,000 ns, after k1), a host
    sync of `host_ns[3]` after k2, and k4 (1 ns, after k2); kernel i issued by a host operation of
    `host_ns[i]`, the host's operations one after another on its lane. Positions: host 0, k0 1,
    host 2, k1 3, host 4, k2 5, sync 6, host 7, k4 8."""
    builder = OpGraphBuilder(2)
    for rank in range(2):
        issue = builder.add_compute(rank, "issue_0", HOST, host_ns[0])
        kernel = builder.add_compute(rank, "kernel_0", gpu_lane(1), 10, after=[issue])
        for index, duration_ns in ((1, 10), (2, 1_000)):
            issue = builder.add_compute(rank, f"issue_{index}", HOST, host_ns[index])
            kernel = builder.add_compute(
                rank, f"kernel_{index}", gpu_lane(1), duration_ns, after=[kernel, issue]
            )
        last = kernel
        sync = builder.add_compute(rank, "sync_3", HOST, host_ns[3], after=[last])
        issue = builder.add_compute(rank, "issue_4", HOST, host_ns[4], after=[sync])
        builder.add_compute(rank, "kernel_4", gpu_lane(1), 1, after=[last, issue])
    return builder.build()


def concurrent_sends(
    pairs: Sequence[tuple[int, int]],
    payload_bytes: int,
    launch_latency_ns: int | None,
    rank_count: int,
) -> OpGraphBytes:
    """One message of `payload_bytes` a (source, destination) pair, every one released at the
    start, each send and receive on a lane of its own; a rank's sends come before its receives.
    `launch_latency_ns` None: the pair's direct latency."""
    builder = OpGraphBuilder(rank_count)
    messages = [
        builder.add_message(source, destination, payload_bytes) for source, destination in pairs
    ]
    lanes = [0] * rank_count
    for message, (source, _) in zip(messages, pairs):
        builder.add_send(
            source,
            f"send_{message}",
            gpu_lane(lanes[source]),
            message,
            launch_latency_ns=launch_latency_ns,
        )
        lanes[source] += 1
    for message, (_, destination) in zip(messages, pairs):
        builder.add_receive(
            destination, f"receive_{message}", gpu_lane(lanes[destination]), message
        )
        lanes[destination] += 1
    return builder.build()


def send_pair(
    payload_bytes: int,
    launch_latency_ns: int | None,
    *,
    source: int = 0,
    destination: int = 1,
    rank_count: int = 2,
) -> OpGraphBytes:
    """One message of `payload_bytes` from `source` to `destination`, released at the start."""
    return concurrent_sends(((source, destination),), payload_bytes, launch_latency_ns, rank_count)


def collective(
    kind: CollectiveKind,
    rank_count: int,
    payload_bytes: int,
    *,
    group: Sequence[int] | None = None,
    uses_vllm_all_reduce: bool = False,
) -> OpGraphBytes:
    """One collective of `kind` and `payload_bytes` over `group` (None: every rank), launched at
    position 0 and waited for at position 1, on each rank of the group; a rank outside the group
    holds no operation. A broadcast's root is the group's first rank."""
    group = tuple(range(rank_count)) if group is None else tuple(group)
    builder = OpGraphBuilder(rank_count)
    call = builder.add_collective(
        kind,
        payload_bytes,
        group,
        root=group[0] if kind == CollectiveKind.BROADCAST else None,
        uses_vllm_all_reduce=uses_vllm_all_reduce,
    )
    for rank in group:
        launch = builder.add_launch(rank, "collective", gpu_lane(0), call)
        builder.add_wait(rank, "collective_wait", gpu_lane(1), [launch], after=[launch])
    return builder.build()


# ---------------------------------------------------------------------------------------------
# Chakra nodes, in the form ASTRA-sim reads, for the Chakra input (`chakra_conversion.cc`) and the
# chakra_et experiment


def compute_node(
    node_id: int,
    duration_micros: int,
    *,
    is_cpu_op: bool | None = None,
    ctrl_deps: Sequence[int] = (),
    data_deps: Sequence[int] = (),
    name: str | None = None,
) -> et.Node:
    """A compute node of `duration_micros` after the nodes `ctrl_deps` and `data_deps`; its
    `is_cpu_op` unset when None, its name `compute_<id>` when None."""
    attributes = {} if is_cpu_op is None else {"is_cpu_op": is_cpu_op}
    node = chakra.node(
        node_id,
        name or f"compute_{node_id}",
        et.COMP_NODE,
        attributes,
        ctrl_deps=ctrl_deps,
        data_deps=data_deps,
    )
    node.duration_micros = duration_micros
    return node


def send_node(
    node_id: int, destination: int, comm_size: int, *, tag: int = 0, ctrl_deps: Sequence[int] = ()
) -> et.Node:
    """The sender's half of one message of `comm_size` bytes to rank `destination` under the
    `comm_tag` `tag`."""
    attributes = {"comm_dst": destination, "comm_size": comm_size, "comm_tag": tag}
    return chakra.node(
        node_id, f"send_{node_id}", et.COMM_SEND_NODE, attributes, ctrl_deps=ctrl_deps
    )


def receive_node(
    node_id: int, source: int, comm_size: int, *, tag: int = 0, ctrl_deps: Sequence[int] = ()
) -> et.Node:
    """The receiver's half of the message `send_node` sends from rank `source` under the
    `comm_tag` `tag`."""
    attributes = {"comm_src": source, "comm_size": comm_size, "comm_tag": tag}
    return chakra.node(
        node_id, f"receive_{node_id}", et.COMM_RECV_NODE, attributes, ctrl_deps=ctrl_deps
    )


def send_pair_nodes(
    payload_bytes: int, *, source: int = 0, destination: int = 1, rank_count: int = 2
) -> list[tuple[et.Node, ...]]:
    """Each rank's Chakra nodes of one message of `payload_bytes` from `source` to `destination`,
    released at the start; every other rank holds no node."""
    rank_nodes: list[tuple[et.Node, ...]] = [()] * rank_count
    rank_nodes[source] = (send_node(1, destination, payload_bytes),)
    rank_nodes[destination] = (receive_node(1, source, payload_bytes),)
    return rank_nodes


def read_chakra(tmp_path: Path, rank_nodes: Sequence[Sequence[et.Node]]) -> OpGraphBytes:
    """`rank_nodes` written as Chakra files `tmp_path`/chakra/trace.<r>.et and read back: the
    `OpGraph` they convert to."""
    from ultrasim.engine.lowering import read_corpus, write_corpus

    prefix = Path(tmp_path) / "chakra" / "trace"
    write_corpus(rank_nodes, prefix)
    return read_corpus(prefix)


# ---------------------------------------------------------------------------------------------
# Machine sections and configs


def _link(source: int, destination: int, kind: str, bandwidth: str, latency: str) -> dict:
    return {
        "src": source,
        "dst": destination,
        "kind": kind,
        "bandwidth": bandwidth,
        "latency": latency,
    }


def mesh_machine(
    gpu_count: int,
    *,
    bandwidth: str = "100Gbps",
    latency: str = "1us",
    gpu_servers: Sequence[int] | None = None,
    compute_capability: str = "9.0",
) -> dict:
    """A machine section of GPUs only, one `gpu-gpu` wire a pair; GPU g on server
    `gpu_servers[g]`, every GPU on server 0 when None; its `accelerator` holds
    `compute_capability`."""
    gpu_servers = [0] * gpu_count if gpu_servers is None else list(gpu_servers)
    nodes = [{"id": gpu, "type": "gpu", "server": gpu_servers[gpu]} for gpu in range(gpu_count)]
    links = [
        _link(source, destination, "gpu-gpu", bandwidth, latency)
        for source in range(gpu_count)
        for destination in range(source + 1, gpu_count)
    ]
    return {
        "topology": {"nodes": nodes, "switch_ids": [], "links": links},
        "accelerator": {"compute_capability": compute_capability},
    }


def clos_machine(
    *,
    gpus_per_leaf: int = 2,
    access_bandwidth: str = "200Gbps",
    corridor_bandwidth: str = "100Gbps",
    access_latency: str = "1us",
    corridor_latency: str = "1us",
    compute_capability: str = "9.0",
) -> dict:
    """A machine section of two leaves of `gpus_per_leaf` GPUs and one spine: each leaf's GPUs one
    server, GPUs numbered first, then the leaves, then the spine; its `accelerator` holds
    `compute_capability`."""
    gpu_count = 2 * gpus_per_leaf
    leaves = (gpu_count, gpu_count + 1)
    spine = gpu_count + 2
    nodes = [{"id": gpu, "type": "gpu", "server": gpu // gpus_per_leaf} for gpu in range(gpu_count)]
    nodes += [{"id": leaf, "type": "leaf_switch"} for leaf in leaves]
    nodes += [{"id": spine, "type": "spine_switch"}]
    links = [
        _link(gpu, leaves[gpu // gpus_per_leaf], "gpu-leaf", access_bandwidth, access_latency)
        for gpu in range(gpu_count)
    ]
    links += [
        _link(leaf, spine, "leaf-spine", corridor_bandwidth, corridor_latency) for leaf in leaves
    ]
    return {
        "topology": {"nodes": nodes, "switch_ids": [*leaves, spine], "links": links},
        "accelerator": {"compute_capability": compute_capability},
    }


def nvswitch_machine(
    gpu_count: int, *, server_count: int = 1, compute_capability: str = "9.0"
) -> dict:
    """A machine section of `server_count` servers sharing `gpu_count` GPUs evenly: each server's
    GPUs on its own NVSwitch (3,600 Gb/s, 200 ns) and every GPU on one leaf (400 Gb/s, 500 ns);
    GPUs first, then the NVSwitches, then the leaf. Its `accelerator` holds `compute_capability`,
    which NCCL's tuner reads."""
    gpus_per_server = gpu_count // server_count
    nvswitches = [gpu_count + server for server in range(server_count)]
    leaf = gpu_count + server_count
    nodes = [
        {"id": gpu, "type": "gpu", "server": gpu // gpus_per_server} for gpu in range(gpu_count)
    ]
    nodes += [
        {"id": nvswitch, "type": "nvswitch", "server": server}
        for server, nvswitch in enumerate(nvswitches)
    ]
    nodes += [{"id": leaf, "type": "leaf_switch"}]
    links = [
        _link(gpu, nvswitches[gpu // gpus_per_server], "gpu-nvswitch", "3600Gbps", "200ns")
        for gpu in range(gpu_count)
    ]
    links += [_link(gpu, leaf, "gpu-leaf", "400Gbps", "500ns") for gpu in range(gpu_count)]
    return {
        "topology": {"nodes": nodes, "switch_ids": [*nvswitches, leaf], "links": links},
        "accelerator": {"compute_capability": compute_capability},
    }


# The NIC machine: two servers of four GPUs, a server's GPUs 0 and 1 on one leaf and 2 and 3 on
# another, one spine over the four leaves. A server's GPUs 0 and 3 have a PIX NIC; GPU 1's home is
# GPU 3's NIC and GPU 2's home GPU 0's.
_NIC_NVSWITCHES = {0: 8, 1: 9}
_NIC_LEAVES = {0: 10, 1: 10, 2: 11, 3: 11, 4: 12, 5: 12, 6: 13, 7: 13}
_NIC_SPINE = 14
_NIC_PIX = {0, 3}
_NIC_HOME = {0: 0, 1: 3, 2: 0, 3: 3}


def nic_machine(*, compute_capability: str = "9.0") -> dict:
    """The eight-GPU two-server machine section whose GPUs declare `nic.pix` and `nic.home`: a
    server's GPUs 0, 1 on leaf 10 (12 on the second server) and 2, 3 on leaf 11 (13), spine 14,
    NVSwitches 8 and 9; GPUs 0 and 3 of a server are PIX, GPU 1's home is GPU 3 and GPU 2's
    GPU 0; its `accelerator` holds `compute_capability`."""
    nodes = []
    for gpu in range(8):
        first = gpu // 4 * 4
        nic = {"pix": gpu % 4 in _NIC_PIX, "home": first + _NIC_HOME[gpu % 4]}
        nodes.append({"id": gpu, "type": "gpu", "server": gpu // 4, "nic": nic})
    nodes += [
        {"id": nvswitch, "type": "nvswitch", "server": server}
        for server, nvswitch in _NIC_NVSWITCHES.items()
    ]
    nodes += [{"id": leaf, "type": "leaf_switch"} for leaf in (10, 11, 12, 13)]
    nodes += [{"id": _NIC_SPINE, "type": "spine_switch"}]
    links = [
        _link(gpu, _NIC_NVSWITCHES[gpu // 4], "gpu-nvswitch", "400Gbps", "10ns") for gpu in range(8)
    ]
    links += [_link(gpu, _NIC_LEAVES[gpu], "gpu-leaf", "400Gbps", "10ns") for gpu in range(8)]
    links += [_link(leaf, _NIC_SPINE, "leaf-spine", "200Gbps", "10ns") for leaf in (10, 11, 12, 13)]
    return {
        "topology": {
            "nodes": nodes,
            "switch_ids": [8, 9, 10, 11, 12, 13, _NIC_SPINE],
            "links": links,
        },
        "accelerator": {"compute_capability": compute_capability},
    }


def machine_config(machine: Mapping, **network) -> SimConfig:
    """The `SimConfig` of the machine section `machine` and the `network` settings, by
    `SimConfig`'s field names, read as a configuration file's content; no file is written."""
    declared = {"format": config_format, "machine": dict(machine), **network}
    return SimConfig.from_dict(declared, Path("machine_config.json"))


def mesh_config(gpu_count: int, **network) -> SimConfig:
    """Config A: `mesh_machine(gpu_count)` (100 Gb/s, 1 us a wire), DCQCN defaults, `network`
    over them."""
    return machine_config(mesh_machine(gpu_count), **network)


def clos_dcqcn_config(**network) -> SimConfig:
    """Config B: `clos_machine()` (two leaves of two GPUs, one spine, a 100 Gb/s corridor under
    200 Gb/s access), DCQCN with PFC armed, `network` over them."""
    return machine_config(clos_machine(), **network)


def sim_config_file(
    tmp_path: Path, gpu_count: int, *, server_count: int = 1, serving: Mapping | None = None
) -> Path:
    """`tmp_path`/config.json: an `ultrasim.config.v1` file on `nvswitch_machine(gpu_count,
    server_count)` with the serving loop's `serving` section, none when None."""
    declared = {
        "format": config_format,
        "machine": nvswitch_machine(gpu_count, server_count=server_count),
    }
    if serving is not None:
        declared["serving"] = dict(serving)
    path = Path(tmp_path) / "config.json"
    path.write_text(json.dumps(declared), encoding="utf-8")
    return path


# The H20's datasheet, written out here so no builder reads a shipped machine profile.
h20_accelerator = {
    "peak_tflops_mm": 148,
    "peak_tflops_math": 44,
    "peak_memory_bandwidth_GBps": 4000,
    "peak_tflops_mm_fp8": 296,
    "gpu_memory_bytes": 102010781696,
    "multiprocessor_count": 78,
}


def machine_profile_dir(
    tmp_path: Path,
    *,
    gpu_count: int = 2,
    server_count: int = 1,
    accelerator: Mapping | None = None,
    switch_server: int | None = 0,
    units: Mapping | None = None,
    compute_capability: str = "9.0",
    gpu_link_count: int = 1,
    leaf_switch: bool = False,
) -> Path:
    """`tmp_path`/machine_profile, a machine profile directory: its `machine.json` declares
    `gpu_count` H20 GPUs shared evenly by `server_count` servers, GPUs first, then one NVSwitch a
    server, `gpu_link_count` parallel `gpu-nvswitch` links between each GPU and its switch, its
    `metadata` (with `astra_ns3`), `accelerator` (the H20's datasheet when None) with
    `compute_capability` first, so an `accelerator` that holds one overrides it, the payload MTU and
    the three profile keys. With one server, its switch names `switch_server` as its server, none
    when None (a switch every composed copy shares, so composed servers reach each other); with
    more, each switch names its own. `units`, top-level keys written into the profile itself, such
    as the memory units a machine profile refuses. `leaf_switch` adds one leaf switch after the
    NVSwitches, every GPU linked to it (400 Gb/s, 500 ns), as a real node's machine profile has:
    a simulation's switch ports take their buffer from a fabric switch, which an NVSwitch is not,
    so a machine whose only switch is an NVSwitch is refused at launch."""
    gpus_per_server = gpu_count // server_count
    nodes = [
        {
            "id": gpu,
            "type": "gpu",
            "server": gpu // gpus_per_server,
            "local_index": gpu % gpus_per_server,
            "gpu_type": "H20",
        }
        for gpu in range(gpu_count)
    ]
    switches = []
    for server in range(server_count):
        switch = {"id": gpu_count + server, "type": "nvswitch"}
        if server_count > 1:
            switch["server"] = server
        elif switch_server is not None:
            switch["server"] = switch_server
        switches.append(switch)
    links = [
        _link(gpu, gpu_count + gpu // gpus_per_server, "gpu-nvswitch", "3600Gbps", "200ns")
        for gpu in range(gpu_count)
        for _ in range(gpu_link_count)
    ]
    if leaf_switch:
        leaf = gpu_count + server_count
        switches.append({"id": leaf, "type": "leaf_switch"})
        links += [_link(gpu, leaf, "gpu-leaf", "400Gbps", "500ns") for gpu in range(gpu_count)]
    machine = {
        "metadata": {
            "num_nodes": server_count,
            "num_gpus": gpu_count,
            "num_gpus_per_node": gpus_per_server,
            "astra_ns3": {
                "node_count": gpu_count + len(switches),
                "switch_count": len(switches),
                "link_count": len(links),
            },
        },
        "accelerator": {
            "compute_capability": compute_capability,
            **(h20_accelerator if accelerator is None else accelerator),
        },
        "topology": {
            "nodes": nodes + switches,
            "switch_ids": [switch["id"] for switch in switches],
            "links": links,
        },
    }
    declared = {
        "machine": machine,
        "payload_mtu_bytes": 4096,
        "graph_kernel_gap_ns": 50.0,
        "eager_kernel_gap_ns": 1000.0,
        "pcie_bytes_per_s": 64_000_000_000,
        **(units or {}),
    }
    directory = Path(tmp_path) / "machine_profile"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "machine.json").write_text(json.dumps(declared, indent=1), encoding="utf-8")
    return directory


# ---------------------------------------------------------------------------------------------
# Experiment, workload and calibration files


def chakra_et_experiment(
    tmp_path: Path,
    machine: Mapping,
    rank_nodes: Sequence[Sequence[et.Node]],
    *,
    network: Mapping | None = None,
    sweep: Mapping | None = None,
):
    """A chakra_et `Experiment` of the Chakra nodes `rank_nodes` on the machine section `machine`:
    one file a rank, `tmp_path`/traces/trace.<r>.et, `hardware.network` the `network` settings,
    `sweep` the sweep."""
    from ultrasim.engine.lowering import write_corpus
    from ultrasim.experiment import Experiment

    prefix = Path(tmp_path) / "traces" / "trace"
    write_corpus(rank_nodes, prefix)
    hardware = {"machine": dict(machine)}
    if network:
        hardware["network"] = dict(network)
    declared = {"hardware": hardware, "chakra_et": {"prefix": str(prefix)}}
    if sweep:
        declared["sweep"] = dict(sweep)
    return Experiment.from_dict(declared)


def experiment_yaml(tmp_path: Path, declared: Mapping, *, name: str = "experiment.yaml") -> Path:
    """`tmp_path`/`name`: the Experiment mapping `declared` (`Experiment.to_dict()`, or one a
    refusal test writes) as YAML."""
    path = Path(tmp_path) / name
    path.write_text(yaml.safe_dump(dict(declared), sort_keys=False), encoding="utf-8")
    return path


def workload_file(tmp_path: Path, steps: Sequence[Mapping], *, name: str = "workload.json") -> Path:
    """`tmp_path`/`name`: a workload file whose step i is `steps[i]` (its `sequences` and, where
    given, `moe_loads`) with `step` i."""
    document = {"steps": [{"step": index, **step} for index, step in enumerate(steps)]}
    path = Path(tmp_path) / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def serving_mapping(instances: Sequence[Mapping], *, options: Mapping | None = None) -> dict:
    """The mapping of a serving Experiment of the vLLM engine over `instances` (each `role`,
    `gpus` and, where given, `options`), `serving.options` the `options`, none when None; its
    model and workload file are names no loader reads."""
    gpus = sorted({gpu for instance in instances for gpu in instance["gpus"]})
    serving = {"engine": "vllm"}
    if options:
        serving["options"] = dict(options)
    serving["instances"] = [dict(instance) for instance in instances]
    return {
        "model": "tiny_model",
        "hardware": {"gpu": "H20", "gpus": len(gpus)},
        "serving": serving,
        "workload": {"file": "workload.json"},
    }


def calibration_directory(tmp_path: Path, name: str, files: Mapping[str, object]) -> Path:
    """`tmp_path`/`name`, a calibration directory holding `files`: each a path relative to it and
    its content, text or bytes as given, a mapping as JSON."""
    directory = Path(tmp_path) / name
    for relative, content in files.items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        elif isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_text(json.dumps(content), encoding="utf-8")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_profiling_run(
    calibration: Path, gpu: str, run_id: str, op_directory_to_calls: Mapping[str, Sequence]
) -> Path:
    """`calibration`/operators/`gpu`/`run_id`, a run holding each op directory's `ProfiledOpCall`s
    (`op_directory_to_calls`) as its `points.csv`; returns the run."""
    from ultrasim.frontend.compute_modeling.pricing import write_profiled_op_calls

    run = Path(calibration) / "operators" / gpu / run_id
    run.mkdir(parents=True, exist_ok=True)
    for directory, calls in op_directory_to_calls.items():
        write_profiled_op_calls(run / directory / "points.csv", calls)
    return run


def host_tables(
    tmp_path: Path,
    category_rows: Sequence[tuple],
    *,
    cuda_rows: Sequence[tuple] = (),
) -> tuple[Path, Path]:
    """(`tmp_path`/host_costs.csv, `tmp_path`/cuda_terms.csv): the category table of
    `category_rows`, each (category, framework, unit, ns), and the CUDA term table of `cuda_rows`,
    each (term, variant, unit, ns, source), headers only when empty."""
    from ultrasim.frontend.host_cost import HostProfile

    tables = []
    for name, columns, rows in (
        ("host_costs.csv", HostProfile.columns, category_rows),
        ("cuda_terms.csv", HostProfile.cuda_columns, cuda_rows),
    ):
        path = Path(tmp_path) / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
        tables.append(path)
    return tables[0], tables[1]


def span_lines(
    tmp_path: Path, pid: int, spans: Sequence[Mapping], *, measured_at_ns: int | None = None
) -> Path:
    """`tmp_path` as a span directory: `spans.<pid>.jsonl` holds one line a mapping of `spans`
    (each at least `id`, `kind`, `t0_ns`, `t1_ns`), the other fields of a span line defaulted:
    role `driver`, engine `vllm`, mechanism `probe` (None for an outer span), target
    `probe:<mechanism>`, parent None, count 1, both stream flags None. `measured_at_ns`, the
    process's measured mark (`measured.<pid>.json`), none when None."""
    lines = []
    for span in spans:
        mechanism = span.get("mechanism", None if span["kind"] == "outer" else "probe")
        line = {
            "role": "driver",
            "pid": pid,
            "parent": None,
            "target": f"probe:{mechanism}",
            "engine": "vllm",
            "mechanism": mechanism,
            "count": 1,
            "stream_idle": None,
            "stream_idle_exit": None,
            **span,
        }
        lines.append(json.dumps(line))
    directory = Path(tmp_path)
    (directory / f"spans.{pid}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if measured_at_ns is not None:
        mark = {"pid": pid, "t_ns": measured_at_ns}
        (directory / f"measured.{pid}.json").write_text(json.dumps(mark), encoding="utf-8")
    return directory


# ---------------------------------------------------------------------------------------------
# Serving steps


def step_timing(
    base_ns: float,
    *,
    graph_kernels: int = 0,
    attention_calls: Sequence = (),
    label_to_ms: Mapping[str, float] | None = None,
):
    """A step shape's `StepTiming`: `base_ns` its launch, less its attention calls, `graph_kernels`
    the kernels its CUDA graphs launch, `attention_calls` those calls, `label_to_ms` the priced ms
    of `base_ns` at each label (None: all of `base_ns`, at `measured`); its `SimCall` used once,
    rank 0 computing for `base_ns`."""
    from ultrasim.frontend.serving.loop import StepTiming
    from ultrasim.frontend.task import SimCall

    sim_call = SimCall(
        workload=None,
        config=Path("config.json"),
        finish_ns=round(base_ns),
        compute_s=base_ns / 1e9,
        collective_s=0.0,
        trace_s=0.0,
        lower_s=0.0,
        launch_s=0.0,
        kernel_device_s=0.0,
        uses=1,
    )
    if label_to_ms is None:
        label_to_ms = {"measured": base_ns / 1e6}
    return StepTiming(
        sim_call,
        [],
        round(base_ns),
        graph_kernels,
        base_ns,
        tuple(attention_calls),
        dict(label_to_ms),
    )


# ---------------------------------------------------------------------------------------------
# Kernel scenarios


def ack_burst_program(*, incast_bytes: int = 1_000_000):
    """Ranks 0 and 1 each send `incast_bytes` to rank 2 while rank 2 sends four times that to rank
    3, on one switch of 1,000 Gb/s, 200 ns wires: rank 3's ACKs queue behind the incast's backlog
    on the switch's port to rank 2 and leave together when it drains. Compiled."""
    from ultrasim.engine.config.physical_topology import SingleSwitchBuilder
    from ultrasim.engine.lowering.program import SimProgram

    sends = ((0, 2, incast_bytes), (1, 2, incast_bytes), (2, 3, 4 * incast_bytes))
    builder = OpGraphBuilder(4)
    lanes = [0] * 4
    for source, destination, payload_bytes in sends:
        message = builder.add_message(source, destination, payload_bytes)
        builder.add_send(
            source, f"send_{message}", gpu_lane(lanes[source]), message, launch_latency_ns=200
        )
        builder.add_receive(
            destination, f"receive_{message}", gpu_lane(lanes[destination]), message
        )
        lanes[source] += 1
        lanes[destination] += 1
    topology = SingleSwitchBuilder(
        rank_count=4, link_bandwidth="1000Gbps", link_latency="200ns"
    ).build()
    config = SimConfig(physical_topology=topology, payload_mtu_bytes=1000)
    return SimProgram.compile(builder.build(), config)


def switch_pause_scenario(*, bandwidth: str = "200Gbps", flow_bytes: int = 32_000):
    """Two all-gathers on the two-leaf Clos at `bandwidth` a wire (200 ns access, 400 ns corridor),
    ranks 0 and 2 and ranks 1 and 3, `flow_bytes` a flow: both senders of a leaf fill its one
    uplink, so each switch ingress fills faster than it drains, pauses its sender and resumes it.
    The switch buffer leaves a leaf a 65,536-byte budget beyond its ports' headroom and reserves;
    ACKs share the data queue. Compiled."""
    from ultrasim.engine.lowering.program import SimProgram

    gbps = int(bandwidth.removesuffix("Gbps"))
    # Three bandwidth-delay products of headroom over a leaf's two 200 ns ports and its 400 ns one.
    headroom_bytes = 3 * gbps * (2 * 200 + 400) // 8
    machine = clos_machine(
        access_bandwidth=bandwidth,
        corridor_bandwidth=bandwidth,
        access_latency="200ns",
        corridor_latency="400ns",
    )
    config = machine_config(
        machine,
        payload_mtu_bytes=1000,
        switch_buffer_bytes=headroom_bytes + 3 * 4 * 1024 + 64 * 1024,
        ack_high_priority=False,
    )
    launch_ns = (5, 9, 5, 9)
    overlap_ns = (500, 40, 60, 80)
    builder = OpGraphBuilder(4)
    calls = [
        builder.add_collective(CollectiveKind.ALL_GATHER, 2 * flow_bytes, group)
        for group in ((0, 2), (1, 3))
    ]
    for rank in range(4):
        before = builder.add_compute(rank, "before", gpu_lane(0), launch_ns[rank])
        launch = builder.add_launch(rank, "all_gather", gpu_lane(1), calls[rank % 2], [before])
        overlap = builder.add_compute(rank, "overlap", gpu_lane(2), overlap_ns[rank], [launch])
        wait = builder.add_wait(rank, "all_gather_wait", gpu_lane(3), [launch], [overlap])
        builder.add_compute(rank, "after", gpu_lane(4), 2, [wait])
    return SimProgram.compile(builder.build(), config)


def serve_grid_all_reduce(tmp_path: Path, gpu_count: int, message_bytes: int, row_ns: float):
    """One vLLM all-reduce of `message_bytes` over `gpu_count` GPUs of one NVSwitch server whose
    machine names a vLLM collective table of one row, written to `tmp_path`: that all-reduce at
    `row_ns`. NCCL's tuner on (32 channels, NVLS off), a 4,096-byte MTU. Compiled."""
    from ultrasim.engine.lowering.program import SimProgram

    table = Path(tmp_path) / "vllm_table"
    elements = message_bytes // 2  # the table counts bf16 elements
    table.with_suffix(".csv").write_text(
        "op_name,num_gpus,message_size,latency\n"
        f"all_reduce,{gpu_count},{elements},{row_ns / 1e6!r}\n",
        encoding="utf-8",
    )
    machine = nvswitch_machine(gpu_count)
    machine["collective_tables"] = {"vllm": str(table)}
    config = machine_config(
        machine, payload_mtu_bytes=4096, nccl_channels=32, nccl_nvls_enabled=False
    )
    all_reduce = collective(
        CollectiveKind.ALL_REDUCE, gpu_count, message_bytes, uses_vllm_all_reduce=True
    )
    return SimProgram.compile(all_reduce, config)


# ---------------------------------------------------------------------------------------------
# Models


def toy_layer_model(
    hidden_size: int,
    *,
    layer_count: int = 2,
    has_all_reduce: bool = False,
    group: Sequence[int] | None = None,
):
    """A torch `Sequential` of `layer_count` blocks, each a `Linear(hidden_size, hidden_size)`
    named `linear`; with `has_all_reduce`, each block all-reduces its output over the default group
    when `group` is None, else over one process group of the ranks `group`, which the first forward
    makes (`dist.new_group`), so the model can be built before torch.distributed or a recording is
    ready. Needs torch."""
    import torch
    import torch.distributed as dist

    process_groups = []

    def process_group():
        if group is None:
            return None
        if not process_groups:
            process_groups.append(dist.new_group(list(group)))
        return process_groups[0]

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(hidden_size, hidden_size)

        def forward(self, inputs):
            outputs = self.linear(inputs)
            if has_all_reduce:
                dist.all_reduce(outputs, group=process_group())
            return outputs

    return torch.nn.Sequential(*(Layer() for _ in range(layer_count)))


_family_to_architecture = {
    "qwen3": "Qwen3ForCausalLM",
    "qwen3_moe": "Qwen3MoeForCausalLM",
    "llama": "LlamaForCausalLM",
}


def tiny_hf_config(
    tmp_path: Path,
    family: str,
    *,
    layer_count: int = 2,
    hidden_size: int = 64,
    head_count: int = 4,
    kv_head_count: int = 2,
) -> Path:
    """`tmp_path`/tiny_<family>, a model directory holding a Hugging Face `config.json` of the
    `family` (`qwen3`, `qwen3_moe`, `llama`) at these sizes, bf16, a 1,024-token context and a
    1,024-token vocabulary; no weights. Every `qwen3_moe` layer routes a token to 2 of 4 experts of
    `hidden_size` intermediate."""
    config = {
        "architectures": [_family_to_architecture[family]],
        "model_type": family,
        "num_hidden_layers": layer_count,
        "hidden_size": hidden_size,
        "intermediate_size": 4 * hidden_size,
        "num_attention_heads": head_count,
        "num_key_value_heads": kv_head_count,
        "head_dim": hidden_size // head_count,
        "max_position_embeddings": 1024,
        "vocab_size": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    if family == "qwen3_moe":
        config |= {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": hidden_size,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
        }
    directory = Path(tmp_path) / f"tiny_{family}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    return directory


# ---------------------------------------------------------------------------------------------
# Pipeline stages of a training mini-batch


def build_stage_schedule(
    stage_index: int, stage_count: int, micro_batch_count: int, boundary_bytes: int
) -> tuple:
    """Stage `stage_index`'s events in a 1F1B mini-batch of at least `stage_count` micro-batches:
    a forward pass warms up each stage after it, then forward and backward passes alternate, then
    the backward passes left run. Each exchange with the neighbours issues its transfers, waits for
    each and drains once."""
    from ultrasim.frontend.training import pipeline

    lower, upper = stage_index - 1, stage_index + 1
    events: list = []

    def exchange(*transfers: tuple[bool, int]) -> None:
        issued = [
            pipeline.Transfer(is_send, peer, boundary_bytes)
            for is_send, peer in transfers
            if 0 <= peer < stage_count
        ]
        if issued:
            first = len(events)
            events.extend(issued)
            events.extend(pipeline.TransferWait(first + index) for index in range(len(issued)))
            events.append(pipeline.Drain())

    warmup_count = stage_count - 1 - stage_index
    alternating_count = micro_batch_count - warmup_count
    for _ in range(warmup_count):
        exchange((False, lower))
        events.append(pipeline.PassStart(is_backward=False))
        exchange((True, upper))
    exchange((False, lower))
    for index in range(alternating_count):
        events.append(pipeline.PassStart(is_backward=False))
        exchange((True, upper), (False, upper))
        events.append(pipeline.PassStart(is_backward=True))
        if index + 1 < alternating_count:
            exchange((True, lower), (False, lower))
        else:
            exchange((True, lower))
    for _ in range(warmup_count):
        exchange((False, upper))
        events.append(pipeline.PassStart(is_backward=True))
        exchange((True, lower))
    return tuple(events)


def build_pipeline_stages(
    stage_count: int,
    micro_batch_count: int,
    *,
    tensor_parallel_size: int = 1,
    data_parallel_size: int = 1,
    boundary_bytes: int = 4096,
) -> tuple:
    """The `StageTrace` of each of `stage_count` stages, recorded on the first rank of its block of
    tensor parallel x data parallel ranks, tensor parallel innermost: each pass a compute, and at
    tensor parallel > 1 an all-reduce of 1,024 bytes and its wait; the events of
    `build_stage_schedule`; a gradient zeroing of one compute; at data parallel > 1 a gradient sync,
    a reduce-scatter of 1,000 bytes a stage up to it and its wait; an optimizer step of an
    all-reduce of 4 bytes over the world, its wait and a compute. Stage s holds 100 x (s + 1)
    dense parameters, and its computes do 1,000 x (s + 1) FLOPs forward and twice that backward."""
    from ultrasim.frontend import tracing
    from ultrasim.frontend.training.pipeline import StageTrace

    block_size = tensor_parallel_size * data_parallel_size
    world_size = stage_count * block_size

    def compute(name: str, **fields) -> tracing.Operation:
        return tracing.Operation(name=name, **fields)

    def launch_and_wait(kind, payload_bytes, group, launch_id, **fields) -> list:
        name = kind.name.lower()
        return [
            tracing.Operation(
                name=name,
                bytes=payload_bytes,
                collective=kind,
                group_ranks=tuple(group),
                launch_id=launch_id,
                **fields,
            ),
            tracing.Operation(name=f"{name}_wait", waited_launch_id=launch_id, **fields),
        ]

    stages = []
    for stage_index in range(stage_count):
        first_rank = stage_index * block_size
        tensor_group = range(first_rank, first_rank + tensor_parallel_size)
        data_group = range(first_rank, first_rank + block_size, tensor_parallel_size)
        flops = 1_000 * (stage_index + 1)
        operations = []
        for name, is_backward in (("mm.default", False), ("mm_backward.default", True)):
            operations.append(compute(name, flops=flops * (1 + is_backward), backward=is_backward))
            if tensor_parallel_size > 1:
                operations += launch_and_wait(
                    CollectiveKind.ALL_REDUCE,
                    1_024,
                    tensor_group,
                    int(is_backward),
                    backward=is_backward,
                )
        gradient_sync = []
        if data_parallel_size > 1:
            gradient_sync = launch_and_wait(
                CollectiveKind.REDUCE_SCATTER, 1_000 * (stage_index + 1), data_group, 0
            )
        optimizer_step = [
            *launch_and_wait(CollectiveKind.ALL_REDUCE, 4, range(world_size), 0),
            compute("_fused_adam_.default"),
        ]
        scopes = {
            "gradient_sync": tracing.Trace(world_size, gradient_sync),
            "optimizer_step": tracing.Trace(world_size, optimizer_step),
            "gradient_zeroing": tracing.Trace(world_size, [compute("zero_.default")]),
        }
        parameter_count = 100 * (stage_index + 1)
        stages.append(
            StageTrace(
                stage_index,
                tracing.Trace(world_size, operations, scopes=scopes),
                {"expert": 0, "dense": parameter_count, "gradient_elements": parameter_count},
                build_stage_schedule(stage_index, stage_count, micro_batch_count, boundary_bytes),
            )
        )
    return tuple(stages)


# ---------------------------------------------------------------------------------------------
# Compute pricing: efficiency models, profiling tables, fused kernels


def build_inductor_op_call(
    op_directory: str,
    *,
    module: str = "model.layers.0",
    reads: Sequence[tuple[int, int, int]] = (),
    writes: Sequence[tuple[int, int, int]] = (),
    is_reduction: bool = False,
    output_elements: int = 0,
):
    """An `OpCall` of `op_directory`, one call of `module`, reading and writing these
    tensors, each (storage, offset, bytes)."""
    from ultrasim.frontend.compute_modeling.pricing import OpCall

    return OpCall(
        op_directory,
        (op_directory,),
        0,
        0,
        module,
        reads=tuple(reads),
        writes=tuple(writes),
        is_reduction=is_reduction,
        output_elements=output_elements,
    )


def kernel_replay(durations_us: Sequence[float]) -> list[tuple[str, float, int, float]]:
    """One timed graph replay as the profiler reads it: a kernel each of `durations_us`, as (name,
    duration in µs, grid, start in µs), back to back."""
    replay = []
    start_us = 0.0
    for index, duration_us in enumerate(durations_us):
        replay.append((f"kernel_{index}", duration_us, 1, start_us))
        start_us += duration_us
    return replay


# Serving sessions


def serving_instance(
    role: str, gpus: Sequence[int], *, tensor_parallel: int = 4, engine: str = "fake"
) -> dict:
    """One entry of a config's `serving.instances`: `role` (`prefill`, `decode` or `both`) on
    `gpus`, at `tensor_parallel`, of the engine named `engine` (`FakeServingEngine`'s default
    name)."""
    return {
        "engine": engine,
        "role": role,
        "tensor_parallel": tensor_parallel,
        "gpus": list(gpus),
    }


def leaf_host_profile(tmp_path: Path, *, call_ns: int = 0, unit_ns: int = 0):
    """A `HostProfile` whose rows are the nine leaf terms of a serving step
    (`ultrasim.frontend.serving.loop.leaf_terms`): each category's `step` row `call_ns`, each
    counted unit's row `unit_ns`, tables written to `tmp_path`."""
    from ultrasim.frontend.host_cost import HostProfile

    rows = [
        ("schedule", "vllm", "step", call_ns),
        ("schedule", "vllm", "request", unit_ns),
        ("prepare_inputs", "vllm", "step", call_ns),
        ("prepare_inputs", "vllm", "token", unit_ns),
        ("prepare_inputs", "vllm", "request", unit_ns),
        ("sample", "vllm", "step", call_ns),
        ("sample", "vllm", "request", unit_ns),
        ("process_outputs", "vllm", "step", call_ns),
        ("process_outputs", "vllm", "request", unit_ns),
    ]
    return HostProfile(*host_tables(tmp_path, rows))


def serving_engine(
    tmp_path: Path,
    schedulers: Sequence,
    *,
    gpu_count: int = 8,
    serving: Mapping | None = None,
    step_ns: int = 10_000,
    costs: Mapping | None = None,
    call_ns: int = 0,
    unit_ns: int = 0,
    **engine_options,
):
    """A `FakeServingEngine` over `schedulers`, one an instance, in `tmp_path` (made if absent): its
    config file is `sim_config_file(tmp_path, gpu_count, serving=serving)`, its host profile
    `leaf_host_profile(tmp_path, call_ns=call_ns, unit_ns=unit_ns)`, and its step cost of every
    instance's `"step"` shape a launch of `step_ns` (`step_timing`) unless `costs` is given.
    `engine_options` are `FakeServingEngine`'s own keywords."""
    from tests.fakes import FakeServingEngine

    directory = Path(tmp_path)
    directory.mkdir(parents=True, exist_ok=True)
    if costs is None:
        costs = {(index, "step"): step_timing(step_ns) for index in range(len(schedulers))}
    return FakeServingEngine(
        sim_config_file(directory, gpu_count, serving=serving),
        directory,
        schedulers,
        costs,
        leaf_host_profile(directory, call_ns=call_ns, unit_ns=unit_ns),
        **engine_options,
    )


# Engine entry, config, lowering and kernel-build inputs


def config_file(tmp_path: Path, machine: Mapping, **declared) -> Path:
    """`tmp_path`/config.json: an `ultrasim.config.v1` file of the machine section `machine` and
    the settings `declared`, by `SimConfig`'s field names; a `declared` `format` replaces the
    format."""
    document = {"format": config_format, "machine": dict(machine), **declared}
    path = Path(tmp_path) / "config.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def semantic_trace(rows: Sequence[Sequence[int]]):
    """A `SemanticTrace` of `rows`, each the eight integers of one record in the order of
    `SemanticTrace.columns` (`time_ns`, `insert_uid`, `transition_ordinal`, `transition_kind`,
    `entity_id`, `primary_id`, `value_before`, `value_after`)."""
    from ultrasim.engine.simulation.sim_timeline import SemanticTrace

    return SemanticTrace(
        **{name: [row[index] for row in rows] for index, name in enumerate(SemanticTrace.columns)}
    )


# The descriptor of the custom switch module `my_router`: a scheduler word and an integer.
_router_descriptor = (
    'device_class = "switch"\nparams = (("scheduler", {"islip": "mega::Islip"}), '
    '("max_ports", int))\n'
)


def custom_device_config(
    tmp_path: Path, switches: Sequence[Mapping], *, files: Mapping[str, str] | None = None
) -> SimConfig:
    """A `SimConfig` of two GPUs and the `switches` (each a node declaration: `type` and, where
    given, `params`), the GPUs linked to the first switch. Its device directory,
    `tmp_path`/devices beside the file `tmp_path`/config.json, holds the custom switch module
    `my_router` (`scheduler` one of `islip`, `max_ports` an integer) and each (file name, text) of
    `files`."""
    registry = Path(tmp_path) / "devices"
    registry.mkdir(parents=True, exist_ok=True)
    (registry / "my_router.cuh").write_text("", encoding="utf-8")
    (registry / "my_router.py").write_text(_router_descriptor, encoding="utf-8")
    for name, text in (files or {}).items():
        (registry / name).write_text(text, encoding="utf-8")
    nodes = [{"id": gpu, "type": "gpu", "server": 0} for gpu in range(2)]
    nodes += [{"id": 2 + index, **switch} for index, switch in enumerate(switches)]
    links = [_link(gpu, 2, "gpu-leaf", "100Gbps", "1us") for gpu in range(2)]
    topology = {
        "device_directory": "devices",
        "nodes": nodes,
        "switch_ids": [2 + index for index in range(len(switches))],
        "links": links,
    }
    declared = {"format": config_format, "machine": {"topology": topology}}
    return SimConfig.from_dict(declared, Path(tmp_path) / "config.json")


def kernel_spec(**fields) -> dict:
    """The `KernelSpec` of a two-GPU simulation (a quantum of 1,000 ns, 4,096-byte payloads, a
    DCQCN NIC and a PFC switch), the keys in `fields` replacing the ones given."""
    spec = {
        "quantum_ns": 1_000,
        "num_workloads": 1,
        "epoch_quanta": 8,
        "payload_mtu_bytes": 4_096,
        "header_bytes": 52,
        "ack_wire_bytes": 60,
        "reserve_bytes": 1_000,
        "resume_offset_bytes": 3_000,
        "num_gpus": 1,
        "modules": ["PfcEcnSwitch", "DcqcnNic"],
        "module_classes": ["switch", "nic"],
    }
    return {**spec, **fields}


# Training and host-span inputs


def expert_all_to_all(*, backward: bool, buffer_bytes: int = 4096, layer: int = 0):
    """An expert-parallel all-to-all of decoder layer `layer`'s token dispatcher over two ranks,
    in the backward pass or not, moving `buffer_bytes`: a `FakeTracedOperation`."""
    from tests.fakes import FakeTracedOperation

    return FakeTracedOperation(
        module=f"GPTModel.decoder.layers.{layer}.mlp.token_dispatcher",
        backward=backward,
        collective=CollectiveKind.ALL_TO_ALL,
        group_ranks=(0, 1),
        bytes=buffer_bytes,
    )


def build_expert_grouped_gemm(
    *, is_backward: bool, layer: int = 0, m_splits: tuple[int, ...] = (64, 64)
):
    """A grouped GEMM of decoder layer `layer`'s experts, in the backward pass or not, each expert
    its `m_splits` entry of rows: a `FakeTracedOperation` of TE's grouped GEMM, its `m_splits`
    recorded at argument 6."""
    from tests.fakes import FakeTracedOperation

    return FakeTracedOperation(
        module=f"GPTModel.decoder.layers.{layer}.mlp.experts",
        backward=is_backward,
        op_name="transformer_engine_torch.te_general_grouped_gemm",
        arguments=(([], True, [], False, [], None, list(m_splits)), {}),
    )


def sim_call(*, finish_ns: int = 1_000, uses: int = 1):
    """A `SimCall` of no workload that finishes at `finish_ns`, charged `uses` times."""
    from ultrasim.frontend.task import SimCall

    return SimCall(
        workload=None,
        config=Path("config.json"),
        finish_ns=finish_ns,
        compute_s=finish_ns / 1e9,
        collective_s=0.0,
        trace_s=0.0,
        lower_s=0.0,
        launch_s=0.0,
        kernel_device_s=0.0,
        uses=uses,
    )


def leaf_series(
    calls: Sequence[tuple[int, int]],
    *,
    first_id: int = 1,
    start_ns: int = 0,
    is_loop: bool = False,
    stream_idle: bool | None = None,
    stream_idle_exit: bool | None = None,
) -> list[dict]:
    """Span mappings for `span_lines`: one leaf a `(count, duration_ns)` of `calls`, ids from
    `first_id`, the first entered at `start_ns` and each later one 1,000 ns after the end of the one
    before; all of them a loop with `is_loop`, and all with these stream flags."""
    spans = []
    entered_ns = start_ns
    for number, (count, duration_ns) in enumerate(calls):
        spans.append(
            {
                "id": first_id + number,
                "kind": "leaf",
                "t0_ns": entered_ns,
                "t1_ns": entered_ns + duration_ns,
                "count": count,
                "loop": is_loop,
                "stream_idle": stream_idle,
                "stream_idle_exit": stream_idle_exit,
            }
        )
        entered_ns += duration_ns + 1_000
    return spans


# ---------------------------------------------------------------------------------------------
# Frontend results


def timed_sim_call(*, compute_s: float, collective_s: float, uses: int):
    """A `SimCall` of one launch the task charged `uses` times: rank 0's `compute_s` and
    `collective_s`, no workload, every other time 0."""
    from ultrasim.frontend.task import SimCall

    return SimCall(None, Path("config.json"), 0, compute_s, collective_s, 0.0, 0.0, 0.0, 0.0, uses)


def fake_calibration(data_directory: Path) -> None:
    """The files a recording reads from the default calibration, written into `data_directory`
    (`fake_data_dir`'s): `calibrations/h20-node` with an `aten.mm` launch row, one NCCL all-reduce
    row and an `aten.mm` profiling table of four bf16 products (one at the floor, three an
    efficiency model learns from), one kernel each in every mode, 1 GiB a training process holds
    beyond PyTorch's bytes, and `machine_profiles/h20-node/machine.json` holding the H20's
    datasheet. Prices a toy recording whatever it holds."""
    from ultrasim.frontend.compute_modeling.pricing import PROFILING_MODES, ProfiledOpCall

    calibration = Path(data_directory) / "calibrations" / "h20-node"
    calibration.mkdir(parents=True, exist_ok=True)
    host_tables(
        calibration,
        [("launch", "megatron", "aten.mm call", 1_000)],
        cuda_rows=[("nccl_enqueue", "all_reduce", "call", 5_000, "measured")],
    )
    gemms = []
    for m, n, k, ms in [
        (1, 1, 1, 0.002),
        (16, 32, 64, 0.01),
        (64, 64, 64, 0.02),
        (128, 64, 64, 0.03),
    ]:
        key = (
            f'["mm.default",[["tensor","bfloat16",[{m},{k}],[{k},1]],'
            f'["tensor","bfloat16",[{k},{n}],[{n},1]]],[]]'
        )
        moved_bytes = 2 * (m * k + k * n + m * n)
        times = {mode: (ms, 1) for mode in PROFILING_MODES}
        gemms.append(ProfiledOpCall(key, 0, 0, 2 * m * n * k, moved_bytes, times))
    write_profiling_run(calibration, "h20", "20260101T000000Z-converted", {"aten.mm": gemms})
    (calibration / "non_torch_units.json").write_text(
        json.dumps({"trainer_non_torch_bytes": 2**30}), encoding="utf-8"
    )
    profile = Path(data_directory) / "machine_profiles" / "h20-node"
    profile.mkdir(parents=True, exist_ok=True)
    declared = {"machine": {"accelerator": {"compute_capability": "9.0", **h20_accelerator}}}
    (profile / "machine.json").write_text(json.dumps(declared), encoding="utf-8")


def build_measured_op_call(op_directory: str, module: str, is_eager: bool = False):
    """An op call of `op_directory`, keyed `[<op_directory>]` (`build_measured_step_pricer`'s
    point), in `module`."""
    from ultrasim.frontend.compute_modeling.pricing import OpCall

    return OpCall(op_directory, (op_directory,), 0, 0, module, is_eager)


def build_measured_step_pricer(
    directory_to_ms: Mapping[str, float],
    kernel_count: int = 1,
    host_profile=None,
):
    """A `StepOpCallPricer` whose table measures one call of each op directory, the call
    `build_measured_op_call` makes, at its ms and `kernel_count` in every mode; the host issues a
    call at the launch rows of `host_profile`."""
    from ultrasim.frontend.compute_modeling.pricing import (
        PROFILING_MODES,
        OpCallPricer,
        ProfiledOpCall,
        ProfilingTable,
    )
    from ultrasim.frontend.serving.vllm.step import StepOpCallPricer

    table = ProfilingTable(
        {
            directory: [
                ProfiledOpCall(
                    json.dumps([directory]),
                    1,
                    1,
                    0,
                    0,
                    {mode: (ms, kernel_count) for mode in PROFILING_MODES},
                )
            ]
            for directory, ms in directory_to_ms.items()
        }
    )
    accelerator = {"peak_tflops_mm": 1, "peak_memory_bandwidth_GBps": 1, "multiprocessor_count": 4}
    return StepOpCallPricer(OpCallPricer(table, accelerator), host_profile)
