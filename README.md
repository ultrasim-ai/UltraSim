<h1 align="center">
<img src="docs/figures/ultrasim-logo-light.svg#gh-light-mode-only" alt="UltraSim" width="360">
<img src="docs/figures/ultrasim-logo-dark.svg#gh-dark-mode-only" alt="UltraSim" width="360">
</h1>

<p align="center"><b>GPU-accelerated packet-level simulation for AI systems</b></p>

<p align="center">
<a href="https://github.com/ultrasim-ai/UltraSim/actions/workflows/ci.yml"><img src="https://github.com/ultrasim-ai/UltraSim/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="https://arxiv.org/abs/2612.00096"><img src="https://img.shields.io/badge/arXiv-2612.00096-b31b1b.svg" alt="arXiv"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
</p>

<p align="center">
<a href="https://arxiv.org/abs/2612.00096">Paper</a> ·
<a href="#features">Features</a> ·
<a href="#installation">Installation</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#results">Results</a> ·
<a href="#documentation">Documentation</a> ·
<a href="#citation">Citation</a>
</p>

UltraSim is a GPU-accelerated packet-level simulator for distributed AI training and inference, which runs the
entire simulation on the GPU, simulating packets in parallel within a single persistent CUDA kernel. It enables
efficient and accurate end-to-end simulation of large-scale AI systems, facilitating design space exploration across
diverse workloads, parallelism strategies, hardware configurations, and network topologies.

> **Status:** UltraSim is research software in alpha (version 0.1). The experiment format, the CLI and the Python API
> can change between releases.

## Features

- **Speed:** GPU-accelerated packet-level simulation of AI systems with thousands of GPUs, orders of magnitude
  faster than CPU-based packet-level simulators.
- **Fidelity:** Joint modelling of computation, memory, and network communication, validated against real
  deployments of Megatron and vLLM.
- **Cost:** Design space exploration at a fraction of the GPU-hours of real deployments.
- **Network modelling:** Configurable network topologies (e.g., fat-tree, Spectrum-X), link characteristics,
  congestion control (e.g., DCQCN), and flow control (e.g., PFC).
- **End-to-end framework simulation:** Native support for PyTorch, Megatron, torchtitan, and vLLM.
- **Extensibility:** Support for custom models and workloads (e.g., your own PyTorch code, Chakra traces).

<p align="center">
<img src="docs/figures/overview.png" alt="UltraSim overview: an experiment gives the model, the configurations and the hardware. The UltraSim frontend takes Megatron, vLLM, PyTorch code or Chakra traces, the UltraSim engine simulates compute, network and memory on the GPU, and UltraSim reports the results" width="600">
</p>

## Supported frameworks

| | Megatron | torchtitan | vLLM |
|---|---|---|---|
| Workload | Training | Training | Serving |
| Tensor parallelism | ✅ | ✅ | ✅ |
| Data parallelism | ✅ | ✅ (FSDP) | ✅ |
| Expert parallelism | ✅ | ❌ | ✅ |
| Pipeline parallelism | ✅ ¹ | 🚧 | – |
| Disaggregated prefill and decode | – | – | ✅ |
| GPU calibration | ✅ | ✅ | ✅ |
| CPU calibration | ✅ | ❌ | ✅ |

✅ supported · ❌ not supported · 🚧 in progress · – does not apply

¹ Megatron pipeline parallelism is structurally verified, fidelity unmeasured. UltraSim refuses it together with
virtual pipeline stages, expert parallelism or an MoE model, `overlap_grad_reduce`, `optimizer_cpu_offload`, tied
embeddings, or a layer count that the pipeline size does not divide.
[Experiment YAML](docs/experiment-yaml.md#pipeline-parallelism-with-megatron) lists the refusals.

Your own PyTorch code and Chakra traces have no such limit: UltraSim simulates the
operations and the collectives that they hold.

## Installation

UltraSim has two installations:

- **Engine** simulates execution traces that you already have, as Chakra files or SimAI workload files.
- **Full** adds PyTorch, Megatron, torchtitan and vLLM. You need it to simulate training with Megatron or
  torchtitan, serving with vLLM, or your own PyTorch code.

### Requirements

- UltraSim runs on Linux (x86_64).
- UltraSim needs an NVIDIA GPU of architecture `sm_8x`, `sm_90`, `sm_100` or `sm_120`, with its driver.

### Install from Docker

This installation requires [Docker](https://docs.docker.com/engine/install/) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
git clone https://github.com/ultrasim-ai/UltraSim.git && cd UltraSim
docker build --target engine -t ultrasim:engine .   # engine
docker build --target full -t ultrasim:full .       # full
```

Start a container:

```bash
mkdir -p runs
docker run --gpus all -it --rm --user "$(id -u):$(id -g)" \
    -v "$PWD/runs:/opt/ultrasim/runs" -v ultrasim-cache:/cache ultrasim:full
```

Results go to `runs/` on the host. The `ultrasim-cache` volume keeps the compiled simulation program between
containers.

### Install from source

An installation from source gives the engine only. For the full installation, use Docker.

You need the CUDA toolkit 12 or 13 (12.8 or later for `sm_100` and `sm_120`), `g++` with C++20, and
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ultrasim-ai/UltraSim.git && cd UltraSim
uv sync --locked
source .venv/bin/activate
```

## Quick start

One command runs a simulation. Its input is an experiment, which is one YAML file:

```bash
ultrasim simulate --input <experiment.yaml>
```

An experiment has up to four sections:

| Section | Describes |
|---|---|
| `model` | The model, as a Hugging Face `config.json`. UltraSim reads no weights. |
| `hardware` | The machine that UltraSim simulates: its GPUs and its network. |
| `training`, `serving`, `chakra_et` or `simai` | How the model runs: with Megatron or torchtitan, with vLLM, from Chakra files, or from a SimAI workload file. |
| `workload` | The input of the model: the batches for training, or the requests for serving. |

[Experiment YAML](docs/experiment-yaml.md) lists every field.

Run the examples below inside the container, or from the repository root of a source install. Every example
except [Execution Traces](#execution-traces) and [SimAI Workloads](#simai-workloads) needs the full installation.

### LLM Training

Simulate one training step of Llama 3.2 1B with Megatron on two H20 GPUs:

```console
$ ultrasim simulate --input examples/megatron_train_llama_3_2_1b/tp1_dp2_2gpu_1srv.yaml
SimReport(
  train_step_s     = 0.1745
    compute_s      = 0.1393   # rank 0
    collective_s   = 0.0000   # rank 0, simulated packet by packet
  peak_memory_gib  = 14.53   # ok
)
Output directory: runs/tp1_dp2_2gpu_1srv
```

A simulation writes its results to `runs/<name of the YAML file>/`, or to the directory of `--out`.
[Output](docs/output.md) describes the files and the metrics.

To simulate a training step with [torchtitan](https://github.com/pytorch/torchtitan), set
`training.engine` to `torchtitan`:

```bash
ultrasim simulate --input examples/torchtitan_train_llama3_8b/tp4_dp2_8gpu_1srv.yaml
```

### LLM Serving

Simulate Qwen3-8B on vLLM with one H20 GPU, under a burst of 16 requests:

```console
$ ultrasim simulate --input examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv.yaml
SimReport(
  makespan_s       = 4.46   # 16 requests
    compute_s      = 3.9362   # rank 0
    collective_s   = 0.0000   # rank 0, simulated packet by packet
  tokens_per_s     = 571
  ttft_ms          = 880.2 / 880.2 / 880.2   # p50 / p95 / p99
  tpot_ms          = 7.90 / 16.69 / 18.00   # p50 / p95 / p99
  peak_memory_gib  = 85.00   # ok
)
Output directory: runs/tp1_1gpu_1srv
```

### Execution Traces

Simulate the [Chakra](https://github.com/mlcommons/chakra) execution traces of a 4-GPU all-reduce. There is one
trace for each GPU, `all_reduce.<r>.et`, as ASTRA-sim reads them:

```console
$ ultrasim simulate --input examples/chakra_et_all_reduce/4gpu_1srv.yaml
SimReport(
  simulated_ms     = 1.35   # every rank done
    compute_ms     = 0.35   # rank 0, at the accelerator's peaks
    collective_ms  = 0.98   # rank 0, simulated packet by packet
  collectives(
      1 x AllReduce_Sum_bf16_RING_LL 64.0 MiB, mean 978.1 us
  )
  kernel_ms        = 425.19   # the physical GPU's time to simulate it
)
Output directory: runs/4gpu_1srv
```

### SimAI Workloads

Simulate the [SimAI](https://github.com/aliyun/SimAI) workload file of a 16-GPU all-to-all on a fat-tree
network:

```console
$ ultrasim simulate --input examples/simai_all_to_all/16gpu_16srv.yaml
SimReport(
  simulated_ms     = 1.15   # every rank done
    compute_ms     = 0.00   # rank 0, at the accelerator's peaks
    collective_ms  = 1.15   # rank 0, simulated packet by packet
  collectives(
      1 x to_all_0_forward_comm    17.1 MiB, mean 1,145.9 us
  )
  kernel_ms        = 160.10   # the physical GPU's time to simulate it
)
Output directory: runs/16gpu_16srv
```

### Python API

`ultrasim.simulate` runs a simulation from Python:

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv.yaml")
    result = ultrasim.simulate(experiment, out="runs/tp1_1gpu_1srv")
    print(result.directory, result.metrics["makespan_s"])
```

The `__main__` guard is required, because UltraSim starts worker processes.

### Parameter Sweeps

Add a `sweep` section to an experiment, or give `--input` several YAML files, and UltraSim runs the simulations in
parallel on every visible GPU:

```yaml
sweep:
  grid:
    serving.options.max_num_seqs: [4, 16]
```

```bash
ultrasim simulate --input examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv_sweep.yaml
```

See [`sweep`](docs/experiment-yaml.md#sweep) for `grid` and `zip`.

### Custom Models

`ultrasim.trace` records your own PyTorch code on fake tensors and a fake process group, so simulating 8 GPUs
needs only one real GPU:

```python
import torch
import torch.distributed as dist

import ultrasim

if __name__ == "__main__":
    machine = ultrasim.MachineProfile.from_path(
        "data/machine_profiles/h20-node", calibrations=["data/calibrations/h20-node"]
    )

    with ultrasim.trace(world_size=8, machine=machine, device="cuda") as traces:
        layer = torch.nn.Linear(4096, 4096, device="cuda", dtype=torch.bfloat16)
        activations = torch.randn(2048, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        output = layer(activations)
        dist.all_reduce(output)
        output.sum().backward()

    result = ultrasim.simulate(traces, out="runs/custom_model")
    print(result.directory, result.metrics["program_finish_ns"])
```

`examples/quickstart_trace.py` traces a tensor-parallel MLP, and `examples/custom_model/tp_block.py` traces a full
transformer block.

The `breakdown.md` of a traced PyTorch model shows how much GPU memory the parameters, the activations and the
other parts of the model use. `examples/` has one experiment for each kind. Copy one and change it.

## Results

These results are from the [paper](https://arxiv.org/abs/2612.00096).

- **Speed:** On one GPU, UltraSim simulates a training layer on 2,048 GPUs up to 109× faster than SimAI on 32 CPU
  threads.
- **Fidelity:** The simulated times of 22 workloads are within 10% of their real deployments of Megatron and vLLM.
- **Cost:** A design space exploration of training takes 172× fewer GPU-hours than the same exploration with real
  deployments, and it finds the same best configuration.

The speed is a simulation speedup: it compares simulation times. For UltraSim, the simulation time is 78% to 95% of
the end-to-end time of a Megatron training step. Tracing and lowering take the rest.

<p align="center">
<img src="docs/figures/simulation_time.png" alt="Time to simulate one training layer of five models on 256, 1,024 and 2,048 simulated GPUs: UltraSim on one GPU is 16 to 109 times faster than SimAI on 32 CPU threads" width="80%">
</p>

<p align="center">
<img src="docs/figures/real_deployments.png" alt="Design space exploration of Qwen3-30B-A3B: (a) the simulated training step time against the measured one, within 10% for most configurations; (b) the serving cost against the TTFT of UltraSim and of the real deployments" width="80%">
</p>

## Documentation

- [Tutorial](examples/tutorial.ipynb): a notebook that traces a torchtitan model and changes its parallelism and its network.
- [Experiment YAML](docs/experiment-yaml.md): every field of an experiment.
- [Network](docs/network.md): the topology and the network settings.
- [Commands](docs/cli.md): the flags of each command.
- [Output](docs/output.md): the output files and the metrics.
- [Calibration](docs/calibration.md): how to measure your own machine.
- [Python API](docs/python.md): how to simulate from Python.
- [Migration](docs/migration.md): how to move from SimAI, ASTRA-sim or another Chakra tool.
- [Contributing](CONTRIBUTING.md): how to build, test and send a change.

## Citation

If you use UltraSim in your research, please cite our paper:

```bibtex
@article{sit2026ultrasim,
  title   = {UltraSim: Simulating Large-Scale AI Clusters at Packet Level on GPUs},
  author  = {Sit, Man-Kit and Sandor, Matej and Wang, Yi-Chieh and Sheng, Guangming and Lau, Nick and Mai, Luo},
  journal = {arXiv preprint arXiv:2612.00096},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.00096}
}
```

## License

UltraSim is licensed under the [Apache License 2.0](LICENSE).
