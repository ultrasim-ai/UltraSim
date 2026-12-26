# Python API

| Name | Description |
| --- | --- |
| `ultrasim.simulate` | Run a simulation and return its `Result`. |
| `ultrasim.Experiment` | An [experiment](experiment-yaml.md). `Experiment.from_yaml` reads a file. |
| `ultrasim.trace` | Record your own PyTorch code. |
| `ultrasim.Traces` | Recorded code that `simulate` accepts. |
| `ultrasim.Pricer` | The protocol of a [pricer](#use-your-own-pricer) for `trace`. |
| `ultrasim.MachineProfile` | A machine to simulate. `MachineProfile.from_path` reads a directory. |
| `ultrasim.Result` | The [output](output.md) of a simulation. `Result.from_path` reads a directory. |

Call `simulate` under `if __name__ == "__main__":`, because it starts worker processes that import your script.

## Run an experiment

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv.yaml")
    result = ultrasim.simulate(experiment, out="runs/tp1_1gpu_1srv")
    print(result.directory, result.metrics["makespan_s"])
```

`result.metrics` is the content of [`metrics.json`](output.md#metrics), and `result.directory` is the output
directory.

To change a field, pass `overrides`:

```python
experiment = ultrasim.Experiment.from_yaml(
    "examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv.yaml",
    overrides=["serving.options.max_num_seqs=4"],
)
```

## Simulate your own PyTorch code

Write what one GPU does in one step as PyTorch code, with `torch.distributed` calls for the communication.
`ultrasim.trace` records the code, and `simulate` runs it on `world_size` simulated GPUs:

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

Inside the block, the tensors and the process group are fake. One real GPU is enough for any `world_size`.

The block is the step that is simulated. `trace` records every operation that the block runs on the device, in a
module or not: a call of a layer, a function such as `torch.nn.functional.softmax`, a collective, and the creation of a
tensor. A layer that is built inside the block also has its initialisation recorded. To leave it out, build the model
outside the block and pass it as `model`.

| Parameter of `trace` | Description | Default |
| --- | --- | --- |
| `machine` | The machine to simulate. | Required |
| `world_size` | The count of simulated GPUs. | Required |
| `rank` | The rank that the block records. | `0` |
| `device` | The device of the fake tensors. | `"cpu"` |
| `model` | A model that was built outside the block, on PyTorch's `meta` device. | `None` |
| `pricer` | A [pricer](#use-your-own-pricer). `None` uses UltraSim's GPU pricing. | `None` |

`trace` also works as a decorator. More examples: [`examples/quickstart_trace.py`](../examples/quickstart_trace.py)
and [`examples/custom_model/tp_block.py`](../examples/custom_model/tp_block.py).

### Use your own pricer

A pricer is what gives each recorded operation its time on the device. By default, `trace` uses UltraSim's GPU
pricing, which reads the [calibration](calibration.md). To model another device, pass an object with one method,
`price(operation)`, that returns the time of the operation in milliseconds. `ultrasim.Pricer` is the protocol of
this method. Your class does not have to inherit from it.

This pricer times the matrix multiply of a `torch.nn.Linear` with a bias at a fixed rate. It returns 0 for every
other operation and counts them:

```python
import torch

import ultrasim


class LinearPricer:
    def __init__(self, flops_per_ms):
        self.flops_per_ms = flops_per_ms
        self.unpriced_count = 0

    def price(self, operation) -> float:
        if operation.name != "addmm.default":
            self.unpriced_count += 1
            return 0.0
        (_, activations, _), _ = operation.arguments
        ((row_count, out_features),) = operation.output_shapes
        in_features = activations.shape[1]
        return 2 * row_count * in_features * out_features / self.flops_per_ms


if __name__ == "__main__":
    machine = ultrasim.MachineProfile.from_path(
        "data/machine_profiles/h20-node", calibrations=["data/calibrations/h20-node"]
    )
    pricer = LinearPricer(flops_per_ms=1e8)

    with ultrasim.trace(world_size=2, machine=machine, pricer=pricer) as traces:
        layer = torch.nn.Linear(4096, 4096, dtype=torch.bfloat16)
        layer(torch.randn(2048, 4096, dtype=torch.bfloat16))

    result = ultrasim.simulate(traces, out="runs/custom_pricer")
    print(result.metrics["program_finish_ns"], pricer.unpriced_count)
```

After the block ends, `trace` calls `price` once for each priced operation, in the order of the recording. A pricer
reads the operation and must not change it. It can rely on these fields, and on no others:

| Field | Type | Content |
| --- | --- | --- |
| `name` | `str` | The operator and its overload for an operator that PyTorch dispatches, such as `mm.default` or `add_.Tensor`. For a function of an extension module or a Triton kernel, the same as `op_name`. |
| `op_name` | `str` | Empty for an `aten` operator and for a custom operator that UltraSim does not register. A custom operator that UltraSim registers has its qualified name, such as `namespace::op`. A function of an extension module and a Triton kernel have their import path, such as `module.function`. |
| `arguments` | `tuple` | `(positional, keywords)`. An `aten` operator, a custom operator that UltraSim does not register and a function of an extension module have them as the code passed them. A custom operator that UltraSim registers has every argument as a keyword. A Triton kernel has its arguments and its launch options as keywords. A tensor is a `TensorMetadata` with `dtype`, `shape` and `stride`; `stride` can be `None`. Other values are numbers, strings, `None`, torch dtypes, devices, layouts and memory formats, `ObjectMetadata` for an object of another type, and lists, tuples and dicts of these. |
| `output_shapes` | `tuple[tuple[int, ...], ...]` | The shape of each tensor that the call returns, in order. It is empty for a call that only writes into its arguments and returns nothing. |
| `flops` | `int` | The FLOPs that UltraSim counted for the call. It is 0 when UltraSim has no count for the operator, which does not mean that the call does no work. |
| `bytes` | `int` | The bytes that the call moves. |
| `backward` | `bool` | Whether the call runs in the backward pass. |
| `module` | `str` | The name of the module that made the call. |

A pricer is asked only about an operation that starts a GPU kernel. It is never asked about a copy that needs no
kernel, such as `clone()` of a contiguous tensor, a collective, a wait, or a point at which the host waits for the
GPU. Each of these takes 0 ns on the device, and the time of a collective comes from the network simulation. A view
also takes 0 ns, and a pricer is never asked about it. This rule comes from the GPU pricing. It also applies to a device on which a copy takes time.

A pricer returns a time for every operation that it is asked about. UltraSim does not put its own price in the
place of that time. 0 is valid, for example for an operation that your pricer does not model. A negative,
infinite or NaN value, a value that is not a number, or a time of 2^64 ns or more raises a `ValueError` that
names the operation.

A pricer decides only the time of an operation on the device:

- The host time and the [memory](output.md#memory) report are still those of `machine`, with its GPU.
- `machine` must still be a complete GPU machine profile.
- An [experiment](experiment-yaml.md) takes no pricer.

[Output](output.md#how-much-was-measured) describes what the metrics report with a pricer.

## Replay Chakra traces

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/chakra_et_all_reduce/4gpu_1srv.yaml")
    result = ultrasim.simulate(experiment, out="runs/4gpu_1srv", flows=True)
    print(result.metrics["program_finish_ns"])
```

`flows=True` also writes `flows.csv` and `links.csv`.

`dry_run=True` does not simulate. `result.metrics["dry_run"]` holds `does_fit`, which is true when the
experiment fits the memory of the GPU that runs the simulation, and `detail`, which gives the memory that the
experiment takes.

## Simulate a SimAI workload

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/simai_all_to_all/16gpu_16srv.yaml")
    result = ultrasim.simulate(experiment, out="runs/16gpu_16srv", flows=True)
    print(result.metrics["program_finish_ns"])
```

`flows=True` and `dry_run=True` work as they do for [Chakra traces](#replay-chakra-traces).

## Run several simulations

An experiment with a [`sweep`](experiment-yaml.md#sweep) section runs all its simulations in one call:

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv_sweep.yaml")
    result = ultrasim.simulate(experiment, out="runs/sweep")
    for name, run in result.runs.items():
        print(name, run.metrics["makespan_s"])
    for name, log in result.failed.items():
        print(name, log)
```

`result.runs` has the `Result` of each finished simulation, and `result.failed` has the error of each failed one.

A list of experiments and `Traces` works in the same way:

```python
result = ultrasim.simulate([experiment_a, experiment_b, traces], out="runs/list")
```

`max_processes` limits how many simulations run at the same time.

## Read an earlier result

```python
import ultrasim

result = ultrasim.Result.from_path("runs/tp1_1gpu_1srv")
print(result.metrics["makespan_s"])
```

