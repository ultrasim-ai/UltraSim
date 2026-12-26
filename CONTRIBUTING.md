# Contributing

## Layout

| Directory | Content |
| --- | --- |
| `ultrasim/engine/` | The simulator. It never imports a framework. |
| `ultrasim/frontend/` | The framework side: it records Megatron, torchtitan, vLLM and PyTorch code as traces. |
| `tests/unit/`, `tests/e2e/` | The tests. |

## Set up

You need an NVIDIA GPU with its driver, and the CUDA toolkit (`nvcc`).

```bash
uv sync --locked                                # the simulator alone
docker build --target full -t ultrasim:full .   # the simulator with Megatron and vLLM
git config core.hooksPath .githooks             # lint each commit
```

Work on the framework side inside the `full` image, with your checkout mounted over `/opt/ultrasim`.

## Build

The simulator has three compiled parts. None of them is committed.

| Part | What it is | When it is built |
| --- | --- | --- |
| `libmsk.so` | The C++ library that prepares a simulation. | By the install. Run `python -m ultrasim.build` after you change C++ code. |
| `_pybind_bindings` | The C++ extension: the objects Python reads from C++. It needs the Python headers (`python3-dev`). | The same. |
| The CUDA kernel | The program that runs the simulation on the GPU. | By the first simulation of each network setup, and then cached. |

To compile the CUDA kernel before a simulation, give `python -m ultrasim.build` a config file. A config file is the
[`hardware`](docs/experiment-yaml.md#hardware-of-a-chakra_et-experiment) of a chakra_et experiment as JSON, with
`"format": "ultrasim.config.v1"`:

```bash
python -m ultrasim.build --config <config.json>
```

| Flag | Meaning |
| --- | --- |
| `--num-gpus <n>` | Compile for a simulation that runs on `<n>` GPUs. |
| `--profile` | Compile the kernel with profiling code. The normal kernel has none. |
| `--no-cache` | Compile into a temporary directory, without the cache. |

| Environment variable | Meaning |
| --- | --- |
| `ULTRASIM_CACHE_DIR` | The directory of the kernel cache. |
| `ULTRASIM_TARGET_SM` | The GPU architecture to compile for. The default is the architecture of the visible GPU. |

## Tests

```bash
python -m pytest -m cpu_only tests/unit -q                # needs no GPU; needs "pydantic>=2,<3"
python -m pytest tests/unit tests/e2e -q                  # everything, on a GPU in the full image
```

| Directory | Content |
| --- | --- |
| `tests/unit/` | Unit tests. The tree mirrors `ultrasim/`. |
| `tests/e2e/` | Whole experiments, with the real Megatron and vLLM. |

- Mark a test module `cpu_only` (with `pytestmark`) when it needs no GPU and imports neither torch nor a framework.
  The CI runs only these modules, on every push and pull request.
- Every other test runs on a GPU in the full image. Do not skip a test because of the machine.
- A test must not compare with a number from an earlier run. It runs both sides of each comparison itself.
- Run the GPU tests without pytest-xdist (`-n`). A simulation takes the free memory of each GPU, so two tests cannot
  run at the same time.

## Lint

```bash
scripts/lint.sh --install   # once
scripts/lint.sh --all
```

The CI runs the same two commands. The project's rules are in
[code standards](.agents/docs/code-standards.md), [naming conventions](.agents/docs/naming-conventions.md),
[testing](.agents/docs/testing.md), [fidelity and performance](.agents/docs/fidelity-and-performance.md) and
[design rules](.agents/docs/design-rules.md).

## Kernel changes

A change to the CUDA kernel can change the simulated results and the speed. A kernel change must do two things:

1. Show that the results did not change. Either the compiled kernel is identical to the kernel before the change,
   or the metrics of the same experiments are identical before and after it.
2. Report the kernel's resource usage before and after the change, and explain each value that moved: the
   registers, the shared memory bytes, the stack bytes and the blocks per SM.

The kernel cache has a record file with the resource usage beside each compiled kernel.

## Update a framework version

UltraSim runs the framework's own code to record a model, so it pins the exact version of Megatron, vLLM and
PyTorch. A new version can change which GPU operations a model runs. Update one framework in one change:

1. Set the new version in the extras of `pyproject.toml`, and run `uv lock` and `scripts/export_requirements.sh`.
   PyTorch and torchtitan come from the NGC PyTorch container, so a new version of either is a new container tag
   in the `full` stage of the `Dockerfile`.
2. Build the `full` image again, and run all tests in it on a GPU. Fix the tests that fail because the framework
   now runs other operations. [Compute modelling rules](ultrasim/frontend/compute_modeling/AGENTS.md) describe how
   to add an operation.
3. Run `ultrasim calibrate --type gpu` on each shipped experiment, and commit the new measurements to
   `data/calibrations/`.
4. Run each reference system again on the new version, and report the error of the simulation against it.
5. Update the version in every comment and document that names it.

## Send a change

1. Run all tests on a machine with an NVIDIA GPU. For a change to the framework side, run them inside the `full`
   image.
2. Run the lint.
3. For a kernel change, follow [Kernel changes](#kernel-changes). For a performance change, name the number that
   moves, and give it before and after.

## License

By contributing, you agree that your contribution is licensed under the [Apache License 2.0](LICENSE).
