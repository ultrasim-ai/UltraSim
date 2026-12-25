# Glossary

Use these terms during reasoning, naming, documentation, planning, command descriptions and
reporting. Each term has one meaning. Apply it in file names, identifiers, headings, comments,
messages and replies.

## Terminology

| Term | Meaning |
|---|---|
| `simulation` | One invocation of `ultrasim simulate` or `ultrasim.simulate` on one input |
| `real execution` | The workload executed on real hardware with its real framework, which a serving or training simulation is judged against |
| `engine` | The host side of `ultrasim.engine`, from an `OpGraph` to a simulation timeline: config, lowering (`libmsk.so`), the sim image build, the compile and launch of the kernel |
| `kernel` | The one CUDA kernel, `simulation_kernel`, compiled from `ultrasim/engine/kernel/` |
| `frontend` | `ultrasim.frontend`, the only part that imports a framework: the recorder, the framework adapters, the profiling tables, the serving loop |
| `framework` | The real software a simulation models, such as vLLM or Megatron. The frontend executes its own code |
| `serving engine` | A framework that serves inference requests, such as vLLM. One engine adapter binds it to the serving loop. It is not the engine |
| `GPU kernel` | A kernel that a framework or a library launches on the GPU for an op call. It is not the kernel |
| `experiment`; `chakra_et experiment` for the `chakra_et` kind, `simai experiment` for the `simai` kind | The YAML file that declares what a simulation takes, of the `serving`, `training`, `chakra_et` or `simai` kind |
| `trace corpus` | The Chakra traces of one workload: the files `<prefix>.<r>.et` of the `chakra_et` section, one file for each rank |
| `simulation config` | What a program executes on (`SimConfig`, an `ultrasim.config.v1` document): the `machine` section and the network settings |
| `simulation program` | One `OpGraph`, one simulation config and the columns they lower to (`SimProgram`, layer 3; short word "program") |
| `simulation timeline` | The immutable output of the engine, in nanoseconds |
| `machine profile` | The datasheet of one machine (`machine.json`), which holds nothing measured |
| `calibration` | A directory of points measured on one machine, written by `ultrasim calibrate` |
| `default calibration` | The calibration `data/calibrations/h20-node`, measured on an H20 and shipped with the package. A simulation reads from it what its own calibrations lack: host rows, CUDA terms and memory units, and, for a GPU none of its calibrations holds, the efficiency models of its profiling table, read at that GPU's own peaks. A calibrate never writes into it |
| `op` | One op a framework calls, named by its qualified op name: an aten op, a custom op, a library entry point, a Triton kernel, or an Inductor fused group (`inductor_fused_kernel`). One priced call is one traced dispatcher call, never a module and never a GPU kernel name |
| `op class` | The one class `op_registry` holds for an op name (`register_op`): the op's flops from the call's own arguments, the efficiency model that prices it unmeasured, and the fake of a call that is no torch op. An op with no class reads `Op` |
| `op call` | One recorded call of an op as a simulation prices it (`OpCall`): its op directory, its key (its overload and its recorded arguments, each tensor by dtype, shape and strides, less its token count and its layer's name), its flops and its bytes moved |
| `key template` | An op call's key with each size that follows its step written as an expression of the step's token count `T` or request count `R` (`"$T"`, `"$(2 * T)"`), as a profiling table's row holds it. At a step's `T` and `R` it is one key (`get_key_at_step`) |
| `profiling table` | One GPU's profiled op calls (`ProfilingTable`): the merge of every calibration run of the GPU a simulation reads, a row for each key template at each profiled step. The built-in GPU pricing prices a call by lookup, then on its token line, else by its op's efficiency model |
| `calibration run` | What one `ultrasim calibrate --type gpu` writes: the points it measured, `operators/<gpu>/<run id>/<op directory>/points.csv` of a calibration. It is written whole and never changed, and deleting its directory removes its points |
| `token line` | The profiled points of one key template whose sizes follow one step count, the token count or the sampler's request count (`ProfiledStepLine`). A call between two of its points reads the time linear between them, labelled `interpolated`, not `measured` |
| `efficiency model` | What prices an op call the profiling table lacks: a random forest on the log efficiency of profiled points, read by the roofline. `FallbackEfficiency` learns from every op's points and errs slow. An op's own model, such as `AttentionEfficiency`, learns from that op's points |
| `pricer` | What gives an operation its time on the device. The default, the built-in GPU pricing (`GpuPricer`), prices a GPU from its profiling table and efficiency models; a caller may pass another to `ultrasim.trace`. `OpCallPricer` and `RecordingOpCallPricer` are parts of the GPU pricing and are not `Pricer`s |
| `unmeasured point` | One thing a simulation priced with no measurement behind it (`metrics.json["unmeasured_points"]`): each distinct (op directory, key, mode) an efficiency model priced (a key read in both profiling modes counts twice), each host row and each CUDA term no calibration measured, and the memory units when they are read from the default calibration or estimated |
| `scratch bytes` | The bytes an op call allocates inside itself beyond its outputs, as PyTorch counts them (`scratch_bytes` of a `points.csv` row); not measured is None, never 0. A math library's workspace is no op's scratch (`workspace_bytes` of `non_torch_units.json`) |
| `dry run` | A `simulate` call that builds the sim image of its one program and launches nothing: it answers whether the sim image fits the launch slot's sim image budget on the physical GPU that runs the simulation. It is not the `memory fit`, which judges the simulated GPU |
| `memory fit` | Whether one rank of a recorded program fits its GPU (`MemoryFit`): `ok`, `at_risk` or `out_of_memory` |
| `peak memory` | The most PyTorch bytes a recorded block held on its device at one instant (`PeakMemory`) |
| `memory holder` | What holds a byte of the peak memory (`MemoryHolder`): parameters, gradients, optimizer state, activations, the KV cache, a kernel's scratch, or other |
| `KV block count` | The blocks of a serving engine rank's KV cache (`kv_block_count`): the experiment's `num_gpu_blocks_override`, else the ones vLLM derives from its profile run |
| `memory headroom` | The GPU's memory less a rank's peak PyTorch allocation and less its process's memory beyond PyTorch's; negative when the rank does not fit |
| `model term` | One additive part of a simulated time, such as an op call's time, a host cost or a launch gap |
| `sim image` | What the host builds from a simulation program (`SimImage`) and uploads once, and the kernel only reads |
| `device module` | The model of one network device, one header beside one descriptor in a registry directory |
| `sim image part` | The share of one GPU in a simulation that spans several GPUs of one node |
| `epoch` | What the whole network advances by together in one round, at least one quantum |
| `quantum` | The fixed unit of virtual time, the least link or launch latency |
| `training step` | One pass of a training workload: every forward, then the gradients |
| `simulated time` | The time the simulation computes for the workload: a result of the simulation, not how long the simulation takes |
| `simulation time` | How long one simulator takes to simulate one scenario, without its setup. The term applies to UltraSim and to MTP: UltraSim's simulation time is the kernel device time, and MTP's simulation time is timed around `Simulator::Run` |
| `kernel device time` | UltraSim's simulation time: the CUDA-event time of the `simulation_kernel` launch, the slowest GPU's when a simulation spans several GPUs |
| `end-to-end time` | The wall time of one `ultrasim.simulate` call, from the call to its result written, with the kernel cache warm |
| `simulation speedup` | MTP's simulation time ÷ UltraSim's simulation time, on the matched scenario |
| `end-to-end speedup` | The wall time of the matched MTP process, from its launch to its exit with the result written, its binary already built ÷ the end-to-end time |
| `kernel resource usage` | The registers, shared bytes and stack bytes that ptxas reports for a cubin, and the blocks a SM that the driver reports at its first launch, recorded beside the cubin |
| `closing micro-batch` | The last micro-batch of a Megatron mini-batch. Under `overlap_grad_reduce` it issues the gradient bucket reductions in its backward pass; the other micro-batches issue none |
| `MFU` | Model FLOPs utilization of a Megatron training simulation (`mfu` of `metrics.json`): the FLOPs of its forward and backward passes, without recomputed operations, ÷ what its training GPUs do at their 16-bit dense matrix-multiply peak in `train_step_s` |
| `HFU` | Hardware FLOPs utilization (`hfu` of `metrics.json`): as `MFU`, with the FLOPs of the recomputed operations |
| `recomputed operation` | A forward operation that activation recomputation runs again inside the backward pass (`Operation.recomputed`). `HFU` counts its FLOPs; `MFU` does not |
| `pipeline stage` | The ranks that hold one share of the model's layers under pipeline parallelism, a contiguous block that runs the same operations. It is not a phase of a training step's chain |
| `stage schedule` | The order in which one pipeline stage starts the passes of a mini-batch's micro-batches and issues its transfers, waits and drains (`StageTrace.schedule`), as the framework's own schedule gives it |
| `exposed wait` | The time from the moment a rank asks for a message from another pipeline stage until its arrival, summed over the rank's receives (`exposed_wait_s` of `breakdown.md`) |
| `Trace` | What the recorder saw on one rank: operations in call order, no time (layer 1). Not a Chakra trace, not the public `ultrasim.trace` block and not a `TraceRecord` |
| `Chakra trace` | The `.et` file of one rank, in the form ASTRA-sim reads. The `chakra_et` section names its files; the Chakra conversion turns them into an `OpGraph` |
| `ultrasim.trace`; `Traces` | The public block that records a custom model, and the object it leaves: an `OpGraph` and the config it runs on |
| `TraceRecord` | One state transition that the kernel commits for a semantic event, a row of the simulation timeline |
| `OpGraph` | Every rank's operations of one workload, with durations, hardware resources and dependencies (layer 2, a protobuf). Every source converts to it and the lowering reads nothing else. A value in it is a fact about what the workload asks for, never a choice made for a machine |
| `hardware resource` | What runs an operation of an `OpGraph`: a kind, `CPU` or `GPU`, and a lane |
| `lane` | One queue of a hardware resource's kind on one rank. It runs one operation at a time, in list order |
| `launch` | An operation of an `OpGraph` that starts communication: a `collective` operation, which finishes when its call finishes on its rank, or a `send`, which finishes when its message's last packet has left the source NIC. It holds its lane until it finishes; `after` on it means after the launch, and a `wait` on it follows its finish |

Code symbols, paths, flags, config keys, CSV columns and quoted diagnostics keep their spelling.

## Actions

- Use the terms throughout a task, including a plan, a comment, a commit message and a progress
  update.
- When this glossary has a term for a concept, use that term. Do not coin a new word, a synonym
  or an abbreviation for it.
- When a change introduces a concept, add its row in the same change. When a change renames a
  concept, change its row and every use.
- Name which time a performance statement moves, the simulation time or the end-to-end time. The
  rules for such a claim are in [fidelity and performance](fidelity-and-performance.md).
- Check generated documents, plans and command descriptions against these terms before delivery.
