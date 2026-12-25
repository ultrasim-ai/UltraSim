# Experiment YAML

An experiment is one YAML file that describes one simulation. [`ultrasim simulate`](cli.md#ultrasim-simulate) runs
it. [`examples/`](../examples) has experiments to copy from.

```yaml
model: data/models/llama_3_2_1b.json
hardware:
  gpu: H20
  gpus: 8
  machine_profile: data/machine_profiles/h20-node
  calibrations: [data/calibrations/h20-node]
serving:
  engine: vllm
  options:
    tensor_parallel_size: 1
    max_num_seqs: 256
  instances:
  - role: both
    gpus: [0]
workload:
  file: examples/workloads/pd_burst_256.json
  sampling:
    temperature: 0.0
```

An experiment has exactly one of `training`, `serving`, `chakra_et` and `simai`.

| Section | Training | Serving | Chakra ET | SimAI |
|---|---|---|---|---|
| [`model`](#model) | required | required | – | – |
| [`hardware`](#hardware) | required | required | required | required |
| [`training`](#training) | required | – | – | – |
| [`serving`](#serving) | – | required | – | – |
| [`chakra_et`](#chakra_et) | – | – | required | – |
| [`simai`](#simai) | – | – | – | required |
| [`workload`](#workload) | required | required | – | – |
| [`memory`](#memory) | optional | – | – | – |
| [`sweep`](#sweep) | optional | optional | optional | optional |

A relative path is relative to the directory in which you run the command.

## `model`

**`model`**: [string]

| Description | Default |
| --- | --- |
| A Hugging Face `config.json`, a directory with a `config.json`, or a Hugging Face model id. For torchtitan, the model name and flavor of torchtitan, such as `llama3/8B`. UltraSim loads no weights. | Required |

## `hardware`

The machine to simulate.

**`hardware.gpu`**: [string]

| Description | Default |
| --- | --- |
| The GPU type, such as `H20`. | Required |

**`hardware.gpus`**: [integer]

| Description | Default |
| --- | --- |
| The count of GPUs. | Required |

**`hardware.machine_profile`**: [string]

| Description | Default |
| --- | --- |
| A directory that describes the machine: its GPU, its CPU and its [network](network.md). | Required |

**`hardware.calibrations`**: [list of strings]

| Description | Default |
| --- | --- |
| [Calibration](calibration.md) directories. | `[]` |

### `hardware` of a chakra_et experiment

**`hardware.machine`**: [mapping]

| Description | Default |
| --- | --- |
| The machine. Its `topology` lists the [nodes and the links](network.md#the-topology) of the network. | Required |

**`hardware.network`**: [mapping]

| Description | Default |
| --- | --- |
| The [network settings](network.md#network-settings). | The default of each setting |

A simai experiment has the same `hardware`.

## `training`

Simulate one training step.

**`training.engine`**: [string]

| Description | Default |
| --- | --- |
| The training framework: `megatron` or `torchtitan`. | Required |

**`training.gpus`**: [list of integers]

| Description | Default |
| --- | --- |
| The indices of the GPUs that the training uses. | Required |

**`training.options`**: [mapping]

| Description | Default |
| --- | --- |
| The options of the framework, with the names of the framework. | The defaults of the framework |

Megatron takes its own option names, such as `tensor_model_parallel_size` and `micro_batch_size`.

torchtitan takes the names of its command line:

```yaml
training:
  engine: torchtitan
  options:
    parallelism.tensor_parallel_degree: 4
    parallelism.data_parallel_shard_degree: 2
    training.local_batch_size: 2
    training.seq_len: 1024
  gpus: [0, 1, 2, 3, 4, 5, 6, 7]
```

| torchtitan option | Description |
| --- | --- |
| `parallelism.tensor_parallel_degree` | The count of GPUs of tensor parallelism. |
| `parallelism.data_parallel_shard_degree` | The count of groups of FSDP. |
| `parallelism.disable_loss_parallel` | Compute the loss on one GPU. |
| `training.local_batch_size` | The sequences of one GPU group in one micro-batch. |
| `training.seq_len` | The tokens of one sequence. It must equal the sequence length of the workload. |
| `training.max_norm` | The limit of the gradient norm. |
| `training.mixed_precision_param` | The data type of the parameters under FSDP. |
| `activation_checkpoint.mode` | The activation checkpointing mode. |

The sequences of one step of the workload are the global batch. When they are more than
`training.local_batch_size` times the count of FSDP groups, torchtitan accumulates gradients over
several micro-batches.

### Pipeline parallelism with Megatron

Megatron takes `pipeline_model_parallel_size` above 1. UltraSim then simulates Megatron's 1F1B
schedule of the whole mini-batch. The step time is structurally verified, and its fidelity is
unmeasured. [Output](output.md#pipeline-stages) describes the times of each pipeline stage.

With `pipeline_model_parallel_size` above 1, UltraSim refuses these when it reads the options,
before any trace:

| Refused | Why |
| --- | --- |
| `virtual_pipeline_model_parallel_size` above 1 | Only the 1F1B schedule without virtual stages is modelled. |
| `expert_model_parallel_size` above 1 | Expert parallelism is not modelled across pipeline stages. |
| A model with MoE layers | Only a dense model is modelled across pipeline stages. |
| `overlap_grad_reduce: true` | The option is not modelled across pipeline stages. |
| `optimizer_cpu_offload: true` | The option is not modelled across pipeline stages. |
| A layer count (`num_layers`, else the model's own count) that `pipeline_model_parallel_size` does not divide | An uneven split is not modelled. |

It refuses these later, when it first knows them:

| Refused | When | Why |
| --- | --- | --- |
| Tied embeddings | When it builds the model | The all-reduce of the embedding group is not traced. |
| Packed micro-batches (`Batch.envelopes`) | When it costs the step | A mini-batch is one program of micro-batches of equal rows. |
| Extra host time of a first launch (`first_issue_ns`) | When it costs the step | A mini-batch is one program, so its first micro-batch is not launched apart. |
| A forward-only pass | When it costs the step | Only the stage schedule of a training mini-batch is simulated. |

`overlap_p2p_comm` is not an option that UltraSim takes, so UltraSim refuses it at any pipeline size.
[`ultrasim calibrate --type gpu`](calibration.md) also refuses an experiment with
`pipeline_model_parallel_size` above 1.

The simulation of a pipeline has two known limits:

- A real Megatron run with `variable_seq_lengths` on sends one more small message for the shape of
  each tensor, and waits for the GPU once more for each transfer. UltraSim leaves both out, so the
  simulated step is shorter by that time.
- A simulated send finishes when its last packet leaves the sender, also before the receiver asks
  for it. With NCCL 2.29.2, a real send has credit for about 1 MiB a channel and then waits for the
  receiver, and over InfiniBand no data leaves before the receive is posted. The simulation
  therefore releases the sender early, mostly in the warm-up of the first stage. The exposed wait
  and the other idle time of a stage can be wrong, while the step time changes less.

The cost of a simulation grows with the count of micro-batches. Without a pipeline, UltraSim
simulates one micro-batch and multiplies its time. With a pipeline, it simulates every micro-batch
of the mini-batch in one kernel run. The sim image and the kernel run time therefore grow with that
count. UltraSim refuses a sim image that does not fit on the GPU that runs the simulation.

## `serving`

Simulate vLLM while it serves the requests of the workload.

**`serving.engine`**: [string]

| Description | Default |
| --- | --- |
| The serving framework: `vllm`. | Required |

**`serving.options`**: [mapping]

| Description | Default |
| --- | --- |
| vLLM's engine arguments, with vLLM's names, such as `tensor_parallel_size` and `max_num_seqs`. | vLLM's defaults |

**`serving.instances`**: [list]

| Description | Default |
| --- | --- |
| The vLLM servers. | Required |

**`serving.instances[].role`**: [string]

| Description | Default |
| --- | --- |
| `both`, or `prefill` and `decode` for disaggregated prefill and decode. | Required |

**`serving.instances[].gpus`**: [list of integers]

| Description | Default |
| --- | --- |
| The indices of the GPUs of the server. | Required |

**`serving.instances[].options`**: [mapping]

| Description | Default |
| --- | --- |
| Engine arguments of this server only. | `{}` |

**`serving.kv_transfer_bytes_per_s`**: [number]

| Description | Default |
| --- | --- |
| The rate at which a `prefill` server sends a KV cache to the `decode` server. | Required with a `decode` server |

**`serving.expert_routing`**: [string]

| Description | Default |
| --- | --- |
| For an MoE model, how the tokens are spread over the experts: `uniform` or `balanced`. | `uniform` |

**`serving.routing_draw`**: [string]

| Description | Default |
| --- | --- |
| `uniform_random`, when the real vLLM runs with `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random`. | Not set |

**`serving.enable_symbolic_tracing`**: [boolean]

| Description | Default |
| --- | --- |
| Makes the simulation faster. The results do not change. | `false` |

## `chakra_et`

Replay [Chakra](https://github.com/mlcommons/chakra) execution traces, one for each GPU. UltraSim
reads a trace as ASTRA-sim reads it.

**`chakra_et.prefix`**: [string]

| Description | Default |
| --- | --- |
| The path of the trace files without `.<r>.et`. The trace of GPU r is `<prefix>.<r>.et`: for the prefix `traces/all_reduce`, GPU 0 reads `traces/all_reduce.0.et`. There is one file for each GPU of `hardware.machine.topology`. | Required |

```yaml
chakra_et:
  prefix: examples/chakra_et_all_reduce/all_reduce
```

### Trace attributes

A trace file holds one metadata message and then one message for each node. UltraSim reads these
fields and attributes of a node. Each one is optional unless the table says that it is required.

| Field or attribute | On | Description | When it is not set |
| --- | --- | --- | --- |
| `duration_micros` | A compute node | The duration of the node, in microseconds. UltraSim does not read the `duration_micros` of a communication node: it simulates the communication. | 0 |
| `ctrl_deps`, `data_deps` | Each node | The nodes that finish before the node starts. A node that depends on a collective starts when the collective finishes, and a node that depends on a send starts when the last packet of the send leaves the GPU's NIC. | The node starts at once |
| `is_cpu_op` | Each node | `true` for an operation of the CPU, `false` for an operation of the GPU. A communication node runs on the GPU. | `false` |
| `comm_type` | A collective node | The collective, a Chakra `CollectiveCommType`. | Required |
| `comm_size` | A collective, send or receive node | The size of the message, in bytes. | Required |
| `pg_name` | A collective node | The process group of the collective: an integer, written as text. `0` is all GPUs. | All GPUs |
| `comm_dst` | A send node | The GPU that receives the message. | Required |
| `comm_src` | A receive node, a broadcast node | The GPU that sends the message. A broadcast node sets `comm_src` to its root. | Required |
| `comm_tag` | A send or receive node | The tag of the message. | Required |

Each GPU runs one CPU operation, one GPU compute operation and one collective or send at a time. A
receive does not wait for another operation. UltraSim runs the operations of each kind in one fixed
order: a node runs after the nodes that it depends on, and between two nodes that can run, the node
with the lower ID runs first.

The collectives of one process group join across the GPUs in this order: the first collective of
the group on each GPU is one collective, and the second is the next. The sends from one GPU to
another with one tag join the receives of that tag in the same order.

A process group other than `0` needs a metadata node (`METADATA_NODE`) in each trace file that
uses it. The `inputs.values` of the node holds the groups as Chakra writes them:

```text
['[{"pg_name": "1", "ranks": [0, 1]}, {"pg_name": "2", "ranks": [2, 3]}]']
```

An empty `ranks` is all GPUs. A node that depends on a metadata node depends on the nodes that the
metadata node depends on.

A PyTorch trace that Chakra converts has no process root. A thread root,
`[pytorch|profiler|execution_trace|thread]`, may depend on a node that is not in the file.

UltraSim refuses a trace in which:

- A node sets `duration_ns`, `sync_type`, `host_ns`, `collective_id`, `launch_latency_ns`,
  `realization`, `route`, `split_bytes`, `steps_ride_one_peer_connection` or
  `custom_input_copy_ns`. UltraSim does not read these attributes from a trace.
- A communication node sets `is_cpu_op` to `true`.
- A send has no receive, or a receive has no send.
- The GPUs wait for each other in a cycle, so that no GPU can continue. The refusal names one
  operation of the cycle.

## `simai`

Simulate one training step or one inference forward pass of a [SimAI](https://github.com/aliyun/SimAI)
workload file.

**`simai.workload`**: [string]

| Description | Default |
| --- | --- |
| The path of a SimAI workload file. Its `all_gpus` is the count of GPUs of `hardware.machine.topology`. | Required |

```yaml
simai:
  workload: examples/simai/all_to_all_fattree_16.txt
```

[`python -m tools.simai_to_experiment`](cli.md#python--m-toolssimai_to_experiment) writes a simai
experiment from a SimAI topology file.

### The workload file

The first line of the file holds the parallelism, the second line the count of layers. Each layer
is one line of twelve fields: a name, a dependency, the compute time, the collective and the bytes
of the forward pass, of the input gradient and of the weight gradient, and a weight update time.
UltraSim reads these keys of the first line:

| Key | Description | When it is not set |
| --- | --- | --- |
| `all_gpus` | The count of GPUs. | Required |
| `model_parallel_NPU_group` | The count of GPUs of tensor parallelism. | Required |
| `ep` | The count of GPUs of expert parallelism. | Required for an `_EP` or `_DP_EP` collective |
| `pp` | The count of pipeline stages. A workload with a data-parallel collective must set 1. | 1 |
| `mode` | `0` for a training step, `1` for an inference forward pass. | `0` |
| `checkpoints`, `checkpoint_initiates` | Recomputation. UltraSim refuses a value other than 0. | 0 |

A training step runs the forward pass of each layer, from the first layer to the last. Then, from
the last layer to the first, it runs the input gradient and the weight gradient of each layer. An
inference forward pass runs the forward pass of each layer only. The weight update time is not
used.

A collective is `ALLREDUCE`, `ALLGATHER`, `REDUCESCATTER` or `ALLTOALL`, or `NONE` for no
collective. A collective of the forward pass or of the input gradient spans the GPUs of tensor
parallelism, and a collective of the weight gradient the GPUs of data parallelism. The suffix `_EP`
makes a collective span the GPUs of expert parallelism, and `_DP_EP` the GPUs of data parallelism
over the experts. A collective of fewer than 4096 bytes moves 4096 bytes. A collective of 0 bytes,
or of one GPU, moves nothing.

The next compute of a GPU starts when a forward or input-gradient collective finishes. A
weight-gradient collective runs at the same time as the compute after it, and the step ends when
it finishes.

To simulate several inference forward passes, repeat the layers of the file and multiply its count
of layers.

## `workload`

**`workload.file`**: [string]

| Description | Default |
| --- | --- |
| A [`workload.json`](#workloadjson). | Required |

**`workload.sampling`**: [mapping]

| Description | Default |
| --- | --- |
| For serving, vLLM's `SamplingParams` of every request, such as `temperature`. | vLLM's defaults |

**`workload.clients`**: [integer]

| Description | Default |
| --- | --- |
| For serving, the count of closed-loop clients. Each client sends its next request when the previous one finishes. | Not set: each request arrives at its `arrival_ns` |

### `workload.json`

The requests to serve, or the batches to train on.
[`python -m tools.workload_generator`](cli.md#python--m-toolsworkload_generator) generates this file.

```json
{"steps": [{"step": 0, "sequences": [{"prompt_length": 566, "response_length": 66, "arrival_ns": 0}]}]}
```

For serving, the file has one step, and each sequence is one request. For training, each step is one global batch.

| Key of a sequence | Description | Default |
| --- | --- | --- |
| `prompt_length` | The token count of the prompt. | Required |
| `response_length` | The count of generated tokens. | `0` |
| `arrival_ns` | For serving, the arrival time of the request. | – |
| `batch_size` | The count of identical sequences. | `1` |
| `turns` | For a multi-turn request, a list of turns with `prompt_length`, `response_length` and `tool_ns`. | – |

## `memory`

**`memory.trainer_non_torch_bytes`**: [integer]

| Description | Default |
| --- | --- |
| For training, the GPU memory that the process uses outside PyTorch. | The value in the calibration |

## `sweep`

Run several simulations that differ in the values of some fields. A key is the path of a field.

**`sweep.grid`**: [mapping]

| Description | Default |
| --- | --- |
| One simulation for every combination of the values. | – |

**`sweep.zip`**: [mapping]

| Description | Default |
| --- | --- |
| The keys change together: one simulation for each position of the lists. | – |

```yaml
sweep:
  zip:
    serving.options.max_num_seqs: [128, 256]
    serving.options.max_num_batched_tokens: [4096, 8192]
  grid:
    workload.file:
    - examples/workloads/burst_256_seed0.json
    - examples/workloads/burst_256_seed1.json
```

This example runs four simulations: the pairs `(128, 4096)` and `(256, 8192)`, each with the two workloads.
