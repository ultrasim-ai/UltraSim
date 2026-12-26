# PLENA

The PLENA pricer, `PlenaPricer`, is a [pricer](python.md#use-your-own-pricer) of `ultrasim.trace` that times a
recorded operation on PLENA, an accelerator for language-model inference, with PLENA's performance model. The model is
copied from PLENA. [`data/plena/NOTICE`](../data/plena/NOTICE) gives its source commit and how to update the copy.

The pricer and this document are on the `aria` branch. The pricer needs `pydantic`, which the
[full installation](../README.md#installation) holds.

## Time a model

Pass a `PlenaPricer` to `ultrasim.trace`:

```python
import torch

import ultrasim
from ultrasim.frontend.compute_modeling.plena import PlenaPricer

if __name__ == "__main__":
    machine = ultrasim.MachineProfile.from_path(
        "data/machine_profiles/h20-node", calibrations=["data/calibrations/h20-node"]
    )
    pricer = PlenaPricer()

    with ultrasim.trace(world_size=2, machine=machine, pricer=pricer) as traces:
        model = torch.nn.Sequential(
            torch.nn.RMSNorm(2048, dtype=torch.bfloat16),
            torch.nn.Linear(2048, 8192, dtype=torch.bfloat16),
            torch.nn.SiLU(),
            torch.nn.Linear(8192, 2048, dtype=torch.bfloat16),
        )
        model(torch.randn(2, 512, 2048, dtype=torch.bfloat16))

    result = ultrasim.simulate(traces, out="runs/plena")
    print(result.metrics["program_finish_ns"])
    print(pricer.cycle_count)
    print(pricer.name_to_unmodelled_count)
    print(pricer.backward_count)
```

`PlenaPricer(hardware_config=None, frequency_hz=1e9)` takes these parameters:

| Parameter | Description | Default |
| --- | --- | --- |
| `hardware_config` | PLENA's [hardware sizes and latency settings](#use-another-hardware-size). An `HLEN` above `MLEN` raises `ValueError`. | `data/plena/plena_settings.toml` |
| `frequency_hz` | The clock frequency that turns cycles into time. A value of 0 or less raises `ValueError`. | `1e9` |

## Read PLENA's time

PLENA's time is `pricer.cycle_count / pricer.frequency_hz`, in seconds. The block records one rank, so this is the
time of the operations of one device.

The simulated time that `simulate` reports is not PLENA's time. It also holds the host time of `machine`, which is
still a GPU machine profile. [Use your own pricer](python.md#use-your-own-pricer) says what else comes from `machine`,
and which operations no pricer is asked about.

## Read the counters

The pricer has three counters:

| Counter | Content |
| --- | --- |
| `cycle_count` | The clock cycles that the pricer charged. |
| `name_to_unmodelled_count` | The count of the forward operations that the pricer did not price, by operation name. |
| `backward_count` | The count of the backward operations. |

Read the counters after every trace. An operation that the pricer does not price takes 0 ns, so PLENA's time can be
much too low.

The counters are totals since you built the pricer. Build one pricer for each `trace` block to get the counts of that
block. The decorator form of `trace` uses its pricer again on every call, so the counts add up.

## What the pricer prices

The pricer prices each operation alone, from its name and shapes. It does not know which layer an operation belongs
to. Each time above 0 is the result of a `PerfModel` method of PLENA, or a term copied from one.

In this table, `BLEN`, `MLEN` and `VLEN` are PLENA's hardware sizes. `M_MM` and `V_BASIC` are the cycles of one
instruction. `rows` is the product of all the other sizes of the tensor.

| Operation name | Operation and shapes | Cycles |
| --- | --- | --- |
| `mm.default` | A product of two matrices, `(R, K)` and `(K, N)`. | `ceil(R / BLEN) * ceil(K / MLEN) * ceil(N / BLEN) * M_MM` |
| `addmm.default` | The same product with a bias, such as `torch.nn.Linear` with a bias. | As `mm.default`. The bias adds no cycles. |
| `bmm.default` | A batched product, `(b, R, K)` and `(b, K, N)`. | `b` times the cycles of `mm.default` |
| Starts with `_scaled_dot_product_` | `scaled_dot_product_attention` with a query `(B, Hq, S, D)` and a key `(B, Hk, S_kv, D)`, where `Hq` is a multiple of `Hk`. | `flash_attention(Hq, Hk, D, S, S_kv, B, mode)` |
| `silu.default` | SiLU with an output `(..., N)`. | `ceil(N / VLEN) * 6 * V_BASIC * rows` |
| `_softmax.default` | Softmax along a dimension of size `N`. | `softmax_full_seq(N, rows, 1)` |
| `_fused_rms_norm.default` | `torch.nn.RMSNorm` over the last dimension, of size `H`, in a trace with `device="cuda"`. | `rms_layer(H, rows, 1, "prefill")` |
| `embedding.default` | An embedding with a table `(V, H)`. `rows` is the count of indices. | `embeddings(H, rows, 1, "prefill")` |
| `add.Tensor`, `add_.Tensor` | An add of two tensors of one shape `(..., H)`. | `residual(H, rows, 1, "prefill")` |

PLENA's `residual` rounds `H / VLEN` down. An add with `H` below `VLEN` therefore gets no compute cycles, and
`name_to_unmodelled_count` does not count it. Its time is 0, unless the tensor is larger than PLENA's vector SRAM. For
such a tensor, `residual` still charges prefetch cycles.

The pricer cannot tell a residual connection from another add. It prices every add of two tensors of one shape as a
residual.

### Attention

The pricer reads these cases from the shapes of the attention call:

- **Grouped-query attention**, when the key keeps its own head count, for example with `enable_gqa=True`.
- **A decode step**, which is a query of one token against a key of more than one token. `mode` is then `"decode"`,
  and `"prefill"` in all other cases. A prefill call with these shapes also gets the decode price.

A recording does not mark the cases below, so the pricer prices them as ordinary operations:

- Grouped-query keys that the model expands to the head count of the query.
- Sliding-window attention.
- The matrix products of mixture-of-experts layers.

### Operations that take 0 ns

The pricer returns 0 for the operations below and counts them:

- Every operation that is not in the table, such as `mul`, `pow`, `log_softmax` and a change of dtype.
- An operation in the table whose shapes do not match, such as an add with a number or with a broadcast shape.
- `torch.nn.RMSNorm` in a trace with the default device. That trace records the norm as several elementwise
  operations (`pow`, `mean`, `add_`, `rsqrt`, `mul`), and PLENA has a term for the whole norm only. Trace with
  `device="cuda"` to get the norm as one operation, which the pricer prices.
- `torch.nn.LayerNorm`, which records `native_layer_norm.default`. PLENA has no term for it.
- Every backward operation, because PLENA models inference. `backward_count` counts them.

A bias in `addmm.default` also adds no time, but no counter holds it.

## Use another hardware size

Copy `data/plena/plena_settings.toml`, change the copy, and load it with PLENA's loader:

```python
from ultrasim.frontend.compute_modeling.plena import PlenaPricer
from ultrasim.frontend.compute_modeling.plena.perf_model import load_hardware_config_from_toml

hardware_config = load_hardware_config_from_toml("my_plena_settings.toml")
pricer = PlenaPricer(hardware_config=hardware_config)
```

The loader reads only the `ANALYTIC` tables of the file. The instruction latencies always come from
`data/plena/customISA_lib.json`, whose expressions use these settings.
