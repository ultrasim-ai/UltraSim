# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`PlenaPricer`, the pricer that gives an operation PLENA's time by `perf_model`."""

from __future__ import annotations

import collections
import math

from ultrasim.frontend.compute_modeling.plena.perf_model import (
    HardwareConfig,
    PerfModel,
    load_hardware_config_from_toml,
)
from ultrasim.paths import data_dir

# The start of every scaled dot product attention overload's name; the rest names its backend.
ATTENTION_NAME_PREFIX = "_scaled_dot_product_"


class PlenaPricer:
    """A `Pricer` of PLENA, an accelerator for language-model inference. It prices each forward
    operation alone, from its name and shapes: every time above 0 is the result of a `PerfModel`
    method or a term copied from one. An operation PLENA has no term for, and every backward
    operation, takes 0 and is counted. `docs/plena.md` holds the table of the priced operations.

    `hardware_config` is PLENA's hardware sizes and latency settings, the copied
    `plena_settings.toml` when None; `load_hardware_config_from_toml` builds another. The
    instruction latencies always come from the copied `customISA_lib.json`. A config whose `HLEN` is
    above its `MLEN` raises `ValueError`. `frequency_hz` is the
    clock frequency that turns cycles into time; a value of 0 or less raises `ValueError`.

    Three counters are totals since the pricer was built, so a pricer that serves several traces
    holds their sum:

    - `cycle_count`: the clock cycles charged. PLENA's time is `cycle_count / frequency_hz` seconds.
    - `name_to_unmodelled_count`: the forward operations not priced, by `Operation.name`.
    - `backward_count`: the backward operations.
    """

    def __init__(
        self, hardware_config: HardwareConfig | None = None, frequency_hz: float = 1e9
    ) -> None:
        if not frequency_hz > 0:
            raise ValueError(f"frequency_hz is {frequency_hz!r}; a clock frequency is above 0")
        plena_directory = data_dir() / "plena"
        if hardware_config is None:
            hardware_config = load_hardware_config_from_toml(
                str(plena_directory / "plena_settings.toml")
            )
        if hardware_config.HLEN > hardware_config.MLEN:
            raise ValueError(
                f"hardware_config has HLEN {hardware_config.HLEN} above MLEN "
                f"{hardware_config.MLEN}; PLENA's attention fits whole heads in one matrix unit"
            )
        self.perf_model = PerfModel(hardware_config, str(plena_directory / "customISA_lib.json"))
        self.frequency_hz = frequency_hz
        self.cycle_count = 0
        self.name_to_unmodelled_count: dict[str, int] = collections.Counter()
        self.backward_count = 0

    def price(self, operation) -> float:
        """The time of `operation` on PLENA in milliseconds, 0 for one it does not price."""
        if operation.backward:
            self.backward_count += 1
            return 0.0
        cycles = _calculate_cycles(self.perf_model, operation)
        if cycles is None:
            self.name_to_unmodelled_count[operation.name] += 1
            return 0.0
        self.cycle_count += cycles
        return cycles / self.frequency_hz * 1e3


def _calculate_cycles(perf_model: PerfModel, operation) -> int | None:
    """The cycles of a forward operation; None when no term fits its name and shapes."""
    if operation.name.startswith(ATTENTION_NAME_PREFIX):
        return _calculate_attention_cycles(perf_model, operation)
    calculate = _NAME_TO_CALCULATION.get(operation.name)
    return None if calculate is None else calculate(perf_model, operation)


def _get_shape(operation, position: int) -> tuple[int, ...] | None:
    """The shape of the tensor at a positional argument; None when no tensor is there."""
    positional, _ = operation.arguments
    if position >= len(positional):
        return None
    shape = getattr(positional[position], "shape", None)
    return None if shape is None else tuple(shape)


def _calculate_product_term(
    perf_model: PerfModel, row_count: int, inner: int, column_count: int
) -> int:
    """The matrix product term of `PerfModel.lm_head_full_seq`, without its setup cycles."""
    return (
        math.ceil(row_count / perf_model.blen)
        * math.ceil(inner / perf_model.mlen)
        * math.ceil(column_count / perf_model.blen)
        * perf_model.instr["M_MM"]
    )


def _calculate_product_cycles(
    perf_model: PerfModel, operation, left_position: int = 0
) -> int | None:
    left = _get_shape(operation, left_position)
    right = _get_shape(operation, left_position + 1)
    if left is None or right is None or len(left) != 2 or len(right) != 2 or left[1] != right[0]:
        return None
    return _calculate_product_term(perf_model, *left, right[1])


def _calculate_biased_product_cycles(perf_model: PerfModel, operation) -> int | None:
    # position 0 is the bias, which PLENA has no term for
    return _calculate_product_cycles(perf_model, operation, left_position=1)


def _calculate_batched_product_cycles(perf_model: PerfModel, operation) -> int | None:
    """One matrix product for each of the batch: PLENA has no batched term."""
    left, right = _get_shape(operation, 0), _get_shape(operation, 1)
    if left is None or right is None or len(left) != 3 or len(right) != 3:
        return None
    batch, row_count, inner = left
    if right[:2] != (batch, inner):
        return None
    return batch * _calculate_product_term(perf_model, row_count, inner, right[2])


def _calculate_attention_cycles(perf_model: PerfModel, operation) -> int | None:
    query, key = _get_shape(operation, 0), _get_shape(operation, 1)
    if query is None or key is None or len(query) != 4 or len(key) != 4:
        return None
    batch, query_head_count, query_tokens, head_dim = query
    key_batch, key_head_count, key_tokens, key_head_dim = key
    if (key_batch, key_head_dim) != (batch, head_dim):
        return None
    if key_head_count == 0 or query_head_count % key_head_count:
        return None
    # one new token against stored keys
    mode = "decode" if query_tokens == 1 and key_tokens > 1 else "prefill"
    return perf_model.flash_attention(
        query_head_count, key_head_count, head_dim, query_tokens, key_tokens, batch, mode
    )


def _calculate_silu_cycles(perf_model: PerfModel, operation) -> int | None:
    """The SiLU term of `PerfModel.feed_forward`."""
    if not operation.output_shapes or not operation.output_shapes[0]:
        return None
    *row_sizes, column_count = operation.output_shapes[0]
    vector_count = math.ceil(column_count / perf_model.vlen)
    return vector_count * 6 * perf_model.instr["V_BASIC"] * math.prod(row_sizes)


# The methods below read the sequence length and the batch only as their product, so the rows are
# passed as the sequence length of one batch.


def _calculate_softmax_cycles(perf_model: PerfModel, operation) -> int | None:
    shape = _get_shape(operation, 0)
    positional, _ = operation.arguments
    if not shape or len(positional) < 2:
        return None
    row_sizes = list(shape)
    column_count = row_sizes.pop(positional[1])
    return perf_model.softmax_full_seq(column_count, math.prod(row_sizes), 1)


def _calculate_rms_norm_cycles(perf_model: PerfModel, operation) -> int | None:
    """An RMSNorm over the last dimension, which a trace on a CUDA device records as one
    operation."""
    shape = _get_shape(operation, 0)
    positional, _ = operation.arguments
    if not shape or len(positional) < 2 or list(positional[1]) != [shape[-1]]:
        return None
    *row_sizes, hidden_size = shape
    return perf_model.rms_layer(hidden_size, math.prod(row_sizes), 1, "prefill")


def _calculate_embedding_cycles(perf_model: PerfModel, operation) -> int | None:
    table, indices = _get_shape(operation, 0), _get_shape(operation, 1)
    if table is None or indices is None or len(table) != 2:
        return None
    return perf_model.embeddings(table[1], math.prod(indices), 1, "prefill")


def _calculate_add_cycles(perf_model: PerfModel, operation) -> int | None:
    """A residual's cycles for any add of two tensors of one shape: a recording does not tell a
    residual from another add."""
    shape = _get_shape(operation, 0)
    if not shape or _get_shape(operation, 1) != shape:
        return None
    *row_sizes, hidden_size = shape
    return perf_model.residual(hidden_size, math.prod(row_sizes), 1, "prefill")


_NAME_TO_CALCULATION = {
    "mm.default": _calculate_product_cycles,
    "addmm.default": _calculate_biased_product_cycles,
    "bmm.default": _calculate_batched_product_cycles,
    "silu.default": _calculate_silu_cycles,
    "_softmax.default": _calculate_softmax_cycles,
    "embedding.default": _calculate_embedding_cycles,
    "_fused_rms_norm.default": _calculate_rms_norm_cycles,
    "add.Tensor": _calculate_add_cycles,
    "add_.Tensor": _calculate_add_cycles,
}
