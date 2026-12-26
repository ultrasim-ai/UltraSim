# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`PlenaPricer.price` of one operation: the cycles of PLENA's performance model at the operation's
shapes, and the counters of what it does not price. Each literal is worked by hand from the formulas
of `perf_model.py` at the copied settings: `BLEN` and `M_MM` 128, `MLEN` and `VLEN` 2048."""

from types import SimpleNamespace

import pytest

from ultrasim.frontend.compute_modeling.plena import PlenaPricer
from ultrasim.frontend.compute_modeling.plena.perf_model import (
    HardwareConfig,
    PerfModel,
    load_hardware_config_from_toml,
)
from ultrasim.paths import data_dir

pytestmark = pytest.mark.cpu_only


def build_tensor(*shape):
    return SimpleNamespace(shape=shape)


def build_operation(name, *positional, output_shapes=(), backward=False):
    return SimpleNamespace(
        name=name, arguments=(positional, {}), output_shapes=output_shapes, backward=backward
    )


def build_product(rows, inner, columns, backward=False):
    return build_operation(
        "mm.default",
        build_tensor(rows, inner),
        build_tensor(inner, columns),
        output_shapes=((rows, columns),),
        backward=backward,
    )


def build_attention(query_shape, key_shape):
    return build_operation(
        "_scaled_dot_product_flash_attention_for_cpu.default",
        build_tensor(*query_shape),
        build_tensor(*key_shape),
        build_tensor(*key_shape),
    )


def read_copied_config() -> HardwareConfig:
    return load_hardware_config_from_toml(str(data_dir() / "plena" / "plena_settings.toml"))


def build_perf_model() -> PerfModel:
    return PerfModel(read_copied_config(), str(data_dir() / "plena" / "customISA_lib.json"))


@pytest.mark.parametrize(
    "operation, cycles",
    [
        # 8 x 1 x 64 blocks x 128
        pytest.param(build_product(1024, 2048, 8192), 65_536, id="mm"),
        pytest.param(
            build_operation(
                "addmm.default",
                build_tensor(8192),
                build_tensor(1024, 2048),
                build_tensor(2048, 8192),
            ),
            65_536,
            id="addmm",
        ),
        # 2 products of one block
        pytest.param(
            build_operation("bmm.default", build_tensor(2, 8, 64), build_tensor(2, 64, 8)),
            256,
            id="bmm",
        ),
        # (4101 + 1024 x 7 + 1028 + 1024 x 6) x 16 heads x 2
        pytest.param(
            build_attention((2, 16, 512, 128), (2, 16, 1024, 128)), 590_112, id="attention_prefill"
        ),
        # (2053 + 512 x 7 x 4 + 2052 + 512 x 6 x 4) x 8 key heads x 2
        pytest.param(
            build_attention((2, 32, 512, 128), (2, 8, 512, 128)),
            491_664,
            id="attention_grouped_query",
        ),
        # (130 + 7 + 129 + 3) x 16 heads x 2
        pytest.param(
            build_attention((2, 16, 1, 128), (2, 16, 512, 128)), 8_608, id="attention_decode"
        ),
        # one query token against one key is prefill: (133 + 7 + 132 + 6) x 16 heads x 2
        pytest.param(
            build_attention((2, 16, 1, 128), (2, 16, 1, 128)), 8_896, id="attention_one_token"
        ),
        # 4 vectors x 6 x 1024 rows
        pytest.param(
            build_operation(
                "silu.default", build_tensor(2, 512, 8192), output_shapes=((2, 512, 8192),)
            ),
            24_576,
            id="silu",
        ),
        # 16 vectors x 6 x 2 rows
        pytest.param(
            build_operation("_softmax.default", build_tensor(2, 32000), 1, False), 192, id="softmax"
        ),
        # the same along the first dimension
        pytest.param(
            build_operation("_softmax.default", build_tensor(32000, 2), 0, False),
            192,
            id="softmax_first_dimension",
        ),
        # 10 setup cycles + 1 vector x 8 x 1024 rows
        pytest.param(
            build_operation(
                "_fused_rms_norm.default",
                build_tensor(2, 512, 2048),
                [2048],
                build_tensor(2048),
                None,
            ),
            8_202,
            id="rms_norm",
        ),
        # 3 setup cycles + 1024 rows
        pytest.param(
            build_operation("embedding.default", build_tensor(32000, 2048), build_tensor(2, 512)),
            1_027,
            id="embedding",
        ),
        # 4 x 1024 rows
        pytest.param(
            build_operation("add.Tensor", build_tensor(2, 512, 2048), build_tensor(2, 512, 2048)),
            4_096,
            id="add",
        ),
        pytest.param(
            build_operation("add_.Tensor", build_tensor(2, 512, 2048), build_tensor(2, 512, 2048)),
            4_096,
            id="add_in_place",
        ),
    ],
)
def test_plena_pricer_charges_cycles(operation, cycles):
    pricer = PlenaPricer()

    assert pricer.price(operation) == pytest.approx(cycles * 1e-6)
    assert pricer.cycle_count == cycles
    assert pricer.name_to_unmodelled_count == {}
    assert pricer.backward_count == 0


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(
            build_operation("add.Tensor", build_tensor(2, 512, 2048), 1.0), id="add_scalar"
        ),
        pytest.param(
            build_operation("add.Tensor", build_tensor(2, 512, 2048), build_tensor(2048)),
            id="add_broadcast",
        ),
        pytest.param(build_operation("pow.Tensor_Scalar", build_tensor(2, 512, 2048), 2), id="pow"),
        pytest.param(
            build_operation("mul.Tensor", build_tensor(2, 512, 2048), build_tensor(2, 512, 2048)),
            id="mul",
        ),
        pytest.param(
            build_operation("native_layer_norm.default", build_tensor(2, 512, 2048), [2048]),
            id="layer_norm",
        ),
        # PLENA's norm is over the hidden size alone
        pytest.param(
            build_operation("_fused_rms_norm.default", build_tensor(2, 512, 2048), [512, 2048]),
            id="rms_norm_over_two_dimensions",
        ),
        pytest.param(
            build_operation("_log_softmax.default", build_tensor(2, 32000), 1, False),
            id="log_softmax",
        ),
        pytest.param(build_attention((512, 128), (512, 128)), id="attention_two_dimensional"),
        pytest.param(
            build_attention((2, 12, 512, 128), (2, 8, 512, 128)), id="attention_uneven_heads"
        ),
    ],
)
def test_plena_pricer_counts_unmodelled(operation):
    pricer = PlenaPricer()

    assert pricer.price(operation) == 0
    assert pricer.price(operation) == 0
    assert pricer.name_to_unmodelled_count == {operation.name: 2}
    assert pricer.cycle_count == 0
    assert pricer.backward_count == 0


def test_plena_pricer_counts_backward():
    pricer = PlenaPricer()

    assert pricer.price(build_product(1024, 2048, 8192, backward=True)) == 0
    assert pricer.backward_count == 1
    assert pricer.name_to_unmodelled_count == {}
    assert pricer.cycle_count == 0


def test_plena_pricer_frequency_scales_time():
    pricer = PlenaPricer(frequency_hz=2e9)

    assert pricer.price(build_product(1024, 2048, 8192)) == pytest.approx(0.032768)
    assert pricer.cycle_count == 65_536


def test_plena_pricer_reads_hardware_config():
    config = HardwareConfig(**{**read_copied_config().model_dump(), "BLEN": 256})
    pricer = PlenaPricer(config)

    # 4 x 1 x 32 blocks x 256
    assert pricer.price(build_product(1024, 2048, 8192)) == pytest.approx(0.032768)
    assert pricer.cycle_count == 32_768


def test_matrix_product_matches_lm_head():
    pricer = PlenaPricer()
    pricer.price(build_product(1000, 3000, 5000))

    # the head adds 3 setup cycles
    assert pricer.cycle_count == build_perf_model().lm_head_full_seq(3000, 5000, 1000, 1) - 3
    assert pricer.cycle_count == 81_920


def test_silu_matches_feed_forward():
    silu_pricer = PlenaPricer()
    silu_pricer.price(
        build_operation("silu.default", build_tensor(1000, 5000), output_shapes=((1000, 5000),))
    )
    product_pricer = PlenaPricer()
    for product in (
        build_product(1000, 2048, 5000),
        build_product(1000, 2048, 5000),
        build_product(1000, 5000, 2048),
    ):
        product_pricer.price(product)

    feed_forward_cycles = build_perf_model().feed_forward(2048, 5000, 1000, 1)
    assert silu_pricer.cycle_count == feed_forward_cycles - product_pricer.cycle_count
    assert silu_pricer.cycle_count == 18_000


@pytest.mark.parametrize("frequency_hz", [0, -1e9, float("nan")], ids=["zero", "negative", "nan"])
def test_plena_pricer_rejects_frequency(frequency_hz):
    with pytest.raises(ValueError, match="frequency_hz"):
        PlenaPricer(frequency_hz=frequency_hz)


def test_plena_pricer_rejects_head_size_above_matrix_length():
    hardware_config = read_copied_config().model_copy(update={"HLEN": 4096})
    with pytest.raises(ValueError, match="HLEN"):
        PlenaPricer(hardware_config=hardware_config)
