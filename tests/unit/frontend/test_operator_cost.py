# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The framework time an operation issues on the host, by its direction, and the host time of a
point-to-point transfer."""

import pytest

from tests.builders import host_tables
from tests.fakes import FakeOperation
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.operator_cost import framework_issue_ns, price_transfer_ns

pytestmark = pytest.mark.cpu_only


def test_framework_issue_follows_direction(tmp_path):
    categories, cuda_terms = host_tables(
        tmp_path,
        [
            ("launch", "megatron", "framework_forward call", 100),
            ("launch", "megatron", "framework_backward call", 250),
        ],
    )
    operations = [
        FakeOperation("forward", backward=False),
        FakeOperation("backward", backward=True),
    ]
    assert framework_issue_ns(operations, HostProfile(categories, cuda_terms)) == [100, 250]


@pytest.mark.parametrize(("is_send", "variant"), [(True, "send"), (False, "recv")])
def test_transfer_price_reads_highest_enqueue(tmp_path, is_send, variant):
    cuda_rows = [
        ("nccl_enqueue", "all_reduce", "call", 300, "measured"),
        ("nccl_enqueue", "broadcast", "call", 500, "measured"),
        ("sync", "item", "call", 9_000, "measured"),
    ]
    profile = HostProfile(*host_tables(tmp_path, [], cuda_rows=cuda_rows))

    assert price_transfer_ns(profile, is_send) == 500
    assert profile.unmeasured == {f"cuda nccl_enqueue {variant}"}
