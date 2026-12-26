# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path


def cache_dir() -> Path:
    """UltraSim's one cache root, outside the source tree: `ULTRASIM_CACHE_DIR`, else
    `~/.cache/ultrasim`. The kernel cache is `kernels/`, fetched models `models/` and traces
    `traces/` under it.
    """
    chosen = os.environ.get("ULTRASIM_CACHE_DIR") or "~/.cache/ultrasim"
    return Path(chosen).expanduser().resolve()


def data_dir() -> Path:
    """The package's data (`calibrations/`, `collective_tables/`, `models/`,
    `machine_profiles/`, `plena/`): `ultrasim/data` in an installed wheel, else the checkout's
    `data/`.
    """
    installed = Path(__file__).with_name("data")
    return installed if installed.is_dir() else Path(__file__).parents[1] / "data"
