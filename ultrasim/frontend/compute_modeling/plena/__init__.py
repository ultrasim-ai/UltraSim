# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`PlenaPricer`, a pricer of `ultrasim.trace` that gives an operation PLENA's time by PLENA's
performance model (`perf_model`), copied from PLENA; it reads its settings and instruction latencies
from `data/plena/`."""

from .pricer import PlenaPricer

__all__ = ["PlenaPricer"]
