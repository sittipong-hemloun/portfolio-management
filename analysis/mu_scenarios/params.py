"""Fixed inputs for the MU 12-month scenario study. Set BEFORE any result was seen.

Everything the three engines share lives here so no engine can quietly tune it.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

TICKER = "MU"
T0 = "2026-11-13"  # last completed session before the study (Mon 2026-11-16 pre-market)
HORIZON_DAYS = 252  # 12 months x 21 trading days
MONTH_DAYS = 21
N_MONTHS = 12

# Scenario buckets on the price 12 months after T0, fixed in advance.
BEAR_MAX_RET = -0.25  # terminal price <= 0.75 x S0
BULL_MIN_RET = 0.50  # terminal price >= 1.50 x S0 (about the prior 52-week high)

# 1-year Treasury (FRED DGS1, 2026-11-12).
RF = 0.0465
# Expected excess return over rf used to turn the market-implied (risk-neutral)
# distribution into a real-world one: Blume-adjusted beta (0.67 x 2.40 + 0.33) x 5% ERP.
BETA_ADJ = 0.67 * 2.398 + 0.33
ERP = 0.05

SCENARIOS = ("bull", "base", "bear")
