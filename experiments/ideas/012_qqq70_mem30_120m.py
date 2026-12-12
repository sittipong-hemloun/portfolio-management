"""Beat-QQQ Lab Idea 012: QQQ 70% core + memory 30% satellite, held ten years.

Pre-registered 2026-12-12 before any run of this file
(analysis/ten_year_dca/2026-12-12/PREREG.md and its addendum):
  - Core 70% QQQ, satellite 30% MEM (007's cost basis: 0.65% fee + 0.70%/yr swap spread).
    `cashflow` mode: each contribution tops up the underweight sleeve and nothing is sold, as
    the owner never sells. `hindsight=True` (memory is the owner's 2026 pick), capped at
    HYPOTHESIS. The 70/30 split is fixed in advance: no other splits are run in the lab.
  - trials_count=1. The `--extend-proxy` run (MU alone before 2003-12) adds its own row, 012X.
"""

from __future__ import annotations

from collections.abc import Mapping

from lab.engine import IdeaSpec, LabPanel, ProxyLeg

WEIGHTS: dict[str, float] = {"QQQ": 0.70, "MEM": 0.30}

IDEA = IdeaSpec(
    id="012",
    slug="qqq70_mem30_120m",
    title="QQQ 70 core + memory 30 satellite, held ten years",
    channel="thematic_1x",
    hypothesis=(
        "A 30% memory satellite on a QQQ core adds return over 10 years with a drawdown and "
        "trailing time the owner can hold, because memory's cycle is only partly correlated "
        "with QQQ."
    ),
    tickers=("QQQ", "MEM"),
    hindsight=True,
    rebalance_mode="cashflow",
    band_pp=0.0,
    cost_bps=15.0,
    horizons=(36, 60, 84, 120),
    invalidation=(
        "Descriptive (hindsight). Unsupported if at 120m the 20:80 E1 <= 0 or E2 <= 0, or if "
        "the --extend-proxy cohorts starting before 2005-03-01 show E1 <= 0 or E2 <= 0 at 60m."
    ),
    trials_count=1,
    params={"weights": WEIGHTS},
    mem_extra_drag=0.007,
    proxy_legs=(ProxyLeg("MEM", "YF:MU", fee_annual=0.0135, splice="2003-12-01"),),
    oos_before="2005-03-01",
)


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Fixed weights (no signal is read)."""
    return dict(WEIGHTS)
