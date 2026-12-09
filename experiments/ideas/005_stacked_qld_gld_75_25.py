"""Beat-QQQ Research Lab Idea 005: Low-Turnover Return Stacking (75% QLD + 25% GLD).

Tests the `return_stacking` channel for high-upside + high-probability goals with ZERO
hindsight (`hindsight=False`) and ZERO monthly market timing:
  - 75% QLD_SYN (= 1.50x QQQ) + 25% GLD (= 0.25x Gold) = 1.75x total capital efficiency
  - Rebalanced only when sleeve drift exceeds +-5pp (new DCA cashflow rebalances first)
  - Note on span: GLD launched Nov 2004 (misses 2000-2002 Dot-Com); Dot-Com stress via
    GC=F gold futures must always be checked alongside this standard GLD run.
"""

from __future__ import annotations

from collections.abc import Mapping

from lab.engine import IdeaSpec, LabPanel, SyntheticLeg

QLD_SYN = SyntheticLeg(
    name="QLD_SYN",
    underlying="QQQ",
    leverage=2.0,
    fee_annual=0.0095,
    extra_spread=0.005,
)

IDEA = IdeaSpec(
    id="005",
    slug="stacked_qld_gld_75_25",
    title="Low-Turnover Return Stacking: 75% QLD (1.5x QQQ) + 25% GLD (5% Band)",
    channel="return_stacking",
    hypothesis=(
        "Stacking 1.50x QQQ (75% QLD) with 0.25x Gold (25% GLD) on a +-5pp drift band "
        "captures large growth upside with minimal turnover (~0.15x/yr, no timing "
        "whipsaw) while gold cushions equity crashes, inflation shocks, and USD/THB "
        "depreciation."
    ),
    tickers=("QLD_SYN", "GLD"),
    synthetic_legs=(QLD_SYN,),
    hindsight=False,
    rebalance_mode="dynamic",
    band_pp=0.05,
    cost_bps=15.0,
    invalidation=(
        "FAIL if 60m/84m E1 <= 0 or E2 <= 0, Abandonment beats QQQ <= 50%, or fails "
        "real-QLD / Dot-Com GC=F crash stress test."
    ),
    trials_count=1,
    params={"weights": {"QLD_SYN": 0.75, "GLD": 0.25}, "band_pp": 0.05},
)


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Static return-stacked weights (rebalanced only when drift exceeds +-5pp)."""
    _ = panel, t
    return {"QLD_SYN": 0.75, "GLD": 0.25}
