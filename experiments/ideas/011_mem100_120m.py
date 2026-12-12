"""Beat-QQQ Lab Idea 011: Memory 100% held for ten years (MEM proxy, DRAM cost basis).

Pre-registered 2026-12-12 before any run of this file
(analysis/ten_year_dca/2026-12-12/PREREG.md):
  - Same asset and cost basis as 007 (H1): the MU + SK hynix + Samsung basket, net of DRAM's
    0.65% fee plus a 0.70%/yr swap spread. The only change is the horizon set, which adds
    120 months: the owner now plans a 10-year DCA. `hindsight=True` (memory is the owner's
    2026 pick, already backed by 2016-2026 results), so the verdict is capped at HYPOTHESIS.
  - trials_count=1: 120m is a new look at a known bet, so it counts. The `--extend-proxy` run
    (MU alone before 2003-12, survivor) adds its own row as 011X.
"""

from __future__ import annotations

from collections.abc import Mapping

from lab.engine import IdeaSpec, LabPanel, ProxyLeg

WEIGHTS: dict[str, float] = {"MEM": 1.0}

IDEA = IdeaSpec(
    id="011",
    slug="mem100_120m",
    title="Memory 100% held ten years (MEM proxy, DRAM cost basis)",
    channel="thematic_1x",
    hypothesis=(
        "A 100% memory basket (MU, SK hynix, Samsung) through a DRAM-like wrapper beats QQQ "
        "over a 10-year lump+DCA plan because AI/HBM demand compounds memory earnings faster "
        "than the Nasdaq-100."
    ),
    tickers=("MEM",),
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
    params={"source": "007 with a 120m horizon", "weights": WEIGHTS},
    mem_extra_drag=0.007,
    proxy_legs=(ProxyLeg("MEM", "YF:MU", fee_annual=0.0135, splice="2003-12-01"),),
    oos_before="2005-03-01",
)


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Fixed weights (no signal is read)."""
    return dict(WEIGHTS)
