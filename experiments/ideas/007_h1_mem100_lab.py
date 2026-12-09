"""Beat-QQQ Lab Idea 007: H1 Memory 100% (MEM proxy, DRAM cost basis).

Pre-registered 2026-12-07 BEFORE any run of this file (owner chose H1-H4 as "the 4 paths"):
  - Same definition as RESEARCH_2026-12-06 section 1.2 `H001` (beat-qqq-test ETF stage),
    re-scored on the canonical lab yardstick. `hindsight=True`: names chosen with 2026
    knowledge, so the verdict is capped at HYPOTHESIS. trials_count=0 because `H001` is already
    counted in the ledger; the `--extend-proxy` run adds its own trial (row `007X`).
  - MEM cost basis = section 1.2: basket net of DRAM's 0.65% fee PLUS 0.70%/yr swap spread
    (`mem_extra_drag=0.007`). `--mem-drag 0` gives the lab's fee-only basis as a sensitivity.
  - Out-of-sample proxy test (`make idea-run ID=007 ARGS="--extend-proxy"`), never tuned:
      SMH <- KF49 Chips (VW daily) - 0.35%/yr, spliced into SMH at its first close (2000-06)
      IGV <- KF49 Softw - 0.40%/yr, spliced at IGV's first close (2001-07)
      VGT <- equal daily mix of KF49 Chips+Hardw+Softw - 0.10%/yr, spliced at VGT's first close
      MEM <- MU alone (USD) - (0.65% + 0.70%)/yr, spliced into the 3-maker basket at 2003-12-01
      QQQ <- ^NDX price + 1% yield - 0.20% fee before 1999-03-10 (beat_qqq_test proxy)
    Criterion: pooled 60m 20:80 cohorts starting before 2005-03-01 (the first start of the
    section 1.2 sample) must show E1 > 0 AND E2 > 0. Era rows are descriptive only.
    Caveats: KF industries are not investable; MU is a survivor (Elpida, Qimonda went bust);
    the VGT proxy is crude.
"""

from __future__ import annotations

from collections.abc import Mapping

from lab.engine import IdeaSpec, LabPanel, ProxyLeg

WEIGHTS: dict[str, float] = {"MEM": 1.0}

IDEA = IdeaSpec(
    id="007",
    slug="h1_mem100_lab",
    title="H1 Memory 100% (MEM proxy, DRAM cost basis)",
    channel="thematic_1x",
    hypothesis=(
        "A 100% bet on the memory oligopoly (MU, SK hynix, Samsung) through a DRAM-like wrapper beats QQQ over 3-7 years on a 20:80 lump+DCA plan, because AI/HBM demand compounds memory earnings faster than the Nasdaq-100."
    ),
    tickers=("MEM",),
    hindsight=True,
    rebalance_mode="cashflow",
    band_pp=0.0,
    deep_dip_dd=0.25,
    deep_dip_cap=0.15,
    cost_bps=15.0,
    invalidation=(
        "Descriptive (hindsight). Out-of-sample proxy test: pooled 60m 20:80 cohorts starting "
        "before 2005-03-01 must show E1 > 0 and E2 > 0, else the in-sample edge is not "
        "supported outside 2005-2026."
    ),
    trials_count=0,
    params={"source": "H001", "weights": WEIGHTS},
    mem_extra_drag=0.007,
    proxy_legs=(ProxyLeg("MEM", "YF:MU", fee_annual=0.0135, splice="2003-12-01"),),
    oos_before="2005-03-01",
)


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Fixed strategic weights (no signal is read)."""
    return dict(WEIGHTS)
