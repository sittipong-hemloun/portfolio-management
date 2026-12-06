"""Beat-QQQ Research Lab Idea 001: Business-Cycle & Supply-Bottleneck Sector Inflection.

Tests Concept A (Deep Fundamental / Real-Economy Business Cycle & Supply Bottlenecks)
with ZERO hindsight ticker selection (`hindsight=False`): uses all 9 original Select
Sector SPDR ETFs launched Dec 1998 (before QQQ) plus strictly publication-lagged FRED
real-economy indicators (Core CapEx New Orders, Inventory/Sales Ratio, Capacity
Utilization, and Moody's Baa-10Y credit spread).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from lab.engine import IdeaSpec, LabPanel

CYCLICALS: tuple[str, ...] = ("XLK", "XLI", "XLE", "XLB", "XLY", "XLF")
DEFENSIVES: tuple[str, ...] = ("XLV", "XLP", "XLU")
ALL_SECTORS: tuple[str, ...] = (*CYCLICALS, *DEFENSIVES)

IDEA = IdeaSpec(
    id="001",
    slug="cycle_bottleneck_sectors",
    title="Business-Cycle & Supply-Bottleneck Sector Inflection (9 SPDRs + Lagged FRED)",
    channel="thematic_1x",
    hypothesis=(
        "Real-economy CapEx expansion + supply tightness (NEWORDER YoY > 0 and falling "
        "ISRATIO or rising TCU with calm credit BAA10Y < 3.0%) favors top-momentum "
        "cyclical/CapEx sectors; inventory glut / CapEx contraction or credit stress "
        "favors 50% QQQ + 50% defensive sectors (XLV/XLP/XLU). Tested on all 9 original "
        "1998 SPDRs + QQQ with zero hindsight."
    ),
    tickers=("QQQ", *ALL_SECTORS),
    signal_tickers=(
        "FRED:NEWORDER",
        "FRED:ISRATIO",
        "FRED:TCU",
        "FRED:BAA10Y",
    ),
    hindsight=False,
    rebalance_mode="dynamic",
    band_pp=0.05,
    cost_bps=15.0,
    invalidation=(
        "FAIL if 60m E1 <= 0 or E2 <= 0 vs QQQ (20:80 USD), or fails abandonment / THB check."
    ),
    trials_count=1,
    params={
        "baa_stress": 3.0,
        "cyclical_top_n": 3,
        "neutral_top_n": 2,
        "fred_lags_bdays": {"NEWORDER": 45, "ISRATIO": 55, "TCU": 40, "BAA10Y": 2},
    },
)


def _mom(px, ticker: str, t: int, lookback: int, skip: int = 1) -> float:
    if t < lookback or ticker not in px.columns:
        return float("nan")
    p_end = float(px[ticker].iloc[t - skip])
    p_start = float(px[ticker].iloc[t - lookback])
    if not (math.isfinite(p_end) and math.isfinite(p_start) and p_start > 0):
        return float("nan")
    return p_end / p_start - 1.0


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Point-in-time sector allocation driven by strictly lagged FRED cycle indicators."""
    px = panel.sig_px
    if t < 12:
        return {"QQQ": 1.0}

    no_now = float(px["FRED:NEWORDER"].iloc[t]) if "FRED:NEWORDER" in px.columns else float("nan")
    no_12 = (
        float(px["FRED:NEWORDER"].iloc[t - 12]) if "FRED:NEWORDER" in px.columns else float("nan")
    )
    isr_now = float(px["FRED:ISRATIO"].iloc[t]) if "FRED:ISRATIO" in px.columns else float("nan")
    isr_6 = float(px["FRED:ISRATIO"].iloc[t - 6]) if "FRED:ISRATIO" in px.columns else float("nan")
    tcu_now = float(px["FRED:TCU"].iloc[t]) if "FRED:TCU" in px.columns else float("nan")
    tcu_6 = float(px["FRED:TCU"].iloc[t - 6]) if "FRED:TCU" in px.columns else float("nan")
    baa_now = float(px["FRED:BAA10Y"].iloc[t]) if "FRED:BAA10Y" in px.columns else float("nan")

    if not all(math.isfinite(v) for v in (no_now, no_12, isr_now, isr_6, tcu_now, tcu_6, baa_now)):
        return {"QQQ": 1.0}

    neworder_yoy = no_now / no_12 - 1.0 if no_12 > 0 else 0.0
    isratio_6m = isr_now - isr_6
    tcu_6m = tcu_now - tcu_6

    # Regime 1: Credit stress or inventory glut + CapEx contraction -> 50% QQQ + 50% Defensives
    if baa_now >= 3.0 or (neworder_yoy <= 0.0 and isratio_6m > 0.0):
        w = {"QQQ": 0.50}
        for d in DEFENSIVES:
            w[d] = 0.50 / len(DEFENSIVES)
        return w

    # Regime 2: Bottleneck / CapEx expansion -> top 3 cyclical/CapEx sectors (6m-1m momentum)
    if neworder_yoy > 0.0 and (isratio_6m <= 0.0 or tcu_6m > 0.0):
        scored = [(c, _mom(px, c, t, lookback=6, skip=1)) for c in CYCLICALS]
        valid = sorted(
            [(c, m) for c, m in scored if math.isfinite(m)], key=lambda x: x[1], reverse=True
        )
        top = [c for c, _ in valid[:3]]
        if top:
            return {c: 1.0 / len(top) for c in top}

    # Regime 3: Neutral / mixed -> 50% QQQ + 50% top 2 sectors across all 9 SPDRs (12m-1m mom)
    scored_all = [(s, _mom(px, s, t, lookback=12, skip=1)) for s in ALL_SECTORS]
    valid_all = sorted(
        [(s, m) for s, m in scored_all if math.isfinite(m)], key=lambda x: x[1], reverse=True
    )
    top_all = [s for s, _ in valid_all[:2]]
    if not top_all:
        return {"QQQ": 1.0}
    w = {"QQQ": 0.50}
    for s in top_all:
        w[s] = w.get(s, 0.0) + 0.50 / len(top_all)
    return w
