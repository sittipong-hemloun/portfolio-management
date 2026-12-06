"""Beat-QQQ Research Lab Idea 002: Asymmetric Dislocation Deployment & Convexity on QQQ.

Tests Concept B (Asymmetric Sizing / Dislocation Deployment / Convexity) cleanly with
ZERO hindsight (`hindsight=False`) over the full 1999-2026 QQQ history (including Dot-Com
-80%, GFC, COVID, and 2022):
  - High-vol bear defense (QQQ < SMA200 & 63d vol >= 30%): 0.5x QQQ + 50% CASH (FRED DFF)
  - Post-dislocation recovery convexity (DD <= -15% or recent credit spike BAA10Y >= 3.0%,
    reclaiming SMA50 with vol < 35%): 1.6x QQQ (40% QQQ + 60% 2x synthetic QLD)
  - Calm uptrend expansion (QQQ > SMA200 & 63d vol < 20%): 1.3x QQQ (70% QQQ + 30% QLD_SYN)
  - Normal / choppy regime: 1.0x QQQ
"""

from __future__ import annotations

import math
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
    id="002",
    slug="asymmetric_dislocation_qqq",
    title="Asymmetric Dislocation Deployment & Vol-Gated Convexity on QQQ (0.5x..1.6x)",
    channel="leverage",
    hypothesis=(
        "1x market timing fails because exposure is capped at 1.0x. Sizing asymmetrically "
        "(1.6x QQQ on post-dislocation rebounds reclaiming SMA50, 1.3x in calm uptrends, "
        "1.0x normal, and 0.5x + CASH only in high-vol downtrends below SMA200) captures "
        "convex upside while containing Dot-Com/GFC leverage wipeout."
    ),
    tickers=("QQQ", "QLD_SYN"),
    signal_tickers=("FRED:BAA10Y",),
    synthetic_legs=(QLD_SYN,),
    hindsight=False,
    rebalance_mode="dynamic",
    band_pp=0.0,
    cost_bps=15.0,
    invalidation=(
        "FAIL if 60m/84m E1 <= 0 or E2 <= 0, TWR Max DD worse than -85%, or fails "
        "Abandonment (ab_beat_qqq <= 50%) / THB check."
    ),
    trials_count=1,
    params={
        "bear_vol_floor": 0.30,
        "calm_vol_cap": 0.20,
        "rebound_vol_cap": 0.35,
        "dislocation_dd": -0.15,
        "credit_stress_baa": 3.0,
        "sizes": {"defense": 0.5, "normal": 1.0, "calm": 1.3, "rebound": 1.6},
    },
)


def _qqq_vol63_and_sma50_ok(panel: LabPanel, t: int) -> tuple[float, bool]:
    cutoff = panel.sig_dates[t]
    s = panel.daily_closes["QQQ"].loc[:cutoff].dropna()
    if len(s) < 64:
        return float("nan"), False
    vol63 = float(s.pct_change().tail(63).std(ddof=1) * math.sqrt(252.0))
    sma50 = float(s.tail(50).mean())
    sma50_ok = float(s.iloc[-1]) > sma50
    return vol63, sma50_ok


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Point-in-time asymmetric exposure on QQQ + 2x synthetic QLD_SYN."""
    vol63, sma50_ok = _qqq_vol63_and_sma50_ok(panel, t)
    ext = float(panel.sig_ext["QQQ"].iloc[t])
    dd = float(panel.sig_dd["QQQ"].iloc[t])
    if not (math.isfinite(vol63) and math.isfinite(ext) and math.isfinite(dd)):
        return {"QQQ": 1.0}

    sma200_ok = ext > 0.0
    credit_dislocated = False
    if "FRED:BAA10Y" in panel.sig_px.columns:
        lo = max(0, t - 6)
        baa_win = panel.sig_px["FRED:BAA10Y"].iloc[lo : t + 1].dropna()
        if not baa_win.empty and float(baa_win.max()) >= 3.0:
            credit_dislocated = True

    # 1. Falling-knife / high-vol bear defense: cut to 0.5x QQQ + 50% CASH (FRED DFF)
    if (not sma200_ok) and vol63 >= 0.30:
        return {"QQQ": 0.50}

    # 2. Post-dislocation recovery convexity: bet 1.6x once reclaiming SMA50 with contained vol
    if (dd <= -0.15 or credit_dislocated) and sma50_ok and vol63 < 0.35:
        return {"QQQ": 0.40, "QLD_SYN": 0.60}

    # 3. Calm uptrend expansion: modest 1.3x tilt when low volatility minimizes variance drag
    if sma200_ok and vol63 < 0.20:
        return {"QQQ": 0.70, "QLD_SYN": 0.30}

    # 4. Normal / choppy regime: pure 1.0x QQQ
    return {"QQQ": 1.0}
