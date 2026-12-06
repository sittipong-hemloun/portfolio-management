"""Beat-QQQ Research Lab Idea 003: Business-Cycle Inflection + Asymmetric QQQ Convexity Hybrid.

Tests the combination of Concept A (strictly lagged FRED CapEx/capacity + credit-cycle
inflection) and Concept B (asymmetric vol-gated convexity on QQQ / 2x synthetic QLD_SYN)
over the full 1999-2026 history with ZERO hindsight (`hindsight=False`).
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
    id="003",
    slug="cycle_convexity_hybrid",
    title="Macro CapEx/Credit Inflection + Asymmetric QQQ Convexity Hybrid (0.4x..1.6x)",
    channel="regime_sizing",
    hypothesis=(
        "Pairing lagged real-economy CapEx/capacity + credit-spread inflection with "
        "asymmetric vol-gated QQQ convexity (1.5x in macro expansion uptrends, 1.6x on "
        "credit-easing dislocation rebounds, and defensive 40% QQQ + 30% XLV/XLP/XLU + "
        "30% CASH when both macro cycle and QQQ trend deteriorate) improves 3-7Y odds vs QQQ."
    ),
    tickers=("QQQ", "QLD_SYN", "XLV", "XLP", "XLU"),
    signal_tickers=(
        "FRED:NEWORDER",
        "FRED:TCU",
        "FRED:BAA10Y",
    ),
    synthetic_legs=(QLD_SYN,),
    hindsight=False,
    rebalance_mode="dynamic",
    band_pp=0.0,
    cost_bps=15.0,
    invalidation=(
        "FAIL if 60m/84m E1 <= 0 or E2 <= 0, fails Abandonment/THB, or fails to add "
        "meaningful risk-adjusted edge over standalone Idea 002."
    ),
    trials_count=1,
    params={
        "baa_calm": 2.5,
        "baa_stress": 3.0,
        "baa_easing_drop": 0.50,
        "exp_vol_cap": 0.25,
        "rebound_vol_cap": 0.35,
        "dislocation_dd": -0.15,
    },
)


def _qqq_vol63_and_sma50_ok(panel: LabPanel, t: int) -> tuple[float, bool]:
    cutoff = panel.sig_dates[t]
    s = panel.daily_closes["QQQ"].loc[:cutoff].dropna()
    if len(s) < 64:
        return float("nan"), False
    vol63 = float(s.pct_change().tail(63).std(ddof=1) * math.sqrt(252.0))
    sma50_ok = float(s.iloc[-1]) > float(s.tail(50).mean())
    return vol63, sma50_ok


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Point-in-time hybrid sizing combining lagged FRED macro cycle and QQQ convexity."""
    px = panel.sig_px
    vol63, sma50_ok = _qqq_vol63_and_sma50_ok(panel, t)
    ext = float(panel.sig_ext["QQQ"].iloc[t])
    dd = float(panel.sig_dd["QQQ"].iloc[t])
    if t < 12 or not (math.isfinite(vol63) and math.isfinite(ext) and math.isfinite(dd)):
        return {"QQQ": 1.0}

    no_now = float(px["FRED:NEWORDER"].iloc[t]) if "FRED:NEWORDER" in px.columns else float("nan")
    no_12 = (
        float(px["FRED:NEWORDER"].iloc[t - 12]) if "FRED:NEWORDER" in px.columns else float("nan")
    )
    tcu_now = float(px["FRED:TCU"].iloc[t]) if "FRED:TCU" in px.columns else float("nan")
    tcu_6 = float(px["FRED:TCU"].iloc[t - 6]) if "FRED:TCU" in px.columns else float("nan")
    baa_now = float(px["FRED:BAA10Y"].iloc[t]) if "FRED:BAA10Y" in px.columns else float("nan")
    baa_win = (
        px["FRED:BAA10Y"].iloc[max(0, t - 6) : t + 1].dropna()
        if "FRED:BAA10Y" in px.columns
        else None
    )

    if (
        baa_win is None
        or baa_win.empty
        or not all(math.isfinite(v) for v in (no_now, no_12, tcu_now, tcu_6, baa_now))
    ):
        return {"QQQ": 1.0}

    baa_peak_6m = float(baa_win.max())
    capex_ok = (no_12 > 0 and (no_now / no_12 - 1.0) > 0.0) or ((tcu_now - tcu_6) > 0.0)
    credit_easing = baa_now <= baa_peak_6m - 0.50
    credit_ok = (baa_now < 2.5) or credit_easing
    cycle_score = int(capex_ok) + int(credit_ok)
    sma200_ok = ext > 0.0

    # 1. Cycle deterioration + bear trend -> defensive rotation (40% QQQ + 30% Defensives + 30% CASH)
    if cycle_score == 0 and (not sma200_ok):
        return {"QQQ": 0.40, "XLV": 0.10, "XLP": 0.10, "XLU": 0.10}

    # 2. Credit/price dislocation recovery inflection -> 1.6x QQQ convexity
    if (dd <= -0.15) and (credit_easing or baa_peak_6m >= 3.0) and sma50_ok and vol63 < 0.35:
        return {"QQQ": 0.40, "QLD_SYN": 0.60}

    # 3. Healthy macro CapEx + credit cycle + calm uptrend -> 1.5x QQQ
    if cycle_score == 2 and sma200_ok and vol63 < 0.25:
        return {"QQQ": 0.50, "QLD_SYN": 0.50}

    # 4. Neutral / mixed regime -> 1.0x QQQ
    return {"QQQ": 1.0}
