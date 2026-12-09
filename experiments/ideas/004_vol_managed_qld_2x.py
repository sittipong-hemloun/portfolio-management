"""Beat-QQQ Research Lab Idea 004: High-Upside Trend & Vol-Managed QLD (0.5x..2.0x QQQ).

Pre-registered follow-up to Idea 002 for high-upside + high-probability goals with ZERO
hindsight (`hindsight=False`):
  - Calm uptrend (QQQ > SMA200 & 63d vol < 22%): 2.0x QQQ (100% QLD_SYN)
  - Normal uptrend (QQQ > SMA200 & 22% <= vol < 30%) or post-dislocation rebound
    (DD <= -15%, QQQ > SMA50, vol < 30%): 1.5x QQQ (50% QQQ + 50% QLD_SYN)
  - High-vol uptrend (QQQ > SMA200 & vol >= 30%): 1.0x QQQ
  - Bear trend (QQQ < SMA200): 0.5x QQQ + 50% CASH (FRED DFF)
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
    id="004",
    slug="vol_managed_qld_2x",
    title="High-Upside Trend & Vol-Managed QLD (0.5x..2.0x QQQ)",
    channel="leverage",
    hypothesis=(
        "Scaling QQQ leverage up to 2.0x (100% QLD) strictly during low-volatility "
        "uptrends (QQQ > SMA200, 63d vol < 22% where 2x variance drag is < 4.8%/yr) and "
        "1.5x in normal uptrends / post-dislocation rebounds, while cutting to 0.5x + "
        "CASH below SMA200, delivers substantially higher upside than Idea 002 while "
        "preserving high beat rate and surviving Dot-Com / GFC / 2022 crashes."
    ),
    tickers=("QQQ", "QLD_SYN"),
    synthetic_legs=(QLD_SYN,),
    hindsight=False,
    rebalance_mode="dynamic",
    band_pp=0.0,
    cost_bps=15.0,
    invalidation=(
        "FAIL if 60m/84m E1 <= 0 or E2 <= 0, TWR Max DD worse than -75%, or fails "
        "Abandonment (ab_beat_qqq <= 50%) / THB / real-QLD validation."
    ),
    trials_count=1,
    params={
        "calm_vol_cap": 0.22,
        "mid_vol_cap": 0.30,
        "rebound_dd": -0.15,
        "sizes": {"bear": 0.5, "high_vol_bull": 1.0, "mid_bull_or_rebound": 1.5, "calm_bull": 2.0},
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
    """Point-in-time high-upside trend + volatility-managed QQQ/QLD exposure."""
    vol63, sma50_ok = _qqq_vol63_and_sma50_ok(panel, t)
    ext = float(panel.sig_ext["QQQ"].iloc[t])
    dd = float(panel.sig_dd["QQQ"].iloc[t])
    if not (math.isfinite(vol63) and math.isfinite(ext) and math.isfinite(dd)):
        return {"QQQ": 1.0}

    sma200_ok = ext > 0.0

    # 1. Above SMA200 (uptrend): scale exposure inversely with realized vol
    if sma200_ok:
        if vol63 < 0.22:
            return {"QLD_SYN": 1.0}  # 2.0x QQQ
        if vol63 < 0.30:
            return {"QQQ": 0.50, "QLD_SYN": 0.50}  # 1.5x QQQ
        return {"QQQ": 1.0}  # 1.0x QQQ during volatile bull swings

    # 2. Below SMA200: allow 1.5x ONLY on confirmed post-dislocation rebound with contained vol
    if dd <= -0.15 and sma50_ok and vol63 < 0.30:
        return {"QQQ": 0.50, "QLD_SYN": 0.50}

    # 3. Bear defense: 0.5x QQQ + 50% CASH (FRED DFF)
    return {"QQQ": 0.50}
