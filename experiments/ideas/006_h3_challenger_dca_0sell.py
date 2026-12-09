"""Beat-QQQ Research Lab Idea 006: H3 Multi-Pillar + 0%-Sell Non-AI Challenger DCA Steering.

Pre-registered from `/grill-me` (2026-12-07):
  - Core 4 pillars (1x ETFs, 0% sell via `deep_dip_cap` +15pp): SMH 40% / MEM 20% / VGT 25% / IGV 15%
    (IGV stands in for CIBR prior to 2015 for a 21-year 2005-2026 evaluation; CIBR tested separately).
  - Strictly 0% sell on existing holdings; ONLY new monthly DCA is steered away from any core pillar
    triggering:
      1. RED Kill-Switch: 24m return vs QQQ <= -40% AND close < SMA200
      2. Persistent YELLOW: 12m return vs QQQ <= -25% AND close < SMA200 at both `t` and `t-6`
      3. Cyclical Blow-Off / Peak-Trap guard: close > +50% above SMA200
  - Redirected DCA flows to the non-AI Challenger in {PPA (Defense), GLD (Gold), IBB (Biotech)}
    that is above SMA200 with the strongest 12m-skip-1m momentum (fallback: QQQ if none > SMA200).
  - Honestly flagged `hindsight=True` (named themes chosen in 2026 -> descriptive `HYPOTHESIS`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from lab.engine import IdeaSpec, LabPanel

CORE_WEIGHTS: dict[str, float] = {
    "SMH": 0.40,
    "MEM": 0.20,
    "VGT": 0.25,
    "IGV": 0.15,
}
CHALLENGERS: tuple[str, ...] = ("PPA", "GLD", "IBB")

IDEA = IdeaSpec(
    id="006",
    slug="h3_challenger_dca_0sell",
    title="H3 1x Multi-Pillar + 0%-Sell Non-AI Challenger DCA Steering (PPA/GLD/IBB -> QQQ)",
    channel="thematic_1x",
    hypothesis=(
        "Keeping 4 core 1x AI/Tech pillars (SMH/MEM/VGT/IGV) with 0% selling while "
        "steering new monthly DCA away from RED, persistent-YELLOW, or parabolic peak-trap "
        "(>+50% above SMA200) pillars into the leading >SMA200 non-AI Challenger "
        "(PPA/GLD/IBB, fallback QQQ) preserves H3 upside while lowering AI-cycle drawdown "
        "and rescuing broken-pillar scenarios."
    ),
    tickers=("SMH", "MEM", "VGT", "IGV", "PPA", "GLD", "IBB", "QQQ"),
    hindsight=True,
    rebalance_mode="deep_dip_cap",
    deep_dip_dd=0.25,
    deep_dip_cap=0.15,
    cost_bps=15.0,
    invalidation=(
        "Compare directly vs plain H3 (`deep_dip_cap`) on matched 2005-2026, 2018-2026, "
        "DRAM -10%/yr drag, and broken-pillar (TAN/ARKK/KWEB) stress tests: fails value-add "
        "if it sacrifices too much upside without improving drawdown or broken-pillar resilience."
    ),
    trials_count=1,
    params={
        "core": CORE_WEIGHTS,
        "challengers": CHALLENGERS,
        "red_rel24m": -0.40,
        "yellow_rel12m": -0.25,
        "peak_trap_ext": 0.50,
    },
)


def _rel_ret(px, tk: str, bench: str, t: int, months: int) -> float:
    if t < months or tk not in px.columns or bench not in px.columns:
        return float("nan")
    p1, p0 = float(px[tk].iloc[t]), float(px[tk].iloc[t - months])
    b1, b0 = float(px[bench].iloc[t]), float(px[bench].iloc[t - months])
    if not (
        math.isfinite(p1)
        and math.isfinite(p0)
        and math.isfinite(b1)
        and math.isfinite(b0)
        and p0 > 0
        and b0 > 0
    ):
        return float("nan")
    return (p1 / p0 - 1.0) - (b1 / b0 - 1.0)


def _is_yellow(panel: LabPanel, tk: str, t: int) -> bool:
    if t < 12 or tk not in panel.sig_ext.columns:
        return False
    ext = float(panel.sig_ext[tk].iloc[t])
    rel12 = _rel_ret(panel.sig_px, tk, "QQQ", t, 12)
    return math.isfinite(ext) and math.isfinite(rel12) and (ext < 0.0) and (rel12 <= -0.25)


def _is_blocked(panel: LabPanel, tk: str, t: int) -> bool:
    if tk not in panel.sig_ext.columns:
        return False
    ext = float(panel.sig_ext[tk].iloc[t])
    if not math.isfinite(ext):
        return False
    # 1. Parabolic blow-off / peak-trap proxy (> +50% above SMA200)
    if ext > 0.50:
        return True
    # 2. RED Kill-Switch: 24m relative return vs QQQ <= -40% AND below SMA200
    rel24 = _rel_ret(panel.sig_px, tk, "QQQ", t, 24)
    if math.isfinite(rel24) and ext < 0.0 and rel24 <= -0.40:
        return True
    # 3. Persistent YELLOW: rel12m <= -25% & < SMA200 at both `t` and `t-6`
    return t >= 18 and _is_yellow(panel, tk, t) and _is_yellow(panel, tk, t - 6)


def _pick_challenger(panel: LabPanel, t: int) -> str:
    if t < 12:
        return "QQQ"
    px = panel.sig_px
    ext_df = panel.sig_ext
    best_tk: str | None = None
    best_mom = -float("inf")
    for c in CHALLENGERS:
        if c not in px.columns or c not in ext_df.columns:
            continue
        ext = float(ext_df[c].iloc[t])
        p1, p0 = float(px[c].iloc[t - 1]), float(px[c].iloc[t - 12])
        if not (math.isfinite(ext) and math.isfinite(p1) and math.isfinite(p0) and p0 > 0):
            continue
        if ext > 0.0:
            mom = p1 / p0 - 1.0
            if mom > best_mom:
                best_mom = mom
                best_tk = c
    return best_tk if best_tk is not None else "QQQ"


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Point-in-time target DCA weights for H3 + 0%-sell non-AI Challenger steering."""
    weights: dict[str, float] = {}
    redirect_w = 0.0
    for tk, w in CORE_WEIGHTS.items():
        if _is_blocked(panel, tk, t):
            redirect_w += w
        else:
            weights[tk] = w
    if redirect_w > 0.0:
        challenger = _pick_challenger(panel, t)
        weights[challenger] = weights.get(challenger, 0.0) + redirect_w
    return weights
