"""Grill 2026-12-09: how often did each 1x structure reach the owner's goal, and at what pain?

DESCRIPTIVE, hindsight-picked names. Owner's cash flows: 80,042 THB now + 7,500 THB a month for
84 months (710,042 THB in); goal 1,887,471 THB (~25%/yr). Every monthly start on each table's
shared history; 15 bp/side; next-day execution (growth_replay.simulate_window, unchanged).
Reads the collect price cache written 2026-12-06 (closes to 2026-12-04) and FRED DEXTHUS.

    .venv/bin/python analysis/grill_2026-12-09/goal_odds.py
Writes goal_odds_common.csv and goal_odds_single.csv next to this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "config")]

import growth_replay as gr  # noqa: E402
from etf_universe import RUN_CONFIG  # noqa: E402

CACHE = ROOT / "data" / ".cache" / "ohlcv_max_ac5aef9f7583ee3d.parquet"
HERE = Path(__file__).parent
P0, MONTHLY, H = 80_042.0, 7_500.0, 84
TOTAL = P0 + MONTHLY * H
GOAL_THB = 1_887_471.0  # the owner's stated target: 25%/yr with contributions at month END
GOAL = GOAL_THB / TOTAL
# simulate_window invests each monthly amount at the START of its month (one extra month in the
# market), so "25%/yr" on the simulator's own schedule is 1,915,734 THB (review 2026-12-09)
GOAL_STRICT = 1_915_734.0 / TOTAL
DD_LIMIT = -0.60
TRAIL_LIMIT = 60

COMMON = {
    "QQQ (yardstick)": ({"QQQ": 1.0}, "drift"),
    "SMH 100": ({"SMH": 1.0}, "drift"),
    "SOXX 100": ({"SOXX": 1.0}, "drift"),
    "MEM 100 (= DRAM plan)": ({"MEM": 1.0}, "drift"),
    "SMH60/MEM40": ({"SMH": 0.6, "MEM": 0.4}, "deep_dip_cap"),
    "SMH50/MEM50": ({"SMH": 0.5, "MEM": 0.5}, "deep_dip_cap"),
    "SMH50/MEM25/VGT25": ({"SMH": 0.5, "MEM": 0.25, "VGT": 0.25}, "deep_dip_cap"),
    "H2 SMH35/MEM30/VGT20/IGV15": ({"SMH": 0.35, "MEM": 0.30, "VGT": 0.20, "IGV": 0.15}, "deep_dip_cap"),
    "H3 SMH40/MEM20/VGT25/IGV15": ({"SMH": 0.40, "MEM": 0.20, "VGT": 0.25, "IGV": 0.15}, "deep_dip_cap"),
    "SMH40/MEM20/VGT20/PPA20": ({"SMH": 0.4, "MEM": 0.2, "VGT": 0.2, "PPA": 0.2}, "deep_dip_cap"),
    "VGT 100": ({"VGT": 1.0}, "drift"),
    "IGV 100": ({"IGV": 1.0}, "drift"),
    "IBB 100": ({"IBB": 1.0}, "drift"),
    "PPA 100": ({"PPA": 1.0}, "drift"),
}
SINGLE = ["SMH", "SOXX", "MEM", "XSD", "VGT", "IGV", "FDN", "IBB", "XBI", "IHI", "ITA", "PPA",
          "NLR", "GRID", "TAN", "COPX", "URA", "GDXJ", "CIBR", "SKYY", "BOTZ", "QTUM", "PAVE"]


def closes() -> dict[str, pd.Series]:
    raw = pd.read_parquet(CACHE)
    raw.columns = pd.MultiIndex.from_tuples([tuple(c.split("\x1f")) for c in raw.columns])
    out = {t: raw[t]["Close"].dropna() for t in raw.columns.get_level_values(0).unique()}
    bc = RUN_CONFIG["leverage_test"]["basket"]
    fee = float(RUN_CONFIG["leverage_test"]["pairs"]["BASKET"]["fee_core"])
    out["MEM"] = gr.build_memory_proxy(out, bc, fee)
    return out


def _longest_run(a: np.ndarray) -> int:
    best = cur = 0
    for v in a:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def score(sub: gr.MonthPanel, ports: dict, fx: pd.Series | None) -> pd.DataFrame:
    n = len(sub.exec_px) - H
    kw = dict(horizon=H, initial_share=P0 / TOTAL, cost_bps=15.0, flex_extra_months=0, fx_rate=fx)
    q = [gr.simulate_window(sub, i, {"QQQ": 1.0}, mode="drift", **kw) for i in range(n)]
    qm = np.array([o.mult_end for o in q])
    qp = np.array([o.wealth_path for o in q])
    rows = []
    for name, (w, mode) in ports.items():
        outs = [gr.simulate_window(sub, i, w, mode=mode, deep_dip_dd=0.25, deep_dip_cap=0.15, **kw)
                for i in range(n)]
        m = np.array([o.mult_end for o in outs])
        dd = np.array([o.twr_dd for o in outs])
        p = np.array([o.wealth_path for o in outs])
        trail = np.array([_longest_run(p[k, 12:] < qp[k, 12:]) for k in range(n)])
        rows.append({
            "structure": name, "mode": mode, "n_starts": n,
            "first_start": str(sub.exec_px.index[0].date()),
            "last_start": str(sub.exec_px.index[n - 1].date()),
            "p_goal": float(np.mean(m >= GOAL)),
            "p_goal_strict_25pct": float(np.mean(m >= GOAL_STRICT)),
            "median_thb_m": float(np.median(m)) * TOTAL / 1e6,
            "p10_thb_m": float(np.quantile(m, 0.10)) * TOTAL / 1e6,
            "p90_thb_m": float(np.quantile(m, 0.90)) * TOTAL / 1e6,
            "p_below_contrib": float(np.mean(m < 1.0)),
            "worst_twr_dd": float(dd.min()), "median_twr_dd": float(np.median(dd)),
            "p_dd_past_60": float(np.mean(dd <= DD_LIMIT)),
            "p_trail_qqq_gt_60m": float(np.mean(trail > TRAIL_LIMIT)),
            "p_beat_qqq_84m": float(np.mean(m > qm)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    panel = gr.align_month_ends(closes(), benchmark="SPY")
    fx, fx_label = gr._load_fx_rate("DEXTHUS", None)
    tks = sorted({"SPY", "QQQ", *(t for w, _ in COMMON.values() for t in w)})
    sub = gr._valid_panel_slice(panel, tks)
    parts = [score(sub, COMMON, None).assign(currency="USD")]
    if fx is not None:
        parts.append(score(sub, COMMON, fx).assign(currency=fx_label))
    common = pd.concat(parts, ignore_index=True)
    common.to_csv(HERE / "goal_odds_common.csv", index=False)

    singles = []
    for t in SINGLE:
        if t not in panel.exec_px.columns:
            continue
        s = gr._valid_panel_slice(panel, sorted({"SPY", "QQQ", t}))
        if len(s.exec_px) - H < 24:
            continue
        singles.append(score(s, {f"{t} 100": ({t: 1.0}, "drift")}, None).assign(currency="USD"))
        if fx is not None:
            singles.append(score(s, {f"{t} 100": ({t: 1.0}, "drift")}, fx).assign(currency=fx_label))
    single = pd.concat(singles, ignore_index=True).sort_values("p_goal", ascending=False)
    single.to_csv(HERE / "goal_odds_single.csv", index=False)

    pd.set_option("display.width", 260)
    cols = ["structure", "currency", "n_starts", "p_goal", "p_goal_strict_25pct", "median_thb_m", "p10_thb_m", "p90_thb_m",
            "p_below_contrib", "worst_twr_dd", "p_dd_past_60", "p_trail_qqq_gt_60m", "p_beat_qqq_84m"]
    print(common[cols].round(3).to_string(index=False))
    print(single[["structure", "currency", "first_start", "last_start", *cols[2:]]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
