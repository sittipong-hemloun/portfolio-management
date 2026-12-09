"""Verification 2026-12-09, part 1: re-derive the goal odds with independent code, then stress them.

A. From-scratch monthly simulator (plain pandas, buys at month-end closes, no costs) vs goal_odds.py.
B. P(goal) by start era + a rough count of independent 7-year histories.
C. MEM proxy drag sensitivity (+0.7% swap spread, +3%, +8% a year).
D. What the account shows: account-value drawdown and worst value vs money put in.
E. The two "trail QQQ" measures side by side (account path vs lump-sum relative peak).

Reads data/.cache/ohlcv_max_ac5aef9f7583ee3d.parquet (closes to 2026-12-04). USD.
    .venv/bin/python analysis/verify_2026-12-09/verify_sim.py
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
OUT = Path(__file__).parent
P0, MONTHLY, H = 80_042.0, 7_500.0, 84
TOTAL = P0 + MONTHLY * H
GOAL = 1_887_471.0 / TOTAL


def closes(mem_drag: float = 0.0) -> dict[str, pd.Series]:
    raw = pd.read_parquet(CACHE)
    raw.columns = pd.MultiIndex.from_tuples([tuple(c.split("\x1f")) for c in raw.columns])
    out = {t: raw[t]["Close"].dropna() for t in raw.columns.get_level_values(0).unique()}
    bc = RUN_CONFIG["leverage_test"]["basket"]
    fee = float(RUN_CONFIG["leverage_test"]["pairs"]["BASKET"]["fee_core"])
    mem = gr.build_memory_proxy(out, bc, fee)
    if mem_drag:
        r = mem.pct_change().fillna(0.0) - mem_drag / 252.0
        mem = (1.0 + r).cumprod() * float(mem.iloc[0])
    out["MEM"] = mem
    return out


def own_sim(px: pd.Series, start: int) -> tuple[float, float, float]:
    """Independent: units bought at month-end closes; lump + 84 monthly buys; value at month 84.
    Returns (multiple of money in, worst account drawdown, worst value / cost - 1)."""
    p = px.iloc[start : start + H + 1].to_numpy(dtype=float)
    units = P0 / p[0]
    cost = P0
    vals, costs = [], []
    for m in range(H):
        units += MONTHLY / p[m]
        cost += MONTHLY
        vals.append(units * p[m + 1])
        costs.append(cost)
    v = np.array(vals)
    acct_dd = float(np.min(v / np.maximum.accumulate(v) - 1.0))
    below_cost = float(np.min(v / np.array(costs) - 1.0))
    return float(v[-1] / TOTAL), acct_dd, below_cost


def part_a(cl: dict[str, pd.Series]) -> pd.DataFrame:
    me = pd.DataFrame({t: cl[t] for t in ("QQQ", "SMH", "MEM", "SPY", "VGT", "IGV", "PPA")})
    me = me.resample("ME").last()
    me = me[me.index < "2026-12-01"]
    me = me[me.index >= "2005-10-31"].dropna()
    rows = []
    for t in ("QQQ", "SMH", "MEM"):
        res = [own_sim(me[t], i) for i in range(len(me) - H)]
        m = np.array([r[0] for r in res])
        rows.append({"fund": t, "n": len(m), "first": str(me.index[0].date()),
                     "own_p_goal": float(np.mean(m >= GOAL)),
                     "own_median_thb_m": float(np.median(m)) * TOTAL / 1e6,
                     "own_worst_acct_dd": float(min(r[1] for r in res)),
                     "own_median_acct_dd": float(np.median([r[1] for r in res])),
                     "own_worst_below_cost": float(min(r[2] for r in res))})
    return pd.DataFrame(rows)


def replay(panel: gr.MonthPanel, ports: dict) -> pd.DataFrame:
    tks = sorted({"SPY", "QQQ", *(t for w, _ in ports.values() for t in w)})
    sub = gr._valid_panel_slice(panel, tks)
    n = len(sub.exec_px) - H
    kw = dict(horizon=H, initial_share=P0 / TOTAL, cost_bps=15.0, flex_extra_months=0)
    starts = sub.exec_px.index[:n]
    rows = []
    for name, (w, mode) in ports.items():
        for i in range(n):
            o = gr.simulate_window(sub, i, w, mode=mode, deep_dip_dd=0.25, deep_dip_cap=0.15, **kw)
            wp = np.array(o.wealth_path)
            rows.append({"structure": name, "start": starts[i], "mult": o.mult_end,
                         "twr_dd": o.twr_dd, "cb_min": o.cost_basis_min,
                         "acct_dd": float(np.min(wp / np.maximum.accumulate(wp) - 1.0))})
    return pd.DataFrame(rows)


def era(d: pd.Timestamp) -> str:
    y = d.year
    return "2005-08" if y <= 2008 else "2009-12" if y <= 2012 else "2013-16" if y <= 2016 else "2017-19"


def main() -> None:
    pd.set_option("display.width", 240)
    cl = closes()
    print("== A. independent simulator (month-end buys, no cost) vs goal_odds.py (USD)")
    a = part_a(cl)
    g = pd.read_csv(ROOT / "analysis" / "grill_2026-12-09" / "goal_odds_common.csv")
    g = g[g.currency == "USD"].set_index("structure")
    a["goal_odds_p_goal"] = [g.at["QQQ (yardstick)", "p_goal"], g.at["SMH 100", "p_goal"],
                             g.at["MEM 100 (= DRAM plan)", "p_goal"]]
    a["goal_odds_median"] = [g.at["QQQ (yardstick)", "median_thb_m"], g.at["SMH 100", "median_thb_m"],
                             g.at["MEM 100 (= DRAM plan)", "median_thb_m"]]
    print(a.round(3).to_string(index=False))
    a.to_csv(OUT / "A_independent_sim.csv", index=False)

    ports = {
        "QQQ": ({"QQQ": 1.0}, "drift"), "SMH 100": ({"SMH": 1.0}, "drift"),
        "MEM 100": ({"MEM": 1.0}, "drift"),
        "SMH60/MEM40": ({"SMH": 0.6, "MEM": 0.4}, "deep_dip_cap"),
        "H3": ({"SMH": 0.40, "MEM": 0.20, "VGT": 0.25, "IGV": 0.15}, "deep_dip_cap"),
    }
    panel = gr.align_month_ends(cl, benchmark="SPY")
    r = replay(panel, {**ports, "_PPA": ({"PPA": 1.0}, "drift")})
    r = r[r.structure != "_PPA"]
    r["hit"] = r["mult"] >= GOAL
    r["era"] = r["start"].map(era)
    print("\n== B. P(goal) by start era (USD; each era ~ 3-4 years of overlapping starts)")
    b = r.pivot_table(index="structure", columns="era", values="hit", aggfunc="mean")
    b["all"] = r.groupby("structure")["hit"].mean()
    print(b.round(2).to_string())
    hits = r[r.hit].groupby("structure")["start"].agg(["min", "max", "count"])
    print("first/last start that hit the goal:\n", hits.to_string())
    print("n_eff ~ starts span / 84 months =", round(len(r[r.structure == "QQQ"]) / 84 + 1, 1),
          "independent 7-year histories")
    b.to_csv(OUT / "B_p_goal_by_era.csv")

    print("\n== D. what the account would show (USD): account drawdown and worst value vs money in")
    d = r.groupby("structure").agg(worst_fund_twr_dd=("twr_dd", "min"), worst_acct_dd=("acct_dd", "min"),
                                   median_acct_dd=("acct_dd", "median"),
                                   worst_value_vs_cost=("cb_min", "min"),
                                   median_worst_value_vs_cost=("cb_min", "median"))
    print(d.round(3).to_string())
    d.to_csv(OUT / "D_account_view.csv")

    print("\n== C. MEM proxy drag sensitivity (USD)")
    rows = []
    for drag in (0.0, 0.007, 0.03, 0.08):
        pc = gr.align_month_ends(closes(drag), benchmark="SPY")
        rr = replay(pc, {"MEM 100": ports["MEM 100"], "SMH60/MEM40": ports["SMH60/MEM40"],
                         "H3": ports["H3"], "QQQ": ports["QQQ"]})
        q = rr[rr.structure == "QQQ"].set_index("start")["mult"]
        for s, grp in rr[rr.structure != "QQQ"].groupby("structure"):
            m = grp.set_index("start")["mult"]
            rows.append({"mem_drag": drag, "structure": s, "p_goal": float((m >= GOAL).mean()),
                         "median_thb_m": float(m.median()) * TOTAL / 1e6,
                         "p_beat_qqq": float((m > q.reindex(m.index)).mean())})
    c = pd.DataFrame(rows)
    print(c.round(3).to_string(index=False))
    c.to_csv(OUT / "C_mem_drag.csv", index=False)

    print("\n== E. two meanings of 'behind QQQ' for SMH and MEM")
    me = pd.DataFrame({t: cl[t] for t in ("QQQ", "SMH", "MEM")}).resample("ME").last()
    me = me[me.index < "2026-12-01"]
    for t in ("SMH", "MEM"):
        j = me[[t, "QQQ"]].dropna()
        j = j[j.index >= "2005-10-31"]
        rel = j[t] / j["QQQ"]
        r36 = rel / rel.shift(36) - 1
        r60 = rel / rel.shift(60) - 1
        print(f"{t} since 2005-10, lump sum: behind QQQ over 36m in {(r36 < 0).mean():.0%} of windows, "
              f"over 60m in {(r60 < 0).mean():.0%}")


if __name__ == "__main__":
    main()
