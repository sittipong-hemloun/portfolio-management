"""Clean-slate slot replay (DESCRIPTIVE, hindsight names, exploratory): SMH 40 / MEM 20 + 40% in X.

Which "third pillar" X did what next to the two engines, on matched windows, 20:80, 15 bp/side,
cashflow vs deep_dip_cap (dd <= -25%, cap +15pp), 60m. Reads the price cache written by collect
on 2026-12-06 (closes to 2026-12-05). Run from the repo root:
    .venv/bin/python analysis/fv_dip_test/slot_replay.py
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
OUT = Path(__file__).with_name("slot_replay.csv")
COHORTS = {
    "15Y (start 2011-12+)": ("2011-12-01", ["QQQ", "VGT", "IGV", "IBB", "PPA", "ITA", "GRID", "NLR",
                                            "SMH", "MEM"]),
    "Modern (start 2016-10+)": ("2016-10-01", ["QQQ", "VGT", "IGV", "IBB", "PPA", "ITA", "GRID",
                                               "NLR", "CIBR", "BOTZ", "SMH", "MEM"]),
}


def closes() -> dict[str, pd.Series]:
    raw = pd.read_parquet(CACHE)
    raw.columns = pd.MultiIndex.from_tuples([tuple(c.split("\x1f")) for c in raw.columns])
    out = {t: raw[t]["Close"].dropna() for t in raw.columns.get_level_values(0).unique()}
    bc = RUN_CONFIG["leverage_test"]["basket"]
    fee = float(RUN_CONFIG["leverage_test"]["pairs"]["BASKET"]["fee_core"])
    out["MEM"] = gr.build_memory_proxy(out, bc, fee)
    return out


def main() -> pd.DataFrame:
    panel_all = gr.align_month_ends(closes(), benchmark="SPY")
    rows = []
    for cname, (start, xs) in COHORTS.items():
        panel = gr._slice_panel(panel_all, start)
        sub = gr._valid_panel_slice(panel, sorted({"SPY", *xs}))
        h = 60
        n = len(sub.exec_px) - h
        flex = max(gr.DEFAULT_FLEX_CEILING - h, 0)
        kw = dict(horizon=h, initial_share=0.20, cost_bps=15.0, flex_extra_months=flex)
        q = np.array([gr.simulate_window(sub, i, {"QQQ": 1.0}, mode="drift", **kw).mult_end
                      for i in range(n)])
        ports = {"QQQ 100": {"QQQ": 1.0}, "SMH60/MEM40 (no slot)": {"SMH": 0.6, "MEM": 0.4}}
        for x in xs:
            if x in ("SMH", "MEM"):
                continue
            ports[f"SMH40/MEM20/{x}40"] = {"SMH": 0.4, "MEM": 0.2, x: 0.4}
        for pname, w in ports.items():
            modes = ("drift",) if len(w) == 1 else ("cashflow", "deep_dip_cap")
            for mode in modes:
                outs = [gr.simulate_window(sub, i, w, mode=mode, deep_dip_dd=0.25,
                                           deep_dip_cap=0.15, **kw) for i in range(n)]
                m = np.array([o.mult_end for o in outs])
                rows.append({
                    "cohort": cname, "port": pname, "mode": mode, "n": n,
                    "first_start": str(sub.exec_px.index[0].date()),
                    "last_start": str(sub.exec_px.index[n - 1].date()),
                    "bQQQ": float(np.mean(m > q)), "med": float(np.median(m)),
                    "p10": float(np.quantile(m, 0.10)), "med_ratio": float(np.median(m / q)),
                    "twr_dd_worst": float(min(o.twr_dd for o in outs)),
                    "twr_dd_med": float(np.median([o.twr_dd for o in outs])),
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(main().round(3).to_string(index=False))
