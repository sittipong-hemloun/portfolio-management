"""Verification 2026-12-09, part 3: regenerate the ad-hoc tables quoted in the reports so they are traceable.

- long_run.csv: 10/15/20-year CAGR, vol, drag, max DD, corr with QQQ / SMH (monthly; starts 2016-12-01,
  2011-12-01, 2006-12-01; ends 2026-11) — MULTI_PILLAR_REVIEW §3.2 and §7
- corr_1y.csv / vol_1y.csv: daily, 2025-12-05..2026-12-05 — MULTI_PILLAR_REVIEW §3.1, §4.1
- risk_contrib.csv: volatility and risk share of the example mixes — MULTI_PILLAR_REVIEW §4.1
Reads data/.cache/ohlcv_max_ac5aef9f7583ee3d.parquet.
    .venv/bin/python analysis/verify_2026-12-09/verify_tables.py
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
LONG = ["QQQ", "SPY", "SMH", "MEM", "VGT", "IGV", "CIBR", "GRID", "PPA", "ITA", "IBB", "XBI", "NLR",
        "URA", "BOTZ", "FDN", "COPX", "SKYY", "PAVE", "XAR", "TAN", "GDXJ", "IHI", "KBWB", "ROBO"]
CORR = ["QQQ", "SMH", "DRAM", "VGT", "CIBR", "IGV", "GRID", "PPA", "ITA", "SHLD", "IBB", "XBI", "NLR",
        "URA", "BOTZ"]
MIXES = {
    "DRAM100": {"DRAM": 1.0},
    "SMH40/DRAM20/VGT25/CIBR15": {"SMH": 0.4, "DRAM": 0.2, "VGT": 0.25, "CIBR": 0.15},
    "SMH40/DRAM20/IGV20/PPA20": {"SMH": 0.4, "DRAM": 0.2, "IGV": 0.2, "PPA": 0.2},
    "SMH40/DRAM20/CIBR20/PPA20": {"SMH": 0.4, "DRAM": 0.2, "CIBR": 0.2, "PPA": 0.2},
    "SMH35/DRAM20/CIBR15/PPA15/IBB15": {"SMH": 0.35, "DRAM": 0.2, "CIBR": 0.15, "PPA": 0.15, "IBB": 0.15},
    "SMH60/DRAM40": {"SMH": 0.6, "DRAM": 0.4},
    "QQQ100": {"QQQ": 1.0},
}


def main() -> None:
    raw = pd.read_parquet(CACHE)
    raw.columns = pd.MultiIndex.from_tuples([tuple(c.split("\x1f")) for c in raw.columns])
    cl = {t: raw[t]["Close"].dropna() for t in raw.columns.get_level_values(0).unique()}
    bc = RUN_CONFIG["leverage_test"]["basket"]
    fee = float(RUN_CONFIG["leverage_test"]["pairs"]["BASKET"]["fee_core"])
    cl["MEM"] = gr.build_memory_proxy(cl, bc, fee)

    me = pd.DataFrame({t: cl[t] for t in LONG if t in cl}).resample("ME").last()
    me = me[me.index < "2026-12-01"]
    r = me.pct_change()
    rows = []
    for start, lab in (("2016-12-01", "10y"), ("2011-12-01", "15y"), ("2006-12-01", "20y")):
        rr = r[r.index >= start]
        p0 = me[me.index >= pd.Timestamp(start) - pd.offsets.MonthEnd(1)]
        qc = (p0["QQQ"].iloc[-1] / p0["QQQ"].iloc[0]) ** (12 / len(rr)) - 1
        for c in me.columns:
            s = rr[c].dropna()
            if len(s) < 0.95 * len(rr):
                continue
            p = p0[c].dropna()
            cagr = (p.iloc[-1] / p.iloc[0]) ** (12 / len(s)) - 1
            vol = s.std() * np.sqrt(12)
            rows.append({"window": lab, "fund": c, "cagr": cagr, "vol": vol, "drag": vol**2 / 2,
                         "max_dd": float((p / p.cummax() - 1).min()), "vs_qqq": cagr - qc,
                         "corr_qqq": s.corr(rr["QQQ"].loc[s.index]),
                         "corr_smh": s.corr(rr["SMH"].loc[s.index])})
    lr = pd.DataFrame(rows)
    lr.to_csv(OUT / "long_run.csv", index=False)

    d = pd.DataFrame({t: cl[t] for t in CORR if t in cl}).pct_change().loc["2025-12-05":"2026-12-05"]
    d.corr().to_csv(OUT / "corr_1y.csv")
    (d.std() * np.sqrt(252)).rename("vol_1y").to_csv(OUT / "vol_1y.csv")
    dn = d.dropna()
    rc = []
    for name, w in MIXES.items():
        tk = list(w)
        wv = np.array([w[t] for t in tk])
        cov = dn[tk].cov().to_numpy() * 252
        pv = float(wv @ cov @ wv)
        share = wv * (cov @ wv) / pv
        sig = np.sqrt(np.diag(cov))
        rc.append({"mix": name, "vol": np.sqrt(pv), "div_ratio_sq": float((wv @ sig) ** 2 / pv),
                   "smh_dram_risk_share": float(sum(share[i] for i, t in enumerate(tk) if t in ("SMH", "DRAM"))),
                   "window": f"{dn.index[0].date()}..{dn.index[-1].date()} ({len(dn)} days)"})
    pd.DataFrame(rc).to_csv(OUT / "risk_contrib.csv", index=False)
    pd.set_option("display.width", 220)
    print(lr[lr.fund.isin(["MEM", "SMH", "VGT", "QQQ", "CIBR", "IGV", "GRID", "PPA", "IBB", "NLR", "BOTZ"])]
          .round(3).to_string(index=False))
    print(pd.DataFrame(rc).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
