"""Data for the 10-year DCA scenario page (memory vs QQQ), 2026-12-12.

Exploratory, not a lab trial and not in experiments/ledger.csv. Writes data.json next
to this file: the joint monthly log returns the page bootstraps (memory basket, QQQ,
THB per USD), plus the historical reference figures the page shows beside each input.

Series (month-end, last completed month 2026-11):
- MEM: repo memory proxy (MU + SK hynix + Samsung, USD) net of the 0.65%/yr ER only;
  the page subtracts the DRAM tracking drag the owner sets (lab default 0.7%/yr).
- QQQ: repo QQQ proxy (^NDX + yield - ER before 1999-03-10, QQQ adjusted after).
- MU: Micron alone net of 0.65%/yr, for the 1985-2003 reference figures only.
- FX: FRED DEXTHUS (THB per USD).

Run: .venv/bin/python analysis/scenario_10y_2026-12-12/build_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "config")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import beat_qqq_data as bqd  # noqa: E402
import collect  # noqa: E402
import fred  # noqa: E402
import growth_replay as gr  # noqa: E402
from etf_universe import RUN_CONFIG  # noqa: E402

OUT = Path(__file__).with_name("data.json")
CUT = pd.Timestamp("2026-11-30")  # last completed month-end
ER = 0.0065
MU_FEE = 0.0065  # ER only, like MEM; the page subtracts the DRAM drag from both
H = 120


def net_fee(s: pd.Series, fee: float) -> pd.Series:
    s = s.dropna()
    days = (s.index - s.index[0]).days.to_numpy()
    return s * np.exp(-fee * days / 365.25)


def month_end(s: pd.Series) -> pd.Series:
    return s.loc[:CUT].resample("ME").last().dropna()


def cagr(m: pd.Series, a: pd.Timestamp, b: pd.Timestamp) -> float:
    m = m.loc[a:b]
    years = (m.index[-1] - m.index[0]).days / 365.25
    return float((m.iloc[-1] / m.iloc[0]) ** (1 / years) - 1)


def rolling_10y(m: pd.Series) -> pd.Series:
    """Lump-sum CAGR of every 120-month window, indexed by its start month."""
    r = (m.shift(-H) / m) ** (12 / H) - 1
    return r.dropna()


def pct(s: pd.Series) -> dict[str, float]:
    return {
        k: round(float(s.quantile(q)), 4) for k, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
    }


def main() -> None:
    tickers = ["MU", "000660.KS", "005930.KS", "KRW=X", "^NDX", "QQQ"]
    done = collect.completed_closes(collect._download(tickers, "max"), None)
    closes = {t: done[t].dropna() for t in tickers if t in done}

    mem_raw = gr.build_memory_proxy(closes, RUN_CONFIG["leverage_test"]["basket"], ER)
    bq = RUN_CONFIG["beat_qqq_test"]
    qqq = bqd.qqq_proxy(
        closes["^NDX"],
        closes["QQQ"],
        y=float(bq["ndx_yield"]),
        er=float(bq["qqq_er"]),
        splice=str(bq["qqq_splice"]),
    )
    fx = fred.fetch_fred_series("DEXTHUS").dropna()

    mem_m, qqq_m, fx_m = month_end(mem_raw), month_end(qqq), month_end(fx)
    mu_m = month_end(net_fee(closes["MU"], MU_FEE))
    mem_lab = mem_m  # reference figures on the same ER-only basis the page starts from

    idx = mem_m.index.intersection(qqq_m.index).intersection(fx_m.index)
    joint = pd.DataFrame({"mem": mem_m, "qqq": qqq_m, "fx": fx_m}).loc[idx]
    lr = np.log(joint / joint.shift(1)).dropna()

    b = lr.index[-1]
    ann = np.sqrt(12)
    ten_ago = b - pd.DateOffset(months=H)
    mu_roll, qqq_roll, mem_roll = rolling_10y(mu_m), rolling_10y(qqq_m), rolling_10y(mem_lab)
    mu_9302 = mu_roll.loc["1993-01":"2002-12"]
    qqq_9302 = qqq_roll.loc["1993-01":"2002-12"]

    peak = mem_lab.loc[:b].max()
    ref = {
        "window": [str(idx[0].date()), str(b.date())],
        "months": int(len(lr)),
        "qqq_cagr_1985": round(cagr(qqq_m, qqq_m.index[0], b), 4),
        "qqq_cagr_window": round(cagr(qqq_m, idx[0], b), 4),
        "qqq_roll10": pct(qqq_roll),
        "mem_cagr_window": round(cagr(mem_lab, idx[0], b), 4),
        "mem_cagr_last10": round(cagr(mem_lab, ten_ago, b), 4),
        "qqq_cagr_last10": round(cagr(qqq_m, ten_ago, b), 4),
        "mem_roll10": pct(mem_roll),
        "mu_roll10": pct(mu_roll),
        "mu_roll10_9302_p50": round(float(mu_9302.median()), 4),
        "qqq_roll10_9302_p50": round(float(qqq_9302.median()), 4),
        "mu_roll10_span": [str(mu_roll.index[0].date()), str(mu_roll.index[-1].date())],
        "vol_mem": round(float(lr["mem"].std() * ann), 4),
        "vol_qqq": round(float(lr["qqq"].std() * ann), 4),
        "vol_fx": round(float(lr["fx"].std() * ann), 4),
        "corr_mem_qqq": round(float(lr["mem"].corr(lr["qqq"])), 4),
        "fx_drift": round(float(lr["fx"].mean() * 12), 4),
        "mem_dd_now": round(float(mem_lab.loc[b] / peak - 1), 4),
        "mem_peak_month": str(mem_lab.loc[:b].idxmax().date()),
        "fx_last": round(float(fx_m.loc[b]), 2),
    }
    data = {
        "built": "2026-12-12",
        "note": "exploratory; monthly log returns, MEM net of 0.65%/yr ER only",
        "dates": [d.strftime("%Y-%m") for d in lr.index],
        "mem": [round(float(x), 6) for x in lr["mem"]],
        "qqq": [round(float(x), 6) for x in lr["qqq"]],
        "fx": [round(float(x), 6) for x in lr["fx"]],
        "ref": ref,
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print(json.dumps(ref, indent=1))


if __name__ == "__main__":
    main()
