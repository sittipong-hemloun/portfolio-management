"""Snapshot of the analyst consensus and price targets for MU (yfinance), plus MU's past cycle peaks.

Writes data/consensus_<date>.json and out/targets.json, out/cycle_peaks.json, so the report reads
numbers from files, not from hand-typed text. Targets are the latest per broker since 2026-06-01,
compared with the close on the day each was issued.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)


def frame(df: pd.DataFrame | None) -> dict:
    return {} if df is None else json.loads(df.to_json(orient="index"))


def targets(t: yf.Ticker) -> dict:
    ud = t.upgrades_downgrades.copy()
    h = t.history(period="2y", auto_adjust=False)["Close"]
    h.index = h.index.tz_localize(None)
    ud = ud[(ud.index >= "2026-06-01") & (ud.currentPriceTarget > 0)].copy()
    ud["px_at"] = [float(h.loc[: d.normalize()].iloc[-1]) for d in ud.index]
    ud["ratio"] = ud.currentPriceTarget / ud.px_at
    last = ud.sort_index().groupby("Firm").tail(1)
    after_drop = last[last.index >= "2026-10-15"]
    return {
        "n_brokers": int(len(last)), "latest_target_date": str(ud.index.max().date()),
        "median_latest_target": float(last.currentPriceTarget.median()),
        "ratio_at_issue_median": float(last.ratio.median()), "ratio_at_issue_mean": float(last.ratio.mean()),
        "ratio_at_issue_min": float(last.ratio.min()), "ratio_at_issue_max": float(last.ratio.max()),
        "after_oct15": [{"firm": f, "date": str(d.date()), "target": float(r.currentPriceTarget), "px_at": r.px_at, "ratio": float(r.ratio)} for d, (f, r) in zip(after_drop.index, after_drop.set_index("Firm", drop=False).iterrows(), strict=True)],
        "citi": [{"date": str(d.date()), "target": float(r.currentPriceTarget), "prior": float(r.priorPriceTarget)} for d, r in ud[ud.Firm == "Citigroup"].sort_index().iterrows()],
    }  # fmt: skip


def cycles(t: yf.Ticker) -> list:
    h = t.history(period="max", auto_adjust=True)["Close"].dropna()
    h.index = h.index.tz_localize(None)
    d = pd.read_csv(HERE / "data" / "mu_regression_table.csv", index_col=0, parse_dates=True)
    rows = []
    for name, (a, b) in {
        "2014-15": ("2013-06-01", "2016-03-01"),
        "2017-19": ("2016-12-01", "2020-02-01"),
        "2021-23": ("2020-09-01", "2023-09-01"),
    }.items():
        s = h.loc[a:b]
        pk, pkv = s.idxmax(), s.max()
        after = h.loc[pk:]
        cross = (after / after.cummax() - 1)[lambda x: x <= -0.36].index[0]
        r12 = float(h.loc[cross + pd.Timedelta(days=365) :].iloc[0] / h.loc[cross] - 1)
        win = h.loc[pk : pk + pd.Timedelta(days=730)]
        sub = d.loc[a:b]
        epk = sub.eps_ttm2.idxmax()
        rows.append({
            "cycle": name, "price_peak": str(pk.date()), "peak_px": round(float(pkv), 1), "first_dd36": str(cross.date()),
            "px_at_dd36": round(float(h.loc[cross]), 1), "fwd12_from_dd36": round(r12, 3), "min_vs_dd36": round(float(win.min() / h.loc[cross] - 1), 3),
            "min_after": round(float(win.min()), 1), "min_date": str(win.idxmin().date()), "price_peak_to_trough": round(float(win.min() / pkv - 1), 3),
            "eps_ttm_peak_q": str(epk.date()), "eps_ttm_peak": round(float(sub.eps_ttm2.max()), 2),
            "months_price_peak_to_eps_peak": round((epk - pk).days / 30.4, 1),
        })  # fmt: skip
    return rows


def main() -> None:
    t = yf.Ticker("MU")
    snap = {
        "taken": dt.datetime.now().isoformat(timespec="minutes"),
        "earnings_estimate": frame(t.earnings_estimate), "revenue_estimate": frame(t.revenue_estimate),
        "eps_trend": frame(t.eps_trend), "eps_revisions": frame(t.eps_revisions),
        "price_targets": t.analyst_price_targets, "recommendations": frame(t.recommendations_summary),
        "info": {k: t.info.get(k) for k in ("marketCap", "trailingPE", "forwardPE", "priceToBook", "bookValue", "returnOnEquity", "shortPercentOfFloat", "beta")},
        "next_earnings_yfinance": str(t.get_earnings_dates(limit=1).index[0]),
    }  # fmt: skip
    (HERE / "data" / f"consensus_{dt.date.today()}.json").write_text(
        json.dumps(snap, indent=1, default=str)
    )
    (OUT / "targets.json").write_text(json.dumps(targets(t), indent=1))
    (OUT / "cycle_peaks.json").write_text(json.dumps(cycles(t), indent=1))
    tg = json.loads((OUT / "targets.json").read_text())
    print(
        {
            k: (round(v, 2) if isinstance(v, float) else v)
            for k, v in tg.items()
            if not isinstance(v, list)
        }
    )
    print("after Oct 15:", tg["after_oct15"])
    print("citi:", tg["citi"])
    print(pd.DataFrame(json.loads((OUT / "cycle_peaks.json").read_text())).T.to_string())
    print("eps_trend:", snap["eps_trend"])
    _ = np  # keep numpy import for downstream edits


if __name__ == "__main__":
    main()
