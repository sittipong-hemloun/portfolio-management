"""Analyst price-target upside of each candidate ETF, looked through its holdings (EXTERNAL data).

For every candidate, the holdings in the pack's constituents.csv that FMP covers (US listings):
weighted mean of (consensus target / previous close - 1), the weighted median, the share of the
fund's weight covered, and the same for the low target (a bear-ish analyst view). Analyst targets
run optimistic and lag price falls; quote them as "what analysts wrote", never as a forecast.

    .venv/bin/python analysis/grill_2026-12-09/target_upside.py analysis/runs/2026-12-08 SMH SOXX ...
Writes target_upside.csv (per fund) and target_upside_holdings.csv next to this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "config")]

import fmp  # noqa: E402

HERE = Path(__file__).parent


def _wmedian(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(c, 0.5)])


def holding_row(sym: str) -> dict | None:
    f = fmp.fmp_symbol(sym)
    if f is None:
        return None
    pt = fmp.get("price-target-consensus", f)
    qt = fmp.get("quote", f)
    if not pt or not qt:
        return None
    pt, qt = pt[0], qt[0]
    prev = qt.get("previousClose") or qt.get("price")
    cons, low = pt.get("targetConsensus"), pt.get("targetLow")
    if not prev or not cons:
        return None
    return {"fmp_symbol": f, "prev_close": prev, "target_cons": cons, "target_low": low,
            "target_high": pt.get("targetHigh"), "year_high": qt.get("yearHigh")}


def main(pack: str, funds: list[str]) -> None:
    cons = pd.read_csv(Path(pack) / "constituents.csv")
    cache: dict[str, dict | None] = {}
    fund_rows, hold_rows = [], []
    for etf in funds:
        h = cons[cons["etf"] == etf][["symbol", "weight", "holding"]].dropna(subset=["weight"])
        tot_w = float(h["weight"].sum())
        vals = []
        for _, r in h.iterrows():
            s = str(r["symbol"])
            if s not in cache:
                cache[s] = holding_row(s)
            x = cache[s]
            if x is None:
                continue
            up = x["target_cons"] / x["prev_close"] - 1.0
            lo = (x["target_low"] / x["prev_close"] - 1.0) if x["target_low"] else np.nan
            off_high = (x["prev_close"] / x["year_high"] - 1.0) if x["year_high"] else np.nan
            vals.append((r["weight"], up, lo, off_high))
            hold_rows.append({"etf": etf, "symbol": s, "weight": r["weight"], **x,
                              "upside_cons": up, "upside_low": lo, "off_year_high": off_high})
        if not vals:
            fund_rows.append({"etf": etf, "cov_of_read": 0.0})
            continue
        a = np.array(vals, dtype=float)
        w = a[:, 0]
        ok_lo = np.isfinite(a[:, 2])
        fund_rows.append({
            "etf": etf, "n_read": len(h), "n_covered": len(vals),
            "cov_of_read": float(w.sum() / tot_w) if tot_w else np.nan,
            "upside_cons_wt": float((w * a[:, 1]).sum() / w.sum()),
            "upside_cons_wmed": _wmedian(a[:, 1], w),
            "upside_low_wt": float((w[ok_lo] * a[ok_lo, 2]).sum() / w[ok_lo].sum()) if ok_lo.any() else np.nan,
            "holdings_off_year_high_wt": float((w * a[:, 3]).sum() / w.sum()),
        })
    out = pd.DataFrame(fund_rows).sort_values("upside_cons_wt", ascending=False)
    out.to_csv(HERE / "target_upside.csv", index=False)
    pd.DataFrame(hold_rows).to_csv(HERE / "target_upside_holdings.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
