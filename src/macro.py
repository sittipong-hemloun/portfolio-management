"""Macro measurements from keyless yfinance proxies. Numbers only, no regime call.

Reports levels and changes for yields, curve spreads, DXY, VIX, a credit-spread
ETF proxy, and commodities. The ratios/spreads are arithmetic on those series,
not signals — the analyst decides what regime they imply.

Precise Treasury curve + economic-release calendar: FMP `economics`
(treasury-rates / economics-calendar) via MCP — see docs/DATA_SOURCES.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))
sys.path.insert(0, str(_ROOT / "src"))

import analytics as ta  # noqa: E402
from etf_universe import MACRO_PROXIES  # noqa: E402


def _series(tickers: list[str], period: str = "2y") -> pd.DataFrame:
    raw = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        return pd.DataFrame(
            {t: raw[t]["Close"] for t in tickers if t in raw.columns.get_level_values(0)}
        )
    return raw[["Close"]].rename(columns={"Close": tickers[0]})


def _chg(s: pd.Series, days: int) -> float:
    s = s.dropna()
    if len(s) <= days:
        return float("nan")
    return float(s.iloc[-1] - s.iloc[-days - 1])


def current_risk_free(as_of: str | None = None, fallback: float = 0.0) -> float:
    """Annualised 3-month T-bill yield as a decimal, for Sharpe/Sortino.

    Pulled live from ^IRX so nothing has to be hardcoded and go stale. Note ^IRX
    quotes a DISCOUNT rate, which runs a little below the bond-equivalent yield a
    vendor reports (e.g. 3.68% vs FMP's 3.84% on 2026-08-27) — close enough for a
    Sharpe denominator, not close enough for curve arithmetic. Returns `fallback`
    if the fetch fails, so a network blip cannot break a collection run.
    """
    try:
        s = ta.as_of(yf.Ticker("^IRX").history(period="1mo")["Close"].dropna(), as_of)
        return round(float(s.iloc[-1]) / 100.0, 5) if len(s) else fallback
    except Exception:  # noqa: BLE001
        return fallback


def snapshot(as_of: str | None = None, period: str = "2y") -> pd.DataFrame:
    """Level + trailing change for each proxy. `as_of` (YYYY-MM-DD) gates all
    series to that date before measuring — no look-ahead."""
    px = ta.as_of(_series(list(MACRO_PROXIES), period=period), as_of)
    rows = []
    for t, desc in MACRO_PROXIES.items():
        if t not in px:
            rows.append({"proxy": t, "desc": desc, "note": "no data"})
            continue
        s = px[t].dropna()
        if s.empty:
            rows.append({"proxy": t, "desc": desc, "note": "no data as_of"})
            continue
        rows.append(
            {
                "proxy": t,
                "desc": desc,
                "last": round(float(s.iloc[-1]), 3),
                "chg_1w": round(_chg(s, 5), 3),
                "chg_1m": round(_chg(s, 21), 3),
                "chg_3m": round(_chg(s, 63), 3),
                "pct_1m": round(float(s.iloc[-1] / s.iloc[-22] - 1), 4) if len(s) > 22 else np.nan,
                "as_of": str(s.index[-1].date()),
            }
        )
    out = pd.DataFrame(rows).set_index("proxy")

    # computed spreads/ratios — arithmetic on the series above, not signals.
    # (^TNX/^FVX/^IRX are already yields in %, so diff*100 -> bp)
    derived: dict[str, float] = {}

    def _lastval(col: str) -> float:
        return float(px[col].dropna().iloc[-1])

    if {"^TNX", "^FVX"}.issubset(px.columns):
        derived["10y_minus_5y_bp"] = round((_lastval("^TNX") - _lastval("^FVX")) * 100, 1)
    if {"^TNX", "^IRX"}.issubset(px.columns):
        derived["10y_minus_13w_bp"] = round((_lastval("^TNX") - _lastval("^IRX")) * 100, 1)
    if {"HYG", "LQD"}.issubset(px.columns):
        ratio = (px["HYG"] / px["LQD"]).dropna()
        derived["hyg_lqd_ratio"] = round(float(ratio.iloc[-1]), 4)
        derived["hyg_lqd_chg_1m"] = (
            round(float(ratio.iloc[-1] - ratio.iloc[-22]), 4) if len(ratio) > 22 else np.nan
        )
    if {"HG=F", "GC=F"}.issubset(px.columns):
        cg = (px["HG=F"] / px["GC=F"]).dropna()
        derived["copper_gold_ratio"] = round(float(cg.iloc[-1]), 6)
        derived["copper_gold_chg_1m"] = (
            round(float(cg.iloc[-1] / cg.iloc[-22] - 1), 4) if len(cg) > 22 else np.nan
        )

    out.attrs["computed_ratios"] = derived
    out.attrs["as_of"] = as_of
    return out


if __name__ == "__main__":
    import argparse

    from digest import macro_digest

    p = argparse.ArgumentParser(description="Macro measurements from yfinance proxies.")
    p.add_argument("--as-of", default=None, help="YYYY-MM-DD point-in-time cutoff")
    p.add_argument(
        "--md", action="store_true", help="print the markdown digest instead of the table"
    )
    a = p.parse_args()

    pd.set_option("display.width", 200)
    snap = snapshot(as_of=a.as_of)
    if a.md:
        print(macro_digest(snap))
    else:
        print(snap.to_string())
        print("\ncomputed spreads/ratios:")
        for k, v in snap.attrs["computed_ratios"].items():
            print(f"  {k:24} {v}")
