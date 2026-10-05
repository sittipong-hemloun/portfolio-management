"""Macro measurements from keyless yfinance proxies and official FRED economic data.
Numbers only, no regime call.

Reports levels and changes for yields, curve spreads, DXY, VIX, credit risk,
commodities, and official FRED series (Fed Funds, M2, Breakevens, Stress Index, OAS).
The ratios/spreads are arithmetic on those series, not signals — the analyst
decides what regime they imply.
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
import fred  # noqa: E402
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

    Pulled live from ^IRX so nothing has to be hardcoded and go stale. If ^IRX
    fails, falls back to FRED Fed Funds Effective Rate (DFF). Returns `fallback`
    if all fetches fail, so a network blip cannot break a collection run.
    """
    try:
        s = ta.as_of(yf.Ticker("^IRX").history(period="1mo")["Close"].dropna(), as_of)
        if len(s):
            return round(float(s.iloc[-1]) / 100.0, 5)
    except Exception:  # noqa: BLE001
        pass

    try:
        s_fred = fred.fetch_fred_series("DFF", as_of=as_of).dropna()
        if len(s_fred):
            return round(float(s_fred.iloc[-1]) / 100.0, 5)
    except Exception:  # noqa: BLE001
        pass

    return fallback


def snapshot(
    as_of: str | None = None,
    period: str = "2y",
    *,
    include_fred: bool = True,
) -> pd.DataFrame:
    """Level + trailing change for each proxy and FRED series.

    `as_of` (YYYY-MM-DD) gates all series to that date before measuring — no look-ahead.
    """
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

    fred_df = pd.DataFrame()
    if include_fred:
        try:
            fred_df = fred.fred_snapshot(as_of=as_of)
            if not fred_df.empty:
                out = pd.concat([out, fred_df])
        except Exception as e:
            print(f"warning: failed to include FRED snapshot: {e}", file=sys.stderr)

    # computed spreads/ratios — arithmetic on the series above, not signals.
    # (^TNX/^FVX/^IRX are already yields in %, so diff*100 -> bp)
    derived: dict[str, float] = {}

    def _lastval(col: str) -> float | None:
        if col in px.columns and not px[col].dropna().empty:
            return float(px[col].dropna().iloc[-1])
        return None

    def _last_fred(sid: str) -> float | None:
        if not fred_df.empty and sid in fred_df.index:
            val = fred_df.loc[sid, "last"]
            if not pd.isna(val):
                return float(val)
        return None

    tnx_val = _lastval("^TNX")
    fvx_val = _lastval("^FVX")
    irx_val = _lastval("^IRX")

    if tnx_val is not None and fvx_val is not None:
        derived["10y_minus_5y_bp"] = round((tnx_val - fvx_val) * 100, 1)
    if tnx_val is not None and irx_val is not None:
        derived["10y_minus_13w_bp"] = round((tnx_val - irx_val) * 100, 1)
    if {"HYG", "LQD"}.issubset(px.columns):
        ratio = (px["HYG"] / px["LQD"]).dropna()
        if len(ratio):
            derived["hyg_lqd_ratio"] = round(float(ratio.iloc[-1]), 4)
            derived["hyg_lqd_chg_1m"] = (
                round(float(ratio.iloc[-1] - ratio.iloc[-22]), 4) if len(ratio) > 22 else np.nan
            )
    if {"HG=F", "GC=F"}.issubset(px.columns):
        cg = (px["HG=F"] / px["GC=F"]).dropna()
        if len(cg):
            derived["copper_gold_ratio"] = round(float(cg.iloc[-1]), 6)
            derived["copper_gold_chg_1m"] = (
                round(float(cg.iloc[-1] / cg.iloc[-22] - 1), 4) if len(cg) > 22 else np.nan
            )

    # FRED-derived arithmetic spreads
    t10yie = _last_fred("T10YIE")
    t5yie = _last_fred("T5YIE")
    hy_oas = _last_fred("BAMLH0A0HYM2")
    dff = _last_fred("DFF")

    if tnx_val is not None and t10yie is not None:
        derived["real_10y_yield"] = round(tnx_val - t10yie, 3)
    if t10yie is not None and t5yie is not None:
        derived["breakeven_10y_minus_5y"] = round(t10yie - t5yie, 3)
    if hy_oas is not None:
        derived["hy_oas_bp"] = round(hy_oas * 100, 1)
    if dff is not None and irx_val is not None:
        derived["fed_funds_vs_13w_bp"] = round((dff - irx_val) * 100, 1)

    out.attrs["computed_ratios"] = derived
    out.attrs["as_of"] = as_of
    return out


if __name__ == "__main__":
    import argparse

    from digest import macro_digest

    p = argparse.ArgumentParser(description="Macro measurements from yfinance proxies and FRED.")
    p.add_argument(
        "--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD point-in-time cutoff"
    )
    p.add_argument(
        "--md", action="store_true", help="print the markdown digest instead of the table"
    )
    p.add_argument("--no-fred", action="store_true", help="skip fetching FRED series")
    a = p.parse_args()

    pd.set_option("display.width", 200)
    snap = snapshot(as_of=a.as_of, include_fred=not a.no_fred)
    if a.md:
        print(macro_digest(snap))
    else:
        print(snap.to_string())
        print("\ncomputed spreads/ratios:")
        for k, v in snap.attrs["computed_ratios"].items():
            print(f"  {k:24} {v}")
