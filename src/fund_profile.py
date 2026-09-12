"""Deep raw profile of one ETF for the finalist write-ups.

yfinance-only. Surfaces holdings concentration, sector/asset mix, fund overview,
and a factual technical read (indicator values + swing pivots). No scoring, no
"attractive / expensive" verdict — that is the analyst's job.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analytics as ta  # noqa: E402


def profile(ticker: str, period: str = "3y", *, as_of: str | None = None) -> dict:
    """Deep read of one fund. `as_of` (YYYY-MM-DD) gates the price history to that
    date before any calculation; holdings / AUM / sector mix are always current
    (yfinance keeps no history for them) and are skipped when `as_of` is set."""
    tk = yf.Ticker(ticker)
    out: dict[str, object] = {"ticker": ticker, "as_of": as_of}

    # ---- prices + indicator values (numbers only)
    hist = tk.history(period=period, auto_adjust=True)
    hist = hist.dropna(subset=["Close"]) if not hist.empty else hist
    hist = ta.as_of(hist, as_of) if not hist.empty else hist
    if not hist.empty:
        c, h, lo = hist["Close"], hist["High"], hist["Low"]
        out["quote_date"] = str(c.index[-1].date())
        out["price"] = round(float(c.iloc[-1]), 4)
        out["returns"] = {k: round(v, 6) for k, v in ta.period_returns(c).items()}
        maf = ta.moving_average_frame(c).iloc[-1]
        out["moving_avgs"] = {
            k: (round(float(maf[k]), 4) if pd.notna(maf[k]) else None)
            for k in maf.index
            if k != "close"
        }
        out["last_ma_cross"] = ta.last_ma_cross(c)
        out["rsi14"] = round(float(ta.rsi(c).iloc[-1]), 2) if len(c) > 14 else None
        out["atr14"] = round(float(ta.atr(h, lo, c).iloc[-1]), 4) if len(c) > 14 else None
        out["ann_vol_1y"] = round(ta.ann_vol(c.tail(252)), 6)
        out["max_dd_1y"] = round(ta.max_drawdown(c.tail(252)), 6)
        out["cagr_period"] = round(ta.cagr(c), 6)
        out["dist_from_252d_high"] = round(ta.dist_from_high(c), 6)
        out["swing_levels"] = ta.swing_levels(h, lo, c)
        if "Volume" in hist.columns:
            cmf_s = ta.chaikin_money_flow(h, lo, c, hist["Volume"], window=20)
            out["cmf20"] = (
                round(float(cmf_s.dropna().iloc[-1]), 4) if not cmf_s.dropna().empty else None
            )

    # ---- fund facts (current snapshot only; omitted for point-in-time reads)
    if as_of is not None:
        out["fund"] = {"note": "holdings/AUM/sector mix skipped — no history for as_of reads"}
        return out
    try:
        info = tk.info
        out["fund"] = {
            "name": info.get("longName") or info.get("shortName"),
            "category": info.get("category"),
            "aum": info.get("totalAssets"),
            "expense_ratio": info.get("netExpenseRatio") or info.get("annualReportExpenseRatio"),
            "yield": info.get("yield"),
            "nav_price": info.get("navPrice"),
            "inception": info.get("fundInceptionDate"),
            "beta_3y": info.get("beta3Year"),
        }
    except Exception as e:  # noqa: BLE001
        out["fund"] = {"error": str(e)}

    # ---- holdings / weights
    fd = getattr(tk, "funds_data", None)
    if fd is not None:
        try:
            th = fd.top_holdings
            if isinstance(th, pd.DataFrame) and not th.empty:
                out["top_holdings"] = [
                    {
                        "symbol": idx,
                        "name": r.get("Name"),
                        "weight": round(float(r.get("Holding Percent", 0)), 6),
                    }
                    for idx, r in th.iterrows()
                ]
                w = th["Holding Percent"].astype(float)
                out["concentration"] = {
                    "top1": round(float(w.iloc[0]), 6),
                    "top5": round(float(w.head(5).sum()), 6),
                    "top10": round(float(w.head(10).sum()), 6),
                    "n_holdings_listed": int(len(w)),
                }
        except Exception as e:  # noqa: BLE001
            out["top_holdings_error"] = str(e)
        with contextlib.suppress(Exception):
            out["sector_weightings"] = {
                k: round(float(v), 6) for k, v in fd.sector_weightings.items() if v
            }
        with contextlib.suppress(Exception):
            ov = fd.fund_overview
            out.setdefault("fund", {}).update(
                {k: ov[k] for k in ("categoryName", "family", "legalType") if k in ov}
            )

    return out


def print_profile(p: dict) -> None:
    import json

    print(json.dumps(p, indent=2, default=str))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Deep raw profile of one or more ETFs.")
    p.add_argument("tickers", nargs="*", default=["URNM"])
    p.add_argument("--as-of", default=None, help="YYYY-MM-DD point-in-time cutoff")
    p.add_argument("--period", default="3y")
    a = p.parse_args()
    for tk in a.tickers or ["URNM"]:
        print("=" * 72)
        print_profile(profile(tk, period=a.period, as_of=a.as_of))
