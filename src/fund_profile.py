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

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))
sys.path.insert(0, str(_ROOT / "src"))
import analytics as ta  # noqa: E402
import yfretry  # noqa: E402


def _fund_info(info: dict) -> dict:
    """Fund-level fields from yfinance `.info`. Facts; strings in numeric fields -> None."""
    from fundamentals import _num  # local: fundamentals imports this module

    return {
        "name": info.get("longName") or info.get("shortName"),
        "category": info.get("category"),
        "aum": _num(info.get("totalAssets")),
        "expense_ratio": _num(info.get("netExpenseRatio")),  # percent points, see collect
        "yield": _num(info.get("yield")),
        "nav_price": _num(info.get("navPrice")),
        "inception": info.get("fundInceptionDate"),
        "beta_3y": _num(info.get("beta3Year")),
    }


def profile(
    ticker: str,
    period: str = "3y",
    *,
    as_of: str | None = None,
    with_prices: bool = True,
) -> dict:
    """Deep read of one fund. `as_of` (YYYY-MM-DD) gates the price history to that
    date before any calculation; holdings / AUM / sector mix are always current
    (yfinance keeps no history for them) and are skipped when `as_of` is set."""
    tk = yf.Ticker(ticker)
    out: dict[str, object] = {"ticker": ticker, "as_of": as_of}

    # ---- prices + indicator values (numbers only)
    if with_prices:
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
                from etf_universe import CMF_WINDOWS

                cmf_facts = ta.chaikin_money_flow_multi(
                    h, lo, c, hist["Volume"], windows=CMF_WINDOWS
                )
                out.update({k: (v if pd.notna(v) else None) for k, v in cmf_facts.items()})

            # Macro factor betas (1y trailing)
            try:
                from etf_universe import MACRO_FACTOR_DIFF, MACRO_FACTORS

                if MACRO_FACTORS:
                    f_ticks = list(MACRO_FACTORS.values())
                    raw_f = yf.download(
                        f_ticks,
                        period=period,
                        interval="1d",
                        auto_adjust=True,
                        group_by="ticker",
                        threads=True,
                        progress=False,
                    )
                    f_dict = {}
                    for fname, ftick in MACRO_FACTORS.items():
                        if isinstance(raw_f.columns, pd.MultiIndex):
                            if ftick in raw_f.columns.get_level_values(0):
                                f_dict[fname] = ta.as_of(raw_f[ftick]["Close"].dropna(), as_of)
                        elif "Close" in raw_f.columns:
                            f_dict[fname] = ta.as_of(raw_f["Close"].dropna(), as_of)
                    if f_dict:
                        f_df = pd.DataFrame(f_dict).dropna()
                        out["macro_betas"] = ta.macro_beta_decomposition(
                            c, f_df, window=252, diff_cols=MACRO_FACTOR_DIFF
                        )
            except Exception:
                pass

    # ---- fund facts (current snapshot only; omitted for point-in-time reads)
    if as_of is not None:
        try:
            import fundamentals as fu

            snapshot = fu.load_snapshot(as_of)
            if snapshot is not None:
                _, cons_df, snap_date = snapshot
                if not cons_df.empty and "etf" in cons_df.columns:
                    fund_cons = cons_df[cons_df["etf"] == ticker]
                    if not fund_cons.empty:
                        out["top_holdings"] = [
                            {
                                "symbol": r.get("symbol"),
                                "name": r.get("holding"),
                                "weight": round(float(r.get("weight", 0)), 6),
                            }
                            for _, r in fund_cons.iterrows()
                        ]
                        w = fund_cons["weight"].astype(float)
                        out["concentration"] = {
                            "top1": round(float(w.iloc[0]), 6),
                            "top5": round(float(w.head(5).sum()), 6),
                            "top10": round(float(w.head(10).sum()), 6),
                            "n_holdings_listed": int(len(w)),
                        }
                        out["fund"] = {
                            "note": f"holdings loaded from historical snapshot {snap_date} (as_of={as_of})"
                        }
                        return out
        except Exception:
            pass

        out["fund"] = {"note": "holdings/AUM/sector mix skipped — no history for as_of reads"}
        return out
    try:
        out["fund"] = _fund_info(yfretry.call(lambda: tk.info))
    except Exception as e:  # noqa: BLE001
        out["fund"] = {"error": str(e)}

    # ---- holdings / weights
    fd = getattr(tk, "funds_data", None)
    if fd is not None:
        try:
            # None = yfinance swallowed an error (often a 429); empty = no holdings
            th = yfretry.call(lambda: fd.top_holdings, retry_if=lambda r: r is None)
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
    p.add_argument(
        "--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD point-in-time cutoff"
    )
    p.add_argument("--period", default="3y")
    a = p.parse_args()
    for tk in a.tickers or ["URNM"]:
        print("=" * 72)
        print_profile(profile(tk, period=a.period, as_of=a.as_of))
