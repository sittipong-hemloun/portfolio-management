"""Business-demand layer: constituent-level fundamentals rolled up per ETF.

This is the module to reach for when the question is "is the underlying industry
actually growing?" rather than "what is the price doing?". It reads each fund's
top holdings and aggregates their fundamentals two ways:

  weighted  — holding-weight weighted, the economically correct roll-up
  median    — robust to one pre-revenue name blowing up the average

Always read BOTH. A weighted P/S of 139x next to a median of 16x means the
weighted figure is describing two outliers, not the basket (this exact case
occurs in ARKG: Absci ~958x and CRISPR ~417x drag the mean).

Facts only — no scoring, no ranking, no "cheap/expensive" verdict. Coverage is
reported explicitly so you can see how much of the fund the numbers describe.

    from fundamentals import fund_fundamentals, fundamentals_table
    df = fundamentals_table(["GDXJ", "COPX", "ARKG"])
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "config"))

import fund_profile  # noqa: E402

# yfinance .info keys -> our column names. All are point-in-time "today" values;
# yfinance exposes no history for them, so these cannot be pulled as-of a past date.
_FIELDS = {
    "forwardPE": "fwd_pe",
    "trailingPE": "trail_pe",
    "priceToBook": "pb",
    "enterpriseToEbitda": "ev_ebitda",
    "priceToSalesTrailing12Months": "ps",
    "profitMargins": "net_margin",
    "grossMargins": "gross_margin",
    "revenueGrowth": "rev_growth",
    "earningsGrowth": "earnings_growth",
    "returnOnEquity": "roe",
    "marketCap": "market_cap",
    "totalRevenue": "revenue",
}


def _num(x):
    """yfinance occasionally returns strings/dicts in numeric fields."""
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _candidate_symbols(symbol: str, name: str | None = None) -> list[str]:
    """Generate Yahoo Finance-compatible candidate symbols for ETF top holdings."""
    cands: list[str] = []
    name_lower = (name or "").lower()

    # 1. Hong Kong: numeric codes (e.g. '00916' -> '0916.HK', '01211' -> '1211.HK')
    if symbol.isdigit():
        if len(symbol) == 5 and symbol.startswith("0"):
            cands.append(f"{symbol[1:]}.HK")
        elif len(symbol) == 4:
            cands.append(f"{symbol}.HK")

    # 2. Nordic / Swedish shares with spaces (e.g. 'SCA B' -> 'SCA-B.ST')
    if " " in symbol:
        cands.append(symbol.replace(" ", "-") + ".ST")
        cands.append(symbol.replace(" ", "-"))

    # 3. Brazil B3 (e.g. 'KLBN11' -> 'KLBN11.SA')
    if (
        not symbol.endswith(".SA")
        and len(symbol) in (5, 6)
        and symbol[:4].isalpha()
        and symbol[4:].isdigit()
    ):
        cands.append(f"{symbol}.SA")

    # 4. Australia CDI (e.g. 'LNW' with 'Chess Depository Interest' in name -> 'LNW.AX')
    if ("chess depository" in name_lower or "cdi" in name_lower) and not symbol.endswith(".AX"):
        cands.append(f"{symbol}.AX")

    # 5. Specific cross-listed GDRs
    if symbol == "KAP":
        cands.append("KAP.IL")
        cands.append("KAP.L")

    # 6. South Korea: yfinance ETF top_holdings reports .KQ (KOSDAQ) even for KOSPI large caps.
    # In Yahoo Finance, .KQ often has no financials while .KS (KOSPI) has full data.
    if symbol.endswith(".KQ"):
        cands.append(symbol[:-3] + ".KS")

    # Always include original symbol as fallback
    cands.append(symbol)
    return list(dict.fromkeys(cands))


def constituents(ticker: str) -> pd.DataFrame:
    """Top holdings of `ticker` with each one's fundamentals. One row per holding."""
    prof = fund_profile.profile(ticker)
    rows = []
    for h in prof.get("top_holdings", []):
        row = {
            "etf": ticker,
            "symbol": h["symbol"],
            "weight": float(h["weight"]),
            "holding": h.get("name"),
        }
        info = None
        last_err = None
        for cand in _candidate_symbols(h["symbol"], h.get("name")):
            try:
                ci = yf.Ticker(cand).info
                if ci and any(
                    ci.get(k) is not None
                    for k in (
                        "marketCap",
                        "forwardPE",
                        "totalRevenue",
                        "trailingPE",
                        "currentPrice",
                    )
                ):
                    info = ci
                    row["symbol"] = cand
                    break
            except Exception as e:  # noqa: BLE001 - try next candidate
                last_err = e

        if info:
            for k, col in _FIELDS.items():
                row[col] = _num(info.get(k))
        elif last_err is not None:
            row["error"] = str(last_err)[:80]
        rows.append(row)
    return pd.DataFrame(rows)


# Ratios where a negative value means "no earnings", NOT "cheap". Averaging a
# negative P/E with positive ones is meaningless and produces absurdly low or
# negative aggregates — XME once rolled up to a 3.5x forward P/E because one
# pre-revenue holding carried fwd_pe = -137.8. These are aggregated over positive
# values only, and the count of excluded holdings is reported as `<col>_nonpos`.
_POSITIVE_ONLY = {"fwd_pe", "trail_pe", "ps", "pb", "ev_ebitda"}


def _rollup(d: pd.DataFrame, col: str) -> dict:
    """Weighted mean, median and coverage for one column.

    For valuation ratios (see `_POSITIVE_ONLY`) non-positive values are excluded
    from the aggregate and counted separately — a loss-making holding has no
    meaningful P/E, and letting it into the mean corrupts the whole figure.
    """
    if col not in d.columns:
        return {}
    sub = d[[col, "weight"]].dropna()
    total_w = float(d["weight"].sum())
    out: dict[str, float] = {}

    if col in _POSITIVE_ONLY:
        nonpos = sub[sub[col] <= 0]
        out[f"{col}_nonpos"] = int(len(nonpos))
        out[f"{col}_nonpos_weight"] = round(float(nonpos["weight"].sum()), 4)
        sub = sub[sub[col] > 0]

    if sub.empty or total_w == 0:
        out.update({f"{col}_wt": np.nan, f"{col}_med": np.nan, f"{col}_cov": 0.0})
        return out

    w = float(sub["weight"].sum())
    out.update(
        {
            f"{col}_wt": round(float((sub[col] * sub["weight"]).sum() / w), 4),
            f"{col}_med": round(float(sub[col].median()), 4),
            f"{col}_cov": round(w / total_w, 3),
        }
    )
    return out


def fund_fundamentals(ticker: str, cons: pd.DataFrame | None = None) -> dict:
    """Roll a fund's constituent fundamentals up to fund level. Facts only."""
    if cons is None:
        d = constituents(ticker)
    elif "etf" in cons.columns:
        d = cons[cons["etf"] == ticker]
    else:
        d = cons  # already filtered, or empty
    out: dict[str, object] = {"etf": ticker, "n_holdings": int(len(d))}
    if d.empty or "weight" not in d.columns:
        out["error"] = "no_holdings"
        return out

    out["weight_covered"] = round(float(d["weight"].sum()), 3)
    for col in (
        "fwd_pe",
        "trail_pe",
        "pb",
        "ev_ebitda",
        "ps",
        "net_margin",
        "gross_margin",
        "rev_growth",
        "earnings_growth",
        "roe",
    ):
        out.update(_rollup(d, col))

    # Share of the basket that actually earns money — the single most useful
    # quality read for a thematic fund, and invisible in any headline multiple.
    if "net_margin" in d.columns:
        known = d[d["net_margin"].notna()]
        if not known.empty:
            prof_w = float(known[known["net_margin"] > 0]["weight"].sum())
            out["profitable_weight"] = round(prof_w, 4)
            out["profitable_share_of_covered"] = round(prof_w / float(known["weight"].sum()), 3)
            out["n_profitable"] = int((known["net_margin"] > 0).sum())

    # Forward vs trailing P/E: <1 means the market expects earnings to GROW.
    fwd, trail = out.get("fwd_pe_wt"), out.get("trail_pe_wt")
    if fwd and trail and fwd > 0 and trail > 0:
        out["fwd_over_trail_pe"] = round(fwd / trail, 3)

    # Concentration — how much of the "fund" is really a single stock.
    w = d["weight"].sort_values(ascending=False)
    out["top1_weight"] = round(float(w.iloc[0]), 4)
    out["top3_weight"] = round(float(w.head(3).sum()), 4)
    return out


def fundamentals_table(tickers: list[str], with_constituents: bool = False):
    """Fund-level fundamentals for several ETFs. Rows sorted by ticker (no ranking)."""
    cons = pd.concat([constituents(t) for t in tickers], ignore_index=True)
    rows = [fund_fundamentals(t, cons=cons) for t in tickers]
    df = pd.DataFrame(rows).set_index("etf").sort_index()
    return (df, cons) if with_constituents else df


# Columns worth printing by default — growth and quality first, price last,
# because business demand is the question this module exists to answer.
SUMMARY_COLS = [
    "rev_growth_wt",
    "rev_growth_med",
    "earnings_growth_wt",
    "net_margin_wt",
    "gross_margin_wt",
    "roe_wt",
    "profitable_weight",
    "n_profitable",
    "n_holdings",
    "fwd_pe_wt",
    "trail_pe_wt",
    "fwd_over_trail_pe",
    "ev_ebitda_wt",
    "ps_wt",
    "ps_med",
    "pb_wt",
    "fwd_pe_nonpos",
    "fwd_pe_nonpos_weight",
    "top1_weight",
    "top3_weight",
    "weight_covered",
]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Constituent-weighted fundamentals per ETF.")
    p.add_argument("tickers", nargs="+")
    p.add_argument("--constituents", action="store_true", help="also dump the holding-level rows")
    p.add_argument("--out", default=None, help="write the fund-level table to this CSV")
    a = p.parse_args()

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 60)
    df, cons = fundamentals_table(a.tickers, with_constituents=True)
    cols = [c for c in SUMMARY_COLS if c in df.columns]
    print(df[cols].to_string())
    if a.constituents:
        print("\n--- constituents ---")
        print(cons.to_string(index=False))
    if a.out:
        df.to_csv(a.out)
        print(f"\nwrote {a.out}")
