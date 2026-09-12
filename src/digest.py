"""Compact, unambiguous renderings of the fact tables for an LLM to read.

A CSV pasted into a prompt is token-heavy and easy to misread. These helpers
produce a tight markdown table plus a legend that pins down units, so the model
never has to guess whether `ret_3m` is 12 or 0.12 or "12%".
"""

from __future__ import annotations

import pandas as pd

# Units / meaning per column. Key is an exact column name, or a `prefix*` glob.
# Keep in sync with collect.py.
METRIC_LEGEND: dict[str, str] = {
    "quote_date": "date of the last price bar used (YYYY-MM-DD)",
    "close": "last close, fund currency",
    "ret_*": "trailing total return, DECIMAL (0.12 = +12%); ret_ytd = year-to-date",
    "rs_*": "change in price/benchmark ratio over the window, decimal",
    "rrg_ratio": "RRG RS-Ratio, ~100-centred (>100 = outperforming benchmark trend)",
    "rrg_momentum": "RRG RS-Momentum, ~100-centred (>100 = RS-Ratio rising)",
    "rrg_quadrant": "leading | weakening | lagging | improving (geometric region only)",
    "close_over_sma*": "(close / SMA) - 1, decimal",
    "sma50_above_sma200": "boolean fact",
    "last_ma_cross_dir": "direction of the most recent 50/200 SMA cross: up | down | None",
    "last_ma_cross_days_since": "trading days since that cross",
    "rsi14": "Wilder RSI(14), 0-100",
    "atr14": "Average True Range(14), price units",
    "ann_vol_1y": "annualised stdev of daily returns, last 252d, decimal",
    "max_dd_1y": "worst peak-to-trough over last 252d, decimal (negative)",
    "cagr_period": "CAGR over the full pulled history, decimal",
    "dist_from_252d_high": "(close / 252d high) - 1, decimal (0 = at the high)",
    "sharpe_1y": "annualised Sharpe, last 252d, rf = run.yaml risk_free_annual",
    "sortino_1y": "annualised Sortino (downside deviation only), last 252d",
    "vol_ratio_21_252": "21d realised vol / 252d realised vol (>1 = livelier than its own norm)",
    "avg_dollar_vol_20d": "average daily dollar turnover, last 20 bars, USD",
    "dollar_vol_20d_vs_63d": "20d avg dollar volume vs 63d avg, decimal (participation trend)",
    "vol_last_vs_20d": "last bar's share volume vs its 20d average, decimal",
    "vol_20d_vs_252d": "20d avg share volume vs 252d average, decimal",
    "obv_trend_*": "OBV change over N days / (avg volume x N); >0 = volume skewed to up days. COMPARE the 10/21/63d windows — a sign flip from long to short means the long window is a STALE signal (old decline), not a current one",
    "atr_pct": "ATR(14) as a fraction of price (volatility per bar)",
    "cmf*": "Chaikin Money Flow over N days (-1.0 to 1.0; >0 = net buying accumulation / inflow, <0 = distribution / outflow)",
    "band_low_120d": "min price over last 120 bars",
    "band_high_120d": "max price over last 120 bars",
    "pivots_below": "mechanical swing pivot prices below the last close",
    "pivots_above": "mechanical swing pivot prices above the last close",
    "aum": "fund total assets, USD",
    "expense_ratio": "annual net expense ratio, decimal",
}


def _legend_for(cols: list[str]) -> dict[str, str]:
    hits: dict[str, str] = {}
    for key, text in METRIC_LEGEND.items():
        if key.endswith("*"):
            if any(c.startswith(key[:-1]) for c in cols):
                hits[key] = text
        elif key in cols:
            hits[key] = text
    return hits


_DEFAULT_COLS = [
    "name",
    "sub_sector",
    "group",
    "quote_date",
    "close",
    "ret_1m",
    "ret_3m",
    "ret_6m",
    "ret_12m",
    "rs_3m",
    "rs_6m",
    "rrg_ratio",
    "rrg_momentum",
    "rrg_quadrant",
    "close_over_sma200",
    "sma50_above_sma200",
    "rsi14",
    "dist_from_252d_high",
    "ann_vol_1y",
    "max_dd_1y",
    "sharpe_1y",
    "dollar_vol_20d_vs_63d",
    "obv_trend_21d",
    "obv_trend_63d",
]

_PCT_COLS = {
    "ret_1w",
    "ret_1m",
    "ret_3m",
    "ret_6m",
    "ret_12m",
    "ret_ytd",
    "rs_1m",
    "rs_3m",
    "rs_6m",
    "rs_12m",
    "close_over_sma20",
    "close_over_sma50",
    "close_over_sma100",
    "close_over_sma200",
    "ann_vol_1y",
    "max_dd_1y",
    "cagr_period",
    "dist_from_252d_high",
    "expense_ratio",
    "dollar_vol_20d_vs_63d",
    "vol_last_vs_20d",
    "vol_20d_vs_252d",
    "atr_pct",
}


def _fmt(col: str, v) -> str:
    if pd.isna(v):
        return ""
    if col in _PCT_COLS:
        return f"{v * 100:+.1f}%"
    if col == "aum" and isinstance(v, int | float):
        return f"{v / 1e9:.2f}B"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def facts_digest(df: pd.DataFrame, cols: list[str] | None = None, legend: bool = True) -> str:
    """Markdown table of the fact frame, percent-formatted, plus a units legend."""
    cols = [c for c in (cols or _DEFAULT_COLS) if c in df.columns]
    lines = ["| ticker | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for tk, row in df.iterrows():
        lines.append("| " + tk + " | " + " | ".join(_fmt(c, row[c]) for c in cols) + " |")
    out = "\n".join(lines)
    if legend:
        used = _legend_for(cols)
        out += "\n\n**Legend** (all returns/ratios are decimals unless shown as %):\n"
        out += "\n".join(f"- `{k}` — {v}" for k, v in used.items())
    return out


def macro_digest(snap: pd.DataFrame) -> str:
    """Markdown for a macro.snapshot() frame + its computed spreads."""
    cols = [c for c in ("desc", "last", "chg_1w", "chg_1m", "chg_3m", "as_of") if c in snap.columns]
    lines = ["| proxy | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for px, row in snap.iterrows():
        lines.append("| " + px + " | " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
    out = "\n".join(lines)
    ratios = snap.attrs.get("computed_ratios", {})
    if ratios:
        out += "\n\n**Computed spreads/ratios** (arithmetic, not signals):\n"
        out += "\n".join(f"- {k} = {v}" for k, v in ratios.items())
    return out
