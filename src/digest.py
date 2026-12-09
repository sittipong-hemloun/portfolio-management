"""Compact, unambiguous renderings of the fact tables for an LLM to read.

A CSV pasted into a prompt is token-heavy and easy to misread. These helpers
produce a tight markdown table plus a legend that pins down units, so the model
never has to guess whether `ret_3m` is 12 or 0.12 or "12%".
"""

from __future__ import annotations

import pandas as pd

# Units / meaning per column. Key is an exact column name, a `prefix*` glob or a
# `*suffix` glob. Covers facts.csv, fundamentals.csv and constituents.csv;
# tests/test_digest.py fails when a pipeline column has no entry.
METRIC_LEGEND: dict[str, str] = {
    # ---- identity / tags (config/watchlist.yaml, not computed)
    "name": "fund name (watchlist tag)",
    "sub_sector": "your sub-sector tag from config/watchlist.yaml (not computed)",
    "group": "your group tag from config/watchlist.yaml (not computed)",
    "benchmark": "ETF that rs_* and rrg_* are measured against (watchlist tag)",
    "error": "why a row has no metrics: no_price_data | no_data_as_of (facts), no_holdings (fundamentals)",
    "facts_error": "yfinance error text from the fund-facts call; those columns are empty",
    # ---- price / trend / momentum (facts.csv)
    "facts_method": "formula version of the row: v3 (current; macro betas on 10Y yield CHANGES) | v2 (2026-10-05; ret_ytd from prior-year close, Sortino over target downside deviation) | v1 (packs up to 2026-10-02). ret_ytd / sortino_1y are comparable from v2 on, beta_* / macro_r2_1y from v3 on",
    "quote_date": "date of the last price bar used (YYYY-MM-DD)",
    "close": "last close, fund currency",
    "ret_*": "trailing total return, DECIMAL (0.12 = +12%); ret_ytd = since the prior year's last close (first close for a fund listed this year)",
    "rs_*": "change in price/benchmark ratio over the window, decimal",
    "ret_12_1": "12-1 momentum: return from 252 bars ago to 21 bars ago (skips the latest month, the standard formation window in momentum research), DECIMAL",
    "ret_12_1_over_vol": "ret_12_1 / annualised vol of daily returns over the same window: momentum per unit of risk, a plain RATIO (not a percent)",
    "fip_id_12_1": "information discreteness over the 12-1 window (Da, Gurun & Warachka 2014): sign(ret_12_1) x (share of down days - share of up days), -1..1. NEGATIVE = the move came continuously (many small days its way); POSITIVE = it came from a few large days",
    "nearest_fund_1y": "the OTHER watchlist fund whose daily returns correlate most with this one over the last 252 bars (full matrix: correlation_1y.csv)",
    "nearest_fund_corr_1y": "that correlation, -1..1. ~0.9+ means the two are close to one bet",
    "rrg_ratio": "RRG RS-Ratio, ~100-centred (>100 = outperforming benchmark trend)",
    "rrg_momentum": "RRG RS-Momentum, ~100-centred (>100 = RS-Ratio rising)",
    "rrg_quadrant": "leading | weakening | lagging | improving (geometric region only)",
    "close_over_sma*": "(close / SMA) - 1, decimal",
    "sma*": "simple moving average of close over N bars (sma200 = 200 bars), price units",
    "sma50_above_sma200": "boolean fact",
    "last_ma_cross_date": "date of the most recent 50/200 SMA cross (YYYY-MM-DD); empty if none",
    "last_ma_cross_dir": "direction of the most recent 50/200 SMA cross: up | down | None",
    "last_ma_cross_days_since": "trading days since that cross",
    "rsi14": "Wilder RSI(14), 0-100",
    "atr14": "Average True Range(14), price units",
    "chandelier_stop": "trailing reference level, price units: highest high of the last 22 bars - 3 x ATR(22) (run.yaml `chandelier`). A close below it = the fund gave back 3 ATRs from its recent high. A fact, not a stop the owner set",
    "ann_vol_1y": "annualised stdev of daily returns, last 252d, decimal",
    "max_dd_1y": "worst peak-to-trough over last 252d, decimal (negative)",
    "cagr_period": "CAGR over the full pulled history, decimal",
    "dist_from_252d_high": "(close / 252d high) - 1, decimal (0 = at the high)",
    "sharpe_1y": "annualised Sharpe, last 252d, rf = run.yaml risk_free_annual",
    "sortino_1y": "annualised Sortino, last 252d: mean excess / sqrt(mean(min(excess,0)^2)) over all days, rf = run.yaml risk_free_annual",
    "vol_ratio_21_252": "21d realised vol / 252d realised vol (>1 = livelier than its own norm)",
    "avg_dollar_vol_20d": "average daily dollar turnover, last 20 bars, USD",
    "dollar_vol_20d_vs_63d": "20d avg dollar volume vs 63d avg, decimal (participation trend)",
    "vol_last_vs_20d": "last bar's share volume vs its 20d average, decimal",
    "vol_20d_vs_252d": "20d avg share volume vs 252d average, decimal",
    "obv_trend_*": "OBV change over N days / (avg volume x N); >0 = volume skewed to up days. COMPARE the 10/21/63d windows — a sign flip from long to short means the long window is a STALE signal (old decline), not a current one",
    "atr_pct": "ATR(14) as a fraction of price (volatility per bar)",
    "cmf*": "Chaikin Money Flow over N days (-1.0 to 1.0; >0 = net buying accumulation / inflow, <0 = distribution / outflow)",
    "cmf_delta_*": "spread of short CMF minus long CMF (>0 = accelerating net inflow / positive inflection)",
    "beta_tnx*": "ETF daily return per +1.00 percentage-point (100bp) rise in the US 10Y yield (^TNX first differences), 252d, jointly with DXY and WTI: -0.13 = -13% per +100bp. v1/v2 packs used % changes of the yield level — not comparable",
    "beta_dxy*": "ETF daily return per +1% in the US Dollar Index (DX-Y.NYB), 252d, jointly with the 10Y yield and WTI",
    "beta_wti*": "ETF daily return per +1% in WTI crude (CL=F front month), 252d, jointly with the 10Y yield and DXY",
    "*_tstat": "beta / its heteroskedasticity-robust (HC1) standard error: standard errors from zero. |t| under ~2 means the beta cannot be told apart from zero over this window (conventional 95% level)",
    "macro_r2*": "share (0-1) of the ETF's daily return variance explained jointly by the 10Y yield, DXY and WTI over 252d",
    # ---- leveraged / inverse funds (rows with a watchlist `leverage` tag only)
    "letf_leverage": "daily leverage multiple from the watchlist `leverage` tag (2 = 2x daily reset, -1 = inverse); a tag, not computed",
    "letf_underlying": "ticker the fund's daily target is measured against (watchlist `underlying` tag; may be a PROXY for the fund's own index). Empty = no single-ticker underlying",
    "letf_beta_1y": "OLS slope of the fund's daily return on the underlying's daily return, 252d (close to the leverage multiple when it tracks)",
    "letf_var_drag_1y": "-L(L-1)/2 x annualised variance of the underlying's daily returns, 252d: LOG return per year the daily reset gives up to volatility, decimal (-0.25 = -25%/yr). With no underlying, the fund's own variance / L^2 stands in",
    "letf_vs_lx_*": "fund return minus leverage x the underlying's return over the window, decimal. = letf_path_* + letf_cost_*",
    "letf_path_*": "ideal daily-reset return (compounded 1 + L x daily underlying return, no costs) minus leverage x the underlying's return, decimal: the volatility / path effect alone (negative in choppy markets, can be positive in a steady trend)",
    "letf_cost_*": "fund return minus the ideal daily-reset return, decimal: fees, swap financing, index mismatch and tracking error together. Can be POSITIVE for an inverse fund, which earns interest on its collateral",
    "band_low_120d": "min price over last 120 bars",
    "band_high_120d": "max price over last 120 bars",
    "pivots_below": "mechanical swing pivot prices below the last close",
    "pivots_above": "mechanical swing pivot prices above the last close",
    # ---- fund facts (yfinance snapshot TODAY; skipped for --as-of runs)
    "price": "last price from yfinance fast_info; can be newer than `close` (the daily bar)",
    "yr_high": "52-week high from yfinance fast_info, price units",
    "yr_low": "52-week low from yfinance fast_info, price units",
    "aum": "fund total assets, USD",
    "expense_ratio": "annual net expense ratio in PERCENT points as yfinance reports it (0.75 = 0.75%/yr), NOT a decimal",
    "category": "yfinance fund category (vendor text, not computed)",
    "yield": "trailing distribution yield, decimal (0.016 = 1.6%)",
    "nav_price": "net asset value per share as reported via yfinance, fund currency; no NAV date is recorded (latest struck NAV, i.e. the `quote_date` session). Compare it with `close`, never with the live `price`",
    # ---- constituent roll-up (fundamentals.csv). Holdings = yfinance top_holdings
    # (usually the top 10), so every figure describes that slice, not the whole fund.
    "rollup_method": "how multiples were aggregated: v2-harmonic (current) | v1-arithmetic (older packs). Never compare values across methods",
    "n_holdings": "number of listed holdings the roll-up is built from",
    "weight_covered": "fraction of the FUND held by the listed holdings (0.43 = 43%)",
    "flow_*": "flows.csv: the quarter end the SEC N-PORT figures are for (report_date), when it was filed, months of the three with a net inflow",
    "net_flow_*": "flows.csv: sales minus redemptions over the filing's quarter (3m) or its last month, in USD or as a decimal of net assets (pct). One to five months old",
    "net_assets_usd": "flows.csv: the fund's net assets at the filing's quarter end",
    "n_holdings_filed": "flows.csv: positions listed in the filing (all asset types)",
    "rec_*": "analyst_trends.csv: analysts' ratings on the fund's holdings, 5 = strong buy .. 1 = strong sell. chg_3m_wt = weighted change over ~3 months (the signal), up/down_share = weight upgraded / downgraded, score_wt = level (context only), cov = weight described, n = holdings with a rating",
    "fmp_rec_*": "fmp_ratings.csv: the rec_* measure from FMP's monthly analyst rating counts (grades-historical), US holdings only, every one in one run; fmp_rec_month = newest month used. A point-in-time pack reads only months that ended before the cutoff (a month's row may change until it ends); the counts are FMP's history as it stands today, not a vintage. Finnhub (rec_*) and FMP count analysts differently: compare directions, not levels",
    "ccy_mismatch_weight": "fund weight in listed holdings whose quote and reporting currencies differ; excluded from ps/pb/ev_ebitda",
    # yfinance blanks filled from FMP (fundamentals._fill). Before the plain prefixes so
    # column_help finds these first; the yfinance roll-ups (*_wt, *_cov) are unchanged
    "*_fill_wt": "like *_wt, with FMP's TTM figure (fmp_* in constituents.csv) standing in where yfinance has no usable value: blank, P/E below 1, or a currency mismatch (FMP converts the statements, so a mismatched holding counts here). ROE is filled only over a book known to be positive (a loss over negative equity shows as a positive ROE). EV/EBITDA only for a holding yfinance has no figures for at all (it leaves lenders blank on purpose; FMP reports one). US holdings only; today's figures, so absent from point-in-time packs built before FMP was read",
    "*_fill_med": "unweighted median over the same holdings as *_fill_wt",
    "*_fill_cov": "share of the LISTED holdings' weight with a valid value after the FMP fill; minus *_cov = what FMP added",
    "fwd_pe*": "forward P/E (price / forward EPS) of the holdings",
    "trail_pe*": "trailing P/E (price / TTM EPS) of the holdings",
    "pb*": "price / book of the holdings",
    "ps*": "price / TTM sales of the holdings",
    "ev_ebitda*": "enterprise value / EBITDA of the holdings",
    "net_margin*": "net income / revenue, decimal",
    "gross_margin*": "gross profit / revenue, decimal",
    "rev_growth*": "revenue growth, most recent quarter vs a year earlier (yfinance revenueGrowth; not TTM), decimal",
    "earnings_growth*": "earnings growth, most recent quarter vs a year earlier (yfinance earningsGrowth; not TTM), decimal",
    "roe*": "return on equity, decimal",
    "*_wt": "weight-averaged over holdings with a valid value: HARMONIC mean for multiples (P/E, P/B, P/S, EV/EBITDA), arithmetic for growth, margins, ROE — for growth and ROE one small-base or negative-equity holding can define it; read *_lookthru",
    "*_lookthru": "growth / ROE of what the fund OWNS (w/ps of sales, w/trail_pe of earnings, w*net_margin/ps of income, w/pb of book), summed: growth = sum(owned now)/sum(owned a year ago) - 1, i.e. growth weighted by owned PRIOR size, so a tiny base cannot dominate. earnings_growth only over holdings with positive earnings now and a year ago; ROE keeps loss-makers, drops negative book (pb_nonpos). Revenue and ROE drop currency-mismatched holdings (their ps/pb mix currencies); earnings keeps them, as the P/E roll-up does. One-off quarters (NTNX EPS +3,100%) still pass through — compare with *_med",
    "*_med": "unweighted median over the same holdings as *_wt",
    "*_cov": "share of the LISTED holdings' weight that has a valid value (not a share of the fund)",
    "*_nonpos": "COUNT of holdings with a zero/negative multiple (loss-makers), excluded from *_wt and *_med",
    "*_nonpos_weight": "fund weight of those zero/negative-multiple holdings — read next to *_wt, which describes only the profitable rest",
    "*_invalid": "COUNT of holdings excluded as data errors: P/E below 1, or a currency mismatch for ps/pb/ev_ebitda",
    # analyst consensus (yfinance earningsTrend). TODAY's consensus, no history:
    # --as-of packs carry it only from the snapshot's constituents.csv
    "est_rev_growth_*": "analyst consensus revenue growth, decimal: 0y = current fiscal year vs last FY actual, 1y = next FY vs current-FY consensus. Holdings with no analysts or a zero base excluded. _lookthru weights each by owned TTM sales (w/ps; currency-mismatched holdings dropped), so a tiny base cannot dominate; _med/_cov cover every holding with a consensus",
    "est_eps_1y": "holding's consensus EPS for the next fiscal year, today, estimate currency",
    "est_eps_1y_90d": "the same next-FY EPS consensus as it stood 90 days ago",
    "est_eps_up30_1y": "count of analysts who RAISED the holding's next-FY EPS estimate in the last 30 days",
    "est_eps_down30_1y": "count of analysts who CUT the holding's next-FY EPS estimate in the last 30 days",
    "est_eps_up30_1y_n": "est_eps_up30_1y summed over the listed holdings (analyst revisions, not holdings)",
    "est_eps_down30_1y_n": "est_eps_down30_1y summed over the listed holdings (analyst revisions, not holdings)",
    "est_eps_up90_1y_share": "share of the covered weight whose next-FY EPS consensus is HIGHER than 90 days ago (by direction, so loss-makers count)",
    "est_eps_down90_1y_share": "share of the covered weight whose next-FY EPS consensus is LOWER than 90 days ago; up + down < 1 when some are unchanged",
    "est_eps_rev90_1y_med": "median % change of next-FY EPS consensus over 90 days, holdings with positive EPS 90 days ago, decimal",
    "est_eps_rev90_1y_cov": "share of the listed holdings' weight with an EPS consensus now and 90 days ago",
    "profitable_weight": "fund weight in listed holdings with net margin > 0",
    "profitable_share_of_covered": "profitable_weight / weight of holdings with a known net margin (0-1)",
    "n_profitable": "count of listed holdings with net margin > 0",
    "fwd_over_trail_pe": "harmonic forward P/E / harmonic trailing P/E over the SAME holdings (<1 = EPS expected to rise)",
    "fwd_over_trail_cov": "share of the listed holdings' weight in that matched set",
    "top1_weight": "fund weight of the largest listed holding",
    "top3_weight": "fund weight of the three largest listed holdings",
    # ---- holding rows (constituents.csv)
    "etf": "fund the holding belongs to",
    "symbol": "holding ticker as resolved for yfinance",
    "holding": "holding name",
    "weight": "holding's weight in the fund, decimal",
    "market_cap": "holding market cap, quote currency",
    "revenue": "holding TTM revenue, reporting currency",
    "currency": "holding quote currency",
    "financial_currency": "holding reporting currency",
    "ccy_mismatch": "boolean: currency != financial_currency",
    "fmp_*": "constituents.csv: the holding's trailing-twelve-month figure from FMP (fmp_trail_pe, fmp_ps, fmp_pb, fmp_ev_ebitda as multiples; fmp_net_margin, fmp_gross_margin, fmp_roe as decimals), today. Asked only for US holdings where yfinance has no usable value in that endpoint's fields, so blank for most rows; FMP converts a foreign filer's statements to the quote currency",
    # ---- pillar_check.csv (make pillar-check) columns added 2026-12-07
    "n_closes": "pillar_check: completed daily closes of the fund's own history the trend rules could read",
    "trend_src": "pillar_check: what the SMA200 / rel-vs-QQQ kill-switch rules read: own | proxy:<name> (values in *_proxy, e.g. DRAM -> MEM 3-maker basket net of 0.65%/yr) | short_history (not evaluated, see unknown_flags); a +short_history suffix means part of it",
    "close_vs_sma200_proxy": "pillar_check: close / 200-day mean - 1 of the labelled proxy, filled only where the fund's own history is under 200 closes (decimal)",
    "rel_12m_vs_qqq_proxy": "pillar_check: proxy's 252-day return relative to QQQ ((1+r)/(1+r_QQQ) - 1), filled only where the fund's own history is too short (decimal)",
    "rel_24m_vs_qqq_proxy": "pillar_check: proxy's 504-day return relative to QQQ ((1+r)/(1+r_QQQ) - 1), filled only where the fund's own history is too short (decimal)",
    "unknown_flags": "pillar_check: kill-switch rules that could not be evaluated (UNKNOWN: short_history ...); none = every rule had an input",
}


def _legend_for(cols: list[str]) -> dict[str, str]:
    hits: dict[str, str] = {}
    for key, text in METRIC_LEGEND.items():
        if key.endswith("*"):
            if any(c.startswith(key[:-1]) for c in cols):
                hits[key] = text
        elif key.startswith("*"):
            if any(c.endswith(key[1:]) for c in cols):
                hits[key] = text
        elif key in cols:
            hits[key] = text
    return hits


def column_help(col: str) -> str | None:
    """Units/meaning of one column from METRIC_LEGEND, exact key first; None if unexplained."""
    hits = _legend_for([col])
    return hits.get(col) or next(iter(hits.values()), None)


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
    "ret_12_1",
    "fip_id_12_1",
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
    "cmf20",
    "cmf_delta_10_60",
    "nearest_fund_1y",
    "nearest_fund_corr_1y",
]

_PCT_COLS = {
    "ret_1w",
    "ret_1m",
    "ret_3m",
    "ret_6m",
    "ret_12m",
    "ret_ytd",
    "ret_12_1",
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
    "dollar_vol_20d_vs_63d",
    "vol_last_vs_20d",
    "vol_20d_vs_252d",
    "atr_pct",
    "letf_var_drag_1y",
}
# Per-window LETF decimals; the windows come from run.yaml `letf_windows`.
_PCT_PREFIXES = ("letf_vs_lx_", "letf_path_", "letf_cost_")


def is_pct_col(col: str) -> bool:
    """True when `col` holds a DECIMAL fraction that is shown as a percent (0.12 -> +12%)."""
    return col in _PCT_COLS or col.startswith(_PCT_PREFIXES)


def _fmt(col: str, v) -> str:
    if pd.isna(v):
        return ""
    if is_pct_col(col):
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


def frame_md(df: pd.DataFrame, digits: int = 4) -> str:
    """Plain markdown table of any frame, index first, floats rounded. No legend."""
    label = df.index.name or ""
    cols = [str(c) for c in df.columns]
    lines = [f"| {label} | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.astype(object).iterrows():  # object keeps ints as ints
        cells = [
            "" if pd.isna(v) else f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row
        ]
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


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
