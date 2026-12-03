"""Business-demand layer: constituent-level fundamentals rolled up per ETF.

This is the module to reach for when the question is "is the underlying industry
actually growing?" rather than "what is the price doing?". It reads each fund's
top holdings and aggregates their fundamentals two ways:

  weighted  — holding-weight weighted. Growth, margins and ROE use the
              arithmetic mean; multiples (P/E, P/S, P/B, EV/EBITDA) use the
              harmonic mean, as index providers do. Averaging multiples
              arithmetically let one 900x holding define the fund (v1 put
              ARKG's P/S at 139x against a median of 16x).
  median    — robust to one pre-revenue name blowing up the average
  lookthru  — growth and ROE of what the fund OWNS, summed across holdings
              (see `_lookthru`): a 2,600% grower on a tiny base barely moves it

Always read BOTH. Every fund row carries `rollup_method` so v1 and v2 figures
are never compared by accident.

Facts only — no scoring, no ranking, no "cheap/expensive" verdict. Coverage is
reported explicitly so you can see how much of the fund the numbers describe.

    from fundamentals import fund_fundamentals, fundamentals_table
    df = fundamentals_table(["GDXJ", "COPX", "ARKG"])
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading as _threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor
from concurrent.futures import as_completed as _as_completed
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_DIR = _ROOT / "analysis" / "runs"
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import edgar  # noqa: E402
import fund_holdings  # noqa: E402
import fund_profile  # noqa: E402
import yfretry  # noqa: E402
from etf_universe import RUN_CONFIG  # noqa: E402


def find_snapshot_date(as_of: str, runs_dir: Path | str | None = None) -> str | None:
    """Find the latest snapshot run_date in `runs_dir` on or before `as_of` (run_date <= as_of).

    Returns None if no snapshot exists with fundamentals on or before `as_of`.
    """
    as_of = ta.iso_date(as_of)  # folder names compare as strings: must be zero-padded
    r_dir = Path(runs_dir or DEFAULT_RUNS_DIR)
    if not r_dir.exists():
        return None

    # Only live dated folders are snapshots. asof/ and adhoc/ packs (or a renamed
    # '2026-08-20-rerun') would otherwise be picked up with the wrong date label.
    valid_dates: list[str] = []
    for d in r_dir.iterdir():
        if (
            d.is_dir()
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name)
            and (d / "fundamentals.csv").exists()
            and d.name <= as_of
        ):
            valid_dates.append(d.name)

    return max(valid_dates) if valid_dates else None


def load_snapshot(
    as_of: str,
    runs_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str] | None:
    """Load point-in-time fundamentals and constituents from a historical snapshot.

    Returns `(fundamentals_df, constituents_df, snapshot_date)` or `None` if no
    snapshot exists <= `as_of`.
    """
    snap_date = find_snapshot_date(as_of, runs_dir=runs_dir)
    if not snap_date:
        return None

    r_dir = Path(runs_dir or DEFAULT_RUNS_DIR)
    fund_path = r_dir / snap_date / "fundamentals.csv"
    cons_path = r_dir / snap_date / "constituents.csv"

    if not fund_path.exists():
        return None

    fund_df = pd.read_csv(fund_path).set_index("etf")
    if "rollup_method" not in fund_df.columns:
        fund_df["rollup_method"] = LEGACY_ROLLUP_METHOD
    cons_df = pd.read_csv(cons_path) if cons_path.exists() else pd.DataFrame()
    return fund_df, cons_df, snap_date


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


# Analyst consensus per holding, from the one earningsTrend call behind yfinance's
# revenue_estimate / eps_trend / eps_revisions. TODAY's consensus only — yfinance
# keeps no history, so --as-of reads get these from a pack's constituents.csv.
# "0y" = current fiscal year, "+1y" = next. Each ratio pairs two figures in one
# currency (TSM: revenue in TWD, EPS in USD), so the ratios are currency-free.
EST_FIELDS = (
    "est_rev_growth_0y",
    "est_rev_growth_1y",
    "est_eps_1y",
    "est_eps_1y_90d",
    "est_eps_up30_1y",
    "est_eps_down30_1y",
)


def _est_frame(tk, attr: str) -> pd.DataFrame | None:
    try:
        f = yfretry.call(partial(getattr, tk, attr))
    except Exception:  # noqa: BLE001 - no estimates for this holding
        return None
    return f if isinstance(f, pd.DataFrame) and not f.empty else None


# One holding's Yahoo answer, kept on disk so a rebuild or a retry asks only for what is
# missing: a pack reads about a thousand companies and Yahoo cuts a busy session off.
INFO_CACHE_DIR = _ROOT / "data" / ".cache" / "holding_info"
INFO_TTL_HOURS = float(RUN_CONFIG.get("holding_info_ttl_hours", 20))
# Above this share of holdings without any data the session was cut off, not the holdings
# unknown: wait before asking again.
BLANK_RETRY_TRIGGER = 0.05
BLANK_RETRY_PAUSE = float(RUN_CONFIG.get("yahoo_retry", {}).get("blank_pause_seconds", 60))
_now = time.time  # tests replace this


def _info_path(symbol: str, is_cdi: bool) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", symbol) + ("__cdi" if is_cdi else "")
    return INFO_CACHE_DIR / f"{name}.json"


def _read_info(path: Path) -> tuple[str, dict] | None:
    try:
        doc = json.loads(path.read_text())
        if _now() - float(doc["saved"]) > INFO_TTL_HOURS * 3600:
            return None
        return str(doc["resolved"]), dict(doc["info"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_info(path: Path, resolved: str, info: dict) -> None:
    """Keep a complete answer only. Without one estimate the holding has no coverage or
    the estimate calls were throttled: asking again next run costs little either way."""
    if all(info.get(col) is None for col in EST_FIELDS):
        return
    plain = {k: v for k, v in info.items() if v is None or isinstance(v, str | int | float | bool)}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"saved": _now(), "resolved": resolved, "info": plain}))
    except (OSError, TypeError, ValueError):
        pass  # a cache that cannot be written costs a request next time, nothing else


def _est_cell(f: pd.DataFrame | None, period: str, col: str) -> float | None:
    if f is None or period not in f.index or col not in f.columns:
        return None
    v = f.at[period, col]
    v = _num(v.item() if isinstance(v, np.generic) else v)
    return v if v is not None and np.isfinite(v) else None


def _estimate_fields(tk) -> dict[str, float | None]:
    """Consensus revenue growth, next-FY EPS now vs 90 days ago, 30-day revision
    counts. Facts as reported; None where there is no coverage.

    Revenue growth needs analysts and a positive base: a pre-revenue company
    (OKLO, yearAgoRevenue 0) is reported by yfinance as growth 0.0.
    """
    rev = _est_frame(tk, "revenue_estimate")
    trend = _est_frame(tk, "eps_trend")
    revs = _est_frame(tk, "eps_revisions")
    out: dict[str, float | None] = {}
    for period, name in (("0y", "est_rev_growth_0y"), ("+1y", "est_rev_growth_1y")):
        n = _est_cell(rev, period, "numberOfAnalysts")
        base = _est_cell(rev, period, "yearAgoRevenue")
        covered = bool(n) and base is not None and base > 0
        out[name] = _est_cell(rev, period, "growth") if covered else None
    out["est_eps_1y"] = _est_cell(trend, "+1y", "current")
    out["est_eps_1y_90d"] = _est_cell(trend, "+1y", "90daysAgo")
    out["est_eps_up30_1y"] = _est_cell(revs, "+1y", "upLast30days")
    out["est_eps_down30_1y"] = _est_cell(revs, "+1y", "downLast30days")
    return out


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


def _fetch_holding_info(
    symbol: str,
    name: str | None = None,
    cache: dict[tuple[str, bool], tuple[str, dict | None, str | None]] | None = None,
    lock: _threading.Lock | None = None,
) -> tuple[str, dict | None, str | None]:
    """Fetch resolved symbol, info dict, and error message for a single holding, with caching.

    The info dict also carries the holding's EST_FIELDS, read from the same Ticker.
    """
    name_str = name or ""
    is_cdi = ("chess depository" in name_str.lower()) or ("cdi" in name_str.lower())
    cache_key = (symbol, is_cdi)
    if cache is not None:
        if lock is not None:
            with lock:
                if cache_key in cache:
                    return cache[cache_key]
        elif cache_key in cache:
            return cache[cache_key]

    resolved_sym = symbol
    info = None
    last_err = None
    path = _info_path(symbol, is_cdi)
    kept = _read_info(path)
    if kept is not None:
        resolved_sym, info = kept
    for cand in _candidate_symbols(symbol, name) if kept is None else ():
        try:
            tk = yf.Ticker(cand)
            ci = yfretry.call(partial(getattr, tk, "info"))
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
                info = {**ci, **_estimate_fields(tk)}
                resolved_sym = cand
                _write_info(path, cand, info)
                break
        except Exception as e:  # noqa: BLE001 - try next candidate
            last_err = str(e)[:80]

    res = (resolved_sym, info, last_err)
    if cache is not None:
        if lock is not None:
            with lock:
                cache[cache_key] = res
        else:
            cache[cache_key] = res
    return res


def _fetch_holding(
    h: dict,
    etf: str,
    cache: dict[tuple[str, bool], tuple[str, dict | None, str | None]] | None = None,
    lock: _threading.Lock | None = None,
) -> dict:
    """Fetch fundamentals for one holding and format as a constituent row."""
    row = {
        "etf": etf,
        "symbol": h["symbol"],
        "weight": float(h["weight"]),
        "holding": h.get("name"),
    }
    resolved_sym, info, err = _fetch_holding_info(
        h["symbol"],
        h.get("name"),
        cache=cache,
        lock=lock,
    )
    row["symbol"] = resolved_sym
    if info:
        for k, col in _FIELDS.items():
            row[col] = _num(info.get(k))
        for col in EST_FIELDS:
            row[col] = info.get(col)
        # Quote currency vs reporting currency. When they differ, yfinance mixes
        # the two in some ratios (see _CCY_SENSITIVE). Recorded raw; applied at roll-up.
        cur, fin = info.get("currency"), info.get("financialCurrency")
        row["currency"] = cur
        row["financial_currency"] = fin
        row["ccy_mismatch"] = bool(cur and fin and cur != fin)
    elif err is not None:
        row["error"] = err
    return row


# Filed positions read past `lookthru_max_holdings`: some repeat the top list, some map to no ticker.
FILED_EXTRA_ROWS = 10
# A filing extends a top list only when it shows at least this share of that list's names.
FILED_MIN_OVERLAP = 0.5


def _same_fund(top: list[dict], filed: list[dict]) -> bool:
    """Whether a filing's holdings describe the fund the top list describes."""
    known = {fund_holdings.root(h["symbol"]) for h in filed}
    shared = sum(fund_holdings.root(h["symbol"]) in known for h in top)
    return shared >= FILED_MIN_OVERLAP * len(top)


def constituents(
    ticker: str,
    *,
    as_of: str | None = None,
    max_workers: int = 8,
    cache: dict[tuple[str, bool], tuple[str, dict | None, str | None]] | None = None,
    lock: _threading.Lock | None = None,
    runs_dir: Path | str | None = None,
    allow_filed_alone: bool = True,
) -> pd.DataFrame:
    """Top holdings of `ticker` with each one's fundamentals. One row per holding.

    `allow_filed_alone=False` returns nothing when the current top list is missing and
    only an SEC filing could stand in for it: a throttled call is retried before a
    months-old list replaces the current one.

    When `as_of` (YYYY-MM-DD) is provided, loads the point-in-time holding fundamentals
    from the historical snapshot repository (run_date <= as_of). Live data is never
    fetched when `as_of` is set, avoiding look-ahead bias.
    """
    if as_of is not None:
        snapshot = load_snapshot(as_of, runs_dir=runs_dir)
        if snapshot is None:
            return pd.DataFrame()
        _, cons_df, _ = snapshot
        if not cons_df.empty and "etf" in cons_df.columns:
            return cons_df[cons_df["etf"] == ticker].reset_index(drop=True)
        return pd.DataFrame()

    prof = fund_profile.profile(ticker, with_prices=False)
    holdings = prof.get("top_holdings", [])
    # yfinance stops at the ten largest, and a throttled call returns none at all;
    # with the full list known, read further down (or use it in place of a missing top list)
    max_holdings = int(RUN_CONFIG.get("lookthru_max_holdings", 0))
    if max_holdings > len(holdings):
        full = fund_holdings.full_holdings(ticker)
        ceiling = None
        if not full:
            # no current list: the fund's latest SEC filing, one to five months old. A filed
            # row heavier than the top list's lightest is not a name past the top list.
            full = edgar.filed_holdings(ticker, limit=max_holdings + FILED_EXTRA_ROWS)
            ceiling = min((h["weight"] for h in holdings), default=None)
            if full and holdings and not _same_fund(holdings, full):
                full = None  # the filing does not show this top list: it adds nothing safely
            if not holdings and not allow_filed_alone:
                full = None
        if full:
            holdings = fund_holdings.extend(holdings, full, max_holdings, max_weight=ceiling)
    if not holdings:
        return pd.DataFrame()

    if max_workers <= 1 or len(holdings) <= 1:
        rows = [_fetch_holding(h, ticker, cache=cache, lock=lock) for h in holdings]
    else:
        rows: list[dict | None] = [None] * len(holdings)
        with _ThreadPoolExecutor(max_workers=min(max_workers, len(holdings))) as executor:
            future_to_idx = {
                executor.submit(_fetch_holding, h, ticker, cache, lock): i
                for i, h in enumerate(holdings)
            }
            for future in _as_completed(future_to_idx):
                idx = future_to_idx[future]
                rows[idx] = future.result()

    return pd.DataFrame([r for r in rows if r is not None])


# Ratios where a negative value means "no earnings", NOT "cheap". Averaging a
# negative P/E with positive ones is meaningless and produces absurdly low or
# negative aggregates — XME once rolled up to a 3.5x forward P/E because one
# pre-revenue holding carried fwd_pe = -137.8. These are aggregated over positive
# values only, and the count of excluded holdings is reported as `<col>_nonpos`.
_POSITIVE_ONLY = {"fwd_pe", "trail_pe", "ps", "pb", "ev_ebitda"}

# Ratios that divide a market value (quote currency) by a statement figure
# (reporting currency). When the two currencies differ yfinance often fails to
# convert: TSM P/S 0.53, NVO P/S 0.52, ASML P/B 1499, TSM EV/EBITDA 5.1. P/E is
# NOT in this set — it was correct for 7 of 8 mismatched holdings checked.
_CCY_SENSITIVE = {"ps", "pb", "ev_ebitda"}

# A P/E below 1 is an earnings yield above 100%, which is a data error, not a
# cheap stock. Every case seen was a unit error: KAP.IL fwd_pe 0.03 (KZT EPS
# against a USD price). This floor does NOT catch smaller unit gaps (a CNY EPS
# against a USD price is off ~7x and can land above 1).
_MIN_VALID_PE = 1.0
_PE_COLS = {"fwd_pe", "trail_pe"}

# Stamped on every fund row. v1 averaged multiples arithmetically; v2 uses the
# harmonic mean for ratios, the currency / P/E-floor exclusions, and a matched
# fwd/trail set. Values from different methods must not be compared.
ROLLUP_METHOD = "v2-harmonic"
# Packs written before the column existed. Their fwd_pe_wt matches a weighted
# arithmetic mean over positive values for every fund in 2026-08-30..09-25.
LEGACY_ROLLUP_METHOD = "v1-arithmetic"


def _invalid_mask(d: pd.DataFrame, col: str) -> pd.Series:
    """Rows whose positive `col` value is a known data error (see constants above)."""
    bad = pd.Series(False, index=d.index)
    if col in _PE_COLS:
        bad |= (d[col] > 0) & (d[col] < _MIN_VALID_PE)
    if col in _CCY_SENSITIVE and "ccy_mismatch" in d.columns:
        bad |= d["ccy_mismatch"].fillna(False).astype(bool)
    return bad


def _valid_ratio_mask(d: pd.DataFrame, col: str) -> pd.Series:
    """Rows where `col` is present, positive and not a known data error."""
    return d[col].notna() & d["weight"].notna() & (d[col] > 0) & ~_invalid_mask(d, col)


def _harmonic(values: pd.Series, weights: pd.Series) -> float:
    """Weighted harmonic mean: the inverse of the weighted yield (E/P, S/P ...)."""
    return float(weights.sum() / (weights / values).sum())


def _rollup(d: pd.DataFrame, col: str) -> dict:
    """Weighted mean, median and coverage for one column.

    For valuation ratios (see `_POSITIVE_ONLY`):
      - non-positive values are excluded and counted as `<col>_nonpos` — a
        loss-making holding has no meaningful P/E;
      - known data errors are excluded and counted as `<col>_invalid`;
      - the weighted figure is a **harmonic** mean, so one 900x holding cannot
        define the fund. Growth, margins and ROE stay arithmetic.
    """
    if col not in d.columns:
        return {}
    total_w = float(d["weight"].sum())
    out: dict[str, float] = {}
    ratio = col in _POSITIVE_ONLY

    if ratio:
        present = d[col].notna() & d["weight"].notna()
        nonpos = present & (d[col] <= 0)
        invalid = present & (d[col] > 0) & _invalid_mask(d, col)
        out[f"{col}_nonpos"] = int(nonpos.sum())
        out[f"{col}_nonpos_weight"] = round(float(d.loc[nonpos, "weight"].sum()), 4)
        out[f"{col}_invalid"] = int(invalid.sum())
        sub = d.loc[_valid_ratio_mask(d, col), [col, "weight"]]
    else:
        sub = d[[col, "weight"]].dropna()

    if sub.empty or total_w == 0:
        out.update({f"{col}_wt": np.nan, f"{col}_med": np.nan, f"{col}_cov": 0.0})
        return out

    w = float(sub["weight"].sum())
    wt = (
        _harmonic(sub[col], sub["weight"]) if ratio else float((sub[col] * sub["weight"]).sum() / w)
    )
    out.update(
        {
            f"{col}_wt": round(wt, 4),
            f"{col}_med": round(float(sub[col].median()), 4),
            f"{col}_cov": round(w / total_w, 3),
        }
    )
    return out


def _lookthru(d: pd.DataFrame) -> dict:
    """Growth and ROE of what the fund OWNS, summed across holdings. Facts only.

    Fund weight w in a company priced at ps owns w/ps of its TTM sales per $1 of
    fund (and w/trail_pe of its earnings, w*net_margin/ps of its net income, w/pb
    of its book). Each ratio divides two figures in one currency, so the sum is
    currency-free — hence revenue and ROE drop ccy-mismatched holdings, as ps/pb
    do. Earnings keeps them: trail_pe is not currency-sensitive (see _CCY_SENSITIVE).

      growth = sum(owned now) / sum(owned now / (1 + g)) - 1

    i.e. the mean of g weighted by each holding's owned PRIOR figure, so a tiny
    base cannot define the fund (UFO: rev_growth_wt 2.36 from one holding up
    2,600%). g is yfinance's most-recent-quarter YoY growth, not TTM growth.
    Earnings growth uses only holdings with positive earnings now (valid trailing
    P/E) and a year ago (g > -1). ROE = owned net income / owned book, so
    loss-makers count against it; negative book is excluded (see pb_nonpos).
    """
    total_w = float(d["weight"].sum())
    out: dict[str, float] = {}

    def _put(name: str, rows: pd.Series, num: float, den: float, minus: float = 0.0) -> None:
        out[f"{name}_lookthru"] = round(float(num / den) - minus, 4) if den else np.nan
        cov = float(d.loc[rows, "weight"].sum()) / total_w if total_w else 0.0
        out[f"{name}_lookthru_cov"] = round(cov, 3)

    for col, base in (("rev_growth", "ps"), ("earnings_growth", "trail_pe")):
        if {col, base} <= set(d.columns):
            m = _valid_ratio_mask(d, base) & d[col].notna() & (d[col] > -1)
            now = d.loc[m, "weight"] / d.loc[m, base]
            prior = now / (1 + d.loc[m, col])
            _put(col, m, now.sum(), prior.sum(), minus=1.0)

    if {"net_margin", "ps", "pb"} <= set(d.columns):
        m = _valid_ratio_mask(d, "ps") & _valid_ratio_mask(d, "pb") & d["net_margin"].notna()
        s = d[m]
        income = s["weight"] * s["net_margin"] / s["ps"]
        book = s["weight"] / s["pb"]
        _put("roe", m, income.sum(), book.sum())
    return out


def _estimates(d: pd.DataFrame) -> dict:
    """Analyst consensus rolled up to the fund. Facts only; nothing when the
    constituents predate estimate collection (old packs / snapshots).

    est_rev_growth_<p>_lookthru: consensus growth weighted by owned TTM sales
    (w/ps, as in `_lookthru`; TTM stands in for the base year), so a tiny base
    cannot dominate. _med / _cov: over every holding with a consensus.
    est_eps_*90*: next-FY EPS consensus now vs 90 days ago. Up/down shares are by
    direction, so loss-makers count; the % median needs a positive 90-day base.
    """
    out: dict[str, float] = {}
    total_w = float(d["weight"].sum())

    def _share(rows: pd.Series, of: float) -> float:
        return round(float(d.loc[rows, "weight"].sum()) / of, 3) if of else np.nan

    for p in ("0y", "1y"):
        col = f"est_rev_growth_{p}"
        if col not in d.columns:
            continue
        known = d[col].notna() & d["weight"].notna()
        out[f"{col}_med"] = round(float(d.loc[known, col].median()), 4) if known.any() else np.nan
        out[f"{col}_cov"] = _share(known, total_w)
        m = known & (_valid_ratio_mask(d, "ps") if "ps" in d.columns else False)
        owned = d.loc[m, "weight"] / d.loc[m, "ps"]
        lt = (owned * d.loc[m, col]).sum() / owned.sum() if m.any() else np.nan
        out[f"{col}_lookthru"] = round(float(lt), 4)
        out[f"{col}_lookthru_cov"] = _share(m, total_w)

    if {"est_eps_1y", "est_eps_1y_90d"} <= set(d.columns):
        now, before = d["est_eps_1y"], d["est_eps_1y_90d"]
        m = now.notna() & before.notna() & d["weight"].notna()
        covered = float(d.loc[m, "weight"].sum())
        out["est_eps_up90_1y_share"] = _share(m & (now > before), covered)
        out["est_eps_down90_1y_share"] = _share(m & (now < before), covered)
        out["est_eps_rev90_1y_cov"] = _share(m, total_w)
        pos = m & (before > 0)
        rev = (now[pos] / before[pos] - 1).median() if pos.any() else np.nan
        out["est_eps_rev90_1y_med"] = round(float(rev), 4)

    for col in ("est_eps_up30_1y", "est_eps_down30_1y"):
        if col in d.columns:
            s = d[col].dropna()
            out[f"{col}_n"] = int(s.sum()) if not s.empty else np.nan
    return out


# yfinance column -> the FMP TTM column that fills it where yfinance has no usable value
# (fmp.RATIOS_TTM_FIELDS / KEY_METRICS_TTM_FIELDS). Never fwd_pe, rev_growth or
# earnings_growth: FMP's TTM endpoints carry no forward EPS or quarter-on-year growth.
FMP_FILL = {
    "trail_pe": "fmp_trail_pe",
    "ps": "fmp_ps",
    "pb": "fmp_pb",
    "ev_ebitda": "fmp_ev_ebitda",
    "net_margin": "fmp_net_margin",
    "gross_margin": "fmp_gross_margin",
    "roe": "fmp_roe",
}
_FMP_FROM_METRICS = ("roe",)  # key-metrics-ttm; the rest come from ratios-ttm


def _needs_fmp(d: pd.DataFrame, col: str) -> pd.Series:
    """Rows where yfinance has no usable `col`: blank, or excluded as a data error (a P/E
    below 1, a currency mismatch for ps/pb/ev_ebitda). A loss-maker's negative value is
    usable; it is counted in `<col>_nonpos`, not filled.

    EV/EBITDA blank on a holding yfinance otherwise has is a choice, not a gap: lenders
    have no EBITDA (KBWB, KRE), though FMP reports one (JPM 19.2). It is filled only
    for a holding yfinance has no figures for at all, or for a currency-mismatch error."""
    if col not in d.columns:
        return pd.Series(True, index=d.index)
    blank = d[col].isna()
    if col == "ev_ebitda":
        blank &= _blank(d)
    return blank | (d[col].notna() & _invalid_mask(d, col))


def _book_not_negative_in_yfinance(d: pd.DataFrame) -> pd.Series:
    """False where yfinance shows a zero or negative book: no ROE means anything there."""
    return ~(d["pb"] <= 0) if "pb" in d.columns else pd.Series(True, index=d.index)


def _book_positive(d: pd.DataFrame) -> pd.Series:
    """Book known positive: yfinance's P/B, or FMP's where yfinance has none. ROE over a
    negative book flips sign (RBRK: a loss over negative equity, FMP ROE +0.48), which is
    why yfinance leaves it blank and `_lookthru` drops it."""
    yf_pb = d["pb"] if "pb" in d.columns else pd.Series(np.nan, index=d.index)
    fmp_pb = d["fmp_pb"] if "fmp_pb" in d.columns else pd.Series(np.nan, index=d.index)
    return (yf_pb > 0) | (yf_pb.isna() & (fmp_pb > 0))


def add_fmp_ttm(
    cons: pd.DataFrame,
    *,
    ratios: Callable[[str], dict | None] | None = None,
    metrics: Callable[[str], dict | None] | None = None,
) -> pd.DataFrame:
    """`cons` with the FMP_FILL columns added, asked only for the US holdings that need
    them (one call per company and endpoint, cached by `fmp`). Today's figures only.
    Without FMP_API_KEY `cons` comes back unchanged. FMP converts a foreign filer's
    statements to the quote currency, so its P/S stands where yfinance's mixes two."""
    import fmp  # here, not at the top: fmp imports _num from this module

    if cons.empty or not os.environ.get(fmp.KEY_ENV):
        return cons
    ratios = ratios or fmp.ratios_ttm
    metrics = metrics or fmp.key_metrics_ttm
    out = cons.copy()
    for col in FMP_FILL.values():
        out[col] = np.nan
    from_ratios = [c for c in FMP_FILL if c not in _FMP_FROM_METRICS]
    need_ratios = pd.concat([_needs_fmp(out, c) for c in from_ratios], axis=1).any(axis=1)
    need_metrics = pd.concat([_needs_fmp(out, c) for c in _FMP_FROM_METRICS], axis=1).any(axis=1)
    need_metrics &= _book_not_negative_in_yfinance(out)
    asked: dict[tuple[str, str], dict | None] = {}
    for i, raw in out["symbol"].items():
        sym = fmp.fmp_symbol(raw)
        if sym is None:
            continue
        for name, fetch, needed in (
            ("ratios", ratios, need_ratios),
            ("metrics", metrics, need_metrics),
        ):
            if not needed[i]:
                continue
            if (name, sym) not in asked:
                asked[(name, sym)] = fetch(sym)
            for col, v in (asked[(name, sym)] or {}).items():
                if col in out.columns:
                    out.at[i, col] = v
    return out


def _fill(d: pd.DataFrame) -> dict:
    """`<col>_fill_wt / _med / _cov`: the `_rollup` of each FMP_FILL column with FMP's
    value standing in where yfinance has none usable. yfinance's own columns stay as
    they are; comparing `<col>_cov` with `<col>_fill_cov` shows what FMP added."""
    out: dict[str, float] = {}
    mism = (
        d["ccy_mismatch"].fillna(False).astype(bool)
        if "ccy_mismatch" in d.columns
        else pd.Series(False, index=d.index)
    )
    blank = pd.Series(np.nan, index=d.index)
    for col, src in FMP_FILL.items():  # every column, so the fund table keeps one shape
        yf_vals = d[col] if col in d.columns else blank
        fmp_vals = d[src] if src in d.columns else blank
        use = _needs_fmp(d, col) & fmp_vals.notna()
        if col == "roe":
            use &= _book_positive(d)
        filled = pd.DataFrame(
            {
                "weight": d["weight"],
                col: yf_vals.where(~use, fmp_vals).astype(float),
                "ccy_mismatch": mism & ~use,
            }
        )
        r = _rollup(filled, col)
        for part in ("wt", "med", "cov"):
            out[f"{col}_fill_{part}"] = r[f"{col}_{part}"]
    return out


def fund_fundamentals(ticker: str, cons: pd.DataFrame | None = None) -> dict:
    """Roll a fund's constituent fundamentals up to fund level. Facts only."""
    if cons is None:
        d = constituents(ticker)
    elif "etf" in cons.columns:
        d = cons[cons["etf"] == ticker]
    else:
        d = cons  # already filtered, or empty
    out: dict[str, object] = {
        "etf": ticker,
        "rollup_method": ROLLUP_METHOD,
        "n_holdings": int(len(d)),
    }
    if d.empty or "weight" not in d.columns:
        out["error"] = "no_holdings"
        return out

    out["weight_covered"] = round(float(d["weight"].sum()), 3)
    if "ccy_mismatch" in d.columns:
        mism = d["ccy_mismatch"].fillna(False).astype(bool)
        out["ccy_mismatch_weight"] = round(float(d.loc[mism, "weight"].sum()), 4)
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
    out.update(_lookthru(d))
    out.update(_estimates(d))
    if any(c in d.columns for c in FMP_FILL.values()):
        out.update(_fill(d))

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
    # Both sides are taken over the SAME holdings (valid forward AND trailing P/E);
    # dividing two means built from different subsets measures nothing.
    if {"fwd_pe", "trail_pe"} <= set(d.columns):
        m = _valid_ratio_mask(d, "fwd_pe") & _valid_ratio_mask(d, "trail_pe")
        if m.any():
            dm = d[m]
            ratio = _harmonic(dm["fwd_pe"], dm["weight"]) / _harmonic(dm["trail_pe"], dm["weight"])
            out["fwd_over_trail_pe"] = round(ratio, 3)
            out["fwd_over_trail_cov"] = round(
                float(dm["weight"].sum()) / float(d["weight"].sum()), 3
            )

    # Concentration — how much of the "fund" is really a single stock.
    w = d["weight"].sort_values(ascending=False)
    out["top1_weight"] = round(float(w.iloc[0]), 4)
    out["top3_weight"] = round(float(w.head(3).sum()), 4)
    return out


_DATA_COLS = [*_FIELDS.values(), *EST_FIELDS]


def _blank(cons: pd.DataFrame) -> pd.Series:
    """Rows that carry no fundamentals and no estimates at all."""
    return cons.reindex(columns=_DATA_COLS).isna().all(axis=1)


def blank_share(cons: pd.DataFrame | None) -> float:
    """Share of constituent rows without any data. Above a few percent, Yahoo cut the run off."""
    if cons is None or cons.empty:
        return 0.0
    return float(_blank(cons).mean())


def _retry_blank_holdings(
    cons_list: list[pd.DataFrame],
    cache: dict[tuple[str, bool], tuple[str, dict | None, str | None]],
    lock: _threading.Lock,
) -> None:
    """Ask again, one at a time, for the holdings that came back with no data at all.

    A cut-off Yahoo session (HTTP 401) makes yfinance return an empty answer without an
    error, so the row looks like a company with no figures. Answers kept on disk are
    not asked for again; when many rows are blank the session is given time to recover.
    """
    blanks = [(i, _blank(df)) for i, df in enumerate(cons_list) if not df.empty]
    n_blank = sum(int(b.sum()) for _, b in blanks)
    if not n_blank:
        return
    if n_blank > BLANK_RETRY_TRIGGER * sum(len(b) for _, b in blanks):
        yfretry._sleep(BLANK_RETRY_PAUSE)
    with lock:
        for key in [k for k, v in cache.items() if v[1] is None]:
            del cache[key]
    for i, blank in blanks:
        if not blank.any():
            continue
        rows = cons_list[i].to_dict("records")
        for j in np.flatnonzero(blank.to_numpy()):
            old = rows[j]
            name = old.get("holding")
            holding = {
                "symbol": old["symbol"],
                "weight": old["weight"],
                "name": name if isinstance(name, str) else None,
            }
            rows[j] = _fetch_holding(holding, old["etf"], cache, lock)
        cons_list[i] = pd.DataFrame(rows)


def fundamentals_table(
    tickers: list[str],
    with_constituents: bool = False,
    *,
    as_of: str | None = None,
    max_workers: int = 6,
    runs_dir: Path | str | None = None,
    with_fmp: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame] | pd.DataFrame:
    """Fund-level fundamentals for several ETFs. Rows sorted by ticker (no ranking).

    When `as_of` is provided, loads true point-in-time metrics from the closest
    historical snapshot (run_date <= as_of), preventing look-ahead bias.
    A live run also asks FMP for the holdings yfinance left without a usable figure
    (`add_fmp_ttm`; needs FMP_API_KEY, `with_fmp=False` skips it).
    """
    if as_of is not None:
        snapshot = load_snapshot(as_of, runs_dir=runs_dir)
        if snapshot is not None:
            fund_df, cons_df, _ = snapshot
            req_set = set(tickers)
            sub_fund = fund_df[fund_df.index.isin(req_set)].sort_index()
            sub_cons = (
                cons_df[cons_df["etf"].isin(req_set)].reset_index(drop=True)
                if not cons_df.empty and "etf" in cons_df.columns
                else cons_df
            )
            return (sub_fund, sub_cons) if with_constituents else sub_fund

        empty_fund = pd.DataFrame(index=pd.Index([], name="etf"))
        return (empty_fund, pd.DataFrame()) if with_constituents else empty_fund

    shared_cache: dict[tuple[str, bool], tuple[str, dict | None, str | None]] = {}
    lock = _threading.Lock()

    if len(tickers) <= 1 or max_workers <= 1:
        cons_list = [
            constituents(t, max_workers=4, cache=shared_cache, lock=lock, allow_filed_alone=False)
            for t in tickers
        ]
    else:
        cons_list = [pd.DataFrame()] * len(tickers)
        inner_workers = 2  # 12 requests at once at most: more and Yahoo cuts the session off
        with _ThreadPoolExecutor(max_workers=min(max_workers, len(tickers))) as executor:
            future_to_idx = {
                executor.submit(
                    constituents,
                    t,
                    max_workers=inner_workers,
                    cache=shared_cache,
                    lock=lock,
                    allow_filed_alone=False,
                ): i
                for i, t in enumerate(tickers)
            }
            for future in _as_completed(future_to_idx):
                idx = future_to_idx[future]
                cons_list[idx] = future.result()

    # a throttled yfinance call returns no holdings: ask those funds once more, one at a time
    for i, t in enumerate(tickers):
        if cons_list[i].empty:
            cons_list[i] = constituents(t, max_workers=1, cache=shared_cache, lock=lock)
    _retry_blank_holdings(cons_list, shared_cache, lock)

    valid_cons = [c for c in cons_list if not c.empty]
    cons = pd.concat(valid_cons, ignore_index=True) if valid_cons else pd.DataFrame()
    if with_fmp:
        cons = add_fmp_ttm(cons)
    rows = [fund_fundamentals(t, cons=cons) for t in tickers]
    df = pd.DataFrame(rows).set_index("etf").sort_index()
    return (df, cons) if with_constituents else df


# Columns worth printing by default — growth and quality first, price last,
# because business demand is the question this module exists to answer.
SUMMARY_COLS = [
    "rev_growth_lookthru",
    "rev_growth_wt",
    "rev_growth_med",
    "earnings_growth_lookthru",
    "earnings_growth_wt",
    "est_rev_growth_1y_lookthru",
    "est_eps_up90_1y_share",
    "est_eps_rev90_1y_med",
    "net_margin_wt",
    "gross_margin_wt",
    "roe_lookthru",
    "roe_wt",
    "profitable_weight",
    "n_profitable",
    "n_holdings",
    "fwd_pe_wt",
    "trail_pe_wt",
    "fwd_over_trail_pe",
    "fwd_over_trail_cov",
    "ev_ebitda_wt",
    "ps_wt",
    "ps_med",
    "pb_wt",
    "fwd_pe_nonpos",
    "fwd_pe_nonpos_weight",
    "top1_weight",
    "top3_weight",
    "ccy_mismatch_weight",
    "weight_covered",
    "rollup_method",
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
