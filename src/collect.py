"""Collect a raw fact table for the ETF watchlist. Fetch + compute + persist.

NO scoring. NO ranking. NO buy/sell labels. One row per ETF, every column a
measured number or a fund fact. The analyst / Claude reads this table and does
all interpretation and ordering.

Engine: yfinance only (keyless). Fill valuation multiples, fund flows, sentiment,
and the precise macro curve from MCP tools — see docs/DATA_SOURCES.md.

    from collect import collect_watchlist, write_all
    df = collect_watchlist()                          # config watchlist, latest
    df = collect_watchlist(["URA", "XBI", "COPX"])    # explicit tickers
    df = collect_watchlist(as_of="2026-03-31")        # point-in-time, no look-ahead
"""

from __future__ import annotations

import hashlib
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))
sys.path.insert(0, str(_ROOT / "src"))

import yfinance as yf  # noqa: E402

import analytics as ta  # noqa: E402
import runmeta  # noqa: E402
from digest import facts_digest  # noqa: E402
from etf_universe import (  # noqa: E402
    BENCHMARKS,
    CMF_WINDOWS,
    LETF_WINDOWS,
    MACRO_FACTOR_DIFF,
    MACRO_FACTORS,
    RUN_CONFIG,
    universe_frame,
    universe_tickers,
)
from fundamentals import _num  # noqa: E402
from schemas import validate_etf_facts, validate_ohlcv  # noqa: E402

_CACHE_DIR = _ROOT / "data" / ".cache"


# --------------------------------------------------------------------- download + cache
def _now() -> datetime:
    """The clock, New York time. Tests monkeypatch it."""
    return datetime.now(ta.NY_TZ)


def _cache_path(tickers: list[str], period: str) -> Path:
    key = hashlib.md5(("|".join(sorted(tickers)) + f"@{period}").encode()).hexdigest()[:16]
    return _CACHE_DIR / f"ohlcv_{period}_{key}.parquet"


def _fresh(path: Path, ttl_hours: float, now: datetime | None = None) -> bool:
    """A cached download is reusable when it is younger than the TTL AND no New York
    close (16:00) has passed since it was written.

    A file written during the session ends in a live price; once the market has
    closed that bar is wrong, however young the file is. A weekend "close" only
    forces one harmless re-download.
    """
    if not path.exists():
        return False
    now = (now or _now()).astimezone(ta.NY_TZ)
    written = datetime.fromtimestamp(path.stat().st_mtime, ta.NY_TZ)
    if (now - written).total_seconds() / 3600 >= ttl_hours:
        return False
    day = written.date()
    while day <= now.date():
        close = datetime.combine(day, ta.US_CLOSE, ta.NY_TZ)
        if written < close <= now:
            return False
        day += timedelta(days=1)
    return True


def _download(
    tickers: list[str], period: str, *, use_cache: bool = True
) -> dict[str, pd.DataFrame]:
    ttl = float(RUN_CONFIG.get("cache_ttl_hours", 12))
    cpath = _cache_path(tickers, period)
    if use_cache and _fresh(cpath, ttl):
        raw = pd.read_parquet(cpath)
        raw.columns = pd.MultiIndex.from_tuples([tuple(c.split("\x1f")) for c in raw.columns])
    else:
        raw = yf.download(
            tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if use_cache and isinstance(raw.columns, pd.MultiIndex) and not raw.empty:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            flat = raw.copy()
            flat.columns = ["\x1f".join(map(str, c)) for c in raw.columns]
            flat.to_parquet(cpath)

    out: dict[str, pd.DataFrame] = {}
    if isinstance(raw.columns, pd.MultiIndex):
        for t in tickers:
            if t in raw.columns.get_level_values(0):
                sub = raw[t].dropna(how="all")
                if not sub.empty:
                    out[t] = sub
    elif not raw.empty:
        out[tickers[0]] = raw.dropna(how="all")
    return out


def completed_closes(px: dict[str, pd.DataFrame], as_of: str | None) -> dict[str, pd.Series]:
    """Close series per ticker from a `_download` result, safe to read "the last close" from.

    A live run (`as_of` None) leaves out today's bar while New York is still trading;
    a point-in-time run is truncated at `as_of`. Tickers without a close are dropped.
    Every command that reads closes outside `collect_watchlist` should come through here.
    """
    now = _now()
    out = {}
    for t, df in px.items():
        if "Close" not in df:
            continue
        bars = df if as_of is not None else ta.drop_unfinished_bar(df, now)[0]
        close = ta.as_of(bars["Close"].dropna(), as_of)
        if len(close):
            out[t] = close
    return out


def _fund_facts(ticker: str) -> dict:
    """Point-in-time-TODAY only — yfinance exposes no history for these."""
    facts: dict[str, object] = {}
    try:
        tk = yf.Ticker(ticker)
        fi = tk.fast_info
        facts["price"] = _num(fi.get("lastPrice")) or None
        facts["yr_high"] = _num(fi.get("yearHigh"))
        facts["yr_low"] = _num(fi.get("yearLow"))
        try:
            info = tk.info
            facts["aum"] = _num(info.get("totalAssets"))
            # percent points (0.75 = 0.75%). No fallback to annualReportExpenseRatio:
            # that key is a decimal and yfinance no longer fills it.
            facts["expense_ratio"] = _num(info.get("netExpenseRatio"))
            facts["category"] = info.get("category")
            facts["yield"] = _num(info.get("yield"))
            facts["nav_price"] = _num(info.get("navPrice"))
        except Exception:
            pass
    except Exception as e:  # noqa: BLE001
        facts["facts_error"] = str(e)
    return facts


def _r(v: float, digits: int) -> float | None:
    return round(float(v), digits) if pd.notna(v) else None


def _letf_underlyings(meta: pd.DataFrame, ticks: list[str]) -> set[str]:
    """Underlying tickers of the leveraged / inverse funds among `ticks` (watchlist tags)."""
    if "underlying" not in meta:
        return set()
    tags = meta.loc[[t for t in ticks if t in meta.index], "underlying"]
    return {u for u in tags if isinstance(u, str) and u}


# --------------------------------------------------------------------- collect
def collect_watchlist(
    tickers: list[str] | None = None,
    *,
    period: str | None = None,
    as_of: str | None = None,
    with_fund_facts: bool = True,
    use_cache: bool = True,
    validate: bool = True,
    rf_annual: float | None = None,
    pause: float = 0.0,
) -> pd.DataFrame:
    """Raw metrics for each ETF. Rows sorted by ticker (neutral order).

    `as_of` (YYYY-MM-DD) truncates every price series to that date before any
    calculation — the single point-in-time gate, no look-ahead. `with_fund_facts`
    is forced off when `as_of` is set (those fields have no history).
    `rf_annual` is the cash rate used in Sharpe/Sortino (decimal, e.g. 0.038);
    defaults to `risk_free_annual` in run.yaml.
    """
    period = period or RUN_CONFIG.get("price_period", "3y")
    if rf_annual is not None:
        rf = rf_annual
    else:
        cfg_rf = RUN_CONFIG.get("risk_free_annual", "auto")
        if cfg_rf == "auto":
            import macro as _macro

            rf = _macro.current_risk_free(as_of=as_of, fallback=0.0)
        else:
            rf = float(cfg_rf)
    ret_w = RUN_CONFIG.get("return_windows")
    rs_w = RUN_CONFIG.get("rs_windows")
    rrg_cfg = RUN_CONFIG.get("rrg", {})
    trail_cfg = RUN_CONFIG.get("chandelier", {})
    if as_of:
        with_fund_facts = False

    meta = universe_frame()
    ticks = tickers or universe_tickers()
    bench_needed = (
        sorted(set(meta.loc[[t for t in ticks if t in meta.index], "benchmark"]))
        if not tickers
        else BENCHMARKS
    )
    factor_ticks = list(MACRO_FACTORS.values()) if MACRO_FACTORS else []
    letf_under = _letf_underlyings(meta, ticks)
    all_ticks = sorted(
        set(ticks) | set(bench_needed) | set(BENCHMARKS) | set(factor_ticks) | letf_under
    )

    px = _download(all_ticks, period, use_cache=use_cache)
    dropped_bar = None
    if as_of is None:  # a live run during US hours: today's bar is a live price, not a close
        now = _now()
        for t in list(px):
            px[t], gone = ta.drop_unfinished_bar(px[t], now)
            dropped_bar = dropped_bar or gone
    close = {t: ta.as_of(df["Close"].dropna(), as_of) for t, df in px.items() if "Close" in df}

    factor_dict = {}
    if MACRO_FACTORS:
        for fname, ftick in MACRO_FACTORS.items():
            if ftick in px and "Close" in px[ftick]:
                factor_dict[fname] = ta.as_of(px[ftick]["Close"].dropna(), as_of)
    factor_df = pd.DataFrame(factor_dict).dropna() if factor_dict else pd.DataFrame()

    rows: list[dict] = []
    for t in ticks:
        row: dict[str, object] = {"ticker": t, "facts_method": ta.FACTS_METHOD}
        if t in meta.index:
            row.update({k: meta.loc[t, k] for k in ("name", "sub_sector", "group", "benchmark")})
        if t not in px:
            row["error"] = "no_price_data"
            rows.append(row)
            continue

        df = ta.as_of(px[t].dropna(subset=["Close"]), as_of)
        if validate:
            validate_ohlcv(df)
        if df.empty:
            row["error"] = "no_data_as_of"
            rows.append(row)
            continue

        c, h, lo = df["Close"], df["High"], df["Low"]
        row["quote_date"] = str(c.index[-1].date())
        row["close"] = round(float(c.iloc[-1]), 4)

        row.update({k: round(v, 6) for k, v in ta.period_returns(c, windows=ret_w).items()})
        row["ret_12_1"] = _r(ta.skip_month_return(c), 6)
        row["ret_12_1_over_vol"] = _r(ta.skip_month_return_over_vol(c), 4)
        row["fip_id_12_1"] = _r(ta.information_discreteness(c), 4)

        maf = ta.moving_average_frame(c).iloc[-1]
        for w in (20, 50, 100, 200):
            row[f"sma{w}"] = round(float(maf[f"sma{w}"]), 4) if pd.notna(maf[f"sma{w}"]) else None
            v = maf[f"close_over_sma{w}"]
            row[f"close_over_sma{w}"] = round(float(v), 6) if pd.notna(v) else None
        row["sma50_above_sma200"] = (
            bool(maf["sma50"] > maf["sma200"])
            if pd.notna(maf["sma50"]) and pd.notna(maf["sma200"])
            else None
        )

        cross = ta.last_ma_cross(c)
        row["last_ma_cross_date"] = cross["date"]
        row["last_ma_cross_dir"] = cross["direction"]
        row["last_ma_cross_days_since"] = cross["days_since"]

        row["rsi14"] = round(float(ta.rsi(c).iloc[-1]), 2) if len(c) > 14 else None
        row["atr14"] = round(float(ta.atr(h, lo, c).iloc[-1]), 4) if len(c) > 14 else None
        row["atr_pct"] = (
            round(float(ta.atr(h, lo, c).iloc[-1] / c.iloc[-1]), 4) if len(c) > 14 else None
        )
        trail = ta.chandelier_stop(
            h, lo, c, window=int(trail_cfg.get("window", 22)), mult=float(trail_cfg.get("mult", 3))
        )
        row["chandelier_stop"] = round(trail, 4) if pd.notna(trail) else None
        row["ann_vol_1y"] = round(ta.ann_vol(c.tail(252)), 6)
        row["max_dd_1y"] = round(ta.max_drawdown(c.tail(252)), 6)
        row["cagr_period"] = round(ta.cagr(c), 6)
        row["dist_from_252d_high"] = round(ta.dist_from_high(c), 6)
        row["sharpe_1y"] = round(ta.sharpe(c.tail(253), rf_annual=rf), 4)
        row["sortino_1y"] = round(ta.sortino(c.tail(253), rf_annual=rf), 4)
        row["vol_ratio_21_252"] = round(ta.vol_ratio(c), 4)

        # macro factor beta decomposition over trailing 252d
        decomp = (
            ta.macro_beta_decomposition(c, factor_df, window=252, diff_cols=MACRO_FACTOR_DIFF)
            if not factor_df.empty
            else {}
        )
        for fname in MACRO_FACTORS:
            row[f"beta_{fname}_1y"] = decomp.get(fname)
            row[f"beta_{fname}_1y_tstat"] = decomp.get(f"{fname}_tstat")
        row["macro_r2_1y"] = decomp.get("macro_r2")

        # volume / participation facts
        if "Volume" in df.columns:
            row.update(ta.volume_stats(df["Volume"], c))
            row.update(ta.obv_trend_multi(c, df["Volume"]))
            cmf_facts = ta.chaikin_money_flow_multi(h, lo, c, df["Volume"], windows=CMF_WINDOWS)
            row.update({k: (v if pd.notna(v) else None) for k, v in cmf_facts.items()})

        lv = ta.swing_levels(h, lo, c)
        row["pivots_below"] = lv["pivots_below"]
        row["pivots_above"] = lv["pivots_above"]
        row["band_low_120d"] = lv["window_low"]
        row["band_high_120d"] = lv["window_high"]

        b = row.get("benchmark")
        if b in close and len(close[b]) > 30:
            row.update(
                {k: round(v, 6) for k, v in ta.relative_strength(c, close[b], windows=rs_w).items()}
            )
            rrg = ta.rrg_coordinates(
                c,
                close[b],
                window=int(rrg_cfg.get("window", 63)),
                momentum_window=int(rrg_cfg.get("momentum_window", 10)),
            )
            if rrg:
                row["rrg_ratio"] = rrg["rs_ratio"]
                row["rrg_momentum"] = rrg["rs_momentum"]
                row["rrg_quadrant"] = rrg["quadrant"]

        lev = meta.loc[t, "leverage"] if t in meta.index and "leverage" in meta else None
        if pd.notna(lev):
            under = meta.loc[t, "underlying"]
            # a tagged underlying without prices falls back to the fund's own variance
            under = under if isinstance(under, str) and under in close else None
            row["letf_leverage"] = float(lev)
            row["letf_underlying"] = under
            row.update(
                ta.letf_tracking(c, close.get(under) if under else None, lev, windows=LETF_WINDOWS)
            )

        if with_fund_facts:
            row.update(_fund_facts(t))
        rows.append(row)
        if pause:
            time.sleep(pause)

    out = pd.DataFrame(rows).set_index("ticker").sort_index()
    corr_cfg = RUN_CONFIG.get("correlation", {})
    priced = [t for t in out.index if t in close]
    corr = ta.return_correlation(
        pd.DataFrame({t: close[t] for t in priced}),
        window=int(corr_cfg.get("window", 252)),
        min_periods=int(corr_cfg.get("min_periods", 126)),
    )
    near = ta.nearest_by_correlation(corr) if priced else pd.DataFrame()
    out["nearest_fund_1y"] = near["nearest_fund"].reindex(out.index) if priced else None
    out["nearest_fund_corr_1y"] = (
        near["nearest_fund_corr"].reindex(out.index).round(4) if priced else float("nan")
    )
    if validate:
        validate_etf_facts(out)
    out.attrs["run_meta"] = runmeta.run_meta(as_of=as_of, period=period, n_etfs=len(out))
    out.attrs["dropped_unfinished_bar"] = dropped_bar
    # full matrix as a plain dict: a DataFrame in attrs breaks pandas' attrs comparison
    out.attrs["correlation_1y"] = corr.round(4).to_dict()
    return out


def correlation_frame(facts: pd.DataFrame) -> pd.DataFrame | None:
    """The return-correlation matrix `collect_watchlist` computed, or None if absent."""
    corr = facts.attrs.get("correlation_1y")
    return pd.DataFrame(corr).rename_axis("ticker") if corr else None


# Column order for compact display only — not a ranking, not a filter.
SUMMARY_COLS = [
    "name",
    "sub_sector",
    "group",
    "quote_date",
    "close",
    "ret_1m",
    "ret_3m",
    "ret_6m",
    "ret_12m",
    "ret_ytd",
    "rs_3m",
    "rs_6m",
    "rrg_ratio",
    "rrg_momentum",
    "rrg_quadrant",
    "close_over_sma200",
    "sma50_above_sma200",
    "last_ma_cross_dir",
    "last_ma_cross_days_since",
    "rsi14",
    "dist_from_252d_high",
    "ann_vol_1y",
    "max_dd_1y",
    "sharpe_1y",
    "sortino_1y",
    "vol_ratio_21_252",
    "beta_tnx_1y",
    "beta_dxy_1y",
    "beta_wti_1y",
    "beta_tnx_1y_tstat",
    "macro_r2_1y",
    "avg_dollar_vol_20d",
    "dollar_vol_20d_vs_63d",
    "obv_trend_10d",
    "obv_trend_21d",
    "obv_trend_63d",
    "cmf10",
    "cmf20",
    "cmf60",
    "cmf_delta_10_60",
    "band_low_120d",
    "band_high_120d",
    "aum",
    "expense_ratio",
]


def write_all(df: pd.DataFrame, stem: str | Path | None = None) -> dict[str, Path]:
    """Write CSV + JSON records + markdown digest + provenance sidecar."""
    stem = Path(stem or _ROOT / "data" / "etf_facts")
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {}

    paths["csv"] = stem.with_suffix(".csv")
    df.to_csv(paths["csv"])

    paths["parquet"] = stem.with_suffix(".parquet")
    df.to_parquet(paths["parquet"])

    paths["json"] = stem.with_suffix(".json")
    paths["json"].write_text(df.reset_index().to_json(orient="records", indent=2))

    paths["digest"] = stem.with_suffix(".md")
    paths["digest"].write_text(facts_digest(df))

    corr = correlation_frame(df)
    if corr is not None:
        paths["correlation"] = stem.with_name(stem.name + "_correlation_1y.csv")
        corr.to_csv(paths["correlation"])

    meta = df.attrs.get("run_meta") or runmeta.run_meta()
    paths["meta"] = runmeta.write_sidecar(paths["csv"], meta)
    return paths


# backwards-compatible alias
def to_csv(df: pd.DataFrame, path: str | Path | None = None) -> Path:
    path = Path(path or _ROOT / "data" / "etf_facts.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Collect raw ETF fact table (no scoring).")
    p.add_argument("tickers", nargs="*", help="explicit tickers; default = config watchlist")
    p.add_argument("--period", default=None, help="override run.yaml price_period")
    p.add_argument(
        "--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD point-in-time cutoff"
    )
    p.add_argument("--no-facts", action="store_true", help="skip slow yfinance .info calls")
    p.add_argument("--refresh", action="store_true", help="ignore the on-disk price cache")
    p.add_argument("--stem", default=None, help="output path stem (no extension)")
    args = p.parse_args()

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 60)
    res = collect_watchlist(
        args.tickers or None,
        period=args.period,
        as_of=args.as_of,
        with_fund_facts=not args.no_facts,
        use_cache=not args.refresh,
    )
    cols = [c for c in SUMMARY_COLS if c in res.columns]
    print(res[cols].to_string())
    paths = write_all(res, args.stem)
    print(f"\n{len(res)} ETFs")
    for k, v in paths.items():
        print(f"  {k:7} -> {v}")
