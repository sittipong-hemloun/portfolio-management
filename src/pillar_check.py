"""6-month Multi-Pillar health & two-tier Kill-Switch diagnostic (`make pillar-check`).

Reads the latest completed `make brief` evidence pack, weekly `analysis/snapshots/` history,
and completed US daily closes to inspect a user-supplied set of 1x ETF pillars (or the held
mix in `config/holdings.yaml`) across four deterministic dimensions:

  1. Business & demand trajectory (2-year look-through revenue growth, profitability, EPS
     revision breadth, FMP rating changes, snapshot drift, and cyclical peak-trap check).
  2. ETF wrapper & structural health (ER, AUM & peak-to-current AUM drift, liquidity, NAV
     premium/discount, relative return vs QQQ, plus `DRAM` vs `MEM` proxy tracking gap).
  3. Cross-pillar concentration (1Y daily correlation matrix, effective independent bets,
     look-through single-stock overlap across constituents, and drift vs `deep_dip_cap`).
  4. Two-tier Kill-Switch matrix (`OK` / `YELLOW` / `RED` / `UNKNOWN`) against explicit
     thresholds in `config/run.yaml` (`pillar_check:`).

Facts and risk/invalidation flags only — never a composite score, fund rank, or target weight.
Because `business-test`, `consensus-test`, and `rating-test` found no evidence for mechanical
ranking, flags here are structured thesis-review prompts; the owner makes every decision.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import holdings as hl  # noqa: E402
import runs  # noqa: E402
from digest import frame_md  # noqa: E402

SNAPSHOT_DIR = _ROOT / "analysis" / "snapshots"
NAN = float("nan")


@dataclass(frozen=True)
class PillarCheckConfig:
    """Explicit diagnostic thresholds loaded from `config/run.yaml` (`pillar_check:`)."""

    deep_dip_cap: float = 0.15
    band_pp: float = 0.05
    slow_growth: float = 0.07
    neg_growth: float = 0.0
    consec_neg_red: int = 2
    eps_breadth_yellow: float = 0.40
    eps_breadth_red: float = 0.30
    profitable_yellow: float = 0.60
    profitable_red: float = 0.50
    min_effective_cov: float = 0.50
    peak_pe_max: float = 6.0
    peak_decel_pp: float = 0.25
    rel_qqq_12m_yellow: float = -0.25
    rel_qqq_24m_red: float = -0.40
    aum_red_usd: float = 100_000_000.0
    aum_drop_yellow: float = 0.35
    aum_drop_red: float = 0.50
    dollar_vol_red_usd: float = 5_000_000.0
    single_stock_warn: float = 0.20
    pair_corr_warn: float = 0.85
    dram_lag_ann_yellow: float = -0.10
    dram_lag_z_yellow: float = -1.5
    dram_min_days: int = 126

    @classmethod
    def from_mapping(cls, raw: Mapping | None) -> PillarCheckConfig:
        if not raw:
            return cls()
        kw = {}
        for name, field in cls.__dataclass_fields__.items():
            if name in raw and raw[name] is not None:
                kw[name] = int(raw[name]) if field.type == "int" else float(raw[name])
        return cls(**kw)


def _num(val: object) -> float:
    if val is None or isinstance(val, bool):
        return NAN
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return NAN
    return out if math.isfinite(out) else NAN


def load_pillar_weights(
    pillars_arg: str | None, holdings_path: Path | str | None = None
) -> tuple[dict[str, float], str]:
    """Parse `--pillars` or fall back to current weights in `config/holdings.yaml`."""
    if pillars_arg:
        raw = hl.parse_mix(pillars_arg)
        tot = sum(raw.values())
        return {k: v / tot for k, v in raw.items()}, f"CLI --pillars ({pillars_arg})"
    doc = hl.load_holdings(holdings_path)
    pos = hl.positions_frame(doc)
    w_raw = pd.to_numeric(pos["value_usd"], errors="coerce").dropna()
    w_raw = w_raw[w_raw > 0]
    if w_raw.empty:
        raise ValueError("holdings.yaml has no positive position values")
    tot = float(w_raw.sum())
    weights = {str(k): float(v) / tot for k, v in w_raw.items()}
    return weights, f"config/holdings.yaml (as_of {doc.get('as_of', 'unknown')})"


def collect_pack_history(
    tickers: Sequence[str],
    *,
    runs_dir: Path | str | None = None,
    snapshots_dir: Path | str | None = None,
    as_of: str | None = None,
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, list[tuple[str, float]]]]:
    """Scan completed runs and weekly snapshots (<= `as_of`) for multi-date trajectories of
    `est_rev_growth_1y_lookthru` and ETF AUM (`total_assets` / `aum`)."""
    tset = set(tickers)
    growth_by_date: dict[str, dict[str, float]] = {t: {} for t in tset}
    aum_by_date: dict[str, dict[str, float]] = {t: {} for t in tset}

    r_root = Path(runs_dir or runs.RUNS_DIR)
    for d in runs.list_runs(r_root):
        if as_of and d > as_of:
            continue
        f_path = r_root / d / "fundamentals.csv"
        if f_path.exists():
            fdf = pd.read_csv(f_path, index_col="etf")
            if "est_rev_growth_1y_lookthru" in fdf.columns:
                for t in tset & set(fdf.index):
                    v = _num(fdf.loc[t, "est_rev_growth_1y_lookthru"])
                    if math.isfinite(v):
                        growth_by_date[t][d] = v
        px_path = r_root / d / "facts.csv"
        if px_path.exists():
            xdf = pd.read_csv(px_path, index_col="ticker")
            if "aum" in xdf.columns:
                for t in tset & set(xdf.index):
                    v = _num(xdf.loc[t, "aum"])
                    if math.isfinite(v) and v > 0:
                        aum_by_date[t][d] = v

    s_root = Path(snapshots_dir or SNAPSHOT_DIR)
    if s_root.is_dir():
        for folder in sorted(p for p in s_root.iterdir() if p.is_dir()):
            d = folder.name
            if as_of and d > as_of:
                continue
            f_path = folder / "fundamentals.csv"
            if f_path.exists():
                fdf = pd.read_csv(f_path, index_col="etf")
                if "est_rev_growth_1y_lookthru" in fdf.columns:
                    for t in tset & set(fdf.index):
                        v = _num(fdf.loc[t, "est_rev_growth_1y_lookthru"])
                        if math.isfinite(v):
                            growth_by_date[t][d] = v
            a_path = folder / "etf_assets.csv"
            if a_path.exists():
                adf = pd.read_csv(a_path, index_col="ticker")
                if "total_assets" in adf.columns:
                    for t in tset & set(adf.index):
                        v = _num(adf.loc[t, "total_assets"])
                        if math.isfinite(v) and v > 0:
                            aum_by_date[t][d] = v

    growth_hist = {t: sorted(m.items()) for t, m in growth_by_date.items()}
    aum_hist = {t: sorted(m.items()) for t, m in aum_by_date.items()}
    return growth_hist, aum_hist


def business_health_table(
    tickers: Sequence[str],
    fundamentals_df: pd.DataFrame | None,
    fmp_ratings_df: pd.DataFrame | None,
    growth_hist: Mapping[str, Sequence[tuple[str, float]]],
    cfg: PillarCheckConfig,
) -> pd.DataFrame:
    """Assemble business-demand health facts per pillar (no grades or rankings)."""
    rows: list[dict[str, object]] = []
    for t in tickers:
        row: dict[str, object] = {"ticker": t}
        has_f = fundamentals_df is not None and t in fundamentals_df.index
        f = fundamentals_df.loc[t] if has_f else pd.Series(dtype=object)
        if isinstance(f, pd.DataFrame):
            f = f.iloc[-1]

        w_cov = _num(f.get("weight_covered"))
        g1_cov = _num(f.get("est_rev_growth_1y_lookthru_cov"))
        eff_cov = w_cov * g1_cov if (math.isfinite(w_cov) and math.isfinite(g1_cov)) else NAN
        g0 = _num(f.get("est_rev_growth_0y_lookthru"))
        g1 = _num(f.get("est_rev_growth_1y_lookthru"))
        g1_med = _num(f.get("est_rev_growth_1y_med"))
        prof_w = _num(f.get("profitable_weight"))
        eps_up = _num(f.get("est_eps_up90_1y_share"))
        eps_rev_med = _num(f.get("est_eps_rev90_1y_med"))
        fwd_pe = _num(f.get("fwd_pe_wt"))
        fwd_tr = _num(f.get("fwd_over_trail_pe"))

        fmp_chg = NAN
        if fmp_ratings_df is not None and t in fmp_ratings_df.index:
            fr = fmp_ratings_df.loc[t]
            if isinstance(fr, pd.DataFrame):
                fr = fr.iloc[-1]
            fmp_chg = _num(fr.get("fmp_rec_chg_3m_wt"))

        hist = list(growth_hist.get(t, ()))
        # Count trailing consecutive snapshots/runs with est_rev_growth_1y_lookthru < neg_growth.
        consec_neg = 0
        for _, gv in reversed(hist):
            if gv < cfg.neg_growth:
                consec_neg += 1
            else:
                break
        if consec_neg == 0 and math.isfinite(g1) and g1 < cfg.neg_growth:
            consec_neg = 1

        drift_1y = (hist[-1][1] - hist[0][1]) if len(hist) >= 2 else NAN
        peak_trap = bool(
            math.isfinite(fwd_pe)
            and fwd_pe > 0
            and fwd_pe < cfg.peak_pe_max
            and math.isfinite(g0)
            and math.isfinite(g1)
            and (g0 - g1) > cfg.peak_decel_pp
        )

        row.update(
            {
                "n_holdings": _num(f.get("n_holdings")),
                "weight_cov": w_cov,
                "eff_cov": eff_cov,
                "est_rev_0y": g0,
                "est_rev_1y": g1,
                "est_rev_1y_med": g1_med,
                "rev_1y_drift": drift_1y,
                "hist_obs": len(hist),
                "consec_neg": consec_neg,
                "profitable_w": prof_w,
                "eps_up90": eps_up,
                "eps_rev90_med": eps_rev_med,
                "fwd_pe_wt": fwd_pe,
                "fwd_over_trail": fwd_tr,
                "fmp_rec_chg_3m": fmp_chg,
                "peak_trap": peak_trap,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).set_index("ticker")


def _rel_return_vs_bench(
    close: pd.Series | None, bench: pd.Series | None, lookback_days: int
) -> float:
    if close is None or bench is None or close.empty or bench.empty:
        return NAN
    df = pd.DataFrame({"a": close, "b": bench}).dropna()
    if len(df) <= lookback_days:
        return NAN
    a_r = float(df["a"].iloc[-1] / df["a"].iloc[-1 - lookback_days])
    b_r = float(df["b"].iloc[-1] / df["b"].iloc[-1 - lookback_days])
    return a_r / b_r - 1.0 if b_r > 0 else NAN


def dram_tracking_summary(
    dram_close: pd.Series | None, mem_close: pd.Series | None
) -> dict[str, float]:
    """Compare live `DRAM` closes against the equal-weight 3-maker `MEM` proxy across
    63d, 126d, and since-inception spans, returning tracking error and log-gap z-score."""
    out: dict[str, float] = {
        "n_days": 0.0,
        "dram_ret_full": NAN,
        "mem_ret_full": NAN,
        "gap_full": NAN,
        "gap_ann": NAN,
        "te_ann": NAN,
        "z_score": NAN,
        "gap_63d": NAN,
        "gap_126d": NAN,
    }
    if dram_close is None or mem_close is None or dram_close.empty or mem_close.empty:
        return out
    df = pd.DataFrame({"dram": dram_close, "mem": mem_close}).dropna()
    if len(df) < 10:
        return out
    n_days = len(df) - 1
    out["n_days"] = float(n_days)
    d_ret = float(df["dram"].iloc[-1] / df["dram"].iloc[0] - 1.0)
    m_ret = float(df["mem"].iloc[-1] / df["mem"].iloc[0] - 1.0)
    out["dram_ret_full"] = d_ret
    out["mem_ret_full"] = m_ret
    out["gap_full"] = d_ret - m_ret

    # Use 5-trading-day (weekly) log diffs so US vs Korea timezone offset does not inflate TE.
    df_w = df.iloc[::5]
    log_diff_w = np.log(df_w["dram"] / df_w["dram"].shift(1)) - np.log(
        df_w["mem"] / df_w["mem"].shift(1)
    )
    log_diff_w = log_diff_w.dropna()
    te_ann = (
        float(log_diff_w.std(ddof=1) * math.sqrt(ta.TRADING_DAYS / 5.0))
        if len(log_diff_w) >= 3
        else NAN
    )
    years = n_days / float(ta.TRADING_DAYS)
    log_gap_total = (
        float(np.log((1.0 + d_ret) / (1.0 + m_ret)))
        if (1.0 + d_ret) > 0 and (1.0 + m_ret) > 0
        else NAN
    )
    gap_ann = (
        (math.exp(log_gap_total / years) - 1.0)
        if (years > 0 and math.isfinite(log_gap_total))
        else NAN
    )
    z_score = (
        log_gap_total / (te_ann * math.sqrt(years))
        if (math.isfinite(log_gap_total) and math.isfinite(te_ann) and te_ann > 0 and years > 0)
        else NAN
    )
    out["te_ann"] = te_ann
    out["gap_ann"] = gap_ann
    out["z_score"] = z_score

    for win, key in ((63, "gap_63d"), (126, "gap_126d")):
        if len(df) > win:
            dr = float(df["dram"].iloc[-1] / df["dram"].iloc[-1 - win] - 1.0)
            mr = float(df["mem"].iloc[-1] / df["mem"].iloc[-1 - win] - 1.0)
            out[key] = dr - mr
    return out


SMA_DAYS = 200
REL_12M_DAYS = 252
REL_24M_DAYS = 504

# Trend inputs of the kill-switch, with the closes each one needs (`_rel_return_vs_bench`
# needs lookback + 1 shared rows).
TREND_NEEDS: dict[str, int] = {
    "close_vs_sma200": SMA_DAYS,
    "rel_12m_vs_qqq": REL_12M_DAYS + 1,
    "rel_24m_vs_qqq": REL_24M_DAYS + 1,
}


def _sma_rel(s: pd.Series | None, window: int = SMA_DAYS) -> float:
    if s is None:
        return NAN
    sc = s.dropna()
    if len(sc) < window:
        return NAN
    return float(sc.iloc[-1] / sc.iloc[-window:].mean() - 1.0)


def _trend_metrics(s: pd.Series | None, bench_s: pd.Series | None) -> dict[str, float]:
    return {
        "close_vs_sma200": _sma_rel(s),
        "rel_12m_vs_qqq": _rel_return_vs_bench(s, bench_s, REL_12M_DAYS),
        "rel_24m_vs_qqq": _rel_return_vs_bench(s, bench_s, REL_24M_DAYS),
    }


def wrapper_health_table(
    tickers: Sequence[str],
    facts_df: pd.DataFrame | None,
    aum_hist: Mapping[str, Sequence[tuple[str, float]]],
    closes: Mapping[str, pd.Series],
    *,
    bench: str = "QQQ",
    proxies: Mapping[str, tuple[str, pd.Series]] | None = None,
) -> pd.DataFrame:
    """Assemble ETF wrapper, liquidity, AUM drift, trend, and relative-return facts.

    `nav_prem_pct` is the pack's `close` (daily bar of `quote_date`) over `nav_price`; the
    facts `price` column is a live snapshot taken at build time and is never compared with
    NAV. Trend inputs (`close_vs_sma200`, `rel_*_vs_qqq`) a fund's own history is too short
    for stay blank; when `proxies` maps the ticker to `(name, series)` they are computed on
    that series into the `*_proxy` columns, and `trend_src` says which source the
    kill-switch reads (`own`, `proxy:<name>`, or `short_history`).
    """
    bench_s = closes.get(bench)
    proxies = proxies or {}
    rows: list[dict[str, object]] = []
    for t in tickers:
        has_x = facts_df is not None and t in facts_df.index
        x = facts_df.loc[t] if has_x else pd.Series(dtype=object)
        if isinstance(x, pd.DataFrame):
            x = x.iloc[-1]

        s = closes.get(t)
        sc = s.dropna() if s is not None else pd.Series(dtype=float)
        close_px = _num(x.get("close"))
        if not math.isfinite(close_px) and not sc.empty:
            close_px = float(sc.iloc[-1])

        own = _trend_metrics(s, bench_s)
        sma_fact = _num(x.get("close_over_sma200"))
        if math.isfinite(sma_fact):
            own["close_vs_sma200"] = sma_fact
        sma200_rel = own["close_vs_sma200"]
        dist_hi = _num(x.get("dist_from_252d_high"))
        if not math.isfinite(dist_hi) and not sc.empty:
            dist_hi = float(sc.iloc[-1] / sc.iloc[-min(252, len(sc)) :].max() - 1.0)

        missing = [k for k, v in own.items() if not math.isfinite(v)]
        prox_vals = {f"{k}_proxy": NAN for k in own}
        trend_src = "own"
        if missing:
            p_name, p_series = proxies.get(t, ("", None))
            p_vals = _trend_metrics(p_series, bench_s) if p_series is not None else {}
            used = [k for k in missing if math.isfinite(p_vals.get(k, NAN))]
            for k in used:
                prox_vals[f"{k}_proxy"] = p_vals[k]
            if used:
                trend_src = f"proxy:{p_name}"
            if len(used) < len(missing):
                trend_src = "short_history" if not used else f"{trend_src}+short_history"

        aum = _num(x.get("aum"))
        ah = list(aum_hist.get(t, ()))
        if not math.isfinite(aum) and ah:
            aum = ah[-1][1]
        peak_aum = max((v for _, v in ah), default=NAN)
        if math.isfinite(aum) and (not math.isfinite(peak_aum) or aum > peak_aum):
            peak_aum = aum
        aum_peak_chg = (
            (aum / peak_aum - 1.0)
            if (math.isfinite(aum) and math.isfinite(peak_aum) and peak_aum > 0)
            else NAN
        )

        # Same-session pair: the completed daily close against yfinance's NAV (no NAV date is
        # recorded; it is the latest struck NAV, i.e. the `quote_date` session in a pack).
        nav_val = _num(x.get("nav_price"))
        nav_prem = (
            (close_px / nav_val - 1.0)
            if (math.isfinite(close_px) and math.isfinite(nav_val) and nav_val > 0)
            else NAN
        )

        rows.append(
            {
                "ticker": t,
                "close": close_px,
                "expense_ratio": _num(x.get("expense_ratio")),
                "aum_usd": aum,
                "aum_peak_chg": aum_peak_chg,
                "dollar_vol_20d": _num(x.get("avg_dollar_vol_20d")),
                "nav_prem_pct": nav_prem,
                "close_vs_sma200": sma200_rel,
                "dist_252d_high": dist_hi,
                "rel_12m_vs_qqq": own["rel_12m_vs_qqq"],
                "rel_24m_vs_qqq": own["rel_24m_vs_qqq"],
                "n_closes": float(len(sc)),
                "trend_src": trend_src,
                **prox_vals,
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def portfolio_structure_summary(
    weights: Mapping[str, float],
    closes: Mapping[str, pd.Series],
    constituents_df: pd.DataFrame | None,
    held_weights: Mapping[str, float] | None,
    cfg: PillarCheckConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Compute 1Y cross-pillar correlation, effective bets, look-through stock overlap,
    and drift / dip-cap status vs held positions."""
    tks = list(weights)
    w_tot = sum(weights.values())
    w_norm = {t: float(weights[t]) / w_tot for t in tks}

    # 1Y correlation & risk over shared trading days.
    corr_tks = [*tks, *(b for b in ("QQQ", "SPY") if b not in tks and b in closes)]
    px_df = pd.DataFrame({t: closes[t] for t in corr_tks if t in closes})
    ret_all = (
        hl.aligned_returns(px_df, window=ta.TRADING_DAYS) if not px_df.empty else pd.DataFrame()
    )
    corr_df = ret_all.corr() if not ret_all.empty else pd.DataFrame()

    risk_per = pd.DataFrame()
    risk_sum: dict[str, object] = {}
    if all(t in ret_all.columns for t in tks) and len(ret_all) >= 20:
        risk_per, risk_sum = hl.portfolio_risk(ret_all[tks], w_norm)
        rs = risk_per["risk_share"].dropna().to_numpy(dtype=float)
        eff_bets_rs = float(1.0 / np.sum(rs**2)) if len(rs) and float(np.sum(rs**2)) > 0 else NAN
        c_mat = ret_all[tks].corr().to_numpy(dtype=float)
        wv = np.array([w_norm[t] for t in tks], dtype=float)
        denom = float(wv @ c_mat @ wv)
        eff_bets_corr = float(1.0 / denom) if denom > 0 else NAN
        risk_sum["eff_bets_risk_share"] = eff_bets_rs
        risk_sum["eff_bets_corr"] = eff_bets_corr

        high_pairs = []
        for i, a in enumerate(tks):
            for b in tks[i + 1 :]:
                rho = float(corr_df.loc[a, b])
                if math.isfinite(rho) and rho >= cfg.pair_corr_warn:
                    high_pairs.append(f"{a}/{b} ({rho:.2f})")
        risk_sum["high_corr_pairs"] = high_pairs

    # Look-through stock overlap from constituents.csv.
    overlap_df = pd.DataFrame(columns=["symbol", "holding", "eff_weight", "pillars", "warn"])
    if (
        constituents_df is not None
        and not constituents_df.empty
        and {"etf", "symbol", "weight"} <= set(constituents_df.columns)
    ):
        sub = constituents_df[constituents_df["etf"].isin(tks)].copy()
        if not sub.empty:
            sub["weight"] = pd.to_numeric(sub["weight"], errors="coerce")
            sub = sub.dropna(subset=["weight"])
            sub["eff_weight"] = sub.apply(
                lambda r: float(r["weight"]) * w_norm[str(r["etf"])], axis=1
            )
            grouped = []
            for sym, grp in sub.groupby("symbol", sort=False):
                ew = float(grp["eff_weight"].sum())
                hname = (
                    str(grp["holding"].dropna().iloc[0])
                    if "holding" in grp.columns and not grp["holding"].dropna().empty
                    else ""
                )
                p_list = ", ".join(
                    f"{r['etf']}({float(r['weight']):.1%})"
                    for _, r in grp.sort_values("eff_weight", ascending=False).iterrows()
                )
                grouped.append(
                    {
                        "symbol": str(sym),
                        "holding": hname,
                        "eff_weight": ew,
                        "pillars": p_list,
                        "warn": ew >= cfg.single_stock_warn,
                    }
                )
            overlap_df = (
                pd.DataFrame(grouped)
                .sort_values("eff_weight", ascending=False)
                .head(12)
                .set_index("symbol")
            )

    # Current drift & dip-cap status vs held weights.
    drift_rows = []
    for t in tks:
        cur_w = float(held_weights.get(t, 0.0)) if held_weights is not None else NAN
        ref_w = w_norm[t]
        drift = (cur_w - ref_w) if math.isfinite(cur_w) else NAN
        drift_rows.append(
            {
                "ticker": t,
                "ref_w": ref_w,
                "held_w": cur_w,
                "drift_pp": drift,
                "band_breach": bool(math.isfinite(drift) and abs(drift) >= cfg.band_pp),
                "dip_cap_hit": bool(math.isfinite(drift) and drift >= cfg.deep_dip_cap),
            }
        )
    drift_df = pd.DataFrame(drift_rows).set_index("ticker")
    return corr_df, risk_per, risk_sum, overlap_df, drift_df


def evaluate_kill_switches(
    tickers: Sequence[str],
    biz_df: pd.DataFrame,
    wrap_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    dram_track: Mapping[str, float] | None,
    cfg: PillarCheckConfig,
) -> pd.DataFrame:
    """Apply explicit two-tier (`YELLOW` / `RED`) Kill-Switch rules from `cfg`. Facts + flags only."""
    rows: list[dict[str, object]] = []
    for t in tickers:
        b = biz_df.loc[t]
        w = wrap_df.loc[t]
        d = drift_df.loc[t]
        yellows: list[str] = []
        reds: list[str] = []
        notes: list[str] = []

        g1 = _num(b["est_rev_1y"])
        eff_cov = _num(b["eff_cov"])
        prof = _num(b["profitable_w"])
        eps_up = _num(b["eps_up90"])
        consec_neg = int(b["consec_neg"])
        peak_trap = bool(b["peak_trap"])

        # Trend inputs: the fund's own history first, else its labelled proxy, else the rule
        # cannot be evaluated and says so (`unknown_flags`), never a silent pass.
        trend: dict[str, float] = {}
        trend_tag: dict[str, str] = {}
        src = str(w.get("trend_src", "own"))
        p_label = src.split("+")[0].removeprefix("proxy:") if src.startswith("proxy:") else ""
        for key in TREND_NEEDS:
            val = _num(w.get(key))
            tag = ""
            if not math.isfinite(val):
                val = _num(w.get(f"{key}_proxy"))
                tag = f" ({p_label} proxy)" if math.isfinite(val) else ""
            trend[key], trend_tag[key] = val, tag
        sma200, rel12, rel24 = (
            trend["close_vs_sma200"],
            trend["rel_12m_vs_qqq"],
            trend["rel_24m_vs_qqq"],
        )
        # Both relative rules need close < SMA200: a known SMA200 at or above it settles
        # them, so a missing rel_* is unknown only when the SMA200 gate is unknown or open.
        unknowns = [k for k in TREND_NEEDS if not math.isfinite(trend[k])]
        if math.isfinite(sma200) and sma200 >= 0.0:
            unknowns = []
        n_raw = _num(w.get("n_closes"))
        n_c = int(n_raw) if math.isfinite(n_raw) else 0
        unk_txt = ""
        if unknowns:
            unk_txt = (
                f"short_history (n={n_c} closes; not evaluated: {', '.join(unknowns)}; "
                f"need {', '.join(str(TREND_NEEDS[k]) for k in unknowns)})"
            )
        if p_label:
            notes.append(f"trend rules read {p_label} proxy where own history is short (n={n_c})")
        aum = _num(w["aum_usd"])
        aum_chg = _num(w["aum_peak_chg"])
        dvol = _num(w["dollar_vol_20d"])

        # Data coverage / equity-fundamentals availability.
        has_biz = math.isfinite(g1) or math.isfinite(prof) or math.isfinite(eps_up)
        if not has_biz:
            notes.append("no equity fundamentals in pack (commodity/non-watchlist)")
        elif math.isfinite(eff_cov) and eff_cov < cfg.min_effective_cov:
            yellows.append(f"low_eff_cov ({eff_cov:.0%} < {cfg.min_effective_cov:.0%})")
        if t == "DRAM":
            notes.append("swap ~43% NAV unseen in constituents.csv — verify quarterly SOI")

        # Weight cap alert (pauses 100% dip-DCA routing).
        if bool(d["dip_cap_hit"]):
            yellows.append(
                f"dip_cap_hit (drift {float(d['drift_pp']):+.1%} >= +{cfg.deep_dip_cap:.0%})"
            )

        # Fundamental YELLOW / RED checks.
        if math.isfinite(g1):
            if g1 < cfg.neg_growth and consec_neg >= cfg.consec_neg_red:
                reds.append(f"neg_rev_1y_x{consec_neg} ({g1:+.1%} < {cfg.neg_growth:.0%})")
            elif g1 < cfg.slow_growth:
                yellows.append(f"slow_rev_1y ({g1:+.1%} < {cfg.slow_growth:.0%})")
        if math.isfinite(eps_up) and eps_up < cfg.eps_breadth_yellow:
            yellows.append(f"weak_eps_breadth ({eps_up:.0%} < {cfg.eps_breadth_yellow:.0%})")
        if math.isfinite(prof) and prof < cfg.profitable_yellow:
            yellows.append(f"low_profitable_w ({prof:.0%} < {cfg.profitable_yellow:.0%})")
        if peak_trap:
            yellows.append(
                f"cyclical_peak_trap (fwd_pe {_num(b['fwd_pe_wt']):.1f}x, "
                f"rev 0y {_num(b['est_rev_0y']):+.0%}->1y {g1:+.0%})"
            )
        if (
            math.isfinite(g1)
            and g1 < cfg.neg_growth
            and math.isfinite(eps_up)
            and eps_up < cfg.eps_breadth_red
            and math.isfinite(prof)
            and prof < cfg.profitable_red
        ):
            reds.append("triple_biz_breakdown (neg rev_1y + eps_up<30% + prof<50%)")

        # Relative structural breakdown checks (only when below SMA200).
        below_sma = math.isfinite(sma200) and sma200 < 0.0
        sma_tag = trend_tag["close_vs_sma200"]
        if below_sma and math.isfinite(rel24) and rel24 <= cfg.rel_qqq_24m_red:
            reds.append(
                f"rel_24m_breakdown{trend_tag['rel_24m_vs_qqq']} "
                f"({rel24:+.1%} <= {cfg.rel_qqq_24m_red:.0%}, <SMA200{sma_tag})"
            )
        elif below_sma and math.isfinite(rel12) and rel12 <= cfg.rel_qqq_12m_yellow:
            yellows.append(
                f"rel_12m_lag{trend_tag['rel_12m_vs_qqq']} "
                f"({rel12:+.1%} <= {cfg.rel_qqq_12m_yellow:.0%}, <SMA200{sma_tag})"
            )

        # ETF wrapper / structural health checks.
        if math.isfinite(aum) and aum < cfg.aum_red_usd:
            reds.append(f"tiny_aum (${aum / 1e6:.0f}M < ${cfg.aum_red_usd / 1e6:.0f}M)")
        if (
            math.isfinite(aum_chg)
            and aum_chg <= -cfg.aum_drop_red
            and (not math.isfinite(dvol) or dvol < cfg.dollar_vol_red_usd)
        ):
            reds.append(f"aum_collapse ({aum_chg:+.0%} + low $vol)")
        elif math.isfinite(aum_chg) and aum_chg <= -cfg.aum_drop_yellow:
            yellows.append(f"aum_outflow ({aum_chg:+.0%} <= -{cfg.aum_drop_yellow:.0%})")
        if math.isfinite(dvol) and dvol < cfg.dollar_vol_red_usd:
            yellows.append(
                f"low_liquidity (${dvol / 1e6:.1f}M/d < ${cfg.dollar_vol_red_usd / 1e6:.0f}M)"
            )

        # DRAM vs MEM tracking check.
        if t == "DRAM" and dram_track:
            nd = _num(dram_track.get("n_days"))
            ga = _num(dram_track.get("gap_ann"))
            zs = _num(dram_track.get("z_score"))
            if (
                math.isfinite(nd)
                and nd >= cfg.dram_min_days
                and math.isfinite(ga)
                and ga <= cfg.dram_lag_ann_yellow
                and math.isfinite(zs)
                and zs <= cfg.dram_lag_z_yellow
            ):
                yellows.append(f"dram_vs_mem_lag ({ga:+.1%}/yr, z={zs:.2f})")

        if reds:
            status = "RED"
        elif yellows:
            status = "YELLOW"
        elif not has_biz or unknowns:
            status = "UNKNOWN"
        else:
            status = "OK"

        rows.append(
            {
                "ticker": t,
                "status": status,
                "red_flags": "; ".join(reds) if reds else "none",
                "yellow_flags": "; ".join(yellows) if yellows else "none",
                "unknown_flags": f"UNKNOWN: {unk_txt}" if unknowns else "none",
                "data_notes": "; ".join(notes) if notes else "ok",
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def format_pillar_check_md(
    *,
    source_label: str,
    pack_date: str,
    as_of: str | None,
    ks_df: pd.DataFrame,
    biz_df: pd.DataFrame,
    wrap_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    risk_per: pd.DataFrame,
    risk_sum: Mapping[str, object],
    overlap_df: pd.DataFrame,
    drift_df: pd.DataFrame,
    dram_track: Mapping[str, float] | None,
) -> str:
    """Render the full 6-month Pillar Health & Kill-Switch report as Markdown."""
    lines = [
        "# 6-Month Multi-Pillar Health & Kill-Switch Diagnostic",
        "",
        "> **เพื่อการศึกษาเชิงทฤษฎีเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน** — "
        "รายงานข้อเท็จจริงและธงเตือน `OK` / `YELLOW` / `RED` / `UNKNOWN` ตามเกณฑ์ใน `config/run.yaml` "
        "ไม่มีการจัดอันดับหรือกำหนดน้ำหนักเป้าหมาย (`src/prior.py` คือที่เดียวที่โค้ดจัดอันดับ). "
        "อ้างอิง `business-test` / `consensus-test` / `rating-test` (no evidence สำหรับการจัดอันดับ): "
        "ธงเตือนคือระบบตรวจวิทยานิพนธ์และคุมความเสี่ยงการพังถาวรของเสา เจ้าของเป็นผู้ตรวจสอบและตัดสินใจขั้นสุดท้าย.",
        "",
        f"- **Pillars evaluated:** {source_label}",
        f"- **Evidence pack date:** `{pack_date}` | **Price cutoff (`--as-of`):** `{as_of or 'latest completed US close'}`",
        "",
        "## 1. Two-Tier Kill-Switch Summary",
        "",
        frame_md(ks_df, digits=3),
        "",
        "## 2. Business & Demand Trajectory",
        "",
        frame_md(biz_df, digits=3),
        "",
        "## 3. ETF Wrapper, Liquidity & Relative Trend vs QQQ",
        "",
        frame_md(wrap_df, digits=3),
        "",
        "- `nav_prem_pct` = pack `close` (completed daily bar) / `nav_price` - 1; the live "
        "`price` snapshot is not used. `trend_src` says what the trend rules read: `own` "
        "history, a labelled `proxy:<name>` (values in `*_proxy`, never in the fund's own "
        "columns), or `short_history` (rule not evaluated, see `unknown_flags`).",
        "",
    ]

    if dram_track and _num(dram_track.get("n_days")) > 0:
        dt_df = pd.DataFrame(
            [
                {
                    "pair": "DRAM vs MEM (3-maker equal proxy)",
                    "n_days": int(dram_track["n_days"]),
                    "dram_full": dram_track["dram_ret_full"],
                    "mem_full": dram_track["mem_ret_full"],
                    "gap_full": dram_track["gap_full"],
                    "gap_ann": dram_track["gap_ann"],
                    "te_ann": dram_track["te_ann"],
                    "z_score": dram_track["z_score"],
                    "gap_63d": dram_track["gap_63d"],
                    "gap_126d": dram_track["gap_126d"],
                }
            ]
        ).set_index("pair")
        lines += [
            "### DRAM Structural Tracking Monitor",
            "",
            frame_md(dt_df, digits=3),
            "",
            "- *Note:* Roundhill `DRAM` holds ~43% NAV via total return swaps (e.g., Micron) "
            "not shown in yfinance `constituents.csv`; inspect the latest quarterly Schedule of "
            "Investments for swap spread and counterparty updates.",
            "",
        ]

    lines += ["## 4. Cross-Pillar Concentration, Correlation & Look-Through Overlap", ""]
    if risk_sum:
        pairs_txt = ", ".join(risk_sum.get("high_corr_pairs", [])) or "none"  # type: ignore[arg-type]
        lines += [
            f"- **1Y Replay Risk ({risk_sum.get('start')}..{risk_sum.get('end')}, "
            f"{risk_sum.get('n_days')} days):** Ann Vol `{_num(risk_sum.get('ann_vol')):.1%}` | "
            f"Max DD `{_num(risk_sum.get('max_drawdown')):.1%}` | "
            f"Worst 21d `{_num(risk_sum.get('worst_21d')):.1%}` | "
            f"Eff. Independent Bets (risk-share / corr): "
            f"`{_num(risk_sum.get('eff_bets_risk_share')):.2f}` / "
            f"`{_num(risk_sum.get('eff_bets_corr')):.2f}` | "
            f"High-corr pairs: `{pairs_txt}`",
            "",
        ]
    if not risk_per.empty:
        lines += ["### Risk Contribution per Pillar", "", frame_md(risk_per, digits=3), ""]
    if not corr_df.empty:
        lines += ["### 1Y Daily Return Correlation Matrix", "", frame_md(corr_df, digits=2), ""]
    if not overlap_df.empty:
        lines += [
            "### Top Look-Through Single-Stock Overlap (Direct Holdings Only)",
            "",
            frame_md(overlap_df, digits=3),
            "",
        ]
    lines += [
        "### Weight Drift & `deep_dip_cap` Status vs `config/holdings.yaml`",
        "",
        frame_md(drift_df, digits=3),
        "",
    ]
    return "\n".join(lines)


def _fill_non_watchlist_data(
    missing: Sequence[str],
    facts_df: pd.DataFrame | None,
    fund_df: pd.DataFrame | None,
    const_df: pd.DataFrame | None,
    as_of: str | None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    """Fetch live facts/fundamentals/constituents on demand for non-watchlist pillars (e.g. VGT, GLD)."""
    if not missing or as_of is not None:
        return facts_df, fund_df, const_df
    from datetime import datetime

    import yfinance as yf

    import collect
    import fundamentals as fu

    ohlcv = collect._download(list(missing), "3mo")
    now_ny = datetime.now(ta.NY_TZ)
    f_rows = []
    for t in missing:
        try:
            info = yf.Ticker(t).info or {}
        except Exception:
            info = {}
        dvol_20d = NAN
        last_close = NAN
        df_t = ohlcv.get(t)
        if df_t is not None and not df_t.empty and {"Close", "Volume"} <= set(df_t.columns):
            done_df = ta.drop_unfinished_bar(df_t.dropna(subset=["Close"]), now_ny)[0]
            if not done_df.empty:
                dvol_20d = float((done_df["Close"] * done_df["Volume"]).tail(20).mean())
                last_close = float(done_df["Close"].iloc[-1])
        f_rows.append(
            {
                "ticker": t,
                "close": last_close,
                "aum": info.get("totalAssets"),
                "expense_ratio": info.get("netExpenseRatio"),
                "avg_dollar_vol_20d": dvol_20d,
                "price": info.get("regularMarketPrice") or info.get("previousClose"),
                "nav_price": info.get("navPrice"),
            }
        )
    if f_rows:
        add_x = pd.DataFrame(f_rows).set_index("ticker")
        facts_df = add_x if facts_df is None else pd.concat([facts_df, add_x])
        facts_df = facts_df[~facts_df.index.duplicated(keep="first")]

    try:
        res = fu.fundamentals_table(list(missing), with_constituents=True, with_fmp=False)
        add_fund, add_const = res  # type: ignore[misc]
        if not add_fund.empty:
            add_f = add_fund.set_index("etf") if "etf" in add_fund.columns else add_fund
            fund_df = add_f if fund_df is None else pd.concat([fund_df, add_f])
            fund_df = fund_df[~fund_df.index.duplicated(keep="first")]
        if not add_const.empty:
            const_df = (
                add_const
                if const_df is None
                else pd.concat([const_df, add_const], ignore_index=True)
            )
    except Exception as exc:
        print(f"on-demand fundamentals fill skipped for {list(missing)} ({exc})")
    return facts_df, fund_df, const_df


def _fetch_live_closes(
    tickers: Sequence[str], as_of: str | None, period: str = "5y"
) -> tuple[dict[str, pd.Series], pd.Series | None]:
    import collect
    import growth_replay as gr
    from etf_universe import RUN_CONFIG

    need = set(tickers) | {"QQQ", "SPY"}
    lev_cfg = RUN_CONFIG["leverage_test"]
    basket_cfg = lev_cfg["basket"]
    if "DRAM" in tickers:
        need.update([*basket_cfg["members"], basket_cfg["fx"]])
    px = collect._download(sorted(need), period)
    done = collect.completed_closes(px, as_of)
    closes = {t: done[t] for t in need if t in done}
    mem_s = None
    if "DRAM" in tickers:
        fee_core = float(lev_cfg["pairs"]["BASKET"]["fee_core"])
        mem_s = gr.build_memory_proxy(closes, basket_cfg, fee_core)
    return closes, mem_s


def main(argv: Sequence[str] | None = None) -> None:
    import runmeta
    from etf_universe import RUN_CONFIG

    p = argparse.ArgumentParser(description="6-month Multi-Pillar health & Kill-Switch diagnostic.")
    p.add_argument(
        "--pillars",
        default=None,
        help="comma-separated TICKER=WEIGHT mix (default: current config/holdings.yaml)",
    )
    p.add_argument(
        "--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD point-in-time cutoff"
    )
    p.add_argument("--run-date", type=ta.iso_date, default=None, help="specific evidence pack date")
    p.add_argument(
        "--no-live-fill",
        action="store_true",
        help="do not fetch on-demand fundamentals for non-watchlist tickers",
    )
    p.add_argument("--stem", default=None, help="output path stem (default data/pillar_check)")
    p.add_argument(
        "--holdings",
        default=None,
        help="holdings YAML read for held weights / drift (default config/holdings.yaml)",
    )
    args = p.parse_args(argv)

    cfg = PillarCheckConfig.from_mapping(RUN_CONFIG.get("pillar_check"))
    weights, source_label = load_pillar_weights(args.pillars, args.holdings)
    tks = list(weights)

    avail_runs = [d for d in runs.list_runs() if args.as_of is None or d <= args.as_of]
    if not avail_runs:
        raise SystemExit("no completed make brief packs found under analysis/runs/")
    pack_date = args.run_date or avail_runs[-1]
    pack = runs.load_run(pack_date)
    fmp_path = runs.RUNS_DIR / pack_date / "fmp_ratings.csv"
    fmp_df = pd.read_csv(fmp_path, index_col="etf") if fmp_path.exists() else None

    facts_df, fund_df, const_df = pack.facts, pack.fundamentals, pack.constituents
    missing_from_pack = [t for t in tks if fund_df is None or t not in fund_df.index]
    if missing_from_pack and not args.no_live_fill:
        facts_df, fund_df, const_df = _fill_non_watchlist_data(
            missing_from_pack, facts_df, fund_df, const_df, args.as_of
        )

    closes, mem_s = _fetch_live_closes(tks, args.as_of)
    growth_hist, aum_hist = collect_pack_history(tks, as_of=args.as_of)

    # Read actual holdings for drift & dip-cap comparison (if file exists).
    held_weights: dict[str, float] | None = None
    held_label = "none"
    try:
        h_doc = hl.load_holdings(args.holdings)
        h_pos = hl.positions_frame(h_doc)
        hv = pd.to_numeric(h_pos["value_usd"], errors="coerce").dropna()
        if float(hv.sum()) > 0:
            held_weights = {str(k): float(v) / float(hv.sum()) for k, v in hv.items()}
            held_label = f"{args.holdings or 'config/holdings.yaml'} (as_of {h_doc.get('as_of')})"
    except Exception:
        held_weights = None
    source_label = f"{source_label}; held weights from {held_label}"

    dram_track = dram_tracking_summary(closes.get("DRAM"), mem_s) if "DRAM" in tks else None
    proxies = {"DRAM": ("MEM", mem_s)} if mem_s is not None and not mem_s.empty else None
    biz_df = business_health_table(tks, fund_df, fmp_df, growth_hist, cfg)
    wrap_df = wrapper_health_table(tks, facts_df, aum_hist, closes, proxies=proxies)
    corr_df, risk_per, risk_sum, overlap_df, drift_df = portfolio_structure_summary(
        weights, closes, const_df, held_weights, cfg
    )
    ks_df = evaluate_kill_switches(tks, biz_df, wrap_df, drift_df, dram_track, cfg)

    md = format_pillar_check_md(
        source_label=source_label,
        pack_date=pack_date,
        as_of=args.as_of,
        ks_df=ks_df,
        biz_df=biz_df,
        wrap_df=wrap_df,
        corr_df=corr_df,
        risk_per=risk_per,
        risk_sum=risk_sum,
        overlap_df=overlap_df,
        drift_df=drift_df,
        dram_track=dram_track,
    )

    default_name = "pillar_check" if args.as_of is None else f"pillar_check_asof_{args.as_of}"
    stem = Path(args.stem or _ROOT / "data" / default_name)
    stem.parent.mkdir(parents=True, exist_ok=True)
    merged = ks_df.join(biz_df).join(wrap_df).join(drift_df)
    merged.to_csv(stem.with_suffix(".csv"))
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(
        stem.with_suffix(".csv"),
        runmeta.run_meta(as_of=args.as_of, pack_date=pack_date, pillars=weights),
    )
    print(md)


if __name__ == "__main__":
    main()
