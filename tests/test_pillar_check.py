"""Offline unit tests for src/pillar_check.py (synthetic data, zero network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import pillar_check as pc


def _walk(n: int = 600, drift: float = 0.0005, vol: float = 0.01, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    return pd.Series(100.0 * np.exp(np.cumsum(rng.normal(drift, vol, n))), index=idx)


def test_yellow_and_red_flags_trigger_deterministically():
    cfg = pc.PillarCheckConfig()
    fund_df = pd.DataFrame(
        [
            {
                "etf": "HEALTHY",
                "n_holdings": 25,
                "weight_covered": 0.90,
                "est_rev_growth_0y_lookthru": 0.25,
                "est_rev_growth_1y_lookthru": 0.22,
                "est_rev_growth_1y_lookthru_cov": 0.90,
                "est_rev_growth_1y_med": 0.20,
                "profitable_weight": 0.95,
                "est_eps_up90_1y_share": 0.80,
                "est_eps_rev90_1y_med": 0.05,
                "fwd_pe_wt": 22.0,
                "fwd_over_trail_pe": 0.85,
            },
            {
                "etf": "PEAK",
                "n_holdings": 10,
                "weight_covered": 0.80,
                "est_rev_growth_0y_lookthru": 0.90,
                "est_rev_growth_1y_lookthru": 0.15,
                "est_rev_growth_1y_lookthru_cov": 0.80,
                "est_rev_growth_1y_med": 0.14,
                "profitable_weight": 0.90,
                "est_eps_up90_1y_share": 0.70,
                "est_eps_rev90_1y_med": 0.02,
                "fwd_pe_wt": 3.2,
                "fwd_over_trail_pe": 0.40,
            },
            {
                "etf": "BROKEN",
                "n_holdings": 20,
                "weight_covered": 0.85,
                "est_rev_growth_0y_lookthru": -0.05,
                "est_rev_growth_1y_lookthru": -0.08,
                "est_rev_growth_1y_lookthru_cov": 0.85,
                "est_rev_growth_1y_med": -0.06,
                "profitable_weight": 0.35,
                "est_eps_up90_1y_share": 0.20,
                "est_eps_rev90_1y_med": -0.15,
                "fwd_pe_wt": 18.0,
                "fwd_over_trail_pe": 1.15,
            },
        ]
    ).set_index("etf")

    growth_hist = {
        "HEALTHY": [("2026-06-01", 0.20), ("2026-12-01", 0.22)],
        "PEAK": [("2026-06-01", 0.30), ("2026-12-01", 0.15)],
        "BROKEN": [("2026-06-01", -0.04), ("2026-12-01", -0.08)],
    }
    biz = pc.business_health_table(["HEALTHY", "PEAK", "BROKEN"], fund_df, None, growth_hist, cfg)
    assert bool(biz.loc["PEAK", "peak_trap"]) is True
    assert int(biz.loc["BROKEN", "consec_neg"]) == 2

    idx = pd.bdate_range("2023-01-02", periods=600)
    closes = {
        "QQQ": pd.Series(np.linspace(100.0, 150.0, len(idx)), index=idx),
        "SPY": pd.Series(np.linspace(100.0, 130.0, len(idx)), index=idx),
        "HEALTHY": pd.Series(np.linspace(100.0, 180.0, len(idx)), index=idx),
        "PEAK": pd.Series(np.linspace(100.0, 160.0, len(idx)), index=idx),
        "BROKEN": pd.Series(np.linspace(100.0, 50.0, len(idx)), index=idx),
    }
    facts_df = pd.DataFrame(
        [
            {"ticker": "HEALTHY", "aum": 5e9, "avg_dollar_vol_20d": 1e8, "expense_ratio": 0.35},
            {"ticker": "PEAK", "aum": 2e9, "avg_dollar_vol_20d": 5e7, "expense_ratio": 0.65},
            {"ticker": "BROKEN", "aum": 5e7, "avg_dollar_vol_20d": 1e6, "expense_ratio": 0.75},
        ]
    ).set_index("ticker")
    wrap = pc.wrapper_health_table(["HEALTHY", "PEAK", "BROKEN"], facts_df, {}, closes)
    drift = pd.DataFrame(
        [
            {
                "ticker": "HEALTHY",
                "ref_w": 0.4,
                "held_w": 0.4,
                "drift_pp": 0.0,
                "band_breach": False,
                "dip_cap_hit": False,
            },
            {
                "ticker": "PEAK",
                "ref_w": 0.3,
                "held_w": 0.5,
                "drift_pp": 0.2,
                "band_breach": True,
                "dip_cap_hit": True,
            },
            {
                "ticker": "BROKEN",
                "ref_w": 0.3,
                "held_w": 0.1,
                "drift_pp": -0.2,
                "band_breach": True,
                "dip_cap_hit": False,
            },
        ]
    ).set_index("ticker")

    ks = pc.evaluate_kill_switches(["HEALTHY", "PEAK", "BROKEN"], biz, wrap, drift, None, cfg)
    assert ks.loc["HEALTHY", "status"] == "OK"
    assert ks.loc["PEAK", "status"] == "YELLOW"
    assert "cyclical_peak_trap" in str(ks.loc["PEAK", "yellow_flags"])
    assert "dip_cap_hit" in str(ks.loc["PEAK", "yellow_flags"])
    assert ks.loc["BROKEN", "status"] == "RED"
    red_txt = str(ks.loc["BROKEN", "red_flags"])
    assert "neg_rev_1y_x2" in red_txt and "rel_24m_breakdown" in red_txt and "tiny_aum" in red_txt


def test_missing_equity_fundamentals_returns_unknown_not_false_ok():
    cfg = pc.PillarCheckConfig()
    biz = pc.business_health_table(
        ["GLD"], pd.DataFrame(index=pd.Index([], name="etf")), None, {}, cfg
    )
    idx = pd.bdate_range("2023-01-02", periods=300)
    closes = {
        "GLD": pd.Series(np.linspace(100.0, 120.0, len(idx)), index=idx),
        "QQQ": pd.Series(np.linspace(100.0, 120.0, len(idx)), index=idx),
    }
    facts = pd.DataFrame([{"ticker": "GLD", "aum": 6e10, "avg_dollar_vol_20d": 1e9}]).set_index(
        "ticker"
    )
    wrap = pc.wrapper_health_table(["GLD"], facts, {}, closes)
    drift = pd.DataFrame(
        [
            {
                "ticker": "GLD",
                "ref_w": 1.0,
                "held_w": np.nan,
                "drift_pp": np.nan,
                "band_breach": False,
                "dip_cap_hit": False,
            }
        ]
    ).set_index("ticker")
    ks = pc.evaluate_kill_switches(["GLD"], biz, wrap, drift, None, cfg)
    assert ks.loc["GLD", "status"] == "UNKNOWN"


def test_lookthru_overlap_sums_across_pillars_and_warns_above_cap():
    cfg = pc.PillarCheckConfig(single_stock_warn=0.15)
    closes = {"A": _walk(seed=1), "B": _walk(seed=2), "QQQ": _walk(seed=3), "SPY": _walk(seed=4)}
    const = pd.DataFrame(
        [
            {"etf": "A", "symbol": "NVDA", "holding": "NVIDIA", "weight": 0.20},
            {"etf": "B", "symbol": "NVDA", "holding": "NVIDIA", "weight": 0.15},
            {"etf": "A", "symbol": "MU", "holding": "Micron", "weight": 0.05},
        ]
    )
    corr, risk_per, risk_sum, overlap, drift = pc.portfolio_structure_summary(
        {"A": 0.6, "B": 0.4}, closes, const, {"A": 0.78, "B": 0.22}, cfg
    )
    # NVDA effective weight = 0.6 * 0.20 + 0.4 * 0.15 = 0.18 (>= 0.15 warn!).
    assert overlap.loc["NVDA", "eff_weight"] == pytest.approx(0.18)
    assert bool(overlap.loc["NVDA", "warn"]) is True
    assert bool(overlap.loc["MU", "warn"]) is False
    assert bool(drift.loc["A", "dip_cap_hit"]) is True
    assert not corr.empty and not risk_per.empty and risk_sum["eff_bets_corr"] > 1.0


def test_dram_tracking_check_flags_only_when_lag_and_z_breach():
    idx = pd.bdate_range("2025-01-02", periods=200)
    mem = pd.Series(100.0 * (1.001 ** np.arange(len(idx))), index=idx)
    # DRAM lags MEM steadily by ~25%/yr with low noise -> strong negative z-score.
    rng = np.random.default_rng(7)
    noise = np.exp(np.cumsum(rng.normal(0.0, 0.002, len(idx))))
    dram_lag = mem * np.exp(-0.25 * np.arange(len(idx)) / 252.0) * noise
    tr = pc.dram_tracking_summary(dram_lag, mem)
    assert tr["n_days"] == 199.0
    assert tr["gap_ann"] < -0.15
    assert tr["z_score"] < -1.5


def test_report_contains_honesty_note_and_no_rank_or_target_weight():
    cfg = pc.PillarCheckConfig()
    closes = {
        "A": _walk(seed=10),
        "B": _walk(seed=11),
        "QQQ": _walk(seed=12),
        "SPY": _walk(seed=13),
    }
    biz = pc.business_health_table(["A", "B"], None, None, {}, cfg)
    wrap = pc.wrapper_health_table(["A", "B"], None, {}, closes)
    corr, rper, rsum, ov, drift = pc.portfolio_structure_summary(
        {"A": 0.5, "B": 0.5}, closes, None, None, cfg
    )
    ks = pc.evaluate_kill_switches(["A", "B"], biz, wrap, drift, None, cfg)
    md = pc.format_pillar_check_md(
        source_label="CLI --pillars (A=50,B=50)",
        pack_date="2026-12-04",
        as_of="2026-12-04",
        ks_df=ks,
        biz_df=biz,
        wrap_df=wrap,
        corr_df=corr,
        risk_per=rper,
        risk_sum=rsum,
        overlap_df=ov,
        drift_df=drift,
        dram_track=None,
    )
    assert "เพื่อการศึกษาเชิงทฤษฎีเท่านั้น" in md
    assert "business-test" in md
    assert "target weight" not in md.lower()
    assert "grade" not in md.lower()
