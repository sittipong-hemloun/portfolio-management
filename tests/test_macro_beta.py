"""Unit tests for Factor Sensitivity & Macro Beta Decomposition in analytics.py. Offline, synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import analytics as ta


def test_factor_beta_univariate():
    dates = pd.date_range("2025-01-01", periods=100, freq="B")
    np.random.seed(42)

    # Factor daily returns
    f_ret = np.random.normal(0.0005, 0.01, size=len(dates))
    # Asset has beta = 1.5 against factor
    y_ret = 1.5 * f_ret + np.random.normal(0, 0.002, size=len(dates))

    f_px = pd.Series(100.0 * np.cumprod(1.0 + f_ret), index=dates)
    y_px = pd.Series(50.0 * np.cumprod(1.0 + y_ret), index=dates)

    beta = ta.factor_beta(y_px, f_px, window=90)
    assert beta is not None
    assert abs(beta - 1.5) < 0.15


def _yield_level(changes_pp, start=4.2):
    """A 10Y yield quoted like ^TNX: in percent (4.2 = 4.20%)."""
    return start + np.cumsum(changes_pp)


def _three_factor_world(n=260, seed=123, tnx_beta=-0.13):
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    d_tnx = rng.normal(0, 0.05, n)  # daily yield change, percentage points
    ret_dxy = rng.normal(0, 0.005, n)
    ret_wti = rng.normal(0, 0.02, n)
    ret_y = tnx_beta * d_tnx + 1.8 * ret_dxy + 0.4 * ret_wti + 0.0002
    factors = pd.DataFrame(
        {
            "tnx": _yield_level(d_tnx),
            "dxy": 100.0 * np.cumprod(1.0 + ret_dxy),
            "wti": 100.0 * np.cumprod(1.0 + ret_wti),
        },
        index=dates,
    )
    return pd.Series(50.0 * np.cumprod(1.0 + ret_y), index=dates), factors


def test_macro_beta_decomposition_exact_recovery():
    """A yield factor is measured in percentage-point CHANGES, so its beta is the
    ETF return per +1.00pp (100bp) move: -0.13 = -13% per +100bp, about what
    TLT shows. Price factors stay in % returns. R2 = 1 on noise-free data."""
    y, factors = _three_factor_world()
    decomp = ta.macro_beta_decomposition(y, factors, window=252, diff_cols=("tnx",))
    assert abs(decomp["tnx"] - (-0.13)) < 0.002
    assert abs(decomp["dxy"] - 1.8) < 0.02
    assert abs(decomp["wti"] - 0.4) < 0.02
    assert decomp["macro_r2"] > 0.99


def test_yield_beta_scales_with_the_quote_unit_and_its_tstat_does_not():
    """Quoting the yield x10 (some feeds do) divides its beta by 10; the t-stat,
    which is what says whether the beta is distinguishable from zero, is unchanged."""
    rng = np.random.default_rng(7)
    y, factors = _three_factor_world()
    y = y * np.exp(np.cumsum(rng.normal(0, 0.004, len(y))))  # add noise: finite t-stats
    a = ta.macro_beta_decomposition(y, factors, window=252, diff_cols=("tnx",))
    b = ta.macro_beta_decomposition(
        y, factors.assign(tnx=factors["tnx"] * 10), window=252, diff_cols=("tnx",)
    )
    assert b["tnx"] == pytest.approx(a["tnx"] / 10, abs=1e-4)  # betas round to 4 dp
    assert b["tnx_tstat"] == pytest.approx(a["tnx_tstat"], abs=0.01)  # t-stats to 2 dp


def test_tstat_separates_a_real_factor_from_noise():
    """KRE and SMH 10Y betas came out with |t| ~ 0.3 on real data: a number that
    looks like a sensitivity but is indistinguishable from zero."""
    n = 260
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    rng = np.random.default_rng(11)
    real, noise = rng.normal(0, 0.01, n), rng.normal(0, 0.01, n)
    ret_y = 1.0 * real + rng.normal(0, 0.01, n)
    factors = pd.DataFrame(
        {
            "real": 100 * np.cumprod(1 + real),
            "noise": 100 * np.cumprod(1 + noise),
        },
        index=dates,
    )
    y = pd.Series(50 * np.cumprod(1 + ret_y), index=dates)
    out = ta.macro_beta_decomposition(y, factors, window=252)
    assert out["real_tstat"] > 10
    assert abs(out["noise_tstat"]) < 3


def test_collinear_factors_give_no_betas():
    """Two identical factors cannot be told apart; any split of the beta between
    them is arbitrary, so nothing is reported."""
    y, factors = _three_factor_world()
    out = ta.macro_beta_decomposition(y, factors.assign(wti=factors["dxy"]), window=252)
    assert out["dxy"] is None and out["wti"] is None
    assert out["dxy_tstat"] is None and out["macro_r2"] is None


def test_macro_beta_handles_edge_cases():
    dates = pd.date_range("2025-01-01", periods=10, freq="B")
    y_short = pd.Series(range(10), index=dates)
    f_short = pd.DataFrame({"tnx": range(10), "dxy": range(10)}, index=dates)

    # Series too short
    decomp = ta.macro_beta_decomposition(y_short, f_short, window=252)
    assert decomp["tnx"] is None
    assert decomp["macro_r2"] is None

    # Zero variance factor (constant prices)
    dates_long = pd.date_range("2025-01-01", periods=60, freq="B")
    y_long = pd.Series(np.random.normal(100, 1, 60), index=dates_long)
    f_const = pd.DataFrame(
        {"tnx": [100.0] * 60, "dxy": np.random.normal(100, 1, 60)}, index=dates_long
    )
    decomp_const = ta.macro_beta_decomposition(y_long, f_const, window=50)
    assert decomp_const["tnx"] is None
    assert decomp_const["macro_r2"] is None


def test_analytics_has_no_scoring_symbols():
    banned = {"score", "rank", "composite", "recommend", "signal", "rating"}
    present = {n for n in dir(ta) if not n.startswith("_")}
    assert banned.isdisjoint(present), f"scoring leaked in: {banned & present}"
