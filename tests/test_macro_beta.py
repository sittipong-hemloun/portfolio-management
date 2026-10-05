"""Unit tests for Factor Sensitivity & Macro Beta Decomposition in analytics.py. Offline, synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd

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


def test_macro_beta_decomposition_exact_recovery():
    """Verify OLS decomposition recovers exact known beta weights and R2 = 1.0 on clean data."""
    dates = pd.date_range("2025-01-01", periods=260, freq="B")
    np.random.seed(123)

    # 3 uncorrelated random factors
    ret_tnx = np.random.normal(0, 0.01, size=len(dates))
    ret_dxy = np.random.normal(0, 0.005, size=len(dates))
    ret_wti = np.random.normal(0, 0.02, size=len(dates))

    # Known linear combination: y = -0.5*tnx + 1.8*dxy + 0.4*wti
    ret_y = -0.5 * ret_tnx + 1.8 * ret_dxy + 0.4 * ret_wti + 0.0002

    factors_df = pd.DataFrame(
        {
            "tnx": 100.0 * np.cumprod(1.0 + ret_tnx),
            "dxy": 100.0 * np.cumprod(1.0 + ret_dxy),
            "wti": 100.0 * np.cumprod(1.0 + ret_wti),
        },
        index=dates,
    )
    y_px = pd.Series(50.0 * np.cumprod(1.0 + ret_y), index=dates)

    decomp = ta.macro_beta_decomposition(y_px, factors_df, window=252)

    assert decomp["tnx"] is not None
    assert decomp["dxy"] is not None
    assert decomp["wti"] is not None
    assert decomp["macro_r2"] is not None

    assert abs(decomp["tnx"] - (-0.5)) < 0.02
    assert abs(decomp["dxy"] - 1.8) < 0.02
    assert abs(decomp["wti"] - 0.4) < 0.02
    assert decomp["macro_r2"] > 0.99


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
