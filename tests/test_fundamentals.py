"""Roll-up logic in fundamentals.py — synthetic constituents, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd

import fundamentals as fu


def _cons(rows):
    return pd.DataFrame([{"etf": "TEST", **r} for r in rows])


def test_rollup_weighted_and_median_differ_on_outliers():
    """The ARKG case: two extreme holdings blow up the mean but not the median."""
    d = _cons(
        [
            {"weight": 0.10, "ps": 950.0},
            {"weight": 0.10, "ps": 400.0},
            {"weight": 0.10, "ps": 12.0},
            {"weight": 0.10, "ps": 10.0},
            {"weight": 0.10, "ps": 8.0},
        ]
    )
    out = fu._rollup(d, "ps")
    assert out["ps_wt"] > 200  # mean dragged by the outliers
    assert out["ps_med"] == 12.0  # median is not
    assert out["ps_cov"] == 1.0


def test_rollup_coverage_reports_missing_data():
    d = _cons(
        [
            {"weight": 0.20, "fwd_pe": 10.0},
            {"weight": 0.20, "fwd_pe": None},
        ]
    )
    out = fu._rollup(d, "fwd_pe")
    assert out["fwd_pe_cov"] == 0.5
    assert out["fwd_pe_wt"] == 10.0


def test_rollup_empty_column_is_safe():
    d = _cons([{"weight": 0.5, "fwd_pe": None}])
    out = fu._rollup(d, "fwd_pe")
    assert np.isnan(out["fwd_pe_wt"])
    assert out["fwd_pe_cov"] == 0.0


def test_missing_column_returns_empty():
    assert fu._rollup(_cons([{"weight": 0.5}]), "nonexistent") == {}


def test_num_rejects_strings_and_bools():
    """yfinance sometimes puts strings in numeric fields — that crashed an early run."""
    assert fu._num(12.5) == 12.5
    assert fu._num(3) == 3
    assert fu._num("n/a") is None
    assert fu._num(None) is None
    assert fu._num(True) is None


def test_profitable_weight_counts_only_positive_margins():
    d = _cons(
        [
            {"symbol": "A", "weight": 0.10, "net_margin": 0.25},
            {"symbol": "B", "weight": 0.10, "net_margin": -0.30},
            {"symbol": "C", "weight": 0.10, "net_margin": 0.10},
            {"symbol": "D", "weight": 0.10, "net_margin": None},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["n_profitable"] == 2
    assert out["profitable_weight"] == 0.20
    # share is of COVERED weight (0.30), not total (0.40)
    assert abs(out["profitable_share_of_covered"] - 2 / 3) < 0.01


def test_concentration_and_fwd_over_trail():
    d = _cons(
        [
            {"symbol": "A", "weight": 0.20, "fwd_pe": 10.0, "trail_pe": 20.0, "net_margin": 0.1},
            {"symbol": "B", "weight": 0.10, "fwd_pe": 10.0, "trail_pe": 20.0, "net_margin": 0.1},
            {"symbol": "C", "weight": 0.05, "fwd_pe": 10.0, "trail_pe": 20.0, "net_margin": 0.1},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["top1_weight"] == 0.20
    assert out["top3_weight"] == 0.35
    assert out["fwd_over_trail_pe"] == 0.5  # earnings expected to double


def test_fund_fundamentals_handles_empty():
    out = fu.fund_fundamentals("TEST", cons=_cons([]))
    assert out["error"] == "no_holdings"


def test_module_has_no_scoring_symbols():
    banned = {"score", "rank", "composite", "recommend", "signal", "rating"}
    present = {n for n in dir(fu) if not n.startswith("_")}
    assert banned.isdisjoint(present), f"scoring leaked in: {banned & present}"


def test_negative_pe_excluded_from_ratio_rollup():
    """A negative P/E means 'no earnings', not 'cheap'. The XME bug: one holding
    at fwd_pe -137.8 dragged the fund's weighted forward P/E down to 3.5x."""
    d = _cons(
        [
            {"weight": 0.05, "fwd_pe": -137.8},  # pre-revenue, must be excluded
            {"weight": 0.05, "fwd_pe": 16.0},
            {"weight": 0.05, "fwd_pe": 12.0},
            {"weight": 0.05, "fwd_pe": 20.0},
        ]
    )
    out = fu._rollup(d, "fwd_pe")
    assert out["fwd_pe_nonpos"] == 1
    assert out["fwd_pe_nonpos_weight"] == 0.05
    assert 12.0 <= out["fwd_pe_wt"] <= 20.0  # sane, not 3.5x
    assert out["fwd_pe_med"] == 16.0
    assert out["fwd_pe_cov"] == 0.75  # excluded holding lowers coverage


def test_growth_columns_keep_negative_values():
    """Growth CAN legitimately be negative — only valuation ratios are filtered."""
    d = _cons(
        [
            {"weight": 0.10, "rev_growth": -0.20},
            {"weight": 0.10, "rev_growth": 0.40},
        ]
    )
    out = fu._rollup(d, "rev_growth")
    assert "rev_growth_nonpos" not in out
    assert abs(out["rev_growth_wt"] - 0.10) < 1e-9


def test_all_negative_ratios_yield_nan_not_a_number():
    d = _cons([{"weight": 0.1, "fwd_pe": -10.0}, {"weight": 0.1, "fwd_pe": -20.0}])
    out = fu._rollup(d, "fwd_pe")
    assert out["fwd_pe_nonpos"] == 2
    assert np.isnan(out["fwd_pe_wt"])


def test_candidate_symbols_resolves_international_tickers():
    # Hong Kong
    assert "0916.HK" in fu._candidate_symbols("00916")
    assert "1211.HK" in fu._candidate_symbols("01211")
    # Nordic / Swedish with spaces
    assert "SCA-B.ST" in fu._candidate_symbols("SCA B")
    # Brazil
    assert "KLBN11.SA" in fu._candidate_symbols("KLBN11")
    # Australia CDI
    assert "LNW.AX" in fu._candidate_symbols("LNW", "Light & Wonder Inc Chess Depository Interest")
    # South Korea KOSPI vs KOSDAQ
    assert "000660.KS" in fu._candidate_symbols("000660.KQ")
    # London GDR
    assert "KAP.IL" in fu._candidate_symbols("KAP")
