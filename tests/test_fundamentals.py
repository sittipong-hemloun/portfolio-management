"""Roll-up logic in fundamentals.py — synthetic constituents, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import fundamentals as fu


def _cons(rows):
    return pd.DataFrame([{"etf": "TEST", **r} for r in rows])


def test_ratio_rollup_resists_high_outliers():
    """The ARKG case. This test used to assert ps_wt > 200: an arithmetic mean of
    multiples let two extreme holdings (~950x, ~400x) define the whole fund. That
    was the bug, not a feature. Multiples are now aggregated harmonically (the
    inverse of the weighted yield), which is how index providers do it."""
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
    assert 15.0 < out["ps_wt"] < 17.0  # harmonic: 0.5 / sum(w / ps) = 16.03
    assert out["ps_med"] == 12.0
    assert out["ps_cov"] == 1.0


def test_ratio_rollup_is_harmonic_weighted_mean():
    d = _cons([{"weight": 0.5, "fwd_pe": 10.0}, {"weight": 0.5, "fwd_pe": 1000.0}])
    out = fu._rollup(d, "fwd_pe")
    assert abs(out["fwd_pe_wt"] - 1 / (0.5 / 10 + 0.5 / 1000)) < 0.01  # 19.8, not 505


def test_pe_below_floor_is_excluded_as_data_error():
    """KAP.IL: forwardEps in KZT against a USD price gives fwd_pe 0.03. Under a
    harmonic mean that single row would define the whole fund."""
    d = _cons([{"weight": 0.05, "fwd_pe": 0.03}, {"weight": 0.05, "fwd_pe": 20.0}])
    out = fu._rollup(d, "fwd_pe")
    assert out["fwd_pe_wt"] == 20.0
    assert out["fwd_pe_invalid"] == 1
    assert out["fwd_pe_cov"] == 0.5


def test_ccy_mismatch_excluded_from_statement_ratios_but_not_pe():
    """TSM: USD price, TWD statements. yfinance's P/S of 0.53 mixes the two;
    its forward P/E of 20.6 is correct."""
    d = _cons(
        [
            {"weight": 0.10, "ps": 0.53, "fwd_pe": 20.0, "ccy_mismatch": True},
            {"weight": 0.10, "ps": 15.0, "fwd_pe": 20.0, "ccy_mismatch": False},
        ]
    )
    ps = fu._rollup(d, "ps")
    assert ps["ps_wt"] == 15.0
    assert ps["ps_invalid"] == 1
    pe = fu._rollup(d, "fwd_pe")
    assert pe["fwd_pe_wt"] == 20.0
    assert pe["fwd_pe_cov"] == 1.0


def test_missing_ccy_column_is_treated_as_not_mismatched():
    """Snapshots written before the currency columns existed must still roll up."""
    d = _cons([{"weight": 0.10, "ps": 0.53}, {"weight": 0.10, "ps": 15.0}])
    out = fu._rollup(d, "ps")
    assert out["ps_invalid"] == 0
    assert out["ps_cov"] == 1.0


def test_fwd_over_trail_uses_matched_holdings_only():
    """B has a forward P/E but no trailing one; it must not move the ratio."""
    d = _cons(
        [
            {"symbol": "A", "weight": 0.5, "fwd_pe": 10.0, "trail_pe": 20.0},
            {"symbol": "B", "weight": 0.5, "fwd_pe": 5.0, "trail_pe": None},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["fwd_over_trail_pe"] == 0.5
    assert out["fwd_over_trail_cov"] == 0.5


def test_fwd_over_trail_not_collapsed_by_huge_trailing_pe():
    """CIBR: CRWD's trailing P/E of ~8,656 made the arithmetic ratio read 0.04,
    as if earnings were expected to grow 25x."""
    d = _cons(
        [
            {"symbol": "PANW", "weight": 0.100, "fwd_pe": 80.0, "trail_pe": 1000.0},
            {"symbol": "CRWD", "weight": 0.090, "fwd_pe": 162.0, "trail_pe": 8656.0},
            {"symbol": "FTNT", "weight": 0.088, "fwd_pe": 47.0, "trail_pe": 63.0},
            {"symbol": "CSCO", "weight": 0.065, "fwd_pe": 19.0, "trail_pe": 32.0},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert 0.4 < out["fwd_over_trail_pe"] < 0.6


def test_fund_fundamentals_reports_ccy_mismatch_weight():
    d = _cons(
        [
            {"symbol": "TSM", "weight": 0.10, "ccy_mismatch": True},
            {"symbol": "NVDA", "weight": 0.20, "ccy_mismatch": False},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["ccy_mismatch_weight"] == 0.10


def test_fund_fundamentals_stamps_rollup_method():
    """db.py unions parquet across runs by column name; without a stamp, v1
    arithmetic and v2 harmonic fwd_pe_wt values would mix silently."""
    out = fu.fund_fundamentals("TEST", cons=_cons([{"symbol": "A", "weight": 0.1}]))
    assert out["rollup_method"] == fu.ROLLUP_METHOD


def test_fetch_holding_records_currency_fields(monkeypatch):
    class MockTicker:
        def __init__(self, sym):
            self.sym = sym

        @property
        def info(self):
            return {
                "marketCap": 1,
                "forwardPE": 0.03,
                "currency": "USD",
                "financialCurrency": "KZT",
            }

    monkeypatch.setattr(fu.yf, "Ticker", MockTicker)
    row = fu._fetch_holding({"symbol": "KAP", "weight": 0.05, "name": "Kazatomprom"}, "URNM")
    assert row["currency"] == "USD"
    assert row["financial_currency"] == "KZT"
    assert row["ccy_mismatch"] is True
    assert row["fwd_pe"] == 0.03  # raw value kept; exclusion happens at roll-up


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


def test_constituents_preserves_order_and_uses_cache(monkeypatch):
    """Holding order must be strictly preserved under concurrency, and cache avoids duplicate calls."""
    mock_holdings = [
        {"symbol": "SYM_A", "weight": 0.5, "name": "Company A"},
        {"symbol": "SYM_B", "weight": 0.3, "name": "Company B"},
        {"symbol": "SYM_C", "weight": 0.2, "name": "Company C"},
    ]
    monkeypatch.setattr(
        fu.fund_profile,
        "profile",
        lambda ticker, **kwargs: {"top_holdings": mock_holdings},
    )

    fetch_counts = {"SYM_A": 0, "SYM_B": 0, "SYM_C": 0}

    class MockTicker:
        def __init__(self, sym):
            self.sym = sym

        @property
        def info(self):
            if self.sym in fetch_counts:
                fetch_counts[self.sym] += 1
            return {
                "marketCap": 1_000_000,
                "forwardPE": 15.0,
                "trailingPE": 18.0,
                "totalRevenue": 500_000,
                "revenueGrowth": 0.12,
                "profitMargins": 0.20,
            }

    monkeypatch.setattr(fu.yf, "Ticker", MockTicker)

    shared_cache = {}
    df = fu.constituents("MOCK", max_workers=4, cache=shared_cache)

    # Order must match mock_holdings exactly
    assert list(df["symbol"]) == ["SYM_A", "SYM_B", "SYM_C"]
    assert list(df["weight"]) == [0.5, 0.3, 0.2]
    assert df["rev_growth"].iloc[0] == 0.12
    assert fetch_counts == {"SYM_A": 1, "SYM_B": 1, "SYM_C": 1}
    assert len(shared_cache) == 3

    # Second run with shared_cache: should not call yf.Ticker again
    df2 = fu.constituents("MOCK", max_workers=4, cache=shared_cache)
    assert list(df2["symbol"]) == ["SYM_A", "SYM_B", "SYM_C"]
    assert fetch_counts == {"SYM_A": 1, "SYM_B": 1, "SYM_C": 1}  # No new network calls!


def test_fundamentals_table_concurrency(monkeypatch):
    """fundamentals_table rolls up multiple ETFs concurrently and returns deterministic order."""

    def mock_profile(ticker, **kwargs):
        if ticker == "ETF_Z":
            return {"top_holdings": [{"symbol": "Z1", "weight": 1.0, "name": "Z One"}]}
        return {"top_holdings": [{"symbol": "A1", "weight": 1.0, "name": "A One"}]}

    monkeypatch.setattr(fu.fund_profile, "profile", mock_profile)

    class MockTicker:
        def __init__(self, sym):
            self.sym = sym

        @property
        def info(self):
            return {"marketCap": 100, "forwardPE": 20.0, "totalRevenue": 50}

    monkeypatch.setattr(fu.yf, "Ticker", MockTicker)

    table, cons = fu.fundamentals_table(["ETF_Z", "ETF_A"], with_constituents=True, max_workers=2)

    # Output table is indexed and sorted alphabetically by ETF ticker
    assert list(table.index) == ["ETF_A", "ETF_Z"]
    # Constituents retain order of requested tickers
    assert list(cons["etf"].unique()) == ["ETF_Z", "ETF_A"]
    assert len(cons) == 2


# --------------------------------------------------------------------- look-through
def test_lookthru_revenue_growth_gives_a_small_base_little_weight():
    """UFO: ASTS grew revenue 2,600% from a tiny base and put the arithmetic
    rev_growth_wt at 2.36 against a median of 0.07. The fund OWNS w/ps of each
    company's sales; summing owned sales now and a year ago gives the growth of
    what the fund actually holds.
    A: owns 0.5/2 = 0.25 now, 0.20 before. B: 0.5/50 = 0.01 now, 0.001 before.
    (0.25 + 0.01) / (0.20 + 0.001) - 1 = 0.2935; arithmetic mean = 4.625."""
    d = _cons(
        [
            {"weight": 0.5, "ps": 2.0, "rev_growth": 0.25},
            {"weight": 0.5, "ps": 50.0, "rev_growth": 9.0},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["rev_growth_lookthru"] == pytest.approx(0.26 / 0.201 - 1, abs=1e-4)
    assert out["rev_growth_lookthru_cov"] == 1.0


def test_lookthru_excludes_currency_mismatched_holdings():
    """Owned sales = w / ps, and ps of a mismatched holding mixes two currencies."""
    d = _cons(
        [
            {"weight": 0.5, "ps": 2.0, "rev_growth": 0.25, "ccy_mismatch": False},
            {"weight": 0.5, "ps": 0.5, "rev_growth": 1.0, "ccy_mismatch": True},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["rev_growth_lookthru"] == pytest.approx(0.25)
    assert out["rev_growth_lookthru_cov"] == 0.5


def test_lookthru_earnings_growth_needs_positive_earnings_now_and_before():
    """Growth off a loss is not a percentage. Owned earnings = w / trail_pe over
    holdings with a valid trailing P/E; growth <= -100% implies a loss a year ago."""
    d = _cons(
        [
            {"weight": 0.4, "trail_pe": 20.0, "earnings_growth": 0.10},
            {"weight": 0.3, "trail_pe": -10.0, "earnings_growth": 5.0},
            {"weight": 0.3, "trail_pe": 15.0, "earnings_growth": -1.5},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["earnings_growth_lookthru"] == pytest.approx(0.10)
    assert out["earnings_growth_lookthru_cov"] == 0.4


def test_lookthru_roe_keeps_loss_makers():
    """ROE = owned net income / owned book. Owned income = w * net_margin / ps
    (NI / market cap) is negative for a loss-maker, so it LOWERS the fund's ROE
    instead of dropping out as it would via a positive-only P/E.
    A: income 0.5*0.2/2 = 0.05, book 0.5/2 = 0.25. B: income 0.5*-0.25/5 = -0.025,
    book 0.5/1 = 0.5. ROE = 0.025 / 0.75."""
    d = _cons(
        [
            {"weight": 0.5, "net_margin": 0.20, "ps": 2.0, "pb": 2.0},
            {"weight": 0.5, "net_margin": -0.25, "ps": 5.0, "pb": 1.0},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["roe_lookthru"] == pytest.approx(0.025 / 0.75, abs=1e-4)
    assert out["roe_lookthru_cov"] == 1.0


def test_lookthru_roe_is_recomputed_not_taken_from_yfinance_roe():
    """NTNX: yfinance returnOnEquity 374 (measured on near-zero average equity)
    put SKYY's roe_wt at 47.9. Look-through ROE is rebuilt from P/B and margin
    — current book — so the vendor field never enters it.
    income 0.5*0.1/4 = 0.0125, book 0.5/28 -> ROE 0.7."""
    d = _cons([{"weight": 0.5, "net_margin": 0.10, "ps": 4.0, "pb": 28.0, "roe": 374.6}])
    assert fu.fund_fundamentals("TEST", cons=d)["roe_lookthru"] == pytest.approx(0.7)


def test_lookthru_roe_excludes_negative_book():
    """A negative book has no meaningful ROE; it is dropped and counted in
    pb_nonpos. ITB: two such holdings (MAS reports ROE 58.6) put roe_wt at 3.2."""
    d = _cons(
        [
            {"weight": 0.5, "net_margin": 0.20, "ps": 2.0, "pb": 2.0, "roe": 0.2},
            {"weight": 0.5, "net_margin": 0.10, "ps": 4.0, "pb": -3.0, "roe": 374.6},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["roe_lookthru"] == pytest.approx(0.2)
    assert out["roe_lookthru_cov"] == 0.5
    assert out["pb_nonpos"] == 1


def test_lookthru_nan_with_zero_coverage_when_no_holding_qualifies():
    d = _cons([{"weight": 0.5, "ps": -1.0, "rev_growth": 0.3, "net_margin": 0.1, "pb": 2.0}])
    out = fu.fund_fundamentals("TEST", cons=d)
    for name in ("rev_growth", "roe"):
        assert np.isnan(out[f"{name}_lookthru"])
        assert out[f"{name}_lookthru_cov"] == 0.0


# --------------------------------------------------------------------- analyst estimates
_P = ["0q", "+1q", "0y", "+1y"]


def _frame(rows: dict[str, list]) -> pd.DataFrame:
    return pd.DataFrame(rows, index=pd.Index(_P, name="period"))


class _EstTicker:
    """Shapes copied from yfinance 1.7 (TSM, 2026-10-05): revenue in TWD, EPS in USD."""

    revenue_estimate = _frame(
        {
            "avg": [1.45e12, 1.61e12, 5.44e12, 7.33e12],
            "numberOfAnalysts": [26, 25, 40, 40],
            "yearAgoRevenue": [9.9e11, 1.05e12, 3.81e12, 5.44e12],
            "growth": [0.4698, 0.5357, 0.4290, 0.3465],
            "currency": ["TWD"] * 4,
        }
    )
    eps_trend = _frame(
        {
            "current": [4.46, 4.97, 16.93, 21.93],
            "90daysAgo": [4.13, 4.40, 15.77, 19.66],
            "currency": ["USD"] * 4,
        }
    )
    eps_revisions = _frame(
        {"upLast30days": [2, 2, 2, 9], "downLast30days": [0, 0, 0, 0], "currency": ["USD"] * 4}
    )


def test_estimate_fields_parse_consensus_and_revisions():
    est = fu._estimate_fields(_EstTicker())
    assert est["est_rev_growth_0y"] == pytest.approx(0.4290)
    assert est["est_rev_growth_1y"] == pytest.approx(0.3465)
    assert est["est_eps_1y"] == pytest.approx(21.93)
    assert est["est_eps_1y_90d"] == pytest.approx(19.66)
    assert est["est_eps_up30_1y"] == 9 and est["est_eps_down30_1y"] == 0


def test_estimate_fields_none_without_analysts():
    """7610.TW: no coverage — yfinance returns zeros, no growth column, empty trends."""

    class NoCoverage:
        revenue_estimate = _frame({"avg": [0] * 4, "numberOfAnalysts": [0] * 4})
        eps_trend = pd.DataFrame(index=pd.Index(_P, name="period"))
        eps_revisions = pd.DataFrame(index=pd.Index(_P, name="period"))

    assert set(fu._estimate_fields(NoCoverage()).values()) == {None}


def test_estimate_fields_drop_growth_off_a_zero_base():
    """OKLO: pre-revenue, so yearAgoRevenue 0 and yfinance reports growth 0.0."""

    class PreRevenue:
        revenue_estimate = _frame(
            {
                "numberOfAnalysts": [14, 14, 18, 18],
                "yearAgoRevenue": [0, 0, 0, 2_739_040],
                "growth": [0.0, 0.0, 0.0, 2.2496],
            }
        )

    est = fu._estimate_fields(PreRevenue())
    assert est["est_rev_growth_0y"] is None
    assert est["est_rev_growth_1y"] == pytest.approx(2.2496)


def test_estimate_fields_tolerate_a_ticker_without_estimates():
    class Bare:
        @property
        def eps_trend(self):
            raise RuntimeError("HTTP 404")

    assert set(fu._estimate_fields(Bare()).values()) == {None}


def test_fetch_holding_records_estimate_fields(monkeypatch):
    class MockTicker(_EstTicker):
        def __init__(self, sym):
            self.sym = sym

        info = {"marketCap": 1, "currency": "USD", "financialCurrency": "TWD"}

    monkeypatch.setattr(fu.yf, "Ticker", MockTicker)
    row = fu._fetch_holding({"symbol": "TSM", "weight": 0.1, "name": "TSMC"}, "SMH")
    assert row["est_rev_growth_1y"] == pytest.approx(0.3465)
    assert row["est_eps_up30_1y"] == 9


def test_estimates_rev_growth_lookthru_weights_by_owned_revenue():
    """Owned TTM sales w/ps weight each consensus growth: OKLO-style +200% on a
    tiny base barely moves it. A owns 0.25, B 0.01:
    (0.25*0.10 + 0.01*2.0) / 0.26 = 0.1731; median of (0.10, 2.0) = 1.05."""
    d = _cons(
        [
            {"weight": 0.5, "ps": 2.0, "est_rev_growth_1y": 0.10},
            {"weight": 0.5, "ps": 50.0, "est_rev_growth_1y": 2.0},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["est_rev_growth_1y_lookthru"] == pytest.approx(0.045 / 0.26, abs=1e-4)
    assert out["est_rev_growth_1y_lookthru_cov"] == 1.0
    assert out["est_rev_growth_1y_med"] == pytest.approx(1.05)
    assert out["est_rev_growth_1y_cov"] == 1.0


def test_estimates_eps_breadth_counts_loss_makers_by_direction():
    """Up/down is a sign, so a loss-maker whose loss estimate deepened (OKLO -0.82
    -> -1.04) counts as down. The % median uses only a positive 90-day base."""
    d = _cons(
        [
            {"weight": 0.4, "est_eps_1y": 2.2, "est_eps_1y_90d": 2.0},
            {"weight": 0.3, "est_eps_1y": -1.04, "est_eps_1y_90d": -0.82},
            {"weight": 0.2, "est_eps_1y": 1.0, "est_eps_1y_90d": 1.0},
            {"weight": 0.1, "est_eps_1y": None, "est_eps_1y_90d": None},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["est_eps_up90_1y_share"] == pytest.approx(0.4 / 0.9, abs=1e-3)
    assert out["est_eps_down90_1y_share"] == pytest.approx(0.3 / 0.9, abs=1e-3)
    assert out["est_eps_rev90_1y_cov"] == 0.9
    assert out["est_eps_rev90_1y_med"] == pytest.approx(0.05)


def test_estimates_revision_counts_are_summed():
    d = _cons(
        [
            {"weight": 0.5, "est_eps_up30_1y": 9, "est_eps_down30_1y": 0},
            {"weight": 0.5, "est_eps_up30_1y": 2, "est_eps_down30_1y": 3},
        ]
    )
    out = fu.fund_fundamentals("TEST", cons=d)
    assert out["est_eps_up30_1y_n"] == 11 and out["est_eps_down30_1y_n"] == 3


def test_estimates_absent_from_old_snapshots_add_no_columns():
    """Packs before estimates were collected must not roll up to zeros."""
    out = fu.fund_fundamentals("TEST", cons=_cons([{"weight": 0.5, "ps": 2.0}]))
    assert not [k for k in out if k.startswith("est_")]


# --------------------------------------------------------------------- rate limits
def test_fetch_holding_retries_a_rate_limited_info_call(monkeypatch):
    """2026-10-05 brief: 24 holdings were dropped after one HTTP 429 each."""
    from yfinance.exceptions import YFRateLimitError

    import yfretry

    monkeypatch.setattr(yfretry, "_sleep", lambda s: None)
    calls = {"n": 0}

    class Limited:
        def __init__(self, sym):
            pass

        @property
        def info(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise YFRateLimitError()
            return {"marketCap": 5.0e9, "currency": "USD", "financialCurrency": "USD"}

    monkeypatch.setattr(fu.yf, "Ticker", Limited)
    row = fu._fetch_holding({"symbol": "ASTS", "weight": 0.04, "name": "AST"}, "UFO")
    assert row["market_cap"] == 5.0e9
    assert "error" not in row


def test_estimate_fields_retry_a_rate_limited_fetch(monkeypatch):
    from yfinance.exceptions import YFRateLimitError

    import yfretry

    monkeypatch.setattr(yfretry, "_sleep", lambda s: None)

    class Limited(_EstTicker):
        tries = 0

        @property
        def eps_trend(self):
            Limited.tries += 1
            if Limited.tries == 1:
                raise YFRateLimitError()
            return _EstTicker.eps_trend

    assert fu._estimate_fields(Limited())["est_eps_1y"] == pytest.approx(21.93)


# ------------------------------------------------------------------ full holdings beyond the top ten
def _stub_fund(monkeypatch, top, full, max_holdings):
    monkeypatch.setattr(fu.fund_profile, "profile", lambda ticker, **kw: {"top_holdings": top})
    monkeypatch.setattr(fu.fund_holdings, "full_holdings", lambda ticker: full)
    monkeypatch.setitem(fu.RUN_CONFIG, "lookthru_max_holdings", max_holdings)

    class MockTicker:
        def __init__(self, sym):
            self.sym = sym

        @property
        def info(self):
            return {"marketCap": 100, "forwardPE": 20.0, "totalRevenue": 50, "revenueGrowth": 0.1}

    monkeypatch.setattr(fu.yf, "Ticker", MockTicker)


_TOP = [
    {"symbol": "AAA", "name": "A", "weight": 0.20},
    {"symbol": "BBB", "name": "B", "weight": 0.15},
]
_FULL = [
    {"symbol": "AAA", "name": "A INC", "weight": 0.21},
    {"symbol": "BBB", "name": "B INC", "weight": 0.14},
    {"symbol": "CCC", "name": "C INC", "weight": 0.10},
    {"symbol": "DDD", "name": "D INC", "weight": 0.08},
    {"symbol": "EEE", "name": "E INC", "weight": 0.05},
]


def test_constituents_reach_past_the_top_list_when_the_full_list_is_known(monkeypatch):
    _stub_fund(monkeypatch, _TOP, _FULL, max_holdings=4)
    df = fu.constituents("MOCK", max_workers=1)
    assert list(df["symbol"]) == ["AAA", "BBB", "CCC", "DDD"]
    assert list(df["weight"]) == [0.20, 0.15, 0.10, 0.08]  # the top list keeps its own weights
    row = fu.fund_fundamentals("MOCK", cons=df)
    assert row["weight_covered"] == pytest.approx(0.53) and row["n_holdings"] == 4


def test_constituents_are_the_top_list_alone_without_a_full_list(monkeypatch):
    _stub_fund(monkeypatch, _TOP, None, max_holdings=25)
    assert list(fu.constituents("MOCK", max_workers=1)["symbol"]) == ["AAA", "BBB"]


def test_max_holdings_at_or_below_the_top_list_asks_for_nothing(monkeypatch):
    _stub_fund(monkeypatch, _TOP, _FULL, max_holdings=2)
    monkeypatch.setattr(
        fu.fund_holdings, "full_holdings", lambda ticker: pytest.fail("should not be asked")
    )
    assert list(fu.constituents("MOCK", max_workers=1)["symbol"]) == ["AAA", "BBB"]


def test_constituents_fall_back_to_the_full_list_when_the_top_list_is_missing(monkeypatch):
    """yfinance sometimes returns no top holdings (a throttled call): a cached full list still serves."""
    _stub_fund(monkeypatch, [], _FULL, max_holdings=3)
    df = fu.constituents("MOCK", max_workers=1)
    assert list(df["symbol"]) == ["AAA", "BBB", "CCC"] and list(df["weight"]) == [0.21, 0.14, 0.10]


def test_constituents_use_the_sec_filing_when_no_current_full_list_exists(monkeypatch):
    _stub_fund(monkeypatch, _TOP, None, max_holdings=4)
    asked = {}

    def filed(ticker, limit):
        asked.update(ticker=ticker, limit=limit)
        return [
            {"symbol": "AAA", "name": "A", "weight": 0.21},
            {"symbol": "ZZZ", "name": "Z", "weight": 0.18},  # heavier than BBB: not a new name
            {"symbol": "BBB", "name": "B", "weight": 0.14},
            {"symbol": "CCC", "name": "C", "weight": 0.10},
            {"symbol": "DDD", "name": "D", "weight": 0.08},
            {"symbol": "EEE", "name": "E", "weight": 0.05},
        ]

    monkeypatch.setattr(fu.edgar, "filed_holdings", filed)
    df = fu.constituents("MOCK", max_workers=1)
    assert list(df["symbol"]) == ["AAA", "BBB", "CCC", "DDD"]
    assert asked == {"ticker": "MOCK", "limit": 4 + fu.FILED_EXTRA_ROWS}


def test_a_filing_that_does_not_show_the_top_list_is_not_used(monkeypatch):
    """Another fund's filing, a fund that changed its index, or holdings the filing spells
    in a way that cannot be matched: adding its names would describe a different fund."""
    _stub_fund(monkeypatch, _TOP, None, max_holdings=4)
    filed = [
        {"symbol": "AAA", "name": "A", "weight": 0.12},  # one of the two top names only
        {"symbol": "CCC", "name": "C", "weight": 0.10},
        {"symbol": "DDD", "name": "D", "weight": 0.08},
    ]
    monkeypatch.setattr(fu.edgar, "filed_holdings", lambda ticker, limit: filed[1:])
    assert list(fu.constituents("MOCK", max_workers=1)["symbol"]) == ["AAA", "BBB"]
    monkeypatch.setattr(fu.edgar, "filed_holdings", lambda ticker, limit: filed)  # half: enough
    assert list(fu.constituents("MOCK", max_workers=1)["symbol"]) == ["AAA", "BBB", "CCC", "DDD"]


def test_a_current_full_list_is_preferred_to_the_filing(monkeypatch):
    _stub_fund(monkeypatch, _TOP, _FULL, max_holdings=4)
    monkeypatch.setattr(fu.edgar, "filed_holdings", lambda *a, **k: pytest.fail("not needed"))
    assert list(fu.constituents("MOCK", max_workers=1)["symbol"]) == ["AAA", "BBB", "CCC", "DDD"]


def test_the_filing_alone_serves_a_fund_with_no_top_list(monkeypatch):
    _stub_fund(monkeypatch, [], None, max_holdings=2)
    monkeypatch.setattr(fu.edgar, "filed_holdings", lambda ticker, limit: _FULL)
    df = fu.constituents("MOCK", max_workers=1)
    assert list(df["symbol"]) == ["AAA", "BBB"] and list(df["weight"]) == [0.21, 0.14]


def test_no_top_list_and_no_full_list_is_still_an_empty_frame(monkeypatch):
    _stub_fund(monkeypatch, [], None, max_holdings=25)
    assert fu.constituents("MOCK", max_workers=1).empty


def test_a_fund_whose_holdings_did_not_arrive_is_asked_once_more(monkeypatch):
    """A throttled first pass returns nothing for a fund; one serial retry usually gets it."""
    calls = {"AAA": 0, "BBB": 0}

    def profile(ticker, **kw):
        calls[ticker] += 1
        if ticker == "BBB" and calls["BBB"] == 1:
            return {"top_holdings": []}  # the throttled answer
        return {"top_holdings": [{"symbol": f"{ticker}1", "weight": 1.0, "name": "x"}]}

    monkeypatch.setattr(fu.fund_profile, "profile", profile)
    monkeypatch.setitem(fu.RUN_CONFIG, "lookthru_max_holdings", 0)

    class MockTicker:
        def __init__(self, sym):
            self.sym = sym

        @property
        def info(self):
            return {"marketCap": 100, "forwardPE": 20.0, "totalRevenue": 50}

    monkeypatch.setattr(fu.yf, "Ticker", MockTicker)
    table, cons = fu.fundamentals_table(["AAA", "BBB"], with_constituents=True, max_workers=2)
    assert calls == {"AAA": 1, "BBB": 2}
    assert set(cons["etf"]) == {"AAA", "BBB"} and table.loc["BBB", "n_holdings"] == 1


def test_a_fund_that_has_no_holdings_at_all_is_retried_once_and_stays_empty(monkeypatch):
    calls = []

    def profile(ticker, **kw):
        calls.append(ticker)
        return {"top_holdings": []}

    monkeypatch.setattr(fu.fund_profile, "profile", profile)
    monkeypatch.setitem(fu.RUN_CONFIG, "lookthru_max_holdings", 0)
    table = fu.fundamentals_table(["UUP"], max_workers=1)
    assert calls == ["UUP", "UUP"] and table.loc["UUP", "error"] == "no_holdings"


# ------------------------------------------------------------------ a Yahoo session that was cut off
class _Flaky:
    """`.info` answers nothing the first time a symbol in `fails` is asked: what yfinance
    returns after an HTTP 401, with no error raised."""

    fails: set[str] = set()
    asked: dict[str, int] = {}

    def __init__(self, sym):
        self.sym = sym

    @property
    def info(self):
        n = _Flaky.asked[self.sym] = _Flaky.asked.get(self.sym, 0) + 1
        if self.sym in _Flaky.fails and n == 1:
            return {}
        return {"marketCap": 100, "forwardPE": 20.0, "totalRevenue": 50, "revenueGrowth": 0.1}


def _flaky_funds(monkeypatch, tops, fails):
    _Flaky.fails, _Flaky.asked = set(fails), {}
    monkeypatch.setattr(
        fu.fund_profile,
        "profile",
        lambda t, **kw: {
            "top_holdings": [{"symbol": s, "name": s, "weight": 1 / len(tops[t])} for s in tops[t]]
        },
    )
    monkeypatch.setitem(fu.RUN_CONFIG, "lookthru_max_holdings", 0)
    monkeypatch.setattr(fu.yf, "Ticker", _Flaky)
    waits: list[float] = []
    monkeypatch.setattr(fu.yfretry, "_sleep", waits.append)
    return waits


def test_holdings_that_came_back_without_data_are_asked_again(monkeypatch):
    waits = _flaky_funds(monkeypatch, {"F1": ["AAA", "BBB"], "F2": ["BBB", "CCC"]}, fails={"BBB"})
    table, cons = fu.fundamentals_table(["F1", "F2"], with_constituents=True, max_workers=2)
    assert len(cons) == 4 and cons["fwd_pe"].notna().all()
    assert _Flaky.asked["BBB"] == 2 and _Flaky.asked["AAA"] == 1 and _Flaky.asked["CCC"] == 1
    assert waits == [fu.BLANK_RETRY_PAUSE]  # half the rows blank: a cut-off session, wait first
    assert table.loc["F1", "weight_covered"] == pytest.approx(1.0)


def test_a_few_blank_holdings_are_retried_without_waiting(monkeypatch):
    names = [f"S{i}" for i in range(25)]
    waits = _flaky_funds(monkeypatch, {"F1": names}, fails={"S3"})
    _, cons = fu.fundamentals_table(["F1"], with_constituents=True)
    assert _Flaky.asked["S3"] == 2 and cons["fwd_pe"].notna().all()
    assert waits == []  # one of 25 is ordinary: no pause


def test_a_holding_fetched_today_is_read_from_disk_and_a_failure_is_never_stored(monkeypatch):
    _flaky_funds(monkeypatch, {}, fails=set())
    clock = [1_000_000.0]
    monkeypatch.setattr(fu, "_now", lambda: clock[0])
    monkeypatch.setattr(fu, "_estimate_fields", lambda tk: {"est_eps_1y": 2.0})
    first = fu._fetch_holding_info("AAA")
    again = fu._fetch_holding_info("AAA")
    assert _Flaky.asked["AAA"] == 1 and first[0] == again[0] == "AAA"
    assert again[1]["forwardPE"] == 20.0 and again[1]["est_eps_1y"] == 2.0
    clock[0] += (fu.INFO_TTL_HOURS + 1) * 3600
    fu._fetch_holding_info("AAA")
    assert _Flaky.asked["AAA"] == 2  # past its age: asked again

    _Flaky.fails = {"ZZZ"}
    assert fu._fetch_holding_info("ZZZ")[1] is None
    assert fu._fetch_holding_info("ZZZ")[1] is not None  # the empty answer was not kept


def test_a_holding_without_estimates_is_not_kept_on_disk(monkeypatch):
    """No estimates can mean no coverage or a throttled call: asking again next run is cheap."""
    _flaky_funds(monkeypatch, {}, fails=set())
    monkeypatch.setattr(fu, "_estimate_fields", lambda tk: {"est_eps_1y": None})
    fu._fetch_holding_info("AAA")
    fu._fetch_holding_info("AAA")
    assert _Flaky.asked["AAA"] == 2


def test_a_filing_stands_in_for_a_missing_top_list_only_after_the_retry(monkeypatch):
    _stub_fund(monkeypatch, [], None, max_holdings=3)
    monkeypatch.setattr(fu.edgar, "filed_holdings", lambda ticker, limit: _FULL)
    calls = {"n": 0}

    def profile(ticker, **kw):
        calls["n"] += 1
        return {"top_holdings": [] if calls["n"] == 1 else _TOP}

    monkeypatch.setattr(fu.fund_profile, "profile", profile)
    _, cons = fu.fundamentals_table(["MOCK"], with_constituents=True)
    assert calls["n"] == 2  # the throttled first answer was not papered over with the filing
    assert list(cons["symbol"]) == ["AAA", "BBB", "CCC"]
    assert list(cons["weight"]) == [0.20, 0.15, 0.10]  # the current list, extended

    monkeypatch.setattr(fu.fund_profile, "profile", lambda ticker, **kw: {"top_holdings": []})
    _, cons = fu.fundamentals_table(["MOCK"], with_constituents=True)
    assert list(cons["weight"]) == [0.21, 0.14, 0.10]  # still no list: the filing, as a last resort
    assert fu.constituents("MOCK", max_workers=1, allow_filed_alone=False).empty


def test_blank_share_counts_holdings_without_any_data():
    cons = pd.DataFrame(
        {
            "etf": ["A", "A"],
            "symbol": ["X", "Y"],
            "weight": [0.5, 0.5],
            "fwd_pe": [20.0, np.nan],
            "rev_growth": [np.nan, np.nan],
        }
    )
    assert fu.blank_share(cons) == 0.5 and fu.blank_share(pd.DataFrame()) == 0.0
