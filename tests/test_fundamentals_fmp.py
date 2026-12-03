"""yfinance blanks filled with FMP TTM figures: *_fill_* roll-ups beside yfinance's. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import digest
import fmp
import fundamentals as fu

NAN = np.nan


def _cons() -> pd.DataFrame:
    """NVDA complete; TSM's P/S mixes TWD and USD (yfinance 0.53, FMP 12.1); RIVN loses
    money (yfinance leaves trail_pe blank, FMP gives -5.46); GILD has no yfinance P/S."""
    rows = [
        # symbol, weight, ccy, trail_pe, ps, roe, fmp_trail_pe, fmp_ps, fmp_roe
        ("NVDA", 0.20, False, 40.0, 25.0, 1.00, 99.0, 99.0, 9.9),
        ("TSM", 0.10, True, 23.0, 0.53, 0.40, 23.6, 12.1, NAN),
        ("RIVN", 0.05, False, NAN, 2.7, -0.60, -5.46, NAN, NAN),
        ("GILD", 0.05, False, 20.0, NAN, 0.30, NAN, 4.0, NAN),
    ]
    cols = ["symbol", "weight", "ccy_mismatch", "trail_pe", "ps", "roe"]
    cols += ["fmp_trail_pe", "fmp_ps", "fmp_roe"]
    return pd.DataFrame(rows, columns=cols).assign(etf="SMH")


def test_fill_uses_fmp_only_where_yfinance_is_blank_or_invalid():
    d = _cons()
    row = fu.fund_fundamentals("SMH", cons=d)
    # P/S: NVDA keeps yfinance's 25 (FMP's 99 unused), TSM takes FMP's 12.1, GILD FMP's 4.0
    w = pd.Series([0.20, 0.10, 0.05, 0.05])
    want = fu._harmonic(pd.Series([25.0, 12.1, 2.7, 4.0]), w)
    assert row["ps_fill_wt"] == pytest.approx(want, abs=1e-4)
    assert row["ps_fill_cov"] == 1.0
    assert row["ps_fill_med"] == pytest.approx(np.median([25.0, 12.1, 2.7, 4.0]), abs=1e-4)
    # ROE: every holding has a yfinance value, so FMP's 9.9 for NVDA is not used
    assert row["roe_fill_wt"] == row["roe_wt"]


def test_fill_uses_fmp_ps_for_a_currency_mismatched_holding():
    row = fu.fund_fundamentals("SMH", cons=_cons())
    assert row["ps_cov"] == pytest.approx(0.625)  # yfinance: TSM excluded, GILD blank
    assert row["ps_fill_cov"] == 1.0


def test_fmp_negative_pe_is_not_in_the_filled_weighted_pe():
    row = fu.fund_fundamentals("SMH", cons=_cons())
    want = fu._harmonic(pd.Series([40.0, 23.0, 20.0]), pd.Series([0.20, 0.10, 0.05]))
    assert row["trail_pe_fill_wt"] == pytest.approx(want, abs=1e-4)
    assert row["trail_pe_fill_cov"] == pytest.approx(0.35 / 0.40, abs=1e-3)


def test_no_fmp_columns_no_fill_keys():
    d = _cons().drop(columns=["fmp_trail_pe", "fmp_ps", "fmp_roe"])
    row = fu.fund_fundamentals("SMH", cons=d)
    assert not [k for k in row if "_fill_" in k]


def test_fill_columns_and_fmp_columns_have_legend_entries():
    row = fu.fund_fundamentals("SMH", cons=_cons())
    fill = [k for k in row if "_fill_" in k]
    assert len(fill) == 3 * len(fu.FMP_FILL)
    for col in fill:
        assert f"*_fill_{col.rsplit('_', 1)[1]}" in digest._legend_for([col]), col
    for col in fu.FMP_FILL.values():
        assert "fmp_*" in digest._legend_for([col]), col


class Recorder:
    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def __call__(self, symbol):
        self.asked.append(symbol)
        return self.answers.get(symbol)


def _pack_cons() -> pd.DataFrame:
    full = {"trail_pe": 40.0, "ps": 25.0, "pb": 30.0, "ev_ebitda": 35.0}
    full |= {"net_margin": 0.5, "gross_margin": 0.7, "roe": 1.0, "ccy_mismatch": False}
    rows = [
        {"etf": "SMH", "symbol": "NVDA", "weight": 0.2, **full},
        {"etf": "SOXX", "symbol": "NVDA", "weight": 0.1, **full},
        {"etf": "SMH", "symbol": "TSM", "weight": 0.1, **full, "ccy_mismatch": True},
        {"etf": "SOXX", "symbol": "TSM", "weight": 0.1, **full, "ccy_mismatch": True},
        {"etf": "SMH", "symbol": "RIVN", "weight": 0.05, **full, "trail_pe": NAN, "roe": NAN},
        {"etf": "SMH", "symbol": "ASML.AS", "weight": 0.05},  # foreign, no yfinance data
    ]
    return pd.DataFrame(rows)


def test_add_fmp_ttm_asks_only_for_holdings_that_need_it(monkeypatch):
    monkeypatch.setenv(fmp.KEY_ENV, "test-key")
    ratios = Recorder({"TSM": {"fmp_ps": 12.1, "fmp_pb": 8.6}, "RIVN": {"fmp_trail_pe": -5.5}})
    metrics = Recorder({"RIVN": {"fmp_roe": -0.6}})
    out = fu.add_fmp_ttm(_pack_cons(), ratios=ratios, metrics=metrics)
    assert ratios.asked == ["TSM", "RIVN"]  # once each, NVDA complete, ASML.AS foreign
    assert metrics.asked == ["RIVN"]
    assert list(out.loc[out.symbol == "TSM", "fmp_ps"]) == [12.1, 12.1]
    assert out.loc[out.symbol == "NVDA", "fmp_ps"].isna().all()
    assert out.loc[out.symbol == "RIVN", "fmp_roe"].item() == -0.6
    assert set(fu.FMP_FILL.values()) <= set(out.columns)


def test_add_fmp_ttm_without_a_key_changes_nothing():
    ratios = Recorder({})
    cons = _pack_cons()
    out = fu.add_fmp_ttm(cons, ratios=ratios, metrics=ratios)
    pd.testing.assert_frame_equal(out, cons)
    assert ratios.asked == []


def test_fundamentals_table_fills_a_live_pack(monkeypatch):
    cons = _pack_cons()
    monkeypatch.setattr(fu, "constituents", lambda t, **k: cons[cons.etf == t])
    seen = []

    def fill(c):
        seen.append(len(c))
        return c.assign(fmp_ps=4.0)

    monkeypatch.setattr(fu, "add_fmp_ttm", fill)
    monkeypatch.setattr(fu, "_retry_blank_holdings", lambda *a: None)  # no Yahoo here
    fund, out = fu.fundamentals_table(["SMH", "SOXX"], with_constituents=True, max_workers=1)
    assert seen == [len(cons)] and "fmp_ps" in out.columns
    assert "ps_fill_wt" in fund.columns
    fund, out = fu.fundamentals_table(["SMH"], with_constituents=True, with_fmp=False)
    assert seen == [len(cons)] and "fmp_ps" not in out.columns


def test_roe_is_not_filled_over_a_negative_book():
    """RBRK: loss over negative equity gives FMP an ROE of +0.48. yfinance leaves it blank."""
    d = pd.DataFrame(
        [
            {"etf": "IGV", "symbol": "MSFT", "weight": 0.2, "pb": 10.0, "roe": 0.3},
            {"etf": "IGV", "symbol": "RBRK", "weight": 0.1, "pb": -46.8, "roe": NAN, "fmp_roe": 0.48},
            {"etf": "IGV", "symbol": "NEWCO", "weight": 0.1, "pb": NAN, "roe": NAN,
             "fmp_pb": 3.0, "fmp_roe": 0.1},
        ]
    )  # fmt: skip
    row = fu.fund_fundamentals("IGV", cons=d)
    assert row["roe_fill_cov"] == pytest.approx(0.3 / 0.4, abs=1e-3)  # MSFT + NEWCO, not RBRK
    assert row["roe_fill_wt"] == pytest.approx((0.2 * 0.3 + 0.1 * 0.1) / 0.3, abs=1e-4)


def test_add_fmp_ttm_does_not_ask_roe_over_a_negative_book(monkeypatch):
    monkeypatch.setenv(fmp.KEY_ENV, "test-key")
    cons = _pack_cons()
    cons.loc[cons.symbol == "RIVN", "pb"] = -2.0
    metrics = Recorder({})
    fu.add_fmp_ttm(cons, ratios=Recorder({}), metrics=metrics)
    assert metrics.asked == []


def test_ev_ebitda_is_not_filled_where_yfinance_has_the_holding_and_leaves_it_blank():
    """Banks: yfinance leaves EV/EBITDA blank on purpose (no EBITDA for a lender); FMP
    still reports one (JPM 19.2). Only a holding yfinance has no data for, or one whose
    value is a currency-mismatch error, takes FMP's."""
    d = pd.DataFrame(
        [
            {"etf": "KBWB", "symbol": "JPM", "weight": 0.2, "ps": 2.9, "market_cap": 8e11,
             "ev_ebitda": NAN, "fmp_ev_ebitda": 19.2},
            {"etf": "KBWB", "symbol": "NEWCO", "weight": 0.1, "fmp_ev_ebitda": 10.0},
            {"etf": "KBWB", "symbol": "TSM", "weight": 0.1, "ps": 0.4, "market_cap": 1e12,
             "ev_ebitda": 5.1, "ccy_mismatch": True, "fmp_ev_ebitda": 15.7},
        ]
    )  # fmt: skip
    row = fu.fund_fundamentals("KBWB", cons=d)
    assert row["ev_ebitda_fill_cov"] == pytest.approx(0.2 / 0.4, abs=1e-3)  # NEWCO + TSM
    want = fu._harmonic(pd.Series([10.0, 15.7]), pd.Series([0.1, 0.1]))
    assert row["ev_ebitda_fill_wt"] == pytest.approx(want, abs=1e-4)


def test_add_fmp_ttm_does_not_ask_a_bank_for_ev_ebitda_alone(monkeypatch):
    monkeypatch.setenv(fmp.KEY_ENV, "test-key")
    cons = _pack_cons()
    cons.loc[cons.symbol == "NVDA", "ev_ebitda"] = NAN  # a lender: yfinance has it, no EV/EBITDA
    ratios = Recorder({})
    fu.add_fmp_ttm(cons, ratios=ratios, metrics=Recorder({}))
    assert "NVDA" not in ratios.asked
