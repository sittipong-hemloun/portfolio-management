"""Analyst recommendation trends rolled up to funds. Offline."""

from __future__ import annotations

import pandas as pd
import pytest

import analyst_trends as at

NVDA = [  # newest first, as Finnhub returns
    {"period": "2026-11-01", "strongBuy": 25, "buy": 41, "hold": 2, "sell": 1, "strongSell": 0},
    {"period": "2026-10-01", "strongBuy": 24, "buy": 41, "hold": 3, "sell": 1, "strongSell": 0},
    {"period": "2026-08-01", "strongBuy": 20, "buy": 40, "hold": 8, "sell": 1, "strongSell": 0},
]


def test_score_is_the_mean_rating_from_one_strong_sell_to_five_strong_buy():
    assert at.score({"strongBuy": 1, "buy": 0, "hold": 0, "sell": 0, "strongSell": 1}) == 3.0
    assert at.score({"strongBuy": 0, "buy": 0, "hold": 0, "sell": 0, "strongSell": 0}) is None


def test_symbol_trend_compares_now_with_the_snapshot_three_months_back():
    t = at.symbol_trend(NVDA)
    now = (25 * 5 + 41 * 4 + 2 * 3 + 1 * 2) / 69
    then = (20 * 5 + 40 * 4 + 8 * 3 + 1 * 2) / 69
    assert t["period"] == "2026-11-01" and t["n_analysts"] == 69
    assert t["score"] == pytest.approx(now) and t["chg_3m"] == pytest.approx(now - then)


def test_symbol_trend_without_an_older_snapshot_has_a_level_and_no_change():
    t = at.symbol_trend(NVDA[:2])  # only one month of history
    assert t["score"] is not None and t["chg_3m"] is None
    assert at.symbol_trend([]) is None


def _cons():
    return pd.DataFrame(
        {"etf": ["SMH", "SMH", "SMH", "IBB"], "symbol": ["NVDA", "TSM", "ASML.AS", "GILD"],
         "weight": [0.20, 0.10, 0.05, 0.09]}
    )  # fmt: skip


def test_fund_trends_weight_the_change_by_the_holdings_that_have_one():
    trends = {
        "NVDA": {"score": 4.3, "chg_3m": 0.20, "n_analysts": 69, "period": "2026-11-01"},
        "TSM": {"score": 4.0, "chg_3m": -0.10, "n_analysts": 30, "period": "2026-11-01"},
    }
    out = at.fund_trends(_cons(), trends)
    smh = out.loc["SMH"]
    assert smh["rec_cov"] == pytest.approx(0.30)  # ASML has no data: 0.30 of 0.35 seen
    assert smh["rec_score_wt"] == pytest.approx((0.2 * 4.3 + 0.1 * 4.0) / 0.3)
    assert smh["rec_chg_3m_wt"] == pytest.approx((0.2 * 0.20 + 0.1 * -0.10) / 0.3)
    assert smh["rec_up_share"] == pytest.approx(0.2 / 0.3) and smh[
        "rec_down_share"
    ] == pytest.approx(0.1 / 0.3)
    assert out.loc["IBB", "rec_cov"] == 0.0 and pd.isna(out.loc["IBB", "rec_chg_3m_wt"])


def test_small_moves_count_as_neither_up_nor_down():
    trends = {"NVDA": {"score": 4.3, "chg_3m": 0.01, "n_analysts": 69, "period": "p"}}
    out = at.fund_trends(_cons(), trends)
    assert out.loc["SMH", "rec_up_share"] == 0.0 and out.loc["SMH", "rec_down_share"] == 0.0


def test_pack_trends_caches_symbols_and_stops_at_the_call_budget(tmp_path, monkeypatch):
    assert at.pack_trends(_cons(), cache_dir=tmp_path) is None  # no FINNHUB_API_KEY in tests
    monkeypatch.setenv("FINNHUB_API_KEY", "k")
    asked = []

    def fetch(symbol, key):
        asked.append(symbol)
        return NVDA

    kw = dict(cache_dir=tmp_path, fetch=fetch, today="2026-11-14", pause=0)
    out = at.pack_trends(_cons(), max_calls=2, **kw)
    assert asked == ["NVDA", "TSM"]  # heaviest first; the budget stops it there
    assert out.loc["SMH", "rec_cov"] == pytest.approx(0.30)
    again = at.pack_trends(_cons(), max_calls=5, **kw)
    assert asked == ["NVDA", "TSM", "GILD", "ASML"]  # cached ones are not asked again
    assert again.loc["IBB", "rec_cov"] == pytest.approx(0.09)


def test_a_failed_or_malformed_answer_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("FINNHUB_API_KEY", "k")

    def fetch(symbol, key):
        if symbol == "NVDA":
            raise ConnectionError("down")
        return {"error": "limit"}

    out = at.pack_trends(_cons(), cache_dir=tmp_path, fetch=fetch, today="2026-11-14", pause=0)
    assert out is None or (out["rec_cov"] == 0).all()
