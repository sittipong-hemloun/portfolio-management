"""Holdings arithmetic + the real config/holdings.yaml. Offline."""

from __future__ import annotations

import math

import pandas as pd
import pytest

import holdings as h


def _doc(**over):
    base = {
        "holdings": [
            {"ticker": "aaa", "name": "A", "shares": 10.0, "cost_usd": 100.0, "value_usd": 120.0},
            {"ticker": "BBB", "name": "B", "shares": 2.0, "cost_usd": 100.0, "value_usd": 80.0},
        ]
    }
    base.update(over)
    return base


def test_real_holdings_file_loads_and_matches_its_declared_totals():
    doc = h.load_holdings()
    frame = h.positions_frame(doc)
    assert frame.index.is_unique and len(frame) >= 1
    # the broker rounds per position: a cent or two, never more
    assert all(abs(g) < 0.05 for g in h.account_total_gaps(doc).values())
    # avg_cost x shares reproduces cost_usd to the cent
    implied = (frame["avg_cost_usd"] * frame["shares"]).round(0)
    assert (implied - frame["cost_usd"].round(0)).abs().max() <= 1


def test_load_rejects_empty_and_duplicate(tmp_path):
    empty = tmp_path / "e.yaml"
    empty.write_text("holdings: []\n")
    with pytest.raises(ValueError):
        h.load_holdings(empty)
    dup = tmp_path / "d.yaml"
    dup.write_text("holdings:\n- {ticker: x}\n- {ticker: X}\n")
    with pytest.raises(ValueError):
        h.load_holdings(dup)


def test_cash_usd_reads_value_and_absence(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("cash_usd: 1234.5\nholdings:\n- {ticker: ais, shares: 1, cost_usd: 1}\n")
    assert h.cash_usd(h.load_holdings(p)) == 1234.5
    p.write_text("holdings:\n- {ticker: ais, shares: 1, cost_usd: 1}\n")
    assert h.cash_usd(h.load_holdings(p)) is None


def test_cash_usd_rejects_negative(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("cash_usd: -1\nholdings:\n- {ticker: ais, shares: 1, cost_usd: 1}\n")
    with pytest.raises(ValueError):
        h.cash_usd(h.load_holdings(p))


def test_allow_empty_accepts_all_cash_account(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("cash_usd: 2500\nholdings: []\n")
    with pytest.raises(ValueError):
        h.load_holdings(p)
    doc = h.load_holdings(p, allow_empty=True)
    assert doc["holdings"] == [] and h.cash_usd(doc) == 2500.0


def test_positions_frame_of_all_cash_account_is_empty(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("cash_usd: 2500\nholdings: []\n")
    frame = h.positions_frame(h.load_holdings(p, allow_empty=True))
    assert frame.empty
    assert frame.index.name == "ticker"
    assert list(frame.columns) == h.POSITION_COLS


def test_tickers_are_uppercased(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("holdings:\n- {ticker: ais, shares: 1, cost_usd: 1}\n")
    assert list(h.positions_frame(h.load_holdings(p)).index) == ["AIS"]


def test_mark_to_prices_values():
    frame = h.positions_frame(_loaded(_doc()))
    out = h.mark_to_prices(frame, {"AAA": 11.0, "BBB": 50.0})
    assert out.loc["AAA", "value_usd"] == pytest.approx(110.0)
    assert out.loc["AAA", "pnl_usd"] == pytest.approx(10.0)
    assert out.loc["AAA", "pnl_pct"] == pytest.approx(10.0)
    assert out.loc["BBB", "value_usd"] == pytest.approx(100.0)
    assert out["weight_pct"].sum() == pytest.approx(100.0)
    assert out.loc["AAA", "cost_usd"] == 100.0  # cost basis is never repriced


def test_missing_price_blanks_value_and_all_weights():
    frame = h.positions_frame(_loaded(_doc()))
    out = h.mark_to_prices(frame, {"AAA": 11.0})
    assert math.isnan(out.loc["BBB", "value_usd"])
    assert out["weight_pct"].isna().all()  # a weight over a partial total would be wrong


def test_totals():
    frame = h.positions_frame(_loaded(_doc()))
    t = h.totals(frame)
    assert t == {"cost_usd": 200.0, "value_usd": 200.0, "pnl_usd": 0.0, "pnl_pct": 0.0}


def test_account_total_gaps_flags_a_mismatch():
    doc = _loaded(_doc(account_totals={"cost_usd": 205.0, "value_usd": 200.0}))
    assert h.account_total_gaps(doc) == {"cost_usd": 5.0, "value_usd": 0.0}


def test_missing_from_watchlist_is_case_insensitive_and_keeps_order():
    assert h.missing_from_watchlist(["URAA", "ais", "TTXU"], ["AIS", "URA"]) == ["URAA", "TTXU"]


def test_last_close_skips_trailing_nan_row():
    idx = pd.to_datetime(["2026-10-01", "2026-10-02", "2026-10-03"])
    hist = pd.DataFrame({"Close": [10.0, 11.5, float("nan")]}, index=idx)
    assert h.last_close(hist) == ("2026-10-02", 11.5)


@pytest.mark.parametrize("bad", [None, pd.DataFrame(), pd.DataFrame({"Open": [1.0]})])
def test_last_close_returns_none_without_data(bad):
    assert h.last_close(bad) is None


def _loaded(doc):
    """Run a doc through load_holdings' normalisation (uppercase tickers) without a file."""
    for r in doc["holdings"]:
        r["ticker"] = r["ticker"].upper()
    return doc


# ---------------------------------------------------------------- portfolio risk facts
def _rets(n: int = 300, seed: int = 1) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    a = rng.normal(0, 0.03, n)
    b = rng.normal(0, 0.01, n)
    return pd.DataFrame({"AAA": a, "BBB": b, "HEDGE": -a}, index=idx)


def test_risk_shares_sum_to_one_and_weights_are_rescaled():
    per, summ = h.portfolio_risk(_rets(), {"AAA": 60.0, "BBB": 40.0})
    assert per["weight"].sum() == pytest.approx(1.0)
    assert per.loc["AAA", "weight"] == pytest.approx(0.6)
    assert per["risk_share"].sum() == pytest.approx(1.0)
    # the high-vol position carries more risk than its weight
    assert per.loc["AAA", "risk_share"] > per.loc["AAA", "weight"]
    assert summ["n_days"] == 300 and summ["ann_vol"] > 0


def test_single_position_portfolio_is_that_position():
    r = _rets()
    per, summ = h.portfolio_risk(r, {"AAA": 1.0})
    assert per.loc["AAA", "risk_share"] == pytest.approx(1.0)
    assert summ["ann_vol"] == pytest.approx(r["AAA"].std() * math.sqrt(252))
    assert per.loc["AAA", "corr_to_portfolio"] == pytest.approx(1.0)


def test_an_offsetting_position_has_negative_risk_share():
    per, _ = h.portfolio_risk(_rets(), {"AAA": 0.8, "HEDGE": 0.2})
    assert per.loc["HEDGE", "risk_share"] < 0
    assert per["risk_share"].sum() == pytest.approx(1.0)


def test_drawdown_and_worst_window_of_a_known_path():
    idx = pd.date_range("2025-01-01", periods=30, freq="B")
    r = pd.DataFrame({"AAA": [0.10] + [-0.05] * 4 + [0.0] * 25}, index=idx)
    _, summ = h.portfolio_risk(r, {"AAA": 1.0}, worst_window=4)
    assert summ["max_drawdown"] == pytest.approx(0.95**4 - 1)
    assert summ["worst_day"] == pytest.approx(-0.05)
    assert summ["worst_4d"] == pytest.approx(0.95**4 - 1)


def test_portfolio_risk_rejects_unknown_ticker():
    with pytest.raises(KeyError):
        h.portfolio_risk(_rets(), {"ZZZ": 1.0})


def test_aligned_returns_keeps_only_common_dates_and_window():
    idx = pd.date_range("2025-01-01", periods=10, freq="B")
    closes = pd.DataFrame(
        {"OLD": range(100, 110), "NEW": [None] * 4 + list(range(50, 56))}, index=idx, dtype=float
    )
    r = h.aligned_returns(closes, window=3)
    assert len(r) == 3 and r.notna().all().all()
    assert h.aligned_returns(closes).index[0] == idx[5]  # first common return


# ---------------------------------------------------------------- what-if mixes
def test_parse_mix_reads_percents_decimals_and_cash():
    assert h.parse_mix("smh=30, SKYY=35,IBB=35") == {"SMH": 30.0, "SKYY": 35.0, "IBB": 35.0}
    assert h.parse_mix("SMH=30%,CASH=70%") == {"SMH": 0.30, "CASH": 0.70}
    assert h.parse_mix("SMH=0.4,IBB=0.6") == {"SMH": 0.4, "IBB": 0.6}


@pytest.mark.parametrize(
    "text",
    ["", "SMH", "SMH=abc", "SMH=0", "SMH=-5,IBB=5", "SMH=1,SMH=2", "=5", "SMH=0.3,IBB=35"],
)
def test_parse_mix_rejects_bad_input(text):
    with pytest.raises(ValueError):
        h.parse_mix(text)


def test_cash_scales_risk_and_carries_none_of_it():
    r = _rets()
    summary, per = h.compare_mixes(r, {"all_in": {"AAA": 1.0}, "half_cash": {"AAA": 1, "CASH": 1}})
    assert summary.loc["half_cash", "ann_vol"] == pytest.approx(
        summary.loc["all_in", "ann_vol"] / 2
    )
    assert per["half_cash"].loc["CASH", "risk_share"] == pytest.approx(0.0)
    assert per["half_cash"].loc["AAA", "risk_share"] == pytest.approx(1.0)
    assert math.isnan(per["half_cash"].loc["CASH", "corr_to_portfolio"])


def test_compare_mixes_keeps_order_and_names_the_largest_risk():
    summary, per = h.compare_mixes(
        _rets(), {"second": {"BBB": 1.0}, "first": {"AAA": 0.5, "BBB": 0.5}}
    )
    assert list(summary.index) == ["second", "first"]
    assert summary.loc["first", "top_risk_ticker"] == "AAA"
    assert (summary["n_days"] == 300).all()  # every mix on the same window
    assert set(per) == {"second", "first"}
