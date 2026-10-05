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


def test_module_has_no_scoring_symbols():
    banned = {"score", "rank", "composite", "recommend", "signal", "rating"}
    present = {n for n in dir(h) if not n.startswith("_")}
    assert banned.isdisjoint(present), banned & present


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
