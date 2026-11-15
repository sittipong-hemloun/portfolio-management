"""watch.yaml conditions against synthetic closes. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import watch as w


def _closes():
    idx = pd.bdate_range("2025-01-01", periods=260)
    up = np.linspace(100, 160, 260)  # steadily rising: above its SMA200
    down = np.r_[np.full(255, 100.0), [99, 98, 97, 96, 95.0]]
    spike = np.r_[np.full(255, 50.0), [50, 56, 50, 50, 50.0]]  # one close above 55, then back
    return pd.DataFrame({"UP": up, "DOWN": down, "SPIKE": spike}, index=idx)


def _cond(ticker, when, level=None):
    return {"ticker": ticker, "when": when, "level": level, "note": ""}


def test_real_watch_file_loads():
    conds = w.load_conditions()
    assert conds and all(c["when"] in w.KINDS for c in conds)


def test_price_and_sma_conditions():
    out = w.check(
        [_cond("UP", "close_above_sma200"), _cond("DOWN", "close_below", 97.5),
         _cond("DOWN", "close_above", 120)],
        _closes(),
    ).set_index(["ticker", "when"])  # fmt: skip
    assert bool(out.loc[("UP", "close_above_sma200"), "met_latest"]) is True
    assert out.loc[("UP", "close_above_sma200"), "distance"] > 0
    row = out.loc[("DOWN", "close_below")]
    third_last = _closes().index[-3].strftime("%Y-%m-%d")  # the close of 97, first below 97.5
    assert bool(row["met_latest"]) is True and row["first_met_in_window"] == third_last
    assert bool(out.loc[("DOWN", "close_above"), "met_latest"]) is False


def test_window_catches_a_close_that_did_not_last():
    row = w.check([_cond("SPIKE", "close_above", 55)], _closes(), lookback=5).iloc[0]
    assert bool(row["met_latest"]) is False
    assert row["first_met_in_window"] is not None


def test_breadth_and_missing_data():
    out = w.check(
        [_cond("URA", "breadth_above", 0.5), _cond("XXX", "close_above", 1),
         _cond("URNM", "breadth_above", 0.5)],
        _closes().iloc[:150],
        {"URA": 0.30},
        breadth_date="2026-11-08",
    )  # fmt: skip
    assert bool(out.iloc[0]["met_latest"]) is False and out.iloc[0]["as_of"] == "2026-11-08"
    assert list(out["error"].fillna("")) == ["", "no_price_data", "no_breadth_in_pack"]


def test_sma_needs_enough_bars():
    row = w.check([_cond("UP", "close_above_sma200")], _closes().iloc[:150]).iloc[0]
    assert row["error"] == "fewer_than_200_bars"


@pytest.mark.parametrize(
    "body",
    ["conditions: []", "conditions:\n- ticker: A\n  when: someday",
     "conditions:\n- ticker: A\n  when: close_above"],
)  # fmt: skip
def test_load_rejects_bad_files(tmp_path, body):
    p = tmp_path / "watch.yaml"
    p.write_text(body)
    with pytest.raises(ValueError):
        w.load_conditions(p)


def _bars(last_close=100.0, n=60):
    """Flat at 100 with a 2-point daily range, then one final close."""
    idx = pd.bdate_range("2026-01-01", periods=n)
    close = pd.Series(100.0, index=idx)
    close.iloc[-1] = last_close
    c = pd.DataFrame({"AAA": close})
    return c, c + 1.0, c - 1.0  # closes, highs, lows


def test_close_below_chandelier_compares_the_close_with_that_days_trailing_level():
    import analytics as ta

    closes, highs, lows = _bars(last_close=94.0)
    row = w.check([_cond("AAA", "close_below_chandelier")], closes, highs=highs, lows=lows).iloc[0]
    level = ta.chandelier_stop(highs["AAA"], lows["AAA"], closes["AAA"], window=22, mult=3.0)
    assert 94.0 < level < 95.0  # 101 high - 3 x an ATR just above 2
    assert row["level"] == pytest.approx(level, abs=1e-4)
    assert bool(row["met_latest"]) is True and row["first_met_in_window"] == "2026-03-25"
    assert row["distance"] == pytest.approx(94.0 / level - 1, abs=1e-5)


def test_close_above_the_chandelier_level_is_not_met():
    closes, highs, lows = _bars(last_close=100.0)
    row = w.check([_cond("AAA", "close_below_chandelier")], closes, highs=highs, lows=lows).iloc[0]
    assert bool(row["met_latest"]) is False and row["level"] == pytest.approx(95.0)


def test_chandelier_condition_without_high_low_bars_is_an_error_not_a_guess():
    closes, _, _ = _bars()
    row = w.check([_cond("AAA", "close_below_chandelier")], closes).iloc[0]
    assert row["error"] == "no_high_low_data"


def test_chandelier_condition_needs_a_full_window():
    closes, highs, lows = _bars(n=10)
    row = w.check([_cond("AAA", "close_below_chandelier")], closes, highs=highs, lows=lows).iloc[0]
    assert row["error"] == "fewer_than_22_bars"


def test_chandelier_condition_loads_without_a_level(tmp_path):
    f = tmp_path / "watch.yaml"
    f.write_text("conditions:\n- {ticker: ibb, when: close_below_chandelier}\n")
    assert w.load_conditions(f) == [
        {"ticker": "IBB", "when": "close_below_chandelier", "level": None, "note": ""}
    ]
