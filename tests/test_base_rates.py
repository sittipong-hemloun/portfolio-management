"""Base-rate engine on synthetic closes. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import base_rates as br


def _series(values, start="2020-01-01"):
    return pd.Series(np.asarray(values, float), index=pd.bdate_range(start, periods=len(values)))


def test_parse_rules():
    assert br.parse_rules("close_vs_sma200<0, ret_21d<=-0.15") == [
        ("close_vs_sma200", "<", 0.0),
        ("ret_21d", "<=", -0.15),
    ]


@pytest.mark.parametrize("text", ["", "price<1", "ret_21d<<1", "ret_21d<abc", "rsi14"])
def test_parse_rules_rejects_bad_input(text):
    with pytest.raises(ValueError):
        br.parse_rules(text)


def test_features_are_causal():
    s = _series(np.linspace(100, 200, 300))
    full = br.features(s)
    cut = br.features(s.iloc[:250])
    # a feature on day 249 must not change when later bars are added
    pd.testing.assert_series_equal(full.iloc[249], cut.iloc[249], check_names=False)
    assert full["sma50_above_sma200"].iloc[-1] == 1.0
    assert np.isnan(full["sma50_above_sma200"].iloc[10])  # SMA200 not ready yet


def test_event_dates_count_episode_starts_with_a_gap():
    idx = pd.bdate_range("2020-01-01", periods=60)
    mask = pd.Series(False, index=idx)
    mask.iloc[[5, 6, 7]] = True  # one episode
    mask.iloc[[10]] = True  # restarts 3 bars later: inside min_gap, dropped
    mask.iloc[[40, 41]] = True  # a new episode far enough away
    ev = br.event_dates(mask, min_gap=21)
    assert list(ev) == [idx[5], idx[40]]


def test_forward_returns_and_missing_tail():
    s = _series([100, 110, 121, 133.1])
    fr = br.forward_returns(s, s.index[[0, 2]], {"1d": 1, "2d": 2})
    assert fr.loc[0, "ret_1d"] == pytest.approx(0.10)
    assert fr.loc[0, "ret_2d"] == pytest.approx(0.21)
    assert np.isnan(fr.loc[1, "ret_2d"])  # history runs out


def test_base_rates_end_to_end():
    # rise, then drop below the 200-day, then recover
    vals = np.r_[np.linspace(100, 150, 260), np.linspace(150, 120, 40), np.linspace(120, 170, 200)]
    closes = {"AAA": _series(vals), "BBB": _series(np.linspace(100, 300, 500))}
    rules = br.parse_rules("close_vs_sma200<0")
    res = br.base_rates(closes, rules, horizons={"1m": 21, "3m": 63}, min_gap=21)
    ev = res["events"]
    assert set(ev["ticker"]) == {"AAA"} and len(ev) >= 1
    assert res["summary"].loc["1m", "n"] >= 1
    assert res["baseline"].loc["3m", "n"] > res["summary"].loc["3m", "n"]
    assert res["n_event_months"] >= 1
    assert res["current"].empty  # AAA ends far above its SMA200


def test_current_lists_funds_meeting_the_condition_today():
    vals = np.r_[np.linspace(100, 150, 260), np.linspace(150, 100, 30)]
    res = br.base_rates({"AAA": _series(vals)}, br.parse_rules("close_vs_sma200<0"))
    assert list(res["current"]["ticker"]) == ["AAA"]
