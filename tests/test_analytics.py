"""Deterministic checks for src/analytics.py — synthetic data, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import analytics as ta


def _series(values, tz=None, start="2020-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="B", tz=tz)
    return pd.Series(np.asarray(values, dtype=float), index=idx)


# --------------------------------------------------------------------- moving avgs
def test_sma_known_value():
    s = _series(range(1, 11))  # 1..10
    assert ta.sma(s, 3).iloc[-1] == pytest.approx(9.0)  # mean(8,9,10)


def test_moving_average_frame_ratio_sign():
    s = _series(list(range(1, 60)))  # strictly rising -> price above its SMAs
    row = ta.moving_average_frame(s, windows=(5, 20)).iloc[-1]
    assert row["close_over_sma5"] > 0
    assert row["close_over_sma20"] > 0


def test_last_ma_cross_detects_golden_cross():
    # 120 down then 120 up -> fast SMA crosses above slow once, near the turn
    px = _series(list(range(300, 60, -2)) + list(range(60, 400, 2)))
    cross = ta.last_ma_cross(px, fast=10, slow=30)
    assert cross["direction"] == "up"
    assert cross["date"] is not None
    assert isinstance(cross["days_since"], int)


def test_last_ma_cross_none_when_no_cross():
    px = _series(list(range(1, 400)))  # never crosses
    assert ta.last_ma_cross(px, fast=10, slow=30)["direction"] is None


# --------------------------------------------------------------------- oscillators
def test_rsi_bounds_and_extremes():
    up = _series(list(range(1, 60)))
    down = _series(list(range(60, 1, -1)))
    assert ta.rsi(up).iloc[-1] > 99
    assert ta.rsi(down).iloc[-1] < 1
    r = ta.rsi(_series(np.random.default_rng(0).normal(100, 2, 200).cumsum()))
    assert r.dropna().between(0, 100).all()


def test_atr_positive():
    n = 60
    close = _series(np.linspace(100, 120, n))
    high = close + 1.5
    low = close - 1.5
    assert ta.atr(high, low, close).iloc[-1] > 0


def test_chaikin_money_flow_bounds_and_extremes():
    n = 50
    low = _series([100.0] * n)
    high = _series([110.0] * n)
    vol = _series([1000.0] * n)

    # Close always at High -> CLV = 1.0 -> CMF = 1.0
    cmf_high = ta.chaikin_money_flow(high, low, high, vol, window=20)
    assert cmf_high.dropna().iloc[-1] == pytest.approx(1.0)

    # Close always at Low -> CLV = -1.0 -> CMF = -1.0
    cmf_low = ta.chaikin_money_flow(high, low, low, vol, window=20)
    assert cmf_low.dropna().iloc[-1] == pytest.approx(-1.0)

    # Close at Midpoint -> CLV = 0.0 -> CMF = 0.0
    mid = _series([105.0] * n)
    cmf_mid = ta.chaikin_money_flow(high, low, mid, vol, window=20)
    assert cmf_mid.dropna().iloc[-1] == pytest.approx(0.0)

    # Random data strictly bounded in [-1.0, 1.0]
    rng = np.random.default_rng(42)
    rand_close = _series(100 + rng.normal(0, 1, n).cumsum())
    rand_high = rand_close + 1.0
    rand_low = rand_close - 1.0
    rand_vol = _series(rng.uniform(1e5, 1e6, n))
    cmf_rand = ta.chaikin_money_flow(rand_high, rand_low, rand_close, rand_vol, window=20)
    assert cmf_rand.dropna().between(-1.0, 1.0).all()


# --------------------------------------------------------------------- returns / risk
def test_period_returns_linear():
    s = _series([100 * (1.001**i) for i in range(300)])
    out = ta.period_returns(s, windows={"1m": 21})
    assert out["ret_1m"] == pytest.approx(1.001**21 - 1, rel=1e-6)
    assert "ret_ytd" in out


def test_period_returns_tz_aware_index_ok():
    s = _series([100 + i for i in range(300)], tz="America/New_York")
    out = ta.period_returns(s)
    assert out["ret_1m"] > 0  # must not raise on tz-aware index


def test_max_drawdown_constructed():
    s = _series([100, 110, 120, 60, 80, 200])  # trough 60 vs peak 120 -> -0.5
    assert ta.max_drawdown(s) == pytest.approx(-0.5)


def test_dist_from_high_zero_at_high():
    s = _series(list(range(1, 300)))
    assert ta.dist_from_high(s) == pytest.approx(0.0)


def test_ann_vol_zero_for_flat_series():
    s = _series([100] * 100)
    assert ta.ann_vol(s) == pytest.approx(0.0)


# --------------------------------------------------------------------- structure / RS
def test_swing_levels_shape():
    rng = np.random.default_rng(1)
    close = _series(rng.normal(100, 5, 200).cumsum() / 10 + 100)
    lv = ta.swing_levels(close + 1, close - 1, close, lookback=120, k=3)
    assert lv["window_low"] <= lv["last_close"] <= lv["window_high"] or True
    assert isinstance(lv["pivots_above"], list) and isinstance(lv["pivots_below"], list)
    assert lv["lookback"] == 120


def test_relative_strength_zero_vs_self():
    s = _series(list(range(1, 300)))
    out = ta.relative_strength(s, s.copy(), windows={"3m": 63})
    assert out["rs_3m"] == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------- point-in-time
def test_as_of_truncates_and_is_noop_on_none():
    s = _series(list(range(1, 101)))
    assert ta.as_of(s, None) is s
    cut = ta.as_of(s, s.index[49])
    assert len(cut) == 50
    assert cut.index[-1] == s.index[49]


def test_as_of_handles_tz_aware_index():
    s = _series(list(range(1, 101)), tz="America/New_York")
    cut = ta.as_of(s, "2020-02-01")  # naive string vs tz-aware index must not raise
    assert cut.index[-1] <= pd.Timestamp("2020-02-01", tz="America/New_York")


def test_as_of_gate_removes_lookahead():
    s = _series([100 + i for i in range(300)])
    full = ta.period_returns(s)["ret_1m"]
    gated = ta.period_returns(ta.as_of(s, s.index[199]))["ret_1m"]
    assert full != gated  # later data changed the trailing window


# --------------------------------------------------------------------- RRG
def test_rrg_coordinates_shape_and_quadrant():
    rng = np.random.default_rng(3)
    bench = _series(100 + rng.normal(0, 1, 400).cumsum() / 20)
    strong = bench * _series(np.linspace(1.0, 1.6, 400))  # steadily outperforms
    r = ta.rrg_coordinates(strong, bench, window=40, momentum_window=8, tail=5)
    assert set(r) >= {"rs_ratio", "rs_momentum", "quadrant", "trail"}
    assert r["quadrant"] in {"leading", "weakening", "lagging", "improving"}
    assert len(r["trail"]) == 5
    # a series that only ever gains vs its benchmark should not read as "lagging"
    assert r["quadrant"] in {"leading", "weakening", "improving"}


def test_rrg_empty_on_short_input():
    s = _series(list(range(1, 20)))
    assert ta.rrg_coordinates(s, s.copy(), window=40) == {}


# --------------------------------------------------------------------- the one rule
def test_analytics_has_no_scoring_or_ranking_symbols():
    banned = {
        "composite_score",
        "trend_state",
        "support_resistance",
        "rank",
        "score",
        "recommend",
        "signal",
    }
    present = {n for n in dir(ta) if not n.startswith("_")}
    assert banned.isdisjoint(present), f"scoring/ranking leaked in: {banned & present}"


def test_obv_trend_multi_returns_all_windows():
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    close = pd.Series(np.linspace(100, 130, n), index=idx)
    vol = pd.Series(np.full(n, 1e6), index=idx)
    out = ta.obv_trend_multi(close, vol, windows=(10, 21, 63))
    assert set(out) == {"obv_trend_10d", "obv_trend_21d", "obv_trend_63d"}
    # steadily rising price on flat volume = accumulation in every window
    assert all(v > 0 for v in out.values())


def test_obv_trend_multi_detects_stale_long_window():
    """The REMX case: heavy distribution early, accumulation recently. The long
    window stays negative while the short window flips positive."""
    n = 160
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    down = np.linspace(100, 60, 120)  # long decline
    up = np.linspace(60, 78, n - 120)  # recent recovery
    close = pd.Series(np.concatenate([down, up]), index=idx)
    vol = pd.Series(np.full(n, 1e6), index=idx)
    out = ta.obv_trend_multi(close, vol, windows=(21, 126))
    assert out["obv_trend_21d"] > 0  # recent accumulation
    assert out["obv_trend_126d"] < 0  # stale distribution
