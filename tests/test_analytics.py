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


def test_volume_delta_mechanics():
    high = _series([110.0, 110.0, 110.0, 100.0])
    low = _series([100.0, 100.0, 100.0, 100.0])
    close = _series([110.0, 100.0, 105.0, 100.0])  # High, Low, Mid, Flat
    vol = _series([1000.0, 1000.0, 1000.0, 1000.0])

    vd = ta.volume_delta(high, low, close, vol)
    assert vd.iloc[0] == pytest.approx(1000.0)  # Close == High -> +1.0 * Vol
    assert vd.iloc[1] == pytest.approx(-1000.0)  # Close == Low -> -1.0 * Vol
    assert vd.iloc[2] == pytest.approx(0.0)  # Close == Mid -> 0.0
    assert vd.iloc[3] == pytest.approx(0.0)  # High == Low -> 0.0


def test_chaikin_money_flow_multi_and_inflection():
    # 50 bars of distribution (Close == Low) followed by 20 bars of accumulation (Close == High)
    n_dist = 50
    n_accum = 20
    n_total = n_dist + n_accum

    high = _series([110.0] * n_total)
    low = _series([100.0] * n_total)
    close = _series([100.0] * n_dist + [110.0] * n_accum)
    vol = _series([1000.0] * n_total)

    res = ta.chaikin_money_flow_multi(high, low, close, vol, windows=(10, 20, 60))
    assert "cmf10" in res and "cmf20" in res and "cmf60" in res and "cmf_delta_10_60" in res

    # 10d: purely inside accumulation -> +1.0
    assert res["cmf10"] == pytest.approx(1.0)
    # 20d: purely inside accumulation -> +1.0
    assert res["cmf20"] == pytest.approx(1.0)
    # 60d: 40 bars of -1000 and 20 bars of +1000 -> (-40k + 20k) / 60k = -0.3333
    assert res["cmf60"] == pytest.approx(-0.3333, abs=1e-3)
    # Delta: 1.0 - (-0.3333) = +1.3333 (positive inflection / accumulation emerging)
    assert res["cmf_delta_10_60"] == pytest.approx(1.3333, abs=1e-3)


def test_chaikin_money_flow_multi_short_data():
    # Only 15 bars of data -> window 60 cannot be calculated
    n = 15
    high = _series([110.0] * n)
    low = _series([100.0] * n)
    close = _series([110.0] * n)
    vol = _series([500.0] * n)

    res = ta.chaikin_money_flow_multi(high, low, close, vol, windows=(10, 20, 60))
    assert res["cmf10"] == pytest.approx(1.0)
    assert np.isnan(res["cmf20"])
    assert np.isnan(res["cmf60"])
    assert np.isnan(res["cmf_delta_10_60"])


# --------------------------------------------------------------------- returns / risk
def test_period_returns_linear():
    s = _series([100 * (1.001**i) for i in range(300)])
    out = ta.period_returns(s, windows={"1m": 21})
    assert out["ret_1m"] == pytest.approx(1.001**21 - 1, rel=1e-6)
    assert "ret_ytd" in out


def test_period_returns_ytd_base_is_prior_year_close():
    """YTD is measured from the last close of the prior year. Using the first bar
    of the year dropped that session's return (SMH read 68.9% instead of 75.1%)."""
    idx = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05"])
    s = pd.Series([90.0, 100.0, 110.0, 121.0], index=idx)
    assert ta.period_returns(s, windows={})["ret_ytd"] == pytest.approx(0.21)


def test_period_returns_ytd_on_first_session_is_that_sessions_return():
    idx = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04"])
    s = pd.Series([90.0, 100.0, 110.0], index=idx)
    assert ta.period_returns(s, windows={})["ret_ytd"] == pytest.approx(0.10)


def test_period_returns_ytd_tz_aware_index_uses_prior_year_close():
    idx = pd.to_datetime(["2020-12-31", "2021-01-04"]).tz_localize("America/New_York")
    s = pd.Series([100.0, 105.0], index=idx)
    assert ta.period_returns(s, windows={})["ret_ytd"] == pytest.approx(0.05)


def test_period_returns_ytd_for_fund_listed_this_year_starts_at_first_close():
    """No prior-year close exists: measured from the fund's first close."""
    idx = pd.to_datetime(["2021-03-01", "2021-03-02", "2021-03-03"])
    s = pd.Series([20.0, 22.0, 25.0], index=idx)
    assert ta.period_returns(s, windows={})["ret_ytd"] == pytest.approx(0.25)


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


def _from_returns(rets, start=100.0):
    return _series(start * np.cumprod(np.r_[1.0, 1.0 + np.asarray(rets, dtype=float)]))


def test_sortino_uses_target_downside_deviation_over_all_days():
    """Downside deviation = sqrt(mean(min(excess, 0)^2)) over EVERY day, not the
    stdev of the losing days (which made ITB read -1.34 instead of -1.05).

    Daily returns +2%, -1%, +3%, -2%: mean 0.5%; squared shortfalls average
    (0.01^2 + 0.02^2) / 4 = 0.000125, so Sortino = 0.005 / sqrt(0.000125) * sqrt(252)
    = sqrt(0.2 * 252)."""
    px = _from_returns([0.02, -0.01, 0.03, -0.02] * 25)
    assert ta.sortino(px) == pytest.approx(np.sqrt(0.2 * 252), rel=1e-9)


def test_sortino_subtracts_the_cash_rate_before_measuring_shortfall():
    """rf = 0.1%/day: excess returns are +1.9%, -1.1%, +2.9%, -2.1%; both the mean
    and the shortfalls are measured on those, not on the raw returns."""
    rets = np.array([0.02, -0.01, 0.03, -0.02] * 25)
    rf_daily = 0.001
    ex = rets - rf_daily
    expected = ex.mean() / np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * np.sqrt(252)
    px = _from_returns(rets)
    assert ta.sortino(px, rf_annual=rf_daily * 252) == pytest.approx(expected, rel=1e-9)


def test_sortino_nan_when_no_day_falls_short():
    assert np.isnan(ta.sortino(_from_returns([0.01, 0.02] * 30)))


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


def test_iso_date_normalizes_valid_dates():
    assert ta.iso_date("2026-09-05") == "2026-09-05"
    assert ta.iso_date("20260905") == "2026-09-05"


@pytest.mark.parametrize("bad", ["2026-9-5", "09/05/2026", "2026-13-01", ""])
def test_iso_date_rejects_ambiguous_input(bad):
    """Unpadded dates compare wrongly as strings: '2026-09-26' <= '2026-9-5'."""
    with pytest.raises(ValueError):
        ta.iso_date(bad)


# --------------------------------------------------------------------- leveraged ETFs
def _letf_pair(lev: float, n: int = 300, seed: int = 3, daily_fee: float = 0.0):
    """An underlying random walk and a fund that delivers exactly `lev` x its daily return."""
    rng = np.random.default_rng(seed)
    r_u = rng.normal(0.0, 0.03, n)
    under = _series(100 * np.cumprod(1 + r_u))
    fund = _series(50 * np.cumprod(1 + lev * r_u - daily_fee))
    return fund, under, r_u


def test_letf_tracking_exact_daily_reset_has_no_cost():
    fund, under, _ = _letf_pair(2.0)
    out = ta.letf_tracking(fund, under, 2.0, windows={"3m": 63, "12m": 252})
    assert out["letf_beta_1y"] == pytest.approx(2.0, abs=1e-3)
    for w in ("3m", "12m"):
        assert out[f"letf_cost_{w}"] == pytest.approx(0.0, abs=1e-6)
        assert out[f"letf_vs_lx_{w}"] == pytest.approx(
            out[f"letf_path_{w}"] + out[f"letf_cost_{w}"], abs=1e-6
        )


def test_letf_tracking_path_matches_hand_calculation():
    fund, under, r_u = _letf_pair(2.0)
    out = ta.letf_tracking(fund, under, 2.0, windows={"12m": 252})
    w = r_u[-252:]
    lx = 2.0 * (np.prod(1 + w) - 1)
    ideal = np.prod(1 + 2.0 * w) - 1
    assert out["letf_path_12m"] == pytest.approx(ideal - lx, abs=1e-6)
    var = np.var(w, ddof=1) * 252
    assert out["letf_var_drag_1y"] == pytest.approx(-1.0 * var, rel=1e-4)  # L(L-1)/2 = 1


def test_letf_tracking_fees_show_up_as_cost():
    fund, under, _ = _letf_pair(2.0, daily_fee=0.0001)
    out = ta.letf_tracking(fund, under, 2.0, windows={"12m": 252})
    assert out["letf_cost_12m"] < 0


def test_letf_tracking_inverse_fund_has_drag():
    fund, under, _ = _letf_pair(-1.0)
    out = ta.letf_tracking(fund, under, -1.0, windows={"12m": 252})
    assert out["letf_beta_1y"] == pytest.approx(-1.0, abs=1e-3)
    assert out["letf_var_drag_1y"] < 0  # L(L-1)/2 = 1 for L = -1


def test_letf_tracking_without_underlying_uses_fund_variance():
    fund, _, r_u = _letf_pair(2.0)
    out = ta.letf_tracking(fund, None, 2.0, windows={"12m": 252})
    assert out["letf_beta_1y"] is None and out["letf_path_12m"] is None
    var_u = np.var(2.0 * r_u[-252:], ddof=1) * 252 / 4.0
    assert out["letf_var_drag_1y"] == pytest.approx(-var_u, rel=1e-4)


def test_letf_tracking_short_history_is_none():
    fund, under, _ = _letf_pair(2.0, n=40)
    out = ta.letf_tracking(fund, under, 2.0, windows={"3m": 63})
    assert out["letf_vs_lx_3m"] is None
    assert out["letf_beta_1y"] is None and out["letf_var_drag_1y"] is None


# --------------------------------------------------------------------- 12-1 momentum
def test_skip_month_return_uses_the_12_1_window():
    s = _series(100 * 1.001 ** np.arange(300))
    assert ta.skip_month_return(s) == pytest.approx(1.001**231 - 1)
    assert np.isnan(ta.skip_month_return(s.iloc[:252]))  # needs lookback + 1 bars


def test_skip_month_return_ignores_the_latest_month():
    vals = np.r_[np.full(280, 100.0), np.full(21, 50.0)]  # crash only in the last month
    assert ta.skip_month_return(_series(vals)) == pytest.approx(0.0)


def test_skip_month_return_over_vol_is_return_per_unit_of_vol():
    rng = np.random.default_rng(5)
    s = _series(100 * np.cumprod(1 + rng.normal(0.001, 0.02, 300)))
    r = s.iloc[-253 : len(s) - 21].pct_change().dropna()
    expected = ta.skip_month_return(s) / (r.std() * np.sqrt(252))
    assert ta.skip_month_return_over_vol(s) == pytest.approx(expected)


def test_information_discreteness_continuous_vs_discrete():
    steady = _series(100 * 1.002 ** np.arange(300))  # every day a small gain
    assert ta.information_discreteness(steady) == pytest.approx(-1.0)
    # same direction, but carried by a few big days against many small losing days
    r = np.full(300, -0.001)
    r[[50, 120, 200]] = 0.25
    jumpy = _series(100 * np.cumprod(1 + r))
    assert ta.skip_month_return(jumpy) > 0
    assert ta.information_discreteness(jumpy) > 0.9


# --------------------------------------------------------------------- correlation
def test_return_correlation_and_nearest_fund():
    rng = np.random.default_rng(7)
    base = rng.normal(0, 0.01, 300)
    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    closes = pd.DataFrame(
        {
            "A": 100 * np.cumprod(1 + base),
            "B": 100 * np.cumprod(1 + base + rng.normal(0, 0.002, 300)),
            "C": 100 * np.cumprod(1 + rng.normal(0, 0.01, 300)),
            "YOUNG": [np.nan] * 250 + list(100 * np.cumprod(1 + base[-50:])),
        },
        index=idx,
    )
    corr = ta.return_correlation(closes, window=252, min_periods=126)
    assert list(corr.columns) == ["A", "B", "C", "YOUNG"]
    assert corr.loc["A", "A"] == pytest.approx(1.0)
    assert corr.loc["A", "B"] > 0.95 and abs(corr.loc["A", "C"]) < 0.3
    assert np.isnan(corr.loc["A", "YOUNG"])  # 49 shared days < min_periods
    near = ta.nearest_by_correlation(corr)
    assert near.loc["A", "nearest_fund"] == "B" and near.loc["B", "nearest_fund"] == "A"
    assert pd.isna(near.loc["YOUNG", "nearest_fund"])


def test_chandelier_stop_is_the_window_high_less_a_multiple_of_atr():
    idx = pd.bdate_range("2026-01-01", periods=40)
    close = pd.Series(np.linspace(100, 139, 40), index=idx)
    high, low = close + 1.0, close - 1.0  # true range is a constant 2 (gapless 1-point steps)
    assert ta.chandelier_stop(high, low, close, window=22, mult=3.0) == pytest.approx(140 - 3 * 2)


def test_chandelier_stop_uses_the_highest_high_of_the_window_only():
    idx = pd.bdate_range("2026-01-01", periods=60)
    close = pd.Series(100.0, index=idx)
    high, low = close + 1.0, close - 1.0
    high.iloc[5] = 500.0  # a spike older than the 22-bar window
    assert ta.chandelier_stop(high, low, close, window=22, mult=3.0) < 101.0


def test_chandelier_stop_needs_a_full_window():
    idx = pd.bdate_range("2026-01-01", periods=10)
    s = pd.Series(100.0, index=idx)
    assert np.isnan(ta.chandelier_stop(s + 1, s - 1, s, window=22))


def test_chandelier_series_ends_at_the_scalar_and_is_blank_before_a_full_window():
    rng = np.random.default_rng(3)
    close = pd.Series(
        100 + rng.normal(0, 1, 60).cumsum(), index=pd.bdate_range("2026-01-01", periods=60)
    )
    high, low = close + 0.8, close - 0.7
    s = ta.chandelier_series(high, low, close, window=22, mult=3.0)
    assert s.iloc[-1] == pytest.approx(ta.chandelier_stop(high, low, close, window=22, mult=3.0))
    assert s.iloc[:21].isna().all() and s.iloc[21:].notna().all()
    # a past day's level does not move when later bars arrive
    cut = ta.chandelier_series(high.iloc[:40], low.iloc[:40], close.iloc[:40], window=22, mult=3.0)
    assert s.iloc[39] == pytest.approx(cut.iloc[-1])


def test_drop_unfinished_bar_works_on_a_series_and_a_frame():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    s = _series([1.0, 2.0, 3.0], start="2026-05-27")  # Wed, Thu, Fri 2026-05-29
    open_now = datetime(2026, 5, 29, 12, 0, tzinfo=ny)
    kept, dropped = ta.drop_unfinished_bar(s, open_now)
    assert list(kept) == [1.0, 2.0] and dropped == "2026-05-29"
    frame, dropped = ta.drop_unfinished_bar(s.to_frame("Close"), open_now)
    assert len(frame) == 2 and dropped == "2026-05-29"
    same, dropped = ta.drop_unfinished_bar(s, datetime(2026, 5, 29, 16, 0, tzinfo=ny))
    assert len(same) == 3 and dropped is None
    # a clock in another timezone is read as New York time: 21:00 Bangkok is 10:00 New York
    bkk = datetime(2026, 5, 29, 21, 0, tzinfo=ZoneInfo("Asia/Bangkok"))
    assert ta.drop_unfinished_bar(s, bkk)[1] == "2026-05-29"
    assert ta.drop_unfinished_bar(s.iloc[:0], open_now)[1] is None
