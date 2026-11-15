"""Leverage rules R1-R6 on synthetic closes: point-in-time and the locked definitions. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import analytics as ta
import leverage_rules as lr


def _walk(seed: int, n: int = 1200, drift: float = 0.0003) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.02, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2015-01-01", periods=n))


def _walk_const(mu_ann: float, vol_ann: float, n: int) -> pd.Series:
    """Noise with exactly the given daily mean and std, so mu-hat and sigma-hat are known."""
    rng = np.random.default_rng(7)
    z = rng.standard_normal(n)
    z = (z - z.mean()) / z.std()
    r = mu_ann / 252 + z * vol_ann / np.sqrt(252)
    return pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range("2015-01-01", periods=n))


def _path(values) -> pd.Series:
    return pd.Series(
        np.asarray(values, float), index=pd.bdate_range("2015-01-01", periods=len(values))
    )


def _dff() -> pd.Series:
    # ends a few days before the last close, like the real series
    return pd.Series(2.0, index=pd.bdate_range("2015-01-01", periods=1190))


def _growth() -> pd.DataFrame:
    ends = pd.date_range("2015-03-31", periods=18, freq="QE")
    g = np.random.default_rng(5).normal(0.1, 0.05, len(ends))
    return pd.DataFrame({"end": ends, "growth": g, "available": ends + pd.Timedelta(days=40)})


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("cut", [300, 700, 800, 1000, 1199])
def test_every_rule_on_a_past_day_equals_the_rule_on_data_cut_at_that_day(seed, cut):
    s, dff, growth = _walk(seed), _dff(), _growth()
    day = s.index[cut]
    full = lr.rule_states(s, dff, exposure=1.5, carry=0.019, growth=growth)
    cut_ = lr.rule_states(
        ta.as_of(s, day), ta.as_of(dff, day), 1.5, 0.019, growth[growth["available"] <= day]
    )
    pd.testing.assert_series_equal(full.loc[day], cut_.iloc[-1], check_names=False)


def test_trend_is_na_until_sma200_then_close_above_it():
    s = _walk(1)
    st = lr.trend(s)
    assert st.iloc[:199].isna().all()
    assert bool(st.iloc[300]) is bool(s.iloc[300] > ta.sma(s, 200).iloc[300])


def test_momentum_matches_the_12_1_fact():
    s = _walk(2)
    for i in (252, 600, 1199):
        assert bool(lr.momentum(s).iloc[i]) is (ta.skip_month_return(s.iloc[: i + 1]) > 0)


def test_vol_hurdle_threshold_rises_with_exposure():
    # constant mu, chosen so (E+1)σ²/2 sits between the two exposures' hurdles
    s = _walk_const(mu_ann=0.30, vol_ann=0.35, n=1200)
    dff = pd.Series(0.0, index=s.index)
    lo = lr.vol_hurdle(s, dff, exposure=1.25, carry=0.019)
    hi = lr.vol_hurdle(s, dff, exposure=2.0, carry=0.019)
    assert lo.iloc[:756].isna().all()
    assert lo.iloc[-200:].astype(float).mean() >= hi.iloc[-200:].astype(float).mean()


def test_vol_hurdle_defined_on_last_bar_when_dff_lags():
    s = _walk(1)
    dff = pd.Series(4.0, index=s.index[:-3])
    assert lr.vol_hurdle(s, dff, 1.5, 0.019).iloc[-1] is not pd.NA


def test_dip_then_calm_enters_after_a_deep_fall_and_turn_and_exits_on_recovery():
    s = _path(
        [100] * 260
        + list(np.linspace(100, 50, 60))
        + list(np.linspace(50, 70, 60))
        + list(np.linspace(70, 95, 80))
    )
    st = lr.dip_then_calm(s)
    first_on = st[st.fillna(False)].index[0]
    assert s[first_on] / s.rolling(252, min_periods=252).max()[first_on] - 1 <= -0.40
    assert s[first_on] > ta.sma(s, 50)[first_on]
    assert not bool(st.iloc[-1])  # back within 10% of the high -> off


def test_revenue_acceleration_uses_only_filed_quarters():
    growth = pd.DataFrame(
        {
            "end": pd.to_datetime(["2015-03-01", "2015-06-01", "2015-09-01"]),
            "growth": [0.10, 0.20, 0.15],
            "available": pd.to_datetime(["2015-04-01", "2015-07-01", "2015-10-01"]),
        }
    )
    idx = pd.bdate_range("2015-03-02", "2015-11-30")
    st = lr.revenue_acceleration(idx, growth)
    assert st[:"2015-06-30"].isna().all()
    assert bool(st["2015-07-01"]) is True and bool(st["2015-10-01"]) is False


def test_revenue_acceleration_needs_the_immediately_preceding_quarter():
    growth = pd.DataFrame(
        {
            "end": pd.to_datetime(["2014-03-01", "2015-03-01"]),
            "growth": [0.10, 0.20],
            "available": pd.to_datetime(["2014-04-01", "2015-04-01"]),
        }
    )
    st = lr.revenue_acceleration(pd.bdate_range("2014-03-03", "2015-06-30"), growth)
    assert st.isna().all()


def test_r3_is_na_when_either_part_is_and_r6_na_without_growth():
    s = _walk(1)
    out = lr.rule_states(s, _dff(), 1.5, 0.019, growth=None)
    assert list(out.columns) == list(lr.RULES)
    assert out["R6"].isna().all()
    assert out["R3"].isna()[out["R1"].isna() | out["R2"].isna()].all()
    both = out["R1"].notna() & out["R2"].notna()
    assert (out["R3"][both] == (out["R1"][both] & out["R2"][both])).all()
