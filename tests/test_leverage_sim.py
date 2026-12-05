"""Leverage sim: basket, legs, switch engine, metrics, cycles on synthetic data. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import leverage_sim as ls

IDX = pd.bdate_range("2020-01-01", periods=40)


def _noise(seed: int, n: int = 600, sd: float = 0.02) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0004, sd, n), index=pd.bdate_range("2018-01-01", periods=n))


def _zero(r: pd.Series) -> pd.Series:
    return pd.Series(0.0, index=r.index)


def _flat_dff(r: pd.Series, v: float) -> pd.Series:
    return pd.Series(v, index=r.index)


def _px(r: pd.Series) -> pd.Series:
    return 100 * (1 + r).cumprod()


def _path(values) -> pd.Series:
    return pd.Series(
        np.asarray(values, float), index=pd.bdate_range("2015-01-01", periods=len(values))
    )


def _legs() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    core = rng.normal(0.0005, 0.01, len(IDX))
    return pd.DataFrame({"core": core, "lev": 2 * core}, index=IDX)


LEGS = _legs()
FLAT_LEGS = pd.DataFrame({"core": 0.0, "lev": 0.0}, index=IDX)
ON_FROM_DAY_5 = pd.Series(np.arange(len(IDX)) >= 5, index=IDX)
ON_ONLY_LAST_DAY = pd.Series(np.arange(len(IDX)) == len(IDX) - 1, index=IDX)


def test_lev_leg_with_no_costs_compounds_L_times_daily():
    r = pd.Series([0.01, -0.02, 0.03], index=pd.bdate_range("2020-01-01", periods=3))
    legs = ls.leg_returns(r, pd.Series(0.0, index=r.index), 2, 0.0, 0.0)
    assert (1 + legs["lev"]).prod() == pytest.approx(np.prod(1 + 2 * r))


def test_lev_leg_pays_core_fee_L_times_plus_financing_and_its_fee():
    r = pd.Series(0.0, index=pd.bdate_range("2020-01-01", periods=252))
    legs = ls.leg_returns(r, pd.Series(4.0, index=r.index), 2, 0.0065, 0.0125, extra=0.17)
    assert legs["lev"].iloc[0] * 252 == pytest.approx(-(2 * 0.0065 + 0.04 + 0.0125 + 0.17))


def test_stress_keeps_the_mean_and_scales_the_std():
    r = _noise(1)
    legs = ls.leg_returns(r, _zero(r), 1, 0, 0, k=1.14)
    assert legs["core"].mean() == pytest.approx(r.mean())
    assert legs["core"].std() == pytest.approx(1.14 * r.std())


def test_stress_applies_before_fees_and_reaches_the_lev_leg():
    r = _noise(2)
    legs = ls.leg_returns(r, _zero(r), 2, 0.0065, 0.0, k=1.5)
    stressed = r.mean() + 1.5 * (r - r.mean())
    assert np.allclose(legs["core"], stressed - 0.0065 / 252)
    assert np.allclose(legs["lev"], 2 * (stressed - 0.0065 / 252))


def test_nan_dff_is_dropped_then_forward_filled():
    r = pd.Series(0.0, index=IDX[:6])
    dff = pd.Series([4.0, np.nan, 2.0], index=[IDX[0], IDX[1], IDX[3]])
    legs = ls.leg_returns(r, dff, 2, 0.0, 0.0)
    assert not legs.isna().any().any()
    assert legs["lev"].iloc[1] == pytest.approx(-0.04 / 252)  # 4% carried over the NaN
    assert legs["lev"].iloc[4] == pytest.approx(-0.02 / 252)


def _basket_inputs():
    idx = pd.bdate_range("2020-01-01", periods=10)
    mu = pd.Series(np.linspace(50, 59, 10), index=idx)
    ss = pd.Series(np.linspace(60000, 63000, 10), index=idx)
    hy = pd.Series(np.linspace(100000, 104000, 10), index=idx).drop(idx[4])
    fx = pd.Series(1000.0, index=idx)
    return idx, mu, hy, ss, fx


def test_basket_forward_fills_a_holiday_instead_of_dropping_it():
    idx, mu, hy, ss, fx = _basket_inputs()
    holiday = idx[4]
    b = ls.memory_basket(
        {"MU": mu, "000660.KS": hy, "005930.KS": ss},
        fx,
        ("000660.KS", "005930.KS"),
        idx[0].strftime("%Y-%m-%d"),
    )
    assert b.isna().sum() == 0 and holiday in b.index
    assert b.iloc[0] == 1.0
    r = b.pct_change()
    assert r[holiday] == pytest.approx(
        (mu.pct_change()[holiday] + 0.0 + (ss / 1000).pct_change()[holiday]) / 3
    )


def test_basket_starts_at_one_on_the_first_date_every_member_has_a_price():
    idx, mu, hy, ss, fx = _basket_inputs()
    b = ls.memory_basket(
        {"MU": mu, "H": hy.iloc[3:], "S": ss}, fx, ("H", "S"), idx[0].strftime("%Y-%m-%d")
    )
    assert b.index[0] == hy.index[3] and b.iloc[0] == 1.0


def test_basket_converts_krw_members_with_fx():
    idx, mu, hy, ss, _ = _basket_inputs()
    fx = pd.Series(np.linspace(1000, 1100, 10), index=idx)
    b = ls.memory_basket({"S": ss}, fx, ("S",), idx[0].strftime("%Y-%m-%d"))
    assert b.iloc[-1] == pytest.approx((ss / fx).iloc[-1] / (ss / fx).iloc[0])


def test_basket_rejects_a_non_positive_member_price_inside_the_range():
    # yfinance's adjusted 000660.KS closes are negative before 2002-12-27.
    idx, mu, hy, ss, fx = _basket_inputs()
    bad = hy.copy()
    bad.iloc[5] = -3718.0
    with pytest.raises(ValueError, match="000660.KS"):
        ls.memory_basket(
            {"MU": mu, "000660.KS": bad, "005930.KS": ss},
            fx,
            ("000660.KS", "005930.KS"),
            idx[0].strftime("%Y-%m-%d"),
        )


def test_basket_rejects_a_non_positive_fx_rate_inside_the_range():
    idx, mu, hy, ss, fx = _basket_inputs()
    bad_fx = fx.copy()
    bad_fx.iloc[6] = 0.0
    with pytest.raises(ValueError, match="fx"):
        ls.memory_basket({"MU": mu, "S": ss}, bad_fx, ("S",), idx[0].strftime("%Y-%m-%d"))


def test_basket_ignores_non_positive_prices_before_start():
    idx, mu, hy, ss, fx = _basket_inputs()
    early_bad = hy.copy()
    early_bad.iloc[:2] = -4000.0
    b = ls.memory_basket(
        {"MU": mu, "000660.KS": early_bad, "005930.KS": ss},
        fx,
        ("000660.KS", "005930.KS"),
        idx[3].strftime("%Y-%m-%d"),
    )
    assert b.index[0] == idx[3] and (b > 0).all()


def test_rule_run_trades_one_bar_after_the_check_and_floats_while_on():
    run = ls.run_rule(LEGS, on=ON_FROM_DAY_5, checks=LEGS.index, size=0.5, cost_side=0.0)
    assert run["w_lev"].iloc[5] == 0 and run["w_lev"].iloc[6] == 0.5  # decided day 5, filled day 6
    assert run["w_lev"].iloc[7] != 0.5  # drifts, no rebalance
    assert run["traded"].iloc[6] and run["traded"].sum() == 1


def test_rule_run_exits_when_the_signal_turns_off_and_na_counts_as_false():
    on = pd.Series([True] * 5 + [pd.NA] * 35, index=IDX, dtype="boolean")
    run = ls.run_rule(LEGS, on=on, checks=LEGS.index, size=0.5, cost_side=0.0)
    assert run["w_lev"].iloc[1] == 0.5 and run["w_lev"].iloc[5] != 0  # on through day 4, floats
    assert run["w_lev"].iloc[6] == 0.0  # first NA on day 5, exit filled day 6
    assert run["w_lev"].iloc[-1] == 0.0


def test_a_switch_costs_two_sides_of_the_moved_fraction():
    run = ls.run_rule(FLAT_LEGS, ON_FROM_DAY_5, FLAT_LEGS.index, size=0.5, cost_side=0.0015)
    assert run["value"].iloc[6] == pytest.approx(1 - 2 * 0.0015 * 0.5)


def test_value_is_one_before_the_first_return_and_the_first_row_counts():
    legs = pd.DataFrame({"core": [0.10, 0.0], "lev": [0.0, 0.0]}, index=IDX[:2])
    run = ls.run_fixed(legs, 0.0, legs.index[:0], cost_side=0.0)
    assert run["value"].iloc[0] == pytest.approx(1.10)


def test_fixed_run_rebalances_to_weight_on_check_days():
    run = ls.run_fixed(LEGS, 0.3, ls.check_days(LEGS.index, 4), cost_side=0.0)
    after = [LEGS.index[LEGS.index.get_loc(d) + 1] for d in ls.check_days(LEGS.index, 4)[:-1]]
    assert np.allclose(run["w_lev"].loc[after], 0.3)


def test_lev_leg_wipeout_floors_at_zero_never_negative():
    legs = pd.DataFrame(
        {"core": [0, 0, -0.40, 0.01], "lev": [0, 0, -1.20, 0.03]},
        index=pd.bdate_range("2020-01-01", periods=4),
    )
    run = ls.run_fixed(legs, 0.5, legs.index[:1], cost_side=0.0)
    assert run["w_lev"].iloc[1] == 0.5 and run["w_lev"].iloc[2] == 0
    assert (run["value"] >= 0).all() and run["value"].iloc[2] == pytest.approx(0.5 * 0.60)


def test_check_on_last_bar_drops_the_pending_trade():
    run = ls.run_rule(LEGS, on=ON_ONLY_LAST_DAY, checks=LEGS.index, size=0.5)
    assert run["w_lev"].iloc[-1] == 0


def test_check_days_take_the_last_trading_day_up_to_the_weekday():
    idx = pd.bdate_range("2024-01-01", "2024-01-14").drop(pd.Timestamp("2024-01-05"))
    assert list(ls.check_days(idx, 4)) == [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-12")]


def test_check_days_none_is_every_day_and_early_weekday_can_skip_a_week():
    idx = pd.bdate_range("2024-01-01", "2024-01-12")
    assert list(ls.check_days(idx, None)) == list(idx)
    only_late = idx.drop([pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-09")])
    assert list(ls.check_days(only_late, 1)) == [pd.Timestamp("2024-01-02")]


def test_cycles_run_peak_to_peak_after_40pct_falls():
    lvl = _path([100, 50, 120, 60, 130, 120])
    assert ls.cycles(lvl) == [(lvl.index[0], lvl.index[2]), (lvl.index[2], None)]


def test_cycles_without_a_40pct_fall_is_empty():
    assert ls.cycles(_path([100, 110, 120])) == []


def test_cycles_start_at_the_first_peak_not_at_the_series_start():
    lvl = _path([50, 100, 50, 120, 60, 130])
    assert ls.cycles(lvl) == [(lvl.index[1], lvl.index[3]), (lvl.index[3], None)]


def test_observed_cost_recovers_a_known_drag():
    dram = _noise(3)
    ram = (1 + 2 * dram) * np.exp(-0.20 / 252) - 1
    out = ls.observed_cost(_px(ram), _px(dram), _flat_dff(dram, 0.0), fee_lev=0.0)
    assert out["total"] == pytest.approx(-0.20, abs=0.01)
    assert out["excess"] == pytest.approx(0.20, abs=0.01)
    assert out["weeks"] > 100 and out["se"] > 0


def test_observed_cost_excess_subtracts_fee_and_financing():
    dram = _noise(4)
    ram = (1 + 2 * dram) * np.exp(-0.223 / 252) - 1
    out = ls.observed_cost(_px(ram), _px(dram), _flat_dff(dram, 3.73), fee_lev=0.0125)
    assert out["excess"] == pytest.approx(-out["total"] - (0.0125 + 0.0373))


def test_stress_k_floors_at_one_and_needs_enough_days():
    a, b = _noise(6, sd=0.03), _noise(7, sd=0.01)
    assert ls.stress_k(a, b) == pytest.approx(a.std() / b.std(), rel=1e-6)
    assert ls.stress_k(b, a) == 1.0
    assert ls.stress_k(a.iloc[:59], b.iloc[:59]) is None


def test_real_legs_are_daily_pct_changes_on_common_dates():
    core = pd.Series([100, 110, 121, 133.1], index=IDX[:4])
    lev = pd.Series([50, 60, 72], index=IDX[1:4])
    legs = ls.real_legs(core, lev)
    assert list(legs.index) == list(IDX[2:4])
    assert legs["core"].iloc[0] == pytest.approx(0.10) and legs["lev"].iloc[0] == pytest.approx(0.2)


def test_anomalies_lists_big_days_without_dropping_them():
    r = pd.Series([0.01, -0.30, 0.26, 0.25], index=IDX[:4])
    assert list(ls.anomalies(r).index) == [IDX[1], IDX[2]]


def test_metrics_on_a_known_value_path():
    # calendar days 2020-01-01..2021-12-31: 731 rows, 730 days, so years = 730 / 365.25
    idx = pd.date_range("2020-01-01", "2021-12-31", freq="D")
    v = np.full(len(idx), 1.0)
    v[100:200] = 2.0
    v[600:] = 4.0
    n_on = 365
    run = pd.DataFrame(
        {
            "value": v,
            "w_lev": [0.5] * n_on + [0.0] * (len(idx) - n_on),
            "traded": [False] * (len(idx) - 2) + [True] * 2,
        },
        index=idx,
    )
    m = ls.metrics(run)
    years = 730 / 365.25
    assert m["cagr"] == pytest.approx(4.0 ** (1 / years) - 1)
    assert m["max_dd"] == pytest.approx(-0.5)
    assert m["worst_12m"] == pytest.approx(-0.5)  # day 465..564 (1.0) vs a year earlier (2.0)
    assert m["time_on"] == pytest.approx(n_on / len(idx))
    assert m["avg_w_lev"] == pytest.approx(0.5 * n_on / len(idx))
    assert m["switches_py"] == pytest.approx(2 / years)


def test_cagr_is_on_calendar_time_not_252_rows_a_year():
    idx = pd.bdate_range("2010-01-01", "2019-12-31")  # weekdays: about 261 rows a year
    v = 2.0 ** (np.arange(1, len(idx) + 1) / len(idx))
    run = pd.DataFrame({"value": v, "w_lev": 0.0, "traded": False}, index=idx)
    m = ls.metrics(run)
    days = (idx[-1] - idx[0]).days
    assert m["cagr"] == pytest.approx(2.0 ** (365.25 / days) - 1)
    assert m["cagr"] - (2.0 ** (252 / len(idx)) - 1) > 0.002  # the rows / 252 reading is lower


def test_worst_12m_looks_back_365_calendar_days_not_252_rows():
    idx = pd.bdate_range("2020-01-01", periods=600)  # 2020 has 262 weekdays
    v = np.full(len(idx), 1.0)
    v[:10], v[255:] = 2.0, 2.0
    run = pd.DataFrame({"value": v, "w_lev": 0.0, "traded": False}, index=idx)
    assert float(np.min(v[252:] / v[:-252] - 1)) == pytest.approx(-0.5)  # the row-count reading
    assert ls.metrics(run)["worst_12m"] == pytest.approx(0.0)


def test_metrics_short_run_has_no_worst_12m():
    idx = pd.bdate_range("2020-01-01", periods=200)
    run = pd.DataFrame({"value": 1.0, "w_lev": 0.0, "traded": False}, index=idx)
    assert np.isnan(ls.metrics(run)["worst_12m"])


def test_lev_leg_charges_annual_costs_at_the_series_rows_per_year():
    r = pd.Series(0.0, index=pd.bdate_range("2020-01-01", periods=261))
    legs = ls.leg_returns(
        r, pd.Series(4.0, index=r.index), 2, 0.0065, 0.0125, extra=0.17, periods_per_year=261
    )
    assert legs["lev"].iloc[0] * 261 == pytest.approx(-(2 * 0.0065 + 0.04 + 0.0125 + 0.17))
    assert legs["core"].iloc[0] * 261 == pytest.approx(-0.0065)


def test_rows_per_year_measures_weekday_and_trading_day_series():
    weekdays = pd.bdate_range("2010-01-01", "2019-12-31")
    assert ls.rows_per_year(weekdays) == pytest.approx(261, abs=0.5)
    assert ls.rows_per_year(weekdays[:1]) == 252


def test_engine_is_fast_enough_for_the_grid():
    rng = np.random.default_rng(0)
    core = rng.normal(0.0003, 0.01, 6000)
    legs = pd.DataFrame(
        {"core": core, "lev": 2 * core}, index=pd.bdate_range("2000-01-03", periods=6000)
    )
    on = pd.Series(rng.random(6000) > 0.5, index=legs.index)
    run = ls.run_rule(legs, on, legs.index, 0.5)
    assert len(run) == 6000 and run["traded"].sum() > 100
