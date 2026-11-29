"""Signal test on synthetic closes: point-in-time signals, rank IC, tercile spread. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import analytics as ta
import signal_test as st


def _walk(seed: int, n: int = 700, start: str = "2018-01-01") -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, 0.015, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range(start, periods=n))


# what the evidence pack reports for the same column, from data up to the last bar
_PACK = {
    "ret_1m": lambda c, b: ta.period_returns(c)["ret_1m"],
    "ret_3m": lambda c, b: ta.period_returns(c)["ret_3m"],
    "ret_6m": lambda c, b: ta.period_returns(c)["ret_6m"],
    "ret_12m": lambda c, b: ta.period_returns(c)["ret_12m"],
    "ret_12_1": lambda c, b: ta.skip_month_return(c),
    "ret_12_1_over_vol": lambda c, b: ta.skip_month_return_over_vol(c),
    "fip_id_12_1": lambda c, b: ta.information_discreteness(c),
    "close_over_sma50": lambda c, b: ta.moving_average_frame(c)["close_over_sma50"].iloc[-1],
    "close_over_sma200": lambda c, b: ta.moving_average_frame(c)["close_over_sma200"].iloc[-1],
    "dist_from_252d_high": lambda c, b: ta.dist_from_high(c),
    "rsi14": lambda c, b: ta.rsi(c).iloc[-1],
    "ann_vol_1y": lambda c, b: ta.ann_vol(c.tail(252)),
    "rrg_ratio": lambda c, b: ta.rrg_coordinates(c, b)["rs_ratio"],
    "rrg_momentum": lambda c, b: ta.rrg_coordinates(c, b)["rs_momentum"],
}


def test_every_signal_has_a_pack_definition_to_be_checked_against():
    assert set(st.SIGNALS) == set(_PACK)


@pytest.mark.parametrize("name", sorted(_PACK))
@pytest.mark.parametrize("cut", [400, 555, 699])
def test_signal_on_a_past_day_equals_the_pack_fact_computed_as_of_that_day(name, cut):
    """Same definition as the pack, and no bar after the day leaks into it."""
    close, bench = _walk(1), _walk(2)
    day = close.index[cut]
    sig = st.fund_signals(close, bench)
    expected = _PACK[name](ta.as_of(close, day), ta.as_of(bench, day))
    tol = 1e-3 if name.startswith("rrg") else 1e-9  # the pack rounds rrg to 3 dp
    assert sig.loc[day, name] == pytest.approx(expected, abs=tol)


def test_signals_without_a_benchmark_leave_the_rrg_columns_empty():
    sig = st.fund_signals(_walk(1))
    assert sig["rrg_ratio"].isna().all() and sig["ret_3m"].notna().any()


def test_observation_dates_are_exactly_one_horizon_apart_and_leave_a_full_window():
    idx = pd.bdate_range("2020-01-01", periods=100)
    dates = st.observation_dates(idx, bars=21)
    assert list(dates) == [idx[0], idx[21], idx[42], idx[63]]  # idx[84] has no 21 bars after it


def _ranked_market(n_funds: int = 12, n: int = 260) -> pd.DataFrame:
    """Funds whose drift is fixed and ordered: F00 slowest ... F11 fastest, no noise."""
    idx = pd.bdate_range("2020-01-01", periods=n)
    drift = np.linspace(-0.001, 0.001, n_funds)
    return pd.DataFrame(
        {f"F{i:02d}": 100 * np.exp(drift[i] * np.arange(n)) for i in range(n_funds)}, index=idx
    )


def test_a_signal_that_orders_forward_returns_perfectly_scores_ic_one():
    closes = _ranked_market()
    signal = closes.pct_change(21)  # past return: same order as the drift, so as the future
    res = st.ic_series(signal, closes, bars=21, min_funds=5)
    assert len(res) == 11  # observations at bars 21, 42 ... 231 (bar 0 has no signal yet)
    assert res["ic"].min() == pytest.approx(1.0)
    assert (res["spread"] > 0).all() and (res["n_funds"] == 12).all()


def test_an_inverted_signal_scores_ic_minus_one():
    closes = _ranked_market()
    res = st.ic_series(-closes.pct_change(21), closes, bars=21, min_funds=5)
    assert res["ic"].max() == pytest.approx(-1.0)
    assert (res["spread"] < 0).all()


def test_a_cross_section_below_min_funds_is_not_scored():
    closes = _ranked_market(n_funds=4)
    assert st.ic_series(closes.pct_change(21), closes, bars=21, min_funds=5).empty


def test_forward_return_never_uses_the_observation_day_as_its_end():
    """A jump that happens ON the observation day belongs to the past, not the forward window."""
    closes = _ranked_market()
    bumped = closes.copy()
    day = closes.index[42]
    bumped.loc[day:, "F00"] *= 1.5  # slowest fund jumps on the observation day itself
    a = st.ic_series(closes.pct_change(21), closes, bars=21, min_funds=5).set_index("date")
    b = st.ic_series(closes.pct_change(21), bumped, bars=21, min_funds=5).set_index("date")
    assert b.loc[day, "spread"] == pytest.approx(a.loc[day, "spread"])


def test_summary_reports_mean_t_stat_and_both_halves():
    per = pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-01", periods=4),
            "ic": [0.2, 0.4, -0.1, 0.3],
            "spread": [0.01, 0.03, -0.01, 0.01],
            "n_funds": [20, 20, 22, 22],
        }
    )
    row = st.summarise(per)
    assert row["n_periods"] == 4 and row["avg_funds"] == pytest.approx(21.0)
    assert row["mean_ic"] == pytest.approx(0.2)
    assert row["t_ic"] == pytest.approx(0.2 / (np.std([0.2, 0.4, -0.1, 0.3], ddof=1) / 2))
    assert row["ic_pos_share"] == pytest.approx(0.75)
    assert row["ic_first_half"] == pytest.approx(0.3) and row["ic_second_half"] == pytest.approx(
        0.1
    )
    assert row["mean_spread"] == pytest.approx(0.01)


def test_summary_of_nothing_is_a_zero_count():
    assert st.summarise(pd.DataFrame(columns=["date", "ic", "spread", "n_funds"])) == {
        "n_periods": 0
    }


def test_signal_test_end_to_end_one_row_per_signal_and_horizon():
    closes = {f"F{i:02d}": _walk(i, n=900) for i in range(8)}
    res = st.signal_test(closes, horizons={"1m": 21, "3m": 63}, min_funds=5)
    table = res["summary"]
    assert set(table["horizon"]) == {"1m", "3m"}
    assert set(table["signal"]) == set(st.SIGNALS) - {"rrg_ratio", "rrg_momentum"}  # no benchmarks
    one = table[(table["signal"] == "ret_3m") & (table["horizon"] == "3m")].iloc[0]
    assert one["n_periods"] > 5 and -1 <= one["mean_ic"] <= 1
    assert {"signal", "horizon", "date", "ic"} <= set(res["periods"].columns)


def test_extra_signals_are_scored_beside_the_built_in_ones():
    closes = {f"F{i:02d}": _walk(i, n=600) for i in range(8)}

    def composite(frames):
        return (
            frames["ret_3m"].rank(axis=1, pct=True) + frames["ret_6m"].rank(axis=1, pct=True)
        ) / 2

    res = st.signal_test(closes, horizons={"1m": 21}, min_funds=5, extra={"combo": composite})
    assert "combo" in set(res["summary"]["signal"])


def test_report_states_the_sample_and_the_caveats():
    closes = {f"F{i:02d}": _walk(i, n=600) for i in range(8)}
    res = st.signal_test(closes, horizons={"1m": 21}, min_funds=5)
    md = st.signal_test_md(res, period="max")
    assert "survivorship" in md.lower() and "n_periods" in md
    assert "ret_12_1_over_vol" in md and "not tested" in md.lower()


def test_default_horizons_include_one_year_hold():
    # The owner asks about one-year holds: the default run must score 12m too.
    assert st.DEFAULT_HORIZONS["12m"] == 252
