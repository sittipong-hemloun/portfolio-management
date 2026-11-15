"""Rule replay on synthetic closes: the trend gate replayed against holding. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import analytics as ta
import review as rv
import rule_replay as rr


def _walk(seed: int, n: int = 900, drift: float = 0.0003) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.02, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2019-01-01", periods=n))


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("cut", [260, 400, 555, 720, 899])
def test_gate_on_a_past_day_is_what_review_would_have_said_that_day(seed, cut):
    """Same rule as `make review`, and no later bar leaks into a past verdict."""
    close = _walk(seed)
    day = close.index[cut]
    rules = rv.Rules()
    expected = rv.trend_gate(ta.as_of(close, day), rules)["status"] == "pass"
    passes = rr.gate_passes(close, fresh_death_cross_days=rules.fresh_death_cross_days)
    assert bool(passes.loc[day]) is expected


def test_gate_is_undefined_until_the_sma200_exists():
    passes = rr.gate_passes(_walk(1))
    assert passes.iloc[:199].isna().all() and passes.iloc[199:].notna().all()


def test_a_fresh_death_cross_fails_the_gate_even_above_the_sma200():
    # a long rise, then a slide until SMA50 crosses under SMA200, then a 3-bar spike back above
    base = pd.Series(np.r_[np.linspace(100, 200, 300), np.linspace(200, 120, 200)])
    quick, slow = ta.sma(base, 50), ta.sma(base, 200)
    k = int(np.argmax((quick < slow).to_numpy()))  # the bar of the death cross
    vals = np.r_[base.to_numpy()[: k + 2], [slow.iloc[k] * 1.1] * 3]
    close = pd.Series(vals, index=pd.bdate_range("2020-01-01", periods=len(vals)))
    rules = rv.Rules()
    last = rv.trend_gate(close, rules)
    assert last["close_vs_sma200"] > 0 and last["fail"] == ["fresh_death_cross"]  # the case exists
    assert bool(rr.gate_passes(close, rules.fresh_death_cross_days).iloc[-1]) is False
    # once the cross is older than the rule's window, the same price passes
    assert bool(rr.gate_passes(close, fresh_death_cross_days=1).iloc[-1]) is True


def test_position_takes_effect_only_after_the_decision_close_plus_the_delay():
    decided = pd.Series([1.0, 1.0, 0.0, 0.0, 1.0], index=pd.bdate_range("2026-01-05", periods=5))
    now = rr.effective_position(decided, delay=0)
    late = rr.effective_position(decided, delay=1)
    assert now.tolist()[1:] == [1.0, 1.0, 0.0, 0.0] and np.isnan(now.iloc[0])
    assert late.tolist()[2:] == [1.0, 1.0, 0.0] and late.iloc[:2].isna().all()


def test_weekly_schedule_decides_on_the_last_bar_of_each_week_only():
    idx = pd.bdate_range("2026-01-05", periods=10)  # Mon..Fri, Mon..Fri
    passes = pd.Series([1, 0, 0, 0, 1, 1, 0, 1, 1, 0], index=idx, dtype=float)
    weekly = rr.decisions(passes, schedule="weekly")
    assert weekly.iloc[:4].isna().all()  # no decision before the first Friday
    assert weekly.iloc[4:9].tolist() == [1.0] * 5  # Friday's verdict holds all next week
    assert weekly.iloc[9] == 0.0
    assert rr.decisions(passes, schedule="daily").tolist() == passes.tolist()


def test_unknown_schedule_is_rejected():
    with pytest.raises(ValueError):
        rr.decisions(pd.Series([1.0]), schedule="monthly")


def _trend_then_crash() -> pd.Series:
    """Rises for 500 bars, then loses 60% over 150 bars."""
    vals = np.r_[100 * 1.001 ** np.arange(500), 100 * 1.001**499 * np.linspace(1, 0.4, 151)[1:]]
    return pd.Series(vals, index=pd.bdate_range("2018-01-01", periods=len(vals)))


def test_replay_steps_aside_in_a_long_decline_and_says_what_that_cost_and_saved():
    close = _trend_then_crash()
    res = rr.replay(close, rr.gate_passes(close), delay=1)
    assert res["hold_max_dd"] == pytest.approx(-0.6, abs=0.01)
    assert res["rule_max_dd"] > -0.25  # out well before the bottom, after giving back some
    assert res["dd_diff"] == pytest.approx(res["rule_max_dd"] - res["hold_max_dd"])
    assert res["rule_cagr"] > res["hold_cagr"] and 0 < res["time_in_market"] < 1
    assert res["switches"] == 1


def test_replay_of_a_fund_that_never_fails_the_gate_equals_holding_it():
    close = pd.Series(
        100 * 1.001 ** np.arange(600), index=pd.bdate_range("2018-01-01", periods=600)
    )
    res = rr.replay(close, rr.gate_passes(close), delay=1)
    assert res["cagr_diff"] == pytest.approx(0.0, abs=1e-12)
    assert res["time_in_market"] == 1.0 and res["switches"] == 0


def test_the_rule_cannot_dodge_the_day_that_broke_the_trend():
    """The verdict uses that day's close, so that day's loss is already taken."""
    vals = np.r_[100 * 1.001 ** np.arange(400), [60.0] * 50]  # one-day collapse through the SMA200
    close = pd.Series(vals, index=pd.bdate_range("2018-01-01", periods=len(vals)))
    res = rr.replay(close, rr.gate_passes(close), delay=0)
    assert res["rule_max_dd"] == pytest.approx(res["hold_max_dd"], abs=1e-9)


def test_costs_are_charged_on_every_switch():
    close = _trend_then_crash()
    free = rr.replay(close, rr.gate_passes(close), delay=1, cost_bps=0)
    paid = rr.replay(close, rr.gate_passes(close), delay=1, cost_bps=100)
    years = free["years"]
    # one switch at 1%: the ending value is 1% lower
    assert (1 + paid["rule_cagr"]) ** years == pytest.approx(
        0.99 * (1 + free["rule_cagr"]) ** years
    )


def test_a_history_too_short_for_the_gate_is_reported_not_guessed():
    short = _walk(1, n=150)
    assert rr.replay(short, rr.gate_passes(short)) == {"error": "fewer_than_200_bars"}


def test_table_has_a_row_per_fund_and_the_summary_counts_where_the_rule_helped():
    closes = {"CRASH": _trend_then_crash(), "CALM": _walk(5), "SHORT": _walk(1, n=150)}
    table = rr.rule_replay(closes)
    assert list(table.index) == ["CRASH", "CALM", "SHORT"]
    assert table.loc["SHORT", "error"] == "fewer_than_200_bars"
    s = rr.summary(table)
    assert s["n_funds"] == 2  # the short one is left out
    assert 0 <= s["share_cagr_higher"] <= 1 and 0 <= s["share_dd_shallower"] <= 1
    assert s["median_dd_diff"] == pytest.approx(table["dd_diff"].median())


def test_report_names_the_rule_the_schedule_and_what_was_left_out():
    table = rr.rule_replay({"CRASH": _trend_then_crash(), "CALM": _walk(5)}, schedule="weekly")
    md = rr.rule_replay_md(table, schedule="weekly", delay=1, cost_bps=5, fresh_death_cross_days=10)
    assert "SMA200" in md and "weekly" in md and "business gate" in md.lower()
    assert "survivorship" in md.lower() and "| CRASH |" in md


# ------------------------------------------------------------------ idle cash that earns a rate
def _days_out(close: pd.Series, passes: pd.Series, delay: int = 1) -> int:
    position = rr.effective_position(rr.decisions(passes.reindex(close.index), "daily"), delay)
    return int((position.dropna() == 0).sum())


def test_idle_cash_earns_the_rate_only_on_days_out_of_the_market():
    close = _trend_then_crash()
    passes = rr.gate_passes(close)
    plain = rr.replay(close, passes, delay=1)
    paid = rr.replay(close, passes, delay=1, cash_rate=pd.Series(0.0504, index=close.index))
    assert paid["rule_cagr"] == plain["rule_cagr"]  # the 0% figures stay as they were
    years, out = paid["years"], _days_out(close, passes)
    assert out > 50
    assert (1 + paid["rule_cagr_cash"]) ** years == pytest.approx(
        (1 + plain["rule_cagr"]) ** years * (1 + 0.0504 / ta.TRADING_DAYS) ** out
    )
    assert paid["cagr_diff_cash"] == pytest.approx(paid["rule_cagr_cash"] - paid["hold_cagr"])


def test_the_rate_earned_into_a_day_is_the_one_known_the_day_before():
    close = _trend_then_crash()
    passes = rr.gate_passes(close)
    rate = pd.Series(0.0, index=close.index)
    rate.iloc[-1] = 5.0  # an absurd rate that appears on the last day only
    paid = rr.replay(close, passes, cash_rate=rate)
    assert paid["rule_cagr_cash"] == pytest.approx(rr.replay(close, passes)["rule_cagr"])


def test_a_sparse_rate_is_carried_forward_and_no_rate_leaves_the_cash_columns_empty():
    close = _trend_then_crash()
    passes = rr.gate_passes(close)
    daily = rr.replay(close, passes, cash_rate=pd.Series(0.0504, index=close.index))
    sparse = rr.replay(close, passes, cash_rate=pd.Series(0.0504, index=close.index[::21]))
    assert sparse["rule_cagr_cash"] == pytest.approx(daily["rule_cagr_cash"])
    none = rr.replay(close, passes)
    assert np.isnan(none["rule_cagr_cash"]) and np.isnan(none["cagr_diff_cash"])


def test_table_summary_and_report_carry_the_cash_figures_when_a_rate_is_given():
    closes = {"CRASH": _trend_then_crash(), "CALM": _walk(5)}
    rate = pd.Series(0.04, index=pd.bdate_range("2017-01-01", "2023-01-01"))
    table = rr.rule_replay(closes, cash_rate=rate)
    assert (table["cagr_diff_cash"] >= table["cagr_diff"]).all()
    s = rr.summary(table)
    assert s["median_cagr_diff_cash"] == pytest.approx(table["cagr_diff_cash"].median())
    assert 0 <= s["share_cagr_higher_cash"] <= 1
    md = rr.rule_replay_md(table, "weekly", 1, 5, 10, cash_label="the fed funds rate (DFF)")
    assert "the fed funds rate (DFF)" in md and "cagr_diff_cash" in md

    bare = rr.rule_replay(closes)
    assert "median_cagr_diff_cash" not in rr.summary(bare)
    assert "cagr_diff_cash" not in rr.rule_replay_md(bare, "weekly", 1, 5, 10)
