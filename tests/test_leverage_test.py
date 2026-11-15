"""Leverage test grid, comparators and verdict on synthetic pairs. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import leverage_rules as lr
import leverage_sim as ls
import leverage_test as lt

SCENARIOS = ["nominal/as-is", "observed/as-is", "nominal/stressed", "observed/stressed", "real"]


def _walk(seed: int, n: int, start: str, drift: float = 0.0008, sd: float = 0.02) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, sd, n)
    return pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range(start, periods=n), name="signal")


def _pair(
    n: int = 1500, leg_bars: int | None = None, growth: bool = False, seed: int = 1
) -> lt.Pair:
    sig = _walk(seed, n, "2015-01-01")
    r = sig.pct_change().dropna()
    if leg_bars is not None:
        r = r.iloc[-leg_bars:]
    dff = pd.Series(3.0, index=sig.index)
    legs = {s: ls.leg_returns(r, dff, 2, 0.0065, 0.0125) for s in SCENARIOS}
    g = None
    if growth:
        q = pd.date_range("2018-03-31", periods=10, freq="QE")
        g = pd.DataFrame(
            {"end": q, "available": q + pd.Timedelta(days=30), "growth": np.linspace(0.1, 0.5, 10)}
        )
    return lt.Pair("BASKET", sig, legs, 2.0, 0.02, g)


DFF = pd.Series(3.0, index=pd.bdate_range("2014-01-01", periods=2500))
PAIR = _pair()


def test_const_runs_at_the_rules_average_lev_weight(monkeypatch):
    seen = []
    real = ls.run_fixed
    monkeypatch.setattr(
        ls, "run_fixed", lambda legs, w, *a, **k: (seen.append(w), real(legs, w, *a, **k))[1]
    )
    t = lt.run_pair(PAIR, [0.5], 0.0, 1, lr.RuleParams(), DFF)
    row = t[(t.rule == "R1") & (t.schedule == "fri") & (t.scenario == "nominal/as-is")].iloc[0]
    assert 0 < row.avg_w_lev < 0.5 + 1e-9
    assert any(w == pytest.approx(row.avg_w_lev) for w in seen)
    assert 0.0 in seen and 0.5 in seen


def test_grid_shape_and_no_r6_rows_without_growth():
    t = lt.run_pair(PAIR, [0.25, 0.5], 0.0015, 1, lr.RuleParams(), DFF)
    assert len(t) == 5 * 5 * 2 * 6 and "R6" not in set(t.rule)
    assert list(t.columns) == lt.COLUMNS and (t.status == "ok").all()
    assert set(t.schedule) == {"mon", "tue", "wed", "thu", "fri", "daily"}


def test_all_rules_share_one_scoring_start_except_r6():
    t = lt.run_pair(_pair(growth=True), [0.5], 0.0, 1, lr.RuleParams(), DFF)
    starts = t[t.rule != "R6"].groupby("rule").start.first()
    assert starts.nunique() == 1 and t[t.rule == "R6"].start.iloc[0] >= starts.iloc[0]


def test_window_starts_when_both_legs_exist_not_when_the_signal_is_ready():
    pair = _pair(n=2000, leg_bars=600)
    first = pair.legs["real"].index[0]
    t = lt.run_pair(pair, [0.5], 0.0, 1, lr.RuleParams(), DFF)
    assert (t.start == first).all() and t[["cagr", "cagr_hold"]].notna().all().all()


def test_short_history_is_reported_not_raised():
    t = lt.run_pair(_pair(n=300), [0.5], 0.0, 1, lr.RuleParams(), DFF)
    assert (t.status == "insufficient history").all() and t.cagr.isna().all()


def test_cycle_table_returns_come_from_the_continuous_run():
    # rise, 50% fall, rise to a new high, 50% fall, rise to a new high: late completed cycles
    seg = [(800, 1.001), (150, 0.995), (250, 1.004), (150, 0.995), (200, 1.006)]
    r = np.concatenate([np.full(n, g - 1) for n, g in seg])
    r = r + np.random.default_rng(3).normal(0, 0.004, len(r))
    sig = pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range("2015-01-01", periods=len(r)))
    dff = pd.Series(3.0, index=sig.index)
    legs = {"nominal/as-is": ls.leg_returns(sig.pct_change().dropna(), dff, 2, 0.0065, 0.0125)}
    pair = lt.Pair("BASKET", sig, legs, 2.0, 0.02)
    c = lt.cycle_table(pair, "nominal/as-is", [0.5], 0.0, 1, lr.RuleParams(), DFF, drop=0.4)
    assert len(c) > 0 and set(c.schedule) <= set(lt.WEEKDAY_SCHEDULES)
    assert (c.cycle_end > c.cycle_start).all()
    states = lt._states(pair, 0.5, lr.RuleParams(), DFF)
    win = lt._window(legs["nominal/as-is"], states, lt.scoring_start(states))
    assert win is not None
    assert (c.cycle_start >= win[0]).all() and (c.cycle_end <= win[-1]).all()
    row = c[(c.rule == "R1") & (c.schedule == "fri")].iloc[0]
    wl = legs["nominal/as-is"].loc[win]
    run = ls.run_rule(wl, states["R1"].reindex(win), ls.check_days(win, 4), 0.5, 0.0, 1)
    i, j = win.get_loc(row.cycle_start), win.get_loc(row.cycle_end)
    assert row.ret_rule == pytest.approx(run["value"].iloc[j] / run["value"].iloc[i] - 1)
    core = (1 + wl["core"]).iloc[i + 1 : j + 1].prod() - 1
    assert row.ret_hold == pytest.approx(core)


def test_cycle_where_the_rule_sat_in_core_is_not_a_win(monkeypatch):
    seg = [(300, 1.001), (150, 0.995), (250, 1.004), (150, 0.995), (200, 1.006)]
    r = np.concatenate([np.full(n, g - 1) for n, g in seg])
    r = r + np.random.default_rng(4).normal(0, 0.004, len(r))
    sig = pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range("2015-01-01", periods=len(r)))
    dff = pd.Series(3.0, index=sig.index)
    legs = {"nominal/as-is": ls.leg_returns(sig.pct_change().dropna(), dff, 2, 0.0065, 0.0125)}
    pair = lt.Pair("BASKET", sig, legs, 2.0, 0.02)
    # ON for the first 250 bars (before the cycles), OFF afterwards, for every rule
    on = pd.Series(np.arange(len(sig)) < 250, index=sig.index).astype("boolean")
    states = pd.DataFrame({k: on for k in lr.RULES})
    monkeypatch.setattr(lr, "rule_states", lambda *a, **k: states)
    c = lt.cycle_table(pair, "nominal/as-is", [0.5], 0.0, 1, lr.RuleParams(), DFF, drop=0.4)
    late = c[c.cycle_start > sig.index[260]]
    assert len(late) > 0 and not late.win.any()


def test_summarize_scores_weekdays_only():
    t = lt.run_pair(PAIR, [0.5], 0.0, 1, lr.RuleParams(), DFF)
    s = lt.summarize(t)
    r = s[(s.rule == "R1") & (s.scenario == "nominal/as-is")].iloc[0]
    wk = t[(t.rule == "R1") & (t.scenario == "nominal/as-is") & (t.schedule != "daily")]
    assert r.d_hold_med == pytest.approx(wk.d_hold.median())
    assert r.d_hold_min == pytest.approx(wk.d_hold.min()) and r.status == "ok"


def _synthetic_results(broken: str, rule: str = "R1", holdouts: bool = True):
    def cell(pair, scen, d_med=0.05, d_min=0.02):
        return {
            "pair": pair, "scenario": scen, "rule": rule, "size": 0.5,
            "d_hold_med": d_med, "d_hold_min": d_min, "d_const_med": d_med,
            "d_const_min": d_min, "status": "ok",
        }  # fmt: skip

    rows = [cell("BASKET", s) for s in lt.BASKET_SCENARIOS]
    if broken == "basket_stressed_const":
        rows[3]["d_const_med"] = -0.01
    if broken == "one_offset":
        rows[0]["d_hold_min"] = -0.01
    if holdouts:
        bad_h1, bad_h23 = broken == "h1", broken == "h2_and_h3"
        rows.append(cell("H1", "observed/as-is", -0.05 if bad_h1 else 0.05))
        rows.append(cell("H2", "real", -0.05 if bad_h23 else 0.05))
        rows.append(cell("H3", "real", -0.05 if bad_h23 else 0.05))
    wins = 0 if broken == "cycles" else 1
    cyc = pd.DataFrame(
        [
            {"rule": rule, "size": 0.5, "schedule": s, "win": bool(w)}
            for s in lt.WEEKDAY_SCHEDULES
            for w in (wins, wins, wins)
        ]
    )
    return pd.DataFrame(rows), cyc


@pytest.mark.parametrize(
    "broken,expected",
    [
        ("none", ("PASS", "")),
        ("basket_stressed_const", ("FAIL", "1")),
        ("cycles", ("FAIL", "2")),
        ("h1", ("FAIL", "3")),
        ("h2_and_h3", ("FAIL", "3")),
        ("one_offset", ("FAIL", "4")),
    ],
)
def test_verdict_names_the_failed_criterion(broken, expected):
    summary, cyc = _synthetic_results(broken)
    v = lt.verdict(summary, cyc).loc[("R1", 0.5)]
    assert (v.status, v.failed) == expected


def test_r6_without_holdouts_is_unproven_when_basket_passes():
    summary, cyc = _synthetic_results("none", rule="R6", holdouts=False)
    assert lt.verdict(summary, cyc).loc[("R6", 0.5)].status == "UNPROVEN"


def test_missing_criterion_is_incomplete_and_fail_outranks_it():
    summary, cyc = _synthetic_results("none")
    v = lt.verdict(summary, cyc.iloc[0:0]).loc[("R1", 0.5)]
    assert (v.status, v.failed) == ("INCOMPLETE", "2")
    summary.loc[summary.scenario == "nominal/stressed", "d_hold_med"] = -1.0
    v = lt.verdict(summary, cyc.iloc[0:0]).loc[("R1", 0.5)]
    assert (v.status, v.failed) == ("FAIL", "1")
