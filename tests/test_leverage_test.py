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
    v = lt.verdict(summary, cyc).loc[("R6", 0.5)]
    assert (v.status, v.failed) == ("UNPROVEN", "3 (no holdout)")


def test_missing_criterion_is_incomplete_and_fail_outranks_it():
    summary, cyc = _synthetic_results("none")
    v = lt.verdict(summary, cyc.iloc[0:0]).loc[("R1", 0.5)]
    assert (v.status, v.failed) == ("INCOMPLETE", "2")
    summary.loc[summary.scenario == "nominal/stressed", "d_hold_med"] = -1.0
    v = lt.verdict(summary, cyc.iloc[0:0]).loc[("R1", 0.5)]
    assert (v.status, v.failed) == ("FAIL", "1")


# ---- report, today line, run.yaml ----

from etf_universe import RUN_CONFIG  # noqa: E402

_RULES = list(lr.RULES)
_SIZES = [0.25, 0.5, 1.0]
SIG = _walk(7, 1500, "2015-01-01")
META = {
    "data_date": "2026-11-13",
    "frozen_cost": 0.17,
    "measured": {
        "total": -0.19,
        "excess": 0.13,
        "se": 0.04,
        "weeks": 20,
        "start": "2026-06-24",
        "end": "2026-11-13",
    },
    "k": 1.4,
    "skipped": ["R6: skipped, no SEC data (contact missing or no answer)"],
}
TODAY = pd.DataFrame(
    {"state": ["ON", "OFF"], "inputs": ["+3.0% over SMA200", "-"]}, index=["R1", "R2@0.5"]
)
VERDICT = pd.DataFrame(
    [{"rule": r, "size": s, "status": "FAIL", "failed": "1"} for r in _RULES for s in _SIZES]
).set_index(["rule", "size"])
SUMMARY = pd.DataFrame(
    [
        {"pair": "BASKET", "scenario": "nominal/as-is", "rule": r, "size": s, "d_hold_med": 0.01}
        for r in _RULES
        for s in _SIZES
    ]
)
CYCLES = pd.DataFrame(
    [
        {
            "rule": "R1",
            "size": 0.5,
            "schedule": sch,
            "cycle_start": pd.Timestamp("2007-01-01"),
            "cycle_end": pd.Timestamp("2009-03-01"),
            "ret_rule": 0.1,
            "ret_hold": 0.05,
            "ret_const": 0.07,
            "win": True,
        }
        for sch in lt.WEEKDAY_SCHEDULES
    ]
)
ANOM = pd.Series([-0.3], index=[pd.Timestamp("2020-03-16")])


def test_report_has_every_section_in_spec_order():
    md = lt.report_md(META, TODAY, VERDICT, SUMMARY, CYCLES, {"BASKET": ANOM})
    heads = [ln for ln in md.splitlines() if ln.startswith("## ")]
    assert heads == [
        "## Today",
        "## Verdict",
        "## Full table",
        "## By memory cycle",
        "## Read before quoting",
    ]
    assert "อดีตภายใต้กฎที่ล็อก ไม่ใช่คำพยากรณ์" in md
    assert "observed_extra_cost 0.17 (frozen)" in md and "latest measured" in md
    assert "6 rules × 3 sizes = 18" in md
    for caveat in ("survivorship", "R4 values are the spec author's", "R6", "few cycles"):
        assert caveat in md
    assert "R6: skipped, no SEC data (contact missing or no answer)" in md


def test_report_lists_anomalous_days_instead_of_dropping_them():
    anom = pd.Series([0.31], index=[pd.Timestamp("2008-10-30")])
    md = lt.report_md(META, TODAY, VERDICT, SUMMARY, CYCLES, {"BASKET": anom})
    assert "2008-10-30" in md


def test_report_says_na_without_a_measured_cost():
    md = lt.report_md({**META, "measured": None}, TODAY, VERDICT, SUMMARY, CYCLES, {})
    assert "latest measured n/a" in md


def test_today_has_a_row_per_rule_and_size():
    snap = lt.today_snapshot(SIG, DFF, None, [0.25, 0.5], 2, 0.019, lr.RuleParams())
    assert list(snap.index) == ["R1", "R2@0.25", "R2@0.5", "R3@0.25", "R3@0.5", "R4", "R5", "R6"]
    assert snap.loc["R1", "state"] in ("ON", "OFF")
    assert snap.loc["R6", "state"] == "n/a"
    assert "SMA200" in snap.loc["R1", "inputs"]


def test_today_marks_dram_sma200_missing_until_200_bars():
    snap = lt.today_snapshot(SIG, DFF, None, [0.5], 2, 0.019, lr.RuleParams(), dram=SIG.iloc[-157:])
    assert snap.loc["R1 (DRAM)", "state"] == "n/a" and "157" in snap.loc["R1 (DRAM)", "inputs"]


def test_today_adds_a_dram_r1_row_with_200_bars():
    snap = lt.today_snapshot(SIG, DFF, None, [0.5], 2, 0.019, lr.RuleParams(), dram=SIG.iloc[-300:])
    assert snap.loc["R1 (DRAM)", "state"] in ("ON", "OFF")


def test_run_yaml_block_holds_the_locked_values():
    cfg = RUN_CONFIG["leverage_test"]
    assert cfg["sizes"] == [0.25, 0.5, 1.0] and cfg["observed_extra_cost"] == 0.17
    assert cfg["rules"]["dip_enter"] == -0.40 and cfg["cost_per_side"] == 0.0015
    assert cfg["pairs"]["H3"]["leverage"] == 3 and cfg["live"] == {"core": "DRAM", "lev": "RAM"}
    assert cfg["observed_extra_cost_window"] == ["2026-06-24", "2026-11-13"]


def test_cost_line_compares_the_measured_excess_with_the_frozen_one():
    md = lt.report_md(META, TODAY, VERDICT, SUMMARY, CYCLES, {})
    line = next(ln for ln in md.splitlines() if "latest measured" in ln)
    assert "latest measured 0.13 a year" in line and "0.19" in line  # excess first, total labelled


def test_report_states_the_open_cycle():
    md = lt.report_md({**META, "open_cycle": "2026-06-25"}, TODAY, VERDICT, SUMMARY, CYCLES, {})
    assert "Open cycle from 2026-06-25 (not scored)" in md


def test_open_cycle_is_the_last_unfinished_span():
    level = pd.Series([1, 2, 1, 2, 3, 1.5, 3.5, 1.8], index=pd.bdate_range("2020-01-01", periods=8))
    pair = lt.Pair("BASKET", level, {}, 2.0, 0.02)
    assert lt._open_cycle({"cycle_drop": 0.40}, [pair]) == "2020-01-09"


def test_skipped_basket_gives_empty_cycles_and_incomplete_criterion_2():
    h1 = lt.Pair("H1", PAIR.signal, PAIR.legs, 2.0, 0.02)
    cfg = {"sizes": [0.5], "cost_per_side": 0.0, "delay": 1, "cycle_drop": 0.4}
    table, cyc = lt._run_grid(cfg, [h1], DFF, lr.RuleParams())
    assert list(cyc.columns) == lt.CYCLE_COLUMNS and cyc.empty
    v = lt.verdict(lt.summarize(table), cyc)
    assert v["failed"].str.contains("2").all() or (v["status"] == "FAIL").any()
    assert lt._c2(cyc, "R1", 0.5) is None


def test_every_pair_skipped_does_not_raise():
    cfg = {"sizes": [0.5], "cost_per_side": 0.0, "delay": 1, "cycle_drop": 0.4}
    table, cyc = lt._run_grid(cfg, [], DFF, lr.RuleParams())
    summ = lt.summarize(table)
    verd = lt.verdict(summ, cyc)
    assert table.empty and cyc.empty and verd.empty
    assert "## Verdict" in lt.report_md(META, TODAY, verd, summ, cyc, {})


_CFG = RUN_CONFIG["leverage_test"]


def _closes(dram_bars: int = 400) -> dict[str, pd.Series]:
    days = pd.bdate_range("2000-01-03", "2026-01-30")
    names = ["MU", "000660.KS", "005930.KS", "SOXX", "USD", "EWY", "KORU"]
    out = {t: _walk(i, len(days), "2000-01-03") for i, t in enumerate(names)}
    out["KRW=X"] = pd.Series(1100.0, index=days)
    out["DRAM"] = out["MU"].iloc[-dram_bars:]
    return out


def test_h1_is_cut_at_its_end_and_carry_follows_the_fees():
    closes = _closes()
    pairs, _ = lt._build_pairs(_CFG, closes, DFF, None, [])
    by = {p.name: p for p in pairs}
    end = pd.Timestamp("2003-11-30")
    assert by["H1"].signal.index[-1] <= end
    assert all(leg.index[-1] <= end for leg in by["H1"].legs.values())
    assert lt._carry(_CFG["pairs"]["BASKET"]) == pytest.approx(0.0065 + 0.0125)
    assert lt._carry(_CFG["pairs"]["H3"]) == pytest.approx(0.0059 + 0.0132 / 2)
    assert by["H3"].carry == pytest.approx(0.0059 + 0.0132 / 2)
    expected = ls.real_legs(closes["SOXX"], closes["USD"])
    pd.testing.assert_frame_equal(by["H2"].legs["real"], expected)
    assert set(by["BASKET"].legs) == set(_CFG["pairs"]["BASKET"]["scenarios"])


def test_basket_without_k_drops_both_stressed_scenarios_and_says_so():
    skipped: list[str] = []
    pairs, k = lt._build_pairs(_CFG, _closes(dram_bars=30), DFF, None, skipped)
    basket = next(p for p in pairs if p.name == "BASKET")
    assert k is None and set(basket.legs) == {"nominal/as-is", "observed/as-is"}
    assert any("no k" in s for s in skipped)


def test_growth_drops_rows_filed_after_the_cut(monkeypatch):
    import xbrl

    rows = pd.DataFrame(
        {
            "end": pd.to_datetime(["2020-03-31", "2020-06-30"]),
            "growth": [0.1, 0.2],
            "available": pd.to_datetime(["2020-04-30", "2020-07-30"]),
        }
    )
    monkeypatch.setattr(xbrl, "load_company_facts", lambda cik, **k: {"x": 1})
    monkeypatch.setattr(xbrl, "company_quarterly_revenue", lambda doc: doc)
    monkeypatch.setattr(xbrl, "company_revenue_growth", lambda q: rows)
    skipped: list[str] = []
    assert len(lt._growth(_CFG, "2020-05-31", skipped)) == 1
    assert len(lt._growth(_CFG, None, skipped)) == 2
    monkeypatch.setattr(xbrl, "load_company_facts", lambda cik, **k: None)
    assert lt._growth(_CFG, None, skipped) is None
    assert skipped[-1] == "R6: skipped, no SEC data (contact missing or no answer)"


# ---- final-review fixes: windows, calendar costs, as-of cost, cycles, today, holdouts ----


def test_summarize_carries_window_range_and_daily_without_scoring_it():
    t = lt.run_pair(PAIR, [0.5], 0.0, 1, lr.RuleParams(), DFF)
    sel = (t.rule == "R1") & (t.scenario == "nominal/as-is")
    wk, dl = t[sel & (t.schedule != "daily")], t[sel & (t.schedule == "daily")].iloc[0]

    def r1(summary):
        return summary[(summary.rule == "R1") & (summary.scenario == "nominal/as-is")].iloc[0]

    r = r1(lt.summarize(t))
    assert r.start == wk.start.min() and r.end == wk.end.max()
    assert r.d_hold_max == pytest.approx(wk.d_hold.max())
    assert r.d_const_max == pytest.approx(wk.d_const.max())
    assert r.d_hold_daily == pytest.approx(dl.d_hold)
    assert r.d_const_daily == pytest.approx(dl.d_const)
    bad = t.copy()
    bad.loc[sel & (bad.schedule == "daily"), ["status", "d_hold"]] = ["insufficient history", -9.0]
    b = r1(lt.summarize(bad))
    assert b.status == "ok" and b.d_hold_daily == -9.0
    assert (b.d_hold_med, b.d_hold_min, b.d_hold_max) == (r.d_hold_med, r.d_hold_min, r.d_hold_max)


def test_asof_before_the_observed_cost_window_leaves_criterion_1_incomplete():
    summary, cyc = _synthetic_results("none")
    v = lt.verdict(summary, cyc, observed_pit=False).loc[("R1", 0.5)]
    assert (v.status, v.failed) == ("INCOMPLETE", "1")
    summary.loc[summary.scenario == "observed/stressed", "d_hold_med"] = -1.0  # not point-in-time
    v = lt.verdict(summary, cyc, observed_pit=False).loc[("R1", 0.5)]
    assert (v.status, v.failed) == ("INCOMPLETE", "1")
    summary.loc[summary.scenario == "nominal/stressed", "d_const_med"] = -1.0
    v = lt.verdict(summary, cyc, observed_pit=False).loc[("R1", 0.5)]
    assert (v.status, v.failed) == ("FAIL", "1")


def test_observed_pit_compares_the_cut_with_the_window_end():
    cfg = {"observed_extra_cost_window": ["2026-06-24", "2026-11-13"]}
    assert lt._observed_pit(cfg, "2026-06-30") == (False, ("2026-06-24", "2026-11-13"))
    assert lt._observed_pit(cfg, None)[0] and lt._observed_pit(cfg, "2026-11-13")[0]
    assert lt._observed_pit({}, "2020-01-01") == (True, None)


def test_report_says_when_the_observed_cost_postdates_the_cut():
    meta = {**META, "observed_window": ("2026-06-24", "2026-11-13"), "observed_pit": False}
    line = (
        "observed cost measured 2026-06-24..2026-11-13, after this cut: "
        "criterion 1 not point-in-time"
    )
    assert line in lt.report_md(meta, TODAY, VERDICT, SUMMARY, CYCLES, {})
    meta["observed_pit"] = True
    assert line not in lt.report_md(meta, TODAY, VERDICT, SUMMARY, CYCLES, {})


def test_modelled_legs_charge_costs_at_their_own_rows_per_year():
    pairs, _ = lt._build_pairs(_CFG, _closes(), DFF, None, [])
    basket = next(p for p in pairs if p.name == "BASKET")
    r = basket.signal.pct_change().dropna()
    per = ls.rows_per_year(pd.DatetimeIndex(r.index))
    assert per == pytest.approx(261, abs=1)  # weekday rows, not 252
    assert np.allclose(basket.legs["nominal/as-is"]["core"], r - 0.0065 / per)


def test_holdout_skip_names_the_missing_ticker():
    closes = _closes()
    del closes["KORU"]
    skipped: list[str] = []
    lt._build_pairs(_CFG, closes, DFF, None, skipped)
    assert "H3: skipped, no history for KORU" in skipped


def test_r6_text_flags_a_quarter_longer_than_its_year_earlier_one():
    g = pd.DataFrame(
        {
            "end": pd.to_datetime(["2026-05-28", "2026-09-03"]),
            "growth": [3.457155, 3.792665],
            "available": pd.to_datetime(["2026-06-25", "2026-10-09"]),
            "days": [91, 98],
            "prior_days": [91, 91],
        }
    )
    txt = lt._growth_text(g)
    assert "2026-05-28 +345.7% (91 vs 91 days), 2026-09-03 +379.3% (98 vs 91 days)" in txt
    assert "Q ending 2026-09-03 has 98 days vs 91 a year earlier: growth not like-for-like" in txt
    assert "per day +345.7% then +345.0%" in txt
    same = lt._growth_text(g.assign(days=91))
    assert "not like-for-like" not in same and "per day" not in same
    assert lt._growth_text(g[["end", "growth", "available"]]).endswith("2026-09-03 +379.3%")


def test_today_r3_shows_both_of_its_inputs():
    snap = lt.today_snapshot(SIG, DFF, None, [0.5], 2, 0.019, lr.RuleParams())
    txt = snap.loc["R3@0.5", "inputs"]
    assert txt.startswith("R1 ") and "SMA200" in txt and " and R2 " in txt
    assert snap.loc["R2@0.5", "inputs"] in txt


def test_today_carries_each_rules_verdict_beside_its_state():
    today = pd.DataFrame(
        {"state": ["ON", "OFF", "n/a"], "inputs": ["-", "-", "-"]},
        index=["R1", "R2@0.5", "R1 (DRAM)"],
    )
    verd = VERDICT.copy()
    verd.loc[("R2", 0.5), "status"] = "PASS"
    out = lt._today_with_verdict(today, verd)
    assert list(out["verdict"]) == ["FAIL/FAIL/FAIL", "PASS", "FAIL/FAIL/FAIL"]
    assert list(lt._today_with_verdict(today, verd.iloc[0:0])["verdict"]) == ["n/a"] * 3
    md = lt.report_md(META, TODAY, VERDICT, SUMMARY, CYCLES, {})
    assert "| state | inputs | verdict |" in md and "at sizes 0.25/0.5/1" in md


def test_report_has_a_legend_and_says_r6_is_scored_on_its_own_window():
    summ = pd.DataFrame(
        [
            {"pair": "BASKET", "scenario": "nominal/as-is", "rule": r, "size": 0.5, "start": s}
            for r, s in (("R1", pd.Timestamp("2006-10-24")), ("R6", pd.Timestamp("2011-04-12")))
        ]
    )
    md = lt.report_md(META, TODAY, VERDICT, summ, CYCLES, {})
    assert "d_hold = rule CAGR − hold CAGR" in md and "on calendar time" in md
    assert (
        "R6 is scored from 2011-04-12 (R1-R5 from 2006-10-24) against its own hold and never "
        "faced 2008; compare rules on d_const, not d_hold, across different windows."
    ) in md
    assert "R2 annualises with 252 bars a year" in md
    assert "| 2006-10-24 |" in md  # the window start is printed as a date


def _late_cycle_pair() -> lt.Pair:
    # peak ~row 300, 50% fall, new high ~row 1450, 50% fall, new high: one completed cycle that
    # starts before the scoring window (~row 756, R2's 756 returns) and ends ~700 rows inside it
    seg = [(300, 1.002), (150, 0.995), (1000, 1.002), (150, 0.995), (300, 1.006)]
    r = np.concatenate([np.full(n, g - 1) for n, g in seg])
    r = r + np.random.default_rng(5).normal(0, 0.004, len(r))
    sig = pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range("2015-01-01", periods=len(r)))
    dff = pd.Series(3.0, index=sig.index)
    legs = {"nominal/as-is": ls.leg_returns(sig.pct_change().dropna(), dff, 2, 0.0065, 0.0125)}
    return lt.Pair("BASKET", sig, legs, 2.0, 0.02)


def test_a_cycle_starting_before_the_window_is_listed_and_never_scored():
    pair, p = _late_cycle_pair(), lr.RuleParams()
    done = [c for c in ls.cycles(pair.signal, 0.4) if c[1] is not None]
    states = lt._states(pair, 0.5, p, DFF)
    win = lt._window(pair.legs["nominal/as-is"], states, lt.scoring_start(states))
    assert win is not None and len(done) == 1 and done[0][0] < win[0] < done[0][1]
    scored = lt.cycle_table(pair, "nominal/as-is", [0.5], 0.0, 1, p, DFF, drop=0.4)
    assert scored.empty and list(scored.columns) == lt.CYCLE_COLUMNS
    cfg = {"sizes": [0.5], "cost_per_side": 0.0, "delay": 1, "cycle_drop": 0.4}
    _, cyc = lt._run_grid(cfg, [pair], DFF, p)
    assert cyc.empty and lt._c2(cyc, "R1", 0.5) is None  # the partial part feeds no verdict
    part = lt.cycle_table(pair, "nominal/as-is", [0.5], 0.0, 1, p, DFF, drop=0.4, partial=True)
    assert len(part) > 0 and list(part.columns) == [*lt.CYCLE_COLUMNS, "from"]
    assert (part["from"] == win[0]).all() and (part.cycle_start < win[0]).all()
    row = part[(part.rule == "R1") & (part.schedule == "fri")].iloc[0]
    j = win.get_loc(row.cycle_end)
    wl = pair.legs["nominal/as-is"].loc[win]
    assert row.ret_hold == pytest.approx((1 + wl["core"]).iloc[1 : j + 1].prod() - 1)
    lines = lt.cycles_outside(pair, "nominal/as-is", 0.5, p, DFF, drop=0.4)
    a, b = done[0]
    assert lines == [
        f"- {a:%Y-%m-%d}..{b:%Y-%m-%d}: starts before the scoring window "
        f"(R1-R5 from {win[0]:%Y-%m-%d}): not scored"
    ]
    md = lt.report_md(
        {**META, "cycles_outside": lines}, TODAY, VERDICT, SUMMARY, scored, {}, partial_cycles=part
    )
    assert lines[0] in md and "shown, not scored" in md


def test_holdout_notes_count_off_multiple_days_stale_prints_and_lone_passes():
    idx = pd.bdate_range("2020-01-01", periods=4)
    legs = pd.DataFrame({"core": [0.02, -0.02, 0.02, 0.005], "lev": [0.04, -0.09, 0.0, 0.01]}, idx)
    spec = {"signal": "SOXX", "lev": "USD"}
    note = lt._multiple_note("H2", spec, legs, 2.0)
    assert note == (
        "H2 USD/SOXX fell outside 1-3 on 2 of 3 days with |SOXX| > 1%, USD unchanged on 1 of "
        f"them (stale prints, latest {idx[2]:%Y-%m-%d})"
    )
    summary, _ = _synthetic_results("none")
    summary.loc[summary.pair == "H2", "d_const_med"] = -0.05
    assert lt._c3_alone(summary) == {"H3": ["R1@0.5"]}
    cfg = {"pairs": {"H2": spec}}
    pair = lt.Pair("H2", pd.Series(dtype=float), {"real": legs}, 2.0, 0.01)
    (line,) = lt._holdout_notes(cfg, [pair], summary)
    assert line.startswith("- Holdouts are real funds, not exact multiples of their signal: H2")
    assert line.endswith("; criterion 3 passes for R1@0.5 rest on H3 alone.")
