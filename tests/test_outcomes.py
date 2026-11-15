"""Outcomes of recorded picks — synthetic prices and tmp ledgers. Offline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import outcomes as oc


def _write(tmp_path, run_date="2026-10-19", **doc):
    body = {"run_date": run_date, "base_date": "2026-10-16", "picks": [{"ticker": "aaa"}]}
    body.update(doc)
    (tmp_path / run_date).mkdir(parents=True, exist_ok=True)
    (tmp_path / run_date / oc.PICKS_FILE).write_text(json.dumps(body))


def test_load_ledger_flattens_picks_and_considered(tmp_path):
    _write(tmp_path, considered=["bbb"])
    _write(tmp_path, run_date="2026-09-07", base_date="2026-09-04")
    led = oc.load_ledger(tmp_path)
    assert [(e["run_date"], e["role"], e["ticker"]) for e in led] == [
        ("2026-09-07", "pick", "AAA"),
        ("2026-10-19", "pick", "AAA"),
        ("2026-10-19", "considered", "BBB"),
    ]


@pytest.mark.parametrize(
    "doc",
    [
        {"base_date": "2026-9-5"},
        {"picks": []},
        {"picks": [{"rank": 1}]},
        {"picks": [{"ticker": "A", "levels": [{"label": "x", "price": 1, "basis": "intraday"}]}]},
        {"base_date": "2026-10-20"},  # after run_date
        {"picks": [{"ticker": "A"}, {"ticker": "a"}]},  # same ticker twice
        {"picks": [{"ticker": "A"}], "considered": ["a"]},  # pick and considered
        {"picks": [{"ticker": "A", "base_close": "539.79"}]},
        {"picks": [{"ticker": "A", "base_close": -1}]},
        {"picks": [{"ticker": "A", "upside": [0.25, 0.10]}]},  # low > high
        {"picks": [{"ticker": "A", "upside": [0.10]}]},
        {"picks": [{"ticker": "A", "horizon_months": ["6", 12]}]},
        {"picks": [{"ticker": "A", "levels": [{"price": 90}]}]},  # no label
        {"picks": [{"ticker": "A", "levels": [{"label": "stop", "price": "90"}]}]},
        {"picks": [{"ticker": "A", "levels": [{"label": "stop", "price": True}]}]},
        {"picks": [{"ticker": "A", "rank": "1"}]},
    ],
)
def test_load_ledger_rejects_malformed_files(tmp_path, doc):
    _write(tmp_path, **doc)
    with pytest.raises(ValueError):
        oc.load_ledger(tmp_path)


def test_load_ledger_rejects_run_date_that_is_not_its_folder(tmp_path):
    # a picks.json copied from last week's folder without updating run_date
    _write(tmp_path, run_date="2026-10-05")
    (tmp_path / "2026-10-05").rename(tmp_path / "2026-10-19")
    with pytest.raises(ValueError, match="folder"):
        oc.load_ledger(tmp_path)


def test_load_ledger_names_the_file_on_bad_json(tmp_path):
    (tmp_path / "2026-10-19").mkdir()
    (tmp_path / "2026-10-19" / oc.PICKS_FILE).write_text('{"run_date": "2026-10-19",')
    with pytest.raises(ValueError, match="2026-10-19"):
        oc.load_ledger(tmp_path)


def test_load_ledger_accepts_a_full_valid_entry(tmp_path):
    pick = {
        "ticker": "smh",
        "rank": 1,
        "base_close": 539.79,
        "upside": [0.10, 0.25],
        "horizon_months": [6, 12],
        "levels": [{"label": "stop", "price": 470.55, "basis": "weekly_close"}],
    }
    _write(tmp_path, picks=[pick], considered=["SOXX"])
    led = oc.load_ledger(tmp_path)
    assert led[0]["upside_low"] == 0.10 and led[0]["horizon_months_min"] == 6
    assert led[0]["levels"] == [{"label": "stop", "price": 470.55, "basis": "weekly_close"}]


@pytest.mark.skipif(
    not list(oc.RUNS_DIR.glob(f"*/{oc.PICKS_FILE}")), reason="no picks.json in analysis/runs"
)
def test_real_ledgers_load_and_every_pick_has_range_and_levels():
    picks = [e for e in oc.load_ledger() if e["role"] == "pick"]
    assert picks
    for e in picks:
        assert e["upside_low"] is not None and e["levels"], (e["run_date"], e["ticker"])
        assert e["base_close_recorded"] is not None, (e["run_date"], e["ticker"])


def _prices():
    # Thu 2026-10-15 .. ; base Fri 10-16 = 100, then up to 120, then down through 90
    idx = pd.bdate_range("2026-10-15", periods=12)
    aaa = [99, 100, 110, 120, 105, 95, 92, 91, 89, 93, 95, 96]
    spy = [100, 100, 101, 102, 101, 100, 100, 101, 101, 102, 102, 102]
    close = pd.DataFrame({"AAA": aaa, "SPY": spy, "XLK": spy}, index=idx, dtype=float)
    return close, close.copy()


def _entry(**over):
    e = {
        "run_date": "2026-10-19",
        "base_date": "2026-10-16",
        "role": "pick",
        "rank": 1,
        "ticker": "AAA",
        "base_close_recorded": 100.0,
        "upside_low": 0.10,
        "upside_high": 0.25,
        "horizon_months_min": 6,
        "horizon_months_max": 12,
        "p_beat_ref": None,
        "p_upside_before_stop": None,
        "benchmark": "XLK",
        "levels": [{"label": "stop", "price": 90.0, "basis": "close"}],
    }
    e.update(over)
    return e


def test_pick_outcomes_returns_and_breach():
    close, adj = _prices()
    row = oc.pick_outcomes([_entry()], close, adj).iloc[0]
    assert row["base_close"] == 100.0 and row["trading_days"] == 10
    assert row["ret"] == pytest.approx(-0.04)
    assert row["ref_ret"] == pytest.approx(0.02)
    assert row["excess_vs_ref"] == pytest.approx(-0.06)
    assert row["excess_vs_bench"] == pytest.approx(-0.06)
    assert row["max_gain"] == pytest.approx(0.20) and row["max_loss"] == pytest.approx(-0.11)
    assert bool(row["reached_upside_low"]) is True
    assert bool(row["horizon_elapsed"]) is False
    assert row["first_breach_date"] == "2026-10-27" and row["first_breach_label"] == "stop"


def test_weekly_close_level_ignores_intraweek_dips_and_the_open_week():
    close, adj = _prices()
    # weekly closes after base: Fri 10-23 = 92, Fri 10-30 = 96; the daily low is 89 (Tue 10-27)
    weekly = {"label": "inv", "price": 91.0, "basis": "weekly_close"}
    row = oc.pick_outcomes([_entry(levels=[weekly])], close, adj).iloc[0]
    assert row["first_breach_date"] is None
    at_92 = {"label": "inv", "price": 92.0, "basis": "weekly_close"}
    row = oc.pick_outcomes([_entry(levels=[at_92])], close, adj).iloc[0]
    assert row["first_breach_date"] == "2026-10-23"
    # data ending Tue 10-27 (89): that week is still open, so it does not count yet
    cut_c, cut_a = close.loc[:"2026-10-27"], adj.loc[:"2026-10-27"]
    level_90 = {"label": "inv", "price": 90.0, "basis": "weekly_close"}
    row = oc.pick_outcomes([_entry(levels=[level_90])], cut_c, cut_a).iloc[0]
    assert row["first_breach_date"] is None


def test_unknown_ticker_and_base_before_data_get_an_error():
    close, adj = _prices()
    rows = oc.pick_outcomes([_entry(ticker="ZZZ"), _entry(base_date="2026-01-02")], close, adj)
    assert list(rows["error"]) == ["no_price_data", "no_bar_on_or_before_base_date"]


def test_pick_recorded_after_the_window_end_is_not_measured():
    close, adj = _prices()
    cut_c, cut_a = close.loc[:"2026-10-15"], adj.loc[:"2026-10-15"]  # as-of before base
    row = oc.pick_outcomes([_entry()], cut_c, cut_a).iloc[0]
    assert row["error"] == "base_date_after_end"
    assert "ret" not in row or pd.isna(row["ret"])


def test_outcomes_md_has_legend_and_no_grade(tmp_path):
    close, adj = _prices()
    df = oc.pick_outcomes([_entry()], close, adj)
    paths = oc.write(df, tmp_path / "outcomes")
    md = paths["md"].read_text()
    assert "excess_vs_ref" in md and "**Legend**" in md
    assert paths["meta"].exists()


def _universe_prices():
    # base 10-16 = 100 for every fund; returns to the last bar: U1 +10%, U2 -10%, U3 0%, U4 -5%
    close, _ = _prices()
    for name, end in (("U1", 110.0), ("U2", 90.0), ("U3", 100.0), ("U4", 95.0)):
        close[name] = [100.0] * (len(close) - 1) + [end]
    return close, close.copy()


def test_pick_is_ranked_against_the_other_universe_funds_over_its_own_window():
    close, adj = _universe_prices()
    universe = ["AAA", "U1", "U2", "U3", "U4", "NOPRICE"]  # the pick itself and a gap are ignored
    row = oc.pick_outcomes([_entry()], close, adj, universe=universe).iloc[0]
    assert row["n_universe"] == 4
    assert row["universe_median_ret"] == pytest.approx(-0.025)
    assert row["excess_vs_universe"] == pytest.approx(-0.04 + 0.025)
    assert row["universe_pctile"] == pytest.approx(0.5)  # beat U2 and U4, lost to U1 and U3


def test_no_universe_columns_without_a_universe():
    close, adj = _universe_prices()
    row = oc.pick_outcomes([_entry()], close, adj).iloc[0]
    assert "universe_pctile" not in row


def test_breach_follow_up_splits_the_return_at_the_first_breach():
    close, adj = _prices()
    row = oc.pick_outcomes([_entry()], close, adj).iloc[0]
    # stop 90 first closed through on 10-27 at 89; the data ends at 96
    assert row["ret_at_first_breach"] == pytest.approx(-0.11)
    assert row["ret_since_first_breach"] == pytest.approx(96 / 89 - 1)


def test_no_breach_means_no_follow_up_figures():
    close, adj = _prices()
    row = oc.pick_outcomes([_entry(levels=[])], close, adj).iloc[0]
    assert pd.isna(row["ret_at_first_breach"]) and pd.isna(row["ret_since_first_breach"])


def test_every_outcome_column_in_the_report_has_a_legend_line():
    close, adj = _universe_prices()
    df = oc.pick_outcomes([_entry()], close, adj, universe=["U1", "U2", "U3", "U4"])
    md = oc.outcomes_md(df)
    table, legend = md.split("**Legend**")
    for col in ("universe_pctile", "excess_vs_universe", "ret_since_first_breach"):
        assert col in table and f"`{col}`" in legend


def _trending_universe(n_funds: int = 6, n: int = 300):
    """F0 falls steadily ... F5 rises steadily; the last bar is the base date."""
    idx = pd.bdate_range(end="2026-10-16", periods=n)
    drift = np.linspace(-0.001, 0.001, n_funds)
    data = {f"F{i}": 100 * np.exp(drift[i] * np.arange(n)) for i in range(n_funds)}
    close = pd.DataFrame(data, index=idx)
    more = pd.bdate_range("2026-10-19", periods=5)  # a few bars after the base date
    close = pd.concat([close, pd.DataFrame({c: close[c].iloc[-1] for c in close}, index=more)])
    close["SPY"] = 100.0
    return close, close.copy()


def test_entry_prior_is_the_rank_on_the_base_date_from_bars_up_to_it():
    close, adj = _trending_universe()
    universe = [f"F{i}" for i in range(6)]
    signs = {"ret_12_1": 1, "close_over_sma200": 1}
    rows = oc.pick_outcomes(
        [
            _entry(ticker="F5", benchmark=None, levels=[]),
            _entry(ticker="F0", benchmark=None, levels=[]),
        ],
        close,
        adj,
        universe=universe,
        prior_signs=signs,
        prior_min_funds=3,
    )
    assert rows.loc[0, "entry_prior_pctile"] == pytest.approx(1.0)
    assert rows.loc[0, "entry_prior_tercile"] == "top"
    assert rows.loc[1, "entry_prior_tercile"] == "bottom"


def test_entry_prior_ignores_what_happened_after_the_base_date():
    close, adj = _trending_universe()
    crash = adj.copy()
    crash.loc[crash.index > "2026-10-16", "F5"] = 1.0  # the best fund collapses after the pick
    kw = dict(
        universe=[f"F{i}" for i in range(6)],
        prior_signs={"ret_12_1": 1, "close_over_sma200": 1},
        prior_min_funds=3,
    )
    entry = _entry(ticker="F5", benchmark=None, levels=[])
    before = oc.pick_outcomes([entry], close, adj, **kw).iloc[0]
    after = oc.pick_outcomes([entry], close, crash, **kw).iloc[0]
    assert after["entry_prior_pctile"] == before["entry_prior_pctile"] == pytest.approx(1.0)


def test_no_entry_prior_without_enough_history_or_funds():
    close, adj = _universe_prices()  # 12 bars only
    row = oc.pick_outcomes(
        [_entry()], close, adj, universe=["U1", "U2", "U3", "U4"], prior_signs={"ret_6m": 1}
    ).iloc[0]
    assert pd.isna(row.get("entry_prior_pctile"))


# ------------------------------------------------------------------ stated probabilities
_FULL = {
    "ticker": "A",
    "upside": [0.10, 0.25],
    "horizon_months": [6, 12],
    "levels": [{"label": "stop", "price": 90, "basis": "close"}],
}


def test_load_ledger_keeps_stated_probabilities(tmp_path):
    _write(tmp_path, picks=[{**_FULL, "p_beat_ref": 0.55, "p_upside_before_stop": 0.4}])
    e = oc.load_ledger(tmp_path)[0]
    assert e["p_beat_ref"] == 0.55 and e["p_upside_before_stop"] == 0.4
    assert e["horizon_months_max"] == 12


@pytest.mark.parametrize(
    "pick",
    [
        {**_FULL, "p_beat_ref": 1.2},
        {**_FULL, "p_beat_ref": -0.1},
        {**_FULL, "p_beat_ref": "0.5"},
        {**_FULL, "p_upside_before_stop": True},
        {"ticker": "A", "p_beat_ref": 0.5},  # nothing to resolve it against: no horizon
        {"ticker": "A", "upside": [0.1, 0.2], "p_upside_before_stop": 0.5},  # no level
        {"ticker": "A", "levels": _FULL["levels"], "p_upside_before_stop": 0.5},  # no upside
    ],
)
def test_load_ledger_rejects_bad_or_unresolvable_probabilities(tmp_path, pick):
    _write(tmp_path, picks=[pick])
    with pytest.raises(ValueError):
        oc.load_ledger(tmp_path)


def test_upside_reached_before_the_stop_resolves_true():
    close, adj = _prices()  # +10% on 10-19, stop 90 broken on 10-27
    row = oc.pick_outcomes([_entry(p_upside_before_stop=0.6)], close, adj).iloc[0]
    assert row["upside_before_stop"] is True and row["p_upside_before_stop"] == 0.6


def test_stop_hit_before_the_upside_resolves_false():
    close, adj = _prices()  # never reaches +25%; stop 90 broken on 10-27
    row = oc.pick_outcomes([_entry(upside_low=0.25, upside_high=0.4)], close, adj).iloc[0]
    assert row["upside_before_stop"] is False


def test_neither_upside_nor_stop_yet_is_unresolved():
    close, adj = _prices()
    far = [{"label": "stop", "price": 50.0, "basis": "close"}]
    row = oc.pick_outcomes([_entry(upside_low=0.25, levels=far)], close, adj).iloc[0]
    assert row["upside_before_stop"] is None


def _flat_then(values, n=70):
    """AAA flat at 100 from the base date, then `values` on the last bars; SPY flat."""
    idx = pd.bdate_range("2026-10-16", periods=n)
    aaa = [100.0] * (n - len(values)) + list(values)
    close = pd.DataFrame({"AAA": aaa, "SPY": 100.0}, index=idx)
    return close, close.copy()


def test_neither_by_the_end_of_the_horizon_resolves_false():
    close, adj = _flat_then([])  # 70 bars: past the 2-month end of the horizon
    far = [{"label": "stop", "price": 50.0, "basis": "close"}]
    e = _entry(upside_low=0.25, levels=far, horizon_months_min=1, horizon_months_max=2)
    assert oc.pick_outcomes([e], close, adj).iloc[0]["upside_before_stop"] is False


def test_an_upside_reached_after_the_horizon_ended_does_not_count():
    close, adj = _flat_then([130.0])  # +30% on the last bar, after the 2-month horizon
    far = [{"label": "stop", "price": 50.0, "basis": "close"}]
    e = _entry(upside_low=0.25, levels=far, horizon_months_min=1, horizon_months_max=2)
    assert oc.pick_outcomes([e], close, adj).iloc[0]["upside_before_stop"] is False


def test_beat_ref_is_judged_at_the_horizon_not_at_the_data_end():
    close, adj = _flat_then([50.0])  # flat like SPY, then halves on the last bar
    due = pd.Timestamp("2026-11-16")  # one month after the base date, a trading day
    close.loc[due, "AAA"] = adj.loc[due, "AAA"] = 110.0
    e = _entry(horizon_months_min=1, horizon_months_max=2, levels=[], p_beat_ref=0.7)
    row = oc.pick_outcomes([e], close, adj).iloc[0]
    assert row["ret"] == pytest.approx(-0.5)
    assert row["ret_at_horizon"] == pytest.approx(0.10) and row["beat_ref_at_horizon"] is True


def test_beat_ref_is_unresolved_until_the_horizon_has_run():
    close, adj = _prices()
    row = oc.pick_outcomes([_entry(p_beat_ref=0.7)], close, adj).iloc[0]
    assert row["beat_ref_at_horizon"] is None and bool(row["horizon_elapsed"]) is False


def _forecasts():
    return pd.DataFrame(
        {
            "role": ["pick", "pick", "pick", "considered"],
            "p_beat_ref": [0.8, 0.6, 0.7, None],
            "beat_ref_at_horizon": [True, False, None, None],
            "p_upside_before_stop": [None, None, None, None],
            "upside_before_stop": [None, None, None, None],
        }
    )


def test_calibration_scores_only_resolved_forecasts():
    cal = oc.calibration(_forecasts()).set_index("forecast")
    row = cal.loc["p_beat_ref"]
    assert row["n_forecasts"] == 3 and row["n_resolved"] == 2
    assert row["mean_p"] == pytest.approx(0.7) and row["hit_share"] == pytest.approx(0.5)
    assert row["brier"] == pytest.approx(((0.8 - 1) ** 2 + (0.6 - 0) ** 2) / 2)
    assert "p_upside_before_stop" not in cal.index  # never stated


def test_calibration_with_nothing_resolved_has_counts_only():
    df = _forecasts().assign(beat_ref_at_horizon=None)
    row = oc.calibration(df).iloc[0]
    assert row["n_resolved"] == 0 and pd.isna(row["brier"])


def test_report_has_a_calibration_block_only_when_probabilities_were_stated():
    close, adj = _prices()
    with_p = oc.outcomes_md(oc.pick_outcomes([_entry(p_upside_before_stop=0.6)], close, adj))
    without = oc.outcomes_md(oc.pick_outcomes([_entry()], close, adj))
    assert "## Calibration" in with_p and "p_upside_before_stop" in with_p
    assert "## Calibration" not in without
