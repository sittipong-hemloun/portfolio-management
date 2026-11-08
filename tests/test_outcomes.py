"""Outcomes of recorded picks — synthetic prices and tmp ledgers. Offline."""

from __future__ import annotations

import json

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
