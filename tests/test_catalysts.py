"""Dated catalysts: which of a fund's holdings report earnings soon. Offline."""

from __future__ import annotations

import pandas as pd
import pytest

import catalysts as ct

CALENDAR = {
    "earningsCalendar": [
        {"symbol": "NVDA", "date": "2026-11-17", "hour": "amc", "epsEstimate": 2.52},
        {"symbol": "TSM", "date": "2026-12-10", "hour": "bmo", "epsEstimate": None},
        {"symbol": "AMD", "date": "2026-11-24", "hour": "", "epsEstimate": 1.1},
        {"symbol": "OLD", "date": "2026-11-10", "hour": "amc", "epsEstimate": 1.0},  # already past
        {"symbol": "", "date": "2026-11-18"},
        {"symbol": "NODATE"},
    ]
}


def _cons():
    return pd.DataFrame(
        {
            "etf": ["SMH", "SMH", "SMH", "SMH", "IBB"],
            "symbol": ["NVDA", "TSM", "AMD", "ASML.AS", "GILD"],
            "weight": [0.20, 0.10, 0.05, 0.04, 0.09],
        }
    )


def test_parse_calendar_keeps_dated_symbols_only():
    cal = ct.parse_calendar(CALENDAR)
    assert list(cal["symbol"]) == ["OLD", "NVDA", "AMD", "TSM"]  # by date
    assert cal.loc[cal["symbol"] == "NVDA", "hour"].iloc[0] == "amc"
    assert ct.parse_calendar({}).empty and list(ct.parse_calendar({}).columns) == ct.CALENDAR_COLS


def test_fund_catalysts_sum_the_weight_reporting_inside_each_window():
    out = ct.fund_catalysts(_cons(), ct.parse_calendar(CALENDAR), today="2026-11-13")
    smh = out.loc["SMH"]
    assert smh["earn_weight_7d"] == pytest.approx(0.20)  # NVDA on 11-17
    assert smh["earn_weight_14d"] == pytest.approx(0.25)  # + AMD on 11-24
    assert smh["earn_weight_30d"] == pytest.approx(0.35)  # + TSM on 12-10
    assert smh["n_reporting_30d"] == 3 and smh["weight_seen"] == pytest.approx(0.39)
    assert smh["next_earnings"] == "NVDA 11-17 amc (20.0%); AMD 11-24 (5.0%); TSM 12-10 bmo (10.0%)"


def test_a_fund_with_nothing_reporting_has_zeros_and_a_past_date_never_counts():
    out = ct.fund_catalysts(_cons(), ct.parse_calendar(CALENDAR), today="2026-11-13")
    ibb = out.loc["IBB"]
    assert (
        ibb["earn_weight_30d"] == 0.0 and ibb["next_earnings"] == "" and ibb["n_reporting_30d"] == 0
    )
    late = ct.fund_catalysts(_cons(), ct.parse_calendar(CALENDAR), today="2026-11-18")
    assert late.loc["SMH", "earn_weight_7d"] == pytest.approx(0.05)  # NVDA has reported


def test_only_the_first_names_are_listed():
    out = ct.fund_catalysts(_cons(), ct.parse_calendar(CALENDAR), today="2026-11-13", top=1)
    assert out.loc["SMH", "next_earnings"] == "NVDA 11-17 amc (20.0%); +2 more"


def test_without_a_key_or_holdings_there_is_no_table(monkeypatch):
    assert ct.pack_catalysts(_cons(), today="2026-11-13") is None  # no FINNHUB_API_KEY in tests
    monkeypatch.setenv("FINNHUB_API_KEY", "k")
    assert ct.pack_catalysts(pd.DataFrame(), today="2026-11-13") is None


def test_pack_catalysts_asks_for_one_window_and_survives_a_failed_request(monkeypatch):
    monkeypatch.setenv("FINNHUB_API_KEY", "k")
    asked = []

    def fetch(start, end, key):
        asked.append((start, end))
        return CALENDAR

    out = ct.pack_catalysts(_cons(), today="2026-11-13", fetch=fetch)
    assert asked == [("2026-11-13", "2026-12-13")] and out.loc["SMH", "n_reporting_30d"] == 3

    def down(start, end, key):
        raise ConnectionError("network down")

    assert ct.pack_catalysts(_cons(), today="2026-11-13", fetch=down) is None


def test_an_error_answer_is_no_table_rather_than_a_table_of_zeros(monkeypatch):
    monkeypatch.setenv("FINNHUB_API_KEY", "k")
    bad = lambda start, end, key: {"error": "Invalid API key"}  # noqa: E731
    assert ct.pack_catalysts(_cons(), today="2026-11-13", fetch=bad) is None
    assert ct.pack_catalysts(_cons(), today="2026-11-13", fetch=lambda s, e, k: ["x"]) is None


def test_a_symbol_listed_twice_reports_on_its_earliest_date_ahead():
    doc = {
        "earningsCalendar": [
            {"symbol": "NVDA", "date": "2026-11-25", "hour": "amc"},
            {"symbol": "NVDA", "date": "2026-11-17", "hour": "amc"},
            {"symbol": "NVDA", "date": "2026-11-05", "hour": "amc"},  # already past
        ]
    }
    out = ct.fund_catalysts(_cons(), ct.parse_calendar(doc), today="2026-11-13")
    assert out.loc["SMH", "earn_weight_7d"] == pytest.approx(0.20)
    assert out.loc["SMH", "next_earnings"] == "NVDA 11-17 amc (20.0%)"
