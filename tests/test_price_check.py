"""Second price source (Nasdaq) against the closes a report is about to quote. Offline."""

from __future__ import annotations

import pandas as pd
import pytest

import price_check as pc

NASDAQ = {
    "data": {
        "tradesTable": {
            "rows": [
                {"date": "11/12/2026", "close": "$213.43"},
                {"date": "11/11/2026", "close": "218.14"},
                {"date": "11/10/2026", "close": "1,217.18"},
                {"date": "bad", "close": "x"},
            ]
        }
    }
}


def _closes(values, last="2026-11-12"):
    idx = pd.bdate_range(end=last, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


def test_parse_nasdaq_reads_dated_closes_and_ignores_rubbish():
    s = pc.parse_nasdaq(NASDAQ)
    assert list(s.index.strftime("%Y-%m-%d")) == ["2026-11-10", "2026-11-11", "2026-11-12"]
    assert list(s) == [1217.18, 218.14, 213.43]
    assert pc.parse_nasdaq({"data": None}).empty and pc.parse_nasdaq({}).empty


def test_a_close_both_sources_agree_on_is_a_match():
    out = pc.compare({"IBB": _closes([218.14, 213.43])}, {"IBB": pc.parse_nasdaq(NASDAQ)})
    row = out.loc["IBB"]
    assert (row["date"], row["status"]) == ("2026-11-12", "match")
    assert row["second_close"] == 213.43 and row["diff"] == pytest.approx(0.0)


def test_a_close_that_differs_beyond_tolerance_is_a_mismatch():
    out = pc.compare(
        {"IBB": _closes([218.14, 210.82])}, {"IBB": pc.parse_nasdaq(NASDAQ)}, tolerance=0.005
    )
    assert out.loc["IBB", "status"] == "mismatch"
    assert out.loc["IBB", "diff"] == pytest.approx(210.82 / 213.43 - 1)


def test_when_the_second_source_has_no_bar_for_that_day_it_says_which_day_it_has():
    out = pc.compare(
        {"IBB": _closes([213.43, 212.50], last="2026-11-13")}, {"IBB": pc.parse_nasdaq(NASDAQ)}
    )
    row = out.loc["IBB"]
    assert row["status"] == "second_source_behind" and row["second_date"] == "2026-11-12"
    assert pd.isna(row["second_close"]) and pd.isna(row["diff"])


def test_no_answer_from_the_second_source_is_unavailable_not_a_pass():
    out = pc.compare({"IBB": _closes([213.43]), "ZZZ": _closes([1.0])}, {"IBB": None})
    assert list(out["status"]) == ["unavailable", "unavailable"]


def test_check_fetches_each_ticker_once_and_survives_a_failure():
    asked = []

    def fetch(ticker, start, end):
        asked.append(ticker)
        if ticker == "BAD":
            raise ConnectionError("down")
        return NASDAQ

    out = pc.check(
        {"IBB": _closes([218.14, 213.43]), "BAD": _closes([1.0, 2.0])}, fetch=fetch, pause=0
    )
    assert asked == ["IBB", "BAD"] and list(out["status"]) == ["match", "unavailable"]


def test_summary_line_counts_and_names_the_problems():
    out = pc.compare(
        {"IBB": _closes([218.14, 213.43]), "SMH": _closes([500.0, 480.0]), "PHO": _closes([1.0])},
        {"IBB": pc.parse_nasdaq(NASDAQ), "SMH": pc.parse_nasdaq(NASDAQ), "PHO": None},
    )
    line = pc.summary(out)
    assert line["matched"] == 1 and line["checked"] == 3
    assert line["mismatch"] == ["SMH"] and line["unchecked"] == ["PHO"]
