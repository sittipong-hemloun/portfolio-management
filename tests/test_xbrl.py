"""SEC XBRL frames -> revenue by quarter -> year-on-year growth. Offline (fixtures only)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

import xbrl


def _facts(rows, concept="Revenues"):
    return pd.DataFrame(
        [
            {"cik": c, "start": pd.Timestamp(s), "end": pd.Timestamp(e), "val": v, "concept": k}
            for c, s, e, v, k in [(*r, concept) if len(r) == 4 else r for r in rows]
        ]
    )


_YEAR_2023 = [
    (1, "2023-01-01", "2023-03-31", 100.0),
    (1, "2023-04-01", "2023-06-30", 110.0),
    (1, "2023-07-01", "2023-09-30", 120.0),
    (1, "2023-01-01", "2023-12-31", 460.0),  # the year: the fourth quarter is 460 - 330
]
_YEAR_2024 = [
    (1, "2024-01-01", "2024-03-31", 150.0),
    (1, "2024-04-01", "2024-06-30", 121.0),
    (1, "2024-07-01", "2024-09-30", 120.0),
    (1, "2024-01-01", "2024-12-31", 521.0),
]


def test_frame_names_cover_every_quarter_and_year():
    names = xbrl.frame_names(2023, 2024)
    assert names[:5] == ["CY2023Q1", "CY2023Q2", "CY2023Q3", "CY2023Q4", "CY2023"]
    assert len(names) == 10


def test_parse_frame_keeps_company_period_and_value():
    doc = {
        "data": [
            {"accn": "x", "cik": 2098, "start": "2024-01-01", "end": "2024-03-31", "val": 44956000},
            {"accn": "y", "cik": 7, "end": "2024-03-31", "val": 5},  # no start: not a duration
            {"accn": "z", "cik": 8, "start": "2024-01-01", "end": "2024-03-31", "val": None},
        ]
    }
    out = xbrl.parse_frame(doc, "Revenues")
    assert len(out) == 1 and out.iloc[0]["cik"] == 2098 and out.iloc[0]["val"] == 44956000
    assert out.iloc[0]["end"] == pd.Timestamp("2024-03-31") and out.iloc[0]["concept"] == "Revenues"
    assert xbrl.parse_frame({}, "Revenues").empty


def test_the_fourth_quarter_is_the_year_minus_the_three_reported_quarters():
    q = xbrl.quarterly_revenue(_facts(_YEAR_2023)).set_index("end")
    assert list(q.index) == list(
        pd.to_datetime(["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31"])
    )
    assert q.loc["2023-12-31", "revenue"] == pytest.approx(130.0)
    assert bool(q.loc["2023-12-31", "derived"]) and not bool(q.loc["2023-09-30", "derived"])


def test_a_reported_fourth_quarter_is_not_derived_again_and_a_short_year_derives_nothing():
    rows = [*_YEAR_2023, (1, "2023-10-01", "2023-12-31", 131.0)]
    q = xbrl.quarterly_revenue(_facts(rows)).set_index("end")
    assert q.loc["2023-12-31", "revenue"] == 131.0 and len(q) == 4
    two = xbrl.quarterly_revenue(_facts(_YEAR_2023[1:]))  # only two quarters and the year
    assert len(two) == 2


def test_a_fiscal_year_that_is_not_the_calendar_year_uses_its_own_dates():
    rows = [
        (5, "2023-02-01", "2023-04-30", 10.0),
        (5, "2023-05-01", "2023-07-31", 12.0),
        (5, "2023-08-01", "2023-10-31", 14.0),
        (5, "2023-02-01", "2024-01-31", 52.0),
    ]
    q = xbrl.quarterly_revenue(_facts(rows)).set_index("end")
    assert q.loc["2024-01-31", "revenue"] == pytest.approx(16.0)


def test_one_concept_per_company_the_one_it_reported_most():
    """A bank's contract revenue is a slice of its revenue: mixing the two would invent growth."""
    rows = [
        (9, "2023-01-01", "2023-03-31", 100.0, "Revenues"),
        (9, "2023-04-01", "2023-06-30", 100.0, "Revenues"),
        (
            9,
            "2023-04-01",
            "2023-06-30",
            20.0,
            "RevenueFromContractWithCustomerExcludingAssessedTax",
        ),
    ]
    q = xbrl.quarterly_revenue(_facts(rows))
    assert list(q["revenue"]) == [100.0, 100.0]


def test_growth_is_year_on_year_and_known_only_after_the_filing_deadline():
    g = xbrl.yoy_growth(xbrl.quarterly_revenue(_facts([*_YEAR_2023, *_YEAR_2024]))).set_index("end")
    assert g.loc["2024-03-31", "growth"] == pytest.approx(0.5)
    assert g.loc["2024-06-30", "growth"] == pytest.approx(0.1)
    assert g.loc["2024-09-30", "growth"] == pytest.approx(0.0)
    assert g.loc["2024-12-31", "growth"] == pytest.approx(130.0 / 130.0 - 1)
    lag_q = pd.Timedelta(days=xbrl.QUARTER_LAG_DAYS)
    assert g.loc["2024-03-31", "available"] == pd.Timestamp("2024-03-31") + lag_q
    # a derived fourth quarter waits for the annual report
    assert g.loc["2024-12-31", "available"] == pd.Timestamp("2024-12-31") + pd.Timedelta(
        days=xbrl.ANNUAL_LAG_DAYS
    )
    assert "2023-03-31" not in g.index.astype(str)  # nothing a year earlier to compare with


def test_growth_needs_a_positive_base():
    rows = [(1, "2023-01-01", "2023-03-31", 0.0), (1, "2024-01-01", "2024-03-31", 50.0)]
    assert xbrl.yoy_growth(xbrl.quarterly_revenue(_facts(rows))).empty


def test_load_frames_caches_each_frame_and_skips_one_that_does_not_exist(tmp_path):
    asked = []

    def fetch(url, contact):
        asked.append(url)
        if "CY2024Q4" in url or url.endswith("CY2024.json"):
            raise ConnectionError("SEC answered 404")  # not published yet
        return json.dumps(
            {"data": [{"cik": 1, "start": "2024-01-01", "end": "2024-03-31", "val": 10}]}
        ).encode()

    kw = dict(cache_dir=tmp_path, fetch=fetch, contact="Test t@example.com", pause=0)
    out = xbrl.load_frames(("Revenues",), 2024, 2024, today="2026-11-14", **kw)
    assert len(asked) == 5 and len(out) == 3 and set(out["concept"]) == {"Revenues"}
    xbrl.load_frames(("Revenues",), 2024, 2024, today="2026-11-15", **kw)
    assert len(asked) == 7  # the three that answered are cached; the missing two are asked again
    assert xbrl.load_frames(("Revenues",), 2024, 2024, contact=None, cache_dir=tmp_path) is None
