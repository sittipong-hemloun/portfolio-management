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


# --- one company from companyfacts, with the day each figure was filed ----------------

_YEAR_10K_FILED = "2017-10-12"
_THREE_Q_VALS = [3_000e6, 4_648e6, 4_800e6]
_YEAR_VAL = 18_000e6
_REV_2018Q2 = 7_351e6


def _fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


def _company_doc():
    old = [  # SalesRevenueNet, fiscal 2017
        _fact("2016-09-02", "2016-12-01", _THREE_Q_VALS[0], "2016-12-22"),
        _fact("2016-12-02", "2017-03-02", _THREE_Q_VALS[1], "2017-03-29"),
        _fact("2017-03-03", "2017-06-01", _THREE_Q_VALS[2], "2017-06-30"),
        _fact("2016-09-02", "2017-08-31", _YEAR_VAL, _YEAR_10K_FILED, "10-K"),
        # the March 2017 quarter again, in the next year's 10-Q, restated
        _fact("2016-12-02", "2017-03-02", 4_700e6, "2018-03-28"),
        {"end": "2017-08-31", "val": 1.0, "filed": "2017-10-12"},  # instant fact: no start
    ]
    new = [  # RevenueFromContract..., fiscal 2018
        _fact("2017-12-01", "2018-03-01", _REV_2018Q2, "2018-03-28"),
        _fact("2016-12-02", "2017-03-02", 4_700e6, "2018-03-28"),  # comparative
    ]
    gaap = {
        "SalesRevenueNet": {"units": {"USD": old}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": new}},
    }
    return {"facts": {"us-gaap": gaap}}


DOC = _company_doc()


def test_company_revenue_joins_concepts_and_keeps_the_first_filing():
    q = xbrl.company_quarterly_revenue(DOC)
    assert set(q["end"].dt.year) >= {2016, 2017, 2018}
    row = q[q["end"] == "2017-03-02"].iloc[0]
    assert row["revenue"] == 4_648e6 and row["filed"] == pd.Timestamp("2017-03-29")
    assert len(q[q["end"] == "2017-03-02"]) == 1


def test_company_q4_is_the_year_minus_three_quarters_known_at_the_10k():
    q = xbrl.company_quarterly_revenue(DOC)
    q4 = q[q["derived"]].iloc[0]
    assert q4["revenue"] == pytest.approx(_YEAR_VAL - sum(_THREE_Q_VALS))
    assert q4["filed"] == pd.Timestamp(_YEAR_10K_FILED)


def test_company_growth_is_known_on_its_filing_date():
    g = xbrl.company_revenue_growth(xbrl.company_quarterly_revenue(DOC))
    r = g[g["end"] == "2018-03-01"].iloc[0]
    assert r["growth"] == pytest.approx(_REV_2018Q2 / 4_648e6 - 1)
    assert r["available"] == pd.Timestamp("2018-03-28")
    assert list(g.columns) == ["end", "growth", "available", "days", "prior_days"]
    assert (r["days"], r["prior_days"]) == (
        91,
        91,
    )  # 2017-12-01..2018-03-01 vs 2016-12-02..2017-03-02


def test_company_functions_accept_an_empty_doc():
    q = xbrl.company_quarterly_revenue({})
    assert q.empty and list(q.columns) == ["end", "revenue", "filed", "derived", "days"]
    g = xbrl.company_revenue_growth(q)
    assert g.empty and list(g.columns) == ["end", "growth", "available", "days", "prior_days"]


def _fiscal_year(start, ends, year_val, q_vals, filed_year):
    """Three reported quarters and the fiscal year that holds them (Q4 is derived)."""
    starts = [start, *(str(pd.Timestamp(e) + pd.Timedelta(days=1))[:10] for e in ends[:2])]
    rows = [_fact(s, e, v, e) for s, e, v in zip(starts, ends[:3], q_vals, strict=True)]
    return [*rows, _fact(start, ends[3], year_val, filed_year, "10-K")]


def test_a_53_week_year_gives_a_longer_derived_q4_and_says_so():
    # FY A: 364 days, four 91-day quarters; FY B: 371 days, Q4 98 days (a 53-week year)
    a = _fiscal_year("2024-08-30", ["2024-11-28", "2025-02-27", "2025-05-29", "2025-08-28"],
                     400.0, [100.0, 100.0, 100.0], "2025-10-03")  # fmt: skip
    b = _fiscal_year("2025-08-29", ["2025-11-27", "2026-02-26", "2026-05-28", "2026-09-03"],
                     498.0, [100.0, 100.0, 100.0], "2026-10-09")  # fmt: skip
    doc = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": a + b}}}}}
    q = xbrl.company_quarterly_revenue(doc)
    q4 = q[q["end"] == "2026-09-03"].iloc[0]
    assert bool(q4["derived"]) and q4["days"] == 98 and q4["revenue"] == pytest.approx(198.0)
    assert list(q[~q["derived"]]["days"]) == [91] * 6
    g = xbrl.company_revenue_growth(q).set_index("end")
    assert (g.loc["2026-09-03", "days"], g.loc["2026-09-03", "prior_days"]) == (98, 91)
    assert g.loc["2026-05-28", "days"] == g.loc["2026-05-28", "prior_days"] == 91


def test_load_company_facts_needs_a_contact_and_caches(tmp_path):
    assert xbrl.load_company_facts(723125, contact=None, cache_dir=tmp_path) is None
    calls = []

    def fetch(url, contact):
        calls.append(url)
        return json.dumps(DOC).encode()

    a = xbrl.load_company_facts(
        723125, fetch=fetch, contact="x y@z", cache_dir=tmp_path, today="2026-11-15"
    )
    b = xbrl.load_company_facts(
        723125, fetch=fetch, contact="x y@z", cache_dir=tmp_path, today="2026-11-20"
    )
    assert a == b and len(calls) == 1 and "CIK0000723125" in calls[0]
    xbrl.load_company_facts(
        723125, fetch=fetch, contact="x y@z", cache_dir=tmp_path, today="2026-12-30"
    )
    assert len(calls) == 2  # older than max_age_days: asked again
