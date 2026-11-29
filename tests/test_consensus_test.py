"""Consensus test: snapshots to per-holding and per-fund signals. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import consensus_test as ct

D = pd.Timestamp


def test_growth_table_is_consensus_over_year_ago_and_dated_by_the_lag():
    rows = pd.DataFrame(
        [
            {
                "date": D("2023-06-04"),
                "act_symbol": "NVDA",
                "period": "Next Year",
                "period_end_date": D("2025-01-31"),
                "consensus": 60.0,
                "year_ago": 30.0,
            },
            {
                "date": D("2023-06-04"),
                "act_symbol": "ZZ",
                "period": "Next Year",
                "period_end_date": D("2024-12-31"),
                "consensus": 5.0,
                "year_ago": 0.0,
            },
            {
                "date": D("2023-06-04"),
                "act_symbol": "NVDA",
                "period": "Current Year",
                "period_end_date": D("2024-01-31"),
                "consensus": 30.0,
                "year_ago": 25.0,
            },
        ]
    )
    t = ct.growth_table(rows)
    assert t.to_dict("records") == [
        {"key": "NVDA", "end": D("2023-06-04"), "available": D("2023-06-06"), "growth": 1.0}
    ]


def test_a_snapshot_one_day_before_is_not_used_but_two_days_is():
    def ok(s):
        return True

    assert ct.pick_snapshot(D("2023-06-05"), ok) == D("2023-05-28")
    assert ct.pick_snapshot(D("2023-06-06"), ok) == D("2023-06-04")


def test_snapshots_before_the_point_in_time_start_are_never_picked():
    assert ct.pick_snapshot(D("2021-05-03"), lambda s: True) is None


def test_a_missing_sunday_falls_back_up_to_three_weeks_then_gives_none():
    have = {D("2023-05-14")}
    assert ct.pick_snapshot(D("2023-06-06"), have.__contains__) == D("2023-05-14")
    assert ct.pick_snapshot(D("2023-06-06"), set().__contains__) is None
    assert ct.pick_snapshot(D("2023-06-06"), {D("2023-05-07")}.__contains__) is None


def test_fiscal_roll_does_not_create_a_false_up_and_uses_the_nearer_year():
    then = pd.DataFrame(
        [
            {
                "act_symbol": "AAA",
                "period": "Current Year",
                "period_end_date": D("2025-12-31"),
                "consensus": 4.0,
            },
            {
                "act_symbol": "AAA",
                "period": "Next Year",
                "period_end_date": D("2026-12-31"),
                "consensus": 5.0,
            },
        ]
    )
    now = pd.DataFrame(
        [
            {
                "act_symbol": "AAA",
                "period": "Current Year",
                "period_end_date": D("2026-12-31"),
                "consensus": 4.8,
            },
            {
                "act_symbol": "AAA",
                "period": "Next Year",
                "period_end_date": D("2027-12-31"),
                "consensus": 6.0,
            },
        ]
    )
    out = ct.eps_up(now, then).set_index("key")
    assert not out.loc["AAA", "up"]
    assert out.loc["AAA", "nearer"]


def test_eps_up_without_a_common_period_gives_no_answer():
    then = pd.DataFrame(
        [
            {
                "act_symbol": "AAA",
                "period": "Next Year",
                "period_end_date": D("2024-12-31"),
                "consensus": 5.0,
            }
        ]
    )
    now = pd.DataFrame(
        [
            {
                "act_symbol": "AAA",
                "period": "Next Year",
                "period_end_date": D("2027-12-31"),
                "consensus": 6.0,
            }
        ]
    )
    assert ct.eps_up(now, then).empty


def test_share_class_spellings_all_map_to_one_holding():
    q = ct.query_symbols(["BRK/B", "NVDA"])
    assert {"BRK-B", "BRK.B", "BRK", "NVDA"} <= set(q) and q["BRK.B"] == "BRK"
    rows = pd.DataFrame(
        [
            {
                "date": D("2023-06-04"),
                "act_symbol": s,
                "period": "Next Year",
                "period_end_date": D("2023-12-31"),
                "consensus": 110.0,
                "year_ago": 100.0,
            }
            for s in ("BRK.B", "BRK.A")
        ]
    )
    assert len(ct.growth_table(rows)) == 1


def test_share_up_is_weighted_over_holdings_with_an_answer_and_unknown_when_thin():
    held = [
        {"cusip": "A", "weight": 0.5},
        {"cusip": "B", "weight": 0.3},
        {"cusip": "C", "weight": 0.2},
    ]
    out = ct.share_up(held, {"A": "AAA", "B": "BBB", "C": None}, {"AAA": True, "BBB": False}, 0.5)
    assert out["share"] == pytest.approx(0.5 / 0.8) and out["cov"] == pytest.approx(0.8)
    thin = ct.share_up(held, {"A": "AAA", "B": None, "C": None}, {"AAA": True}, 0.6)
    assert np.isnan(thin["share"])


def test_eps_panel_is_nan_for_a_month_without_revisions_and_counts_nearer_weight():
    d1, d2 = D("2023-06-30"), D("2023-07-31")
    hist = {
        "F1": [
            {
                "filed": "2023-01-01",
                "report_date": "2022-12-31",
                "holdings": [{"cusip": "A", "weight": 0.6}, {"cusip": "B", "weight": 0.4}],
            }
        ],
        "F2": [
            {
                "filed": "2023-01-01",
                "report_date": "2022-12-31",
                "holdings": [{"cusip": "A", "weight": 1.0}],
            }
        ],
    }
    sym = {"A": "AAA", "B": "BBB"}
    rev = {
        d1: pd.DataFrame(
            [
                {"key": "AAA", "up": True, "nearer": False},
                {"key": "BBB", "up": False, "nearer": True},
            ]
        )
    }
    out = ct.eps_panel(hist, sym, rev, pd.DatetimeIndex([d1, d2]))
    assert out["eps_up_share"].loc[d1, "F1"] == pytest.approx(0.6)
    assert out["eps_up_share"].loc[d1, "F2"] == pytest.approx(1.0)
    assert out["nearer_share"].loc[d1, "F1"] == pytest.approx(0.4)
    assert out["nearer_share"].loc[d1, "F2"] == pytest.approx(0.0)
    assert out["eps_cov"].loc[d1, "F1"] == pytest.approx(1.0)
    for k in out:
        assert out[k].loc[d2].isna().all()


@pytest.mark.parametrize(
    "row, want",
    [
        (
            {
                "n_periods": 21,
                "mean_ic": 0.15,
                "t_ic": 2.3,
                "ic_first_half": 0.1,
                "ic_second_half": 0.2,
            },
            "evidence",
        ),
        (
            {
                "n_periods": 21,
                "mean_ic": 0.05,
                "t_ic": 0.8,
                "ic_first_half": 0.1,
                "ic_second_half": 0.0,
            },
            "no evidence",
        ),
        (
            {
                "n_periods": 21,
                "mean_ic": 0.10,
                "t_ic": 2.5,
                "ic_first_half": 0.2,
                "ic_second_half": -0.01,
            },
            "no evidence",
        ),
        (
            {
                "n_periods": 21,
                "mean_ic": 0.08,
                "t_ic": 1.5,
                "ic_first_half": 0.1,
                "ic_second_half": 0.06,
            },
            "inconclusive",
        ),
        ({"n_periods": 1, "mean_ic": 0.3, "t_ic": float("nan")}, "not tested"),
        (None, "not tested"),
    ],
)
def test_verdict_follows_the_locked_rule(row, want):
    assert ct.verdict(row) == want


def _eps(rows):
    return pd.DataFrame(
        [
            {"act_symbol": s, "period": p, "period_end_date": D(e), "consensus": c}
            for s, p, e, c in rows
        ]
    )


def test_eps_up_never_compares_different_share_classes():
    now = _eps([("BRK.B", "Next Year", "2026-12-31", 10.0)])
    then = _eps([("BRK.A", "Next Year", "2026-12-31", 15000.0)])
    assert ct.eps_up(now, then).empty


def test_eps_up_uses_the_class_present_on_both_sides():
    now = _eps(
        [("BRK.A", "Next Year", "2026-12-31", 14000.0), ("BRK.B", "Next Year", "2026-12-31", 11.0)]
    )
    then = _eps([("BRK.B", "Next Year", "2026-12-31", 10.0)])
    out = ct.eps_up(now, then)
    assert out.to_dict("records") == [{"key": "BRK", "up": True, "nearer": False}]


def test_eps_up_skips_missing_consensus_and_survives_empty_frames():
    now = _eps([("AAA", "Next Year", "2026-12-31", None), ("BBB", "Next Year", "2026-12-31", 2.0)])
    then = _eps(
        [("AAA", "Next Year", "2026-12-31", 1.0), ("BBB", "Next Year", "2026-12-31", float("nan"))]
    )
    assert ct.eps_up(now, then).empty
    for a, b in ((pd.DataFrame(), then), (now, pd.DataFrame()), (pd.DataFrame(), pd.DataFrame())):
        out = ct.eps_up(a, b)
        assert out.empty and list(out.columns) == ["key", "up", "nearer"]
