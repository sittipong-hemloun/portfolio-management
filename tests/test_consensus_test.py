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


def test_matched_keeps_only_cells_both_signals_have():
    a = pd.DataFrame({"F": [0.1, np.nan, 0.3], "G": [0.2, 0.1, np.nan]})
    b = pd.DataFrame({"F": [0.0, 0.5, np.nan], "G": [np.nan, 0.4, 0.2]})
    ma, mb = ct.matched(a, b)
    assert ma.notna().sum().sum() == 2 and (ma.notna() == mb.notna()).all().all()


def _synthetic(shuffle: bool, seed: int = 7):
    rng = np.random.default_rng(seed)
    n = 20
    g = np.arange(n) / n - 0.25
    days = pd.bdate_range("2021-06-30", "2026-12-31")
    drift = 0.0004 * (1 + 4 * g)
    closes = pd.DataFrame(
        100 * np.exp(np.cumsum(drift + rng.normal(0, 0.01, (len(days), n)), axis=0)),
        index=days,
        columns=[f"F{i}" for i in range(n)],
    )
    if shuffle:
        g = rng.permutation(g)
    dates = pd.date_range("2021-06-30", "2026-06-30", freq="ME")
    panel = pd.DataFrame(np.tile(g, (len(dates), 1)), index=dates, columns=closes.columns)
    return panel, closes


def test_end_to_end_growth_that_drives_returns_ranks_positive_and_noise_does_not():
    import business_test as bt

    panel, closes = _synthetic(shuffle=False)
    res = bt.business_test(
        {"cons_growth_wt": panel}, closes, signals=("cons_growth_wt",), gate_signal="cons_growth_wt"
    )
    row = res["summary"].query("signal == 'cons_growth_wt' and horizon == '3m'").iloc[0].to_dict()
    assert row["mean_ic"] > 0.2 and ct.verdict(row) == "evidence"
    # One permutation of 20 funds can line up with the drifts by chance (single-draw IC
    # about +-0.17), so the noise case averages the IC over several independent shuffles.
    ics = []
    for seed in range(10):
        panel, closes = _synthetic(shuffle=True, seed=seed)
        res = bt.business_test({"cons_growth_wt": panel}, closes, signals=("cons_growth_wt",))
        ics.append(res["summary"].query("horizon == '3m'").iloc[0]["mean_ic"])
    assert abs(float(np.mean(ics))) < 0.15


def _summary(**kw):
    base = {"signal": "cons_growth_wt", "horizon": "3m", "n_periods": 10, "mean_ic": 0.05}
    base.update(t_ic=1.4, ic_first_half=0.1, ic_second_half=0.0)
    return pd.DataFrame([{**base, **kw}])


def test_report_states_the_verdict_and_the_locked_rule():
    res = {"summary": _summary(), "gate": pd.DataFrame()}
    matched_res = {"summary": _summary()}
    info = {"funds": 3, "first": "2021-06-30", "last": "2026-06-30"}
    md = ct.consensus_test_md(res, matched_res, info)
    assert "## Verdict" in md and "inconclusive" in md and "t_ic >= 2" in md
    assert "Matched fund-days" in md and "12 months" in md and "## Coverage" in md
    for phrase in ("Survivorship", "Symbol renames", "non-US-ticker", "CC BY-SA"):
        assert phrase in md


def test_report_survives_an_empty_matched_comparison_and_files_are_written(tmp_path):
    res = {"summary": _summary(), "gate": pd.DataFrame(), "periods": pd.DataFrame()}
    empty = {"summary": pd.DataFrame(), "gate": pd.DataFrame()}
    md = ct.consensus_test_md(res, empty, {"funds": 1})
    assert "No fund-day had both signals." in md
    panel = {"cons_growth_wt": pd.DataFrame(), "cov": pd.DataFrame()}
    ct._write(tmp_path / "ct", res, empty, panel, md, {"a": 1})
    assert (tmp_path / "ct_matched.csv").exists() and (tmp_path / "ct.md").exists()


def test_a_month_without_a_quarter_earlier_snapshot_keeps_its_growth_snapshot():
    dates = pd.DatetimeIndex(["2021-06-30", "2021-12-31"])
    plan = ct._plan_snapshots(dates, lambda s: s >= D("2021-05-02"))
    assert plan[D("2021-06-30")][0] == D("2021-06-27")
    assert plan[D("2021-06-30")][1] is None
    assert plan[D("2021-12-31")][1] is not None
    plan = ct._plan_snapshots(dates, lambda s: False)
    assert plan == {}


def test_no_readable_snapshot_exits_with_the_first_probe_error(monkeypatch):
    import dolthub

    def boom(day, **kw):
        raise dolthub.DoltError("SSL: CERTIFICATE_VERIFY_FAILED")

    monkeypatch.setattr(dolthub, "has_snapshot", boom)
    prober = ct._Prober(0)
    plan = ct._plan_snapshots(pd.DatetimeIndex(["2022-06-30"]), prober)
    assert plan == {} and prober.failed
    with pytest.raises(SystemExit) as e:
        ct._require_snapshots(plan, prober)
    assert "CERTIFICATE_VERIFY_FAILED" in str(e.value)


def test_empty_consensus_rows_exit_and_quote_the_failed_dates():
    with pytest.raises(SystemExit) as e:
        ct._require_data(pd.DataFrame(), {D("2022-01-02"): ["A"], D("2022-01-09"): ["B"]})
    assert "2 snapshot date" in str(e.value) and "2022-01-02" in str(e.value)
    ct._require_data(pd.DataFrame({"x": [1]}), {})


def test_partial_data_warning_sits_under_the_verdict_and_limits_are_stated():
    res = {"summary": _summary(), "gate": pd.DataFrame()}
    ok = ct.consensus_test_md(res, {"summary": _summary()}, {"funds": 1})
    assert "Partial data" not in ok
    bad = ct.consensus_test_md(res, {"summary": _summary()}, {"probe_failed": [D("2022-01-02")]})
    assert bad.index("Partial data") < bad.index("## 1.")
    assert "Partial data" in ct.consensus_test_md(
        res, {"summary": _summary()}, {"failed_symbols": {D("2022-01-02"): ["A"]}}
    )
    assert "exploratory" in ok and "not edited later" in ok
    assert "5.5 years" in ok and "4.5" not in ok


def test_cli_refuses_an_as_of_before_the_window():
    with pytest.raises(SystemExit) as e:
        ct.main(["--as-of", "2021-05-15"])
    assert "2021-06-30" in str(e.value)
