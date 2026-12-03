"""Rating test: FMP monthly rating counts to per-holding and per-fund signals. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import analyst_trends as at
import business_test as bt
import fmp
import rating_test as rt

D = pd.Timestamp


def _row(period, strong_buy=0, buy=0, hold=0, sell=0, strong_sell=0):
    """One month in `fmp.grades_historical`'s shape."""
    counts = (strong_buy, buy, hold, sell, strong_sell)
    return {"period": period, **dict(zip(at.WEIGHTS, map(float, counts), strict=True))}


def _months(first, last, **counts):
    return [_row(f"{p}-01", **counts) for p in pd.period_range(first, last, freq="M").astype(str)]


def _trend(rows, day):
    (periods, prepared), = rt.prepare({"X": rows}).values()  # fmt: skip
    return rt.trend_on(periods, prepared, D(day))


# ---- one company on one day


def test_the_month_containing_the_test_day_is_never_read():
    rows = _months("2023-01", "2023-05", buy=10) + [_row("2023-06-01", strong_buy=10)]
    t = _trend(rows, "2023-06-01")
    assert t["period"] == "2023-05-01" and t["score"] == 4.0 and t["chg_3m"] == 0.0
    assert _trend(rows, "2023-07-01")["period"] == "2023-06-01"


def test_the_newest_month_must_be_the_one_just_ended():
    rows = _months("2023-01", "2023-04", buy=10)
    assert _trend(rows, "2023-05-01") is not None
    assert _trend(rows, "2023-06-01") is None  # a history that stopped lends nothing
    assert _trend(rows + [_row("2023-05-01")], "2023-06-01") is None  # no analysts in May


def test_the_comparison_month_is_75_to_120_days_back():
    now = _row("2023-05-01", strong_buy=10)
    jan = _row("2023-01-01", hold=10)  # 120 days before May
    mar = _row("2023-03-01", sell=10)  # 61 days: too recent to be "three months"
    t = _trend([jan, mar, now], "2023-06-01")
    assert t["chg_3m"] == pytest.approx(5.0 - 3.0)  # January, not March
    t = _trend([mar, now], "2023-06-01")
    assert t["score"] == 5.0 and t["chg_3m"] is None  # unknown, not zero


@pytest.mark.parametrize(
    ("before_gap", "chg"),
    [
        ("2020-07", None),  # Aug-Nov missing: 2020-07 is 153 days before 2020-12
        ("2020-09", -1.0),  # Oct-Nov missing: 2020-09 is 91 days back, used
    ],
)
def test_the_2020_gap_never_stretches_three_months_to_five(before_gap, chg):
    rows = _months("2020-01", before_gap, strong_buy=10) + _months("2020-12", "2021-01", buy=10)
    assert _trend(rows, "2020-11-01") is None  # October missing: nothing that day
    t = _trend(rows, "2021-01-01")
    assert t["period"] == "2020-12-01" and t["chg_3m"] == chg


def test_a_months_long_gap_like_wdays_gives_nothing_then_no_change():
    rows = _months("2023-01", "2023-08", buy=10) + _months("2024-02", "2024-03", strong_buy=10)
    assert _trend(rows, "2023-12-01") is None  # newest is August, not November
    t = _trend(rows, "2024-03-01")
    assert t["score"] == 5.0 and t["chg_3m"] is None  # August is 184 days back
    assert _trend(rows, "2024-04-01")["chg_3m"] is None


def test_symbol_trend_without_max_days_is_unchanged_for_the_pack():
    rows = [_row("2020-07-01", hold=10), _row("2020-12-01", strong_buy=10)]
    assert at.symbol_trend(rows)["chg_3m"] == pytest.approx(2.0)
    assert at.symbol_trend(rows, max_days=120)["chg_3m"] is None
    assert at.symbol_trend(rows, max_days=160)["chg_3m"] == pytest.approx(2.0)


def test_prepare_keys_by_root_and_drops_empty_histories():
    got = rt.prepare({"BRK-B": [_row("2023-01-01", buy=1)], "BRK-A": [], "ZZ": None})
    assert list(got) == ["BRK"]


# ---- one fund on one day


def _held(*weights):
    return [{"cusip": f"C{i}", "weight": w} for i, w in enumerate(weights)]


def test_a_large_change_is_not_clipped():
    trends = {"AAA": {"period": "2023-05-01", "score": 3.5, "chg_3m": -1.5, "n_analysts": 4}}
    got = rt.fund_day(_held(1.0), {"C0": "AAA"}, trends)
    assert got["fmp_rec_chg_3m_wt"] == pytest.approx(-1.5)
    assert got["fmp_rec_down_share"] == 1.0 and got["fmp_rec_up_share"] == 0.0


def test_thin_coverage_is_unknown_not_zero():
    trends = {"AAA": {"period": "2023-05-01", "score": 4.0, "chg_3m": 0.5, "n_analysts": 9}}
    sym_of = {"C0": "AAA", "C1": None}  # C1 has no US listing
    got = rt.fund_day(_held(0.4, 0.6), sym_of, trends, min_cov=0.5)
    assert got["cov"] == pytest.approx(0.4) and got["n"] == 1
    assert all(np.isnan(got[k]) for k in rt.SIGNALS)
    got = rt.fund_day(_held(0.6, 0.4), sym_of, trends, min_cov=0.5)
    assert got["fmp_rec_chg_3m_wt"] == pytest.approx(0.5)


def test_score_without_a_change_counts_for_the_level_only():
    trends = {
        "AAA": {"period": "2023-05-01", "score": 4.0, "chg_3m": None, "n_analysts": 9},
        "BBB": {"period": "2023-05-01", "score": 3.0, "chg_3m": 0.2, "n_analysts": 9},
    }
    got = rt.fund_day(_held(0.7, 0.3), {"C0": "AAA", "C1": "BBB"}, trends, min_cov=0.5)
    assert np.isnan(got["fmp_rec_chg_3m_wt"]) and got["cov"] == pytest.approx(0.3)
    assert got["fmp_rec_score_wt"] == pytest.approx(0.7 * 4.0 + 0.3 * 3.0)


# ---- the same figure as the pack


def _grades_api(period, strong_buy, buy, hold, sell=0):
    return {
        "date": period,
        "analystRatingsStrongBuy": strong_buy,
        "analystRatingsBuy": buy,
        "analystRatingsHold": hold,
        "analystRatingsSell": sell,
        "analystRatingsStrongSell": 0,
    }


def _api_history(seed):
    rng = np.random.default_rng(seed)
    months = pd.period_range("2026-01", "2026-12", freq="M").astype(str)[::-1]
    return [_grades_api(f"{m}-01", *map(int, rng.integers(0, 12, size=4))) for m in months]


API = {"NVDA": _api_history(1), "TSM": _api_history(2), "AMD": _api_history(3)}


def _server(history=API):
    def fetch(endpoint, params, key):
        assert endpoint == "grades-historical"
        return 200, history.get(params["symbol"], [])

    return fetch


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(fmp.KEY_ENV, "test-key")


def test_panel_value_is_the_packs_fmp_rec_figures_on_gap_free_data(key):
    fetch = _server()
    cons = pd.DataFrame(
        {"etf": ["SMH"] * 3, "symbol": ["NVDA", "TSM", "AMD"], "weight": [0.2, 0.1, 0.05]}
    )
    pack = fmp.pack_ratings(cons, as_of="2026-11-15", fetch=fetch).loc["SMH"]
    ratings, outcome = rt.gather_ratings(["NVDA", "TSM", "AMD"], fetch=fetch)
    assert outcome["rows"] == ["NVDA", "TSM", "AMD"]
    history = [
        {"filed": "2026-09-01", "report_date": "2026-07-31", "holdings": _held(0.2, 0.1, 0.05)}
    ]
    sym_of = {"C0": "NVDA", "C1": "TSM", "C2": "AMD"}
    dates = pd.DatetimeIndex([D("2026-11-01")])
    panel = rt.rating_panel({"SMH": history}, sym_of, rt.prepare(ratings), dates)
    for col in rt.SIGNALS:
        assert panel[col].loc[dates[0], "SMH"] == pytest.approx(pack[col]), col
    assert panel["cov"].loc[dates[0], "SMH"] == pytest.approx(1.0)


def test_panel_is_nan_before_a_fund_files_and_on_days_without_the_last_month(key):
    history = [{"filed": "2026-06-15", "report_date": "2026-04-30", "holdings": _held(1.0)}]
    rows = [r for r in API["NVDA"] if r["date"] != "2026-09-01"]
    ratings, _ = rt.gather_ratings(["NVDA"], fetch=_server({"NVDA": rows}))
    dates = pd.date_range("2026-06-01", "2026-11-01", freq="MS")
    panel = rt.rating_panel({"F": history}, {"C0": "NVDA"}, rt.prepare(ratings), dates)
    s = panel["fmp_rec_score_wt"]["F"]
    assert np.isnan(s[D("2026-06-01")])  # no filing yet
    assert s[D("2026-07-01")] == pytest.approx(at.score(rt.prepare(ratings)["NVDA"][1][5]))
    assert np.isnan(s[D("2026-10-01")])  # September (the month just ended) is missing
    assert np.isfinite(s[D("2026-11-01")])


# ---- what FMP answered


def test_each_symbol_is_classed_by_what_fmp_answered(key, tmp_path):
    def fetch(endpoint, params, key):
        sym = params["symbol"]
        if sym == "BOOM":
            raise ConnectionError("down")
        return {
            "NVDA": (200, API["NVDA"]),
            "NEW": (200, []),
            "OTC": (402, "Restricted Endpoint"),
            "ERR": (200, {"Error Message": "bad"}),
        }[sym]

    _, out = rt.gather_ratings(
        ["NVDA", "NEW", "OTC", "ERR", "BOOM"], fetch=fetch, cache_dir=tmp_path
    )
    assert out == {
        "rows": ["NVDA"],
        "empty": ["NEW"],
        "gated": ["OTC"],
        "failed": ["ERR", "BOOM"],
    }
    calls = []

    def count(endpoint, params, key):
        calls.append(params["symbol"])
        return 500, "x"

    _, again = rt.gather_ratings(["OTC"], fetch=count, cache_dir=tmp_path)
    assert again["gated"] == ["OTC"] and calls == []  # a kept 402 is not asked again


def test_symbols_after_calls_stop_are_failed_not_gated(key, capsys):
    def refused(endpoint, params, key):
        return 401, {"Error Message": "Invalid API KEY"}

    _, out = rt.gather_ratings(["AAA", "BBB"], fetch=refused)
    assert out["failed"] == ["AAA", "BBB"] and not out["gated"]


def test_no_key_means_every_symbol_failed_and_no_answer_exits():
    ratings, out = rt.gather_ratings(["AAA"], fetch=_server())
    assert ratings == {} and out["failed"] == ["AAA"]
    with pytest.raises(SystemExit) as e:
        rt.require_answers(out)
    assert "failed 1" in str(e.value) and fmp.KEY_ENV in str(e.value)
    rt.require_answers({"rows": ["NVDA"]})


def test_us_symbols_keep_us_listings_only():
    got = rt.us_symbols({"C0": "BRK-B", "C1": None, "C2": "ASML.AS", "C3": "NVDA"})
    assert got == {"C0": "BRK-B", "C1": None, "C2": None, "C3": "NVDA"}


# ---- end to end and the report


def _synthetic(shuffle, seed=0, n=20):
    """Funds whose daily drift follows a fixed signal (or a shuffled copy of it)."""
    rng = np.random.default_rng(seed)
    sig = np.linspace(-0.5, 0.5, n)
    days = pd.bdate_range("2019-05-01", "2026-11-30")
    drift = sig * 0.002
    noise = rng.normal(0, 0.01, size=(len(days), n))
    closes = pd.DataFrame(
        100 * np.exp(np.cumsum(drift + noise, axis=0)),
        index=days,
        columns=[f"F{i}" for i in range(n)],
    )
    if shuffle:
        sig = rng.permutation(sig)
    dates = pd.date_range("2019-05-01", "2026-11-01", freq="MS")
    panel = pd.DataFrame(np.tile(sig, (len(dates), 1)), index=dates, columns=closes.columns)
    return panel, closes


def test_end_to_end_a_change_that_drives_returns_ranks_positive_and_noise_does_not():
    panel, closes = _synthetic(shuffle=False)
    res = bt.business_test(
        {rt.PRIMARY[0]: panel},
        closes,
        horizons=rt.HORIZONS,
        thresholds=rt.SPLIT,
        signals=(rt.PRIMARY[0],),
        gate_signal=rt.PRIMARY[0],
    )
    summary = res["summary"]
    assert set(summary["horizon"]) == {"1m", "3m", "6m", "12m"}
    row = summary.query("horizon == '3m'").iloc[0].to_dict()
    assert row["mean_ic"] > 0.2 and rt.ct.verdict(row) == "evidence"
    assert (res["gate"]["mean_diff"] > 0).all()
    ics = []
    for seed in range(10):
        panel, closes = _synthetic(shuffle=True, seed=seed)
        res = bt.business_test({rt.PRIMARY[0]: panel}, closes, signals=(rt.PRIMARY[0],))
        ics.append(res["summary"].query("horizon == '3m'").iloc[0]["mean_ic"])
    assert abs(float(np.mean(ics))) < 0.15


def _summary(**kw):
    base = {"signal": rt.PRIMARY[0], "horizon": "3m", "n_periods": 29, "mean_ic": 0.05}
    base.update(t_ic=1.4, ic_first_half=0.1, ic_second_half=0.0)
    return pd.DataFrame([{**base, **kw}])


def test_report_states_the_verdict_rule_and_limits():
    res = {"summary": _summary(), "gate": pd.DataFrame()}
    md = rt.rating_test_md(res, {"funds": 3, "first": "2019-05-01", "last": "2026-12-02"})
    assert "## Verdict" in md and "**inconclusive**" in md and "t_ic >= 2" in md
    assert "2026-12-03-rating-test-design.md" in md and "Partial data" not in md
    for phrase in ("Not a vintage", "month behind the live pack", "Survivorship", "12 months"):
        assert phrase in md
    assert "NEGATIVELY" in md and "exploratory" in md


def test_partial_data_warning_sits_under_the_verdict():
    res = {"summary": _summary(), "gate": pd.DataFrame()}
    info = {"partial": True, "outcome": {"rows": ["A"], "failed": ["B"]}}
    md = rt.rating_test_md(res, info)
    assert md.index("Partial data") < md.index("## 1.")
    assert "rows 1, empty 0, gated 0, failed 1" in md


def test_report_and_files_survive_an_empty_result(tmp_path):
    empty = pd.DataFrame()
    res = {"summary": empty, "gate": empty, "periods": empty}
    md = rt.rating_test_md(res, {})
    assert "**not tested**" in md and "No day had enough funds with a figure." in md
    panel = {rt.PRIMARY[0]: pd.DataFrame(), "cov": pd.DataFrame()}
    rt._write(tmp_path / "rt", res, panel, md, {"a": 1})
    assert (tmp_path / "rt.md").exists() and (tmp_path / "rt_split.csv").exists()


def test_cli_refuses_an_as_of_before_the_window_and_runs_only_with_a_key(key, monkeypatch):
    with pytest.raises(SystemExit) as e:
        rt.main(["--as-of", "2019-04-30"])
    assert "2019-05-01" in str(e.value)
    monkeypatch.delenv(fmp.KEY_ENV)
    with pytest.raises(SystemExit) as e:
        rt.main([])
    assert fmp.KEY_ENV in str(e.value)
