"""Business test: point-in-time look-through revenue growth against forward fund returns. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import business_test as bt

D = pd.Timestamp


def _growth(rows):
    return pd.DataFrame(
        [{"cik": c, "end": D(e), "growth": g, "available": D(a)} for c, e, g, a in rows]
    )


_HELD = [
    {"cusip": "AAA", "weight": 0.4},
    {"cusip": "BBB", "weight": 0.3},
    {"cusip": "CCC", "weight": 0.3},  # no company behind it: not covered
]
_CIK = {"AAA": 1, "BBB": 2}


def test_cik_by_symbol_matches_on_the_symbol_root_and_keeps_the_first_listing():
    doc = {
        "0": {"cik_str": 1067983, "ticker": "BRK-B", "title": "Berkshire"},
        "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"},
        "2": {"cik_str": 999, "ticker": "BRK-A", "title": "Berkshire again"},
    }
    assert bt.cik_by_symbol(doc) == {"BRK": 1067983, "AAPL": 320193}


def test_fund_growth_is_weighted_over_the_holdings_that_have_a_figure():
    out = bt.fund_growth(_HELD, _CIK, {1: 0.5, 2: -0.1})
    assert out["cov"] == pytest.approx(0.7) and out["n"] == 2
    assert out["growth_wt"] == pytest.approx((0.4 * 0.5 + 0.3 * -0.1) / 0.7)
    assert out["growth_med"] == pytest.approx(0.5)  # the heavier half of the covered weight


def test_fund_growth_is_unknown_below_the_coverage_floor_and_clips_a_tiny_base():
    thin = bt.fund_growth(_HELD, _CIK, {1: 0.5})  # 40% of the weight read
    assert np.isnan(thin["growth_wt"]) and np.isnan(thin["growth_med"])
    assert thin["cov"] == pytest.approx(0.4)
    wild = bt.fund_growth(_HELD, _CIK, {1: 25.0, 2: 0.0})
    assert wild["growth_wt"] == pytest.approx(0.4 * bt.CLIP[1] / 0.7)


def test_growth_on_a_day_uses_only_figures_already_due_and_not_stale():
    table = _growth(
        [
            (1, "2023-12-31", 0.10, "2024-04-04"),
            (1, "2024-03-31", 0.30, "2024-05-20"),  # not due yet on 2024-05-01
            (2, "2022-12-31", 0.50, "2023-04-05"),  # too old to describe the company now
        ]
    )
    assert bt.growth_on(table, D("2024-05-01")) == {1: 0.10}
    assert bt.growth_on(table, D("2024-05-31")) == {1: 0.30}
    assert bt.growth_on(table, D("2024-01-15")) == {}


def test_holdings_on_a_day_are_the_latest_filing_already_made():
    history = [
        {"report_date": "2023-12-31", "filed": "2024-02-27", "holdings": [{"cusip": "OLD"}]},
        {"report_date": "2024-03-31", "filed": "2024-05-28", "holdings": [{"cusip": "NEW"}]},
    ]
    assert bt.holdings_on(history, D("2024-05-27"))[0]["cusip"] == "OLD"
    assert bt.holdings_on(history, D("2024-05-28"))[0]["cusip"] == "NEW"
    assert bt.holdings_on(history, D("2024-02-01")) is None  # nothing filed yet
    assert bt.holdings_on(history, D("2025-06-30")) is None  # the last filing is too old


def _history(filed, cusips):
    return {
        "report_date": str((D(filed) - pd.Timedelta(days=58)).date()),
        "filed": filed,
        "holdings": [{"cusip": c, "weight": 0.5} for c in cusips],
    }


def test_metric_panel_is_point_in_time_per_fund_and_date():
    histories = {"F1": [_history("2024-02-27", ["AAA", "BBB"])], "F2": None}
    table = _growth([(1, "2023-12-31", 0.2, "2024-04-04"), (2, "2023-12-31", 0.4, "2024-04-04")])
    dates = pd.to_datetime(["2024-01-31", "2024-03-31", "2024-04-30"])
    panel = bt.metric_panel(histories, _CIK, table, dates)
    wt = panel["growth_wt"]
    assert list(wt.columns) == ["F1", "F2"] and wt["F2"].isna().all()
    assert np.isnan(wt.loc["2024-01-31", "F1"])  # nothing filed yet
    assert np.isnan(wt.loc["2024-03-31", "F1"])  # filed, but the revenue is not due yet
    assert wt.loc["2024-04-30", "F1"] == pytest.approx(0.3)
    assert panel["cov"].loc["2024-03-31", "F1"] == 0.0
    assert panel["cov"].loc["2024-04-30", "F1"] == pytest.approx(1.0)


def test_growth_change_compares_with_about_two_quarters_earlier():
    dates = pd.date_range("2024-01-31", periods=8, freq="ME")
    wt = pd.DataFrame({"F1": np.linspace(0.10, 0.24, 8)}, index=dates)
    chg = bt.growth_change(wt)
    assert chg["F1"].iloc[: bt.CHANGE_MONTHS].isna().all()
    assert chg["F1"].iloc[-1] == pytest.approx(0.24 - wt["F1"].iloc[-1 - bt.CHANGE_MONTHS])


def _market(n=260):
    """Six funds: the three with growth above 5% drift up, the other three drift down."""
    days = pd.bdate_range("2024-01-02", periods=n)
    steps = np.arange(n)
    closes = pd.DataFrame(  # each fund a little faster than the one before, as its signal is
        {f"U{i}": 100 * (1.0010 + 0.0001 * i) ** steps for i in range(3)}
        | {f"L{i}": 100 * (0.9990 + 0.0001 * i) ** steps for i in range(3)},
        index=days,
    )
    signal = pd.DataFrame(
        {f"U{i}": 0.10 + 0.01 * i for i in range(3)} | {f"L{i}": 0.01 * i for i in range(3)},
        index=days,
    )
    return signal, closes


def test_gate_split_puts_funds_above_the_threshold_next_to_the_rest():
    signal, closes = _market()
    per = bt.gate_split(signal, closes, bars=63, threshold=0.05)
    assert len(per) == 4 and (per["diff"] > 0).all()
    assert (per["n_above"] == 3).all() and (per["n_below"] == 3).all()
    assert per["diff"].iloc[0] == pytest.approx(per["above"].iloc[0] - per["below"].iloc[0])
    # a threshold that leaves too few funds on one side says nothing
    assert bt.gate_split(signal, closes, bars=63, threshold=0.115).empty


def test_business_test_scores_every_signal_and_threshold_at_every_horizon():
    signal, closes = _market()
    panel = {"growth_wt": signal, "growth_med": signal, "cov": signal * 0 + 1}
    res = bt.business_test(panel, closes, {"3m": 63}, min_funds=4, thresholds={"min_growth": 0.05})
    ic = res["summary"].set_index("signal")
    assert (
        ic.loc["growth_wt", "mean_ic"] == pytest.approx(1.0)
        and ic.loc["growth_wt", "n_periods"] == 4
    )
    gate = res["gate"].iloc[0]
    assert gate["rule"] == "min_growth" and gate["mean_diff"] > 0 and gate["n_periods"] == 4
    md = bt.business_test_md(res, {"funds": 6, "first": "2024-01-02", "last": "2024-12-31"})
    assert "consensus" in md and "survivorship" in md.lower() and "| growth_wt |" in md


def test_growth_on_accepts_a_symbol_key_and_a_shorter_staleness():
    table = pd.DataFrame(
        [
            {"key": "NVDA", "end": D("2024-04-28"), "growth": 0.7, "available": D("2024-04-30")},
            {"key": "MU", "end": D("2024-03-10"), "growth": 0.4, "available": D("2024-03-12")},
        ]
    )
    assert bt.growth_on(table, D("2024-04-30"), stale_days=35, key="key") == {"NVDA": 0.7}


def test_metric_panel_passes_staleness_and_key_through():
    hist = {"F": [{"filed": "2024-01-15", "report_date": "2023-12-31", "holdings": _HELD}]}
    table = pd.DataFrame(
        [{"key": "A", "end": D("2024-03-03"), "growth": 0.2, "available": D("2024-03-05")}]
    )
    sym = {"AAA": "A", "BBB": "A"}
    dates = pd.DatetimeIndex([D("2024-03-31"), D("2024-05-31")])
    p = bt.metric_panel(hist, sym, table, dates, stale_days=35, key="key")
    assert p["growth_wt"].loc[D("2024-03-31"), "F"] == pytest.approx(0.2)
    assert np.isnan(p["growth_wt"].loc[D("2024-05-31"), "F"])  # 89 days old > 35


def test_business_test_runs_on_named_signals_and_gate():
    n_funds, n_days = 20, 300
    days = pd.bdate_range("2024-01-02", periods=n_days)
    value = {f"F{i}": i / 20 - 0.5 for i in range(n_funds)}
    rng = np.random.default_rng(0)
    closes = pd.DataFrame(
        {
            f: 100 * np.cumprod(1 + 0.002 * v + rng.normal(0, 0.0005, n_days))
            for f, v in value.items()
        },
        index=days,
    )
    sig = pd.DataFrame({f: v for f, v in value.items()}, index=days)
    res = bt.business_test(
        {"cons_growth_wt": sig},
        closes,
        signals=("cons_growth_wt",),
        gate_signal="cons_growth_wt",
        thresholds={"min_growth": 0.0},
    )
    assert set(res["summary"]["signal"]) == {"cons_growth_wt"}
    assert set(res["gate"]["rule"]) == {"min_growth"}
    three = res["summary"].set_index("horizon").loc["3m"]
    assert three["mean_ic"] > 0
