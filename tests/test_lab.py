"""Offline unit tests for src/lab/ (Beat-QQQ Research Lab engine, anti-lookahead & registry)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lab import (
    IdeaSpec,
    LabPanel,
    LookAheadError,
    SyntheticLeg,
    build_lab_panel,
    build_synthetic_leveraged,
    evaluate_idea,
    format_idea_report_md,
    format_leaderboard_md,
    load_idea_module,
    load_ledger,
    scaffold_idea,
    upsert_ledger,
    verify_zero_lookahead,
)
from lab.registry import lag_fred_series, result_to_ledger_row


def _walk(
    n: int = 2400,
    drift: float = 0.0004,
    vol: float = 0.011,
    seed: int = 1,
    start: str = "2015-01-02",
) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(100.0 * np.exp(np.cumsum(rng.normal(drift, vol, n))), index=idx)


def _synthetic_lab_panel(n: int = 2600) -> LabPanel:
    idx = pd.bdate_range("2015-01-02", periods=n)
    closes = {
        "SPY": _walk(n=n, drift=0.0003, vol=0.009, seed=1),
        "QQQ": _walk(n=n, drift=0.0004, vol=0.011, seed=2),
        "ALPHA": pd.Series(100.0 * np.exp(np.linspace(0.0, 2.2, n)), index=idx),
        "DOG": pd.Series(100.0 * np.exp(np.linspace(0.0, -2.0, n)), index=idx),
    }
    cash = pd.Series(0.04, index=idx)
    fx = pd.Series(np.linspace(32.0, 35.0, n), index=idx)
    return build_lab_panel(closes, benchmark="SPY", cash_rate=cash, fx_rate=fx)


def test_verify_zero_lookahead_catches_leaky_strategy_and_passes_clean_strategy():
    panel = _synthetic_lab_panel(n=1400)
    spec = IdeaSpec(
        id="901",
        slug="leak_test",
        title="Leak Test",
        channel="regime_sizing",
        hypothesis="test",
        tickers=("QQQ", "ALPHA"),
    )

    def clean_fn(p: LabPanel, t: int) -> dict[str, float]:
        # Strictly reads <= t only.
        ext = float(p.sig_ext["QQQ"].iloc[t])
        return {"ALPHA": 1.0} if (np.isfinite(ext) and ext > 0) else {"QQQ": 0.5}

    def leaky_fn(p: LabPanel, t: int) -> dict[str, float]:
        # Peeks at future bar t+1!
        nxt = float(p.sig_px["QQQ"].iloc[min(t + 1, len(p.sig_px) - 1)])
        cur = float(p.sig_px["QQQ"].iloc[t])
        return {"ALPHA": 1.0} if nxt > cur else {"QQQ": 1.0}

    def leaky_exec_fn(p: LabPanel, t: int) -> dict[str, float]:
        # Peeks at tomorrow's execution price exec_px[t] when deciding at month-end t!
        nxt = float(p.exec_px["QQQ"].iloc[t])
        cur = float(p.sig_px["QQQ"].iloc[t])
        return {"ALPHA": 1.0} if (np.isfinite(nxt) and nxt > cur) else {"QQQ": 1.0}

    assert verify_zero_lookahead(spec, panel, clean_fn) is True
    with pytest.raises(LookAheadError):
        verify_zero_lookahead(spec, panel, leaky_fn)
    with pytest.raises(LookAheadError):
        verify_zero_lookahead(spec, panel, leaky_exec_fn)


def test_synthetic_leveraged_leg_applies_leverage_borrow_and_fee():
    idx = pd.bdate_range("2020-01-02", periods=6)
    # +10% every day for 5 days -> underlying grows 1.1^5.
    u = pd.Series(100.0 * (1.10 ** np.arange(6)), index=idx)
    dff = pd.Series(0.05, index=idx)
    leg_0 = SyntheticLeg(
        name="L2_FREE", underlying="U", leverage=2.0, fee_annual=0.0, extra_spread=0.0
    )
    leg_c = SyntheticLeg(
        name="L2_COST", underlying="U", leverage=2.0, fee_annual=0.01, extra_spread=0.01
    )
    s_free = build_synthetic_leveraged(u, leg_0, cash_rate=None)
    s_cost = build_synthetic_leveraged(u, leg_c, cash_rate=dff)
    # With 0 fee & 0 borrow, 2x daily +10% = +20%/day -> 1.2^5.
    assert s_free.iloc[-1] == pytest.approx(1.20**5)
    assert s_cost.iloc[-1] < s_free.iloc[-1]


def test_evaluate_idea_runs_multi_horizon_ratios_thb_cash_bound_and_hindsight_cap():
    panel = _synthetic_lab_panel(n=2600)
    spec_clean = IdeaSpec(
        id="902",
        slug="alpha_cash_mix",
        title="Alpha + 10% Cash",
        channel="regime_sizing",
        hypothesis="steady outperformer with 10% cash reserve",
        tickers=("ALPHA",),
        hindsight=False,
        rebalance_mode="dynamic",
        cost_bps=15.0,
        horizons=(36, 60, 84),
    )

    def w_fn(p: LabPanel, t: int) -> dict[str, float]:
        _ = p, t
        return {"ALPHA": 0.90}  # 10% left in CASH

    res = evaluate_idea(spec_clean, panel, w_fn, bench="QQQ", verify_lookahead=True)
    assert res.lookahead_ok is True
    assert res.verdict == "CANDIDATE"  # Never PASS without locked confirmation!
    assert set(res.summary["horizon"]) == {36, 60, 84}
    assert set(res.summary["ratio"]) == {"20:80", "100:0"}
    assert res.thb_row is not None and res.zero_cash_row is not None
    assert float(res.primary_row["cash_med"]) == pytest.approx(0.10, abs=0.02)
    assert float(res.primary_row["med"]) > float(res.zero_cash_row["med"])

    md = format_idea_report_md(res, as_of="2026-12-04")
    assert "CANDIDATE" in md and "THB Fixed-Cashflow" in md and "USD 0% Cash Bound" in md

    # Same winning idea with hindsight=True MUST be capped at HYPOTHESIS!
    spec_hs = IdeaSpec(**{**spec_clean.__dict__, "id": "903", "hindsight": True})
    res_hs = evaluate_idea(spec_hs, panel, w_fn, bench="QQQ", verify_lookahead=True)
    assert res_hs.verdict == "HYPOTHESIS"

    # Underperforming idea must be FAIL.
    spec_fail = IdeaSpec(**{**spec_clean.__dict__, "id": "904", "tickers": ("DOG",)})
    res_fail = evaluate_idea(spec_fail, panel, lambda _p, _t: {"DOG": 1.0}, bench="QQQ")
    assert res_fail.verdict == "FAIL"


def test_scaffold_load_and_ledger_upsert_roundtrip(tmp_path: Path):
    ideas_dir = tmp_path / "ideas"
    ledger = tmp_path / "ledger.csv"

    p1 = scaffold_idea("Vol Managed QLD!", "leverage", ideas_dir=ideas_dir)
    assert p1.name == "001_vol_managed_qld.py"
    spec, fn = load_idea_module(p1)
    assert spec.id == "001" and spec.channel == "leverage"
    assert fn(_synthetic_lab_panel(n=400), 10) == {"QQQ": 1.0}

    p2 = scaffold_idea("Second Idea", "stocks", ideas_dir=ideas_dir)
    assert p2.name == "002_second_idea.py"

    # Ledger upsert replaces by ID cleanly without duplicates.
    panel = _synthetic_lab_panel(n=2600)
    res = evaluate_idea(
        IdeaSpec(
            id="001",
            slug="vol_managed_qld",
            title="Vol Managed QLD",
            channel="leverage",
            hypothesis="test",
            tickers=("ALPHA",),
            trials_count=2,
        ),
        panel,
        lambda _p, _t: {"ALPHA": 1.0},
    )
    row = result_to_ledger_row(res, date_utc="2026-12-06T12:00:00Z")
    df1 = upsert_ledger(row, path=ledger)
    df2 = upsert_ledger({**row, "notes": "updated"}, path=ledger)
    assert len(df1) == 1 and len(df2) == 1
    loaded = load_ledger(ledger)
    assert loaded.loc[0, "notes"] == "updated"
    board = format_leaderboard_md(loaded)
    assert "Cumulative recorded trials (`M`):" in board and "UNTOUCHED" in board


def test_baseline_idea_000_loads_and_scores_as_ref():
    root_idea = (
        Path(__file__).resolve().parent.parent / "experiments" / "ideas" / "000_qqq_baseline.py"
    )
    spec, fn = load_idea_module(root_idea)
    panel = _synthetic_lab_panel(n=2600)
    res = evaluate_idea(spec, panel, fn, bench="QQQ")
    assert res.verdict == "REF"
    assert float(res.primary_row["E1"]) == pytest.approx(0.0, abs=1e-9)
    assert float(res.primary_row["E2"]) == pytest.approx(-0.5, abs=1e-9)


def test_lag_fred_series_shifts_dates_forward_conservatively():
    s = pd.Series(
        [100.0, 105.0], index=pd.to_datetime(["2020-01-01", "2020-02-01"]), name="NEWORDER"
    )
    lagged = lag_fred_series(s, lag_bdays=45)
    # 45 US federal business days after 2020-01-01 is early March 2020 (never visible in Jan/Feb).
    assert lagged.index[0] >= pd.Timestamp("2020-03-04")
    assert lagged.index[1] >= pd.Timestamp("2020-04-06")
    assert list(lagged.to_numpy()) == [100.0, 105.0]
