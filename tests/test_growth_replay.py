"""Offline unit tests for src/growth_replay.py (synthetic data, zero network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import growth_replay as gr


def _walk(
    n: int = 2400,
    seed: int = 0,
    drift: float = 0.0005,
    vol: float = 0.015,
    start: str = "2015-01-02",
) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(100.0 * np.exp(np.cumsum(rng.normal(drift, vol, n))), index=idx)


def _synthetic_panel(
    px_rows: list[tuple[float, float]], ext_rows=None, dd_rows=None
) -> gr.MonthPanel:
    n = len(px_rows)
    sig_idx = pd.date_range("2020-01-31", periods=n, freq="ME")
    exec_idx = sig_idx + pd.Timedelta(days=1)
    exec_px = pd.DataFrame(px_rows, index=sig_idx, columns=["A", "B"])
    ext_df = pd.DataFrame(
        ext_rows if ext_rows is not None else [(0.0, 0.0)] * n,
        index=sig_idx,
        columns=["A", "B"],
    )
    dd_df = pd.DataFrame(
        dd_rows if dd_rows is not None else [(0.0, 0.0)] * n,
        index=sig_idx,
        columns=["A", "B"],
    )
    return gr.MonthPanel(
        exec_date=pd.Series(exec_idx, index=sig_idx, name="exec_date"),
        exec_px=exec_px,
        sig_ext=ext_df,
        sig_dd=dd_df,
    )


def test_parse_ratio_valid_and_invalid():
    assert gr.parse_ratio("50:50") == (pytest.approx(0.5), "50:50")
    assert gr.parse_ratio("20:80") == (pytest.approx(0.2), "20:80")
    assert gr.parse_ratio("0:100") == (pytest.approx(0.0), "0:100")
    assert gr.parse_ratio("100:0") == (pytest.approx(1.0), "100:0")
    for bad in ("50", "50:50:0", "-10:110", "0:0"):
        with pytest.raises(ValueError):
            gr.parse_ratio(bad)


def test_align_month_ends_uses_next_trading_day_fill_and_no_backfill():
    spy = _walk(n=900, seed=1, start="2018-01-02")
    late = _walk(n=500, seed=2, start="2019-08-01")
    panel = gr.align_month_ends({"SPY": spy, "LATE": late}, benchmark="SPY")
    # Signal date strictly precedes next-bar execution date and unfinished last month is excluded.
    assert (panel.exec_date.index < panel.exec_date).all()
    assert panel.exec_px.index[-1].to_period("M") < spy.index[-1].to_period("M")
    # LATE must be NaN before its inception (never backfilled).
    before = panel.exec_px.loc[panel.exec_px.index < late.index[0], "LATE"]
    assert len(before) > 0 and before.isna().all()
    # Execution price on row d equals SPY's close on exec_date[d].
    for d in panel.exec_px.index[::7]:
        assert panel.exec_px.loc[d, "SPY"] == pytest.approx(spy.loc[panel.exec_date.loc[d]])


def test_cashflow_rebalancing_has_zero_turnover_and_buys_underweight():
    # A doubles in month 0 -> 1 while B stays flat; cashflow puts 100% of month 1 DCA into B.
    panel = _synthetic_panel([(100.0, 100.0), (200.0, 100.0), (200.0, 200.0)])
    out_cf = gr.simulate_window(
        panel, 0, {"A": 0.5, "B": 0.5}, mode="cashflow", horizon=2, initial_share=0.5, cost_bps=0.0
    )
    out_dr = gr.simulate_window(
        panel, 0, {"A": 0.5, "B": 0.5}, mode="drift", horizon=2, initial_share=0.5, cost_bps=0.0
    )
    assert out_cf.turnover_py == 0.0
    # Month 0: init 0.5 + add 0.25 = 0.75 split 50/50 -> A=0.375, B=0.375 -> after m0 A=0.75, B=0.375.
    # Month 1: add 0.25 -> cashflow puts all 0.25 into B (B=0.625); m1 B doubles -> 0.75 + 1.25 = 2.00.
    assert out_cf.mult_end == pytest.approx(2.0)
    # Drift splits m1 add 0.125/0.125 -> A=0.875, B=0.50 -> after m1 0.875 + 1.00 = 1.875.
    assert out_dr.mult_end == pytest.approx(1.875)


def test_cost_drag_is_monotone_and_rebalance_modes_incur_turnover():
    panel = _synthetic_panel(
        [(100.0 * (1.15**i), 100.0 * (0.95**i)) for i in range(13)],
    )
    m0 = gr.simulate_window(
        panel, 0, {"A": 0.5, "B": 0.5}, mode="reb_6m", horizon=12, initial_share=1.0, cost_bps=0.0
    )
    m10 = gr.simulate_window(
        panel, 0, {"A": 0.5, "B": 0.5}, mode="reb_6m", horizon=12, initial_share=1.0, cost_bps=10.0
    )
    m25 = gr.simulate_window(
        panel, 0, {"A": 0.5, "B": 0.5}, mode="reb_6m", horizon=12, initial_share=1.0, cost_bps=25.0
    )
    assert m0.turnover_py > 0.0
    assert m0.mult_end > m10.mult_end > m25.mult_end


def test_cycle_tp_sells_on_ext_earns_cash_rate_and_deploys_on_drawdown():
    # Month 0: normal; Month 1: A extended (+0.80 > 0.50) -> TP sells 25% of A + pauses A buy;
    # Month 2: A crashed (-0.45 <= -0.35) -> deploy spends 50% of reserve into A at half price.
    panel = _synthetic_panel(
        px_rows=[(100.0, 100.0), (200.0, 100.0), (100.0, 100.0), (200.0, 100.0)],
        ext_rows=[(0.0, 0.0), (0.80, 0.0), (-0.30, 0.0), (0.0, 0.0)],
        dd_rows=[(0.0, 0.0), (0.0, 0.0), (-0.45, 0.0), (0.0, 0.0)],
    )
    rate_hi = pd.Series(0.12, index=panel.exec_px.index)
    out_0 = gr.simulate_window(
        panel,
        0,
        {"A": 1.0},
        mode="cycle_tp",
        horizon=3,
        initial_share=1.0,
        cost_bps=0.0,
        cash_rate=None,
        tp_tickers=("A",),
    )
    out_r = gr.simulate_window(
        panel,
        0,
        {"A": 1.0},
        mode="cycle_tp",
        horizon=3,
        initial_share=1.0,
        cost_bps=0.0,
        cash_rate=rate_hi,
        tp_tickers=("A",),
    )
    # Month 0->1: A 1.0->2.0. Month 1 TP sells 25% (0.50) to cash; A=1.50.
    # Month 1->2: A halves to 0.75; cash=0.50. Month 2 deploy buys 0.25 of A -> A=1.00, cash=0.25.
    # Month 2->3: A doubles to 2.00 + cash 0.25 = 2.25 (beats buy-and-hold 2.00!).
    assert out_0.mult_end == pytest.approx(2.25)
    assert out_0.cash_share_end == pytest.approx(0.25 / 2.25)
    assert out_r.mult_end > out_0.mult_end


def test_flexible_exit_triggers_only_when_month_end_is_in_drawdown():
    # Window horizon=12; Months 0..10 rise to 200, Month 12 crashes to 100 (-50% <= -25%),
    # then Month 14 recovers to 190 (>= -10% of 200) -> flex exits at 190!
    px_crash = [(100.0 + 10.0 * min(i, 10), 100.0) for i in range(12)]
    px_crash += [(100.0, 100.0), (140.0, 100.0), (190.0, 100.0), (150.0, 100.0)]
    panel_crash = _synthetic_panel(px_crash)
    out_c = gr.simulate_window(
        panel_crash,
        0,
        {"A": 1.0},
        mode="drift",
        horizon=12,
        initial_share=1.0,
        cost_bps=0.0,
        flex_extra_months=6,
    )
    assert out_c.flex_triggered is True
    assert out_c.mult_end == pytest.approx(1.0)
    assert out_c.mult_flex == pytest.approx(1.9)

    # Steady rise never triggers flexible exit.
    px_up = [(100.0 + 5.0 * i, 100.0) for i in range(16)]
    out_u = gr.simulate_window(
        _synthetic_panel(px_up),
        0,
        {"A": 1.0},
        mode="drift",
        horizon=12,
        initial_share=1.0,
        cost_bps=0.0,
        flex_extra_months=6,
    )
    assert out_u.flex_triggered is False
    assert out_u.mult_flex == pytest.approx(out_u.mult_end)


def test_rotation_has_zero_lookahead_respects_group_cap_and_hysteresis():
    # 6 synthetic funds across 4 groups; T1 and T2 share group G1 so both can never be held at once.
    n = 1500
    closes = {
        "SPY": _walk(n=n, seed=10, drift=0.0003, vol=0.01),
        "QQQ": _walk(n=n, seed=11, drift=0.0005, vol=0.012),
        "VGT": _walk(n=n, seed=12, drift=0.0005, vol=0.013),
        "T1": _walk(n=n, seed=21, drift=0.0009, vol=0.012),
        "T2": _walk(n=n, seed=22, drift=0.0008, vol=0.012),
        "T3": _walk(n=n, seed=23, drift=0.0006, vol=0.014),
        "T4": _walk(n=n, seed=24, drift=0.0004, vol=0.014),
        "T5": _walk(n=n, seed=25, drift=0.0002, vol=0.015),
    }
    group_of = {"T1": "G1", "T2": "G1", "T3": "G2", "T4": "G3", "T5": "G4"}
    signs = {"ret_12_1_over_vol": 1, "close_over_sma200": 1, "dist_from_252d_high": 1}

    panel_a = gr.align_month_ends(closes, benchmark="SPY")
    pr_a, sm_a = gr._prior_frame({k: closes[k] for k in group_of}, signs)
    pr_ma, sm_ma = pr_a.reindex(panel_a.exec_px.index), sm_a.reindex(panel_a.exec_px.index)

    # Group cap check on a date with valid signals.
    dt = pr_ma.dropna(how="all").index[10]
    picked = gr._pick_top_k(
        pr_ma.loc[dt],
        sm_ma.loc[dt],
        group_of,
        top_k=3,
        above_sma200=False,
        incumbents=[],
        min_edge=0.0,
    )
    assert len({group_of[t] for t in picked}) == len(picked)

    # Zero look-ahead: shock prices AFTER cut_idx and verify returns up to cut_idx are identical.
    cut_m = 30
    cut_exec_dt = panel_a.exec_date.iloc[cut_m]
    closes_b = {k: v.copy() for k, v in closes.items()}
    for t in group_of:
        closes_b[t].loc[closes_b[t].index > cut_exec_dt] *= 0.2
    panel_b = gr.align_month_ends(closes_b, benchmark="SPY")
    pr_b, sm_b = gr._prior_frame({k: closes_b[k] for k in group_of}, signs)

    ra, _ = gr.simulate_rotation_phase(
        panel_a, pr_ma, sm_ma, group_of, freq_months=6, phase=0, min_edge=0.0
    )
    rb, _ = gr.simulate_rotation_phase(
        panel_b,
        pr_b.reindex(panel_b.exec_px.index),
        sm_b.reindex(panel_b.exec_px.index),
        group_of,
        freq_months=6,
        phase=0,
        min_edge=0.0,
    )
    pd.testing.assert_series_equal(ra.iloc[:cut_m], rb.iloc[:cut_m])

    # Hysteresis (min_edge=0.15) should not increase turnover vs min_edge=0.0.
    _, trn_0 = gr.simulate_rotation_phase(
        panel_a, pr_ma, sm_ma, group_of, freq_months=3, phase=0, min_edge=0.0
    )
    _, trn_h = gr.simulate_rotation_phase(
        panel_a, pr_ma, sm_ma, group_of, freq_months=3, phase=0, min_edge=0.15
    )
    assert trn_h <= trn_0 + 1e-12


def test_deep_dip_concentrates_dca_in_deepest_sleeve_with_zero_turnover():
    # Month 0: normal (dd=0) -> cashflow split 50/50. Month 0->1: A drops 20% (to 80), B flat (100).
    # Month 1: BOTH A (-0.30) and B (-0.45) breach -0.25, with B deeper -> 100% of m1 DCA buys B
    # (even though A is underweight vs target!), with zero selling. Month 1->2: B doubles!
    panel = _synthetic_panel(
        px_rows=[(100.0, 100.0), (80.0, 100.0), (80.0, 200.0)],
        dd_rows=[(0.0, 0.0), (-0.30, -0.45), (0.0, 0.0)],
    )
    out_dd = gr.simulate_window(
        panel,
        0,
        {"A": 0.5, "B": 0.5},
        mode="deep_dip",
        horizon=2,
        initial_share=0.5,
        cost_bps=0.0,
        deep_dip_dd=0.25,
    )
    out_cf = gr.simulate_window(
        panel,
        0,
        {"A": 0.5, "B": 0.5},
        mode="cashflow",
        horizon=2,
        initial_share=0.5,
        cost_bps=0.0,
    )
    assert out_dd.turnover_py == 0.0
    assert out_dd.cash_share_end == 0.0
    # Month 0: init 0.5 + add 0.25 -> A=0.375, B=0.375 -> after m0 A=0.30, B=0.375.
    # Month 1: deep_dip puts full 0.25 into B -> A=0.30, B=0.625 -> after m1 0.30 + 1.25 = 1.55.
    assert out_dd.mult_end == pytest.approx(1.55)
    assert out_dd.mult_end > out_cf.mult_end

    # NaN drawdowns must be ignored safely and fall back to cashflow rebalancing.
    panel_nan = _synthetic_panel(
        px_rows=[(100.0, 100.0), (80.0, 100.0), (80.0, 200.0)],
        dd_rows=[(np.nan, np.nan), (np.nan, np.nan), (np.nan, np.nan)],
    )
    out_nan = gr.simulate_window(
        panel_nan,
        0,
        {"A": 0.5, "B": 0.5},
        mode="deep_dip",
        horizon=2,
        initial_share=0.5,
        cost_bps=0.0,
    )
    assert out_nan.mult_end == pytest.approx(out_cf.mult_end)
    assert out_nan.turnover_py == 0.0


def test_e2e_harvest_rotates_into_equities_pauses_dca_and_handles_single_sleeve():
    # Month 0: init 0.5 + m0 add 0.25 -> A=0.30, B=0.45 (40/60). Month 0->1: A doubles (0.60), B=0.45.
    # Month 1: A extended (+0.75 > +0.50) -> trim 25% of A (0.15) directly into B (0.60),
    # and block A from Month 1 DCA so full 0.25 goes into B (B=0.85, A=0.45; 0% cash!).
    # Month 1->2: A halves (0.225), B flat (0.85) -> terminal wealth = 1.075.
    panel = _synthetic_panel(
        px_rows=[(100.0, 100.0), (200.0, 100.0), (100.0, 100.0)],
        ext_rows=[(0.0, 0.0), (0.75, 0.0), (0.0, 0.0)],
        dd_rows=[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
    )
    out_0 = gr.simulate_window(
        panel,
        0,
        {"A": 0.4, "B": 0.6},
        mode="e2e_harvest",
        horizon=2,
        initial_share=0.5,
        cost_bps=0.0,
        e2e_tickers=("A",),
        e2e_ext=0.50,
        e2e_frac=0.25,
    )
    out_cost = gr.simulate_window(
        panel,
        0,
        {"A": 0.4, "B": 0.6},
        mode="e2e_harvest",
        horizon=2,
        initial_share=0.5,
        cost_bps=25.0,
        e2e_tickers=("A",),
        e2e_ext=0.50,
        e2e_frac=0.25,
    )
    assert out_0.mult_end == pytest.approx(1.075)
    assert out_0.cash_share_end == 0.0
    assert out_0.turnover_py == pytest.approx((0.15 / 1.05) / (2.0 / 12.0))
    assert out_cost.mult_end < out_0.mult_end

    # Single-sleeve portfolio has no receiver equities: must stay 100% invested with 0 turnover.
    out_single = gr.simulate_window(
        panel,
        0,
        {"A": 1.0},
        mode="e2e_harvest",
        horizon=2,
        initial_share=1.0,
        cost_bps=0.0,
        e2e_tickers=("A",),
        e2e_ext=0.50,
    )
    assert out_single.turnover_py == 0.0
    assert out_single.cash_share_end == 0.0
    assert out_single.mult_end == pytest.approx(1.0)


def test_shared_window_notes_name_the_young_ticker_and_the_starts_lost():
    n = 2100
    closes = {
        "SPY": _walk(n=n, seed=1),
        "QQQ": _walk(n=n, seed=2),
        "VGT": _walk(n=n, seed=3),
        "NEW": _walk(n=n - 500, seed=4, start="2017-01-02"),
    }
    panel = gr.align_month_ends(closes, benchmark="SPY")
    notes = gr.shared_window_notes(
        panel, {"OLD": {"VGT": 1.0}, "YOUNG": {"VGT": 0.5, "NEW": 0.5}}, horizon=36
    )
    assert len(notes) == 1
    assert "NEW" in notes[0] and "OLD" in notes[0] and "YOUNG" not in notes[0]
    full = gr._valid_panel_slice(panel, ["SPY", "QQQ", "VGT"])
    shared = gr._valid_panel_slice(panel, ["SPY", "QQQ", "VGT", "NEW"])
    assert f"{len(full.exec_px) - len(shared.exec_px)} more" in notes[0]


def test_shared_window_notes_empty_when_every_portfolio_shares_the_span():
    closes = {t: _walk(n=2100, seed=s) for s, t in enumerate(["SPY", "QQQ", "VGT", "MEM"])}
    panel = gr.align_month_ends(closes, benchmark="SPY")
    notes = gr.shared_window_notes(
        panel, {"A": {"VGT": 1.0}, "B": {"VGT": 0.6, "MEM": 0.4}}, horizon=36
    )
    assert notes == []


def test_report_md_lists_window_notes():
    md = gr.format_report_md(
        {},
        pd.DataFrame(),
        as_of=None,
        window_start=None,
        cost_bps=15.0,
        horizon=60,
        cash_label="0%",
        notes=["shared window note XYZ"],
    )
    assert "shared window note XYZ" in md


def test_rolling_replay_and_report_md_smoke():
    n = 2100
    closes = {
        "SPY": _walk(n=n, seed=1, drift=0.0003, vol=0.01),
        "QQQ": _walk(n=n, seed=2, drift=0.0005, vol=0.012),
        "VGT": _walk(n=n, seed=3, drift=0.0006, vol=0.014),
        "MEM": _walk(n=n, seed=4, drift=0.0007, vol=0.025),
    }
    panel = gr.align_month_ends(closes, benchmark="SPY")
    ports = {
        "SPY_100": {"SPY": 1.0},
        "MIX": {"VGT": 0.7, "MEM": 0.3},
        "CORE_ONLY": {"VGT": 0.5, "QQQ": 0.5},
    }
    tbl = gr.rolling_portfolio_replay(
        panel,
        ports,
        modes=("drift", "cashflow", "reb_6m", "cycle_tp", "deep_dip", "e2e_harvest"),
        horizon=36,
        initial_share=0.5,
    )
    assert not tbl.empty and {"SPY_100", "MIX", "CORE_ONLY"} <= set(tbl["portfolio"])
    mix_modes = set(tbl.loc[tbl["portfolio"] == "MIX", "mode"])
    core_modes = set(tbl.loc[tbl["portfolio"] == "CORE_ONLY", "mode"])
    assert {"deep_dip", "e2e_harvest"} <= mix_modes
    assert "deep_dip" in core_modes and "e2e_harvest" not in core_modes
    dd_row = tbl[(tbl["portfolio"] == "MIX") & (tbl["mode"] == "deep_dip")].iloc[0]
    e2e_row = tbl[(tbl["portfolio"] == "MIX") & (tbl["mode"] == "e2e_harvest")].iloc[0]
    assert dd_row["turnover_py"] == 0.0 and dd_row["cash_end_med"] == 0.0
    assert e2e_row["cash_end_med"] == 0.0
    md = gr.format_report_md(
        {"Ratio 50:50 (0%)": tbl},
        pd.DataFrame(),
        as_of="2026-12-02",
        window_start=None,
        cost_bps=15.0,
        horizon=36,
        cash_label="0%",
    )
    assert "# 5-Year Max-Growth Replay" in md and "Survivorship" in md and "MIX" in md
    assert "`deep_dip`" in md and "`e2e_harvest`" in md


def test_deep_dip_cap_stops_overweighting_above_target_plus_cap():
    # Target 50/50, cap +15pp (max 65% before dip block).
    # Month 0: init 0.5 + m0 add 0.25 -> A=0.375, B=0.375.
    # Month 0->1: A doubles to 0.75 while B drops 50% to 0.1875 -> A is 80% (>= 65% cap!).
    # Month 1: BOTH A (-0.30) and B (-0.25) trigger dip, A is deeper (-0.30 < -0.25),
    #   uncapped deep_dip dumps 100% into A; deep_dip_cap blocks A (>=65%) and buys B!
    # Month 1->2: B doubles while A stays flat -> deep_dip_cap finishes higher with lower max_sleeve_w.
    panel = _synthetic_panel(
        px_rows=[(100.0, 100.0), (200.0, 50.0), (200.0, 100.0)],
        dd_rows=[(0.0, 0.0), (-0.30, -0.25), (0.0, 0.0)],
    )
    out_uncapped = gr.simulate_window(
        panel,
        0,
        {"A": 0.5, "B": 0.5},
        mode="deep_dip",
        horizon=2,
        initial_share=0.5,
        cost_bps=0.0,
        deep_dip_dd=0.25,
    )
    out_capped = gr.simulate_window(
        panel,
        0,
        {"A": 0.5, "B": 0.5},
        mode="deep_dip_cap",
        horizon=2,
        initial_share=0.5,
        cost_bps=0.0,
        deep_dip_dd=0.25,
        deep_dip_cap=0.15,
    )
    assert out_capped.turnover_py == 0.0
    # Uncapped: m1 A=0.75+0.25=1.00, B=0.1875 -> m2 1.00 + 0.375 = 1.375
    # Capped: m1 A=0.75, B=0.1875+0.25=0.4375 -> m2 0.75 + 0.875 = 1.625
    assert out_uncapped.mult_end == pytest.approx(1.375)
    assert out_capped.mult_end == pytest.approx(1.625)
    assert out_capped.max_sleeve_w < out_uncapped.max_sleeve_w


def test_twr_dd_unmasked_by_dca_and_cost_basis_min_exact():
    # Single asset drops 50% in month 0->1 while heavy DCA (initial 10%, monthly 45% x 2) cushions
    # accumulated wealth: TWR DD must still be exact -0.50!
    panel = _synthetic_panel([(100.0, 100.0), (50.0, 100.0), (100.0, 100.0)])
    out = gr.simulate_window(
        panel, 0, {"A": 1.0}, mode="drift", horizon=2, initial_share=0.1, cost_bps=0.0
    )
    assert out.twr_dd == pytest.approx(-0.50)
    # After m0: contributed 0.1 + 0.45 = 0.55, wealth = 0.275 -> cost-basis loss = -0.50.
    assert out.cost_basis_min == pytest.approx(-0.50)
    assert len(out.wealth_path) == 3 and len(out.twr_dd_path) == 3


def test_abandonment_switches_once_at_first_breach_and_pays_two_way_cost():
    # Month 0->1: A crashes -60% (twr_dd = -0.60 <= -0.50), B (QQQ) flat.
    # Month 1->2: A rebounds 3x, B rises +10%. Abandonment switches into B at k=1 and stays in B!
    sig_idx = pd.date_range("2020-01-31", periods=3, freq="ME")
    exec_px = pd.DataFrame(
        [(100.0, 100.0), (40.0, 100.0), (120.0, 110.0)], index=sig_idx, columns=["A", "QQQ"]
    )
    zeros = pd.DataFrame(0.0, index=sig_idx, columns=["A", "QQQ"])
    panel = gr.MonthPanel(
        exec_date=pd.Series(sig_idx + pd.Timedelta(days=1), index=sig_idx),
        exec_px=exec_px,
        sig_ext=zeros,
        sig_dd=zeros,
    )
    po = gr.simulate_window(
        panel, 0, {"A": 1.0}, mode="drift", horizon=2, initial_share=1.0, cost_bps=0.0
    )
    qo = gr.simulate_window(
        panel, 0, {"QQQ": 1.0}, mode="drift", horizon=2, initial_share=1.0, cost_bps=0.0
    )
    ab_0, fired_0 = gr.simulate_abandonment_window(
        po, qo, exec_px["QQQ"].to_numpy(), horizon=2, initial_share=1.0, cost_bps=0.0
    )
    ab_25, fired_25 = gr.simulate_abandonment_window(
        po, qo, exec_px["QQQ"].to_numpy(), horizon=2, initial_share=1.0, cost_bps=25.0
    )
    assert fired_0 and fired_25
    # At k=1 wealth=0.40 switches to QQQ which grows +10% -> 0.44 (vs disciplined 1.20!).
    assert ab_0 == pytest.approx(0.44)
    assert ab_25 < ab_0 < po.mult_end


def test_killswitch_block_matrix_is_point_in_time_and_blocks_broken_pillar():
    n = 40
    sig_idx = pd.date_range("2020-01-31", periods=n, freq="ME")
    # BAD loses 60% over first 26 months while QQQ is flat; stays < SMA200.
    bad_sig = np.linspace(100.0, 35.0, n)
    qqq_sig = np.full(n, 100.0)
    sig_px = pd.DataFrame({"GOOD": qqq_sig, "BAD": bad_sig, "QQQ": qqq_sig}, index=sig_idx)
    exec_px = sig_px.copy()
    ext = pd.DataFrame({"GOOD": 0.05, "BAD": -0.20, "QQQ": 0.05}, index=sig_idx)
    dd = pd.DataFrame({"GOOD": 0.0, "BAD": -0.50, "QQQ": 0.0}, index=sig_idx)
    panel = gr.MonthPanel(
        exec_date=pd.Series(sig_idx + pd.Timedelta(days=1), index=sig_idx),
        exec_px=exec_px,
        sig_ext=ext,
        sig_dd=dd,
        sig_px=sig_px,
    )
    mat = gr.build_killswitch_block_matrix(panel, ["GOOD", "BAD"], "BAD", bench="QQQ")
    assert not mat[:24, 1].any()
    assert mat[30:, 1].all()
    assert not mat[:, 0].any()

    # Zero look-ahead: shocking sig_px after index 28 must not alter rows <= 28.
    sig_px2 = sig_px.copy()
    sig_px2.iloc[29:] = 1000.0
    panel2 = gr.MonthPanel(
        panel.exec_date, panel.exec_px, panel.sig_ext, panel.sig_dd, sig_px=sig_px2
    )
    mat2 = gr.build_killswitch_block_matrix(panel2, ["GOOD", "BAD"], "BAD", bench="QQQ")
    np.testing.assert_array_equal(mat[:29], mat2[:29])


def test_fx_rate_thb_scales_terminal_wealth_when_thb_weakens():
    # Asset flat in USD; THB weakens from 30 -> 36 (+20% USD/THB) -> lump-sum THB wealth = 1.20x!
    panel = _synthetic_panel([(100.0, 100.0), (100.0, 100.0), (100.0, 100.0)])
    fx = pd.Series([30.0, 33.0, 36.0], index=panel.exec_px.index)
    out = gr.simulate_window(
        panel, 0, {"A": 1.0}, mode="drift", horizon=2, initial_share=1.0, cost_bps=0.0, fx_rate=fx
    )
    assert out.mult_end == pytest.approx(1.20)


def test_build_memory_proxy_custom_weights_and_extra_drag():
    idx = pd.bdate_range("2020-01-02", periods=300)
    closes = {
        "MU": pd.Series(np.linspace(50.0, 100.0, len(idx)), index=idx),
        "000660.KS": pd.Series(np.full(len(idx), 100_000.0), index=idx),
        "005930.KS": pd.Series(np.full(len(idx), 60_000.0), index=idx),
        "KRW=X": pd.Series(np.full(len(idx), 1200.0), index=idx),
    }
    cfg = {
        "members": ["MU", "000660.KS", "005930.KS"],
        "krw": ["000660.KS", "005930.KS"],
        "fx": "KRW=X",
        "start": "2020-01-02",
    }
    eq_0 = gr.build_memory_proxy(closes, cfg, fee_core=0.0065)
    eq_drag = gr.build_memory_proxy(closes, cfg, fee_core=0.0065, extra_drag=0.05)
    kr_0 = gr.build_memory_proxy(closes, cfg, fee_core=0.0065, weights=gr.KR_WEIGHTS)
    # MU doubled while KR names flat -> equal (33% MU) > kr_45_45_10 (10% MU), and extra drag reduces terminal value.
    assert eq_0.iloc[-1] > eq_drag.iloc[-1]
    assert eq_0.iloc[-1] > kr_0.iloc[-1]
