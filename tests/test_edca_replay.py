"""Multi-start replay of DCA, EDCA and the take-profit cycle. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import edca
import edca_replay
import edca_rules


def _walk(n=900, seed=0, drift=0.0005, vol=0.02):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(drift, vol, n))), index=idx)


def test_episodes_merge_runs_within_the_gap():
    m = pd.Series(False, index=range(200))
    m[0:5] = True
    m[20:23] = True
    m[100:102] = True
    assert edca_replay.episodes(m) == 2 and edca_replay.episodes(m, gap=5) == 3
    assert edca_replay.episodes(pd.Series(False, index=range(10))) == 0


def test_month_table_matches_the_live_signal():
    s = _walk()
    t = edca_replay.month_table(s)
    for d in t.index[::9]:
        sig = edca_rules.month_end_signal(s.loc[:d], d.to_period("M") + 1)
        assert t.loc[d, "ext"] == pytest.approx(sig.ext)
        assert t.loc[d, "drawdown"] == pytest.approx(sig.drawdown)
        assert t.loc[d, "exec_date"] == s.index[s.index.get_loc(d) + 1]


def test_dca_against_itself_is_zero_and_a_steady_rise_leaves_edca_behind():
    s = _walk(n=2600, drift=0.0008, vol=0.0)  # a straight rise: every month is up
    r = edca_replay.cycle_replay(s, 300, 150, None, None)
    ok = r[r["status"] == "ok"].set_index(["variant", "horizon", "cash"])
    assert ok.loc[("dca", 36, "0%"), "median_vs_dca"] == 0.0
    assert ok.loc[("edca", 36, "0%"), "median_vs_dca"] < 0
    assert ok.loc[("edca", 36, "0%"), "cash_share_end"] > 0


def test_a_horizon_longer_than_the_history_is_reported_not_computed():
    r = edca_replay.cycle_replay(_walk(n=40 * 21 + 210), 300, 150, None, None)
    row = r[(r["variant"] == "edca") & (r["horizon"] == 60)].iloc[0]
    assert row["status"] == "insufficient" and np.isnan(row["median_vs_dca"])


def test_take_profit_in_the_replay_sells_and_pauses_the_buy():
    t = pd.DataFrame(
        {
            "exec_date": pd.bdate_range("2026-01-02", periods=2),
            "exec_price": [100.0, 100.0],
            "month_return": [-0.1, 0.1],
            "ext": [0.0, 0.9],
            "drawdown": [0.0, 0.0],
        }
    )
    w, cash = edca_replay.simulate(t, "cycle", 300, 150, edca.TakeProfit(0.5, 0.5), None, 0.0, None)
    # month 1: rule asks 450, cash is 300 -> 3 sh, cash 0; month 2: +300, sell 1.5 sh -> cash 450
    assert w == pytest.approx(1.5 * 100 + 450) and cash == pytest.approx(450 / 600)


def test_deploy_in_the_replay_spends_part_of_the_cash():
    t = pd.DataFrame(
        {
            "exec_date": pd.bdate_range("2026-01-02", periods=2),
            "exec_price": [100.0, 50.0],
            "month_return": [0.1, -0.5],
            "ext": [0.0, -0.4],
            "drawdown": [0.0, -0.5],
        }
    )
    w, _ = edca_replay.simulate(t, "cycle", 300, 150, None, edca.Deploy(0.35, 0.5), 0.0, None)
    # month 1: up month buys 150 -> 1.5 sh, cash 150; month 2: cash 450, buy 450 is the
    # rule (down month) and deploy adds half of nothing left -> 9 sh at 50, cash 0
    assert w == pytest.approx((1.5 + 9.0) * 50)


def test_cash_earning_a_rate_lifts_the_variant_that_holds_cash():
    s = _walk(n=1800)
    rate = pd.Series(0.12, index=s.index)
    r = edca_replay.cycle_replay(s, 300, 150, None, None, horizons=(36,), cash_rate=rate)
    ok = r[r["status"] == "ok"].set_index(["variant", "cash"])
    assert ok.loc[("edca", "DFF"), "median_vs_dca"] > ok.loc[("edca", "0%"), "median_vs_dca"]


def test_thin_evidence_is_said():
    s = _walk()
    tp = edca.TakeProfit(5.0, 0.25)  # never fires
    table = edca_replay.cycle_replay(s, 300, 150, tp, None)
    md = edca_replay.cycle_replay_md("AAA", s, table, tp, None)
    assert "## Replay รอบซื้อ-ขาย AAA" in md and "take_profit เกิด 0 ครั้ง" in md
    assert "หลักฐานไม่พอ" in md and "ไม่รวม reserve_start_usd" in md
