"""EDCA rule, monthly plumbing and the DCA-vs-EDCA replay. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import edca


def _daily(month_ends: list[float], start="2024-01-01"):
    """Daily closes that end each month at the given level (flat within a month)."""
    idx = pd.bdate_range(start, periods=len(month_ends) * 21)
    vals = np.repeat(month_ends, 21)
    return pd.Series(vals, index=idx)


def test_edca_amount_step_rule():
    assert edca.edca_amount(-0.05, 100, 50) == 150
    assert edca.edca_amount(0.03, 100, 50) == 50
    assert edca.edca_amount(0.0, 100, 50) == 100
    assert edca.edca_amount(0.03, 100, 150) == 0  # floor at 0
    assert edca.edca_amount(-0.03, 100, 150, cap=200) == 200
    with pytest.raises(ValueError):
        edca.edca_amount(0.1, -1, 5)


def test_monthly_returns_use_month_end_closes():
    s = pd.Series([100, 101, 110, 99], index=pd.to_datetime(
        ["2024-01-30", "2024-01-31", "2024-02-29", "2024-03-29"]))  # fmt: skip
    r = edca.monthly_returns(s)
    assert list(np.round(r.to_numpy(), 4)) == [round(110 / 101 - 1, 4), round(99 / 110 - 1, 4)]


def test_plan_amounts_ignore_the_month_in_progress():
    idx = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-03"])
    down = pd.Series([100, 90, 80, 85], index=idx)  # March (completed) fell
    up = pd.Series([100, 110, 120, 100], index=idx)  # March rose; April unfinished
    out = edca.plan_amounts({"DOWN": down, "UP": up}, {"DOWN": 1, "UP": 1}, 200, 100)
    assert out.loc["DOWN", "month"] == "2024-03" and out.loc["DOWN", "amount"] == 150
    assert out.loc["UP", "amount"] == 50
    assert out["base"].sum() == pytest.approx(200)


def test_irr_of_known_flows():
    # put in 100, get 112.68 back 12 months later: ~12.68% a year
    flows = np.zeros(13)
    flows[0], flows[-1] = -100, 112.68
    assert edca._irr_annual(flows) == pytest.approx(0.1268, abs=1e-3)


def test_replay_edca_buys_more_after_down_months():
    s = _daily([100, 80, 100, 80, 100, 80, 100])
    rp = edca.replay(s, base=100, step=50)
    assert rp.loc["dca", "months"] == rp.loc["edca", "months"] == 6
    assert rp.loc["dca", "invested"] == 600
    # after each down month EDCA put 150 in at 80; after each up month 50 at 100
    assert rp.loc["edca", "value_per_dollar"] > rp.loc["dca", "value_per_dollar"]


def test_replay_needs_history():
    with pytest.raises(ValueError):
        edca.replay(_daily([100, 101]), 100, 50)
