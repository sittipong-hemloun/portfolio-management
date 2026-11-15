"""Month-end signal and take-profit / deploy decisions for the EDCA cycle. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import edca_rules


def test_signal_reads_the_last_completed_month_end():
    s = pd.Series(100.0, index=pd.bdate_range("2025-09-01", "2026-11-04"))
    s[s.index >= "2026-10-01"] = 130.0
    s[s.index >= "2026-11-01"] = 150.0  # November is still in progress
    sig = edca_rules.month_end_signal(s, pd.Period("2026-11", "M"))
    win = s.loc[:"2026-10-30"].iloc[-200:]
    assert sig.signal_date == pd.Timestamp("2026-10-30") and sig.close == 130.0
    assert sig.sma200 == pytest.approx(win.mean())
    assert sig.ext == pytest.approx(130.0 / win.mean() - 1)
    assert sig.high252 == 130.0 and sig.drawdown == 0.0 and sig.error is None


def test_signal_needs_200_bars():
    s = pd.Series(100.0, index=pd.bdate_range("2026-03-02", "2026-11-04"))
    sig = edca_rules.month_end_signal(s, pd.Period("2026-11", "M"))
    assert sig.error == "fewer_than_200_bars"
    assert not edca_rules.take_profit_fires(sig, 0.1) and not edca_rules.deploy_fires(sig, 0.1)


def test_a_series_without_a_completed_month_has_no_signal():
    s = pd.Series(100.0, index=pd.bdate_range("2026-11-02", "2026-11-04"))
    sig = edca_rules.month_end_signal(s, pd.Period("2026-11", "M"))
    assert sig.error == "no_completed_month" and sig.signal_date is None and np.isnan(sig.ext)


def test_drawdown_is_from_the_252_day_high():
    s = pd.Series(100.0, index=pd.bdate_range("2025-09-01", "2026-11-03"))
    s[s.index >= "2026-08-01"] = 200.0
    s[s.index >= "2026-10-01"] = 120.0
    sig = edca_rules.month_end_signal(s, pd.Period("2026-11", "M"))
    assert sig.high252 == 200.0 and sig.drawdown == pytest.approx(-0.4)
    assert edca_rules.deploy_fires(sig, 0.35) and not edca_rules.deploy_fires(sig, 0.45)


def test_take_profit_fires_only_strictly_above_the_level():
    sig = edca_rules.MonthEndSignal(pd.Timestamp("2026-10-30"), 150.0, 100.0, 150.0, 0.5, 0.0, None)
    assert not edca_rules.take_profit_fires(sig, 0.5) and edca_rules.take_profit_fires(sig, 0.49)


def test_deploy_amount_is_a_fraction_of_a_positive_reserve():
    assert edca_rules.deploy_amount_usd(1000.0, 0.5) == 500.0
    assert edca_rules.deploy_amount_usd(-20.0, 0.5) == 0.0
    assert edca_rules.deploy_amount_usd(0.0, 0.5) == 0.0


def test_signal_is_point_in_time():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=700)
    s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx)))), index=idx)
    for d in edca_rules.month_end_closes(s).index[12:-1:7]:
        nxt = d.to_period("M") + 1
        after = s.index[s.index.get_loc(d) + 1]  # one bar into the unfinished month
        sig = edca_rules.month_end_signal(s.loc[:after], nxt)
        assert sig.signal_date == d and edca_rules.month_end_signal(s.loc[:d], nxt) == sig


def test_month_end_closes_is_still_reachable_from_edca():
    import edca

    assert edca.month_end_closes is edca_rules.month_end_closes
