"""Evidence prior: percentile of each fund on the configured signals. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import prior

SIGNS = {"mom": 1, "trend": 1}


def _facts(n: int = 6) -> pd.DataFrame:
    """F0 weakest ... F5 strongest on both signals."""
    return pd.DataFrame(
        {"mom": np.linspace(-0.3, 0.3, n), "trend": np.linspace(-0.2, 0.2, n)},
        index=pd.Index([f"F{i}" for i in range(n)], name="ticker"),
    )


def test_configured_signals_reads_names_and_signs():
    cfg = {"prior_signals": {"ret_6m": 1, "ann_vol_1y": -1}}
    assert prior.configured_signals(cfg) == {"ret_6m": 1, "ann_vol_1y": -1}


@pytest.mark.parametrize("bad", [{}, {"prior_signals": {}}, {"prior_signals": {"ret_6m": 2}}])
def test_configured_signals_rejects_missing_or_bad_signs(bad):
    with pytest.raises(ValueError):
        prior.configured_signals(bad)


def test_funds_are_ranked_by_their_mean_signal_percentile():
    t = prior.prior_table(_facts(), SIGNS, min_funds=3)
    assert list(t.sort_values("prior_pctile").index) == [f"F{i}" for i in range(6)]
    assert t.loc["F5", "prior_pctile"] == pytest.approx(1.0)
    assert t.loc["F0", "prior_pctile"] == pytest.approx(1 / 6)
    assert list(t["prior_tercile"]) == ["bottom", "bottom", "middle", "middle", "top", "top"]
    assert (t["n_ranked"] == 6).all()


def test_a_negative_sign_ranks_low_values_first():
    facts = _facts()
    facts["vol"] = np.linspace(0.1, 0.6, 6)  # F5 is the most volatile
    t = prior.prior_table(facts, {"vol": -1}, min_funds=3)
    assert t.loc["F0", "prior_pctile"] == pytest.approx(1.0)
    assert t.loc["F5", "prior_tercile"] == "bottom"


def test_signals_that_disagree_average_out():
    facts = _facts()
    facts["trend"] = facts["trend"].to_numpy()[::-1]  # trend now orders the funds the other way
    t = prior.prior_table(facts, SIGNS, min_funds=3)
    assert np.ptp(t["prior_score"]) < 1e-12  # every fund: mean of p and 7/6 - p


def test_a_fund_missing_a_signal_is_not_ranked_and_says_why():
    facts = _facts()
    facts.loc["F5", "mom"] = np.nan  # a young fund: no 12-1 window yet
    t = prior.prior_table(facts, SIGNS, min_funds=3)
    assert pd.isna(t.loc["F5", "prior_pctile"]) and pd.isna(t.loc["F5", "prior_tercile"])
    assert t.loc["F5", "prior_note"] == "no_signal: mom"
    assert t.loc["F4", "prior_pctile"] == pytest.approx(1.0) and t.loc["F4", "n_ranked"] == 5


def test_funds_outside_the_universe_are_not_ranked_and_do_not_move_the_others():
    facts = _facts()
    inside = [f"F{i}" for i in range(5)]
    t = prior.prior_table(facts, SIGNS, universe=inside, min_funds=3)
    assert t.loc["F5", "prior_note"] == "not_in_ranking_universe"
    assert pd.isna(t.loc["F5", "prior_pctile"])
    assert t.loc["F4", "prior_pctile"] == pytest.approx(1.0)


def test_a_leveraged_long_fund_borrows_its_underlying_rank():
    facts = _facts()
    facts["letf_leverage"] = [np.nan] * 5 + [2.0]
    facts["letf_underlying"] = [None] * 5 + ["F1"]
    t = prior.prior_table(facts, SIGNS, universe=[f"F{i}" for i in range(5)], min_funds=3)
    assert t.loc["F5", "prior_via"] == "F1"
    assert t.loc["F5", "prior_pctile"] == pytest.approx(t.loc["F1", "prior_pctile"])
    assert t.loc["F5", "prior_tercile"] == t.loc["F1", "prior_tercile"]


def test_an_inverse_fund_does_not_borrow_its_underlying_rank():
    facts = _facts()
    facts["letf_leverage"] = [np.nan] * 5 + [-1.0]
    facts["letf_underlying"] = [None] * 5 + ["F1"]
    t = prior.prior_table(facts, SIGNS, universe=[f"F{i}" for i in range(5)], min_funds=3)
    assert pd.isna(t.loc["F5", "prior_pctile"])


def test_too_few_ranked_funds_gives_no_table():
    assert prior.prior_table(_facts(), SIGNS, min_funds=20).empty


def test_a_pack_without_the_signal_columns_gives_no_table():
    assert prior.prior_table(_facts().drop(columns=["mom"]), SIGNS, min_funds=3).empty


def test_composite_over_days_matches_the_one_day_table():
    """signal_test scores the same number the pack reports."""
    facts = _facts()
    days = pd.bdate_range("2026-01-01", periods=2)
    frames = {
        name: pd.DataFrame([facts[name], facts[name] * 2], index=days) for name in ("mom", "trend")
    }
    wide = prior.composite(frames, SIGNS)
    table = prior.prior_table(facts, SIGNS, min_funds=3)
    pd.testing.assert_series_equal(
        wide.loc[days[0]], table["prior_score"], check_names=False, check_dtype=False
    )


def test_composite_is_empty_where_any_signal_is_missing():
    facts = _facts()
    frames = {
        name: pd.DataFrame([facts[name].to_numpy()], columns=facts.index)
        for name in ("mom", "trend")
    }
    frames["mom"].iloc[0, 5] = np.nan
    row = prior.composite(frames, SIGNS).iloc[0]
    assert pd.isna(row["F5"]) and row["F4"] == pytest.approx((5 / 5 + 5 / 6) / 2)


def test_report_names_the_signals_and_what_the_rank_is_not():
    t = prior.prior_table(_facts(), SIGNS, min_funds=3)
    md = prior.prior_md(t, SIGNS)
    assert "`mom`" in md and "`trend`" in md
    assert "prior_pctile" in md and "not a recommendation" in md.lower()
    assert md.index("| F5 |") < md.index("| F0 |")  # best first
