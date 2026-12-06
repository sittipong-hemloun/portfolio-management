"""Statistics part 1 (`src/beat_qqq_stats.py`): synthetic series only, small B."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import beat_qqq_stats as st  # noqa: E402
from beat_qqq_sim import SimResult, cash_schedule  # noqa: E402
from etf_universe import load_run_config  # noqa: E402

CFG = load_run_config()["beat_qqq_test"]
H = max(int(h) for h in CFG["horizons"])  # 84
SEED = int(CFG["boot"]["seed"])


def _res(wealth: np.ndarray, cohort_ret: np.ndarray, starts, turnover=None) -> SimResult:
    s = np.asarray(starts, dtype=int)
    turn = np.zeros(len(s)) if turnover is None else np.asarray(turnover, dtype=float)
    return SimResult(np.asarray(wealth, float), np.asarray(cohort_ret, float), turn, s)


def _spec_weight(j: int) -> float:
    """Spec section 5, typed out: w_j = 0.2 + 0.8 min(j+1, 60) / 60, and 1 for 60 <= j < 84."""
    return 1.0 if j >= 60 else 0.2 + 0.8 * min(j + 1, 60) / 60


def _basis_path(n_cohorts: int) -> np.ndarray:
    """Wealth that never grows: column 0 = the age-0 cash, column a = cash paid at ages < a."""
    cum = np.cumsum(cash_schedule())
    return np.tile(np.r_[cum[0], cum], (n_cohorts, 1))


# ---- endpoints -------------------------------------------------------------------------


def test_e2_counts_ties_as_not_beating():
    """Review Focus 4: W_k == W_B (holding exactly the benchmark) is not a beat."""
    w_b = np.array([1.0, 1.5, 2.0, 0.8])
    assert st.endpoints(w_b.copy(), w_b)["E2"] == -0.5
    assert st.endpoints(w_b * (1 + 1e-12), w_b)["E2"] == -0.5  # inside the 1e-9 tie band
    assert st.endpoints(w_b * (1 + 1e-6), w_b)["E2"] == 0.5
    assert st.endpoints(w_b.copy(), w_b)["E1"] == 0.0


def test_endpoints_values():
    w_k = np.array([1.2, 0.7, 2.0, 1.0, 2.1])
    w_b = np.array([1.0, 1.0, 1.0, 1.0, 2.0])
    e = st.endpoints(w_k, w_b)
    ratio = w_k / w_b  # 1.2, 0.7, 2.0, 1.0, 1.05
    assert e["E1"] == pytest.approx(np.log(1.2) - np.log(1.0))
    assert e["E2"] == pytest.approx(3 / 5 - 0.5)  # 1.2, 2.0 and 1.05 beat; 1.0 ties
    assert e["p10_ratio"] == pytest.approx(np.percentile(ratio, 10))
    assert e["p_ratio_gt_110"] == pytest.approx(2 / 5)  # 1.2 and 2.0
    assert e["p_ratio_lt_080"] == pytest.approx(1 / 5)
    assert e["median_w"] == pytest.approx(1.2)
    assert e["n"] == 5


def test_endpoints_drop_incomplete_cohorts_from_both_sides():
    """flex_exit gives NaN for a cohort without 24 months after 60: it is not counted."""
    w_k = np.array([2.0, np.nan, 2.0, 0.5])
    w_b = np.array([1.0, 1.0, np.nan, 1.0])
    e = st.endpoints(w_k, w_b)
    assert e["n"] == 2
    assert e["E2"] == 0.0  # one beat of two, not one of four


# ---- calendar-time series --------------------------------------------------------------


def test_calendar_weights_follow_schedule():
    starts = np.array([0, 30, 70])
    d = np.array([0.01, -0.02, 0.03])  # each cohort's constant monthly log active return
    rk = np.tile(np.expm1(d)[:, None], (1, H))
    rb = np.zeros((3, H))
    wealth = np.ones((3, H + 1))
    res_k, res_b = _res(wealth, rk, starts), _res(wealth, rb, starts)
    T = 70 + H + 5
    for h in (60, H):
        got = st.calendar_series(res_k, res_b, h, T)
        want = np.full(T, np.nan)
        for t in range(T):
            ws = [(_spec_weight(t - s), d[c]) for c, s in enumerate(starts) if 0 <= t - s < h]
            if ws:
                want[t] = sum(w * x for w, x in ws) / sum(w for w, _ in ws)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15, equal_nan=True)
    assert np.isnan(st.calendar_series(res_k, res_b, H, T)[-5:]).all()  # no live cohort


def test_calendar_series_uses_each_cohorts_own_benchmark_row():
    rk = np.full((2, H), 0.01)
    rb = np.vstack([np.full(H, 0.01), np.full(H, 0.0)])
    res_k = _res(np.ones((2, H + 1)), rk, [0, 0 + 1])
    res_b = _res(np.ones((2, H + 1)), rb, [0, 1])
    c = st.calendar_series(res_k, res_b, H, H + 1)
    assert c[0] == pytest.approx(0.0)  # only cohort 0 is live and it equals its benchmark
    assert c[-1] == pytest.approx(np.log1p(0.01))  # only cohort 1 is live


def test_calendar_series_rejects_mismatched_cohorts():
    res_k = _res(np.ones((1, H + 1)), np.zeros((1, H)), [0])
    res_b = _res(np.ones((1, H + 1)), np.zeros((1, H)), [1])
    with pytest.raises(ValueError, match="starts"):
        st.calendar_series(res_k, res_b, H, H + 2)


# ---- stationary bootstrap and Politis-White --------------------------------------------


def test_stationary_indices_geometric_blocks_with_circular_wrap():
    rng = np.random.default_rng(SEED)
    T, L, jumps, steps, wraps = 200, 10.0, 0, 0, 0
    for _ in range(300):
        idx = st.stationary_indices(T, L, rng)
        assert idx.shape == (T,) and idx.min() >= 0 and idx.max() < T
        step = (idx[1:] - idx[:-1]) % T
        jumps += int((step != 1).sum())
        steps += T - 1
        wraps += int(((idx[:-1] == T - 1) & (idx[1:] == 0)).sum())
    assert 0.08 < jumps / steps < 0.12  # a new block with probability 1 / L
    assert wraps > 0  # a block runs past the end into row 0


def test_politis_white_positive_and_finite():
    rng = np.random.default_rng(SEED)
    n = 1000
    iid = rng.standard_normal(n)
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.7 * ar[t - 1] + iid[t]
    b_iid, b_ar = st.politis_white(iid), st.politis_white(ar)
    for b in (b_iid, b_ar, st.politis_white(np.zeros(50)), st.politis_white(iid[:12])):
        assert np.isfinite(b) and b > 0
    assert b_ar > b_iid
    assert b_ar <= np.ceil(min(3 * np.sqrt(n), n / 3))


# ---- output bootstrap p-values ---------------------------------------------------------


def test_output_pvalues_near_uniform_under_null():
    rng = np.random.default_rng(SEED)
    C = rng.standard_normal((120, 200))
    p = st.output_pvalues(C, ["pw", 12], 199, SEED)
    assert p.shape == (200, 2)
    assert ((p > 0) & (p <= 1)).all()
    for g in range(2):
        assert 0.4 <= p[:, g].mean() <= 0.6


def test_output_pvalues_small_for_strong_drift():
    rng = np.random.default_rng(SEED)
    C = 0.05 + 0.01 * rng.standard_normal((240, 3))
    B = 199
    p = st.output_pvalues(C, ["pw", 12, 24, 60], B, SEED)
    np.testing.assert_allclose(p, 1 / (B + 1))
    p_neg = st.output_pvalues(-C, [12], B, SEED)
    np.testing.assert_allclose(p_neg, 1.0)


def test_zero_variance_column_gets_p_one_not_nan():
    """Review Focus 4: a config holding exactly the benchmark has C == 0 in every month."""
    rng = np.random.default_rng(SEED)
    C = np.column_stack([np.zeros(150), rng.standard_normal(150), np.full(150, 0.01)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = st.output_bootstrap(C, ["pw", 12, 24, 60], 199, SEED)
    assert np.isfinite(out.p).all() and np.isfinite(out.se).all() and np.isfinite(out.t).all()
    np.testing.assert_array_equal(out.p[[0, 2]], 1.0)
    np.testing.assert_array_equal(out.se[[0, 2]], 0.0)
    assert (out.p[1] < 1).any()


def test_benchmark_twin_chain_is_a_tie_with_p_one():
    """The whole chain for W_k == W_B: E2 = -0.5, C == 0, p = 1, no trailing months."""
    rng = np.random.default_rng(SEED)
    starts = np.arange(30)
    rb = 0.01 + 0.04 * rng.standard_normal((30, H))
    wealth = np.cumprod(np.c_[np.ones(30), 1 + rb], axis=1)
    res_b = _res(wealth, rb, starts)
    res_k = _res(wealth.copy(), rb.copy(), starts)
    assert st.endpoints(res_k.wealth[:, H], res_b.wealth[:, H])["E2"] == -0.5
    C = st.calendar_series(res_k, res_b, H, 30 + H)
    assert np.nanmax(np.abs(C)) == 0.0
    np.testing.assert_array_equal(st.output_pvalues(C, ["pw", 12], 99, SEED), 1.0)
    sc = st.scorecard(res_k, res_b)
    assert sc["rel_trail_months_worst"] == 0 and sc["rel_maxdd_worst"] == 0.0


def test_recentering_uses_log_mean():
    """ln 2 and ln 0.4 alternate: the simple active return averages +20%, the log one -11%.
    Recentred on the log mean, p is large; the p-value is the R21 formula on the draws."""
    r = np.where(np.arange(H) % 2 == 0, 1.0, -0.6)
    res_k = _res(np.ones((1, H + 1)), r[None, :], [0])
    res_b = _res(np.ones((1, H + 1)), np.zeros((1, H)), [0])
    C = st.calendar_series(res_k, res_b, H, H)
    assert C.mean() == pytest.approx(0.5 * (np.log(2.0) + np.log(0.4)))
    B, blocks = 499, [12, 24]
    p = st.output_pvalues(C, blocks, B, SEED)
    assert (p > 0.5).all()
    m = C.mean()
    for g, seq in enumerate(np.random.SeedSequence(SEED).spawn(len(blocks))):
        bm = st.bootstrap_means(C[:, None], float(blocks[g]), B, np.random.default_rng(seq))
        want = (1 + np.sum(bm[:, 0] - m >= m)) / (B + 1)
        assert p[0, g] == pytest.approx(want)


def test_output_pvalues_drop_rows_missing_in_any_column():
    rng = np.random.default_rng(SEED)
    core = 0.002 + rng.standard_normal((100, 2)) * 0.01
    padded = np.vstack([np.full((7, 2), np.nan), core, np.full((5, 2), np.nan)])
    padded[3, 0] = 0.5  # a row NaN in one column only is dropped from both
    p_pad = st.output_pvalues(padded, ["pw", 12], 199, SEED)
    p_core = st.output_pvalues(core, ["pw", 12], 199, SEED)
    np.testing.assert_array_equal(p_pad, p_core)


def _ar_columns(n: int, phis: tuple[float, ...], drift: float) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    eps = rng.standard_normal((n, len(phis)))
    x = np.zeros_like(eps)
    for t in range(1, n):
        x[t] = np.array(phis) * x[t - 1] + eps[t]
    return drift + x


def test_pw_entry_is_each_columns_own_block():
    """Ruling R22: "pw" = max(Politis-White of that column, 3), reported per column."""
    C = _ar_columns(300, (0.0, 0.6, 0.9), 0.0)
    out = st.output_bootstrap(C, ["pw", 12], 49, SEED)
    assert out.block.shape == (3, 2)
    want = [max(st.politis_white(C[:, k]), 3.0) for k in range(3)]
    np.testing.assert_allclose(out.block[:, 0], want)
    assert out.block[0, 0] == 3.0 and out.block[2, 0] > out.block[1, 0] > 3.0
    np.testing.assert_array_equal(out.block[:, 1], 12.0)


def test_pw_pvalue_does_not_depend_on_the_other_columns():
    """Ruling R22: a column's p (and se, t, block) is the same alone or in a family."""
    C = _ar_columns(300, (0.0, 0.0, 0.6, 0.9), 0.15)  # two columns share the floor block 3
    blocks = ["pw", 12, 60]
    family = st.output_bootstrap(C, blocks, 199, SEED)
    assert ((family.p > 1 / 200) & (family.p < 1)).any()  # not all at the bounds
    for k in range(C.shape[1]):
        alone = st.output_bootstrap(C[:, [k]], blocks, 199, SEED)
        for field in ("p", "se", "t", "block"):
            np.testing.assert_array_equal(getattr(alone, field)[0], getattr(family, field)[k])


def test_common_pw_block_is_the_largest_column_block():
    """Joint procedures (StepM, SPA) take one block from the caller: max over columns."""
    C = _ar_columns(300, (0.0, 0.6, 0.9), 0.0)
    want = max(max(st.politis_white(C[:, k]), 3.0) for k in range(3))
    assert st.common_pw_block(C) == pytest.approx(want)
    assert st.common_pw_block(np.zeros((50, 2))) == 3.0


# ---- cohort-block CI -------------------------------------------------------------------


def test_cohort_block_n_eff_below_window_count_for_overlap():
    rng = np.random.default_rng(SEED)
    n, m = 400, 60
    a = 0.05 * rng.standard_normal(n + m - 1)
    overlap = np.exp(np.convolve(a, np.ones(m), mode="valid"))  # window s sums months s..s+59
    w_b = np.ones(n)
    ci = st.cohort_block_ci(overlap, w_b, 60, 500, SEED)
    assert 0 < ci["n_eff"] < 0.25 * n
    assert ci["E1_lo"] <= ci["E1_hi"] and ci["E2_lo"] <= ci["E2_hi"]
    assert ci["p_beat"] == pytest.approx(np.mean(overlap > 1 + 1e-9))
    iid = np.exp(0.05 * rng.standard_normal(n))
    ci_iid = st.cohort_block_ci(iid, w_b, 60, 500, SEED)
    assert 0.5 * n < ci_iid["n_eff"] < 2 * n


# ---- scorecard -------------------------------------------------------------------------


def _scorecard_pair() -> tuple[SimResult, SimResult]:
    wealth_b = _basis_path(2)
    f = np.ones((2, H + 1))
    f[0, 10:15], f[0, 15:] = 0.7, 1.2  # trails 30% for 5 months, then leads
    f[1, 40:43] = 0.9  # trails 10% for 3 months
    rk = np.zeros((2, H))
    rk[0, 2], rk[0, 5] = -0.5, 1.0  # TWR level 1, 1, 1, 0.5, 0.5, 0.5, 1.0, ...
    rk[1, 0] = -0.1  # a loss in the first month counts
    res_k = _res(wealth_b * f, rk, [0, 1], turnover=[0.2, 0.4])
    res_b = _res(wealth_b, np.zeros((2, H)), [0, 1])
    return res_k, res_b


def test_scorecard_on_hand_paths():
    res_k, res_b = _scorecard_pair()
    sc = st.scorecard(res_k, res_b)
    assert sc["twr_maxdd_median"] == pytest.approx(-0.3)
    assert sc["twr_maxdd_worst"] == pytest.approx(-0.5)
    assert sc["basis_loss_median"] == pytest.approx(-0.2)
    assert sc["basis_loss_worst"] == pytest.approx(-0.3)
    assert sc["rel_maxdd_median"] == pytest.approx(-0.2)
    assert sc["rel_maxdd_worst"] == pytest.approx(-0.3)
    assert sc["rel_trail_months_median"] == 4
    assert sc["rel_trail_months_worst"] == 5
    assert sc["p_trail_gt_20"] == 0.5
    assert sc["turnover_mean"] == pytest.approx(0.3)


def test_scorecard_cut_at_m():
    res_k, res_b = _scorecard_pair()
    sc = st.scorecard(res_k, res_b, m=12)
    assert sc["rel_trail_months_worst"] == 3  # ages 10..12 of cohort 0
    assert sc["rel_maxdd_median"] == pytest.approx(-0.15)  # -0.3 and 0


def test_scorecard_cost_basis_counts_cash_paid_before_each_fill():
    """Wealth equal to the cash paid so far is no loss: column a is valued before fill a's
    cash, so its basis is the cash of ages 0..a-1 (column 0: the age-0 cash)."""
    _, res_b = _scorecard_pair()
    sc = st.scorecard(res_b, res_b)
    assert sc["basis_loss_worst"] == pytest.approx(0.0, abs=1e-12)
    assert sc["p_trail_gt_20"] == 0.0


def test_scorecard_noise_in_a_benchmark_twin_is_not_trailing():
    _, res_b = _scorecard_pair()
    wobble = 1 + 1e-13 * np.where(np.arange(H + 1) % 2 == 0, 1.0, -1.0)
    res_k = _res(res_b.wealth * wobble, res_b.cohort_ret, res_b.starts)
    assert st.scorecard(res_k, res_b)["rel_trail_months_worst"] == 0


# ---- HAC cross-check -------------------------------------------------------------------


def test_hac_se_values():
    d = np.array([1.0, 2.0, 3.0, 4.0])
    naive = np.std(d) / np.sqrt(len(d))
    assert st.hac_se(d, 0, "nw") == pytest.approx(naive)
    assert st.hac_se(d, 0, "hh") == pytest.approx(naive)
    assert st.hac_se(d, 1, "nw") == pytest.approx(0.625)  # g0 1.25, g1 0.3125, weight 1/2
    assert st.hac_se(d, 1, "hh") == pytest.approx(np.sqrt(1.875 / 4))
    alt = np.where(np.arange(40) % 2 == 0, 1.0, -1.0)
    assert np.isnan(st.hac_se(alt, 1, "hh"))  # Hansen-Hodrick variance below zero
    with pytest.raises(ValueError):
        st.hac_se(d, 1, "bartlett")
