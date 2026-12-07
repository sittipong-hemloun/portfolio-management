"""Statistics (`src/beat_qqq_stats.py`): synthetic series only, small B."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from statistics import NormalDist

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
    assert sc["rel_below_parity_months_worst"] == 0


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
    assert sc["rel_below_parity_months_median"] == 4
    assert sc["rel_below_parity_months_worst"] == 5
    assert sc["p_trail_gt_20"] == 0.5
    assert sc["turnover_mean"] == pytest.approx(0.3)


def test_scorecard_cut_at_m():
    res_k, res_b = _scorecard_pair()
    sc = st.scorecard(res_k, res_b, m=12)
    assert sc["rel_trail_months_worst"] == 3  # ages 10..12 of cohort 0
    assert sc["rel_below_parity_months_worst"] == 3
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
    sc = st.scorecard(res_k, res_b)
    assert sc["rel_trail_months_worst"] == 0
    assert sc["rel_below_parity_months_worst"] == 0  # 1e-13 under parity is a tie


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


# ---- ruling R24 extras -----------------------------------------------------------------


def test_scorecard_below_parity_differs_from_trailing_own_peak():
    """A ratio flat at 0.95 sits below parity at every month-end (ages 0..H) but never falls
    below its own running peak."""
    _, res_b = _scorecard_pair()
    res_k = _res(res_b.wealth * 0.95, res_b.cohort_ret, res_b.starts)
    sc = st.scorecard(res_k, res_b)
    assert sc["rel_below_parity_months_worst"] == H + 1
    assert sc["rel_below_parity_months_median"] == H + 1
    assert sc["rel_trail_months_worst"] == 0


def test_scorecard_default_cash_fits_a_60_month_result():
    """Ruling R24: the default schedule is cut to the result's horizon."""
    n, hz = 3, 60
    cum = np.cumsum(cash_schedule()[:hz])
    wealth = np.tile(np.r_[cum[0], cum], (n, 1))
    res = _res(wealth, np.zeros((n, hz)), np.arange(n))
    sc = st.scorecard(res, res)
    assert sc["basis_loss_worst"] == pytest.approx(0.0, abs=1e-12)
    assert sc["rel_below_parity_months_worst"] == 0


def test_bootstrap_means_rejects_bad_input():
    rng = np.random.default_rng(SEED)
    with pytest.raises(ValueError, match="2-D"):
        st.bootstrap_means(np.zeros(20), 3.0, 9, rng)
    bad = np.zeros((20, 2))
    bad[4, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        st.bootstrap_means(bad, 3.0, 9, rng)


# ---- StepM and SPA (rulings R22, R23) --------------------------------------------------

ALPHA_STEPM = float(CFG["stepm_alpha"])


def _with_t(e: np.ndarray, t: float) -> np.ndarray:
    """`e` demeaned, then shifted so mean / (sd / sqrt(n)) = t (about the bootstrap t at a
    short block, for i.i.d. noise)."""
    n = len(e)
    return e - e.mean() + t * e.std(ddof=1) / np.sqrt(n)


def test_stepm_rejects_only_true_positive_column():
    rng = np.random.default_rng(SEED)
    C = 0.02 * rng.standard_normal((240, 5))
    C[:, 0] += 0.01  # t about 7.7
    C[:, 1] -= 0.005  # negative drift: never rejected
    rej = st.stepm(C, ALPHA_STEPM, 499, 3.0, SEED)
    assert rej.dtype == bool
    assert rej.tolist() == [True, False, False, False, False]


def test_stepm_steps_down():
    """Romano-Wolf: once the three strong columns are rejected, the critical value is the
    max over the two columns left, low enough to reject a moderate one that the first step
    (max over all five) could not."""
    rng = np.random.default_rng(SEED)
    n, B, block = 480, 999, 3.0
    e = rng.standard_normal((n, 5))
    C = np.column_stack(
        [_with_t(e[:, 0], 12), _with_t(e[:, 1], 12), _with_t(e[:, 2], 12),
         _with_t(e[:, 3], 1.85), _with_t(e[:, 4], 0.0)]
    )  # fmt: skip
    bm = st.bootstrap_means(C, block, B, np.random.default_rng(SEED))
    se = bm.std(axis=0, ddof=1)
    t, z = C.mean(axis=0) / se, (bm - C.mean(axis=0)) / se
    p_first = (1 + np.sum(z.max(axis=1) >= t[3])) / (B + 1)
    p_second = (1 + np.sum(z[:, 3:].max(axis=1) >= t[3])) / (B + 1)
    assert p_first > ALPHA_STEPM >= p_second  # column 3 needs the second step
    assert st.stepm(C, ALPHA_STEPM, B, block, SEED).tolist() == [True, True, True, True, False]


def test_spa_consistent_between_lower_and_upper():
    """Hansen (2005): one mildly positive column, one slightly negative (separates lower from
    consistent), one far below -sqrt(2 ln ln n) (separates consistent from upper / RC)."""
    rng = np.random.default_rng(SEED)
    n = 480
    e = rng.standard_normal((n, 3))
    C = np.column_stack([_with_t(e[:, 0], 1.0), _with_t(e[:, 1], -0.5), _with_t(e[:, 2], -6.0)])
    p = st.spa(C, 999, 3.0, SEED)
    assert set(p) == {"lower", "consistent", "upper"}
    assert 0 < p["lower"] < p["consistent"] < p["upper"] < 1


def test_spa_bounds():
    rng = np.random.default_rng(SEED)
    e = rng.standard_normal((240, 3))
    neg = np.column_stack([_with_t(e[:, k], -1.0 - k) for k in range(3)])
    assert st.spa(neg, 199, 3.0, SEED) == {"lower": 1.0, "consistent": 1.0, "upper": 1.0}
    strong = neg.copy()
    strong[:, 1] = _with_t(e[:, 1], 10.0)
    for v in st.spa(strong, 199, 3.0, SEED).values():
        assert v == pytest.approx(1 / 200)


def test_spa_checks_rows_before_bootstrapping(monkeypatch):
    def no_draws(*args, **kwargs):
        raise AssertionError("bootstrap_means called before the row check")

    monkeypatch.setattr(st, "bootstrap_means", no_draws)
    with pytest.raises(ValueError, match="spa: 2 complete rows"):
        st.spa(np.array([[0.1, 0.2], [0.3, np.nan], [0.2, 0.1]]), 99, 3.0, SEED)


def test_joint_tests_skip_zero_variance_column_and_drop_incomplete_rows():
    """A benchmark twin (C == 0) is never rejected and never divides by zero; rows NaN in any
    column are dropped from all (ruling R23: C(60) and C(84) stacked on common rows)."""
    rng = np.random.default_rng(SEED)
    e = rng.standard_normal((200, 2))
    core = np.column_stack([np.zeros(200), _with_t(e[:, 0], 8.0), _with_t(e[:, 1], 0.5)])
    padded = np.vstack([np.full((6, 3), np.nan), core, np.full((4, 3), np.nan)])
    padded[2, 1] = 0.3  # NaN in the other columns: dropped from all
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rej = st.stepm(padded, ALPHA_STEPM, 199, 3.0, SEED)
        p = st.spa(padded, 199, 3.0, SEED)
    assert rej.tolist() == [False, True, False]
    np.testing.assert_array_equal(rej, st.stepm(core, ALPHA_STEPM, 199, 3.0, SEED))
    assert p == st.spa(core, 199, 3.0, SEED)
    assert st.stepm(np.zeros((50, 2)), ALPHA_STEPM, 99, 3.0, SEED).tolist() == [False, False]


# ---- PBO by CSCV -----------------------------------------------------------------------

PBO_S, PBO_EMBARGO = int(CFG["pbo"]["S"]), int(CFG["pbo"]["embargo"])


def test_pbo_near_half_on_iid_noise():
    """On pure noise the IS-best is a coin flip out of sample. One 480 x 30 matrix's PBO has
    an SD of about 0.2 at S = 8 (its 70 combinations share blocks; 200 such matrices
    average 0.50), so the band is checked on the mean of 20 matrices."""
    pbo = [
        st.pbo_cscv(
            0.04 * np.random.default_rng(seq).standard_normal((480, 30)), PBO_S, PBO_EMBARGO
        )
        for seq in np.random.SeedSequence(SEED).spawn(20)
    ]
    assert 0.35 <= np.mean(pbo) <= 0.65


def test_pbo_low_when_one_column_dominates():
    rng = np.random.default_rng(SEED)
    M = 0.04 * rng.standard_normal((480, 30))
    M[:, 7] += 0.02  # Sharpe 0.5 a month against 0 for the rest
    assert st.pbo_cscv(M, PBO_S, PBO_EMBARGO) <= 0.05
    logits = st.cscv_logits(M, PBO_S, PBO_EMBARGO)
    assert len(logits) == 70  # C(8, 4)
    assert len(st.cscv_logits(M, int(CFG["pbo"]["S_sens"]), PBO_EMBARGO)) == 12870


def test_pbo_embargo_drops_head_of_each_oos_block():
    """Column 0 earns +1 in the first `embargo` rows of every block and loses elsewhere: it is
    the in-sample best, but out of sample (heads dropped) the worst, so PBO = 1. Without the
    embargo it would also be the out-of-sample best: PBO = 0."""
    rng = np.random.default_rng(SEED)
    T, N = 480, 10
    M = 0.1 * rng.standard_normal((T, N))
    size = T // PBO_S
    head = (np.arange(T) % size) < PBO_EMBARGO
    M[:, 0] = np.where(head, 1.0, -0.1 + 0.01 * rng.standard_normal(T))
    assert st.pbo_cscv(M, PBO_S, PBO_EMBARGO) == 1.0
    assert st.pbo_cscv(M, PBO_S, 0) == 0.0


def test_pbo_drops_nan_rows_and_validates():
    rng = np.random.default_rng(SEED)
    M = 0.04 * rng.standard_normal((480, 6))
    padded = np.vstack([np.full((5, 6), np.nan), M])
    np.testing.assert_array_equal(
        st.cscv_logits(padded, PBO_S, PBO_EMBARGO), st.cscv_logits(M, PBO_S, PBO_EMBARGO)
    )
    with pytest.raises(ValueError, match="even"):
        st.pbo_cscv(M, 7, PBO_EMBARGO)
    with pytest.raises(ValueError, match="embargo"):
        st.pbo_cscv(M[:100], 16, PBO_EMBARGO)  # 6 rows a block, 12 embargoed


# ---- deflated Sharpe -------------------------------------------------------------------


def test_deflated_sharpe_matches_worked_example():
    """Bailey & Lopez de Prado (2014), "A numerical example": the best of N = 100 independent
    trials has an annualized SR of 2.5 on T = 1250 daily returns (five years, 250 days a
    year), V[SR_n] = 1/2 annualized, skewness -3, kurtosis 10. Expected: SR_0 = 0.1132 a day
    (1.7894 annualized) and DSR = 0.9004, the paper's values as recalled and recomputed from
    its formula (not checked against the PDF here). The same formula at 252 days a year gives
    0.89967, matching a third-party implementation run on these inputs: that corroborates the
    formula, not the paper's printed values."""
    sr, var = 2.5 / np.sqrt(250), 0.5 / 250
    assert st.expected_max_sharpe(var, 100, 0.0) == pytest.approx(0.1132, abs=5e-5)
    dsr = st.deflated_sharpe(sr, 1250, -3.0, 10.0, var, 100, 0.0)
    assert dsr == pytest.approx(0.9004, abs=5e-5)


def test_deflated_sharpe_effective_trials():
    """N-hat = rho_bar + (1 - rho_bar) n_trials: correlated trials deflate less, and one
    effective trial (rho_bar = 1) leaves the probabilistic Sharpe ratio against 0."""
    sr, var, T = 0.2, 0.01, 240
    d0 = st.deflated_sharpe(sr, T, -0.5, 4.0, var, 100, 0.0)
    d5 = st.deflated_sharpe(sr, T, -0.5, 4.0, var, 100, 0.5)
    assert d0 < d5
    assert st.expected_max_sharpe(var, 100, 0.5) == pytest.approx(_sr0(var, 50.5))
    psr = st.deflated_sharpe(sr, T, -0.5, 4.0, var, 100, 1.0)
    z = sr * np.sqrt(T - 1) / np.sqrt(1 + 0.5 * sr + 3 / 4 * sr**2)
    assert psr == pytest.approx(NormalDist().cdf(z))
    assert st.expected_max_sharpe(var, 1, 0.0) == 0.0


def _sr0(var: float, n_hat: float) -> float:
    nd, g = NormalDist(), 0.5772156649015329
    e = (1 - g) * nd.inv_cdf(1 - 1 / n_hat) + g * nd.inv_cdf(1 - 1 / (n_hat * np.e))
    return float(np.sqrt(var) * e)


# ---- episodes, LOEO, concentration -----------------------------------------------------

EP_DD, EP_AFTER = float(CFG["episode"]["dd"]), int(CFG["episode"]["max_after_trough"])


def _level(anchors: list[tuple[int, float]]) -> np.ndarray:
    rows, vals = zip(*anchors, strict=True)
    return np.interp(np.arange(rows[-1] + 1), rows, vals)


def test_episode_runs_from_peak_to_recovery_or_36m_after_trough():
    lv = _level(
        [(0, 80), (10, 100), (15, 75), (25, 100), (30, 110), (33, 99), (34, 111), (40, 77.7),
         (139, 105)]
    )  # fmt: skip
    # peak 10, trough 15 (-25%), back to 100 at row 25; the -10% dip at 33 is no episode;
    # peak 34, trough 40 (-30%), never back to 111: ends 36 months after the trough
    got = st.episodes(lv, EP_DD, EP_AFTER)
    assert got == [(10, 25), (34, 40 + EP_AFTER)]
    assert all(type(i) is int for pair in got for i in pair)
    short = lv[:60]  # data end before trough + 36
    assert st.episodes(short, EP_DD, EP_AFTER)[-1] == (34, 59)


def test_episodes_sharing_a_row_stay_separate():
    """Ruling R25: each fall is its own event for LOEO, never merged, even when the recovery
    month (row 10) is also the next episode's peak."""
    lv = _level([(0, 100), (5, 70), (10, 100), (15, 75), (20, 100), (25, 101)])
    eps = st.episodes(lv, EP_DD, EP_AFTER)
    assert eps == [(0, 10), (10, 20)]
    C = np.arange(26, dtype=float)
    np.testing.assert_allclose(st.loeo(C, eps), [C[11:].mean(), np.r_[C[:10], C[21:]].mean()])
    assert st.episodes(lv, -0.35, EP_AFTER) == []


def test_loeo_drops_episode_months():
    C = np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, np.nan])
    got = st.loeo(C, [(2, 4), (7, 9)])
    np.testing.assert_allclose(got, [np.mean([1, 5, 6, 7, 8]), np.mean([1, 2, 3, 4, 5, 6])])
    two = st.loeo(np.column_stack([C, -C]), [(2, 4)])
    np.testing.assert_allclose(two, [[5.4, -5.4]])
    assert np.isnan(st.loeo(C, [(0, 9)])[0])
    with pytest.raises(ValueError):
        st.loeo(C, [(5, 10)])


def test_loeo_without_episodes_is_empty():
    """No episode: nothing to leave out, so R1's "after removing any one" holds vacuously."""
    C = np.arange(10, dtype=float)
    assert st.loeo(C, []).shape == (0,)
    assert st.loeo(np.column_stack([C, -C, C]), []).shape == (0, 3)


def test_top2_block_share():
    sums = [1.0, 4.0, -1.0, 2.0, 3.0]
    C = np.r_[np.full(5, np.nan), np.repeat(np.array(sums) / 5, 5), np.full(3, np.nan)]
    assert st.top2_block_share(C, 5) == pytest.approx(7 / 9)
    partial = np.r_[C[:30], [2.5, 2.5]]  # a last block of two rows counts as a block
    assert st.top2_block_share(partial, 5) == pytest.approx(9 / 14)
    hole = C.copy()
    hole[7] = np.nan  # an interior NaN adds nothing
    assert st.top2_block_share(hole, 5) == pytest.approx((4 + 3) / (9 - 0.2))
    assert st.top2_block_share(-C, 5) == np.inf  # total <= 0
    assert st.top2_block_share(C, 100) == 1.0  # one block


# ---- placebo & input bootstrap (Task 10: spec sections 5, 7 & 8 R4) --------------------


def _synthetic_confirm_kf(
    seed: int = 101,
    start: str = "1962-01-02",
    end: str = "1986-06-30",
    *,
    tag_months: bool = False,
) -> tuple[object, dict]:
    """Small synthetic KFData + confirm cfg (never real 1932-1984 data)."""
    import pandas as pd

    import beat_qqq_data as bd
    import kfrench

    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n_days = len(idx)
    n49, n10 = 9, 5
    ind49_cols = [f"I{i}" for i in range(n49)]
    ind10_cols = [f"J{i}" for i in range(n10)]

    if tag_months:
        # Give each calendar month a unique daily return signature and unique firm count
        per = idx.to_period("M")
        uniq = per.unique()
        code = pd.Series(np.arange(len(uniq)), index=uniq)
        m_id = per.map(code).to_numpy(dtype=float)
        # Keep daily returns small (-0.03..+0.03) but uniquely tagged by month + day offset
        day_pos = np.arange(n_days, dtype=float) % 25
        base = 0.0002 + 1e-5 * m_id + 1e-4 * np.sin(day_pos)
        ind49_d = pd.DataFrame(
            {
                c: base + (i + 1) * 0.0003 * np.cos(day_pos + i) + rng.normal(0, 0.004, n_days)
                for i, c in enumerate(ind49_cols)
            },
            index=idx,
        )
        ind10_d = pd.DataFrame(
            {
                c: base + (i + 1) * 0.0002 * np.sin(day_pos + i) + rng.normal(0, 0.004, n_days)
                for i, c in enumerate(ind10_cols)
            },
            index=idx,
        )
    else:
        dr49 = np.linspace(0.0006, 0.0001, n49)
        ind49_d = pd.DataFrame(
            rng.normal(dr49, 0.012, (n_days, n49)), index=idx, columns=ind49_cols
        )
        dr10 = np.linspace(0.0005, 0.0001, n10)
        ind10_d = pd.DataFrame(
            rng.normal(dr10, 0.011, (n_days, n10)), index=idx, columns=ind10_cols
        )

    p6_d = pd.DataFrame(
        rng.normal(0.0003, 0.010, (n_days, 2)), index=idx, columns=["BIG LoBM", "SMALL LoBM"]
    )
    ff_d = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.00025, 0.009, n_days),
            "SMB": rng.normal(0.0, 0.004, n_days),
            "HML": rng.normal(0.0, 0.004, n_days),
            "RF": np.full(n_days, 0.00015),
        },
        index=idx,
    )
    ind49_m = bd.compound_monthly(ind49_d)
    ind10_m = bd.compound_monthly(ind10_d)
    p6_m = bd.compound_monthly(p6_d)
    ff_m = bd.compound_monthly(ff_d)

    firms49_vals = (
        np.arange(len(ind49_m), dtype=float)[:, None] + 20.0 + np.arange(n49)[None, :] * 0.0
        if tag_months
        else np.full((len(ind49_m), n49), 40.0)
    )
    firms49 = pd.DataFrame(firms49_vals, index=ind49_m.index, columns=ind49_cols)
    size49 = pd.DataFrame(1000.0, index=ind49_m.index, columns=ind49_cols)
    firms10 = pd.DataFrame(50.0, index=ind10_m.index, columns=ind10_cols)

    kf = kfrench.KFData(
        ind49_d=ind49_d,
        ind49_m=ind49_m,
        ind49_m_xd=ind49_m - 0.002,
        firms49_m=firms49,
        size49_m=size49,
        ind10_d=ind10_d,
        ind10_m=ind10_m,
        ind10_m_xd=ind10_m - 0.002,
        firms10_m=firms10,
        p6_d=p6_d,
        p6_m=p6_m,
        p6_m_xd=p6_m - 0.002,
        ff_d=ff_d,
        ff_m=ff_m,
    )
    cfg = {
        **CFG,
        "confirm": {"first_start": "1968-01", "last_start": "1972-01", "outcome_end": "1978-12"},
    }
    return kf, cfg


def test_placebo_keeps_mechanics_and_varies_picks():
    """Placebo preserves universe/sleeve count/maintenance/hedge rate while randomizing picks."""
    import beat_qqq_data as bd
    import beat_qqq_rules as br
    import beat_qqq_sim as sim

    kf, cfg = _synthetic_confirm_kf(seed=101)
    bed = bd.build_confirm_bed(kf, cfg)

    # Selection (A02), overlapping (A01), fixed-t0 deep_dip (A17_ii), timing (A06),
    # hedged selection (A04), core+sat (A13), split books (A16_v1), runup exit (A18_on_A01).
    for key in ("A02", "A01", "A17_ii", "A06", "A04", "A13", "A16_v1", "A18_on_A01"):
        res = st.placebo(key, bed, n=6, seed=SEED, cfg=cfg)
        assert res["n"] == 6
        assert set(res["by_benchmark"]) == {"B1", "B"}
        for bname in ("B1", "B"):
            arm = res["by_benchmark"][bname]
            for col in ("E1_60", "E2_60", "E1_84", "E2_84"):
                arr = arm[col]
                assert arr.shape == (6,) and np.isfinite(arr).all()
                assert arm["medians"][col] == pytest.approx(float(np.median(arr)))
        # Random picks must vary across draws (never degenerate identical draws)
        assert float(np.ptp(res["E1_60"])) > 1e-9

    # Deterministic given same seed
    r_a = st.placebo("A02", bed, n=4, seed=777, cfg=cfg)
    r_b = st.placebo("A02", bed, n=4, seed=777, cfg=cfg)
    np.testing.assert_array_equal(r_a["E1_60"], r_b["E1_60"])
    np.testing.assert_array_equal(
        r_a["by_benchmark"]["B1"]["E2_84"], r_b["by_benchmark"]["B1"]["E2_84"]
    )

    # Verify mechanics directly on individual placebo rules:
    # 1) A02 placebo selects exact same tercile count of eligible kf49 industries at every start
    rng = np.random.default_rng(123)
    p_a02 = st.make_placebo_rule(br.CONFIGS["A02"], bed, rng, {})
    t_check = int(bed.starts[0])
    w_real = (
        br.CONFIGS["A02"]
        .decide(
            t_check,
            bed,
            np.zeros((1, len(bed.panel.assets))),
            np.array([0]),
            np.array([t_check]),
            {},
        )
        .target[0]
    )
    w_rand = p_a02.decide(
        t_check, bed, np.zeros((1, len(bed.panel.assets))), np.array([0]), np.array([t_check]), {}
    ).target[0]
    assert int((w_rand > 0).sum()) == int((w_real > 0).sum())
    assert set(np.flatnonzero(w_rand > 0)).issubset(set(bed.universes["kf49"]))

    # 2) A17_ii placebo fixes 4 sleeves with 35/30/20/15 weights at t0 and never sells (turnover == 0)
    p_a17 = st.make_placebo_rule(br.CONFIGS["A17_ii"], bed, np.random.default_rng(456), {})
    sim_a17 = sim.simulate(p_a17, bed)
    assert float(sim_a17.turnover.max()) == pytest.approx(0.0, abs=1e-12)
    base_w = p_a17.pick(int(bed.starts[0]), bed)
    np.testing.assert_allclose(np.sort(base_w[base_w > 0])[::-1], [0.35, 0.30, 0.20, 0.15])

    # 3) A06 placebo preserves exact risk-on count across the simulated rows
    lo, hi = int(bed.starts.min()), int(bed.starts.max()) + H - 1
    real_on = sum(br.CONFIGS["A06"].risk_on(t, bed) for t in range(lo, hi + 1))
    p_a06 = st.make_placebo_rule(br.CONFIGS["A06"], bed, np.random.default_rng(789), {})
    b_col = bed.col["B"]
    rand_on = sum(
        bool(
            p_a06.decide(
                t, bed, np.zeros((1, len(bed.panel.assets))), np.array([0]), np.array([t]), {}
            ).target[0, b_col]
            > 0.5
        )
        for t in range(lo, hi + 1)
    )
    assert rand_on == real_on

    # 4) Smoke-test every remaining rule class (all 18 families covered)
    import dataclasses

    for key in (
        "A03",
        "A04_v1",
        "A05",
        "A07",
        "A08",
        "A09",
        "A10",
        "A11_v1",
        "A12",
        "A14_c",
        "A15_v1",
        "A16",
        "A17_iii",
        "A18_on_A17_ii",
    ):
        r_obj = br.CONFIGS[key]
        if isinstance(r_obj, br.VolManaged):
            r_obj = dataclasses.replace(r_obj, min_months=60)
        res_k = st.placebo(key, bed, n=2, seed=SEED + 1, cfg=cfg, rule=r_obj)
        assert (
            np.isfinite(res_k["E1_60"]).all()
            and np.isfinite(res_k["by_benchmark"]["B1"]["E2_84"]).all()
        )


def test_input_bootstrap_keeps_months_whole():
    """Input bootstrap resamples blocks of whole calendar months with daily returns & firms intact."""
    import pandas as pd

    import beat_qqq_rules as br

    kf, cfg = _synthetic_confirm_kf(seed=202, tag_months=True)
    builder = st.make_confirm_bed_builder(kf, cfg)

    # Confirm donor pool must NOT leak any month after confirm.outcome_end (1978-12)
    end_per = pd.Period(str(cfg["confirm"]["outcome_end"]), "M")
    assert builder.periods[-1] == end_per
    assert all(p <= end_per for p in builder.periods)

    # Inspect donor daily returns & firms via identity order (and 1 closing-fill day in next month)
    base_bed = builder(np.arange(builder.n_months))
    base_p = base_bed.panel
    assert base_p.daily_ret is not None and base_p.days is not None
    base_per = base_p.days.to_period("M")
    assert int((base_per == (end_per + 1)).sum()) == 1  # only the 1 closing-fill day appended
    donor_daily = [base_p.daily_ret[np.asarray(base_per == p)] for p in builder.periods]
    donor_firms = [base_p.firms[i].copy() for i in range(builder.n_months)]

    seen_orders: list[np.ndarray] = []

    def tracking_builder(order: np.ndarray):
        seen_orders.append(order.copy())
        bed = builder(order)
        # Check every month slot in the first 3 resamples keeps donor daily returns & firms whole
        if len(seen_orders) <= 3:
            p = bed.panel
            assert p.daily_ret is not None and p.days is not None
            per = p.days.to_period("M")
            assert int((per == (end_per + 1)).sum()) == 1
            for k, donor_idx in enumerate(order):
                slot_rows = p.daily_ret[np.asarray(per == builder.periods[k])]
                np.testing.assert_allclose(slot_rows, donor_daily[int(donor_idx)], equal_nan=True)
                np.testing.assert_array_equal(p.firms[k], donor_firms[int(donor_idx)])
        return bed

    tracking_builder.n_months = builder.n_months  # type: ignore[attr-defined]

    out = st.input_bootstrap("A02", tracking_builder, B=6, seed=SEED, cfg=cfg, blocks=[6.0, 12.0])
    assert len(seen_orders) >= 12  # 6 draws per block x 2 blocks
    assert out["longest_block"] == 12.0
    assert set(out["by_benchmark"]) == {"B1", "B"}
    for bname in ("B1", "B"):
        for m in (60, 84):
            cell = out["by_benchmark"][bname][m]
            assert cell["E1_lo"] <= cell["E1_hi"]
            assert cell["E2_lo"] <= cell["E2_hi"]
            # Widest CI must envelope every per-block CI
            for blk in (6.0, 12.0):
                bcell = cell["by_block"][blk]
                assert cell["E1_lo"] <= bcell["E1_lo"] + 1e-12
                assert cell["E1_hi"] >= bcell["E1_hi"] - 1e-12
                assert cell["E2_lo"] <= bcell["E2_lo"] + 1e-12
                assert cell["E2_hi"] >= bcell["E2_hi"] - 1e-12
            # n_eff at top level matches the longest block (12.0)
            long_neff = cell["by_block"][12.0]["n_eff"]
            if np.isnan(long_neff):
                assert np.isnan(cell["n_eff"])
            else:
                assert cell["n_eff"] == pytest.approx(long_neff)

    # Zero-variance benchmark twin (A00 vs B): n_eff is NaN cleanly, no warning or ZeroDivisionError
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_zero = st.input_bootstrap(
            "A00", builder, B=4, seed=SEED, cfg=cfg, blocks=[6.0], rule=br.NULL_RULE
        )
    assert np.isnan(out_zero["by_benchmark"]["B"][60]["n_eff"])
    assert np.isnan(out_zero["by_benchmark"]["B"][84]["n_eff"])


# ---- ruling R27: placebos keep turnover and trigger frequency (findings F1, F3, F4) ------


def _circular_runs(x: np.ndarray) -> list[int]:
    """Sorted spell lengths of a sequence read as a circle (rows = states)."""
    flat = np.asarray(x).reshape(len(x), -1)
    n = len(flat)
    change = [i for i in range(n) if (flat[i] != flat[i - 1]).any()]  # i - 1 wraps at 0
    if not change:
        return [n]
    return sorted((change[(j + 1) % len(change)] - c) % n or n for j, c in enumerate(change))


def _linear_switches(x: np.ndarray) -> int:
    flat = np.asarray(x).reshape(len(x), -1)
    return int((flat[1:] != flat[:-1]).any(axis=1).sum())


def test_matched_selection_keeps_size_and_replacement_count() -> None:
    """R27: each month the placebo holds as many names as the real rule and replaces as many
    as it did; a held name that stops being selectable is a forced replacement."""
    real = np.zeros((6, 6), dtype=bool)
    real[0, [0, 1]] = True
    real[1, [0, 1]] = True  # no change
    real[2, [0, 2]] = True  # one replaced
    real[3, [3, 4]] = True  # both replaced
    real[5, [0, 1, 2]] = True  # empty month 4 resets; then a fresh set of 3
    selectable = np.ones((6, 6), dtype=bool)
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = st.matched_selection(real, selectable, rng)
        assert list(p.sum(axis=1)) == [2, 2, 2, 2, 0, 3]
        assert (p[1] == p[0]).all()
        assert int((p[2] & ~p[1]).sum()) == 1 and int((p[3] & ~p[2]).sum()) == 2
    # A held name no longer selectable leaves even when the real rule replaced nothing.
    sel2 = np.ones((2, 6), dtype=bool)
    real2 = np.zeros((2, 6), dtype=bool)
    real2[:, [0, 1]] = True
    for seed in range(20):
        p2 = st.matched_selection(real2, sel2, np.random.default_rng(seed))
        sel2b = sel2.copy()
        sel2b[1, np.flatnonzero(p2[0])[0]] = False
        p3 = st.matched_selection(real2, sel2b, np.random.default_rng(seed))
        assert int(p3[1].sum()) == 2 and not (p3[1] & ~sel2b[1]).any()


def test_selection_placebo_matches_real_replacements_per_rebalance() -> None:
    """R27 / F1: the A02 placebo replaces at each rebalance exactly as many holdings as the
    real rule replaced that month, holds as many, picks only selectable names, and still
    differs from the real picks; its turnover is close to the real rule's (F4)."""
    import beat_qqq_data as bd
    import beat_qqq_rules as br
    import beat_qqq_sim as sim

    kf, cfg = _synthetic_confirm_kf(seed=101)
    bed = bd.build_confirm_bed(kf, cfg)
    rule = br.CONFIGS["A02"]
    cache: dict = {}
    p_rule = st.make_placebo_rule(rule, bed, np.random.default_rng(11), cache)
    real, selectable = st._real_selection(rule, bed, cache)
    plac = p_rule.sel_mask
    lo, hi = int(bed.starts.min()), int(bed.starts.max()) + H - 1
    for t in range(lo, hi + 1):
        assert int(plac[t].sum()) == int(real[t].sum())
        assert int((plac[t] & ~plac[t - 1]).sum()) == int((real[t] & ~real[t - 1]).sum())
        assert not (plac[t] & ~selectable[t]).any()
    assert (plac[lo : hi + 1] != real[lo : hi + 1]).any()
    real_turn = float(np.mean(sim.simulate(rule, bed).turnover))
    res = st.placebo("A02", bed, n=6, seed=SEED, cfg=cfg)
    assert res["turnover"].shape == (6,)
    assert res["turnover_median"] == pytest.approx(real_turn, rel=0.15)


def test_timing_placebo_keeps_switch_count_and_spell_lengths() -> None:
    """R27 / F1: the A06 placebo is the real on/off sequence circularly shifted within the
    active span: the same risk-on count, the same linear switch count, the same circular
    spell lengths, and never a near-zero shift that would replay the signal."""
    import beat_qqq_data as bd
    import beat_qqq_rules as br

    kf, cfg = _synthetic_confirm_kf(seed=101)
    bed = bd.build_confirm_bed(kf, cfg)
    rule = br.CONFIGS["A06"]
    lo, hi = int(bed.starts.min()), int(bed.starts.max()) + H - 1
    real = np.array([rule.target(t, bed) for t in range(lo, hi + 1)])
    assert _linear_switches(real) > 4
    rng = np.random.default_rng(7)
    for _ in range(5):
        p_rule = st.make_placebo_rule(rule, bed, rng, {})
        plac = np.array([p_rule.target(t, bed) for t in range(lo, hi + 1)])
        assert _linear_switches(plac) == _linear_switches(real)
        assert _circular_runs(plac) == _circular_runs(real)
        b = bed.col["B"]
        assert int((plac[:, b] > 0.5).sum()) == int((real[:, b] > 0.5).sum())
        shift = next(k for k in range(len(real)) if np.array_equal(np.roll(real, k, axis=0), plac))
        assert min(shift, len(real) - shift) >= st.PLACEBO_MIN_SHIFT


def test_runup_placebo_flags_as_many_industries_with_same_spells() -> None:
    """R27 / F3: the A18 placebo flags exactly as many distinct industries over the active
    span as the real rule, each with the real spell lengths (industries permuted, time
    shifted), where the old cell permutation spread hits over more industries."""
    import dataclasses

    import beat_qqq_data as bd
    import beat_qqq_rules as br

    kf, cfg = _synthetic_confirm_kf(seed=101)
    bed = bd.build_confirm_bed(kf, cfg)
    lo, hi = int(bed.starts.min()), int(bed.starts.max()) + H - 1
    univ = bed.universes["kf49"]
    crafted = np.zeros((len(bed.panel.month_ends), len(bed.panel.assets)), dtype=bool)
    crafted[lo + 10 : lo + 22, univ[0]] = True  # one 12-month run-up spell
    crafted[lo + 40 : lo + 45, univ[1]] = True  # one 5-month spell
    crafted[lo + 90 : lo + 93, univ[1]] = True  # and a second, 3 months

    @dataclasses.dataclass(frozen=True, eq=False)
    class _Crafted(br.RunupExit):
        def runup(self, lo_: int, t: int, bed_: bd.Bed) -> np.ndarray:
            return crafted[lo_ : t + 1]

    rule = _Crafted("A18_on_A01", inner=br.ShortMomentum("A01"))
    real = crafted[lo : hi + 1][:, univ]
    rng = np.random.default_rng(3)
    for _ in range(5):
        p_rule = st.make_placebo_rule(rule, bed, rng, {})
        plac = p_rule.runup_mask[lo : hi + 1][:, univ]
        assert int(plac.any(axis=0).sum()) == int(real.any(axis=0).sum()) == 2
        assert int(plac.sum()) == int(real.sum())
        runs_p = sorted(r for j in range(plac.shape[1]) for r in _true_runs(plac[:, j]))
        assert runs_p == [3, 5, 12]  # circular spells: a rotation never changes them
        assert isinstance(p_rule.inner, st._MatchShortMom)


def _true_runs(col: np.ndarray) -> list[int]:
    """Spell lengths of True in a column read as a circle."""
    n = len(col)
    if col.all():
        return [n]
    start = int(np.flatnonzero(~col)[0])
    c = np.roll(col, -start)
    out, run = [], 0
    for v in c:
        if v:
            run += 1
        elif run:
            out.append(run)
            run = 0
    if run:
        out.append(run)
    return out
