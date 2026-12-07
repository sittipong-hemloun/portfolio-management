"""Inference for `make beat-qqq-test` (spec sections 5, 7 and 8; rulings R21-R24).

- `endpoints`: E1 = ln(median W_k) - ln(median W_B) and E2 = P(W_k > W_B (1 + 1e-9)) - 0.5
  (a tie is not a beat), with the regret tail of W_k / W_B.
- `scorecard`: path facts per cohort (TWR drawdown, loss against the cash paid in, drawdown
  and longest trailing run of W_k / W_B), each as the median and the worst cohort.
- `calendar_series`: the C series, the calendar-time mean of the live cohorts' monthly log
  active return with the fixed age weights w_j (the cash paid in by age j).
- `output_bootstrap` / `output_pvalues`: one-sided p for mean(C) > 0 from a stationary
  bootstrap (Politis-Romano), recentred on the sample mean of the logs; each column's p
  depends on that column only ("pw" block per column, ruling R22).
- `bootstrap_means` / `common_pw_block`: the resampling engine and the one block a joint
  procedure (StepM, SPA) takes from its caller.
- `stepm` / `spa`: the family tests on C (Romano-Wolf 2005 studentized stepdown; Hansen 2005
  lower / consistent / upper p), one common block and the same rows for every column.
- `pbo_cscv` / `cscv_logits`: probability of backtest overfitting by combinatorially
  symmetric cross-validation (Bailey, Borwein, Lopez de Prado & Zhu 2017).
- `deflated_sharpe` / `expected_max_sharpe`: the deflated Sharpe ratio (Bailey & Lopez de
  Prado 2014) on the information ratio of C.
- `episodes` / `loeo` / `top2_block_share`: the benchmark's drawdown episodes, the mean of C
  with one episode left out, and the share of C in its two best calendar blocks.
- `cohort_block_ci`: approximate 90% CIs of E1 and E2 from circular blocks of cohorts, and
  `n_eff` = p(1 - p) / Var_boot(p) for p = P(beat).
- `hac_se`: Newey-West / Hansen-Hodrick standard error of a mean, a cross-check only.
- `make_placebo_rule` / `placebo`: matched-mechanics random procedures for spec §7 / §8 R4
  (ruling R27: same turnover for selection rules, circularly shifted timing / flags).
- `ConfirmBedBuilder` / `make_confirm_bed_builder` / `input_bootstrap`: stationary whole-month
  block resampling preserving intra-month daily returns & firm counts for 90% CIs and `n_eff`.

No I/O and no verdicts (those are `beat_qqq_test`'s). Bootstrap sizes, block lengths and seeds
are arguments: the CLI reads them from `beat_qqq_test.boot` in run.yaml.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import beat_qqq_data as bd  # noqa: E402
import beat_qqq_rules as br  # noqa: E402
import beat_qqq_sim as sim  # noqa: E402
from beat_qqq_sim import SimResult, cash_schedule  # noqa: E402
from kfrench import KFData  # noqa: E402

# Spec section 5 definitions (not tunable): a beat needs W_k > W_B (1 + TIE_TOL); the
# scorecard's regret tail is the 10th percentile of W_k / W_B and the shares above 1.10 and
# below 0.80 (also "trailing the benchmark by more than 20%").
TIE_TOL = 1e-9
COIN = 0.5
TAIL_PCT = 10.0
RATIO_UP = 1.10
RATIO_DOWN = 0.80
CI_PCTS = (5.0, 95.0)  # a 90% percentile interval
# Spec section 7: the block grid entry "pw" is max(Politis-White, 3) months.
PW_ENTRY = "pw"
PW_FLOOR = 3.0
# A C column whose range is at most this (log return a month) has no variance: p = 1.
ZERO_VAR_TOL = 1e-12
# Politis-White (2004) with the Patton-Politis-White (2009) correction: K_n lags in a row
# under c sqrt(log10(n) / n) end the autocorrelation search.
PW_KN_MIN = 5
PW_C = 2.0
BOOT_CHUNK = 1000  # bootstrap draws per batch: bounds the (draws x T) count matrix
SPA_VERSIONS = ("lower", "consistent", "upper")
EULER_GAMMA = 0.5772156649015329  # Euler-Mascheroni, in the expected maximum Sharpe ratio


# ---- inputs ----------------------------------------------------------------------------


def _pairs(w_k: np.ndarray, w_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cohorts with a finite wealth on both sides (flex exits leave NaN), both > 0."""
    wk, wb = np.asarray(w_k, dtype=float), np.asarray(w_b, dtype=float)
    if wk.ndim != 1 or wk.shape != wb.shape:
        raise ValueError(f"w_k and w_b: shapes {wk.shape}, {wb.shape}; need equal 1-D")
    keep = np.isfinite(wk) & np.isfinite(wb)
    if not keep.any():
        raise ValueError("no cohort has a finite wealth on both sides")
    wk, wb = wk[keep], wb[keep]
    if (wk <= 0).any() or (wb <= 0).any():
        raise ValueError("wealth must be > 0")
    return wk, wb


def _beats(wk: np.ndarray, wb: np.ndarray) -> np.ndarray:
    return wk > wb * (1.0 + TIE_TOL)


def _same_cohorts(res_k: SimResult, res_b: SimResult) -> None:
    if not np.array_equal(res_k.starts, res_b.starts):
        raise ValueError("res_k and res_b must cover the same starts")
    if res_k.wealth.shape != res_b.wealth.shape or (
        res_k.cohort_ret.shape != res_b.cohort_ret.shape
    ):
        raise ValueError("res_k and res_b: wealth / cohort_ret shapes differ")


def _complete_rows(C: np.ndarray) -> np.ndarray:
    """T x K with every row that is NaN in any column dropped (no cohort live there)."""
    x = np.asarray(C, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError(f"C: {x.ndim} dimensions, expected T x K")
    x = x[~np.isnan(x).any(axis=1)]
    if not np.isfinite(x).all():
        raise ValueError("C has an infinite value")
    if len(x) < 2:
        raise ValueError("C has fewer than 2 rows with every column present")
    return x


# ---- endpoints and scorecard (spec section 5) ------------------------------------------


def endpoints(w_k: np.ndarray, w_b: np.ndarray) -> dict[str, float]:
    """E1, E2 and the regret tail of W_k / W_B over the cohorts finite on both sides.

    E2 counts a tie as not beating (Review Focus 4). `n` is the number of cohorts counted.
    """
    wk, wb = _pairs(w_k, w_b)
    ratio = wk / wb
    return {
        "E1": float(np.log(np.median(wk)) - np.log(np.median(wb))),
        "E2": float(_beats(wk, wb).mean() - COIN),
        "p10_ratio": float(np.percentile(ratio, TAIL_PCT)),
        "p_ratio_gt_110": float(np.mean(ratio > RATIO_UP)),
        "p_ratio_lt_080": float(np.mean(ratio < RATIO_DOWN)),
        "median_w": float(np.median(wk)),
        "n": float(len(wk)),
    }


def _max_dd(level: np.ndarray) -> np.ndarray:
    """Per row: the deepest fall below the running peak (<= 0)."""
    return (level / np.maximum.accumulate(level, axis=1) - 1.0).min(axis=1)


def _longest_run(flag: np.ndarray) -> np.ndarray:
    """Per row: the longest run of consecutive True."""
    count = np.cumsum(flag, axis=1)
    reset = np.maximum.accumulate(np.where(flag, 0, count), axis=1)
    return (count - reset).max(axis=1)


def _cost_basis(cash: np.ndarray | None, n_c: int, hz: int) -> np.ndarray:
    """Cash paid in by each wealth column (C x H+1): column 0 is valued right after the
    age-0 purchase (basis = the age-0 cash); column a >= 1 before fill a's cash (basis = the
    cash of ages 0..a-1)."""
    c = cash_schedule()[:hz] if cash is None else np.asarray(cash, dtype=float)
    if c.ndim == 1:
        c = np.broadcast_to(c, (n_c, len(c)))
    if c.shape != (n_c, hz):
        raise ValueError(f"cash: shape {c.shape}, expected ({hz},) or ({n_c}, {hz})")
    cum = np.cumsum(c, axis=1)
    return np.concatenate([cum[:, :1], cum], axis=1)


def scorecard(
    res_k: SimResult, res_b: SimResult, *, m: int | None = None, cash: np.ndarray | None = None
) -> dict[str, float]:
    """Path facts of `res_k` against `res_b` (same starts) over ages 0..m (default H).

    Per cohort, reported as the median and the worst cohort (ruling R21):
    - `twr_maxdd`: max drawdown of the compounded `cohort_ret` (level 1 before month 0);
    - `basis_loss`: the lowest wealth / cash paid in so far - 1 (`cash`: the schedule given
      to `simulate`, default `cash_schedule()` cut to the result's H months);
    - `rel_maxdd` and `rel_trail_months`: max drawdown of W_k / W_B and its longest run of
      month-ends below its running peak (more than TIE_TOL below, so float noise in a
      benchmark twin is no trailing);
    - `rel_below_parity_months`: the longest run of month-ends with W_k / W_B < 1 (by more
      than TIE_TOL: a tie is not below), ruling R24. A ratio flat at 0.95 is below parity
      throughout but never trails its own peak.
    Also `p_trail_gt_20`, the share of cohorts with W_k / W_B < 0.80 at some month-end, and
    `turnover_mean`, the mean annual one-sided turnover over the full H months (SimResult
    keeps no monthly sales, so it does not follow `m`).
    """
    _same_cohorts(res_k, res_b)
    n_c, hz = res_k.cohort_ret.shape
    cut = hz if m is None else int(m)
    if not 1 <= cut <= hz:
        raise ValueError(f"m = {cut}: must be in 1..{hz}")
    wk, wb = res_k.wealth[:, : cut + 1], res_b.wealth[:, : cut + 1]
    rk = res_k.cohort_ret[:, :cut]
    if not (np.isfinite(wk).all() and np.isfinite(wb).all() and np.isfinite(rk).all()):
        raise ValueError("scorecard: a wealth or cohort return is not finite")
    if (wk <= 0).any() or (wb <= 0).any():
        raise ValueError("scorecard: wealth must be > 0")
    twr = _max_dd(np.cumprod(np.concatenate([np.ones((n_c, 1)), 1.0 + rk], axis=1), axis=1))
    loss = (wk / _cost_basis(cash, n_c, hz)[:, : cut + 1] - 1.0).min(axis=1)
    rel = wk / wb
    rel_dd = _max_dd(rel)
    trail = _longest_run(rel < np.maximum.accumulate(rel, axis=1) * (1.0 - TIE_TOL))
    below = _longest_run(rel < 1.0 - TIE_TOL)
    return {
        "twr_maxdd_median": float(np.median(twr)),
        "twr_maxdd_worst": float(twr.min()),
        "basis_loss_median": float(np.median(loss)),
        "basis_loss_worst": float(loss.min()),
        "rel_maxdd_median": float(np.median(rel_dd)),
        "rel_maxdd_worst": float(rel_dd.min()),
        "rel_trail_months_median": float(np.median(trail)),
        "rel_trail_months_worst": float(trail.max()),
        "rel_below_parity_months_median": float(np.median(below)),
        "rel_below_parity_months_worst": float(below.max()),
        "p_trail_gt_20": float(np.mean((rel < RATIO_DOWN).any(axis=1))),
        "turnover_mean": float(np.mean(res_k.turnover)),
    }


# ---- the calendar-time series C (spec section 5) ---------------------------------------


def age_weights(h: int) -> np.ndarray:
    """w_j for ages 0..h-1: the cash paid in by age j, cumsum(cash_schedule()), which is
    0.2 + 0.8 min(j+1, 60) / 60 under the locked lump and months, and 1 from age 60 on.
    Fixed: a cash-flow stress does not change them."""
    w = np.cumsum(cash_schedule())
    if not 1 <= h <= len(w):
        raise ValueError(f"h = {h}: must be in 1..{len(w)}")
    return w[:h]


def calendar_series(res_k: SimResult, res_b: SimResult, h: int, T: int) -> np.ndarray:
    """C over calendar rows 0..T-1: at row t, the w_j-weighted mean over the cohorts live at
    ages j < h of ln(1 + r_k) - ln(1 + r_B), each cohort with its own `cohort_ret` rows on
    both sides. NaN where no cohort is live."""
    _same_cohorts(res_k, res_b)
    h, T = int(h), int(T)
    w = age_weights(h)
    if h > res_k.cohort_ret.shape[1]:
        raise ValueError(f"h = {h} exceeds the {res_k.cohort_ret.shape[1]} simulated months")
    s = np.asarray(res_k.starts, dtype=int)
    if len(s) and (s.min() < 0 or s.max() + h > T):
        raise ValueError(f"T = {T}: rows of starts {s.min()}..{s.max()} + {h} months fall outside")
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.log1p(res_k.cohort_ret[:, :h]) - np.log1p(res_b.cohort_ret[:, :h])
    if not np.isfinite(d).all():
        raise ValueError("calendar_series: a cohort return is NaN or -100%")
    rows = (s[:, None] + np.arange(h)[None, :]).ravel()
    wj = np.broadcast_to(w, d.shape)
    num = np.bincount(rows, weights=(wj * d).ravel(), minlength=T)
    den = np.bincount(rows, weights=wj.ravel(), minlength=T)
    out = np.full(T, np.nan)
    live = den > 0
    out[live] = num[live] / den[live]
    return out


# ---- stationary bootstrap and Politis-White (spec section 7) ---------------------------


def _stationary_batch(n: int, T: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """n draws (n x T) of Politis-Romano indices: each step starts a new block at a uniform
    row with probability 1 / mean_block (always at step 0), else takes the next row, wrapping
    from T-1 to 0. Block lengths are geometric with mean `mean_block`."""
    if T < 1:
        raise ValueError(f"T = {T}: need at least one row")
    if not (np.isfinite(mean_block) and mean_block >= 1.0):
        raise ValueError(f"mean block length {mean_block}: must be >= 1")
    new = rng.random((n, T)) < 1.0 / mean_block
    new[:, 0] = True
    first = rng.integers(0, T, size=(n, T))
    step = np.arange(T)
    head = np.maximum.accumulate(np.where(new, step, 0), axis=1)
    return (np.take_along_axis(first, head, axis=1) + step - head) % T


def stationary_indices(T: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One stationary-bootstrap draw of row indices (T,), geometric blocks with mean
    `mean_block`, circular wrap."""
    return _stationary_batch(1, int(T), float(mean_block), rng)[0]


def bootstrap_means(
    X: np.ndarray, mean_block: float, B: int, rng: np.random.Generator
) -> np.ndarray:
    """Column means of B stationary-bootstrap resamples of the rows of X (T x K), the same
    rows for every column: B x K. Counts each row's draws instead of gathering X[idx], and
    takes each column on its own (a contiguous copy), so a column's means are bit-for-bit
    the same whatever other columns X holds. Joint procedures pass one common block here.
    X must be 2-D and finite (drop incomplete rows first, as `_complete_rows`)."""
    x = np.asarray(X, dtype=float)
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError(f"X: shape {x.shape}; need a 2-D T x K array with T >= 1")
    if not np.isfinite(x).all():
        raise ValueError("X has a value that is not finite: drop incomplete rows first")
    T = x.shape[0]
    cols = [np.ascontiguousarray(x[:, j]) for j in range(x.shape[1])]
    out = np.empty((int(B), len(cols)))
    for lo in range(0, int(B), BOOT_CHUNK):
        n = min(BOOT_CHUNK, int(B) - lo)
        idx = _stationary_batch(n, T, float(mean_block), rng)
        flat = (np.arange(n)[:, None] * T + idx).ravel()
        counts = np.bincount(flat, minlength=n * T).reshape(n, T).astype(float)
        for j, col in enumerate(cols):
            out[lo : lo + n, j] = counts @ col / T
    return out


def _flat_top(u: np.ndarray) -> np.ndarray:
    """Politis-Romano flat-top kernel: 1 to 0.5, falling linearly to 0 at 1."""
    a = np.abs(u)
    return np.where(a <= 0.5, 1.0, np.where(a <= 1.0, 2.0 * (1.0 - a), 0.0))


def _pw_bandwidth(rho: np.ndarray, n: int, kn: int) -> int:
    """m-hat: the first lag starting K_n autocorrelations in a row under the bound (else the
    last significant lag), as in Patton's reference code."""
    small = np.abs(rho) < PW_C * math.sqrt(math.log10(n) / n)
    for lag in range(1, len(rho) - kn + 2):
        if small[lag - 1 : lag - 1 + kn].all():
            return lag
    big = np.flatnonzero(~small)
    return int(big[-1]) + 1 if len(big) else 1


def politis_white(x: np.ndarray) -> float:
    """Optimal mean block length for the stationary bootstrap of `x` (Politis & White 2004,
    corrected by Patton, Politis & White 2009), at least 1 and at most
    ceil(min(3 sqrt(n), n / 3)). A constant series has no dependence: 1."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    if n < 2 or not np.isfinite(x).all():
        raise ValueError("politis_white: need at least 2 finite values")
    e = x - x.mean()
    if np.ptp(x) <= ZERO_VAR_TOL:
        return 1.0
    kn = max(PW_KN_MIN, math.ceil(math.sqrt(math.log10(n))))
    m_max = min(math.ceil(math.sqrt(n)) + kn, n - 1)
    b_max = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))
    acv = np.array([e[k:] @ e[: n - k] / n for k in range(m_max + 1)])
    big_m = min(2 * _pw_bandwidth(acv[1:] / acv[0], n, kn), m_max)
    k = np.arange(1, big_m + 1)
    lam = _flat_top(k / big_m)
    g = 2.0 * float(np.sum(lam * k * acv[1 : big_m + 1]))
    long_run = float(acv[0] + 2.0 * np.sum(lam * acv[1 : big_m + 1]))
    d_sb = 2.0 * long_run**2
    if d_sb <= 0.0:
        return float(b_max) if g != 0.0 else 1.0
    b = (2.0 * g**2 / d_sb) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(min(max(b, 1.0), b_max))


# ---- output bootstrap p-values ---------------------------------------------------------


@dataclass(frozen=True)
class OutputBoot:
    """`output_bootstrap` per column (K) and block-grid entry (G).

    `p`, `se` (bootstrap SD of the mean), `t` (mean / se), `block` (the mean block length
    each column was resampled with): K x G; `mean`: K; `rows`: complete rows resampled.
    """

    p: np.ndarray
    se: np.ndarray
    t: np.ndarray
    mean: np.ndarray
    block: np.ndarray
    rows: int


def _pw_block(col: np.ndarray) -> float:
    return max(PW_FLOOR, politis_white(col))


def _block_lengths(entry: float | str, cols: Sequence[np.ndarray]) -> np.ndarray:
    """A grid entry as one mean block length per column (ruling R22): "pw" is
    max(Politis-White of that column, 3); a number is the same length for every column."""
    if isinstance(entry, str):
        if entry != PW_ENTRY:
            raise ValueError(f"block grid entry {entry!r}: a number or {PW_ENTRY!r}")
        return np.array([_pw_block(c) for c in cols], dtype=float)
    length = float(entry)
    if not (np.isfinite(length) and length >= 1.0):
        raise ValueError(f"block length {entry}: must be >= 1")
    return np.full(len(cols), length)


def common_pw_block(C: np.ndarray) -> float:
    """One block for a joint procedure (StepM, SPA): the largest per-column "pw" block,
    max over columns of max(Politis-White, 3), on the rows complete in every column. Pass it
    to `bootstrap_means`, or as a numeric grid entry to `output_bootstrap`."""
    x = _complete_rows(C)
    cols = [np.ascontiguousarray(x[:, j]) for j in range(x.shape[1])]
    return max([PW_FLOOR, *(_pw_block(c) for c in cols)])


def _one_sided(bm: np.ndarray, m: float, B: int) -> tuple[float, float, float]:
    """p, se, t of one column from its bootstrap means (recentred on m); a zero SD gives
    (1, 0, 0)."""
    sd = float(bm.std(ddof=1))
    if not sd > 0:
        return 1.0, 0.0, 0.0
    return (1.0 + float(np.sum(bm - m >= m))) / (B + 1.0), sd, m / sd


def output_bootstrap(C: np.ndarray, blocks: Sequence[float | str], B: int, seed: int) -> OutputBoot:
    """One-sided bootstrap test of H0: mean(C_k) <= 0 for each column of C (T x K, or T).

    Rows NaN in any column are dropped from every column (the configs share their starts,
    so the pattern is the same in every column). Each column is resampled with its own block
    length for each grid entry g ("pw" = max(Politis-White of that column, 3), ruling R22):
    B stationary-bootstrap resamples of its rows from a fresh generator
    `SeedSequence(seed).spawn(G)[g]` give the means m*_b; recentred on the sample mean m:
        p = (1 + #{b: m*_b - m >= m}) / (B + 1),
    the same ordering as the studentized t*_b = (m*_b - m) / se, se = SD of m*_b.
    Columns with the same length draw the same rows (the numeric entries resample whole rows
    across columns), and a column's p, se, t and block are the same alone or in any family.
    A column with no variance (range <= ZERO_VAR_TOL, e.g. a benchmark twin with C == 0)
    gets p = 1, se = 0 and t = 0, never NaN (Review Focus 4).
    """
    if int(B) < 2:
        raise ValueError(f"B = {B}: need at least 2 draws")
    x = _complete_rows(C)
    cols = [np.ascontiguousarray(x[:, j]) for j in range(x.shape[1])]
    k, g_n = len(cols), len(blocks)
    mean = np.array([c.mean() for c in cols])
    live = np.array([np.ptp(c) > ZERO_VAR_TOL for c in cols], dtype=bool)
    p, se, t, length = (np.zeros((k, g_n)) for _ in range(4))
    p[:] = 1.0
    for g, seq in enumerate(np.random.SeedSequence(int(seed)).spawn(g_n)):
        length[:, g] = _block_lengths(blocks[g], cols)
        for block in np.unique(length[live, g]):
            group = np.flatnonzero(live & (length[:, g] == block))
            bm = bootstrap_means(x[:, group], block, int(B), np.random.default_rng(seq))
            for i, j in enumerate(group):
                bm_j = np.ascontiguousarray(bm[:, i])
                p[j, g], se[j, g], t[j, g] = _one_sided(bm_j, float(mean[j]), int(B))
    return OutputBoot(p, se, t, mean, length, len(x))


def output_pvalues(C: np.ndarray, blocks: Sequence[float | str], B: int, seed: int) -> np.ndarray:
    """K x len(blocks) one-sided p-values for mean(C) > 0 (see `output_bootstrap`)."""
    return output_bootstrap(C, blocks, B, seed).p


# ---- cohort-block CI (spec section 5) --------------------------------------------------


def cohort_block_ci(
    w_k: np.ndarray, w_b: np.ndarray, block: int, B: int, seed: int
) -> dict[str, float]:
    """Approximate 90% percentile CIs of E1 and E2 from B resamples of circular blocks of
    `block` consecutive cohorts (in start order, cohorts finite on both sides), and
    n_eff = p(1 - p) / Var_boot(p) with p = P(beat) of the sample. n_eff is NaN when the
    resampled p never varies (p = 0 or 1, or one block covers every cohort)."""
    wk, wb = _pairs(w_k, w_b)
    n, block, B = len(wk), int(block), int(B)
    if block < 1 or B < 2:
        raise ValueError(f"block = {block}, B = {B}: need block >= 1 and B >= 2")
    rng = np.random.default_rng(int(seed))
    heads = rng.integers(0, n, size=(B, math.ceil(n / block)))
    idx = ((heads[:, :, None] + np.arange(block)) % n).reshape(B, -1)[:, :n]
    e1 = np.log(np.median(wk[idx], axis=1)) - np.log(np.median(wb[idx], axis=1))
    beat = _beats(wk, wb)
    p_boot = beat[idx].mean(axis=1)
    p_hat = float(beat.mean())
    var = float(p_boot.var(ddof=1))
    lo, hi = CI_PCTS
    return {
        "E1_lo": float(np.percentile(e1, lo)),
        "E1_hi": float(np.percentile(e1, hi)),
        "E2_lo": float(np.percentile(p_boot - COIN, lo)),
        "E2_hi": float(np.percentile(p_boot - COIN, hi)),
        "p_beat": p_hat,
        "n_eff": p_hat * (1.0 - p_hat) / var if var > 0 else float("nan"),
    }


# ---- HAC cross-check (spec section 7) --------------------------------------------------


def hac_se(d: np.ndarray, lag: int, kind: str) -> float:
    """Standard error of mean(d) from a HAC long-run variance: `kind` "nw" (Newey-West,
    Bartlett weights 1 - k / (lag + 1)) or "hh" (Hansen-Hodrick, weight 1 to `lag`, the
    overlap of h-month windows is lag = h - 1). A negative Hansen-Hodrick variance gives NaN.
    """
    if kind not in ("nw", "hh"):
        raise ValueError(f"kind {kind!r}: 'nw' or 'hh'")
    x = np.asarray(d, dtype=float).ravel()
    n = len(x)
    if n < 2 or not np.isfinite(x).all():
        raise ValueError("hac_se: need at least 2 finite values")
    lag = int(lag)
    if lag < 0:
        raise ValueError(f"lag = {lag}: must be >= 0")
    e = x - x.mean()
    top = min(lag, n - 1)
    gam = np.array([e[k:] @ e[: n - k] / n for k in range(top + 1)])
    k = np.arange(1, top + 1)
    w = 1.0 - k / (lag + 1.0) if kind == "nw" else np.ones(top)
    lrv = float(gam[0] + 2.0 * np.sum(w * gam[1:]))
    return math.sqrt(lrv / n) if lrv >= 0 else float("nan")


# ---- family tests: StepM and SPA (spec section 7; rulings R22, R23) --------------------


@dataclass(frozen=True)
class _Joint:
    """One set of stationary-bootstrap draws shared by every column (K).

    `t` = mean / se per column (se = bootstrap SD of the mean), `live` (se > 0; a dead
    column has t = 0), `z` (B x K) = (m*_b - m) / se, 0 in a dead column, and `n`, the
    complete rows resampled. t = sqrt(n) mean / omega with omega = sqrt(n) se, the scale of
    Romano-Wolf and Hansen.
    """

    t: np.ndarray
    live: np.ndarray
    z: np.ndarray
    n: int


def _joint_draws(
    C: np.ndarray, B: int, block: float, seed: int, *, min_rows: int = 2, who: str = "stepm"
) -> _Joint:
    """Rows NaN in any column dropped (ruling R23: the caller stacks C(60) and C(84), so only
    rows live at both horizons stay), checked against `min_rows`, then B resamples of whole
    rows with the caller's one mean block length (ruling R22), the same rows for every
    column. A column with no variance (range <= ZERO_VAR_TOL, e.g. the benchmark twin) is
    dead: never divided by."""
    if int(B) < 2:
        raise ValueError(f"B = {B}: need at least 2 draws")
    x = _complete_rows(C)
    if len(x) < min_rows:
        raise ValueError(f"{who}: {len(x)} complete rows; need at least {min_rows}")
    bm = bootstrap_means(x, float(block), int(B), np.random.default_rng(int(seed)))
    mean = x.mean(axis=0)
    sd = bm.std(axis=0, ddof=1)
    live = (np.ptp(x, axis=0) > ZERO_VAR_TOL) & (sd > 0)
    safe = np.where(live, sd, 1.0)
    z = np.where(live, (bm - mean) / safe, 0.0)
    return _Joint(np.where(live, mean / safe, 0.0), live, z, len(x))


def _tail_p(draws: np.ndarray, stat: np.ndarray | float, B: int) -> np.ndarray:
    """(1 + #{draws >= stat}) / (B + 1) per stat, the finite-B convention of R21."""
    s = np.atleast_1d(np.asarray(stat, dtype=float))
    return (1.0 + (draws[:, None] >= s[None, :]).sum(axis=0)) / (B + 1.0)


def stepm(C: np.ndarray, alpha: float, B: int, block: float, seed: int) -> np.ndarray:
    """Romano-Wolf (2005) studentized stepdown test of H0_k: mean(C_k) <= 0, one column per
    hypothesis (T x K). Returns K booleans, True = rejected (mean > 0) with familywise error
    `alpha`.

    t_k = sqrt(n) mean_k / omega_k, omega_k the bootstrap SD of sqrt(n) mean*_k. Each step
    takes the max over the columns not yet rejected of the recentred, studentized draws
    sqrt(n)(mean*_k - mean_k) / omega_k, and rejects every positive t_k with
    (1 + #{max* >= t_k}) / (B + 1) <= alpha (the bootstrap critical value with the R21
    finite-B convention); it repeats on the rest until a step rejects nothing. The draws are
    made once, from `default_rng(seed)` with mean block `block` (`common_pw_block` from the
    caller, ruling R22). A dead column is never rejected and never enters the max.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha = {alpha}: must be in (0, 1)")
    j = _joint_draws(C, B, block, seed)
    rejected = np.zeros(len(j.t), dtype=bool)
    active = j.live.copy()
    while active.any():
        cand = np.flatnonzero(active & (j.t > 0))
        if not len(cand):
            break
        p = _tail_p(j.z[:, active].max(axis=1), j.t[cand], int(B))
        new = cand[p <= float(alpha)]
        if not len(new):
            break
        rejected[new] = True
        active[new] = False
    return rejected


def spa(C: np.ndarray, B: int, block: float, seed: int) -> dict[str, float]:
    """Hansen (2005) test for superior predictive ability on C (T x K), H0: every
    mean(C_k) <= 0. Returns the `lower`, `consistent` and `upper` p-values.

    T = max(0, max_k sqrt(n) mean_k / omega_k), omega_k the bootstrap SD of sqrt(n) mean*_k.
    Each version recentres the draws at g(mean_k), T*_b = max(0, max_k sqrt(n)(mean*_k -
    g(mean_k)) / omega_k):
    - lower: g(x) = max(x, 0);
    - consistent: g(x) = x 1{x >= -omega_k sqrt(2 ln ln n / n)};
    - upper: g(x) = x, White's (2000) reality check.
    With the same draws the three are ordered draw by draw, so lower <= consistent <= upper.
    One departure from the paper: p = (1 + #{T*_b >= T}) / (B + 1) (the R21 convention)
    instead of #{T*_b > T} / B, so that T = 0 (no column above 0) gives p = 1 rather than a
    lower p near 0. Rows, block and seed as in `stepm`; a dead column enters no max. Needs
    n >= 3 rows (ln ln n), checked before any draw.
    """
    j = _joint_draws(C, B, block, seed, min_rows=3, who="spa")
    if not j.live.any():
        return dict.fromkeys(SPA_VERSIONS, 1.0)
    t, z = j.t[j.live], j.z[:, j.live]
    stat = max(0.0, float(t.max()))
    # In t units, mean - g(mean) over se: the null mean each version keeps in the draws.
    shift = {
        "lower": np.minimum(t, 0.0),
        "consistent": np.where(t < -math.sqrt(2.0 * math.log(math.log(j.n))), t, 0.0),
        "upper": np.zeros_like(t),
    }
    return {
        name: float(_tail_p(np.maximum((z + shift[name]).max(axis=1), 0.0), stat, int(B))[0])
        for name in SPA_VERSIONS
    }


# ---- probability of backtest overfitting (spec section 7) ------------------------------


def _block_moments(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Per block (S x rows x N): the column sums and sums of squares (S x N), and the rows."""
    return blocks.sum(axis=1), (blocks * blocks).sum(axis=1), blocks.shape[1]


def _combo_sharpe(
    pick: np.ndarray, mom: tuple[np.ndarray, np.ndarray, int], shift: np.ndarray
) -> np.ndarray:
    """Sharpe ratio (mean / SD, ddof 1) of every column on the blocks each row of `pick`
    (combos x S, 0/1) selects. Moments are of the data less `shift` (a column's full mean,
    which keeps the sums small); an SD <= ZERO_VAR_TOL gives 0."""
    s, ss, rows = mom
    n = float(pick[0].sum() * rows)
    a, aa = pick @ s, pick @ ss
    sd = np.sqrt(np.maximum(aa - a * a / n, 0.0) / (n - 1.0))
    ok = sd > ZERO_VAR_TOL
    return np.where(ok, (shift + a / n) / np.where(ok, sd, 1.0), 0.0)


def cscv_logits(M: np.ndarray, S: int, embargo: int) -> np.ndarray:
    """The CSCV logits of Bailey, Borwein, Lopez de Prado & Zhu (2017), one per combination.

    M is T x N (rows = months, columns = configs, e.g. each config's monthly C(60)). Rows NaN
    in any column are dropped, then the oldest T mod S rows, so that the rest splits into S
    contiguous blocks of equal length. For every choice of S/2 blocks as in-sample (IS), the
    rest are out-of-sample (OOS) with the first `embargo` rows of EVERY OOS block dropped
    (the warm-up those months share with what precedes them). The performance measure is the
    Sharpe ratio (mean / SD) of each column, as in the paper; n* = the IS-best column (first
    on a tie); its OOS rank r (1 = worst, ties averaged) gives w = r / (N + 1) and the logit
    ln(w / (1 - w)). C(S, S/2) values, in `itertools.combinations` order.
    """
    x = _complete_rows(M)
    S, embargo = int(S), int(embargo)
    T, N = x.shape
    if S < 2 or S % 2:
        raise ValueError(f"S = {S}: must be even and >= 2")
    if N < 2 or embargo < 0:
        raise ValueError(f"N = {N}, embargo = {embargo}: need N >= 2 and embargo >= 0")
    size = T // S
    if (size - embargo) * (S // 2) < 2:
        raise ValueError(f"{size} rows a block leave too few after the embargo of {embargo}")
    x = x[T - S * size :]
    shift = x.mean(axis=0)
    blocks = (x - shift).reshape(S, size, N)
    combos = np.array(list(itertools.combinations(range(S), S // 2)))
    pick = np.zeros((len(combos), S))
    pick[np.arange(len(combos))[:, None], combos] = 1.0
    sr_is = _combo_sharpe(pick, _block_moments(blocks), shift)
    sr_oos = _combo_sharpe(1.0 - pick, _block_moments(blocks[:, embargo:, :]), shift)
    best = sr_oos[np.arange(len(combos)), sr_is.argmax(axis=1)][:, None]
    rank = (sr_oos < best).sum(axis=1) + ((sr_oos == best).sum(axis=1) + 1.0) / 2.0
    w = rank / (N + 1.0)
    return np.log(w / (1.0 - w))


def pbo_cscv(M: np.ndarray, S: int, embargo: int) -> float:
    """PBO: the share of CSCV combinations whose IS-best column has OOS logit <= 0, i.e.
    ranks in the bottom half out of sample (see `cscv_logits`)."""
    return float(np.mean(cscv_logits(M, S, embargo) <= 0.0))


# ---- deflated Sharpe ratio (spec section 7) --------------------------------------------


def expected_max_sharpe(ir_var: float, n_trials: float, rho_bar: float) -> float:
    """SR_0 of Bailey & Lopez de Prado (2014): the expected maximum of N-hat null Sharpe
    ratios with variance `ir_var` across trials,
        sqrt(ir_var) ((1 - g) PhiInv(1 - 1/N-hat) + g PhiInv(1 - 1/(N-hat e))),
    g = Euler-Mascheroni, N-hat = rho_bar + (1 - rho_bar) n_trials (correlated trials count
    as fewer). N-hat <= 1 (one effective trial, nothing to deflate) gives 0.
    Departure from the paper: the bracket is floored at 0. The asymptotic form goes negative
    for N-hat in (1, about 1.28), while the expected maximum of N-hat >= 1 null Sharpe
    ratios is never below 0, so there SR_0 = 0 rather than a negative hurdle."""
    v, n, rho = float(ir_var), float(n_trials), float(rho_bar)
    if not (np.isfinite(v) and v >= 0.0 and np.isfinite(n) and n >= 1.0 and 0.0 <= rho <= 1.0):
        raise ValueError(f"ir_var = {v}, n_trials = {n}, rho_bar = {rho}: out of range")
    n_hat = rho + (1.0 - rho) * n
    if n_hat <= 1.0:
        return 0.0
    nd = NormalDist()
    bracket = (1.0 - EULER_GAMMA) * nd.inv_cdf(1.0 - 1.0 / n_hat) + EULER_GAMMA * nd.inv_cdf(
        1.0 - 1.0 / (n_hat * math.e)
    )
    return math.sqrt(v) * max(bracket, 0.0)


def deflated_sharpe(
    ir: float, T: int, skew: float, kurt: float, ir_var: float, n_trials: int, rho_bar: float
) -> float:
    """DSR (Bailey & Lopez de Prado 2014) = Phi[(SR - SR_0) sqrt(T - 1) /
    sqrt(1 - skew SR + (kurt - 1) / 4 SR^2)], SR = `ir` per period (the monthly information
    ratio of C), `kurt` RAW kurtosis (3 for a normal), SR_0 = `expected_max_sharpe(ir_var,
    n_trials, rho_bar)`. The caller floors `n_trials` (spec: M >= dsr.m_floor)."""
    sr, T = float(ir), int(T)
    if T < 2 or not np.isfinite(sr):
        raise ValueError(f"ir = {sr}, T = {T}: need a finite ir and T >= 2")
    den = 1.0 - float(skew) * sr + (float(kurt) - 1.0) / 4.0 * sr * sr
    if not den > 0.0:
        raise ValueError(f"skew = {skew}, kurt = {kurt}: variance term {den} is not > 0")
    sr0 = expected_max_sharpe(ir_var, n_trials, rho_bar)
    return NormalDist().cdf((sr - sr0) * math.sqrt(T - 1.0) / math.sqrt(den))


# ---- episodes, leave-one-episode-out, concentration (spec section 7) -------------------


def _runs(flag: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) rows of each run of True, inclusive."""
    d = np.diff(np.r_[0, flag.astype(int), 0])
    ends = np.flatnonzero(d == -1) - 1
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(d == 1), ends, strict=True)]


def episodes(bench_level_m: np.ndarray, dd: float, max_after: int) -> list[tuple[int, int]]:
    """The benchmark's drawdown episodes as (start, end) row pairs, inclusive, in order.

    A spell is a run of months below the running peak. It is an episode when its lowest
    level is <= (1 + dd) x that peak. The episode starts at the peak month and ends at the
    earlier of the recovery month (the first back at the peak, included) and `max_after`
    months after the trough (the spell's first lowest month), and at the last row when the
    data end first. Each fall is its own event and episodes are never merged (ruling R25):
    when a recovery month is also the next peak, two consecutive episodes share that row,
    the only overlap possible (an episode ends by b + 1, the next spell starts after it).
    Defined from the benchmark alone; rows are those of `bench_level_m`, which the caller
    aligns with C's calendar rows.
    """
    lv = np.asarray(bench_level_m, dtype=float)
    if lv.ndim != 1 or len(lv) < 2 or not np.isfinite(lv).all() or (lv <= 0).any():
        raise ValueError("bench_level_m: need a 1-D series of at least 2 finite levels > 0")
    if not -1.0 < float(dd) < 0.0 or int(max_after) < 0:
        raise ValueError(f"dd = {dd}, max_after = {max_after}: need -1 < dd < 0, max_after >= 0")
    peak = np.maximum.accumulate(lv)
    last = len(lv) - 1
    out: list[tuple[int, int]] = []
    for a, b in _runs(lv < peak):
        trough = a + int(np.argmin(lv[a : b + 1]))
        if lv[trough] > (1.0 + float(dd)) * peak[a]:
            continue
        out.append((a - 1, min(b + 1, last, trough + int(max_after))))
    return out


def loeo(C: np.ndarray, episodes: list[tuple[int, int]]) -> np.ndarray:
    """For each episode (start, end inclusive, rows of C), the mean of C without that
    episode's rows, NaN rows ignored (per column when C is T x K). NaN when no finite row is
    left. Returns one value per episode (len(episodes) x K for a 2-D C). With no episode the
    result is empty, shape (0,) or (0, K), and a gate "positive after removing any one
    episode" (R1) holds vacuously."""
    x = np.asarray(C, dtype=float)
    if x.ndim not in (1, 2):
        raise ValueError(f"C: {x.ndim} dimensions, expected T or T x K")
    if not episodes:
        return np.empty((0, *x.shape[1:]))
    out = []
    for s, e in episodes:
        if not 0 <= int(s) <= int(e) < len(x):
            raise ValueError(f"episode ({s}, {e}) is outside rows 0..{len(x) - 1}")
        keep = np.ones(len(x), dtype=bool)
        keep[int(s) : int(e) + 1] = False
        rest = x[keep]
        count = np.isfinite(rest).sum(axis=0)
        total = np.where(np.isfinite(rest), rest, 0.0).sum(axis=0)
        out.append(np.where(count > 0, total / np.maximum(count, 1), np.nan))
    return np.array(out, dtype=float)


def top2_block_share(C: np.ndarray, block: int) -> float:
    """The sum of C in its two best calendar blocks over the sum of all of C (1-D).

    Rows from the first to the last finite one split into non-overlapping `block`-row blocks
    from that first row; the last block may be shorter and counts as a block; NaN rows inside
    add nothing. One block gives 1. A total <= 0 has no gain to concentrate: +inf, so any
    `share <= max_share` gate fails (and `share > max_share` holds). A share above 1 is
    possible when other blocks lose."""
    x = np.asarray(C, dtype=float)
    block = int(block)
    if x.ndim != 1 or block < 1:
        raise ValueError(f"C: need 1-D (got {x.ndim}-D) and block >= 1 (got {block})")
    live = np.flatnonzero(np.isfinite(x))
    if not len(live):
        raise ValueError("C has no finite value")
    seg = np.nan_to_num(x[live[0] : live[-1] + 1], nan=0.0)
    sums = np.add.reduceat(seg, np.arange(0, len(seg), block))
    total = float(sums.sum())
    if not total > 0.0:
        return float("inf")
    return float(np.sort(sums)[-2:].sum() / total)


# ---- placebo procedures (spec section 7 & section 8 R4) --------------------------------


@dataclass(frozen=True, eq=False)
class _HoldBenchCol(br.RuleBase):
    """Hold 100% of one named bed column (`B` or `B1`) for placebo / bootstrap comparisons."""

    name: str = "BENCH_HOLD"
    col_name: str = "B"

    def target(self, t: int, bed: bd.Bed) -> np.ndarray:
        w = np.zeros(len(bed.panel.assets))
        w[bed.col[self.col_name]] = 1.0
        return w


PLACEBO_MIN_SHIFT = 12  # months: a circular shift this close to 0 nearly replays the signal


@dataclass(frozen=True, eq=False)
class _RandScoreMixin:
    """Replaces `score(t, bed)` with pre-drawn point-in-time uniform random scores."""

    rand_scores: np.ndarray = field(kw_only=True)

    def score(self, t: int, bed: bd.Bed) -> np.ndarray:
        return self.rand_scores[t]


@dataclass(frozen=True, eq=False)
class _MatchedSelectMixin:
    """Replaces `selected(t, bed)` with a pre-drawn random selection (`matched_selection`):
    the same number of names as the real rule each month, replacing as many as it did."""

    sel_mask: np.ndarray = field(kw_only=True)

    def selected(self, t: int, bed: bd.Bed) -> np.ndarray:
        return self.sel_mask[t].copy()


@dataclass(frozen=True, eq=False)
class _MatchMomentum(_MatchedSelectMixin, br.Momentum):
    pass


@dataclass(frozen=True, eq=False)
class _MatchVolScaled(_MatchedSelectMixin, br.VolScaledMomentum):
    pass


@dataclass(frozen=True, eq=False)
class _MatchFaber(_MatchedSelectMixin, br.Faber):
    pass


@dataclass(frozen=True, eq=False)
class _MatchFaberHedge(_MatchedSelectMixin, br.FaberHedge):
    below_mask: np.ndarray = field(kw_only=True)

    def _below(self, t: int, bed: bd.Bed, cols: np.ndarray) -> np.ndarray:
        return self.below_mask[t, cols]


@dataclass(frozen=True, eq=False)
class _MatchLowVol(_MatchedSelectMixin, br.LowVol):
    pass


@dataclass(frozen=True, eq=False)
class _MatchShortMom(_MatchedSelectMixin, br.ShortMomentum):
    pass


@dataclass(frozen=True, eq=False)
class _MatchHighProx(_MatchedSelectMixin, br.HighProximity):
    pass


@dataclass(frozen=True, eq=False)
class _MatchReversal(_MatchedSelectMixin, br.Reversal):
    pass


# Most specific first: FaberHedge is a Faber, VolScaledMomentum a Momentum.
_MATCHED: tuple[tuple[type, type], ...] = (
    (br.VolScaledMomentum, _MatchVolScaled),
    (br.Momentum, _MatchMomentum),
    (br.Faber, _MatchFaber),
    (br.LowVol, _MatchLowVol),
    (br.ShortMomentum, _MatchShortMom),
    (br.HighProximity, _MatchHighProx),
    (br.Reversal, _MatchReversal),
)


@dataclass(frozen=True, eq=False)
class _RandRepoSleeves(_RandScoreMixin, br.RepoSleeves):
    """Random initial sleeves at t0 (same count, random rank order) + random `dip_pick`
    among the active dip candidates. The sleeves are never re-selected, as in the rule."""

    dip_scores: np.ndarray = field(kw_only=True)

    def dip_pick(self, t: int, bed: bd.Bed, held: np.ndarray, ws: np.ndarray) -> np.ndarray:
        cand = self.dip_candidates(t, bed, held, ws)
        sc = np.where(cand, self.dip_scores[t][None, :], -np.inf)
        pick = np.argmax(sc, axis=1)
        pick[~cand.any(axis=1)] = -1
        return pick


@dataclass(frozen=True, eq=False)
class _RandRunupExit(br.RunupExit):
    """Run-up flags from the real ones, industries permuted and time circularly shifted."""

    runup_mask: np.ndarray = field(kw_only=True)

    def runup(self, lo: int, t: int, bed: bd.Bed) -> np.ndarray:
        return self.runup_mask[lo : t + 1]


@dataclass(frozen=True, eq=False)
class _PermutedTargets(br.RuleBase):
    """Path-independent placebo holding pre-drawn monthly target weights."""

    targets: np.ndarray = field(kw_only=True)
    lb: int = field(default=0, kw_only=True)

    @property
    def lookback(self) -> int:
        return self.lb

    def target(self, t: int, bed: bd.Bed) -> np.ndarray:
        return self.targets[t]


def _init_fields(rule: Any) -> dict[str, Any]:
    return {f.name: getattr(rule, f.name) for f in dataclasses.fields(rule) if f.init}


def _active_span(bed: bd.Bed) -> tuple[int, int]:
    hz = sim.horizon()
    return int(bed.starts.min()), int(bed.starts.max()) + hz - 1


# ---- ruling R27: placebos that keep turnover and trigger frequency ----------------------


def matched_selection(
    real: np.ndarray, selectable: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """A random selection with the real rule's turnover (ruling R27), T x N bool.

    Each month t the placebo holds as many names as the real rule (|S_t|) and replaces as
    many as the real rule did (|S_t minus S_t-1|, the names entering): it keeps a random
    subset of its own still-selectable holdings and adds names at random among selectable
    ones it does not hold. A holding that is no longer selectable leaves first (a forced
    replacement); when too few unheld names are selectable it keeps more of its own. A month
    where the real rule holds nothing resets the placebo; its next pick is a fresh random set
    of the same size (likewise the first). Uses rows <= t only, like the rule.
    """
    T, N = real.shape
    out = np.zeros((T, N), dtype=bool)
    prev = np.zeros(N, dtype=bool)
    real_prev = np.zeros(N, dtype=bool)
    for t in range(T):
        n_t = int(real[t].sum())
        if n_t == 0:
            prev = np.zeros(N, dtype=bool)
            real_prev = real[t]
            continue
        r_t = int((real[t] & ~real_prev).sum())
        avail = np.asarray(selectable[t], dtype=bool)
        keepable = np.flatnonzero(prev & avail)
        n_keep = min(n_t - r_t, len(keepable))
        cur = np.zeros(N, dtype=bool)
        if n_keep:
            cur[rng.choice(keepable, n_keep, replace=False)] = True
        pool = np.flatnonzero(avail & ~prev)
        n_new = min(n_t - n_keep, len(pool))
        if n_new:
            cur[rng.choice(pool, n_new, replace=False)] = True
        short = n_t - int(cur.sum())
        rest = np.flatnonzero(prev & avail & ~cur)
        if short > 0 and len(rest):
            cur[rng.choice(rest, min(short, len(rest)), replace=False)] = True
        out[t] = cur
        prev, real_prev = cur, real[t]
    return out


def _real_selection(rule: Any, bed: bd.Bed, cache: dict[Any, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The real rule's monthly picks and selectable masks over every row (T x N each)."""
    key = ("sel", id(rule), id(bed))
    if key not in cache:
        T = len(bed.panel.month_ends)
        real = np.vstack([np.asarray(rule.selected(t, bed), dtype=bool) for t in range(T)])
        sel = np.vstack([np.asarray(rule.selectable(t, bed), dtype=bool) for t in range(T)])
        cache[key] = (real, sel)
    return cache[key]


def circular_offset(
    states: np.ndarray, rng: np.random.Generator, min_shift: int = PLACEBO_MIN_SHIFT
) -> int:
    """A random rotation k for `np.roll(states, k, axis=0)` (rows = monthly states) that
    keeps the LINEAR switch count: the new seam (rows n-k-1 / n-k) must be a switch exactly
    when the original seam (last / first row) is. A rotation always keeps the circular
    switch count and the circular spell lengths. |k| >= `min_shift` months either way, so a
    placebo never replays the signal with a short lag or lead; 0 only if nothing else fits."""
    x = np.asarray(states)
    n = len(x)
    if n < 2:
        return 0
    flat = x.reshape(n, -1)
    seam = bool((flat[-1] != flat[0]).any())
    sw = (flat[1:] != flat[:-1]).any(axis=1)  # sw[i]: switch between rows i and i+1
    ks = np.arange(1, n)
    ok = sw[n - ks - 1] == seam
    far = np.minimum(ks, n - ks) >= int(min_shift)
    cand = ks[ok & far] if (ok & far).any() else ks[ok]
    return int(rng.choice(cand)) if len(cand) else 0


def _placebo_faber_hedge(
    rule: br.FaberHedge, bed: bd.Bed, rng: np.random.Generator, cache: dict[Any, Any]
) -> sim.Rule:
    """A04: matched random picks; the hedge flags (market, or each sector's) are the real
    ones circularly shifted within the active span (switch count and spells kept, R27)."""
    T, N = bed.panel.me_level.shape
    lo, hi = _active_span(bed)
    key = ("faber_hedge", id(rule), id(bed))
    if rule.hedge == "market":
        cols = np.array([bed.col[rule.market]])
        if key not in cache:
            cache[key] = np.array(
                [[bool(rule._below(t, bed, cols)[0])] for t in range(lo, hi + 1)], dtype=bool
            )
    else:
        cols = bed.universes[rule.universe]
        if key not in cache:
            real = np.zeros((hi - lo + 1, len(cols)), dtype=bool)
            for i, t in enumerate(range(lo, hi + 1)):
                lv = bed.panel.me_level[t, cols]
                sma = bed.panel.sma(t, rule.sma_months)[cols]
                ok = np.isfinite(lv) & np.isfinite(sma)
                real[i, ok] = lv[ok] < sma[ok]
            cache[key] = real
    real_m = cache[key]
    mask = np.zeros((T, N), dtype=bool)
    mask[lo : hi + 1][:, cols] = np.roll(real_m, circular_offset(real_m, rng), axis=0)
    real_sel, selectable = _real_selection(rule, bed, cache)
    return _MatchFaberHedge(
        **_init_fields(rule),
        sel_mask=matched_selection(real_sel, selectable, rng),
        below_mask=mask,
    )


def _placebo_tsmom(
    rule: br.IndustryTSMOM, bed: bd.Bed, rng: np.random.Generator, cache: dict[Any, Any]
) -> sim.Rule:
    """A07: each industry's real signal (share of positive excess returns) circularly shifted
    within the active span by one common offset (its on/off spells kept, R27). An industry
    selectable at t without a shifted value takes one drawn from that row's values."""
    T, N = bed.panel.me_level.shape
    lo, hi = _active_span(bed)
    key = ("tsmom", id(rule), id(bed))
    if key not in cache:
        cache[key] = np.vstack([rule.signal(t, bed) for t in range(lo, hi + 1)])
    real = cache[key]
    shifted = np.roll(real, circular_offset(np.nan_to_num(real, nan=-1.0), rng), axis=0)
    rf = bed.col["RF"]
    targets = np.zeros((T, N))
    targets[:, rf] = 1.0
    for i in range(hi - lo + 1):
        sel = np.flatnonzero(np.isfinite(real[i]))
        w = np.zeros(N)
        if len(sel):
            vals = shifted[i, sel]
            pool = shifted[i][np.isfinite(shifted[i])]
            miss = ~np.isfinite(vals)
            if miss.any():
                vals[miss] = rng.choice(pool, int(miss.sum())) if len(pool) else 0.0
            w[sel] = vals / float(len(sel))
        w[rf] += max(0.0, 1.0 - float(w.sum()))
        targets[lo + i] = w
    return _PermutedTargets(
        name=rule.name,
        universe=rule.universe,
        min_firms=rule.min_firms,
        targets=targets,
        lb=rule.lookback,
    )


def _placebo_shifted_timing(
    rule: br.RuleBase, bed: bd.Bed, rng: np.random.Generator, cache: dict[Any, Any]
) -> sim.Rule:
    """A05 / A06 / A09: the real monthly target sequence over the active span, circularly
    shifted by a random offset (switch count and spell lengths kept, ruling R27)."""
    T, N = bed.panel.me_level.shape
    lo, hi = _active_span(bed)
    key = ("timing", id(rule), id(bed))
    if key not in cache:
        cache[key] = np.vstack([rule.target(t, bed) for t in range(lo, hi + 1)])
    real_w = cache[key]
    targets = np.zeros((T, N))
    targets[:, bed.col["RF"]] = 1.0
    targets[lo : hi + 1] = np.roll(real_w, circular_offset(real_w, rng), axis=0)
    return _PermutedTargets(
        name=rule.name,
        universe=rule.universe,
        min_firms=rule.min_firms,
        targets=targets,
        lb=rule.lookback,
    )


def _placebo_runup(
    rule: br.RunupExit, bed: bd.Bed, rng: np.random.Generator, cache: dict[Any, Any]
) -> sim.Rule:
    """A18: the real run-up mask over the active span with its industries permuted at random
    and time circularly shifted: as many industries flagged, with the same spell lengths, as
    the real rule (ruling R27); the inner rule gets its own placebo."""
    T, N = bed.panel.me_level.shape
    lo, hi = _active_span(bed)
    key = ("runup", id(rule), id(bed))
    univ = bed.universes[rule.universe]
    if key not in cache:
        cache[key] = rule.runup(lo, hi, bed)[:, univ].copy()
    real = cache[key]
    perm = real[:, rng.permutation(real.shape[1])]
    mask = np.zeros((T, N), dtype=bool)
    mask[lo : hi + 1][:, univ] = np.roll(perm, circular_offset(perm, rng), axis=0)
    fields = _init_fields(rule)
    fields["inner"] = make_placebo_rule(rule.inner, bed, rng, cache)
    return _RandRunupExit(**fields, runup_mask=mask)


def make_placebo_rule(
    rule: sim.Rule, bed: bd.Bed, rng: np.random.Generator, cache: dict[Any, Any]
) -> sim.Rule:
    """Wrap `rule` in a seeded random procedure with the same mechanics (spec §7, ruling R27):
    selection rules get `matched_selection` (same count, same replacements a month); timing
    rules and the A04 / A07 / A18 flags get the real sequence circularly shifted (switch
    count and spells kept); A17 draws its fixed sleeves at random at t0."""
    T, N = bed.panel.me_level.shape
    if isinstance(rule, br.CoreSatellite):
        return dataclasses.replace(
            rule, satellite=make_placebo_rule(rule.satellite, bed, rng, cache)
        )
    if isinstance(rule, br.ValueMomentum):
        return dataclasses.replace(
            rule,
            momentum=make_placebo_rule(rule.momentum, bed, rng, cache),  # type: ignore[arg-type]
            value=make_placebo_rule(rule.value, bed, rng, cache),  # type: ignore[arg-type]
        )
    if isinstance(rule, br.RunupExit):
        return _placebo_runup(rule, bed, rng, cache)
    if isinstance(rule, br.FaberHedge):
        return _placebo_faber_hedge(rule, bed, rng, cache)
    if isinstance(rule, br.RepoSleeves):
        return _RandRepoSleeves(
            **_init_fields(rule),
            rand_scores=rng.random((T, N)),
            dip_scores=rng.random((T, N)),
        )
    for base, matched in _MATCHED:
        if isinstance(rule, base):
            real, selectable = _real_selection(rule, bed, cache)
            return matched(**_init_fields(rule), sel_mask=matched_selection(real, selectable, rng))
    if isinstance(rule, br.IndustryTSMOM):
        return _placebo_tsmom(rule, bed, rng, cache)
    if isinstance(rule, br.DualMomentum | br.TrendOnBenchmark | br.VolManaged):
        return _placebo_shifted_timing(rule, bed, rng, cache)
    if isinstance(rule, br.EqualWeight | br.HoldBenchmark):
        return rule
    raise TypeError(f"placebo: unsupported rule type {type(rule).__name__}")


def _bench_sims(
    bed: bd.Bed, res_benchmarks: Mapping[str, SimResult] | None
) -> dict[str, SimResult]:
    out: dict[str, SimResult] = {}
    for bname in bed.benchmarks:
        if res_benchmarks is not None and bname in res_benchmarks:
            out[bname] = res_benchmarks[bname]
        elif bname == "B":
            out[bname] = sim.simulate(br.NULL_RULE, bed)
        else:
            out[bname] = sim.simulate(_HoldBenchCol(f"{bname}_HOLD", col_name=bname), bed)
    return out


def placebo(
    rule_key: str,
    bed: bd.Bed,
    n: int,
    seed: int,
    *,
    cfg: dict | None = None,
    rule: sim.Rule | None = None,
    res_benchmarks: Mapping[str, SimResult] | None = None,
) -> dict[str, Any]:
    """Run `n` matched-mechanics random procedures for `rule_key` on `bed` (spec §7, §8 R4).

    Returns E1 and E2 arrays (length `n`) and medians at m = 60 and 84 against every
    benchmark in `bed.benchmarks` (`B1` and `B` in confirm; `B` in design), with `"B"`
    surfaced at top level as `E1_60`, `E2_60`, `E1_84`, `E2_84`, `medians`; plus each
    draw's mean annual one-sided turnover (`turnover`, its median `turnover_median`) to set
    beside the real rule's (ruling R27).
    """
    n_draws = int(n)
    if n_draws < 1:
        raise ValueError(f"placebo: n = {n_draws}, need >= 1")
    cfg_use = sim._locked() if cfg is None else cfg
    m0, m1 = sorted(int(h) for h in cfg_use["horizons"])
    base_rule = br.CONFIGS[rule_key] if rule is None else rule
    b_sims = _bench_sims(bed, res_benchmarks)

    metrics = ("E1_60", "E2_60", "E1_84", "E2_84")
    store: dict[str, dict[str, np.ndarray]] = {
        b: {m: np.empty(n_draws) for m in metrics} for b in bed.benchmarks
    }
    cache: dict[Any, Any] = {}
    rng = np.random.default_rng(int(seed))
    turnover = np.empty(n_draws)
    for i in range(n_draws):
        p_rule = make_placebo_rule(base_rule, bed, rng, cache)
        res_i = sim.simulate(p_rule, bed)
        turnover[i] = float(np.mean(res_i.turnover))
        for bname, res_b in b_sims.items():
            e0 = endpoints(res_i.wealth[:, m0], res_b.wealth[:, m0])
            e1 = endpoints(res_i.wealth[:, m1], res_b.wealth[:, m1])
            store[bname]["E1_60"][i] = e0["E1"]
            store[bname]["E2_60"][i] = e0["E2"]
            store[bname]["E1_84"][i] = e1["E1"]
            store[bname]["E2_84"][i] = e1["E2"]

    by_bench: dict[str, dict[str, Any]] = {}
    for bname, cols in store.items():
        by_bench[bname] = {
            **cols,
            "medians": {m: float(np.median(arr)) for m, arr in cols.items()},
        }
    primary = "B" if "B" in by_bench else bed.benchmarks[0]
    return {
        "rule_key": rule_key,
        "n": n_draws,
        "seed": int(seed),
        "benchmarks": tuple(bed.benchmarks),
        "E1_60": by_bench[primary]["E1_60"],
        "E2_60": by_bench[primary]["E2_60"],
        "E1_84": by_bench[primary]["E1_84"],
        "E2_84": by_bench[primary]["E2_84"],
        "medians": by_bench[primary]["medians"],
        "by_benchmark": by_bench,
        "turnover": turnover,
        "turnover_median": float(np.median(turnover)),
    }


# ---- input bootstrap (spec sections 5 & 7) ---------------------------------------------


def _month_dates(period: pd.Period, n: int) -> pd.DatetimeIndex:
    """`n` strictly increasing calendar dates inside `period`, starting day 1 and ending month-end."""
    dim = int(period.days_in_month)
    if n < 1 or n > dim:
        raise ValueError(f"cannot map {n} daily rows into {period} ({dim} calendar days)")
    if n == 1:
        day_nums = np.array([dim], dtype=int)
    else:
        day_nums = 1 + (np.arange(n, dtype=int) * (dim - 1)) // (n - 1)
    base = period.to_timestamp("D")
    return pd.DatetimeIndex(base + pd.to_timedelta(day_nums - 1, unit="D"))


class ConfirmBedBuilder:
    """Rebuilds a confirmation `Bed` from a whole-month index permutation `month_order`.

    Donor months are strictly restricted to `<= confirm.outcome_end` (e.g. `1984-12`), so no
    post-1984 month is ever resampled into confirmation CIs. Only the single closing-fill row
    (first trading day of `outcome_end + 1`, e.g. `1985-01-02`) is stored separately and
    appended to close the final month's fill-to-fill return identically to `build_confirm_bed`.
    Each donor month carries its exact net-of-ER daily return matrix, firm counts and sizes whole.
    """

    def __init__(self, kf: KFData, cfg: dict) -> None:
        self.cfg = cfg
        bench = pd.concat([kf.p6_d["BIG LoBM"].rename("B"), bd._kf_market(kf).rename("B1")], axis=1)
        inds, firms, size = bd._industries(kf, float(cfg["er_sleeve"]))
        daily = pd.concat(
            [inds, bd.net_of_er(bench, float(cfg["er_bench"])), kf.ff_d["RF"].rename("RF")],
            axis=1,
        )
        end_month = pd.Period(str(cfg["confirm"]["outcome_end"]), "M")
        next_month = end_month + 1
        d_per = pd.DatetimeIndex(daily.index).to_period("M")

        next_rows = daily.loc[np.asarray(d_per == next_month)]
        if next_rows.empty:
            raise ValueError(f"ConfirmBedBuilder: missing closing fill day in {next_month}")
        self._close_fill_row: np.ndarray = next_rows.iloc[:1].to_numpy(dtype=float).copy()
        self._close_fill_date: pd.DatetimeIndex = pd.DatetimeIndex([next_rows.index[0]])

        daily = daily.loc[np.asarray(d_per <= end_month)]
        d_per = pd.DatetimeIndex(daily.index).to_period("M")
        self.periods: pd.PeriodIndex = pd.PeriodIndex(d_per.unique().sort_values(), freq="M")
        self.n_months: int = len(self.periods)
        self.daily_cols: list[str] = [str(c) for c in daily.columns]
        vals = daily.to_numpy(dtype=float)
        self._donor_daily: list[np.ndarray] = [
            vals[np.asarray(d_per == p)].copy() for p in self.periods
        ]
        f_aligned = bd._by_period(firms).reindex(self.periods)
        s_aligned = bd._by_period(size).reindex(self.periods)
        self._firms_cols: list[str] = [str(c) for c in f_aligned.columns]
        self._size_cols: list[str] = [str(c) for c in s_aligned.columns]
        self._firms_arr: np.ndarray = f_aligned.to_numpy(dtype=float)
        self._size_arr: np.ndarray = s_aligned.to_numpy(dtype=float)
        self._date_cache: dict[tuple[pd.Period, int], pd.DatetimeIndex] = {}

    def _dates(self, period: pd.Period, n: int) -> pd.DatetimeIndex:
        key = (period, n)
        if key not in self._date_cache:
            self._date_cache[key] = _month_dates(period, n)
        return self._date_cache[key]

    def __call__(self, month_order: np.ndarray) -> bd.Bed:
        order = np.asarray(month_order, dtype=int)
        if order.ndim != 1 or len(order) != self.n_months:
            raise ValueError(f"month_order: shape {order.shape}, expected ({self.n_months},)")
        if (order < 0).any() or (order >= self.n_months).any():
            raise ValueError("month_order contains an out-of-range donor month")
        daily_parts = [self._donor_daily[int(d)] for d in order]
        date_parts = [
            self._dates(self.periods[k], len(daily_parts[k])) for k in range(self.n_months)
        ]
        daily_parts.append(self._close_fill_row)
        date_parts.append(self._close_fill_date)
        new_daily = pd.DataFrame(
            np.vstack(daily_parts),
            index=pd.DatetimeIndex(np.concatenate(date_parts)),
            columns=self.daily_cols,
        )
        new_firms = pd.DataFrame(
            self._firms_arr[order], index=self.periods, columns=self._firms_cols
        )
        new_size = pd.DataFrame(self._size_arr[order], index=self.periods, columns=self._size_cols)
        return bd._bed(
            new_daily,
            new_firms,
            new_size,
            self.cfg,
            stage=self.cfg["confirm"],
            end_is_last_fill=False,
            benchmarks=("B1", "B"),
            alias={"M": "B1"},
            outcome_start={},
        )


def make_confirm_bed_builder(kf: KFData, cfg: dict) -> ConfirmBedBuilder:
    """Create a whole-month resampling `ConfirmBedBuilder` for confirmation input bootstrap."""
    return ConfirmBedBuilder(kf, cfg)


def _sample_p_beats(
    base_rule: sim.Rule, bed: bd.Bed, horizons: tuple[int, int]
) -> dict[str, dict[int, float]]:
    res_k = sim.simulate(base_rule, bed)
    b_sims = _bench_sims(bed, None)
    return {
        bname: {
            m: float(endpoints(res_k.wealth[:, m], res_b.wealth[:, m])["E2"] + COIN)
            for m in horizons
        }
        for bname, res_b in b_sims.items()
    }


def _summarize_input_block(
    e1_draws: np.ndarray, e2_draws: np.ndarray, p_hat: float
) -> dict[str, float]:
    lo, hi = CI_PCTS
    p_draws = e2_draws + COIN
    var = float(p_draws.var(ddof=1))
    return {
        "E1_lo": float(np.percentile(e1_draws, lo)),
        "E1_hi": float(np.percentile(e1_draws, hi)),
        "E2_lo": float(np.percentile(e2_draws, lo)),
        "E2_hi": float(np.percentile(e2_draws, hi)),
        "p_beat": float(p_hat),
        "n_eff": p_hat * (1.0 - p_hat) / var if var > 0.0 else float("nan"),
    }


def _run_input_boot_block(
    base_rule: sim.Rule,
    bed_builder: Callable[[np.ndarray], bd.Bed],
    M: int,
    blk: float,
    B_n: int,
    rng: np.random.Generator,
    benchmarks: tuple[str, ...],
    horizons: tuple[int, int],
    p_beats: Mapping[str, Mapping[int, float]],
) -> dict[str, dict[int, dict[str, float]]]:
    """Run B whole-month stationary resamples at block length `blk` and summarize CIs + n_eff."""
    e1_buf = {b: {m: np.empty(B_n) for m in horizons} for b in benchmarks}
    e2_buf = {b: {m: np.empty(B_n) for m in horizons} for b in benchmarks}
    for i in range(B_n):
        bed_i = bed_builder(stationary_indices(M, blk, rng))
        res_k = sim.simulate(base_rule, bed_i)
        b_sims = _bench_sims(bed_i, None)
        for bname in benchmarks:
            res_b = b_sims[bname]
            for m in horizons:
                ep = endpoints(res_k.wealth[:, m], res_b.wealth[:, m])
                e1_buf[bname][m][i] = ep["E1"]
                e2_buf[bname][m][i] = ep["E2"]
    return {
        bname: {
            m: _summarize_input_block(e1_buf[bname][m], e2_buf[bname][m], p_beats[bname][m])
            for m in horizons
        }
        for bname in benchmarks
    }


def _aggregate_input_boot(
    per_blk: Mapping[str, Mapping[int, Mapping[float, dict[str, float]]]],
    p_beats: Mapping[str, Mapping[int, float]],
    benchmarks: tuple[str, ...],
    horizons: tuple[int, int],
    longest: float,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Envelope widest 90% CI across blocks and select `n_eff` at the longest block."""
    by_bench: dict[str, dict[int, dict[str, Any]]] = {}
    for bname in benchmarks:
        by_bench[bname] = {}
        for m in horizons:
            bmap = dict(per_blk[bname][m])
            by_bench[bname][m] = {
                "E1_lo": min(d["E1_lo"] for d in bmap.values()),
                "E1_hi": max(d["E1_hi"] for d in bmap.values()),
                "E2_lo": min(d["E2_lo"] for d in bmap.values()),
                "E2_hi": max(d["E2_hi"] for d in bmap.values()),
                "p_beat": p_beats[bname][m],
                "n_eff": bmap[longest]["n_eff"],
                "by_block": bmap,
            }
    return by_bench


def input_bootstrap(
    rule_key: str,
    bed_builder: Callable[[np.ndarray], bd.Bed],
    B: int,
    seed: int,
    *,
    cfg: dict | None = None,
    mean_block: float = 60.0,
    blocks: Sequence[float] | None = None,
    n_months: int | None = None,
    rule: sim.Rule | None = None,
    sample_p_beat: Mapping[str, Mapping[int, float]] | None = None,
) -> dict[str, Any]:
    """Stationary whole-month input bootstrap for 90% CIs of E1/E2 and `n_eff` (spec §5, §7).

    Resamples blocks of whole calendar months via `stationary_indices`, rebuilds the bed via
    `bed_builder(month_order)`, re-simulates `rule_key` and every benchmark in `bed.benchmarks`,
    and reports per-block 90% CIs plus the widest CI across `blocks` and `n_eff` at the longest
    block length.
    """
    B_n = int(B)
    if B_n < 2:
        raise ValueError(f"input_bootstrap: B = {B_n}, need >= 2")
    m_count = n_months if n_months is not None else getattr(bed_builder, "n_months", None)
    if m_count is None or int(m_count) < 2:
        raise ValueError("input_bootstrap: pass n_months or a bed_builder with .n_months >= 2")
    M = int(m_count)

    cfg_use = sim._locked() if cfg is None else cfg
    m0, m1 = sorted(int(h) for h in cfg_use["horizons"])
    horizons = (m0, m1)
    base_rule = br.CONFIGS[rule_key] if rule is None else rule
    block_list = [float(mean_block)] if blocks is None else [float(b) for b in blocks]
    if not block_list or any(not (np.isfinite(b) and b >= 1.0) for b in block_list):
        raise ValueError(f"input_bootstrap: invalid blocks {block_list!r}")

    if sample_p_beat is None:
        id_bed = bed_builder(np.arange(M, dtype=int))
        p_beats = _sample_p_beats(base_rule, id_bed, horizons)
        benchmarks = tuple(id_bed.benchmarks)
    else:
        p_beats = {b: {int(m): float(v) for m, v in dm.items()} for b, dm in sample_p_beat.items()}
        benchmarks = tuple(p_beats.keys())

    per_blk: dict[str, dict[int, dict[float, dict[str, float]]]] = {
        b: {m0: {}, m1: {}} for b in benchmarks
    }
    seqs = np.random.SeedSequence(int(seed)).spawn(len(block_list))
    for blk, sub in zip(block_list, seqs, strict=True):
        blk_res = _run_input_boot_block(
            base_rule,
            bed_builder,
            M,
            blk,
            B_n,
            np.random.default_rng(sub),
            benchmarks,
            horizons,
            p_beats,
        )
        for bname in benchmarks:
            for m in horizons:
                per_blk[bname][m][blk] = blk_res[bname][m]

    longest = float(max(block_list))
    by_bench = _aggregate_input_boot(per_blk, p_beats, benchmarks, horizons, longest)
    primary = "B" if "B" in by_bench else benchmarks[0]
    return {
        "rule_key": rule_key,
        "B": B_n,
        "seed": int(seed),
        "blocks": block_list,
        "longest_block": longest,
        "benchmarks": benchmarks,
        "by_benchmark": by_bench,
        "E1_lo_60": by_bench[primary][m0]["E1_lo"],
        "E1_hi_60": by_bench[primary][m0]["E1_hi"],
        "E2_lo_60": by_bench[primary][m0]["E2_lo"],
        "E2_hi_60": by_bench[primary][m0]["E2_hi"],
        "n_eff_60": by_bench[primary][m0]["n_eff"],
        "E1_lo_84": by_bench[primary][m1]["E1_lo"],
        "E1_hi_84": by_bench[primary][m1]["E1_hi"],
        "E2_lo_84": by_bench[primary][m1]["E2_lo"],
        "E2_hi_84": by_bench[primary][m1]["E2_hi"],
        "n_eff_84": by_bench[primary][m1]["n_eff"],
    }
