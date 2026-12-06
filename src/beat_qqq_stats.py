"""Inference for `make beat-qqq-test`, part 1 (spec sections 5 and 7; ruling R21).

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
- `cohort_block_ci`: approximate 90% CIs of E1 and E2 from circular blocks of cohorts, and
  `n_eff` = p(1 - p) / Var_boot(p) for p = P(beat).
- `hac_se`: Newey-West / Hansen-Hodrick standard error of a mean, a cross-check only.

Pure numpy; no I/O and no verdicts (those are `beat_qqq_test`'s). Bootstrap sizes, block
lengths and seeds are arguments: the CLI reads them from `beat_qqq_test.boot` in run.yaml.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

from beat_qqq_sim import SimResult, cash_schedule  # noqa: E402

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
    c = cash_schedule() if cash is None else np.asarray(cash, dtype=float)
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
      to `simulate`, default `cash_schedule()`);
    - `rel_maxdd` and `rel_trail_months`: max drawdown of W_k / W_B and its longest run of
      month-ends below its running peak (more than TIE_TOL below, so float noise in a
      benchmark twin is no trailing).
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
    return {
        "twr_maxdd_median": float(np.median(twr)),
        "twr_maxdd_worst": float(twr.min()),
        "basis_loss_median": float(np.median(loss)),
        "basis_loss_worst": float(loss.min()),
        "rel_maxdd_median": float(np.median(rel_dd)),
        "rel_maxdd_worst": float(rel_dd.min()),
        "rel_trail_months_median": float(np.median(trail)),
        "rel_trail_months_worst": float(trail.max()),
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
    the same whatever other columns X holds. Joint procedures pass one common block here."""
    x = np.asarray(X, dtype=float)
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
