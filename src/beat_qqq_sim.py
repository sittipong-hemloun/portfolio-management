"""Cohort engine for `make beat-qqq-test` (spec section 4): every cohort at once, one
calendar month at a time.

A cohort starting at row s of a `Bed` makes its first fill at fill s and lives H =
max(horizons) = 84 months. At age a (row t = s + a) it
  1. adds the month's cash (`cash_schedule`: lump + (1 - lump) / months_contrib at age 0,
     (1 - lump) / months_contrib at ages 1..months_contrib - 1, nothing after);
  2. applies the rule's `Decision`, paying `costs[t] * cost_mult` per side on every dollar
     bought or sold (deploying the cash counts as a buy);
  3. earns `month_ret[t]` (fill t -> fill t+1).
Rules decide at ages 0..H-1. The value at fill s + H is the terminal wealth, so a decision at
age H could change nothing and is not asked for.

Dead assets (Review Focus 1): at fill t, a position in an asset whose `month_ret[t]` is NaN
(it stopped reporting, or an internal data gap) moves to the `RF` column at its value, free
of cost: before `decide` (so `held` is truthful) and again after the trades (if the rule
bought it). No NaN reaches wealth, and a later month may buy the asset again. The bed's
benchmark columns (`col`: B, M, RF, B1) never move: a NaN there, or a NaN cost, on a row the
cohorts use raises.

Starts (Review Focus 2): a start whose H monthly returns run past `last_outcome` is excluded
and counted in `SimResult.n_excluded`, never truncated.

Fast path (`path_dependent=False`, spec section 11): `decide` runs once a month for one unit
cohort, and each cohort's wealth is a DCA through that unit's monthly series, charging cost
on each contribution. It equals the full path at zero cost. With costs it charges the
rebalance of a cohort's holdings and the deployment of its cash separately, where the full
path nets them, so it is never cheaper: the gap is at most 2 * k * cash a month.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

from beat_qqq_data import Bed  # noqa: E402
from etf_universe import load_run_config  # noqa: E402

CASH_KEY = "cash"  # `simulate` sets memo[CASH_KEY] to the live cohorts' cash before decide
WEIGHT_TOL = 1e-9  # a weight row must be >= -tol and sum to 1 within tol
MONTHS_PER_YEAR = 12


@dataclass
class Decision:
    """What a rule does at one fill for the C live cohorts it was given.

    - `target` (C x N weights, rows sum to 1): rebalance to it, selling and buying, the
      month's cash included. None = no rebalance this month.
    - `contrib` (C x N weights): where the month's cash goes when `target` is None.
    - `buy_only` (C bools, with `target`): reach the target with the month's cash only and
      never sell. The cash goes to the assets under target in proportion to their dollar
      deficit (`growth_replay._contribute_cashflow`), not to the most underweight first.
    """

    target: np.ndarray | None = None
    contrib: np.ndarray | None = None
    buy_only: np.ndarray | None = None


class Rule(Protocol):
    """A locked procedure. `decide` reads `bed.panel` at rows <= t only.

    Contract with `simulate`:
    - `decide` gets the cohorts live at row t only (ages 0..H-1), so C changes from month to
      month: `held` (C x N dollars at fill t before the month's cash, dead assets already in
      RF), `age` (C,) ints and `t0` (C,) start rows, with age == t - t0.
    - `memo` is one fresh dict per `simulate` call (the fast path's unit run included), kept
      across months for the rule's own state: key per-cohort state by `t0`, never by row
      position. `simulate` sets `memo[CASH_KEY]` to the live cohorts' cash (C,) for this fill
      before each call.
    - `path_dependent=False` (the fast path) promises the target depends on t and the bed
      only: such a rule returns a `target` every month and no `buy_only`. The fast path calls
      it with one unit cohort (C = 1) started at the first start row.

    The four attributes are read-only here, so plain fields, frozen dataclass fields and
    properties all satisfy the protocol.
    """

    @property
    def name(self) -> str: ...
    @property
    def universe(self) -> str: ...
    @property
    def path_dependent(self) -> bool: ...
    @property
    def lookback(self) -> int: ...

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision: ...


@dataclass(frozen=True, eq=False)
class SimResult:
    """One rule over the kept cohorts, one row per start in `starts`.

    - `wealth` (C x H+1): column 0 is the value right after the age-0 purchase (the cash less
      its buying cost, the same for every rule, as `growth_replay` starts its path); column
      a >= 1 is the value at fill s + a after month a-1's return, before that fill's cash and
      trades. Columns 60 and 84 are W(s, m).
    - `cohort_ret` (C x H): month a's return net of costs, the value at fill s + a + 1 over
      the value at fill s + a plus that fill's cash (time-weighted; NaN where that base is 0).
    - `turnover` (C): one-sided and annualized: dollars sold / (holdings + cash) summed over
      the H months, times 12 / H. Deploying cash is not turnover.
    - `n_excluded`: starts dropped because their H returns run past `last_outcome`.
    """

    wealth: np.ndarray
    cohort_ret: np.ndarray
    turnover: np.ndarray
    starts: np.ndarray
    n_excluded: int = 0


@lru_cache(maxsize=1)
def _locked() -> dict:
    return load_run_config()["beat_qqq_test"]


def horizon(cfg: dict | None = None) -> int:
    """H = the longest horizon in `cfg["horizons"]` (84): every cohort lives H months."""
    cfg = _locked() if cfg is None else cfg
    return max(int(h) for h in cfg["horizons"])


def cash_schedule(cfg: dict | None = None) -> np.ndarray:
    """Cash added at ages 0..H-1 (spec section 4), `cfg` = the `beat_qqq_test` block (default:
    config/run.yaml): lump + (1 - lump) / n at age 0, (1 - lump) / n at ages 1..n-1 with
    n = months_contrib, then nothing. Sums to 1."""
    cfg = _locked() if cfg is None else cfg
    n, lump = int(cfg["months_contrib"]), float(cfg["lump"])
    c = np.zeros(horizon(cfg))
    c[:n] = (1.0 - lump) / n
    c[0] += lump
    return c


# ---- one fill: dead assets, decisions, costs ------------------------------------------


def _to_rf(h: np.ndarray, ret_t: np.ndarray, rf: int) -> np.ndarray:
    """Positions in assets with no return for this month move to RF at their value, free."""
    dead = np.isnan(ret_t)
    if not dead.any():
        return h
    out = h.copy()
    out[:, rf] += out[:, dead].sum(axis=1)
    out[:, dead] = 0.0
    return out


def _weights(w: np.ndarray, shape: tuple[int, int], what: str) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if w.shape != shape:
        raise ValueError(f"{what}: shape {w.shape}, expected {shape}")
    sums = w.sum(axis=1)
    if not np.isfinite(w).all() or (w < -WEIGHT_TOL).any() or (abs(sums - 1.0) > WEIGHT_TOL).any():
        raise ValueError(f"{what}: every row must be finite, >= 0 and sum to 1")
    return w


def _rebalance(
    h: np.ndarray, cash: np.ndarray, tgt: np.ndarray, k: float
) -> tuple[np.ndarray, np.ndarray]:
    """Full rebalance (as `growth_replay._apply_rebalance`): fee = k * sum|V * T - h| on the
    pre-fee orders, V = holdings + cash; the book becomes (V - fee) * T. Also dollars sold."""
    value = h.sum(axis=1) + cash
    orders = value[:, None] * tgt - h
    fee = k * np.abs(orders).sum(axis=1)
    return (value - fee)[:, None] * tgt, np.clip(-orders, 0.0, None).sum(axis=1)


def _deficit_buy(h: np.ndarray, cash: np.ndarray, tgt: np.ndarray, k: float) -> np.ndarray:
    """`growth_replay._contribute_cashflow`: the cash buys the assets under target in
    proportion to their dollar deficit (the target weights when none is under); no sale."""
    value = h.sum(axis=1) + cash
    deficit = np.clip(tgt * value[:, None] - h, 0.0, None)
    dsum = deficit.sum(axis=1, keepdims=True)
    share = np.divide(deficit, dsum, out=tgt.copy(), where=dsum > 0)
    return h + share * (cash * (1.0 - k))[:, None]


def _contribute(
    contrib: np.ndarray | None, h: np.ndarray, cash: np.ndarray, k: float, what: str
) -> np.ndarray:
    pay = cash > 0
    if not pay.any():
        return h
    if contrib is None:
        raise ValueError(f"{what}: cash to place but neither a target nor contrib weights")
    w = np.asarray(contrib, dtype=float)
    if w.shape != h.shape:
        raise ValueError(f"{what} contrib: shape {w.shape}, expected {h.shape}")
    _weights(w[pay], (int(pay.sum()), h.shape[1]), f"{what} contrib")
    out = h.copy()
    out[pay] += w[pay] * (cash[pay] * (1.0 - k))[:, None]
    return out


def _apply(
    dec: Decision, h: np.ndarray, cash: np.ndarray, k: float, what: str
) -> tuple[np.ndarray, np.ndarray]:
    """The book after this fill's cash and trades, and the dollars sold, per cohort."""
    n_c, n_a = h.shape
    sold = np.zeros(n_c)
    buy_only = None if dec.buy_only is None else np.asarray(dec.buy_only, dtype=bool)
    if dec.target is None:
        if buy_only is not None and buy_only.any():
            raise ValueError(f"{what}: buy_only needs a target")
        return _contribute(dec.contrib, h, cash, k, what), sold
    tgt = _weights(dec.target, (n_c, n_a), f"{what} target")
    only = np.zeros(n_c, dtype=bool) if buy_only is None else buy_only
    if only.shape != (n_c,):
        raise ValueError(f"{what} buy_only: shape {only.shape}, expected ({n_c},)")
    new = np.empty_like(h)
    full = ~only
    new[full], sold[full] = _rebalance(h[full], cash[full], tgt[full], k)
    new[only] = _deficit_buy(h[only], cash[only], tgt[only], k)
    return new, sold


# ---- the two paths --------------------------------------------------------------------


def _run_full(
    rule: Rule, bed: Bed, starts: np.ndarray, cash: np.ndarray, k: np.ndarray, ret: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every cohort's own book, month by month. Returns wealth, the pre-trade base (holdings
    + cash) and the dollars sold, per cohort and age."""
    n_c, hz = cash.shape
    rf = bed.col["RF"]
    hold = np.zeros((n_c, ret.shape[1]))
    wealth, base, sold = np.zeros((n_c, hz + 1)), np.zeros((n_c, hz)), np.zeros((n_c, hz))
    memo: dict = {}
    for t in range(int(starts.min()), int(starts.max()) + hz):
        idx = np.flatnonzero((starts <= t) & (t < starts + hz))
        if not len(idx):
            continue
        age = t - starts[idx]
        h = _to_rf(hold[idx], ret[t], rf)
        c = cash[idx, age]
        memo[CASH_KEY] = c.copy()
        dec = rule.decide(t, bed, h.copy(), age, starts[idx].copy(), memo)
        new, sold[idx, age] = _apply(dec, h, c, float(k[t]), f"{rule.name} at row {t}")
        new = _to_rf(new, ret[t], rf)
        pre = h.sum(axis=1)
        wealth[idx, age] = np.where(age == 0, new.sum(axis=1), pre)
        base[idx, age] = pre + c
        hold[idx] = new * (1.0 + np.nan_to_num(ret[t]))
    wealth[:, hz] = hold.sum(axis=1)
    return wealth, base, sold


def _unit_target(dec: Decision, n_a: int, what: str) -> np.ndarray:
    some_buy_only = dec.buy_only is not None and np.asarray(dec.buy_only, dtype=bool).any()
    if dec.target is None or some_buy_only:
        raise ValueError(
            f"{what}: path_dependent=False needs a target every month and no buy_only; "
            "mark the rule path_dependent"
        )
    return _weights(dec.target, (1, n_a), f"{what} target")[0]


def _unit_series(
    rule: Rule, bed: Bed, lo: int, hi: int, k: np.ndarray, ret: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One unit cohort (cash 1 at row `lo`) through rows lo..hi. Per row: its target, its
    drifted weights before trading (dead assets already in RF), the turnover sum|T - d| of
    its holdings and the gross growth of the post-trade book."""
    n_a, rf, rows = ret.shape[1], bed.col["RF"], hi - lo + 1
    tgt, drift = np.zeros((rows, n_a)), np.zeros((rows, n_a))
    tau, growth = np.zeros(rows), np.zeros(rows)
    memo: dict = {}
    d, v = np.zeros(n_a), 0.0
    for i, t in enumerate(range(lo, hi + 1)):
        d = _to_rf(d[None], ret[t], rf)[0]
        cash = 1.0 if i == 0 else 0.0
        memo[CASH_KEY] = np.array([cash])
        dec = rule.decide(t, bed, (v * d)[None], np.array([i]), np.array([lo]), memo)
        w = _unit_target(dec, n_a, f"{rule.name} at row {t}")
        book = _to_rf(w[None], ret[t], rf)[0]
        r = np.nan_to_num(ret[t])
        g = float(book @ (1.0 + r))
        if g <= 0:
            raise ValueError(f"{rule.name} at row {t}: the unit book lost everything")
        tgt[i], drift[i], tau[i], growth[i] = w, d, np.abs(w - d).sum(), g
        v = (v * (1.0 - k[t] * tau[i]) + cash * (1.0 - k[t])) * g
        d = book * (1.0 + r) / g
    return tgt, drift, tau, growth


def _run_fast(
    rule: Rule, bed: Bed, starts: np.ndarray, cash: np.ndarray, k: np.ndarray, ret: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DCA through the unit series: V' = (V * (1 - k * tau) + c * (1 - k)) * g. Dollars sold
    use the full path's netting, sum max(V * d - (V + c) * T, 0), so turnover matches it at
    zero cost."""
    n_c, hz = cash.shape
    lo = int(starts.min())
    tgt, drift, tau, growth = _unit_series(rule, bed, lo, int(starts.max()) + hz - 1, k, ret)
    wealth, base, sold = np.zeros((n_c, hz + 1)), np.zeros((n_c, hz)), np.zeros((n_c, hz))
    v = np.zeros(n_c)
    for a in range(hz):
        i = starts + a - lo
        c, kt = cash[:, a], k[starts + a]
        base[:, a] = v + c
        held, want = v[:, None] * drift[i], (v + c)[:, None] * tgt[i]
        sold[:, a] = np.clip(held - want, 0.0, None).sum(axis=1)
        after = v * (1.0 - kt * tau[i]) + c * (1.0 - kt)
        wealth[:, a] = after if a == 0 else v
        v = after * growth[i]
    wealth[:, hz] = v
    return wealth, base, sold


# ---- inputs and the public entry points -----------------------------------------------


def _kept_starts(bed: Bed, starts: np.ndarray | None, hz: int) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(bed.starts if starts is None else starts)
    if s.ndim != 1 or not np.issubdtype(s.dtype, np.integer):
        raise ValueError("starts must be a 1-D array of row numbers")
    if (s < 0).any():
        raise ValueError("starts: a negative row")
    if len(np.unique(s)) != len(s):
        raise ValueError("starts: a row twice (per-cohort memo is keyed by t0)")
    keep = s + hz - 1 <= bed.last_outcome
    if not keep.any():
        raise ValueError(f"no start has {hz} monthly returns by row {bed.last_outcome}")
    return s, keep


def _cash(contrib: np.ndarray | None, keep: np.ndarray, hz: int) -> np.ndarray:
    c = cash_schedule() if contrib is None else np.asarray(contrib, dtype=float)
    if c.ndim == 1:
        c = np.broadcast_to(c, (len(keep), len(c)))
    if c.shape != (len(keep), hz):
        raise ValueError(f"contrib: shape {c.shape}, expected ({hz},) or ({len(keep)}, {hz})")
    c = np.array(c[keep])
    if not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("contrib: cash must be finite and >= 0")
    if (c[:, 0] <= 0).any():
        raise ValueError("contrib: every cohort needs cash at its first fill (age 0)")
    return c


def _check_rows(bed: Bed, ret: np.ndarray, k: np.ndarray, lo: int, hi: int) -> None:
    """Costs and the benchmark columns must be finite on every row the cohorts use."""
    if "RF" not in bed.col:
        raise ValueError("bed has no RF column")
    rows = slice(lo, hi + 1)
    bad = ~np.isfinite(k[rows])
    if bad.any():
        raise ValueError(f"no cost for a trade at row {lo + int(np.argmax(bad))}")
    for name, j in bed.col.items():
        miss = np.isnan(ret[rows, j])
        if miss.any():
            row = lo + int(np.argmax(miss))
            raise ValueError(f"benchmark column {name} has no return at row {row}")


def simulate(
    rule: Rule,
    bed: Bed,
    *,
    starts: np.ndarray | None = None,
    cost_mult: float = 1.0,
    contrib: np.ndarray | None = None,
    asset_ret: np.ndarray | None = None,
) -> SimResult:
    """Run `rule` for every start (default `bed.starts`) over H = max(horizons) months.

    `contrib` overrides the cash schedule: (H,) for every cohort, or (len(starts), H) with
    one row per start as passed (an excluded start's row goes with it). `asset_ret` (T x N)
    replaces `bed.panel.month_ret` (input bootstrap, stresses). `cost_mult` scales
    `bed.costs`. `rule.path_dependent` picks the full or the fast path.
    """
    hz = horizon()
    s_in, keep = _kept_starts(bed, starts, hz)
    s = s_in[keep]
    cash = _cash(contrib, keep, hz)
    ret = bed.panel.month_ret if asset_ret is None else np.asarray(asset_ret, dtype=float)
    if ret.shape != bed.panel.month_ret.shape:
        raise ValueError(f"asset_ret: shape {ret.shape}, expected {bed.panel.month_ret.shape}")
    k = np.asarray(bed.costs, dtype=float) * float(cost_mult)
    _check_rows(bed, ret, k, int(s.min()), int(s.max()) + hz - 1)
    run = _run_full if rule.path_dependent else _run_fast
    wealth, base, sold = run(rule, bed, s, cash, k, ret)
    nan = np.full_like(base, np.nan)
    cohort_ret = np.divide(wealth[:, 1:], base, out=nan, where=base > 0) - 1.0
    share = np.divide(sold, base, out=np.zeros_like(base), where=base > 0)
    turnover = share.sum(axis=1) * MONTHS_PER_YEAR / hz
    return SimResult(wealth, cohort_ret, turnover, s.copy(), int((~keep).sum()))


def flex_exit(
    w_k: np.ndarray, w_b: np.ndarray, trigger: np.ndarray, cfg: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`growth_replay`'s flexible exit with both arms valued on the same date (spec section 4).

    `cfg` is the `beat_qqq_test` block (`flex` and `horizons`); m0, m1 = min, max(horizons).
    Per cohort, the `trigger` wealth path sets the exit age tau. peak = max of trigger over
    ages m0 - trail_months..m0. tau = m0, unless trigger[m0] / peak - 1 <= flex.trigger; then
    tau = the first age in m0+1..m1 with trigger >= peak * (1 + flex.recover), else m1.
    Returns w_k[tau], w_b[tau] and tau (float). A cohort whose trigger (from the peak window
    on), w_k or w_b is not finite through age m1 (24 months after 60) is NaN in all three.
    """
    fx = cfg["flex"]
    hs = sorted(int(h) for h in cfg["horizons"])
    m0, m1 = hs[0], hs[-1]
    lo = m0 - int(fx["trail_months"])
    wk, wb, tr = (np.asarray(x, dtype=float) for x in (w_k, w_b, trigger))
    if tr.ndim != 2 or not wk.shape == wb.shape == tr.shape:
        raise ValueError(f"flex_exit: shapes {wk.shape}, {wb.shape}, {tr.shape} must match")
    wk_tau, wb_tau, tau_out = (np.full(tr.shape[0], np.nan) for _ in range(3))
    if tr.shape[1] <= m1:
        return wk_tau, wb_tau, tau_out
    ok = np.isfinite(tr[:, lo : m1 + 1]).all(axis=1)
    ok &= np.isfinite(wk[:, m0 : m1 + 1]).all(axis=1) & np.isfinite(wb[:, m0 : m1 + 1]).all(axis=1)
    peak = tr[:, lo : m0 + 1].max(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fired = (peak > 0) & (tr[:, m0] / peak - 1.0 <= float(fx["trigger"]))
        back = tr[:, m0 + 1 : m1 + 1] >= peak[:, None] * (1.0 + float(fx["recover"]))
    late = np.where(back.any(axis=1), m0 + 1 + back.argmax(axis=1), m1)
    tau = np.where(fired, late, m0)
    rows = np.flatnonzero(ok)
    tau_out[rows] = tau[rows]
    wk_tau[rows], wb_tau[rows] = wk[rows, tau[rows]], wb[rows, tau[rows]]
    return wk_tau, wb_tau, tau_out
