"""Rules for `make beat-qqq-test` (spec appendix ก), each a `beat_qqq_sim.Rule`.
Part 1: A00, A02, A03, A05-A07, A09-A12, A14. Part 2: A01, A04, A08, A13, A15-A18.

Every rule reads `bed.panel` at rows <= t only (month-end t and before; daily rows up to
`me_day_pos[t]`), never `month_ret[t]`, `fill_level[t]` or `fills[t]`, which lie after the
month-end. A selection rule (`Selection`) picks within `bed.universes[self.universe]` masked
by `panel.eligible(t, self.lookback, min_firms)` (`selectable`) and ranks through
`score(t, bed)` (ruling R3: higher = preferred, NaN = not selectable), so the placebo can
swap in random scores; A17 also routes dip money through `dip_pick`. Top-N counts are a
share of the eligible count, `frac_count`, except A17's fixed four sleeves (ruling R20).
Weights are full-length vectors: T-bills in the
"RF" column, the benchmark in "B", the market in "M". With nothing selectable a rule holds
T-bills.

Path-independent rules return one target a month (the engine's fast path). Path-dependent
ones decide per cohort from its `held`, its cash (`memo[CASH_KEY]`) and its start `t0`:
A02_v1, A12_v1, A14_b/c/d (ruling R15) and every part-2 rule but A04 and A16. Per-cohort
state lives in `memo` keyed by start row (ruling R18): A17's sleeves (rebuildable from rows
<= t0) and A16_v1's two books (not rebuildable: a cohort must be seen every month of its
life). Rules that place the lump apart from the month's contribution (A15_v1, A16_v1, A17)
split the age-0 cash by the lump's share in config. Parameters are the spec's locked values
as defaults; `CONFIGS` holds the 43 configurations (`part1_configs()` + `part2_configs()`),
`NULL_RULE` is A00.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

from beat_qqq_data import VOL_WINDOW, YEAR_WINDOW, Bed  # noqa: E402
from beat_qqq_sim import CASH_KEY, Decision, Rule, cash_schedule  # noqa: E402
from etf_universe import load_run_config  # noqa: E402

ROUND_EPS = 1e-9  # a float product a hair under k + 0.5 still rounds up (0.7 * 45 = 31.4999...)
UPKEEP = ("monthly", "annual_band", "cash_only", "drift")


@lru_cache(maxsize=1)
def _min_firms() -> int:
    return int(load_run_config()["beat_qqq_test"]["min_firms"])


# ---- selection helpers ----------------------------------------------------------------


def frac_count(frac: float, n_eligible: int) -> int:
    """Names to hold: `frac` of the eligible count rounded to the nearest (a half rounds
    up), at least 1 (spec section 1); 0 when nothing is eligible."""
    if n_eligible <= 0:
        return 0
    return max(1, math.floor(frac * n_eligible + 0.5 + ROUND_EPS))


def top_n(scores: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    """Bool mask of the `n` highest finite scores inside `mask` (all of them if fewer);
    a tie goes to the lower column."""
    s = np.asarray(scores, dtype=float)
    idx = np.flatnonzero(np.asarray(mask, dtype=bool) & np.isfinite(s))
    out = np.zeros(len(s), dtype=bool)
    if n > 0 and len(idx):
        order = idx[np.lexsort((idx, -s[idx]))]
        out[order[:n]] = True
    return out


def top_frac(scores: np.ndarray, mask: np.ndarray, frac: float) -> np.ndarray:
    """`top_n` with n = `frac_count(frac, n_eligible)`, n_eligible = the finite scores in
    `mask`."""
    ok = np.asarray(mask, dtype=bool) & np.isfinite(np.asarray(scores, dtype=float))
    return top_n(scores, ok, frac_count(frac, int(ok.sum())))


def _unit_vec(n: int, j: int) -> np.ndarray:
    w = np.zeros(n)
    w[j] = 1.0
    return w


def _equal(sel: np.ndarray, rf: int) -> np.ndarray:
    """1 / k on the k selected columns; all T-bills when none is."""
    sel = np.asarray(sel, dtype=bool)
    if not sel.any():
        return _unit_vec(len(sel), rf)
    return sel / float(sel.sum())


def _by_deficit(
    base: np.ndarray, money: np.ndarray, value: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """`base` (C x N dollars) plus `money` (C,) spread over the columns under w * `value` in
    proportion to their dollar deficit (by w where none is under): the engine's deficit
    rule (`beat_qqq_sim._deficit_buy`, `growth_replay._contribute_cashflow`), without cost.
    `w` is one target (N,) or one per cohort (C x N)."""
    wc = np.broadcast_to(np.asarray(w, dtype=float), base.shape)
    deficit = np.clip(value[:, None] * wc - base, 0.0, None)
    dsum = deficit.sum(axis=1, keepdims=True)
    share = np.divide(deficit, dsum, out=np.array(wc, copy=True), where=dsum > 0)
    return base + share * money[:, None]


def _col(bed: Bed, name: str) -> int:
    if name not in bed.col:
        raise ValueError(f"bed has no {name} column")
    return bed.col[name]


# ---- the base class -------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RuleBase:
    """Shared fields and the path-independent `decide`: one `target(t, bed)` for every
    cohort. Subclasses set `lookback` (months before t a rule reads, also its eligibility
    window) and override `path_dependent` when they decide per cohort."""

    name: str
    universe: str = "kf49"
    min_firms: int = field(default_factory=_min_firms)

    @property
    def lookback(self) -> int:
        return 0

    @property
    def path_dependent(self) -> bool:
        return False

    def selectable(self, t: int, bed: Bed) -> np.ndarray:
        """Universe members eligible at t: `self.lookback` complete months, at least
        `min_firms` firms, alive."""
        mask = np.zeros(len(bed.panel.assets), dtype=bool)
        mask[bed.universes[self.universe]] = True
        return mask & bed.panel.eligible(t, self.lookback, self.min_firms)

    def target(self, t: int, bed: Bed) -> np.ndarray:
        raise NotImplementedError

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        return Decision(target=np.tile(self.target(t, bed), (len(age), 1)))


@dataclass(frozen=True, eq=False)
class Selection(RuleBase):
    """A rule that holds the top `frac` of the selectable names by `score` (ruling R3: higher
    = preferred, NaN = not selectable), so the placebo can swap in random scores."""

    frac: float = 1.0

    def score(self, t: int, bed: Bed) -> np.ndarray:
        raise NotImplementedError

    def selected(self, t: int, bed: Bed) -> np.ndarray:
        return top_frac(self.score(t, bed), self.selectable(t, bed), self.frac)


# ---- A00 ------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class HoldBenchmark(RuleBase):
    """A00: 100% B, lump and cash; never sells (the reference line, no verdict). The
    universe is unused."""

    name: str = "A00"

    def target(self, t: int, bed: Bed) -> np.ndarray:
        return _unit_vec(len(bed.panel.assets), _col(bed, "B"))


# ---- A02, A10: industry momentum 12-2 ---------------------------------------------------


@dataclass(frozen=True, eq=False)
class Momentum(Selection):
    """A02: KF49; score = cumulative return over months t-11..t-1 (month-end t-12 to t-1);
    hold the top `frac` (a tercile) equally; re-sorted and traded to target every month,
    the month's cash included.

    A02_v1 (`topup_only`, ruling R15): names that leave the tercile are sold; their proceeds
    and the cash buy the members under target by dollar deficit; a member is never trimmed
    (the engine still takes its trading cost pro rata from the whole book).
    """

    name: str = "A02"
    frac: float = 1 / 3
    start: int = 12
    skip: int = 1
    topup_only: bool = False

    @property
    def lookback(self) -> int:
        return self.start

    @property
    def path_dependent(self) -> bool:
        return self.topup_only

    def score(self, t: int, bed: Bed) -> np.ndarray:
        return bed.panel.trailing(t, self.start, self.skip)

    def target(self, t: int, bed: Bed) -> np.ndarray:
        return _equal(self.selected(t, bed), _col(bed, "RF"))

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        w = self.target(t, bed)
        if not self.topup_only:
            return Decision(target=np.tile(w, (len(age), 1)))
        cash = np.asarray(memo[CASH_KEY], dtype=float)
        value = held.sum(axis=1) + cash
        keep = np.where(w > 0, held, 0.0)
        book = _by_deficit(keep, value - keep.sum(axis=1), value, w)
        tgt = np.tile(w, (len(age), 1))
        ok = value > 0
        tgt[ok] = book[ok] / value[ok, None]
        return Decision(target=tgt)


@dataclass(frozen=True, eq=False)
class VolScaledMomentum(Momentum):
    """A10 (Barroso & Santa-Clara 2015): the A02 sleeve picked at t, scaled by s_t =
    min(target_vol / sigma_t, 1), the rest in B; traded to target monthly, the cash restoring
    the split first. With no sleeve the whole book is in B.

    sigma_t (ruling R16) = SD of the sleeve's REALIZED daily returns over the 182 calendar
    days to month-end t: a day d in (month-end m, month-end m+1] earns the equal-weight
    return of the A02 picks of month-end m (T-bills if A02 had none), each pick rebuilt from
    rows <= m; annualized by the trading rows of the 365 calendar days to t, as `vol182`.
    """

    name: str = "A10"
    topup_only: bool = field(default=False, init=False)
    target_vol: float = 0.12
    window: str = VOL_WINDOW
    year: str = YEAR_WINDOW

    def sleeve_returns(self, t: int, bed: Bed) -> np.ndarray:
        """The sleeve's daily returns on the window's days (NaN on a day no month-end
        precedes, or where none of its picks reports)."""
        p = bed.panel
        if p.daily_ret is None or p.me_day_pos is None:
            raise ValueError(f"{self.name}: the panel has no daily returns")
        rows = p.window_rows(t, self.window)
        day = np.arange(rows.start, rows.stop)
        owner = np.searchsorted(p.me_day_pos, day, side="left") - 1  # last month-end before d
        out = np.full(len(day), np.nan)
        rf = _col(bed, "RF")
        for m in np.unique(owner[owner >= 0]):
            on = owner == m
            cols = np.flatnonzero(_equal(self.selected(int(m), bed), rf))
            r = p.daily_ret[day[on]][:, cols]
            n = np.isfinite(r).sum(axis=1)
            total = np.where(np.isfinite(r), r, 0.0).sum(axis=1)
            out[on] = np.divide(total, n, out=np.full(len(n), np.nan), where=n > 0)
        return out

    def sleeve_vol(self, t: int, bed: Bed) -> float:
        r = self.sleeve_returns(t, bed)
        r = r[np.isfinite(r)]
        year = bed.panel.window_rows(t, self.year)
        if len(r) < 2:
            raise ValueError(f"{self.name}: no sleeve volatility at row {t}")
        return float(np.std(r, ddof=1) * math.sqrt(year.stop - year.start))

    def target(self, t: int, bed: Bed) -> np.ndarray:
        sel = self.selected(t, bed)
        b = _col(bed, "B")
        if not sel.any():
            return _unit_vec(len(sel), b)
        sigma = self.sleeve_vol(t, bed)
        s = 1.0 if sigma <= self.target_vol else self.target_vol / sigma
        w = s * _equal(sel, _col(bed, "RF"))
        w[b] += 1.0 - s
        return w


# ---- A03: Faber relative strength -------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Faber(Selection):
    """A03 (Faber 2010): KF10; score = mean of the 1, 3, 6, 9 and 12-month returns; hold the
    top `frac` equally (3 of 10; v1 1, v2 2), rebalanced monthly."""

    name: str = "A03"
    universe: str = "kf10"
    frac: float = 0.3
    horizons: tuple[int, ...] = (1, 3, 6, 9, 12)

    @property
    def lookback(self) -> int:
        return max(self.horizons)

    def score(self, t: int, bed: Bed) -> np.ndarray:
        return np.mean([bed.panel.trailing(t, h, 0) for h in self.horizons], axis=0)

    def target(self, t: int, bed: Bed) -> np.ndarray:
        return _equal(self.selected(t, bed), _col(bed, "RF"))


# ---- A05, A06, A09: timing the benchmark --------------------------------------------------


def _bench_trailing(
    rule: RuleBase, bed: Bed, t: int, months: int, names: tuple[str, ...]
) -> list[float]:
    r = bed.panel.trailing(t, months, 0)
    out = [float(r[_col(bed, n)]) for n in names]
    if not all(math.isfinite(x) for x in out):
        raise ValueError(f"{rule.name}: no {months}-month return for {', '.join(names)} at row {t}")
    return out


@dataclass(frozen=True, eq=False)
class DualMomentum(RuleBase):
    """A05 (GEM adapted): if B's 12-month return beats T-bills', hold whichever of B and M
    returned more over 12 months (a tie: B); otherwise T-bills. The whole book switches when
    the signal does; cash goes 100% to the asset held."""

    name: str = "A05"
    months: int = 12

    @property
    def lookback(self) -> int:
        return self.months

    def target(self, t: int, bed: Bed) -> np.ndarray:
        rb, rm, rr = _bench_trailing(self, bed, t, self.months, ("B", "M", "RF"))
        risky = "B" if rb >= rm else "M"
        pick = risky if rb > rr else "RF"
        return _unit_vec(len(bed.panel.assets), _col(bed, pick))


@dataclass(frozen=True, eq=False)
class TrendOnBenchmark(RuleBase):
    """A06 (Faber 2007): B's month-end total-return level against its 10-month SMA of
    month-end levels: below -> 100% T-bills, otherwise (a tie included) 100% B.
    A06_v1 (`mode="excess"`): B's 12-month return minus T-bills' > 0 -> B, else T-bills."""

    name: str = "A06"
    mode: str = "sma"
    sma_months: int = 10
    months: int = 12

    def __post_init__(self) -> None:
        if self.mode not in ("sma", "excess"):
            raise ValueError(f"{self.name}: mode {self.mode!r}, expected 'sma' or 'excess'")

    @property
    def lookback(self) -> int:
        return self.sma_months - 1 if self.mode == "sma" else self.months

    def risk_on(self, t: int, bed: Bed) -> bool:
        if self.mode == "excess":
            rb, rr = _bench_trailing(self, bed, t, self.months, ("B", "RF"))
            return rb - rr > 0
        b = _col(bed, "B")
        level, sma = float(bed.panel.me_level[t, b]), float(bed.panel.sma(t, self.sma_months)[b])
        if not (math.isfinite(level) and math.isfinite(sma)):
            raise ValueError(f"{self.name}: no {self.sma_months}-month SMA of B at row {t}")
        return not level < sma

    def target(self, t: int, bed: Bed) -> np.ndarray:
        pick = "B" if self.risk_on(t, bed) else "RF"
        return _unit_vec(len(bed.panel.assets), _col(bed, pick))


@dataclass(frozen=True, eq=False)
class VolManaged(RuleBase):
    """A09 (Moreira & Muir 2017), capped at 1x (ruling R14): B's weight for the month after
    t is min(c_t / RV_t, 1), the rest T-bills, reset monthly. RV_t = `rv_month[t]` of B.
    c_t uses months s <= t: f_s = B's return from month-end s-1 to s, RV_{s-1} =
    `rv_month[s-1]`, c = sqrt(Var(f) / Var(f / RV_lag)) so that Var((c / RV_{s-1}) f_s) =
    Var(f_s). Until `min_months` such pairs exist, B is held fully."""

    name: str = "A09"
    min_months: int = 120

    def _pairs(self, t: int, bed: Bed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, b = bed.panel, _col(bed, "B")
        lv = p.me_level[: t + 1, b]
        with np.errstate(invalid="ignore", divide="ignore"):
            f = lv[1:] / lv[:-1] - 1.0
        lag = p.rv_month[:t, b]
        ok = np.asarray(p.month_ok, dtype=bool)[1 : t + 1, b] & np.isfinite(f)
        ok &= np.isfinite(lag) & (lag > 0)
        return f, lag, ok

    def history_months(self, t: int, bed: Bed) -> int:
        """The (f_s, RV_{s-1}) pairs available at t; below `min_months` B is held fully."""
        return int(self._pairs(t, bed)[2].sum())

    def weight(self, t: int, bed: Bed) -> float:
        p, b = bed.panel, _col(bed, "B")
        f, lag, ok = self._pairs(t, bed)
        if int(ok.sum()) < self.min_months:
            return 1.0
        f, lag = f[ok], lag[ok]
        c = math.sqrt(float(np.var(f, ddof=1)) / float(np.var(f / lag, ddof=1)))
        rv_t = float(p.rv_month[t, b])
        if not math.isfinite(rv_t) or rv_t < 0:
            raise ValueError(f"{self.name}: no daily variance of B in month {t}")
        return 1.0 if rv_t <= 0 else min(c / rv_t, 1.0)

    def target(self, t: int, bed: Bed) -> np.ndarray:
        w = self.weight(t, bed)
        out = w * _unit_vec(len(bed.panel.assets), _col(bed, "B"))
        out[_col(bed, "RF")] += 1.0 - w
        return out


# ---- A07: time-series momentum per industry -----------------------------------------------


@dataclass(frozen=True, eq=False)
class IndustryTSMOM(RuleBase):
    """A07 (Hurst, Ooi & Pedersen), long only: KF49 (v1 KF10) with base weight 1/N over the
    N selectable; each holds base x (its positive excess returns over T-bills among the 1, 3
    and 12-month ones) / 3; the rest in T-bills. Traded to target monthly."""

    name: str = "A07"
    horizons: tuple[int, ...] = (1, 3, 12)

    @property
    def lookback(self) -> int:
        return max(self.horizons)

    def signal(self, t: int, bed: Bed) -> np.ndarray:
        """Share of positive excess-return signals per column; NaN where not selectable."""
        rf = _col(bed, "RF")
        hits = np.zeros(len(bed.panel.assets))
        for h in self.horizons:
            r = bed.panel.trailing(t, h, 0)
            if not math.isfinite(float(r[rf])):
                raise ValueError(f"{self.name}: no {h}-month T-bill return at row {t}")
            hits += (r - r[rf]) > 0
        out = hits / len(self.horizons)
        out[~self.selectable(t, bed)] = np.nan
        return out

    def target(self, t: int, bed: Bed) -> np.ndarray:
        s = self.signal(t, bed)
        ok = np.isfinite(s)
        w = np.zeros(len(s))
        if ok.any():
            w[ok] = s[ok] / float(ok.sum())
        w[_col(bed, "RF")] += 1.0 - w.sum()
        return w


# ---- A11: low volatility ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LowVol(Selection):
    """A11: KF49; score = minus the SD of monthly returns over the complete months that run
    back unbroken from t, at most `months` (60) and at least `min_months` (24, the
    eligibility window); hold the lowest `frac` (a quintile) equally, rebalanced monthly.
    A11_v1 (`cap_weight`): weights by size (Average Firm Size x Number of Firms, ruling R13);
    an industry without a size at t is not selectable."""

    name: str = "A11"
    frac: float = 0.2
    months: int = 60
    min_months: int = 24
    cap_weight: bool = False

    @property
    def lookback(self) -> int:
        return self.min_months

    def selectable(self, t: int, bed: Bed) -> np.ndarray:
        mask = super().selectable(t, bed)
        if self.cap_weight:
            size = self._size(t, bed)
            mask &= np.isfinite(size) & (size > 0)
        return mask

    def _size(self, t: int, bed: Bed) -> np.ndarray:
        if bed.panel.size is None:
            raise ValueError(f"{self.name}: the panel has no sizes")
        return bed.panel.size[t]

    def score(self, t: int, bed: Bed) -> np.ndarray:
        p = bed.panel
        lo = max(1, t - self.months + 1)
        ok = np.asarray(p.month_ok, dtype=bool)[lo : t + 1]
        run = np.cumprod(ok[::-1], axis=0)[::-1]  # 1 where every month from here to t is ok
        lv = p.me_level[lo - 1 : t + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(run == 1, lv[1:] / lv[:-1] - 1.0, np.nan)
        n = run.sum(axis=0)
        sd = np.full(len(p.assets), np.nan)
        enough = n >= max(self.min_months, 2)
        sd[enough] = np.nanstd(r[:, enough], axis=0, ddof=1)
        return -sd

    def target(self, t: int, bed: Bed) -> np.ndarray:
        sel = self.selected(t, bed)
        if not self.cap_weight or not sel.any():
            return _equal(sel, _col(bed, "RF"))
        w = np.where(sel, self._size(t, bed), 0.0)
        return w / w.sum()


# ---- A12, A14: equal weight and its upkeep ------------------------------------------------


@dataclass(frozen=True, eq=False)
class EqualWeight(RuleBase):
    """A12 (KF49) and A14 (KF10): 1/N over the eligible industries, with one of four upkeeps
    (ruling R15) on the same cash flow:
    - `monthly` (A12, A14_a): traded to target every month, the cash included
    - `annual_band` (A12_v1, A14_b): at cohort ages 12, 24, ... a full rebalance if any
      |w - 1/N| >= `band`, w read after the month's cash goes in by deficit (as
      `growth_replay`'s band); otherwise the cash buys the underweights by dollar deficit
    - `cash_only` (A14_c): the cash buys the underweights by deficit; never sells
    - `drift` (A14_d): the cash is split 1/N; never rebalanced
    """

    name: str = "A12"
    upkeep: str = "monthly"
    band: float = 0.05
    check_every: int = 12

    def __post_init__(self) -> None:
        if self.upkeep not in UPKEEP:
            raise ValueError(f"{self.name}: upkeep {self.upkeep!r}, expected one of {UPKEEP}")

    @property
    def path_dependent(self) -> bool:
        return self.upkeep != "monthly"

    def target(self, t: int, bed: Bed) -> np.ndarray:
        return _equal(self.selectable(t, bed), _col(bed, "RF"))

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        w = self.target(t, bed)
        tgt = np.tile(w, (len(age), 1))
        if self.upkeep == "monthly":
            return Decision(target=tgt)
        if self.upkeep == "drift":
            return Decision(contrib=tgt)
        if self.upkeep == "cash_only":
            return Decision(target=tgt, buy_only=np.ones(len(age), dtype=bool))
        return Decision(target=tgt, buy_only=~self._breach(held, memo, age, w))

    def _breach(self, held: np.ndarray, memo: dict, age: np.ndarray, w: np.ndarray) -> np.ndarray:
        cash = np.asarray(memo[CASH_KEY], dtype=float)
        check = (age > 0) & (age % self.check_every == 0)
        value = held.sum(axis=1) + cash
        book = _by_deficit(held, cash, value, w)
        cur = np.divide(book, value[:, None], out=np.zeros_like(book), where=value[:, None] > 0)
        return check & (np.abs(cur - w).max(axis=1) >= self.band)


# ---- part 2: shared pieces ----------------------------------------------------------------


def _dead_to_rf(w: np.ndarray, alive: np.ndarray, rf: int) -> np.ndarray:
    """C x N weights with every column not alive at t moved to T-bills."""
    dead = ~np.asarray(alive, dtype=bool)
    dead[rf] = False
    if not dead.any():
        return w
    out = w.copy()
    out[:, rf] += out[:, dead].sum(axis=1)
    out[:, dead] = 0.0
    return out


def _move_flagged(w: np.ndarray, flagged: np.ndarray, dest: int) -> np.ndarray:
    """C x N weights with the flagged columns' weight moved to column `dest`."""
    out = np.where(flagged, 0.0, w)
    out[:, dest] += np.where(flagged, w, 0.0).sum(axis=1)
    return out


def _cash(memo: dict, n_c: int) -> np.ndarray:
    cash = np.asarray(memo[CASH_KEY], dtype=float)
    if cash.shape != (n_c,):
        raise ValueError(f"memo cash: shape {cash.shape}, expected ({n_c},)")
    return cash


def _book_target(book: np.ndarray, value: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """A C x N dollar book as weights of `value`; `fallback` rows where the value is 0."""
    out = np.array(fallback, dtype=float, copy=True)
    ok = value > 0
    out[ok] = book[ok] / value[ok, None]
    return out


# ---- A01, A08: six overlapping cohorts (Jegadeesh-Titman) ---------------------------------


@dataclass(frozen=True, eq=False)
class Overlapping(Selection):
    """`hold` (6) overlapping cohorts: each month the cohort picked at month-end t replaces
    the oldest. For an engine cohort that started at row t0 the target at row t is
    (1 / hold) sum_{k=0..hold-1} EW(selected(max(t - k, t0))): the lump is split into `hold`
    parts on the start ranking that mature at ages 1..hold, and the book is traded to that
    mix every month, the month's cash included. A name picked at an earlier month-end that is
    not alive at t gives its weight to T-bills."""

    hold: int = 6

    @property
    def path_dependent(self) -> bool:
        return True

    def cohort_targets(self, t: int, bed: Bed, t0: np.ndarray) -> np.ndarray:
        t0 = np.asarray(t0, dtype=int)
        if (t0 > t).any():
            raise ValueError(f"{self.name}: a cohort starts after row {t}")
        rf = _col(bed, "RF")
        out = np.zeros((len(t0), len(bed.panel.assets)))
        picks: dict[int, np.ndarray] = {}
        for k in range(self.hold):
            s = np.maximum(t - k, t0)
            for row in np.unique(s):
                r = int(row)
                if r not in picks:
                    picks[r] = _equal(self.selected(r, bed), rf)
                out[s == row] += picks[r]
        return _dead_to_rf(out / self.hold, bed.panel.alive[t], rf)

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        return Decision(target=self.cohort_targets(t, bed, t0))


@dataclass(frozen=True, eq=False)
class ShortMomentum(Overlapping):
    """A01 (Moskowitz & Grinblatt 1999): KF49; score = cumulative return over months t-5..t
    (month-end t-6 to t); the top `frac` (15%, 7 of 49) equally, six overlapping cohorts.
    A01_v1 (Grundy & Martin 2001) skips month t: months t-6..t-1 (`start=7, skip=1`);
    A01_v2 holds the top 30% (15 of 49)."""

    name: str = "A01"
    frac: float = 0.15
    start: int = 6
    skip: int = 0

    @property
    def lookback(self) -> int:
        return self.start

    def score(self, t: int, bed: Bed) -> np.ndarray:
        return bed.panel.trailing(t, self.start, self.skip)


@dataclass(frozen=True, eq=False)
class HighProximity(Overlapping):
    """A08 (George & Hwang 2004, by industry): KF49; score = month-end level over the highest
    daily level of the 365 calendar days to t (`hi365`, spec section 1's "252 trading days");
    the top `frac` (30%, 15 of 49) equally, six overlapping cohorts as A01. A08_v1: top 15%."""

    name: str = "A08"
    frac: float = 0.30
    months: int = 12

    @property
    def lookback(self) -> int:
        return self.months

    def score(self, t: int, bed: Bed) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return bed.panel.me_level[t] / bed.panel.hi365[t]


# ---- A04: Faber with a trend hedge -------------------------------------------------------

HEDGES = ("market", "sector")


@dataclass(frozen=True, eq=False)
class FaberHedge(Faber):
    """A04: A03's picks with a trend hedge on month-end levels against their `sma_months`
    (10) SMA; a level equal to its SMA is not below it.
    - `hedge="market"`: the market (`market` column; "M" = the KF VW market in design, B1 in
      confirm) below its SMA -> 100% T-bills for the month, the cash included
    - A04_v1 (`hedge="sector"`): each pick below its own SMA sends its share to T-bills
    """

    name: str = "A04"
    hedge: str = "market"
    sma_months: int = 10
    market: str = "M"

    def __post_init__(self) -> None:
        if self.hedge not in HEDGES:
            raise ValueError(f"{self.name}: hedge {self.hedge!r}, expected one of {HEDGES}")

    def _below(self, t: int, bed: Bed, cols: np.ndarray) -> np.ndarray:
        level = bed.panel.me_level[t, cols]
        sma = bed.panel.sma(t, self.sma_months)[cols]
        if not (np.isfinite(level).all() and np.isfinite(sma).all()):
            raise ValueError(f"{self.name}: no {self.sma_months}-month SMA at row {t}")
        return level < sma

    def target(self, t: int, bed: Bed) -> np.ndarray:
        w = super().target(t, bed)
        rf = _col(bed, "RF")
        if self.hedge == "market":
            if self._below(t, bed, np.array([_col(bed, self.market)]))[0]:
                return _unit_vec(len(w), rf)
            return w
        picks = np.flatnonzero(w > 0)
        picks = picks[picks != rf]
        if not len(picks):
            return w
        low = picks[self._below(t, bed, picks)]
        out = w.copy()
        out[rf] += out[low].sum()
        out[low] = 0.0
        return out


# ---- A13: core and satellite ---------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CoreSatellite(RuleBase):
    """A13 (ruling R17): `core_weight` (80%; v2 70%, v3 60%) in B, the rest a satellite that
    keeps its own rule (A08; v1 A02). Core = the `core` column only; the satellite = every
    other column (T-bills left by its dead picks included).
    - the month's cash goes to the side under its target by dollar deficit (both reach it
      when the cash covers both; by target weight when neither is under)
    - at cohort ages 12, 24, ... the whole split is reset when |w_core - core_weight| >=
      `band`, w_core read after the cash (as A12_v1)
    - the satellite trades every month to its rule's target within its own dollars. It sees
      its own holdings and its cash share, which is negative on a reset month that moves
      money to the core; it must return a target (no buy_only) with nothing in the core
    """

    name: str = "A13"
    core_weight: float = 0.80
    satellite: Rule = field(default_factory=lambda: HighProximity("A08"))
    band: float = 0.05
    check_every: int = 12
    core: str = "B"

    def __post_init__(self) -> None:
        object.__setattr__(self, "universe", self.satellite.universe)

    @property
    def lookback(self) -> int:
        return self.satellite.lookback

    @property
    def path_dependent(self) -> bool:
        return True

    def split(
        self, bed: Bed, held: np.ndarray, cash: np.ndarray, age: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Core and satellite dollars after this month's cash, (C,) each, and whether the
        annual check reset the split."""
        b = _col(bed, self.core)
        c_h = held[:, b]
        s_h = held.sum(axis=1) - c_h
        value = c_h + s_h + cash
        w2 = np.array([self.core_weight, 1.0 - self.core_weight])
        after = _by_deficit(np.column_stack([c_h, s_h]), cash, value, w2)
        cur = np.divide(
            after[:, 0], value, out=np.full(len(value), self.core_weight), where=value > 0
        )
        check = (age > 0) & (age % self.check_every == 0)
        reset = check & (np.abs(cur - self.core_weight) >= self.band)
        after[reset] = value[reset, None] * w2
        return after[:, 0], after[:, 1], reset

    def _satellite_target(
        self,
        t: int,
        bed: Bed,
        sat_h: np.ndarray,
        sat_cash: np.ndarray,
        age: np.ndarray,
        t0: np.ndarray,
        memo: dict,
    ) -> np.ndarray:
        sub = memo.setdefault((self.name, "satellite"), {})
        sub[CASH_KEY] = sat_cash
        dec = self.satellite.decide(t, bed, sat_h, age, t0, sub)
        b = _col(bed, self.core)
        no_buy_only = dec.buy_only is None or not np.asarray(dec.buy_only, dtype=bool).any()
        if dec.target is None or not no_buy_only:
            raise ValueError(f"{self.name}: the satellite must return a target, no buy_only")
        tgt = np.asarray(dec.target, dtype=float)
        if tgt.shape != sat_h.shape or (np.abs(tgt[:, b]) > 0).any():
            raise ValueError(f"{self.name}: the satellite target must leave {self.core} empty")
        return tgt

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        cash = _cash(memo, len(age))
        b = _col(bed, self.core)
        core_new, sat_new, _ = self.split(bed, held, cash, age)
        sat_h = held.copy()
        sat_h[:, b] = 0.0
        sat_cash = sat_new - sat_h.sum(axis=1)
        tgt = self._satellite_target(t, bed, sat_h, sat_cash, age, t0, memo)
        book = tgt * sat_new[:, None]
        book[:, b] += core_new
        fallback = np.tile(_unit_vec(held.shape[1], b), (len(age), 1))
        return Decision(target=_book_target(book, held.sum(axis=1) + cash, fallback))


# ---- A15, A16: long-term reversal and value + momentum ------------------------------------


@lru_cache(maxsize=1)
def _lump_share() -> float:
    """The lump's share of a cohort's age-0 cash (spec section 4): lump / cash_schedule[0].
    Rules that place the lump apart from the month's contribution split the age-0 cash by
    this share, so a scaled cash path (simulate's `contrib`) keeps the split."""
    cfg = load_run_config()["beat_qqq_test"]
    return float(cfg["lump"]) / float(cash_schedule(cfg)[0])


@dataclass(frozen=True, eq=False)
class Reversal(Selection):
    """A15 (DeBondt & Thaler; Bornholt et al.), cash only: KF49; score = minus the cumulative
    return over months t-59..t-12 (month-end t-60 to t-12); each month's cash buys that
    month's bottom `frac` (25%, 12 of 49) equally, the lump the start month's; nothing is
    sold or rebalanced until the exit.
    - A15_v1 (`lump_in="B"`): the lump's share of the age-0 cash goes to B
    - A15_v2: months t-59..t, no skip (`skip=0`)
    """

    name: str = "A15"
    frac: float = 0.25
    start: int = 60
    skip: int = 12
    lump_in: str | None = None
    lump_share: float = field(default_factory=_lump_share)

    @property
    def lookback(self) -> int:
        return self.start

    @property
    def path_dependent(self) -> bool:
        return True

    def score(self, t: int, bed: Bed) -> np.ndarray:
        return -bed.panel.trailing(t, self.start, self.skip)

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        w = _equal(self.selected(t, bed), _col(bed, "RF"))
        contrib = np.tile(w, (len(age), 1))
        if self.lump_in is not None:
            lump = _unit_vec(len(w), _col(bed, self.lump_in))
            contrib[age == 0] = self.lump_share * lump + (1.0 - self.lump_share) * w
        return Decision(contrib=contrib)


@dataclass(frozen=True, eq=False)
class ValueMomentum(RuleBase):
    """A16 (Asness, Moskowitz & Pedersen 2013): half in A02's top tercile, half in the top
    tercile of minus the return over months t-59..t-12 (`value`), equal weight in each,
    traded back to that every month. A sleeve with nothing selectable holds T-bills.

    A16_v1 (`split_books`, ruling R18): two books per cohort. The momentum book holds the
    lump (its share of the age-0 cash) and is traded monthly to A02's target within its own
    dollars, with no new cash; the contrarian book buys each month's cash into A15's bottom
    25% equally and never sells. Each cohort's momentum share of every asset is kept in
    `memo` by start row, so both books follow their assets' returns; a book in an asset the
    engine moved to T-bills (no return) is pooled into T-bills by its dollars at the last
    trade. A cohort past age 0 with no stored books raises.
    """

    name: str = "A16"
    momentum: Momentum = field(default_factory=lambda: Momentum("A02"))
    value: Reversal = field(default_factory=lambda: Reversal("A16_value", frac=1 / 3))
    split_books: bool = False
    lump_share: float = field(default_factory=_lump_share)

    @property
    def lookback(self) -> int:
        return max(self.momentum.lookback, self.value.lookback)

    @property
    def path_dependent(self) -> bool:
        return self.split_books

    def target(self, t: int, bed: Bed) -> np.ndarray:
        rf = _col(bed, "RF")
        mom = _equal(self.momentum.selected(t, bed), rf)
        return 0.5 * mom + 0.5 * _equal(self.value.selected(t, bed), rf)

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        if not self.split_books:
            return Decision(target=np.tile(self.target(t, bed), (len(age), 1)))
        cash = _cash(memo, len(age))
        rf = _col(bed, "RF")
        store = memo.setdefault((self.name, "books"), {})
        share = self._shares(store, held, age, t0, rf)
        mom_h = share * held
        mom_cash = np.where(age == 0, self.lump_share * cash, 0.0)
        w_m = _equal(self.momentum.selected(t, bed), rf)
        w_c = _equal(self.value.selected(t, bed), rf)
        mom = (mom_h.sum(axis=1) + mom_cash)[:, None] * w_m[None, :]
        book = mom + (held - mom_h) + (cash - mom_cash)[:, None] * w_c[None, :]
        for c, start in enumerate(np.asarray(t0, dtype=int)):
            frac = np.divide(mom[c], book[c], out=np.zeros(len(w_m)), where=book[c] > 0)
            store[int(start)] = (frac, book[c].copy())
        return Decision(
            target=_book_target(book, held.sum(axis=1) + cash, np.tile(w_m, (len(age), 1)))
        )

    def _shares(
        self, store: dict, held: np.ndarray, age: np.ndarray, t0: np.ndarray, rf: int
    ) -> np.ndarray:
        """Each cohort's momentum share of every asset at this fill (C x N)."""
        out = np.zeros(held.shape)
        for c, start in enumerate(np.asarray(t0, dtype=int)):
            if age[c] == 0:
                continue
            if int(start) not in store:
                raise ValueError(
                    f"{self.name}: no books for the cohort that started at row {start}"
                )
            frac, last = store[int(start)]
            out[c] = _pool_dead(frac, last, held[c], rf)
        return out


def _pool_dead(frac: np.ndarray, last: np.ndarray, held: np.ndarray, rf: int) -> np.ndarray:
    """A book's share per asset carried to this fill: a position held at the last trade that
    is now empty was moved to T-bills by the engine, so T-bills' share becomes the
    dollar-weighted share of T-bills and those positions at the last trade."""
    gone = (last > 0) & (held <= 0)
    gone[rf] = False
    if not gone.any():
        return frac
    out = frac.copy()
    pool = last[gone].sum() + last[rf]
    out[rf] = (frac[gone] @ last[gone] + frac[rf] * last[rf]) / pool
    out[gone] = 0.0
    return out


# ---- A17: the repo's method, point in time --------------------------------------------------

A17_MODES = ("band_5pp", "deep_dip")
SLEEVE_WEIGHTS = (0.35, 0.30, 0.20, 0.15)


@dataclass(frozen=True, eq=False)
class RepoSleeves(Selection):
    """A17: at a cohort's start t0, rank KF49 by the 60-month return to t0 and hold ranks
    1..k at `weights` 35/30/20/15 for the whole window (never re-selected; kept in `memo` by
    start row). Ruling R20: a fixed k = min(len(weights), eligible) sleeves, not a share of
    the eligible count (A17 is the point-in-time analog of the owner's four-fund portfolio,
    so spec section 1's top-N scaling does not apply); the first k weights, renormalized.
    `fixed` (ruling R2: asset name -> weight) replaces the selection, for Task 11's named
    portfolios.

    Each month (ruling R19) a sleeve not alive or under `min_firms` at t drops out and the
    others renormalize (none left: T-bills). The lump (its share of the age-0 cash) goes in
    at those weights; the rest of the cash follows the arm:
    - (i) `band_5pp`: by dollar deficit, then a full rebalance when max |w - target| >=
      `band` after the cash
    - (ii) `deep_dip`: if a sleeve's drawdown me_level / hi365 - 1 <= `dip_dd` (-25%) at t,
      all of it to the deepest (`dip_pick`, the placebo's hook); else by dollar deficit;
      never sells
    - (iii) `deep_dip` with `cap` (15pp): a sleeve whose weight before the cash is over its
      target + cap takes no dip money
    `decide_flagged` is A18's entry: flagged sleeves give their target weight to column
    `dest`, flagged dollars are sold into it, and neither takes dip money.
    """

    name: str = "A17_ii"
    weights: tuple[float, ...] = SLEEVE_WEIGHTS
    months: int = 60
    mode: str = "deep_dip"
    cap: float | None = None
    band: float = 0.05
    dip_dd: float = -0.25
    fixed: Mapping[str, float] | None = None
    lump_share: float = field(default_factory=_lump_share)

    def __post_init__(self) -> None:
        if self.mode not in A17_MODES:
            raise ValueError(f"{self.name}: mode {self.mode!r}, expected one of {A17_MODES}")
        if self.fixed is not None:
            fixed = dict(self.fixed)
            if not fixed or any(not (x > 0) for x in fixed.values()):
                raise ValueError(f"{self.name}: fixed sleeves need positive weights")
            object.__setattr__(self, "fixed", MappingProxyType(fixed))

    @property
    def lookback(self) -> int:
        return self.months

    @property
    def path_dependent(self) -> bool:
        return True

    def score(self, t: int, bed: Bed) -> np.ndarray:
        return bed.panel.trailing(t, self.months, 0)

    # -- step 1: the sleeves of each cohort, fixed at its start

    def pick(self, t0: int, bed: Bed) -> np.ndarray:
        """Base weights (N,) chosen at row t0 from rows <= t0."""
        names = bed.panel.assets
        w = np.zeros(len(names))
        if self.fixed is not None:
            for name, x in self.fixed.items():
                if name not in names:
                    raise ValueError(f"{self.name}: no column {name} in the bed")
                w[names.index(name)] = x
            return w / w.sum()
        s = self.score(t0, bed)
        ok = self.selectable(t0, bed) & np.isfinite(s)
        idx = np.flatnonzero(ok)
        order = idx[np.lexsort((idx, -s[idx]))][: len(self.weights)]
        k = len(order)
        w[order] = self.weights[:k]
        return w / w.sum() if k else w

    def selected(self, t: int, bed: Bed) -> np.ndarray:
        """The sleeves a cohort starting at row t would hold (ruling R20: a fixed count)."""
        return top_n(self.score(t, bed), self.selectable(t, bed), len(self.weights))

    def sleeve_weights(self, t: int, bed: Bed, t0: np.ndarray, memo: dict) -> np.ndarray:
        """C x N base weights by cohort start, cached in `memo` per start row."""
        cache = memo.setdefault((self.name, "sleeves"), {})
        t0 = np.asarray(t0, dtype=int)
        out = np.zeros((len(t0), len(bed.panel.assets)))
        for start in np.unique(t0):
            if int(start) > t:
                raise ValueError(f"{self.name}: a cohort starts after row {t}")
            if int(start) not in cache:
                cache[int(start)] = self.pick(int(start), bed)
            out[t0 == start] = cache[int(start)]
        return out

    # -- step 2: this month's targets

    def targets(
        self, t: int, bed: Bed, base: np.ndarray, flagged: np.ndarray | None, dest: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Target weights (C x N) after drop-outs and flags, and the active sleeves' part of
        them (dip candidates)."""
        keep = (base > 0) & bed.panel.eligible(t, 0, self.min_firms)[None, :]
        w = np.where(keep, base, 0.0)
        tot = w.sum(axis=1)
        none = tot <= 0
        w[~none] /= tot[~none, None]
        w[none] = _unit_vec(base.shape[1], _col(bed, "RF"))
        if flagged is None or dest is None:
            return w, np.where(keep, w, 0.0)
        return _move_flagged(w, flagged, dest), np.where(keep & ~flagged, w, 0.0)

    # -- step 3: the dip

    def drawdown(self, t: int, bed: Bed) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return bed.panel.me_level[t] / bed.panel.hi365[t] - 1.0

    def dip_candidates(self, t: int, bed: Bed, held: np.ndarray, ws: np.ndarray) -> np.ndarray:
        """C x N: active sleeves (`ws` > 0) at or below the dip line, not over their cap."""
        dd = self.drawdown(t, bed)
        with np.errstate(invalid="ignore"):
            deep = np.isfinite(dd) & (dd <= self.dip_dd)
        cand = (ws > 0) & deep[None, :]
        if self.cap is not None:
            tot = held.sum(axis=1, keepdims=True)
            cur = np.divide(held, tot, out=np.zeros_like(held), where=tot > 0)
            cand &= ~(cur > ws + self.cap)
        return cand

    def dip_pick(self, t: int, bed: Bed, held: np.ndarray, ws: np.ndarray) -> np.ndarray:
        """The column each cohort's dip money goes to, -1 for none (ruling R3's hook: the
        placebo overrides it to pick at random among `dip_candidates`). `held` is the book
        before the month's contribution, `ws` the active sleeves' targets."""
        cand = self.dip_candidates(t, bed, held, ws)
        dd = np.where(cand, self.drawdown(t, bed)[None, :], np.inf)
        pick = np.argmin(dd, axis=1)
        pick[~cand.any(axis=1)] = -1
        return pick

    # -- step 4: decide

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        return self.decide_flagged(t, bed, held, age, t0, memo, None, None)

    def decide_flagged(
        self,
        t: int,
        bed: Bed,
        held: np.ndarray,
        age: np.ndarray,
        t0: np.ndarray,
        memo: dict,
        flagged: np.ndarray | None,
        dest: int | None,
    ) -> Decision:
        cash = _cash(memo, len(age))
        w, ws = self.targets(t, bed, self.sleeve_weights(t, bed, t0, memo), flagged, dest)
        h, sold = _sell_flagged(held, flagged, dest)
        lump = np.where(age == 0, self.lump_share * cash, 0.0)
        h = h + lump[:, None] * w
        rest = cash - lump
        value = held.sum(axis=1) + cash
        if self.mode == "band_5pp":
            book = _by_deficit(h, rest, value, w)
            cur = _book_target(book, value, w)
            full = np.abs(cur - w).max(axis=1) >= self.band
            pick = np.full(len(age), -1)
        else:
            pick = np.where(rest > 0, self.dip_pick(t, bed, h, ws), -1)
            book = _by_deficit(h, rest, value, w)
            dip = pick >= 0
            book[dip] = h[dip]
            book[dip, pick[dip]] += rest[dip]
            full = np.zeros(len(age), dtype=bool)
        return _assemble(w, book, value, pick, full, sold | (age == 0))


def _sell_flagged(
    held: np.ndarray, flagged: np.ndarray | None, dest: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Holdings with the flagged dollars moved to column `dest`, and which cohorts sold."""
    if flagged is None or dest is None:
        return held, np.zeros(len(held), dtype=bool)
    moved = np.where(flagged, held, 0.0).sum(axis=1)
    h = np.where(flagged, 0.0, held)
    h[:, dest] += moved
    return h, moved > 0


def _assemble(
    w: np.ndarray,
    book: np.ndarray,
    value: np.ndarray,
    pick: np.ndarray,
    full: np.ndarray,
    explicit: np.ndarray,
) -> Decision:
    """One Decision for A17's cohorts. A full rebalance to `w` where the band broke; the
    computed book (`book / value`, a full rebalance that buys and sells exactly what the book
    says) at age 0 and on a sale month; otherwise the engine's deficit buy toward `w`, or
    toward the dip column alone."""
    tgt = w.copy()
    dip = pick >= 0
    tgt[dip] = np.eye(w.shape[1])[pick[dip]]
    exact = explicit & ~full
    tgt[exact] = _book_target(book[exact], value[exact], w[exact])
    return Decision(target=tgt, buy_only=~(full | exact))


# ---- A18: exit after a run-up -----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RunupExit(RuleBase):
    """A18 (Greenwood, Shleifer & You 2019) over an inner rule (A01, A03, A08, A17(ii)): an
    industry of the inner universe has run up at a month-end s when its 24-month return >=
    100%, its 24-month return minus the `market` column's >= 100%, and its 60-month return
    >= 100%. A cohort's flags (ruling R19) = industries that ran up at any month-end from its
    start t0 to t, rebuilt from rows <= t each month. A flagged industry's target weight
    goes to column `dest` ("M"; Task 11 passes "B"), it is never bought back and the cash
    never goes to it. An inner rule with `decide_flagged` (A17) handles the flags itself and
    sells flagged dollars into `dest`; any other inner rule must return a target, which is
    transformed.
    """

    name: str = "A18_on_A01"
    inner: Rule = field(default_factory=lambda: ShortMomentum("A01"))
    dest: str = "M"
    market: str = "M"
    raw_months: int = 24
    raw_min: float = 1.0
    excess_min: float = 1.0
    long_months: int = 60
    long_min: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "universe", self.inner.universe)

    @property
    def lookback(self) -> int:
        return self.inner.lookback

    @property
    def path_dependent(self) -> bool:
        return True

    def runup(self, lo: int, t: int, bed: Bed) -> np.ndarray:
        """(t - lo + 1) x N: which universe columns met all three conditions at rows lo..t."""
        lv = bed.panel.me_level
        rows = np.arange(lo, t + 1)

        def ret(months: int) -> np.ndarray:
            out = np.full((len(rows), lv.shape[1]), np.nan)
            ok = rows - months >= 0
            with np.errstate(invalid="ignore", divide="ignore"):
                out[ok] = lv[rows[ok]] / lv[rows[ok] - months] - 1.0
            return out

        raw = ret(self.raw_months)
        excess = raw - raw[:, [_col(bed, self.market)]]
        with np.errstate(invalid="ignore"):
            hit = (raw >= self.raw_min) & (excess >= self.excess_min)
            hit &= ret(self.long_months) >= self.long_min
        member = np.zeros(lv.shape[1], dtype=bool)
        member[bed.universes[self.universe]] = True
        return hit & member[None, :]

    def flags(self, t: int, bed: Bed, t0: np.ndarray) -> np.ndarray:
        """C x N: ran up at any month-end from each cohort's start to t."""
        t0 = np.asarray(t0, dtype=int)
        if (t0 > t).any():
            raise ValueError(f"{self.name}: a cohort starts after row {t}")
        lo = int(t0.min())
        since = np.logical_or.accumulate(self.runup(lo, t, bed)[::-1], axis=0)[::-1]
        return since[t0 - lo]

    def decide(
        self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> Decision:
        flagged = self.flags(t, bed, t0)
        dest = _col(bed, self.dest)
        hook = getattr(self.inner, "decide_flagged", None)
        if hook is not None:
            return hook(t, bed, held, age, t0, memo, flagged, dest)
        dec = self.inner.decide(t, bed, held, age, t0, memo)
        if dec.target is None or (
            dec.buy_only is not None and np.asarray(dec.buy_only, dtype=bool).any()
        ):
            raise ValueError(f"{self.name}: the inner rule must return a target, no buy_only")
        return Decision(target=_move_flagged(np.asarray(dec.target, dtype=float), flagged, dest))


# ---- the configurations ---------------------------------------------------------------------

NULL_RULE: Rule = HoldBenchmark()


def part1_configs() -> dict[str, Rule]:
    """The 20 part-1 configurations of spec section 6 / appendix ก, keyed by name."""
    rules: list[RuleBase] = [
        Momentum("A02"),
        Momentum("A02_v1", topup_only=True),
        Faber("A03"),
        Faber("A03_v1", frac=0.1),
        Faber("A03_v2", frac=0.2),
        DualMomentum("A05"),
        TrendOnBenchmark("A06"),
        TrendOnBenchmark("A06_v1", mode="excess"),
        IndustryTSMOM("A07"),
        IndustryTSMOM("A07_v1", universe="kf10"),
        VolManaged("A09"),
        VolScaledMomentum("A10"),
        LowVol("A11"),
        LowVol("A11_v1", cap_weight=True),
        EqualWeight("A12"),
        EqualWeight("A12_v1", upkeep="annual_band"),
        EqualWeight("A14_a", universe="kf10"),
        EqualWeight("A14_b", universe="kf10", upkeep="annual_band"),
        EqualWeight("A14_c", universe="kf10", upkeep="cash_only"),
        EqualWeight("A14_d", universe="kf10", upkeep="drift"),
    ]
    return {r.name: r for r in rules}


def part2_configs() -> dict[str, Rule]:
    """The 23 part-2 configurations of spec section 6 / appendix ก, keyed by name."""
    rules: list[RuleBase] = [
        ShortMomentum("A01"),
        ShortMomentum("A01_v1", start=7, skip=1),
        ShortMomentum("A01_v2", frac=0.30),
        FaberHedge("A04"),
        FaberHedge("A04_v1", hedge="sector"),
        HighProximity("A08"),
        HighProximity("A08_v1", frac=0.15),
        CoreSatellite("A13"),
        CoreSatellite("A13_v1", satellite=Momentum("A02")),
        CoreSatellite("A13_v2", core_weight=0.70),
        CoreSatellite("A13_v3", core_weight=0.60),
        Reversal("A15"),
        Reversal("A15_v1", lump_in="B"),
        Reversal("A15_v2", skip=0),
        ValueMomentum("A16"),
        ValueMomentum("A16_v1", value=Reversal("A15"), split_books=True),
        RepoSleeves("A17_i", mode="band_5pp"),
        RepoSleeves("A17_ii"),
        RepoSleeves("A17_iii", cap=0.15),
        RunupExit("A18_on_A01", inner=ShortMomentum("A01")),
        RunupExit("A18_on_A03", inner=Faber("A03")),
        RunupExit("A18_on_A08", inner=HighProximity("A08")),
        RunupExit("A18_on_A17_ii", inner=RepoSleeves("A17_ii")),
    ]
    return {r.name: r for r in rules}


def _registry() -> dict[str, Rule]:
    """Parts 1 and 2 in the spec table's order: by family, each family's variants as built."""
    merged = {**part1_configs(), **part2_configs()}
    return {k: merged[k] for k in sorted(merged, key=lambda k: k[:3])}


# The 43 configurations of spec section 6 (A00, `NULL_RULE`, is the reference, not one).
CONFIGS: dict[str, Rule] = _registry()
