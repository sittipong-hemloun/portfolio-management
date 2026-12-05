"""Rules for `make beat-qqq-test`, part 1 (spec appendix ก): A00, A02, A03, A05-A07,
A09-A12 and A14 with their variants, each a `beat_qqq_sim.Rule`.

Every rule reads `bed.panel` at rows <= t only (month-end t and before; daily rows up to
`me_day_pos[t]`), never `month_ret[t]`, `fill_level[t]` or `fills[t]`, which lie after the
month-end. A selection rule picks within `bed.universes[self.universe]` masked by
`panel.eligible(t, self.lookback, min_firms)` (`selectable`) and ranks through
`score(t, bed)` (ruling R3: higher = preferred, NaN = not selectable), so the placebo can
swap in random scores. Top-N counts are a share of the eligible count, `frac_count`.
Weights are full-length vectors: T-bills in the "RF" column, the benchmark in "B", the
market in "M". With nothing selectable a rule holds T-bills.

Path-independent rules return one target a month (the engine's fast path). Path-dependent
ones (ruling R15: A02_v1, A12_v1, A14_b/c/d) decide from each cohort's `held` and its cash
(`memo[CASH_KEY]`) and keep no state between calls. Parameters are the spec's locked values
as defaults; `part1_configs()` builds the 20 part-1 configurations, `NULL_RULE` is A00.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

from beat_qqq_data import VOL_WINDOW, YEAR_WINDOW, Bed  # noqa: E402
from beat_qqq_sim import CASH_KEY, Decision, Rule  # noqa: E402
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
    rule (`beat_qqq_sim._deficit_buy`, `growth_replay._contribute_cashflow`), without cost."""
    deficit = np.clip(value[:, None] * w[None, :] - base, 0.0, None)
    dsum = deficit.sum(axis=1, keepdims=True)
    share = np.divide(deficit, dsum, out=np.tile(w, (len(base), 1)), where=dsum > 0)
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
class Momentum(RuleBase):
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

    def selected(self, t: int, bed: Bed) -> np.ndarray:
        return top_frac(self.score(t, bed), self.selectable(t, bed), self.frac)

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
class Faber(RuleBase):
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

    def selected(self, t: int, bed: Bed) -> np.ndarray:
        return top_frac(self.score(t, bed), self.selectable(t, bed), self.frac)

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

    def weight(self, t: int, bed: Bed) -> float:
        p, b = bed.panel, _col(bed, "B")
        lv = p.me_level[: t + 1, b]
        f = lv[1:] / lv[:-1] - 1.0
        lag = p.rv_month[:t, b]
        ok = np.asarray(p.month_ok, dtype=bool)[1 : t + 1, b] & np.isfinite(f)
        ok &= np.isfinite(lag) & (lag > 0)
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
class LowVol(RuleBase):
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

    def selected(self, t: int, bed: Bed) -> np.ndarray:
        return top_frac(self.score(t, bed), self.selectable(t, bed), self.frac)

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


# ---- the part-1 configurations ------------------------------------------------------------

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
