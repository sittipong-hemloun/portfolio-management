"""Leverage sim: the memory basket, the core and leveraged legs, and the switch engine. Measurement.

The leverage test asks whether a rule that holds a daily-reset leveraged fund only part of
the time beats holding it always, or never. This module is the machinery under that
question, as pure functions with no I/O:

  memory_basket   equal-weight daily-rebalanced USD basket of memory makers (a level series)
  leg_returns     the core leg (fee out) and the leveraged leg built from it:
                  r_lev = L*r_core - (L-1)*DFF/P - fee_lev/P - extra/P, r_core = r - fee_core/P,
                  P the series' own rows per calendar year (`rows_per_year`; 252 by default)
  real_legs       the same two legs from real fund closes (no model)
  stress_k        how much wider the real core's daily swings are than the basket's
  observed_cost   what a real leveraged fund lost to its core beyond fee and financing
                  (printed for the reader, never used in a verdict)
  check_days      the days a rule is looked at: every day, or one per week
  run_rule        hold the leveraged leg at `size` while a boolean signal is on, else the core
  run_fixed       keep a fixed leveraged weight, rebalanced on check days
  metrics, cycles, anomalies   what to read off a run, a level series, a return series
                  (CAGR, the worst 12 months and switches a year on calendar time)

How the engine stays honest:
  - a check decides at that day's close and the trade fills `delay` bars later (default 1),
    at that close, so the move that triggered the decision is always suffered;
  - a switch pays `2 * cost_side * moved`, `moved` the fraction of the portfolio changed;
  - between checks the weights drift with the legs (no rebalance while on);
  - a signal that is `<NA>` ("cannot decide", from leverage_rules) counts as off;
  - a check on the last bar has no bar left to fill on, so it is dropped.

What it is not: no signal is computed here (that is leverage_rules), no verdict is given
(leverage_test), and nothing is optimised. Honest limits: the simulated daily-reset leg
keeps its own returns after a wipeout, a leg cannot fall below zero within a day, and a
fixed-weight run buys the leg again at its next check. No modelled pair comes near the -50%
day that would wipe out a 2x leg: the basket's best day is +22.1% (2008-10-30) and its worst
-14.3% (2008-11-20); H1's MU worst is -25.2% (1987-10-19); H2 / H3 are real fund data.
Slippage beyond `cost_side`, borrow limits and taxes are not modelled. The basket takes a holiday as an unchanged price,
never as a missing day, and drops nothing for being large.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DAYS_PER_YEAR = 365.25  # calendar days: CAGR and the 12-month window are on calendar time


def memory_basket(
    closes: dict[str, pd.Series], fx: pd.Series, krw: tuple[str, ...], start: str
) -> pd.Series:
    """Equal-weight daily-rebalanced basket in USD, as a level series that starts at 1.0.

    A member in `krw` is priced in USD by dividing its close by `fx` (KRW per USD).
    Prices (never returns) are forward-filled on the union of weekdays from `start`,
    so a holiday in one market is a zero return for that member, not a lost day.
    The level is 1.0 on the first date where every member and `fx` have a price.
    Raises ValueError on a non-positive price or FX rate on or after `start` (yfinance's
    adjusted 000660.KS closes are negative before 2002-12-27).
    """
    ends = [s.dropna().index.max() for s in closes.values() if len(s.dropna())]
    if not ends:
        return pd.Series(dtype=float)
    days = pd.bdate_range(pd.Timestamp(start), max(ends))

    def on_days(s: pd.Series) -> pd.Series:
        s = s.dropna()
        return (
            s[s.index >= days[0]]
            .reindex(days.union(s.index[s.index >= days[0]]))
            .ffill()
            .reindex(days)
        )

    fx_d = on_days(fx)
    local = {t: on_days(s) for t, s in closes.items()}
    for name, s in [("fx", fx_d), *local.items()]:
        bad = s[s <= 0]
        if len(bad):
            raise ValueError(
                f"memory_basket: {name} has a non-positive value on "
                f"{bad.index[0].date()} ({bad.iloc[0]}); start after it or clean the series"
            )
    usd = pd.DataFrame({t: s / fx_d if t in krw else s for t, s in local.items()})
    first = usd.dropna().index
    if len(first) == 0:
        return pd.Series(dtype=float)
    usd = usd.loc[first[0] :]
    r = usd.pct_change().mean(axis=1)
    r.iloc[0] = 0.0
    return (1 + r).cumprod().rename("basket")


def leg_returns(
    r: pd.Series,
    dff: pd.Series,
    leverage: float,
    fee_core: float,
    fee_lev: float,
    extra: float = 0.0,
    k: float = 1.0,
    periods_per_year: float = TRADING_DAYS,
) -> pd.DataFrame:
    """Daily `core` and `lev` returns (decimals) from the underlying's daily returns `r`.

    `dff` is the short rate in percent, NaN dropped then forward-filled onto `r`'s dates.
    Every annual quantity (both fees, DFF, `extra`) is charged per row as annual /
    `periods_per_year`: pass the series' own rows per calendar year (`rows_per_year`),
    about 261 for a weekday series, so a year of rows pays one year of cost.
    Stress `k` widens the daily swings around the whole-sample mean, before fees:
    r' = mean + k (r - mean); the leveraged leg is built from the stressed core.
    """
    rate = dff.dropna().reindex(r.index.union(dff.dropna().index)).ffill().reindex(r.index).bfill()
    rate = rate.fillna(0.0) / 100.0
    mean = float(r.mean())
    per = float(periods_per_year)
    core = mean + k * (r - mean) - fee_core / per
    lev = leverage * core - (leverage - 1) * rate / per - fee_lev / per - extra / per
    return pd.DataFrame({"core": core, "lev": lev})


def rows_per_year(index: pd.DatetimeIndex) -> float:
    """Rows per calendar year of a dated series: len / ((last - first).days / 365.25).

    About 261 for weekday rows (the basket), 252 for exchange trading days.
    """
    years = (index[-1] - index[0]).days / DAYS_PER_YEAR if len(index) > 1 else 0.0
    return len(index) / years if years > 0 else float(TRADING_DAYS)


def real_legs(core_close: pd.Series, lev_close: pd.Series) -> pd.DataFrame:
    """Daily pct changes of two real fund closes on the dates both have a close."""
    both = pd.concat({"core": core_close, "lev": lev_close}, axis=1).dropna()
    return both.pct_change().dropna()


def stress_k(r_dram: pd.Series, r_basket: pd.Series, min_days: int = 60) -> float | None:
    """std(real core daily) / std(basket daily) over common days, floored at 1; None if short."""
    both = pd.concat([r_dram, r_basket], axis=1).dropna()
    if len(both) < min_days:
        return None
    return max(1.0, float(both.iloc[:, 0].std() / both.iloc[:, 1].std()))


def observed_cost(
    ram: pd.Series, dram: pd.Series, dff: pd.Series, fee_lev: float, leverage: float = 2
) -> dict:
    """What a real leveraged fund (`ram`) lost to leverage x its core (`dram`), from closes.

    Weekly sums of log1p(ram r) - log1p(L dram r), mean x 52 = `total` (negative when the
    fund lags), SE = std / sqrt(n) x 52. `excess = -total - (fee_lev + mean DFF/100)`: the
    drag beyond the fee and financing. A reading for the report only, never a verdict input.
    """
    legs = real_legs(dram, ram).rename(columns={"core": "d", "lev": "l"})
    daily = np.log1p(legs["l"]) - np.log1p(leverage * legs["d"])
    weekly = daily.resample("W").sum()
    n = len(weekly)
    total = float(weekly.mean() * 52)
    se = float(weekly.std() / np.sqrt(n) * 52)
    rate = dff.dropna().reindex(dff.dropna().index.union(legs.index)).ffill().reindex(legs.index)
    financing = float(rate.mean() / 100) if rate.notna().any() else 0.0
    return {
        "total": total,
        "excess": -total - (fee_lev + financing),
        "se": se,
        "weeks": n,
        "start": legs.index[0],
        "end": legs.index[-1],
    }


def check_days(index: pd.DatetimeIndex, weekday: int | None) -> pd.DatetimeIndex:
    """Days a rule is looked at. None: every day. Else per calendar week the last trading
    day with dayofweek <= weekday (0 = Monday); a week with no such day is skipped."""
    if weekday is None:
        return index
    days = index[index.dayofweek <= weekday]
    s = pd.Series(days, index=days.to_period("W"))
    return pd.DatetimeIndex(s.groupby(level=0).max().to_numpy())


def _engine(
    core: np.ndarray,
    lev: np.ndarray,
    is_check: np.ndarray,
    target_on_check,
    cost_side: float,
    delay: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The one loop behind both runs. `target_on_check(i, state)` returns the target
    weight to schedule at check `i`, or None, plus the new state."""
    n = len(core)
    values, weights, traded = np.empty(n), np.empty(n), np.zeros(n, dtype=bool)
    pending = np.full(n + delay + 1, np.nan)
    w, v, state = 0.0, 1.0, False
    for i in range(n):
        gc = 1.0 + core[i]
        gl = max(1.0 + lev[i], 0.0)  # a leg cannot go below zero
        grow = (1.0 - w) * gc + w * gl
        w = w * gl / grow if grow > 0 else 0.0
        v *= grow
        tgt = pending[i]
        if tgt == tgt:  # not NaN: trade at this close
            moved = abs(tgt - w)
            v *= 1.0 - 2.0 * cost_side * moved
            traded[i] = moved > 0
            w = tgt
        if is_check[i] and i + delay < n:
            sched, state = target_on_check(i, state)
            if sched is not None:
                pending[i + delay] = sched
        values[i], weights[i] = v, w
    return values, weights, traded


def _frame(legs: pd.DataFrame, out: tuple[np.ndarray, np.ndarray, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame({"value": out[0], "w_lev": out[1], "traded": out[2]}, index=legs.index)


def run_rule(
    legs: pd.DataFrame,
    on: pd.Series,
    checks: pd.DatetimeIndex,
    size: float,
    cost_side: float = 0.0015,
    delay: int = 1,
) -> pd.DataFrame:
    """Hold the leveraged leg at `size` (rest in the core) while `on` is True, else all core.

    Decided at a check day's close, filled `delay` bars later; `<NA>` counts as off.
    Columns: value (1.0 before the first row's return), w_lev, traded.
    """
    sig = on.reindex(legs.index).fillna(False).astype(bool).to_numpy()
    is_check = legs.index.isin(checks)

    def decide(i: int, state: bool) -> tuple[float | None, bool]:
        if sig[i] and not state:
            return size, True
        if not sig[i] and state:
            return 0.0, False
        return None, state

    out = _engine(
        legs["core"].to_numpy(), legs["lev"].to_numpy(), is_check, decide, cost_side, delay
    )
    return _frame(legs, out)


def run_fixed(
    legs: pd.DataFrame,
    weight: float,
    checks: pd.DatetimeIndex,
    cost_side: float = 0.0015,
    delay: int = 1,
) -> pd.DataFrame:
    """Rebalance to a fixed leveraged `weight` on every check day (a one-day-delayed fill)."""
    is_check = legs.index.isin(checks)

    def decide(i: int, state: bool) -> tuple[float | None, bool]:
        return weight, state

    out = _engine(
        legs["core"].to_numpy(), legs["lev"].to_numpy(), is_check, decide, cost_side, delay
    )
    return _frame(legs, out)


def metrics(run: pd.DataFrame) -> dict[str, float]:
    """cagr, max_dd, worst_12m, time_on, switches_py, avg_w_lev of one run, on calendar time.

    years = (last date - first date).days / 365.25. Value starts at 1.0 before the first
    row, and that 1.0 is dated on the first row: the first row's return counts, its day
    of time does not (one bar in thousands). cagr = last value ** (1 / years) - 1, so a
    weekday series (about 261 rows a year) is not read as 261/252 years per year.
    max_dd from the running peak of value including the 1.0 start; worst_12m the worst
    value / the value 365 calendar days earlier (the last row on or before that day) - 1,
    over rows at least 365 days after the first (NaN when the run is shorter); time_on
    the share of rows with a leveraged weight above zero; switches_py traded days per
    calendar year.
    """
    v = run["value"].to_numpy(float)
    idx = pd.DatetimeIndex(run.index)
    years = (idx[-1] - idx[0]).days / DAYS_PER_YEAR if len(idx) > 1 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], v]))[1:]
    back = idx.searchsorted(idx - pd.Timedelta(days=365), side="right") - 1
    ok = back >= 0
    worst = float(np.min(v[ok] / v[back[ok]] - 1)) if ok.any() else float("nan")
    w = run["w_lev"].to_numpy(float)
    nan = float("nan")
    return {
        "cagr": float(v[-1] ** (1 / years) - 1) if years > 0 else nan,
        "max_dd": float(np.min(v / peak - 1)),
        "worst_12m": worst,
        "time_on": float(np.mean(w > 0)),
        "switches_py": float(run["traded"].sum() / years) if years > 0 else nan,
        "avg_w_lev": float(w.mean()),
    }


def cycles(level: pd.Series, drop: float = 0.40) -> list[tuple[pd.Timestamp, pd.Timestamp | None]]:
    """Peak-to-peak spans between all-time-high peaks that were each followed by a fall of
    `drop` or more.

    The first span starts at the first such peak (the series start is not a peak, so a rise
    from below it is no cycle); the last stays open (None). No qualifying peak gives [].
    A new high resets the peak; a fall is counted once per peak.
    """
    vals, idx = level.to_numpy(float), level.index
    peaks: list[pd.Timestamp] = []
    peak, peak_i, counted = vals[0], 0, False
    for i in range(1, len(vals)):
        if vals[i] > peak:
            peak, peak_i, counted = vals[i], i, False
        elif not counted and vals[i] <= peak * (1 - drop):
            peaks.append(idx[peak_i])
            counted = True
    return [(a, b) for a, b in zip(peaks, [*peaks[1:], None], strict=False)]


def anomalies(r: pd.Series, threshold: float = 0.25) -> pd.Series:
    """The days with |r| > threshold: shown to the reader, never dropped."""
    return r[r.abs() > threshold]
