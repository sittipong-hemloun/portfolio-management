"""Data for `make beat-qqq-test`: the data gate (spec section 1) and the beds (sections 1-4).

Part 1, the gate: integrity checks only, run on first load and before any result. It
never compares a strategy with a benchmark, so it is safe on the sealed pre-1985 Ken
French sample. `gate` raises `DataGateError` on an abort rule and returns the warning
lines to print. The fix for an abort is the reader or parser, never the thresholds.

Part 2, the beds: daily total-return series -> a `SignalPanel` of point-in-time
signals on the month-end grid, plus fill-to-fill outcomes, costs and the allowed cohort
starts of a stage (`build_design_bed`, `build_confirm_bed`). Time grid (ruling R6): row
t is the last trading day of calendar month t; its fill is the next trading day;
`month_ret[t]` runs fill t -> fill t+1. Signals at row t read daily data up to the
month-end only. Locked values come from `beat_qqq_test:` in config/run.yaml.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kfrench import KFData

BENCH_MONTH_ABORT = 0.01  # benchmark (Mkt/RF/BIG LoBM) monthly diff > 1.0pp
MONTH_HARD = 0.02  # industry outlier threshold (2.0pp)
HARD_SHARE_ABORT = 0.002  # abort when > 0.2% of industry-months exceed 2.0pp
MONTH_ABS_ABORT = 0.12  # abort when any industry-month exceeds 12.0pp
MONTH_SOFT = 0.0025  # a month counts as "off" above 0.25pp
SOFT_SHARE_ABORT = 0.02  # abort when more than 2% of industry-months are off
SECOND_SOURCE_ABORT = 0.005  # strict second-source monthly return gap, 0.5pp
QQQ_SECOND_SHARE_ABORT = 0.01  # QQQ vs FMP: abort if > 1% of months exceed 0.5pp
QQQ_SECOND_MAX_ABORT = 0.015  # QQQ vs FMP: abort if any single month exceeds 1.5pp
DAILY_MOVE_WARN = 0.40
RF_CHANGE = pd.Timestamp("2024-06-30")


class DataGateError(RuntimeError):
    """A data-integrity abort rule of the spec fired."""


def _month_end(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.to_period("M").to_timestamp("M")


def compound_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Daily returns (decimals) compounded per calendar month, indexed by month end.

    A month with any missing daily value is NaN, never a compound of the rest.
    """
    logs = np.log1p(daily)
    key = _month_end(pd.DatetimeIndex(daily.index))
    total = logs.groupby(key).sum(min_count=1)
    complete = logs.notna().groupby(key).all()
    return np.expm1(total.where(complete))


def _monthly_returns(level: pd.Series) -> pd.Series:
    """Month-end to month-end returns between consecutive COMPLETE calendar months only.

    The series' last month counts only if its last observation is on or after that month's
    last business day; a return never spans a missing month.
    """
    level = level.dropna()
    if level.empty:
        return pd.Series(dtype=float)
    last = level.groupby(_month_end(pd.DatetimeIndex(level.index))).last()
    last_day = pd.Timestamp(level.index[-1])
    final_month = last_day + pd.offsets.MonthEnd(0)
    if last_day < pd.offsets.BMonthEnd().rollback(final_month):
        last = last.drop(final_month)
    prev_ok = pd.Series(last.index, index=last.index).shift(1) == (
        last.index - pd.offsets.MonthEnd(1)
    )
    return last.pct_change()[prev_ok].dropna()


def _check_levels(kf: KFData, series: dict[str, pd.Series | None]) -> None:
    for name, s in series.items():
        if s is not None and bool((s.dropna() <= 0).any()):
            first = s[s <= 0].index[0]
            raise DataGateError(f"{name}: level <= 0 at {first}")
    for name in ("ind49_d", "ind49_m", "ind10_d", "ind10_m", "p6_d", "p6_m", "ff_d", "ff_m"):
        df: pd.DataFrame = getattr(kf, name)
        if bool((df.drop(columns=["RF"], errors="ignore") <= -1).any().any()):
            raise DataGateError(f"Ken French {name}: a return <= -100% (index level <= 0)")


def _benchmark_like(kf: KFData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily and monthly KF market (Mkt-RF + RF), RF and BIG LoBM, same column names."""
    mkt_d = (kf.ff_d["Mkt-RF"] + kf.ff_d["RF"]).rename("KF_MKT")
    mkt_m = (kf.ff_m["Mkt-RF"] + kf.ff_m["RF"]).rename("KF_MKT")
    rf_d = kf.ff_d["RF"].rename("KF_RF")
    rf_m = kf.ff_m["RF"].rename("KF_RF")
    d = pd.concat([mkt_d, rf_d, kf.p6_d["BIG LoBM"].rename("BIG_LoBM")], axis=1)
    m = pd.concat([mkt_m, rf_m, kf.p6_m["BIG LoBM"].rename("BIG_LoBM")], axis=1)
    return d, m


def _industry_diffs(kf: KFData, min_firms: int) -> pd.Series:
    """|compound(daily) - monthly| over eligible KF49 and KF10 industry-months."""
    parts: list[pd.Series] = []
    for tag, daily, monthly, firms in (
        ("ind49", kf.ind49_d, kf.ind49_m, kf.firms49_m),
        ("ind10", kf.ind10_d, kf.ind10_m, kf.firms10_m),
    ):
        comp = compound_monthly(daily)
        idx = comp.index.intersection(monthly.index).intersection(firms.index)
        cols = comp.columns.intersection(monthly.columns).intersection(firms.columns)
        diff = (comp.loc[idx, cols] - monthly.loc[idx, cols]).abs()
        diff = diff.where(firms.loc[idx, cols] >= min_firms)
        s = diff.stack()
        s.index = pd.MultiIndex.from_tuples([(tag, dt, col) for dt, col in s.index])
        parts.append(s)
    return pd.concat(parts).dropna() if parts else pd.Series(dtype=float)


def _check_daily_vs_monthly(kf: KFData, min_firms: int) -> list[str]:
    bench_d, bench_m = _benchmark_like(kf)
    comp_b = compound_monthly(bench_d)
    idx_b = comp_b.index.intersection(bench_m.index)
    b_diffs = (comp_b.loc[idx_b] - bench_m.loc[idx_b]).abs().stack().dropna()
    if b_diffs.empty:
        raise DataGateError("daily-vs-monthly: no comparable benchmark months")
    b_worst = float(b_diffs.max())
    if b_worst > BENCH_MONTH_ABORT:
        dt_b, col_b = b_diffs.idxmax()  # type: ignore[misc]
        raise DataGateError(
            f"daily-vs-monthly benchmark {col_b} differs by {b_worst * 100:.2f}pp "
            f"in {pd.Timestamp(dt_b).strftime('%Y-%m')} (> 1.0pp)"
        )

    ind_diffs = _industry_diffs(kf, min_firms)
    if ind_diffs.empty:
        raise DataGateError("daily-vs-monthly: no comparable industry months")
    worst = float(ind_diffs.max())
    soft_share = float((ind_diffs > MONTH_SOFT).mean())
    hard_share = float((ind_diffs > MONTH_HARD).mean())
    if worst > MONTH_ABS_ABORT:
        raise DataGateError(f"daily-vs-monthly: a month differs by {worst * 100:.2f}pp (> 12.0pp)")
    if soft_share > SOFT_SHARE_ABORT:
        raise DataGateError(
            f"daily-vs-monthly: {soft_share:.1%} of {len(ind_diffs)} industry-months "
            "differ > 0.25pp (> 2%)"
        )
    if hard_share > HARD_SHARE_ABORT:
        raise DataGateError(
            f"daily-vs-monthly: {hard_share:.2%} of {len(ind_diffs)} industry-months "
            "differ > 2.0pp (> 0.2%)"
        )
    q = ind_diffs.quantile([0.5, 0.9, 0.99])
    lines = [
        f"daily-vs-monthly diff distribution over {len(ind_diffs)} industry-months "
        f"(benchmarks max {b_worst * 1e4:.1f}bp <= 100bp): "
        f"median {q[0.5] * 1e4:.1f}bp, p90 {q[0.9] * 1e4:.1f}bp, p99 {q[0.99] * 1e4:.1f}bp, "
        f"max {worst * 1e4:.1f}bp, share > 25bp {soft_share:.2%}, share > 200bp {hard_share:.3%}"
    ]
    outliers = ind_diffs[ind_diffs > MONTH_HARD].sort_values(ascending=False)
    for key, val in outliers.items():
        tag, dt, col = key  # type: ignore[misc]
        lines.append(
            f"daily-vs-monthly > 2.0pp (CRSP delisting/VW method): "
            f"{tag} {col} {pd.Timestamp(dt).strftime('%Y-%m')} diff {float(val) * 100:.2f}pp"
        )
    return lines


def _two_month_gaps(a: pd.Series, b: pd.Series, common: pd.DatetimeIndex) -> pd.DataFrame:
    """Compounded 2-month return gap |(1+a1)(1+a2) - (1+b1)(1+b2)| for EVERY pair of
    consecutive common months (calendar months m-1 and m both common), one row per pair:
    columns `first`, `second` (month ends) and `gap2`."""
    cm = pd.DatetimeIndex(common).sort_values()
    rows: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    for prev, cur in zip(cm[:-1], cm[1:], strict=True):
        if prev != cur - pd.offsets.MonthEnd(1):
            continue
        a2 = (1.0 + float(a.loc[prev])) * (1.0 + float(a.loc[cur]))
        b2 = (1.0 + float(b.loc[prev])) * (1.0 + float(b.loc[cur]))
        rows.append((pd.Timestamp(prev), pd.Timestamp(cur), abs(a2 - b2)))
    return pd.DataFrame(rows, columns=["first", "second", "gap2"])


def _breach_netting(
    pairs: pd.DataFrame, breach_months: pd.DatetimeIndex
) -> list[tuple[pd.Timestamp, pd.Timestamp | None, float]]:
    """For each 1-month breach: (month, the adjacent month it nets with best, that 2-month
    gap); (month, None, inf) when it has no consecutive common neighbour."""
    out: list[tuple[pd.Timestamp, pd.Timestamp | None, float]] = []
    for m in breach_months:
        mine = pairs[(pairs["first"] == m) | (pairs["second"] == m)]
        if mine.empty:
            out.append((pd.Timestamp(m), None, float("inf")))
            continue
        best = mine.loc[mine["gap2"].idxmin()]
        other = best["second"] if best["first"] == m else best["first"]
        out.append((pd.Timestamp(m), pd.Timestamp(other), float(best["gap2"])))
    return out


def _check_two_month_rule(
    name: str, a: pd.Series, b: pd.Series, common: pd.DatetimeIndex
) -> list[str]:
    """Spec v2 section 1 QQQ-vs-FMP rule, read as ruling R26: abort if more than 1% of months
    differ > 0.5pp or any month > 1.5pp; compute the compounded 2-month gap for EVERY pair of
    consecutive common months; a 1-month breach (> 0.5pp) passes only if it nets to <= 0.5pp
    with an adjacent month (the spec's 1999-11/12 example); every pair of two non-breach
    months must be <= 0.5pp too (catches same-sign drift below 0.5pp a month). Reports the
    maximum over all pairs, over non-breach pairs (the binding rule) and each breach's netting.
    """
    gap = (a.loc[common] - b.loc[common]).abs()
    share = float((gap > SECOND_SOURCE_ABORT).mean())
    mx = float(gap.max())
    if mx > QQQ_SECOND_MAX_ABORT:
        when = pd.Timestamp(gap.idxmax()).strftime("%Y-%m")
        raise DataGateError(
            f"{name}: monthly return differs from second source by "
            f"{mx * 100:.2f}pp in {when} (> 1.5pp)"
        )
    if share > QQQ_SECOND_SHARE_ABORT:
        raise DataGateError(f"{name}: {share:.2%} of {len(common)} months differ > 0.5pp (> 1%)")
    pairs = _two_month_gaps(a, b, pd.DatetimeIndex(common))
    breach_months = pd.DatetimeIndex(gap[gap > SECOND_SOURCE_ABORT].index).sort_values()
    netting = _breach_netting(pairs, breach_months)
    for m, other, g2 in netting:
        if g2 > SECOND_SOURCE_ABORT:
            with_txt = f"with {other.strftime('%Y-%m')}" if other is not None else "(no neighbour)"
            raise DataGateError(
                f"{name}: 2-month cumulative return differs from second source by "
                f"{g2 * 100:.2f}pp around {m.strftime('%Y-%m')} {with_txt}: a > 0.5pp month "
                "that does not net to <= 0.5pp with an adjacent month"
            )
    is_b = pairs["first"].isin(breach_months) | pairs["second"].isin(breach_months)
    clean = pairs[~is_b]
    if not clean.empty and float(clean["gap2"].max()) > SECOND_SOURCE_ABORT:
        worst = clean.loc[clean["gap2"].idxmax()]
        raise DataGateError(
            f"{name}: 2-month cumulative return differs from second source by "
            f"{float(worst['gap2']) * 100:.2f}pp over {worst['first'].strftime('%Y-%m')}/"
            f"{worst['second'].strftime('%Y-%m')} (> 0.5pp; neither month over 0.5pp alone: "
            "same-sign drift)"
        )

    def _mx(df: pd.DataFrame) -> str:
        if df.empty:
            return "n/a"
        w = df.loc[df["gap2"].idxmax()]
        return (
            f"{float(w['gap2']) * 1e4:.1f}bp ({w['first'].strftime('%Y-%m')}/"
            f"{w['second'].strftime('%Y-%m')})"
        )

    lines = [
        f"{name} vs second source: {len(common)} common months, median "
        f"{gap.median() * 1e4:.2f}bp, max 1m {mx * 1e4:.1f}bp; {len(pairs)} consecutive "
        f"2-month pairs: max over non-breach pairs {_mx(clean)} (rule <= 50bp), "
        f"max over all pairs {_mx(pairs)}"
    ]
    for m, other, g2 in netting:  # every breach here netted (an unnettable one aborted above)
        other_txt = other.strftime("%Y-%m") if other is not None else "n/a"
        lines.append(
            f"{name} > 0.5pp single-month breach: {m.strftime('%Y-%m')} diff "
            f"{float(gap.loc[m]) * 100:.2f}pp, nets with {other_txt} to "
            f"{g2 * 1e4:.1f}bp over 2 months (<= 50bp)"
        )
    return lines


def _check_second_source(
    name: str,
    first: pd.Series,
    second: pd.Series,
    *,
    strict_until: str | None = None,
    allow_single_tick: bool = False,
) -> list[str]:
    a, b = _monthly_returns(first), _monthly_returns(second)
    common = a.index.intersection(b.index)
    if len(common) == 0:
        raise DataGateError(f"{name}: no common months with the second source")
    gap = (a.loc[common] - b.loc[common]).abs()
    lines: list[str] = []

    if strict_until is not None:
        cut = pd.Timestamp(strict_until)
        active = common[common <= cut]
        post = common[common > cut]
        if len(active) > 0:
            agap = gap.loc[active]
            if float(agap.max()) > SECOND_SOURCE_ABORT:
                when = pd.Timestamp(agap.idxmax()).strftime("%Y-%m")
                raise DataGateError(
                    f"{name}: pre-splice monthly return differs from second source by "
                    f"{agap.max() * 100:.2f}pp in {when} (> 0.5pp)"
                )
            lines.append(
                f"{name} vs second source (active <= {strict_until}): {len(active)} common months, "
                f"max gap {agap.max() * 1e4:.1f}bp"
            )
        if len(post) > 0:
            pgap = gap.loc[post]
            n_post = int((pgap > SECOND_SOURCE_ABORT).sum())
            if n_post > 0:
                lines.append(
                    f"{name} vs second source (post-splice > {strict_until}, unused in proxy): "
                    f"{n_post}/{len(post)} months > 0.5pp (max {pgap.max() * 100:.2f}pp)"
                )
        return lines

    if allow_single_tick:
        return _check_two_month_rule(name, a, b, common)

    if float(gap.max()) > SECOND_SOURCE_ABORT:
        when = pd.Timestamp(gap.idxmax()).strftime("%Y-%m")
        raise DataGateError(
            f"{name}: monthly return differs from second source by "
            f"{gap.max() * 100:.2f}pp in {when} (> 0.5pp)"
        )
    return [
        f"{name} vs second source: {len(common)} common months, max gap {gap.max() * 1e4:.1f}bp"
    ]


def _big_daily_moves(named: dict[str, pd.DataFrame | pd.Series]) -> list[str]:
    out: list[str] = []
    for name, obj in named.items():
        df = obj.to_frame("value") if isinstance(obj, pd.Series) else obj
        hits = df.abs().stack()
        for key, value in hits[hits > DAILY_MOVE_WARN].items():
            day, col = key  # type: ignore[misc]
            out.append(
                f"daily |r| > 40% in {name} {col} on {pd.Timestamp(day).date()} "
                f"({float(value):.0%}): check"
            )
    return out


def gate(
    kf: KFData,
    *,
    ndx: pd.Series,
    ndx_second: pd.Series,
    qqq: pd.Series,
    qqq_second: pd.Series | None,
    min_firms: int = 10,
    ndx_splice: str | None = None,
) -> list[str]:
    """Run every abort rule of spec v2 section 1; return the warning lines.

    `ndx` / `qqq` are price levels (`^NDX` price, QQQ adjusted close); `ndx_second` is
    FRED NASDAQ100 (price), `qqq_second` FMP dividend-adjusted QQQ or None without a key.
    When `ndx_splice` is given, `^NDX` vs FRED is strictly gated on `<= ndx_splice` (the
    active pre-splice span) and post-splice FRED divergences are reported as warnings.
    """
    _check_levels(kf, {"ndx": ndx, "ndx_second": ndx_second, "qqq": qqq, "qqq_second": qqq_second})
    warnings = _check_daily_vs_monthly(kf, min_firms)
    warnings += _check_second_source("^NDX", ndx, ndx_second, strict_until=ndx_splice)
    if qqq_second is None:
        warnings.append("QQQ second source skipped: no FMP key (not an abort)")
    else:
        warnings += _check_second_source("QQQ adjusted", qqq, qqq_second, allow_single_tick=True)
    if len(kf.ff_m) and kf.ff_m.index.max() >= RF_CHANGE:
        warnings.append("FRED/KF RF source changes at 2024-06: read RF across it with care")
    warnings += _big_daily_moves(
        {
            "ind49_d": kf.ind49_d,
            "ind10_d": kf.ind10_d,
            "p6_d": kf.p6_d,
            "ff_d": kf.ff_d[["Mkt-RF", "SMB", "HML"]],
            "ndx": ndx.dropna().pct_change().dropna(),
            "qqq": qqq.dropna().pct_change().dropna(),
        }
    )
    return warnings


# ---- part 2: beds and point-in-time signals ----------------------------------

# Spec section 1: "252 days" means 365 calendar days and "126 days" 182 (the daily files
# have Saturday sessions through 1952), so these windows count calendar days, not rows.
HI_WINDOW = "365D"
VOL_WINDOW = "182D"
# Annual rates are spread, and vols annualized, over the trading rows of the 365 calendar
# days to each day (ruling R10: point in time, so a year's later closures are not read).
YEAR_WINDOW = "365D"
UNIVERSES = ("kf49", "kf10")
ETF_UNIVERSES = ("u1", "u2")  # filled by the ETF stage's bed; empty in the KF beds


def _rows_in_year(dates: pd.DatetimeIndex, calendar: pd.DatetimeIndex) -> np.ndarray:
    """Rows of `calendar` in the `YEAR_WINDOW` (365 calendar days) up to and including each
    date: Saturday sessions count, days after the date never do."""
    cal = pd.DatetimeIndex(calendar).sort_values().as_unit("ns")
    d = pd.DatetimeIndex(dates).as_unit("ns")
    hi = cal.searchsorted(d, side="right")
    lo = cal.searchsorted(d - pd.Timedelta(YEAR_WINDOW), side="right")
    return (hi - lo).astype(float)


def _accrual_rows(dates: pd.DatetimeIndex, calendar: pd.DatetimeIndex) -> np.ndarray:
    """Divisor for a per-day share of an annual rate: `_rows_in_year` on `calendar`. Dates
    inside the calendar's first 365 days (whose window the calendar cuts) take the count of
    its first full window; no cohort or signal reads those days. A date with no calendar row
    in its window gives NaN."""
    cal = pd.DatetimeIndex(calendar).sort_values().as_unit("ns")
    d = pd.DatetimeIndex(dates).as_unit("ns")
    full_from = cal[0] + pd.Timedelta(YEAR_WINDOW)
    if cal[-1] < full_from:
        raise ValueError(f"calendar {cal[0].date()}..{cal[-1].date()} spans under 365 days")
    first_full = cal[cal.searchsorted(full_from, side="left")]
    n = _rows_in_year(d, cal)
    n[np.asarray(d < full_from)] = _rows_in_year(pd.DatetimeIndex([first_full]), cal)[0]
    n[n == 0] = np.nan
    return n


def levels(daily_ret: pd.DataFrame) -> pd.DataFrame:
    """Total-return level per column: NaN before the first valid return, 1 + r on its day.

    A missing day after that holds the level flat (a gap inside the data, or every day
    after the last valid value; `dead_mask` marks the latter).
    """
    r = daily_ret.astype(float)
    lv = (1.0 + r.fillna(0.0)).cumprod()
    return lv.where(r.notna().cummax())


def dead_mask(daily_ret: pd.DataFrame) -> pd.DataFrame:
    """True on every day after a column's last valid return (False if it never had one)."""
    valid = daily_ret.notna()
    through_last = valid.iloc[::-1].cummax().iloc[::-1]
    return ~through_last & valid.cummax()


def fill_dates(days: pd.DatetimeIndex) -> pd.Series:
    """Month-end (last trading day of each calendar month in `days`) -> the next trading day.

    The calendar's last month-end maps to NaT: no trading day follows it.
    """
    days = pd.DatetimeIndex(days).sort_values().unique()
    per = days.to_period("M")
    pos = np.flatnonzero(np.r_[per[1:] != per[:-1], True])
    nxt = pd.DatetimeIndex([days[i + 1] if i + 1 < len(days) else pd.NaT for i in pos])
    return pd.Series(nxt, index=days[pos], name="fill")


def cost_per_side(dates: pd.DatetimeIndex, cfg: dict, mult: float = 1.0) -> np.ndarray:
    """Per-side trading cost on each date from `cfg["cost_per_side"]` ([from, to, cost],
    both ends inclusive, None = open), times `mult`. NaT gives NaN; a date in no range raises.
    """
    d = pd.DatetimeIndex(dates).normalize()
    out = np.full(len(d), np.nan)
    known = np.asarray(d.notna())
    for lo, hi, cost in cfg["cost_per_side"]:
        hit = known.copy()
        if lo is not None:
            hit &= np.asarray(d >= pd.Timestamp(lo))
        if hi is not None:
            hit &= np.asarray(d <= pd.Timestamp(hi))
        out[hit] = float(cost) * mult
    missing = known & np.isnan(out)
    if missing.any():
        raise ValueError(f"no cost_per_side range covers {d[missing][0].date()}")
    return out


def net_of_er(daily_ret: pd.DataFrame, er: float) -> pd.DataFrame:
    """Subtract an annual fee `er` as `er / n` a day, n = trading rows of the frame's own
    index in the 365 calendar days to that day (`_accrual_rows`; not a column's valid days).
    NaN stays NaN."""
    idx = pd.DatetimeIndex(daily_ret.index)
    n = _accrual_rows(idx, idx)
    return daily_ret.sub(er / n, axis=0)


def qqq_proxy(
    ndx: pd.Series,
    qqq: pd.Series,
    *,
    y: float,
    er: float,
    splice: str,
    calendar: pd.DatetimeIndex | None = None,
) -> pd.Series:
    """Daily total-return level of the QQQ proxy (spec section 3), 1.0 on ^NDX's first day.

    Built by chaining daily returns, never by joining levels, so it cannot jump:
    - before `splice`: ^NDX price return + (y - er) / n, n = trading rows of `calendar`
      (default: ^NDX's own index) in the 365 calendar days to that day (`_accrual_rows`)
    - from `splice` on: QQQ's adjusted return. If QQQ has no close before the splice day
      (real QQQ starts on it), the step into the splice day is ^NDX's + (y - er) / n.
    """
    ndx, qqq = ndx.dropna().astype(float), qqq.dropna().astype(float)
    s = pd.Timestamp(splice)
    cal = pd.DatetimeIndex(ndx.index if calendar is None else calendar)
    n = _accrual_rows(pd.DatetimeIndex(ndx.index), cal)
    ndx_ret = ndx / ndx.shift(1) - 1 + (y - er) / n
    pre = ndx_ret[ndx.index < s]
    post = (qqq / qqq.shift(1) - 1)[qqq.index >= s].copy()
    if pre.empty or post.empty:
        raise ValueError(f"qqq_proxy: need ^NDX before and QQQ from the splice {splice}")
    if np.isnan(post.iloc[0]):
        post.iloc[0] = ndx_ret.get(post.index[0], np.nan)
    ret = pd.concat([pre, post])
    if ret.iloc[1:].isna().any():
        bad = ret.iloc[1:][ret.iloc[1:].isna()].index[0]
        raise ValueError(f"qqq_proxy: no return on {pd.Timestamp(bad).date()}")
    return (1.0 + ret.fillna(0.0)).cumprod().rename("qqq_proxy")


@dataclass(frozen=True, eq=False)
class SignalPanel:
    """Point-in-time signals and fill-to-fill outcomes, T month-end rows x N assets.

    - `fill_level`: level at fill t (the trading day after month-end t)
    - `month_ret`: fill t -> fill t+1. Finite in the window an asset dies in (it runs to
      the flat-held last valid level); NaN once no valid return follows fill t, and
      where fill t+1 does not exist (the last two rows: the last fill is NaT)
    - `me_level`: level at month-end t; `hi365`: max daily level over the 365 calendar
      days to t; `rv_month`: variance of the daily returns inside calendar month t;
      `vol182`: SD of daily returns over the 182 calendar days to t, annualized with the
      trading rows of the 365 calendar days to t
    - `firms`: firm count of month t (by calendar month), inf for non-industry assets
    - `alive`: has a level and reports a return on the month-end day
    - `month_ok`: month t is complete (level at t-1, no missing day in the month, alive)
    - `fills`: the fill date of each row (NaT on the last)
    - `daily_ret` (D x N), `days` (D) and `me_day_pos` (T): the daily returns as given, their
      dates, and the daily row of each month-end (ruling R8: a rule forms a sleeve's daily
      series over a calendar-day window, `window_rows`). A rule at row t reads daily rows
      <= `me_day_pos[t]` only
    - `size`: total market cap of month t (by calendar month) where the data has one (KF49:
      Average Firm Size x Number of Firms, ruling R13), NaN elsewhere

    A hand-made panel may leave the last four None; `build_signal_panel` fills them.
    """

    assets: tuple[str, ...]
    month_ends: pd.DatetimeIndex
    fill_level: np.ndarray
    month_ret: np.ndarray
    me_level: np.ndarray
    hi365: np.ndarray
    rv_month: np.ndarray
    vol182: np.ndarray
    firms: np.ndarray
    alive: np.ndarray
    month_ok: np.ndarray | None = None
    fills: pd.DatetimeIndex | None = None
    daily_ret: np.ndarray | None = None
    days: pd.DatetimeIndex | None = None
    me_day_pos: np.ndarray | None = None
    size: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.month_ok is None:  # a hand-made panel: complete where t-1 and t have levels
            fin = np.isfinite(self.me_level)
            ok = np.zeros_like(fin)
            ok[1:] = fin[1:] & fin[:-1]
            object.__setattr__(self, "month_ok", ok & self.alive)

    def _nan(self) -> np.ndarray:
        return np.full(len(self.assets), np.nan)

    def trailing(self, t: int, a: int, b: int) -> np.ndarray:
        """Return from month-end t-a to month-end t-b (NaN when t-a < 0)."""
        if t - a < 0 or t - b < 0 or t >= len(self.month_ends):
            return self._nan()
        return self.me_level[t - b] / self.me_level[t - a] - 1.0

    def sma(self, t: int, n: int) -> np.ndarray:
        """Mean of `me_level` over rows t-n+1..t (NaN if any is missing or t-n+1 < 0)."""
        if t - n + 1 < 0 or t >= len(self.month_ends):
            return self._nan()
        return self.me_level[t - n + 1 : t + 1].mean(axis=0)

    def window_rows(self, t: int, span: str) -> slice:
        """Daily rows dated in (month-end t - `span`, month-end t], e.g. `VOL_WINDOW`: the
        calendar-day window `rolling(span)` uses at month-end t."""
        if self.days is None or self.me_day_pos is None:
            raise ValueError("panel has no daily calendar (build it with build_signal_panel)")
        end = int(self.me_day_pos[t]) + 1
        lo = int(self.days.searchsorted(self.month_ends[t] - pd.Timedelta(span), side="right"))
        return slice(lo, end)

    def eligible(self, t: int, lookback: int, min_firms: int) -> np.ndarray:
        """Months t-lookback+1..t complete (so `me_level[t-lookback]` exists), at least
        `min_firms` firms at t, and alive at t. False everywhere when t-lookback < 0."""
        ok = np.asarray(self.month_ok, dtype=bool)
        base = (self.firms[t] >= min_firms) & self.alive[t]
        if lookback <= 0:
            return base
        if t - lookback < 0:
            return np.zeros(len(self.assets), dtype=bool)
        return base & ok[t - lookback + 1 : t + 1].all(axis=0)


def _month_end_positions(days: pd.DatetimeIndex, month_ends: pd.DatetimeIndex) -> np.ndarray:
    pos = days.get_indexer(month_ends)
    if (pos < 0).any():
        raise ValueError(f"month-end {month_ends[pos < 0][0].date()} is not a day of the data")
    return pos


def _rolling_signals(
    r: pd.DataFrame, lv: pd.DataFrame, me: pd.DatetimeIndex, pos: np.ndarray
) -> dict[str, np.ndarray]:
    """hi365, vol182 and rv_month sampled at the month-end rows (calendar-day windows)."""
    days = pd.DatetimeIndex(r.index)
    hi365 = lv.rolling(HI_WINDOW).max().to_numpy()[pos]
    ann = np.sqrt(_rows_in_year(me, days))[:, None]
    vol182 = r.rolling(VOL_WINDOW).std().to_numpy()[pos] * ann
    rv = r.groupby(days.to_period("M")).var().reindex(me.to_period("M")).to_numpy()
    return {"hi365": hi365, "vol182": vol182, "rv_month": rv}


def _by_period(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame indexed by calendar month (YYYY-MM), whatever day its rows carry."""
    f = frame.copy()
    if not isinstance(f.index, pd.PeriodIndex):
        f.index = pd.DatetimeIndex(f.index).to_period("M")
    return f


def _monthly_on_rows(
    monthly: pd.DataFrame | None, cols: list[str], me: pd.DatetimeIndex, missing: float
) -> np.ndarray:
    """A monthly table (by calendar month) on the month-end rows; `missing` for columns it
    does not name (inf for firm counts: not an industry; NaN for sizes)."""
    out = np.full((len(me), len(cols)), missing)
    if monthly is None:
        return out
    f = _by_period(monthly).reindex(me.to_period("M"))
    for j, c in enumerate(cols):
        if c in f.columns:
            out[:, j] = f[c].to_numpy(dtype=float)
    return out


def _fill_outcomes(
    r: pd.DataFrame, lv: pd.DataFrame, pos: np.ndarray
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Fill dates, levels at the fills and fill-to-fill returns (NaN once no valid return
    follows fill t: the asset has stopped reporting)."""
    days = pd.DatetimeIndex(r.index)
    fpos = pos + 1
    has = fpos < len(days)
    fills = pd.DatetimeIndex([days[i] if ok else pd.NaT for i, ok in zip(fpos, has, strict=True)])
    vals = lv.to_numpy()
    fill_level = np.full((len(pos), lv.shape[1]), np.nan)
    fill_level[has] = vals[fpos[has]]
    cum_valid = r.notna().to_numpy().cumsum(axis=0)
    month_ret = np.full_like(fill_level, np.nan)
    both = has[:-1] & has[1:]
    a, b = fpos[:-1][both], fpos[1:][both]
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = fill_level[1:][both] / fill_level[:-1][both] - 1.0
    ret[(cum_valid[b] - cum_valid[a]) == 0] = np.nan
    month_ret[:-1][both] = ret
    return fills, fill_level, month_ret


def _alive_and_complete(
    r: pd.DataFrame, me_level: np.ndarray, pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    valid = r.notna().to_numpy()
    alive = np.isfinite(me_level) & valid[pos]
    gap = (~valid & r.notna().cummax().to_numpy()).cumsum(axis=0)[pos]
    ok = np.zeros_like(alive)
    ok[1:] = alive[1:] & np.isfinite(me_level[:-1]) & (gap[1:] == gap[:-1])
    return alive, ok


def build_signal_panel(
    daily_ret: pd.DataFrame,
    firms_m: pd.DataFrame | None,
    month_ends: pd.DatetimeIndex,
    size_m: pd.DataFrame | None = None,
) -> SignalPanel:
    """`SignalPanel` from daily returns (decimals) on one calendar. `month_ends` must be days
    of that calendar (normally `fill_dates(days).index`); `firms_m` (monthly, by calendar
    month) covers the industry columns it names, every other column gets inf; `size_m`
    (total market cap, monthly) likewise, every other column NaN."""
    r = daily_ret.astype(float)
    days = pd.DatetimeIndex(r.index)
    cols = [str(c) for c in r.columns]
    me = pd.DatetimeIndex(month_ends)
    pos = _month_end_positions(days, me)
    lv = levels(r)
    me_level = lv.to_numpy()[pos]
    fills, fill_level, month_ret = _fill_outcomes(r, lv, pos)
    alive, ok = _alive_and_complete(r, me_level, pos)
    return SignalPanel(
        assets=tuple(cols),
        month_ends=me,
        fill_level=fill_level,
        month_ret=month_ret,
        me_level=me_level,
        firms=_monthly_on_rows(firms_m, cols, me, np.inf),
        alive=alive,
        month_ok=ok,
        fills=fills,
        daily_ret=r.to_numpy(),
        days=days,
        me_day_pos=pos,
        size=_monthly_on_rows(size_m, cols, me, np.nan),
        **_rolling_signals(r, lv, me, pos),
    )


@dataclass(frozen=True, eq=False)
class Bed:
    """One stage's panel with its universes, benchmark columns, costs and cohort starts.

    `costs[t]` is the per-side cost of a trade at fill t. `last_outcome` is the last row
    whose `month_ret` belongs to the stage's outcome period. A cohort starting at row s
    (first fill = fill s, label = that fill's month) needs `month_ret[s .. s + H - 1]`,
    H = max(horizons) = 84, so every start satisfies s + H - 1 <= last_outcome.
    """

    panel: SignalPanel
    universes: dict[str, np.ndarray]
    col: dict[str, int]
    benchmarks: tuple[str, ...]
    costs: np.ndarray
    starts: np.ndarray
    last_outcome: int


def _last_outcome(fills: pd.DatetimeIndex, end: str, *, end_is_last_fill: bool) -> int:
    """Last row t with fills t and t+1 and its outcome inside the stage (ruling R6).

    `end_is_last_fill` (design): the month of fill t+1 <= `end`. Otherwise (confirm):
    `end` is the month of the last monthly return, i.e. the month of fill t <= `end`.
    """
    cur, nxt = fills[:-1], fills[1:]
    ok = np.asarray(cur.notna() & nxt.notna())
    month = (nxt if end_is_last_fill else cur).to_period("M")
    ok &= np.asarray(month <= pd.Period(end, "M"))
    rows = np.flatnonzero(ok)
    if not len(rows):
        raise ValueError(f"no outcome month on or before {end}")
    return int(rows[-1])


def _starts(fills: pd.DatetimeIndex, stage: dict, last_outcome: int, horizon: int) -> np.ndarray:
    """Rows s whose first-fill month is within [first_start, last_start] and whose
    `horizon` monthly returns end on or before `last_outcome`."""
    label = fills.to_period("M")
    s = np.arange(len(fills))
    ok = np.asarray(fills.notna()) & np.asarray(label >= pd.Period(stage["first_start"], "M"))
    fits = s + horizon - 1 <= last_outcome
    if stage.get("last_start") is not None:
        last = pd.Period(stage["last_start"], "M")
        ok &= np.asarray(label <= last)
        if not (ok & fits & np.asarray(label == last)).any():
            raise ValueError(
                f"last_start {last}: no first fill that month with {horizon} monthly returns "
                f"by row {last_outcome}"
            )
    return np.flatnonzero(ok & fits)


def _outcomes_from(panel: SignalPanel, name: str, start: pd.Timestamp) -> SignalPanel:
    """Blank `fill_level` and `month_ret` of `name` for fills before `start`; its signal
    fields keep their earlier history."""
    j = panel.assets.index(name)
    if panel.fills is None:
        raise ValueError("panel has no fill dates")
    fl, mr = panel.fill_level.copy(), panel.month_ret.copy()
    fl[np.asarray(panel.fills < start), j] = np.nan
    gone = np.isnan(fl[:, j])
    mr[gone, j] = np.nan
    mr[:-1][gone[1:], j] = np.nan
    return dataclasses.replace(panel, fill_level=fl, month_ret=mr)


def _industries(kf: KFData, er_sleeve: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """KF49 and KF10 daily returns net of the sleeve fee, as "kf49:<Ind>" / "kf10:<Ind>", their
    firm counts, and KF49's total size (Average Firm Size x Number of Firms by calendar month,
    ruling R13; KF10 has no size table)."""
    daily = pd.concat([kf.ind49_d.add_prefix("kf49:"), kf.ind10_d.add_prefix("kf10:")], axis=1)
    firms = pd.concat([kf.firms49_m.add_prefix("kf49:"), kf.firms10_m.add_prefix("kf10:")], axis=1)
    size = _by_period(kf.size49_m) * _by_period(kf.firms49_m)
    return net_of_er(daily, er_sleeve), firms, size.add_prefix("kf49:")


def _kf_market(kf: KFData) -> pd.Series:
    return kf.ff_d["Mkt-RF"] + kf.ff_d["RF"]


def _align_level(level: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """A price level on the KF calendar: forward-filled only inside its own first..last
    span, never backfilled. Index units are matched first (KF is datetime64[us])."""
    lv = level.dropna().astype(float)
    idx = pd.DatetimeIndex(lv.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    lv.index = idx.as_unit("ns")
    d = pd.DatetimeIndex(days).as_unit("ns")
    u = d.union(lv.index)
    out = lv.reindex(u).ffill()
    out = out.where((u >= lv.index[0]) & (u <= lv.index[-1]))
    return pd.Series(out.reindex(d).to_numpy(), index=days, name=level.name)


def _design_b(
    closes: Mapping[str, pd.Series], days: pd.DatetimeIndex, cfg: dict
) -> tuple[pd.Series, pd.Timestamp]:
    """B's daily returns on the KF calendar and the first day of its outcome history.

    Up to and including ^NDX's first day the returns are ^IXIC's (signal history only);
    after it they are the QQQ proxy's. Returns are taken from aligned levels.
    """
    proxy = qqq_proxy(
        closes["^NDX"],
        closes["QQQ"],
        y=float(cfg["ndx_yield"]),
        er=float(cfg["qqq_er"]),
        splice=str(cfg["qqq_splice"]),
        calendar=days,
    )
    start = pd.Timestamp(proxy.index[0])
    px = _align_level(proxy, days)
    ix = _align_level(closes["^IXIC"], days)
    b = (ix / ix.shift(1) - 1).where(days <= start, px / px.shift(1) - 1)
    return b.rename("B"), start


def _bed(
    daily: pd.DataFrame,
    firms: pd.DataFrame,
    size: pd.DataFrame,
    cfg: dict,
    *,
    stage: dict,
    end_is_last_fill: bool,
    benchmarks: tuple[str, ...],
    alias: Mapping[str, str],
    outcome_start: Mapping[str, pd.Timestamp],
) -> Bed:
    panel = build_signal_panel(daily, firms, pd.DatetimeIndex(fill_dates(daily.index).index), size)
    for name, start in outcome_start.items():
        panel = _outcomes_from(panel, name, start)
    if panel.fills is None:
        raise ValueError("panel has no fill dates")
    names = list(panel.assets)
    col = {n: names.index(n) for n in ("B", "B1", "M", "RF") if n in names}
    col.update({a: col[b] for a, b in alias.items()})
    universes = {
        u: np.array([j for j, n in enumerate(names) if n.startswith(f"{u}:")], dtype=int)
        for u in UNIVERSES
    }
    universes.update({u: np.array([], dtype=int) for u in ETF_UNIVERSES})
    last = _last_outcome(panel.fills, str(stage["outcome_end"]), end_is_last_fill=end_is_last_fill)
    return Bed(
        panel=panel,
        universes=universes,
        col=col,
        benchmarks=benchmarks,
        costs=cost_per_side(panel.fills, cfg),
        starts=_starts(panel.fills, stage, last, max(int(h) for h in cfg["horizons"])),
        last_outcome=last,
    )


def build_design_bed(kf: KFData, closes: Mapping[str, pd.Series], cfg: dict) -> Bed:
    """Design stage (spec sections 2-3): KF49 and KF10 net of `er_sleeve`; B = QQQ proxy
    (no further fee: the proxy subtracts `qqq_er` before the splice, QQQ's price after);
    M = KF VW market net of `er_bench`; RF = KF T-bill. `closes` holds ^NDX, QQQ
    (adjusted) and ^IXIC price series."""
    days = pd.DatetimeIndex(kf.ff_d.index)
    inds, firms, size = _industries(kf, float(cfg["er_sleeve"]))
    b, b_start = _design_b(closes, days, cfg)
    m = net_of_er(_kf_market(kf).to_frame("M"), float(cfg["er_bench"]))
    daily = pd.concat([inds, b, m, kf.ff_d["RF"].rename("RF")], axis=1)
    return _bed(
        daily,
        firms,
        size,
        cfg,
        stage=cfg["design"],
        end_is_last_fill=True,
        benchmarks=("B",),
        alias={},
        outcome_start={"B": b_start},
    )


def build_confirm_bed(kf: KFData, cfg: dict) -> Bed:
    """Confirmation stage (sealed 1932-1984 outcomes): KF49 and KF10 net of `er_sleeve`;
    B = KF `BIG LoBM` net of `er_bench` (the asset rules hold and benchmark B2); B1 = KF
    VW market net of `er_bench`, also used as M; RF = KF T-bill."""
    bench = pd.concat([kf.p6_d["BIG LoBM"].rename("B"), _kf_market(kf).rename("B1")], axis=1)
    inds, firms, size = _industries(kf, float(cfg["er_sleeve"]))
    daily = pd.concat(
        [inds, net_of_er(bench, float(cfg["er_bench"])), kf.ff_d["RF"].rename("RF")], axis=1
    )
    return _bed(
        daily,
        firms,
        size,
        cfg,
        stage=cfg["confirm"],
        end_is_last_fill=False,
        benchmarks=("B1", "B"),
        alias={"M": "B1"},
        outcome_start={},
    )


# ---- part 3: ETF stage (Part B) bed, MEM proxies/drag & U2 tracking table -------------


def _strip_tz_series(s: pd.Series) -> pd.Series:
    out = s.dropna().astype(float).sort_index()
    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    res = pd.Series(out.to_numpy(dtype=float), index=idx, name=s.name)
    return res[~res.index.duplicated(keep="last")]


def apply_mem_drag(daily_ret: pd.Series, drag_annual: float, swap_spread: float = 0.0) -> pd.Series:
    """Apply annual MEM drag (<= 0) and swap spread (>= 0) per day via `_accrual_rows`.

    NaNs stay NaN. Raises ValueError if `drag_annual > 0` or `swap_spread < 0` or non-finite.
    """
    drag, swap = float(drag_annual), float(swap_spread)
    if not math.isfinite(drag) or drag > 0.0:
        raise ValueError(f"drag_annual must be finite and <= 0, got {drag_annual!r}")
    if not math.isfinite(swap) or swap < 0.0:
        raise ValueError(f"swap_spread must be finite and >= 0, got {swap_spread!r}")
    r = daily_ret.astype(float)
    idx = pd.DatetimeIndex(r.index)
    n = _accrual_rows(idx, idx)
    return pd.Series(r.to_numpy() + (drag - swap) / n, index=r.index, name=r.name)


def _weighted_memory_basket(
    closes: Mapping[str, pd.Series],
    fx: pd.Series,
    krw: tuple[str, ...],
    start: str,
    weights: Mapping[str, float],
) -> pd.Series:
    """Weighted daily-rebalanced USD memory basket (same calendar/validation as `memory_basket`)."""
    clean = {t: _strip_tz_series(s) for t, s in closes.items()}
    ends = [s.index.max() for s in clean.values() if not s.empty]
    if not ends:
        return pd.Series(dtype=float)
    days = pd.bdate_range(pd.Timestamp(start), max(ends))

    def on_days(s: pd.Series) -> pd.Series:
        sub = s[s.index >= days[0]]
        return sub.reindex(days.union(sub.index)).ffill().reindex(days)

    fx_d = on_days(_strip_tz_series(fx))
    local = {t: on_days(s) for t, s in clean.items()}
    for name, s in [("fx", fx_d), *local.items()]:
        bad = s[s <= 0]
        if len(bad):
            raise ValueError(
                f"memory_basket: {name} has a non-positive value on "
                f"{pd.Timestamp(bad.index[0]).date()} ({bad.iloc[0]})"
            )
    usd = pd.DataFrame({t: s / fx_d if t in krw else s for t, s in local.items()})
    first = usd.dropna().index
    if len(first) == 0:
        return pd.Series(dtype=float)
    usd = usd.loc[first[0] :]
    w_vec = np.array([float(weights[c]) for c in usd.columns], dtype=float)
    if (w_vec < 0).any() or not (w_vec.sum() > 0):
        raise ValueError(f"memory_basket: invalid weights {dict(weights)!r}")
    w_vec = w_vec / w_vec.sum()
    r = usd.pct_change().mul(w_vec, axis=1).sum(axis=1)
    r.iloc[0] = 0.0
    return (1.0 + r).cumprod().rename("basket")


def build_mem_variants(
    closes: Mapping[str, pd.Series], leverage_cfg: Mapping, etf_cfg: Mapping
) -> dict[str, pd.Series]:
    """Build net-of-ER USD MEM proxies (`equal` via `growth_replay`, plus weighted variants)."""
    import growth_replay as gr
    import leverage_sim as ls

    basket_cfg = leverage_cfg["basket"]
    fee_core = float(leverage_cfg["pairs"]["BASKET"]["fee_core"])
    members = [str(m) for m in basket_cfg["members"]]
    fx_sym = str(basket_cfg["fx"])
    krw = tuple(str(k) for k in basket_cfg["krw"])
    start = str(basket_cfg["start"])
    missing = [t for t in [*members, fx_sym] if t not in closes or closes[t].dropna().empty]
    if missing:
        raise ValueError(f"build_mem_variants: missing required series {', '.join(missing)}")

    stress_cfg = etf_cfg.get("dram_stress", {})
    proxies = [str(p) for p in stress_cfg.get("proxy", ("equal", "kr_45_45_10"))]
    w_map = stress_cfg.get("proxy_weights", {})
    clean_closes = {t: _strip_tz_series(closes[t]) for t in [*members, fx_sym]}
    out: dict[str, pd.Series] = {}
    for pname in proxies:
        if pname == "equal":
            s = gr.build_memory_proxy(clean_closes, basket_cfg, fee_core)
        else:
            if pname not in w_map:
                raise ValueError(f"build_mem_variants: no weights configured for proxy {pname!r}")
            raw = _weighted_memory_basket(
                {m: clean_closes[m] for m in members},
                clean_closes[fx_sym],
                krw,
                start,
                w_map[pname],
            )
            if raw.empty:
                s = raw
            else:
                r = raw.pct_change().fillna(0.0)
                net_r = r - fee_core / ls.rows_per_year(pd.DatetimeIndex(raw.index))
                net_r.iloc[0] = 0.0
                s = (1.0 + net_r).cumprod().rename("MEM")
        if s.empty:
            raise ValueError(f"build_mem_variants: empty proxy series for {pname!r}")
        out[pname] = s.rename("MEM")
    return out


def _apply_listing_gate(
    panel: SignalPanel, etf_cols: list[int], min_listing_months: int
) -> SignalPanel:
    """Set `firms = 0` for ETF columns before `min_listing_months` complete months, else `inf`."""
    if min_listing_months <= 0 or not etf_cols:
        return panel
    firms = panel.firms.copy()
    ok = np.asarray(panel.month_ok, dtype=bool)
    n_rows = ok.shape[0]
    for j in etf_cols:
        listed = np.zeros(n_rows, dtype=bool)
        if n_rows > min_listing_months:
            csum = np.concatenate(([0], np.cumsum(ok[:, j], dtype=int)))
            # Row t needs ok[t - min_listing + 1 .. t] all True (requires t >= min_listing)
            rows = np.arange(min_listing_months, n_rows)
            listed[rows] = (csum[rows + 1] - csum[rows - min_listing_months + 1]) == (
                min_listing_months
            )
        firms[:, j] = np.where(listed, np.inf, 0.0)
    return dataclasses.replace(panel, firms=firms)


def _etf_tickers_from_cfg(
    closes: Mapping[str, pd.Series], cfg: dict
) -> tuple[list[str], list[str], list[str]]:
    """Resolve present U1, U2, and combined ETF ticker lists (strictly excluding MEM/reserved)."""
    reserved = {"MEM", "B", "M", "RF"}
    u1_cfg = [str(t) for t in cfg["etf_universe"]["u1"] if str(t) not in reserved]
    u2_cfg = list(
        dict.fromkeys(str(t) for t in cfg["etf_universe"]["u2"].values() if str(t) not in reserved)
    )
    extra: list[str] = []
    for info in cfg.get("named", {}).values():
        for tk in info.get("weights", {}):
            if str(tk) not in reserved:
                extra.append(str(tk))
    close_to = cfg.get("dram_stress", {}).get("closure", {}).get("to")
    if close_to and str(close_to) not in reserved:
        extra.append(str(close_to))

    def _has(tk: str) -> bool:
        return tk in closes and not closes[tk].dropna().empty

    u1_present = [t for t in u1_cfg if _has(t)]
    u2_present = [t for t in u2_cfg if _has(t)]
    all_etfs = list(dict.fromkeys([*u1_present, *u2_present, *[t for t in extra if _has(t)]]))
    return u1_present, u2_present, all_etfs


def _etf_bed_starts(
    panel: SignalPanel,
    col: Mapping[str, int],
    univ_idx: np.ndarray,
    last_outcome: int,
    cfg: dict,
    first_start: str | None,
) -> np.ndarray:
    """Cohort start rows with 12m complete B/M/RF history, >= 1 eligible ETF, and H returns."""
    if panel.fills is None:
        raise ValueError("panel has no fill dates")
    hz = max(int(h) for h in cfg["horizons"])
    min_firms = int(cfg["min_firms"])
    first_p = pd.Period(first_start, "M") if first_start is not None else None
    keep: list[int] = []
    for s in range(len(panel.month_ends)):
        if s + hz - 1 > last_outcome or pd.isna(panel.fills[s]):
            continue
        if first_p is not None and panel.fills[s].to_period("M") < first_p:
            continue
        elig_b = panel.eligible(s, 12, 0)
        if not (elig_b[col["B"]] and elig_b[col["M"]] and elig_b[col["RF"]]):
            continue
        if len(univ_idx) and not panel.eligible(s, 0, min_firms)[univ_idx].any():
            continue
        keep.append(s)
    return np.array(keep, dtype=int)


def _etf_daily_frame(
    closes: Mapping[str, pd.Series],
    all_etfs: list[str],
    qqq: pd.Series,
    days: pd.DatetimeIndex,
    mem: pd.Series | None,
    rf_daily: pd.Series | None,
) -> pd.DataFrame:
    """Validate levels > 0, align all ETF / MEM / B / M / RF series onto `days`, return daily r."""
    cols_r: dict[str, pd.Series] = {}
    for tk in all_etfs:
        lv = _strip_tz_series(closes[tk])
        if bool((lv <= 0).any()):
            raise DataGateError(f"{tk}: level <= 0 at {lv[lv <= 0].index[0]}")
        aligned = _align_level(lv, days)
        cols_r[tk] = aligned / aligned.shift(1) - 1.0

    if mem is not None:
        m_lv = _strip_tz_series(mem)
        if bool((m_lv <= 0).any()):
            raise DataGateError(f"MEM: level <= 0 at {m_lv[m_lv <= 0].index[0]}")
        m_al = _align_level(m_lv, days)
        cols_r["MEM"] = m_al / m_al.shift(1) - 1.0

    qqq_d = _align_level(qqq, days)  # NaN before QQQ's first day (signal-only rows)
    cols_r["B"] = qqq_d / qqq_d.shift(1) - 1.0
    if "SPY" in closes and not closes["SPY"].dropna().empty:
        spy = _strip_tz_series(closes["SPY"])
        if bool((spy <= 0).any()):
            raise DataGateError(f"SPY: level <= 0 at {spy[spy <= 0].index[0]}")
        spy_al = _align_level(spy, days)
        cols_r["M"] = spy_al / spy_al.shift(1) - 1.0
    else:
        cols_r["M"] = cols_r["B"].copy()

    if rf_daily is not None and not rf_daily.dropna().empty:
        rf_s = _strip_tz_series(rf_daily)
        cols_r["RF"] = rf_s.reindex(days.union(rf_s.index)).ffill().reindex(days).fillna(0.0)
    else:
        cols_r["RF"] = pd.Series(0.0, index=days, name="RF")
    return pd.DataFrame(cols_r, index=days)


def _etf_calendar(
    closes: Mapping[str, pd.Series], all_etfs: list[str], qqq: pd.Series
) -> pd.DatetimeIndex:
    """QQQ's trading days, extended BACK with the ETFs' own trading days before QQQ's first
    day (findings ETF-1 / ETF-2): the Select Sector SPDRs list on 1998-12-22, so their
    signal lookback and listing gate start there, while B (QQQ) has no return before
    1999-03-10, so no cohort starts or outcome row moves. From QQQ's first day on the
    calendar is QQQ's own, exactly as before."""
    q_days = pd.DatetimeIndex(qqq.index).sort_values().unique()
    first = q_days[0]
    early: list[pd.DatetimeIndex] = []
    for tk in all_etfs:
        d = pd.DatetimeIndex(_strip_tz_series(closes[tk]).dropna().index)
        early.append(d[d < first])
    pre = early[0].append(early[1:]) if early else pd.DatetimeIndex([])
    return pd.DatetimeIndex(pre.append(q_days)).sort_values().unique()


def build_etf_bed(
    closes: Mapping[str, pd.Series],
    cfg: dict,
    *,
    mem: pd.Series | None = None,
    rf_daily: pd.Series | None = None,
    universe_map: str = "u1",
    first_start: str | None = None,
) -> Bed:
    """Build an ETF-stage `Bed` (spec section 9): B = QQQ TR, M = SPY TR, RF = daily T-bill.

    - `universe_map == "u1"`: `kf49` and `kf10` both map to U1 (Select Sector SPDRs).
    - `universe_map == "u2"`: `kf49` maps to U2 (appendix ข ETFs), `kf10` maps to U1.
    - Every ETF becomes eligible only after `min_listing_months` (12) complete calendar months.
    - Each ETF keeps its full history from its own listing for signals (`_etf_calendar`); B's
      outcomes and every cohort start still begin once QQQ has 12 complete months.
    - `MEM` (when passed) is added as a standalone column for H1-H4 and NEVER enters any universe.
    """
    if universe_map not in ETF_UNIVERSES:
        raise ValueError(f"universe_map must be one of {ETF_UNIVERSES}, got {universe_map!r}")
    if "QQQ" not in closes or closes["QQQ"].dropna().empty:
        raise DataGateError("build_etf_bed: missing or empty QQQ close series")

    qqq = _strip_tz_series(closes["QQQ"])
    if bool((qqq <= 0).any()):
        raise DataGateError(f"QQQ: level <= 0 at {qqq[qqq <= 0].index[0]}")
    u1_present, u2_present, all_etfs = _etf_tickers_from_cfg(closes, cfg)
    days = _etf_calendar(closes, all_etfs, qqq)
    daily = _etf_daily_frame(closes, all_etfs, qqq, days, mem, rf_daily)
    panel = build_signal_panel(daily, None, pd.DatetimeIndex(fill_dates(days).index), None)
    names = list(panel.assets)
    min_listing = int(cfg.get("etf_universe", {}).get("min_listing_months", 12))
    panel = _apply_listing_gate(panel, [names.index(t) for t in all_etfs], min_listing)

    u1_idx = np.array([names.index(t) for t in u1_present], dtype=int)
    u2_idx = np.array([names.index(t) for t in u2_present], dtype=int)
    universes = {
        "u1": u1_idx,
        "u2": u2_idx,
        "kf49": u1_idx.copy() if universe_map == "u1" else u2_idx.copy(),
        "kf10": u1_idx.copy(),
    }
    col = {"B": names.index("B"), "M": names.index("M"), "RF": names.index("RF")}
    if panel.fills is None:
        raise ValueError("panel has no fill dates")
    ok_out = np.asarray(panel.fills[:-1].notna() & panel.fills[1:].notna())
    ok_out &= np.isfinite(panel.month_ret[:-1, col["B"]])
    valid_out = np.flatnonzero(ok_out)
    if not len(valid_out):
        raise ValueError("build_etf_bed: no complete outcome month")
    last_out = int(valid_out[-1])
    starts = _etf_bed_starts(panel, col, universes["kf49"], last_out, cfg, first_start)
    return Bed(
        panel=panel,
        universes=universes,
        col=col,
        benchmarks=("B",),
        costs=cost_per_side(panel.fills, cfg),
        starts=starts,
        last_outcome=last_out,
    )


def u2_tracking_table(kf: KFData, closes: Mapping[str, pd.Series], cfg: dict) -> pd.DataFrame:
    """Overlap correlation, annualized tracking error & return gap for each U2 ETF vs KF49."""
    u2_map: Mapping[str, str] = cfg["etf_universe"]["u2"]
    kf_m = _by_period(kf.ind49_m)
    rows: list[dict[str, object]] = []
    for ind, etf in u2_map.items():
        if ind not in kf_m.columns or etf not in closes or closes[etf].dropna().empty:
            continue
        etf_m = _monthly_returns(_strip_tz_series(closes[etf]))
        if etf_m.empty:
            continue
        etf_p = pd.Series(
            etf_m.to_numpy(dtype=float),
            index=pd.DatetimeIndex(etf_m.index).to_period("M"),
        )
        kf_s = kf_m[ind].dropna().astype(float)
        common = etf_p.index.intersection(kf_s.index).sort_values()
        n = len(common)
        if n < 2:
            continue
        re = etf_p.loc[common].to_numpy(dtype=float)
        rk = kf_s.loc[common].to_numpy(dtype=float)
        corr = (
            float(np.corrcoef(re, rk)[0, 1])
            if float(np.std(re)) > 0.0 and float(np.std(rk)) > 0.0
            else float("nan")
        )
        te_ann = float(np.std(re - rk, ddof=1) * math.sqrt(12.0))
        cagr_e = float(np.prod(1.0 + re) ** (12.0 / n) - 1.0)
        cagr_k = float(np.prod(1.0 + rk) ** (12.0 / n) - 1.0)
        rows.append(
            {
                "kf49_industry": str(ind),
                "etf": str(etf),
                "start": str(common[0]),
                "end": str(common[-1]),
                "n_months": int(n),
                "monthly_corr": corr,
                "tracking_error_ann": te_ann,
                "ann_return_gap": cagr_e - cagr_k,
            }
        )
    return pd.DataFrame(rows)
