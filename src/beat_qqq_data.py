"""Data gate for `make beat-qqq-test` (spec section 1, "ด่านตรวจข้อมูล").

Integrity checks only, run on first load and before any result. It never compares a
strategy with a benchmark, so it is safe on the sealed pre-1985 Ken French sample.
`gate` raises `DataGateError` on an abort rule and returns the warning lines to print.
The fix for an abort is the reader or parser, never the thresholds below.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kfrench import KFData

MONTH_ABORT = 0.02  # any month differs by more than 2.0pp
MONTH_SOFT = 0.0025  # a month counts as "off" above 0.25pp
SOFT_SHARE_ABORT = 0.02  # abort when more than 2% of months are off
SECOND_SOURCE_ABORT = 0.005  # second-source monthly return gap, 0.5pp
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
    """Daily and monthly KF market (Mkt-RF + RF) and BIG LoBM, same column names."""
    mkt_d = (kf.ff_d["Mkt-RF"] + kf.ff_d["RF"]).rename("KF_MKT")
    mkt_m = (kf.ff_m["Mkt-RF"] + kf.ff_m["RF"]).rename("KF_MKT")
    d = pd.concat([mkt_d, kf.p6_d["BIG LoBM"].rename("BIG_LoBM")], axis=1)
    m = pd.concat([mkt_m, kf.p6_m["BIG LoBM"].rename("BIG_LoBM")], axis=1)
    return d, m


def _daily_vs_monthly_diffs(kf: KFData, min_firms: int) -> pd.Series:
    """|compound(daily) - monthly| over eligible industry-months and benchmark-like series."""
    parts: list[pd.Series] = []
    for daily, monthly, firms in (
        (kf.ind49_d, kf.ind49_m, kf.firms49_m),
        (kf.ind10_d, kf.ind10_m, kf.firms10_m),
    ):
        comp = compound_monthly(daily)
        idx = comp.index.intersection(monthly.index).intersection(firms.index)
        cols = comp.columns.intersection(monthly.columns).intersection(firms.columns)
        diff = (comp.loc[idx, cols] - monthly.loc[idx, cols]).abs()
        diff = diff.where(firms.loc[idx, cols] >= min_firms)
        parts.append(diff.stack())
    bench_d, bench_m = _benchmark_like(kf)
    comp = compound_monthly(bench_d)
    idx = comp.index.intersection(bench_m.index)
    parts.append((comp.loc[idx] - bench_m.loc[idx]).abs().stack())
    return pd.concat(parts).dropna()


def _check_daily_vs_monthly(kf: KFData, min_firms: int) -> str:
    diffs = _daily_vs_monthly_diffs(kf, min_firms)
    if diffs.empty:
        raise DataGateError("daily-vs-monthly: no comparable months")
    worst = float(diffs.max())
    share = float((diffs > MONTH_SOFT).mean())
    if worst > MONTH_ABORT:
        raise DataGateError(f"daily-vs-monthly: a month differs by {worst * 100:.2f}pp (> 2.0pp)")
    if share > SOFT_SHARE_ABORT:
        raise DataGateError(
            f"daily-vs-monthly: {share:.1%} of {len(diffs)} industry-months differ > 0.25pp (> 2%)"
        )
    q = diffs.quantile([0.5, 0.9, 0.99])
    return (
        f"daily-vs-monthly diff distribution over {len(diffs)} months: "
        f"median {q[0.5] * 1e4:.1f}bp, p90 {q[0.9] * 1e4:.1f}bp, p99 {q[0.99] * 1e4:.1f}bp, "
        f"max {worst * 1e4:.1f}bp, share > 25bp {share:.2%}"
    )


def _check_second_source(name: str, first: pd.Series, second: pd.Series) -> str:
    a, b = _monthly_returns(first), _monthly_returns(second)
    common = a.index.intersection(b.index)
    if len(common) == 0:
        raise DataGateError(f"{name}: no common months with the second source")
    gap = (a.loc[common] - b.loc[common]).abs()
    if float(gap.max()) > SECOND_SOURCE_ABORT:
        when = pd.Timestamp(gap.idxmax()).strftime("%Y-%m")
        raise DataGateError(
            f"{name}: monthly return differs from second source by "
            f"{gap.max() * 100:.2f}pp in {when} (> 0.5pp)"
        )
    return f"{name} vs second source: {len(common)} common months, max gap {gap.max() * 1e4:.1f}bp"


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
) -> list[str]:
    """Run every abort rule of spec section 1; return the warning lines.

    `ndx` / `qqq` are price levels (`^NDX` price, QQQ adjusted close); `ndx_second` is
    FRED NASDAQ100 (price), `qqq_second` FMP dividend-adjusted QQQ or None without a key.
    Monthly comparisons use month-end to month-end returns over common months; the
    daily-vs-monthly one covers industry-months with at least `min_firms` firms.
    """
    _check_levels(kf, {"ndx": ndx, "ndx_second": ndx_second, "qqq": qqq, "qqq_second": qqq_second})
    warnings = [_check_daily_vs_monthly(kf, min_firms)]
    warnings.append(_check_second_source("^NDX", ndx, ndx_second))
    if qqq_second is None:
        warnings.append("QQQ second source skipped: no FMP key (not an abort)")
    else:
        warnings.append(_check_second_source("QQQ adjusted", qqq, qqq_second))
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
