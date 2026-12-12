"""Shared pieces for the 2026-12-12 ten-year DCA study: data loading and the owner's THB
cash-flow simulation. Exploratory; see PREREG.md (written before any run)."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "config")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import beat_qqq_data as bqd  # noqa: E402
import collect  # noqa: E402
import fred  # noqa: E402
import kfrench  # noqa: E402, F401  (re-exported for the study scripts)
from etf_universe import RUN_CONFIG  # noqa: E402

START_THB = 80_042.0  # DRAM value 2026-12-07 (config/holdings.yaml)
MONTHLY_THB = 7_500.0  # config/edca.yaml
ABANDON_RATIO = 0.75  # lab rule: switch to QQQ when value / QQQ value <= 0.75
ABANDON_DD = -0.50  # ... or when the plan's own TWR drawdown <= -50%


def month_key(idx: pd.Index) -> pd.PeriodIndex:
    return pd.DatetimeIndex(idx).to_period("M")


def monthly_last(s: pd.Series) -> pd.Series:
    """Month-end level indexed by calendar month (Period)."""
    s = s.dropna()
    m = s.groupby(month_key(s.index)).last()
    m.index = pd.PeriodIndex(m.index, freq="M")
    return m


def qqq_proxy_daily(closes: Mapping[str, pd.Series]) -> pd.Series:
    bq = RUN_CONFIG["beat_qqq_test"]
    return bqd.qqq_proxy(
        closes["^NDX"],
        closes["QQQ"],
        y=float(bq["ndx_yield"]),
        er=float(bq["qqq_er"]),
        splice=str(bq["qqq_splice"]),
    )


# One fixed ticker set for every script here, so all of them share one cached download
# (data/.cache/ohlcv_max_*.parquet, keyed by the exact set) and Yahoo is asked once.
TICKERS: tuple[str, ...] = ("MU", "000660.KS", "005930.KS", "KRW=X", "^NDX", "QQQ", "SOXX")


def download(tickers: Sequence[str]) -> dict[str, pd.Series]:
    missing = set(tickers) - set(TICKERS)
    if missing:
        raise ValueError(f"add {sorted(missing)} to common.TICKERS")
    done = collect.completed_closes(collect._download(list(TICKERS), "max"), None)
    return {t: done[t].dropna() for t in tickers if t in done}


def thb_per_usd_monthly() -> pd.Series:
    return monthly_last(fred.fetch_fred_series("DEXTHUS").dropna())


def net_fee_monthly(level: pd.Series, fee: float) -> pd.Series:
    """Monthly level after an annual fee charged 1/12 a month."""
    r = level.pct_change().fillna(0.0) - fee / 12.0
    return level.iloc[0] * (1.0 + r).cumprod()


@dataclass
class PathResult:
    terminal_thb: float
    values_thb: np.ndarray  # value at each month-end s..s+h (index 0 = after first buy)
    twr: np.ndarray  # plan's time-weighted level, 1.0 at s
    fees_thb: float  # fees paid over the window, in THB at each month's FX (approx.)


def simulate(
    levels: pd.DataFrame,
    weights: Mapping[str, float],
    fx: pd.Series,
    s: int,
    h: int,
    fees: Mapping[str, float] | None = None,
) -> PathResult:
    """Owner's flows into fixed-weight sleeves, cash-flow only (no sale, no rebalance).

    `levels` rows are months (positional), columns assets, net of fees already. The lump and
    each contribution are split by `weights` at month s, s+1, ..., s+h-1; valued at s+h.
    `fees` (annual) only estimates the THB paid in fees; the levels already include them.
    """
    names = list(weights)
    w = np.array([weights[n] for n in names], float)
    lv = levels[names].to_numpy()[s : s + h + 1]
    f = fx.to_numpy()[s : s + h + 1]
    units = np.zeros(len(names))
    vals = np.empty(h + 1)
    twr = np.empty(h + 1)
    twr[0] = 1.0
    fee_rate = np.array([(fees or {}).get(n, 0.0) for n in names]) / 12.0
    fees_thb = 0.0
    for t in range(h + 1):
        if t > 0:
            prev = units * lv[t - 1]
            now = units * lv[t]
            twr[t] = twr[t - 1] * (now.sum() / prev.sum())
            fees_thb += float((now * fee_rate).sum() * f[t])
        if t < h:
            c = (START_THB if t == 0 else 0.0) + MONTHLY_THB
            units += c / f[t] * w / lv[t]
        vals[t] = float((units * lv[t]).sum() * f[t])
    return PathResult(vals[-1], vals, twr, fees_thb)


def longest_run_below(a: np.ndarray, b: np.ndarray, rtol: float = 1e-9) -> int:
    """Longest run of months with a below b. At the first month-end both paths are worth the
    cash just paid in, equal up to float rounding, so a raw `<` would count that month at
    random: a gap within `rtol` (relative) is not behind."""
    best = cur = 0
    for x, y in zip(a, b, strict=True):
        cur = cur + 1 if x < y * (1.0 - rtol) else 0
        best = max(best, cur)
    return best


def max_dd(level: np.ndarray) -> float:
    peak = np.maximum.accumulate(level)
    return float((level / peak - 1.0).min())


def abandoned_terminal(
    plan: PathResult, qqq: PathResult, qqq_level: np.ndarray, fx: np.ndarray
) -> tuple[float, bool]:
    """Lab abandonment rule applied to the owner's flows: at the first month-end where the
    plan is worth <= 75% of the QQQ plan or its own TWR drawdown is <= -50%, everything moves
    into QQQ and later contributions buy QQQ. Returns (terminal THB, fired)."""
    h = len(plan.values_thb) - 1
    peak = np.maximum.accumulate(plan.twr)
    for t in range(1, h + 1):
        ratio = plan.values_thb[t] / qqq.values_thb[t]
        dd = plan.twr[t] / peak[t] - 1.0
        if ratio <= ABANDON_RATIO or dd <= ABANDON_DD:
            usd = plan.values_thb[t] / fx[t]
            units = usd / qqq_level[t]
            for k in range(t + 1, h):  # the month-t contribution is already in plan value
                units += MONTHLY_THB / fx[k] / qqq_level[k]
            return float(units * qqq_level[h] * fx[h]), True
    return plan.terminal_thb, False


def summarize(
    rows: list[dict[str, float]], name: str, key: str = "terminal"
) -> dict[str, float | str]:
    df = pd.DataFrame(rows)
    out: dict[str, float | str] = {"rule": name, "starts": len(df)}
    t = df[key]
    out["p10"], out["p50"], out["p90"] = (float(t.quantile(q)) for q in (0.1, 0.5, 0.9))
    out["qqq_p50"] = float(df["qqq"].median())
    out["ratio_p50"] = float((df[key] / df["qqq"]).median())
    out["p_beat"] = float((df[key] > df["qqq"]).mean())
    out["twr_dd_p50"] = float(df["dd"].median())
    out["twr_dd_worst"] = float(df["dd"].min())
    out["trail_p50"] = float(df["trail"].median())
    out["p_trail_gt60"] = float((df["trail"] > 60).mean())
    out["abandon_rate"] = float(df["ab_fired"].mean())
    out["ab_p_beat"] = float((df["ab_terminal"] > df["qqq"]).mean())
    out["fees_p50"] = float(df["fees"].median())
    out["loss_rate"] = float((df[key] < df["paid"]).mean())
    if "last36" in df:
        out["corr_last36"] = float(np.corrcoef(np.log(df["last36"]), np.log(df[key]))[0, 1])
    return out
