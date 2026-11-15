"""The EDCA cycle's month-end signal and its take-profit / deploy decisions. Pure math.

No I/O and no scoring. One signal per fund per month, read at the close of the last
COMPLETED calendar month, the same month the Dunham-Friesen amount in `edca.py` uses,
so the live monthly run and the replay in `edca_replay.py` apply one rule:

  ext       close / SMA(sma_window) - 1     how far above its trend the fund closed
  drawdown  close / max(high_window) - 1    how far below its high (<= 0)

The levels and fractions those are compared with are the owner's (config/edca.yaml);
nothing here chooses them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

NAN = float("nan")


def month_end_closes(close: pd.Series) -> pd.Series:
    """Last close of each calendar month, indexed by that last trading day."""
    c = close.dropna()
    return c.groupby(c.index.to_period("M")).tail(1)


@dataclass(frozen=True)
class MonthEndSignal:
    signal_date: pd.Timestamp | None
    close: float
    sma200: float
    high252: float
    ext: float
    drawdown: float
    error: str | None


def _no_signal(error: str, signal_date: pd.Timestamp | None = None) -> MonthEndSignal:
    return MonthEndSignal(signal_date, NAN, NAN, NAN, NAN, NAN, error)


def month_end_signal(
    close: pd.Series,
    month_in_progress: pd.Period | None = None,
    sma_window: int = 200,
    high_window: int = 252,
) -> MonthEndSignal:
    """The signal at the last month-end before `month_in_progress` (default: the month of
    the last bar, which is not finished). Needs `sma_window` closes up to that day; the
    high uses up to `high_window` of them."""
    c = close.dropna()
    if c.empty:
        return _no_signal("no_completed_month")
    current = c.index[-1].to_period("M")
    if month_in_progress is not None:
        current = max(current, month_in_progress)
    me = month_end_closes(c)
    me = me[me.index.to_period("M") < current]
    if me.empty:
        return _no_signal("no_completed_month")
    date = me.index[-1]
    upto = c.loc[:date]
    if len(upto) < sma_window:
        return _no_signal(f"fewer_than_{sma_window}_bars", date)
    last = float(upto.iloc[-1])
    sma = float(upto.iloc[-sma_window:].mean())
    high = float(upto.iloc[-high_window:].max())
    return MonthEndSignal(date, last, sma, high, last / sma - 1, last / high - 1, None)


def take_profit_fires(signal: MonthEndSignal, level: float) -> bool:
    """True when the month-end close is MORE than `level` above its SMA (0.5 = 50%)."""
    return signal.error is None and not math.isnan(signal.ext) and signal.ext > level


def deploy_fires(signal: MonthEndSignal, level: float) -> bool:
    """True when the month-end close is `level` or more below its high (0.35 = 35%)."""
    return signal.error is None and not math.isnan(signal.drawdown) and signal.drawdown <= -level


def deploy_amount_usd(reserve_usd: float, fraction: float) -> float:
    """The share of what is left in the reserve to spend this month; nothing from a
    reserve that is empty or below zero."""
    return max(reserve_usd, 0.0) * fraction
