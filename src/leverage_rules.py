"""Entry / exit rules R1-R6 for the leveraged leg (RAM) beside its 1x core. Pure functions.

Each rule is a boolean state per bar, decided on that bar's close from data up to and
including it: True = RAM on, <NA> = cannot decide yet. It sizes nothing and costs
nothing; the portfolio engine does that. Values are locked, none tuned to a result.

- R1 trend: close > SMA(200) (Gayed & Bilello 2016, "Leverage for the long run").
- R2 volatility hurdle: expanding-mean return mu > c + (E + 1) * sigma^2 / 2, sigma from a
  21-bar window, mu needing 756 returns (Giese 2009; Moreira & Muir 2017). c = DFF + carry.
- R3: R1 and R2 together.
- R4 dip then calm: on when drawdown from the 252-bar high is <= -40% and close > SMA50;
  off when close < SMA50 or drawdown > -10%. The values are the spec author's.
- R5 momentum: the 12-1 month return > 0 (Moskowitz, Ooi & Pedersen 2012).
- R6 revenue acceleration: the latest filed quarter's growth beats the preceding
  quarter's, known only from the SEC filing date.

Not a backtest and not a ranking: it reports which side of each rule a fund is on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import analytics as ta

RULES = ("R1", "R2", "R3", "R4", "R5", "R6")
TRADING_DAYS = 252
MAX_QUARTER_GAP_DAYS = 100  # a "preceding quarter" ends at most this long before the latest


@dataclass(frozen=True)
class RuleParams:
    sma_window: int = 200
    vol_window: int = 21
    mu_min_bars: int = 756
    dip_enter: float = -0.40
    dip_exit: float = -0.10
    dip_high_window: int = 252
    dip_sma: int = 50
    mom_lookback: int = 252
    mom_skip: int = 21


def _as_boolean(cond: pd.Series, known: pd.Series) -> pd.Series:
    return cond.where(known).astype("boolean")


def trend(s: pd.Series, window: int = 200) -> pd.Series:
    """R1: close above its simple moving average."""
    ma = ta.sma(s, window)
    return _as_boolean(s > ma, ma.notna() & s.notna())


def vol_hurdle(
    s: pd.Series,
    dff: pd.Series,
    exposure: float,
    carry: float,
    vol_window: int = 21,
    min_bars: int = 756,
) -> pd.Series:
    """R2: expected return clears the financing carry plus the volatility drag.

    `dff` is the fed funds rate in percent; it is reindexed to `s` and forward-filled
    (it ends days before the last close).
    """
    r = s.pct_change()
    mu = r.expanding(min_periods=min_bars).mean() * TRADING_DAYS
    sigma = r.rolling(vol_window).std() * np.sqrt(TRADING_DAYS)
    c = dff.dropna().reindex(s.index, method="ffill") / 100 + carry
    return _as_boolean(
        mu > c + (exposure + 1) * sigma**2 / 2, mu.notna() & sigma.notna() & c.notna()
    )


def dip_then_calm(
    s: pd.Series,
    enter_dd: float = -0.40,
    exit_dd: float = -0.10,
    high_window: int = 252,
    sma_window: int = 50,
) -> pd.Series:
    """R4: on after a deep fall once price turns above its SMA, off on a break or a recovery."""
    dd = s / s.rolling(high_window, min_periods=high_window).max() - 1
    ma = s.rolling(sma_window, min_periods=sma_window).mean()
    state, out = False, []
    for d, c, m in zip(dd.to_numpy(), s.to_numpy(), ma.to_numpy(), strict=True):
        if np.isnan(d) or np.isnan(m):
            out.append(pd.NA)
            continue
        if not state and d <= enter_dd and c > m:
            state = True
        elif state and (c < m or d > exit_dd):
            state = False
        out.append(state)
    return pd.Series(out, index=s.index, dtype="boolean")


def momentum(s: pd.Series, lookback: int = 252, skip: int = 21) -> pd.Series:
    """R5: the 12-1 month return is positive (price `skip` bars ago vs `lookback` bars ago)."""
    ret = s.shift(skip) / s.shift(lookback) - 1
    return _as_boolean(ret > 0, ret.notna())


def _accelerating(known: pd.DataFrame) -> object:
    """Latest growth > the previous quarter's; NA when that quarter is missing or too far back."""
    known = known.sort_values("end")
    latest = known.iloc[-1]
    if len(known) < 2:
        return pd.NA
    prev = known.iloc[-2]
    if (latest["end"] - prev["end"]).days > MAX_QUARTER_GAP_DAYS:
        return pd.NA
    return bool(latest["growth"] > prev["growth"])


def revenue_acceleration(index: pd.DatetimeIndex, growth: pd.DataFrame) -> pd.Series:
    """R6: a quarter counts only from its filing date (`available`)."""
    steps = {}
    for when in sorted(growth["available"].unique()):
        steps[pd.Timestamp(when)] = _accelerating(growth[growth["available"] <= when])
    state = pd.Series(steps, dtype="object").sort_index()
    if state.empty:
        return pd.Series(pd.NA, index=index, dtype="boolean")
    pos = state.index.searchsorted(index, side="right") - 1
    vals = [state.iloc[p] if p >= 0 else pd.NA for p in pos]
    return pd.Series(vals, index=index, dtype="boolean")


def rule_states(
    s: pd.Series,
    dff: pd.Series,
    exposure: float,
    carry: float,
    growth: pd.DataFrame | None,
    p: RuleParams = RuleParams(),
) -> pd.DataFrame:
    """One boolean column per rule in RULES, indexed like `s`."""
    r1 = trend(s, p.sma_window)
    r2 = vol_hurdle(s, dff, exposure, carry, p.vol_window, p.mu_min_bars)
    r6 = (
        revenue_acceleration(pd.DatetimeIndex(s.index), growth)
        if growth is not None
        else pd.Series(pd.NA, index=s.index, dtype="boolean")
    )
    out = pd.DataFrame(
        {
            "R1": r1,
            "R2": r2,
            "R3": (r1 & r2).where(r1.notna() & r2.notna()),
            "R4": dip_then_calm(s, p.dip_enter, p.dip_exit, p.dip_high_window, p.dip_sma),
            "R5": momentum(s, p.mom_lookback, p.mom_skip),
            "R6": r6,
        }
    )
    return out[list(RULES)].astype("boolean")
