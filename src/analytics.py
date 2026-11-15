"""Deterministic indicator math on price series — NO scoring, NO ranking, NO calls.

Every function is a plain calculation: same input -> same output, no judgement.
Interpretation (is this bullish? is it cheap? rank them) is left entirely to the
analyst / Claude. Windows and periods are parameters with conventional defaults.

Takes a pandas Series/DataFrame of prices (DatetimeIndex, ascending). No network.
"""

from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# Calendar constant, not a tunable: US equity trading days per year.
TRADING_DAYS = 252
# Market hours, not a rule: the regular New York session ends at 16:00 local time.
NY_TZ = ZoneInfo("America/New_York")
US_CLOSE = time(16, 0)

# Stamped on every fact row (`facts_method`). Changes by version:
#   v2  ret_ytd from the prior year's close (v1: the year's first bar);
#       sortino_1y over the target downside deviation (v1: stdev of losing days)
#   v3  macro betas: the 10Y yield enters as percentage-point changes (v1/v2:
#       % change of the yield level), which also shifts the other betas and R2
FACTS_METHOD = "v3"
# Packs written before the column existed (up to 2026-10-02).
LEGACY_FACTS_METHOD = "v1"
# Fact columns whose formula changed, and the method from which values are
# comparable. A history of one must not reach back past it. Every other column
# is comparable across all packs.
FACTS_COMPARABLE_SINCE: dict[str, str] = {
    "ret_ytd": "v2",
    "sortino_1y": "v2",
    "beta_tnx_1y": "v3",
    "beta_dxy_1y": "v3",
    "beta_wti_1y": "v3",
    "macro_r2_1y": "v3",
}

# Conventional trailing windows in trading days. Override by passing your own.
DEFAULT_RETURN_WINDOWS: dict[str, int] = {
    "1w": 5,
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "12m": 252,
}


# --------------------------------------------------------------------- point-in-time
def as_of(px, when: str | pd.Timestamp | None):
    """Truncate a Series/DataFrame to rows dated on or before `when`.

    The single point-in-time gate. Call this ONCE at the top of a pipeline
    (collect / profile / macro); everything downstream then sees only data that
    existed as of that date — no look-ahead. `when=None` is a no-op (use latest).
    """
    if when is None:
        return px
    ts = pd.Timestamp(when)
    idx_tz = getattr(px.index, "tz", None)
    if idx_tz is not None and ts.tz is None:
        ts = ts.tz_localize(idx_tz)
    elif idx_tz is None and ts.tz is not None:
        ts = ts.tz_localize(None)
    return px.loc[px.index <= ts]


def drop_unfinished_bar(px, now: datetime):
    """(`px` without today's bar while the New York session is still open, that date or None).

    During US hours yfinance's daily download carries today's live price as a bar; it
    is not a close, and every fact computed on it would be an intraday number dated
    as a close. Works on a Series or a DataFrame with a date index. `now` must be
    tz-aware; it is read as New York time. Half-days and holidays are not known here:
    a bar is only dropped when it is dated today and it is before 16:00 in New York.
    """
    if len(px) == 0:
        return px, None
    ny = now.astimezone(NY_TZ)
    last = pd.Timestamp(px.index[-1])
    if last.date() != ny.date() or ny.time() >= US_CLOSE:
        return px, None
    return px.iloc[:-1], f"{last:%Y-%m-%d}"


def iso_date(s: str) -> str:
    """Validate a cutoff date and return it as zero-padded YYYY-MM-DD.

    Run folders are named YYYY-MM-DD and compared as strings, so an unpadded
    '2026-9-5' would sort after every 2026-0x folder and pull in later data.
    Raises ValueError on anything that is not an ISO calendar date. Use it as the
    argparse `type=` for every --as-of flag.
    """
    return date.fromisoformat(s).isoformat()


# --------------------------------------------------------------------- moving avgs
def sma(px: pd.Series, window: int) -> pd.Series:
    return px.rolling(window).mean()


def ema(px: pd.Series, span: int) -> pd.Series:
    return px.ewm(span=span, adjust=False).mean()


def moving_average_frame(
    px: pd.Series, windows: tuple[int, ...] = (20, 50, 100, 200)
) -> pd.DataFrame:
    """Price + each SMA + factual price/SMA ratios. Numbers only."""
    px = px.dropna()
    out = pd.DataFrame({"close": px})
    for w in windows:
        out[f"sma{w}"] = sma(px, w)
        out[f"close_over_sma{w}"] = px / out[f"sma{w}"] - 1
    return out


def last_ma_cross(px: pd.Series, fast: int = 50, slow: int = 200) -> dict[str, object]:
    """Date and direction of the most recent fast/slow SMA crossover.

    Factual event detection — 'up' means fast crossed above slow. No opinion on
    whether that is good.
    """
    f, s = sma(px, fast).dropna(), sma(px, slow).dropna()
    idx = f.index.intersection(s.index)
    if len(idx) < 2:
        return {"date": None, "direction": None, "days_since": None}
    diff = f.reindex(idx) - s.reindex(idx)
    sign = np.sign(diff.values)
    flips = np.where(np.diff(sign) != 0)[0]
    if len(flips) == 0:
        return {"date": None, "direction": None, "days_since": None}
    i = flips[-1] + 1
    return {
        "date": str(idx[i].date()),
        "direction": "up" if sign[i] > 0 else "down",
        "days_since": int(len(idx) - 1 - i),
    }


# --------------------------------------------------------------------- oscillators
def rsi(px: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = px.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100 - 100 / (1 + rs)
    # conventional limits: no losses in the window -> 100, no gains -> 0, flat -> 50
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(avg_gain != 0, 0.0)
    out = out.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return out.where(avg_gain.notna(), np.nan).rename("rsi")


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(
        axis=1
    )
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean().rename("atr")


def chandelier_stop(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 22, mult: float = 3.0
) -> float:
    """Chandelier exit, long side: highest high of the last `window` bars - `mult` x ATR(window).

    A trailing reference level in price units (LeBeau): it rises with new highs and
    never needs a hand-typed price. Fact, not a rule; NaN with fewer than `window` bars.
    A close below it means the fund has given back `mult` ATRs from its recent high.
    """
    if len(close.dropna()) < window:
        return float("nan")
    return float(chandelier_series(high, low, close, window, mult).iloc[-1])


def chandelier_series(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 22, mult: float = 3.0
) -> pd.Series:
    """`chandelier_stop` for every bar (each from bars up to its own day); NaN until
    `window` bars exist. What a `close_below_chandelier` condition compares the close with."""
    level = high.rolling(window).max() - mult * atr(high, low, close, window)
    return level.rename("chandelier")


# --------------------------------------------------------------------- returns / risk
def period_returns(px: pd.Series, windows: dict[str, int] | None = None) -> dict[str, float]:
    """Trailing total return over each window, plus YTD. Facts."""
    windows = windows or DEFAULT_RETURN_WINDOWS
    px = px.dropna()
    if px.empty:
        return {}
    last = px.iloc[-1]
    out: dict[str, float] = {}
    for label, days in windows.items():
        if len(px) > days:
            out[f"ret_{label}"] = last / px.iloc[-days - 1] - 1
    # YTD base = last close of the prior year. A fund listed this year has none,
    # so its YTD runs from its first close.
    last_ts = px.index[-1]
    jan1 = pd.Timestamp(year=last_ts.year, month=1, day=1, tz=getattr(last_ts, "tz", None))
    prior = px[px.index < jan1]
    out["ret_ytd"] = last / (prior.iloc[-1] if not prior.empty else px.iloc[0]) - 1
    return out


def skip_month_return(px: pd.Series, lookback: int = 252, skip: int = 21) -> float:
    """Return from `lookback` bars ago to `skip` bars ago: the 12-1 momentum window. Fact.

    Skipping the latest month is the convention in the momentum literature (the
    last month tends to reverse). NaN when the series is shorter than `lookback` + 1.
    """
    px = px.dropna()
    if len(px) <= lookback:
        return float("nan")
    return float(px.iloc[-skip - 1] / px.iloc[-lookback - 1] - 1)


def _formation_returns(px: pd.Series, lookback: int, skip: int) -> pd.Series:
    px = px.dropna()
    if len(px) <= lookback:
        return pd.Series(dtype=float)
    return px.iloc[-lookback - 1 : len(px) - skip].pct_change().dropna()


def skip_month_return_over_vol(
    px: pd.Series, lookback: int = 252, skip: int = 21, trading_days: int = TRADING_DAYS
) -> float:
    """`skip_month_return` / annualised vol of daily returns over the same window. Fact.

    Momentum per unit of risk (a plain ratio), the volatility-scaled form used in
    time-series momentum research.
    """
    r = _formation_returns(px, lookback, skip)
    vol = r.std() * np.sqrt(trading_days) if len(r) > 1 else float("nan")
    if np.isnan(vol) or vol < 1e-12:
        return float("nan")
    return float(skip_month_return(px, lookback, skip) / vol)


def information_discreteness(px: pd.Series, lookback: int = 252, skip: int = 21) -> float:
    """Da, Gurun & Warachka (2014) information discreteness over the 12-1 window. Fact.

    sign(window return) x (share of down days - share of up days), from -1 to 1.
    Negative = the move arrived continuously (many small days in its direction);
    positive = it came from a few large days. Flat days count in the denominator.
    """
    r = _formation_returns(px, lookback, skip)
    if r.empty:
        return float("nan")
    ret = float((1 + r).prod() - 1)
    return float(np.sign(ret) * ((r < 0).mean() - (r > 0).mean()))


def cagr(px: pd.Series) -> float:
    px = px.dropna()
    if len(px) < 2:
        return float("nan")
    yrs = (px.index[-1] - px.index[0]).days / 365.25
    return (px.iloc[-1] / px.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else float("nan")


def ann_vol(px: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    r = px.pct_change().dropna()
    return r.std() * np.sqrt(trading_days) if not r.empty else float("nan")


def max_drawdown(px: pd.Series) -> float:
    px = px.dropna()
    if px.empty:
        return float("nan")
    return (px / px.cummax() - 1).min()


def dist_from_high(px: pd.Series, window: int = 252) -> float:
    """Fraction below the trailing-window high (0 = at the high, -0.2 = 20% below)."""
    px = px.dropna()
    if px.empty:
        return float("nan")
    hi = float(px.tail(window).max())
    return float(px.iloc[-1] / hi - 1) if hi else float("nan")


def sharpe(px: pd.Series, rf_annual: float = 0.0, trading_days: int = TRADING_DAYS) -> float:
    """Annualised Sharpe of the price series. Pass the current cash rate as rf_annual."""
    r = px.pct_change().dropna()
    if r.empty or r.std() == 0:
        return float("nan")
    excess = r - rf_annual / trading_days
    return float(excess.mean() / r.std() * np.sqrt(trading_days))


def sortino(px: pd.Series, rf_annual: float = 0.0, trading_days: int = TRADING_DAYS) -> float:
    """Annualised Sortino: mean excess return over the target downside deviation.

    Downside deviation = sqrt(mean(min(excess, 0)^2)) over EVERY day — days
    above the cash rate count as zero shortfall. NaN when no day falls short.
    """
    r = px.pct_change().dropna()
    if r.empty:
        return float("nan")
    excess = r - rf_annual / trading_days
    dd = float(np.sqrt((excess.clip(upper=0.0) ** 2).mean()))
    if dd == 0 or np.isnan(dd):
        return float("nan")
    return float(excess.mean() / dd * np.sqrt(trading_days))


def vol_ratio(px: pd.Series, fast: int = 21, slow: int = 252) -> float:
    """Realised vol over `fast` divided by realised vol over `slow`.

    >1 = the market is currently moving more than its own one-year norm. Fact.
    """
    f, s = ann_vol(px.tail(fast + 1)), ann_vol(px.tail(slow + 1))
    return float(f / s) if s and not np.isnan(s) and s != 0 else float("nan")


# --------------------------------------------------------------------- volume
def volume_stats(
    volume: pd.Series, close: pd.Series, *, short: int = 20, long: int = 63
) -> dict[str, float]:
    """Turnover facts: dollar volume, recent-vs-normal participation, and trend."""
    v = volume.dropna()
    c = close.reindex(v.index).dropna()
    v = v.reindex(c.index)
    if len(v) < long + 1:
        return {}
    dollar = v * c
    avg_short = float(dollar.tail(short).mean())
    avg_long = float(dollar.tail(long).mean())
    return {
        "avg_dollar_vol_20d": round(avg_short, 0),
        "dollar_vol_20d_vs_63d": round(avg_short / avg_long - 1, 4) if avg_long else float("nan"),
        "vol_last_vs_20d": round(float(v.iloc[-1] / v.tail(short).mean() - 1), 4),
        "vol_20d_vs_252d": (
            round(float(v.tail(short).mean() / v.tail(252).mean() - 1), 4)
            if len(v) >= 252
            else float("nan")
        ),
    }


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume: cumulative signed volume. Mechanical accumulator."""
    direction = np.sign(close.diff().fillna(0.0))
    return (direction * volume).cumsum().rename("obv")


def obv_trend(close: pd.Series, volume: pd.Series, window: int = 63) -> float:
    """Percent change in OBV over the window, scaled by average volume.

    Positive = more volume traded on up days than down days recently. Fact.
    """
    o = obv(close, volume).dropna()
    v = volume.dropna()
    if len(o) < window + 1 or v.tail(window).mean() == 0:
        return float("nan")
    return round(float((o.iloc[-1] - o.iloc[-window - 1]) / (v.tail(window).mean() * window)), 4)


def obv_trend_multi(
    close: pd.Series, volume: pd.Series, windows: tuple[int, ...] = (10, 21, 63)
) -> dict[str, float]:
    """OBV trend over several windows at once.

    A single window hides regime changes. A fund can show heavy distribution over
    63 days purely because of an old decline, while the last 21 days are steady
    accumulation — the long window is then a stale signal, not a current one.
    (REMX read -0.241 over 63d but +0.283 over 21d.) Compare the windows; a sign
    flip from long to short is the informative case.
    """
    return {f"obv_trend_{w}d": obv_trend(close, volume, w) for w in windows}


def volume_delta(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """Estimated bar-level Net Volume Delta using Close Location Value (CLV * Volume).

    CLV = ((Close - Low) - (High - Close)) / (High - Low)
    When High == Low, CLV is 0.0.
    Volume Delta (Money Flow Volume) = CLV * Volume
    Positive = net buying pressure; negative = net selling pressure.
    Mechanical fact.
    """
    hl = high - low
    clv = ((close - low) - (high - close)) / hl.replace(0.0, np.nan)
    clv = clv.fillna(0.0)
    return (clv * volume).rename("volume_delta")


def chaikin_money_flow(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Chaikin Money Flow (CMF): rolling sum of Volume Delta / rolling sum of Volume.

    CLV (Close Location Value) = ((Close - Low) - (High - Close)) / (High - Low)
    When High == Low, CLV is 0.0.
    Volume Delta (Money Flow Volume) = CLV * Volume
    CMF = rolling_sum(Volume Delta, window) / rolling_sum(Volume, window)

    Bounded in [-1.0, 1.0]. Positive = net buying accumulation; negative = distribution.
    Facts only.
    """
    vd = volume_delta(high, low, close, volume)
    vol_sum = volume.rolling(window).sum()
    cmf = vd.rolling(window).sum() / vol_sum.replace(0.0, np.nan)
    return cmf.rename("cmf")


def chaikin_money_flow_multi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    windows: tuple[int, ...] = (10, 20, 60),
) -> dict[str, float]:
    """Chaikin Money Flow across multiple horizons + short-vs-long flow spread.

    A single window hides regime changes. For instance, a fund can show distribution
    over 60 days because of an older downtrend, while the last 10 days show aggressive
    accumulation (inflow inflection).

    Returns:
        dict containing:
          - f"cmf{w}" for each window in windows
          - f"cmf_delta_{min_w}_{max_w}" representing short CMF minus long CMF spread.
    """
    out: dict[str, float] = {}
    cmf_vals: dict[int, float] = {}
    for w in windows:
        cmf_s = chaikin_money_flow(high, low, close, volume, window=w).dropna()
        if not cmf_s.empty:
            val = round(float(cmf_s.iloc[-1]), 4)
            out[f"cmf{w}"] = val
            cmf_vals[w] = val
        else:
            out[f"cmf{w}"] = float("nan")

    if windows:
        min_w, max_w = min(windows), max(windows)
        if (
            min_w in cmf_vals
            and max_w in cmf_vals
            and pd.notna(cmf_vals[min_w])
            and pd.notna(cmf_vals[max_w])
        ):
            out[f"cmf_delta_{min_w}_{max_w}"] = round(cmf_vals[min_w] - cmf_vals[max_w], 4)
        else:
            out[f"cmf_delta_{min_w}_{max_w}"] = float("nan")

    return out


# --------------------------------------------------------------------- structure
def swing_levels(
    high: pd.Series, low: pd.Series, close: pd.Series, lookback: int = 120, k: int = 3
) -> dict[str, object]:
    """Swing pivots in the lookback window + the raw price band.

    A pivot high is a bar whose high is the max of the +/- k bars around it
    (mirror for lows). Purely mechanical. Returns pivots above/below the last
    close and the window's own min/max — no "this is THE support" claim.
    """
    hi, lo, c = high.tail(lookback), low.tail(lookback), float(close.iloc[-1])

    piv_hi = [
        hi.iloc[i] for i in range(k, len(hi) - k) if hi.iloc[i] == max(hi.iloc[i - k : i + k + 1])
    ]
    piv_lo = [
        lo.iloc[i] for i in range(k, len(lo) - k) if lo.iloc[i] == min(lo.iloc[i - k : i + k + 1])
    ]

    above = sorted({round(float(x), 2) for x in piv_hi if x > c})
    below = sorted({round(float(x), 2) for x in piv_lo if x < c}, reverse=True)
    return {
        "last_close": round(c, 2),
        "pivots_above": above[:5],
        "pivots_below": below[:5],
        "window_low": round(float(lo.min()), 2),
        "window_high": round(float(hi.max()), 2),
        "lookback": lookback,
    }


def relative_strength(
    px: pd.Series, bench: pd.Series, windows: dict[str, int] | None = None
) -> dict[str, float]:
    """Change in the price/benchmark ratio over each window. Facts, not a verdict."""
    windows = windows or {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
    df = pd.concat([px.rename("a"), bench.rename("b")], axis=1).dropna()
    if len(df) < 30:
        return {}
    ratio = df["a"] / df["b"]
    out = {}
    for label, days in windows.items():
        if len(df) > days:
            out[f"rs_{label}"] = float(ratio.iloc[-1] / ratio.iloc[-days - 1] - 1)
    return out


# --------------------------------------------------------------------- relative rotation
def _rrg_series(px: pd.Series, bench: pd.Series, window: int, momentum_window: int) -> pd.DataFrame:
    df = pd.concat([px.rename("p"), bench.rename("b")], axis=1).dropna()
    rs = 100.0 * df["p"] / df["b"]
    # RS-Ratio: rolling z-score of RS, recentred on 100 (JdK-style; exact method
    # is proprietary, this is the common transparent approximation).
    m, sd = rs.rolling(window).mean(), rs.rolling(window).std()
    rs_ratio = 100 + (rs - m) / sd
    # RS-Momentum: same transform applied to the rate of change of RS-Ratio.
    roc = rs_ratio / rs_ratio.shift(momentum_window) * 100 - 100
    mm, msd = roc.rolling(window).mean(), roc.rolling(window).std()
    rs_mom = 100 + (roc - mm) / msd
    return pd.DataFrame({"rs_ratio": rs_ratio, "rs_momentum": rs_mom}).dropna()


def _quadrant(x: float, y: float) -> str:
    """Which of the 4 RRG regions the (rs_ratio, rs_momentum) point sits in.

    Geometric fact given the two coordinates — the standard names for the
    quadrants, not a call to buy or sell.
    """
    if x >= 100 and y >= 100:
        return "leading"
    if x >= 100 and y < 100:
        return "weakening"
    if x < 100 and y < 100:
        return "lagging"
    return "improving"


def rrg_coordinates(
    px: pd.Series,
    bench: pd.Series,
    *,
    window: int = 63,
    momentum_window: int = 10,
    tail: int = 10,
) -> dict[str, object]:
    """Relative Rotation Graph coordinates of `px` against `bench`.

    Returns the latest (rs_ratio, rs_momentum), the quadrant that point falls in,
    and the last `tail` points so the caller can draw the rotation trail. All
    arithmetic — no opinion on what the rotation implies.
    """
    r = _rrg_series(px, bench, window, momentum_window)
    if r.empty:
        return {}
    last = r.iloc[-1]
    x, y = float(last["rs_ratio"]), float(last["rs_momentum"])
    trail = [
        {
            "date": str(idx.date()),
            "rs_ratio": round(float(row["rs_ratio"]), 3),
            "rs_momentum": round(float(row["rs_momentum"]), 3),
        }
        for idx, row in r.tail(tail).iterrows()
    ]
    return {
        "rs_ratio": round(x, 3),
        "rs_momentum": round(y, 3),
        "quadrant": _quadrant(x, y),
        "window": window,
        "momentum_window": momentum_window,
        "trail": trail,
    }


# --------------------------------------------------------------------- factor beta & macro decomposition
def factor_beta(
    y: pd.Series | pd.DataFrame,
    factor: pd.Series | pd.DataFrame,
    window: int = 252,
) -> float | None:
    """Univariate beta of `y` against `factor` over the trailing `window` trading days.

    Calculates Cov(R_y, R_factor) / Var(R_factor) on daily returns.
    Returns None if insufficient data or factor variance is zero.
    """
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    if isinstance(factor, pd.DataFrame):
        factor = factor.iloc[:, 0]

    y_ser = y.copy()
    f_ser = factor.copy()

    # Align tz-awareness
    y_tz = getattr(y_ser.index, "tz", None)
    f_tz = getattr(f_ser.index, "tz", None)
    if y_tz is not None and f_tz is None:
        y_ser.index = y_ser.index.tz_localize(None)
    elif y_tz is None and f_tz is not None:
        f_ser.index = f_ser.index.tz_localize(None)
    elif y_tz is not None and f_tz is not None and y_tz != f_tz:
        y_ser.index = y_ser.index.tz_convert(f_tz)

    df = pd.DataFrame({"y": y_ser, "f": f_ser}).dropna()
    if len(df) < min(window, 20):
        return None
    sub = df.tail(window + 1)
    ret = sub.pct_change().dropna()
    if len(ret) < 20:
        return None
    var_f = float(ret["f"].var())
    if var_f == 0 or np.isnan(var_f):
        return None
    cov = float(ret["y"].cov(ret["f"]))
    return round(cov / var_f, 4)


def macro_beta_decomposition(
    y: pd.Series | pd.DataFrame,
    factors: pd.DataFrame,
    window: int = 252,
    diff_cols: tuple[str, ...] = (),
) -> dict[str, float | None]:
    """Multivariate OLS of `y` daily returns on macro factor daily moves.

        R_y = alpha + sum(beta_k * X_k) + epsilon

    Factors in `diff_cols` are LEVELS whose change is the shock — yields quoted
    in percent (^TNX 4.2 = 4.20%) — and enter as first differences, so their
    beta is y's daily return per +1.00 move in the level (one percentage point
    for a yield). Other factors enter as daily % returns.

    Returns each factor's beta, `<factor>_tstat` (beta over its
    heteroskedasticity-robust HC1 standard error: how many standard errors it is
    from zero), and 'macro_r2'. All None when data are short, a factor is flat,
    or factors are collinear (no unique split of the beta). Numbers only.
    """
    cols = list(factors.columns)
    out: dict[str, float | None] = {c: None for c in cols}
    out.update({f"{c}_tstat": None for c in cols})
    out["macro_r2"] = None

    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]

    y_ser = y.copy()
    f_df = factors.copy()

    # Align tz-awareness
    y_tz = getattr(y_ser.index, "tz", None)
    f_tz = getattr(f_df.index, "tz", None)
    if y_tz is not None and f_tz is None:
        y_ser.index = y_ser.index.tz_localize(None)
    elif y_tz is None and f_tz is not None:
        f_df.index = f_df.index.tz_localize(None)
    elif y_tz is not None and f_tz is not None and y_tz != f_tz:
        y_ser.index = y_ser.index.tz_convert(f_tz)

    y_ser.name = "y"
    df = pd.concat([y_ser, f_df], axis=1).dropna()
    if len(df) < min(window, 30):
        return out

    sub = df.tail(window + 1)
    ret = sub.pct_change()
    for c in diff_cols:
        if c in ret.columns:
            ret[c] = sub[c].diff()
    ret = ret.dropna()
    if len(ret) < 30 or any(ret[c].var() == 0 for c in cols):
        return out

    y_arr = ret["y"].to_numpy()
    x = np.column_stack([np.ones(len(ret)), ret[cols].to_numpy()])
    n, k = x.shape
    if n <= k or np.linalg.matrix_rank(x) < k:
        return out

    coeffs, *_ = np.linalg.lstsq(x, y_arr, rcond=None)
    resid = y_arr - x @ coeffs
    xtx_inv = np.linalg.inv(x.T @ x)
    cov = xtx_inv @ (x.T * resid**2) @ x @ xtx_inv * n / (n - k)  # HC1
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    for i, c in enumerate(cols, start=1):
        out[c] = round(float(coeffs[i]), 4)
        out[f"{c}_tstat"] = round(float(coeffs[i] / se[i]), 2) if se[i] > 0 else None

    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))
    if ss_tot > 0:
        r2 = 1.0 - float(np.sum(resid**2)) / ss_tot
        out["macro_r2"] = round(max(0.0, min(1.0, r2)), 4)
    return out


# --------------------------------------------------------------------- leveraged / inverse ETFs
def letf_tracking(
    fund: pd.Series,
    underlying: pd.Series | None,
    leverage: float,
    windows: dict[str, int] | None = None,
    trading_days: int = TRADING_DAYS,
) -> dict[str, float | None]:
    """How a daily-reset fund's return compares with `leverage` x its underlying. Facts.

    Per window, three decimals that add up (vs_lx = path + cost):
      letf_vs_lx_<w>  fund return minus leverage x the underlying's return
      letf_path_<w>   ideal daily-reset return (prod of 1 + L x daily underlying
                      return, no costs) minus leverage x the underlying's return:
                      the volatility / path effect alone
      letf_cost_<w>   fund return minus that ideal: fees, swap financing, index
                      mismatch and tracking error together
    Plus, over the trailing `trading_days`:
      letf_beta_1y      OLS slope of the fund's daily return on the underlying's
      letf_var_drag_1y  -L(L-1)/2 x annualised variance of the underlying's daily
                        returns: the log return the daily reset gives up to
                        volatility per year. With no underlying, the fund's own
                        variance / L^2 stands in for it.
    A value is None when the common history is too short for its window.
    """
    windows = windows or {"3m": 63, "12m": 252}
    lev = float(leverage)
    out: dict[str, float | None] = {"letf_beta_1y": None, "letf_var_drag_1y": None}
    for label in windows:
        for kind in ("vs_lx", "path", "cost"):
            out[f"letf_{kind}_{label}"] = None
    if lev == 0:
        return out

    if underlying is None:
        r_f = fund.dropna().pct_change().dropna().tail(trading_days)
        if len(r_f) >= trading_days:
            var_u = float(r_f.var()) * trading_days / lev**2
            out["letf_var_drag_1y"] = round(-lev * (lev - 1) / 2 * var_u, 6)
        return out

    px = pd.DataFrame({"f": fund, "u": underlying}).dropna()
    ret = px.pct_change().dropna()
    year = ret.tail(trading_days)
    if len(year) >= trading_days:
        var_u = float(year["u"].var())
        if var_u > 0:
            out["letf_beta_1y"] = round(float(year["f"].cov(year["u"])) / var_u, 4)
            out["letf_var_drag_1y"] = round(-lev * (lev - 1) / 2 * var_u * trading_days, 6)
    for label, days in windows.items():
        if len(ret) < days:
            continue
        w = ret.tail(days)
        fund_ret = float((1 + w["f"]).prod() - 1)
        lx = lev * float((1 + w["u"]).prod() - 1)
        ideal = float((1 + lev * w["u"]).prod() - 1)
        out[f"letf_vs_lx_{label}"] = round(fund_ret - lx, 6)
        out[f"letf_path_{label}"] = round(ideal - lx, 6)
        out[f"letf_cost_{label}"] = round(fund_ret - ideal, 6)
    return out


# --------------------------------------------------------------------- co-movement
def return_correlation(
    closes: pd.DataFrame, window: int = TRADING_DAYS, min_periods: int = 126
) -> pd.DataFrame:
    """Pairwise correlation of daily returns over the last `window` bars. Fact.

    `closes` is wide (rows = dates, columns = tickers). Each pair uses the days both
    traded; a pair with fewer than `min_periods` shared days is NaN (a young fund).
    Rows and columns keep the input's column order.
    """
    r = closes.sort_index().dropna(how="all").pct_change(fill_method=None).iloc[1:]
    return r.tail(window).corr(min_periods=min_periods)


def nearest_by_correlation(corr: pd.DataFrame) -> pd.DataFrame:
    """For each ticker, the OTHER ticker with the highest return correlation, and its value.

    Columns `nearest_fund` and `nearest_fund_corr`; None / NaN when a ticker has no
    valid pair. Ties go to the first in column order. Fact.
    """
    rows = {}
    for t in corr.index:
        others = corr.loc[t].drop(labels=[t], errors="ignore").dropna()
        if others.empty:
            rows[t] = {"nearest_fund": None, "nearest_fund_corr": float("nan")}
        else:
            best = others.idxmax()
            rows[t] = {"nearest_fund": best, "nearest_fund_corr": float(others[best])}
    return pd.DataFrame.from_dict(rows, orient="index")
