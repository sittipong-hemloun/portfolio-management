"""Base rates: what happened next, historically, when a stated condition first held. Facts.

The analyst states a condition as rules on causal daily features (each uses only
data up to that day), e.g. ``close_vs_sma200<0, sma50_above_sma200==1``. Every
fund's history is scanned for the days the condition STARTS holding (it did not
hold the day before), at least `min_gap` bars apart so one episode counts once.
For each such event the forward returns over the given horizons are measured, and
the same horizons are measured from every day as an unconditional baseline.

This is the outside view, not a forecast and not a rule to act on:
  - funds that closed are missing (the watchlist is today's funds), so history
    is biased toward survivors;
  - events in different funds on the same dates move together (all semis break
    their SMA200 the same week), so `n_event_months` is the honest sample size;
  - forward windows overlap with each other for the baseline.

Features (all decimals except rsi14 and the 0/1 flag):
  close_vs_sma200, close_vs_sma50   close / SMA - 1
  drawdown_252d                     close / highest close of the last 252 bars - 1
  ret_21d, ret_63d                  trailing return over 21 / 63 bars
  rsi14                             Wilder RSI, 0-100
  sma50_above_sma200                1 when SMA50 > SMA200, else 0
"""

from __future__ import annotations

import operator
import re
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
from digest import frame_md  # noqa: E402

FEATURES = (
    "close_vs_sma200",
    "close_vs_sma50",
    "drawdown_252d",
    "ret_21d",
    "ret_63d",
    "rsi14",
    "sma50_above_sma200",
)
DEFAULT_HORIZONS: dict[str, int] = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
_OPS = {
    "<=": operator.le,
    ">=": operator.ge,
    "==": operator.eq,
    "<": operator.lt,
    ">": operator.gt,
}
_RULE = re.compile(r"^\s*([a-z0-9_]+)\s*(<=|>=|==|<|>)\s*(-?[0-9.]+)\s*$")


def parse_rules(text: str) -> list[tuple[str, str, float]]:
    """``"close_vs_sma200<0, ret_21d<=-0.15"`` -> [(feature, op, value), ...]; ANDed.

    Raises ValueError on an unknown feature, operator or number.
    """
    rules = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        m = _RULE.match(part)
        if not m:
            raise ValueError(f"expected FEATURE<op>NUMBER, got {part!r}")
        feat, op, value = m.group(1), m.group(2), float(m.group(3))
        if feat not in FEATURES:
            raise ValueError(f"unknown feature {feat!r}; one of {FEATURES}")
        rules.append((feat, op, value))
    if not rules:
        raise ValueError("no rules given")
    return rules


def features(close: pd.Series) -> pd.DataFrame:
    """Causal daily features of one close series (no value looks past its own day)."""
    c = close.dropna()
    sma50, sma200 = ta.sma(c, 50), ta.sma(c, 200)
    out = pd.DataFrame(index=c.index)
    out["close_vs_sma200"] = c / sma200 - 1
    out["close_vs_sma50"] = c / sma50 - 1
    out["drawdown_252d"] = c / c.rolling(252, min_periods=126).max() - 1
    out["ret_21d"] = c / c.shift(21) - 1
    out["ret_63d"] = c / c.shift(63) - 1
    out["rsi14"] = ta.rsi(c, 14)
    out["sma50_above_sma200"] = (sma50 > sma200).astype(float).where(sma200.notna())
    return out


def condition_mask(feat: pd.DataFrame, rules: list[tuple[str, str, float]]) -> pd.Series:
    """True on days every rule holds. A missing feature value never satisfies a rule."""
    mask = pd.Series(True, index=feat.index)
    for name, op, value in rules:
        col = feat[name]
        mask &= _OPS[op](col, value).fillna(False) & col.notna()
    return mask


def event_dates(mask: pd.Series, min_gap: int = 21) -> pd.DatetimeIndex:
    """Days the condition starts holding, at least `min_gap` bars after the last kept one."""
    starts = mask & ~mask.shift(1, fill_value=False)
    kept, last = [], None
    positions = np.flatnonzero(starts.to_numpy())
    for pos in positions:
        if last is None or pos - last >= min_gap:
            kept.append(pos)
            last = pos
    return mask.index[kept]


def forward_returns(
    close: pd.Series, dates: pd.DatetimeIndex, horizons: Mapping[str, int]
) -> pd.DataFrame:
    """Return from each date's close to `h` bars later; NaN where history runs out."""
    c = close.dropna()
    out = pd.DataFrame({"date": pd.DatetimeIndex(dates)})
    for label, h in horizons.items():
        out[f"ret_{label}"] = (c.shift(-h) / c - 1).reindex(out["date"]).to_numpy()
    return out


def _stats(values: pd.Series) -> dict:
    v = values.dropna()
    if v.empty:
        return {"n": 0}
    return {
        "n": len(v),
        "median": float(v.median()),
        "mean": float(v.mean()),
        "p25": float(v.quantile(0.25)),
        "p75": float(v.quantile(0.75)),
        "share_positive": float((v > 0).mean()),
        "worst": float(v.min()),
        "best": float(v.max()),
    }


def base_rates(
    closes: Mapping[str, pd.Series],
    rules: list[tuple[str, str, float]],
    horizons: Mapping[str, int] | None = None,
    min_gap: int = 21,
) -> dict:
    """Events, their forward-return summary, the all-days baseline and today's matches.

    Returns {"events", "summary", "baseline", "current", "n_event_months"}:
      events    one row per (ticker, date) with the features and ret_<horizon>
      summary   per horizon: n, median, mean, p25, p75, share_positive, worst, best
      baseline  the same statistics over every day of the same funds
      current   funds whose LAST bar meets the condition (with its features)
    """
    horizons = dict(horizons or DEFAULT_HORIZONS)
    ev_frames, base_frames, current = [], [], []
    for ticker, close in closes.items():
        c = close.dropna()
        if len(c) < 2:
            continue
        feat = features(c)
        mask = condition_mask(feat, rules)
        if mask.iloc[-1]:
            current.append(
                {"ticker": ticker, "date": c.index[-1].strftime("%Y-%m-%d"), **feat.iloc[-1]}
            )
        dates = event_dates(mask, min_gap)
        if len(dates):
            fr = forward_returns(c, dates, horizons)
            fr.insert(0, "ticker", ticker)
            ev_frames.append(fr.join(feat.loc[dates].reset_index(drop=True)))
        base_frames.append(forward_returns(c, c.index, horizons))
    events = pd.concat(ev_frames, ignore_index=True) if ev_frames else pd.DataFrame()
    base = pd.concat(base_frames, ignore_index=True) if base_frames else pd.DataFrame()

    def table(df: pd.DataFrame) -> pd.DataFrame:
        rows = {k: _stats(df[f"ret_{k}"]) if not df.empty else {"n": 0} for k in horizons}
        out = pd.DataFrame.from_dict(rows, orient="index").rename_axis("horizon")
        out["n"] = out["n"].astype(int)
        return out

    months = events["date"].dt.to_period("M").nunique() if not events.empty else 0
    return {
        "events": events,
        "summary": table(events),
        "baseline": table(base),
        "current": pd.DataFrame(current),
        "n_event_months": int(months),
    }


def base_rates_md(res: dict, rules_text: str, period: str, min_gap: int) -> str:
    ev, cur = res["events"], res["current"]
    lines = [
        f"# Base rates: `{rules_text}`",
        "",
        f"History: {period} of daily closes per fund (yfinance, auto-adjusted). An event "
        f"is a day the condition starts holding, at least {min_gap} bars after the previous "
        "one in that fund. Returns are decimals (0.12 = +12%).",
        "",
        f"- events: {len(ev)} in {ev['ticker'].nunique() if len(ev) else 0} funds, spread over "
        f"{res['n_event_months']} distinct months (the honest sample size: same-month events "
        "move together)",
        "",
        "## Forward returns after the event",
        "",
        frame_md(res["summary"]),
        "",
        "## Baseline: forward returns from every day (same funds)",
        "",
        frame_md(res["baseline"]),
        "",
        "## Funds meeting the condition on their last bar",
        "",
        frame_md(cur.set_index("ticker")) if len(cur) else "(none)",
        "",
        "Caveats: today's funds only (survivorship); thematic ETFs have short histories; "
        "events cluster in time; a base rate is the outside view, not a forecast.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    import collect
    from etf_universe import universe_tickers

    p = argparse.ArgumentParser(description="Historical base rates for a stated condition.")
    p.add_argument(
        "--when", required=True, help='rules ANDed, e.g. "close_vs_sma200<0,sma50_above_sma200==1"'
    )
    p.add_argument("--tickers", nargs="*", default=None, help="default = watchlist")
    p.add_argument("--period", default="10y", help="yfinance history per fund")
    p.add_argument("--min-gap", type=int, default=21, help="bars between events in one fund")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    p.add_argument("--stem", default=None, help="output path stem (default data/base_rates)")
    args = p.parse_args()

    rules = parse_rules(args.when)
    ticks = args.tickers or universe_tickers()
    px = collect._download(ticks, args.period)
    closes = {t: ta.as_of(df["Close"].dropna(), args.as_of) for t, df in px.items()}
    res = base_rates(closes, rules, min_gap=args.min_gap)

    stem = Path(args.stem or _ROOT / "data" / "base_rates")
    stem.parent.mkdir(parents=True, exist_ok=True)
    res["events"].to_csv(stem.with_name(stem.name + "_events.csv"), index=False)
    md = base_rates_md(res, args.when, args.period, args.min_gap)
    stem.with_suffix(".md").write_text(md)
    print(md)
