"""Rule replay: what the owner's trend gate did to each fund's past, next to holding it. Measurement.

`make review` sells a held fund, or keeps a sleeve in cash, when the trend gate
fails: the close is at or below its SMA200, or SMA50 crossed under SMA200 within
`fresh_death_cross_days`. This module replays that one rule over each fund's own
history and puts it beside buy-and-hold on the same days:

  hold_*            the fund held throughout
  rule_*            the fund held only while the gate passed, cash (0%) otherwise
  cagr_diff         rule_cagr - hold_cagr (what the rule added or cost per year)
  rule_cagr_cash    the rule with idle cash earning a short rate (the CLI uses FRED's
                    effective fed funds rate); cagr_diff_cash = rule_cagr_cash - hold_cagr
  dd_diff           rule_max_dd - hold_max_dd (positive = a shallower worst drawdown)
  time_in_market    share of days held
  switches_per_year in/out changes: each one is a trade and a chance of a whipsaw

How the replay stays honest:
  - the verdict on a day uses bars up to that day only (a test compares it with
    `review.trend_gate` run on data truncated to that day);
  - the position changes `delay` bars AFTER the verdict's close (default 1), so
    the day that broke the trend is always suffered;
  - `schedule="weekly"` decides on the last bar of each week only, like the
    owner's weekly review; mid-week flips wait.

What it is not: the business gate is not replayed (fundamentals have no history),
neither are `wait_for` / `exit_if` levels, the cluster cap or replacements. Today's
funds only (survivorship). `rule_*` leaves idle cash at 0%; the `*_cash` columns pay
it a short rate, which is the most a cash balance could have earned: what a broker
pays on idle cash lies between the two. It answers one question: did stepping aside
below the SMA200 help on these funds?
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
from digest import frame_md  # noqa: E402

SCHEDULES = ("daily", "weekly")
REPLAY_COLS = [
    "start",
    "end",
    "years",
    "hold_cagr",
    "rule_cagr",
    "cagr_diff",
    "rule_cagr_cash",
    "cagr_diff_cash",
    "hold_max_dd",
    "rule_max_dd",
    "dd_diff",
    "hold_vol",
    "rule_vol",
    "time_in_market",
    "switches",
    "switches_per_year",
    "error",
]


def gate_passes(
    close: pd.Series, fresh_death_cross_days: int = 10, sma_window: int = 200, fast: int = 50
) -> pd.Series:
    """1.0 on days the trend gate passes, 0.0 on days it fails, NaN before the SMA exists.

    The same rule as `review.trend_status`: fail when the close is at or below the
    slow SMA, or when the last fast/slow cross was downward and at most
    `fresh_death_cross_days` sessions ago.
    """
    c = close.dropna()
    slow, quick = ta.sma(c, sma_window), ta.sma(c, fast)
    ready = slow.notna()
    sign = np.sign(quick - slow).where(ready)
    flipped = (sign != sign.shift(1)) & ready & ready.shift(1, fill_value=False)
    pos = pd.Series(np.arange(len(c)), index=c.index, dtype=float)
    last_flip = pos.where(flipped).ffill()
    flip_sign = sign.where(flipped).ffill()
    fresh_death = (flip_sign <= 0) & ((pos - last_flip) <= fresh_death_cross_days)
    passes = (c > slow) & ~fresh_death.fillna(False)
    return passes.astype(float).where(ready)


def decisions(passes: pd.Series, schedule: str = "daily") -> pd.Series:
    """The verdict the owner acts on each day: every day's own, or the last week-end's."""
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if schedule == "daily":
        return passes
    week = passes.index.to_period("W-FRI")
    is_last = pd.Series(week, index=passes.index) != pd.Series(week, index=passes.index).shift(-1)
    return passes.where(is_last).ffill()


def effective_position(decided: pd.Series, delay: int = 1) -> pd.Series:
    """The position earning each day's return: the verdict of `delay` + 1 bars earlier.

    A verdict uses its own day's close, so it can first be traded at that close
    (`delay=0`) and first earns the NEXT day's return; `delay=1` trades one close later.
    """
    return decided.shift(1 + delay)


def _curve_stats(returns: pd.Series, years: float) -> tuple[float, float, float]:
    """(cagr, annualised vol, max drawdown) of a daily return series."""
    equity = (1 + returns).cumprod()
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan")
    vol = float(returns.std() * np.sqrt(ta.TRADING_DAYS))
    max_dd = float((equity / equity.cummax().clip(lower=1.0) - 1).min())
    return cagr, vol, max_dd


def replay(
    close: pd.Series,
    passes: pd.Series,
    delay: int = 1,
    schedule: str = "daily",
    cost_bps: float = 0.0,
    sma_window: int = 200,
    cash_rate: pd.Series | None = None,
) -> dict:
    """One fund: the gate rule next to holding, over the days the rule has a position.

    `cost_bps` is charged on the account each time the position switches. `cash_rate`
    is a yearly rate as a decimal by date (0.043 = 4.3%); with it the `*_cash` figures
    pay that rate on days out of the market, using the rate known the day before and
    carrying the last one forward. Returns {"error": ...} when the history is too
    short for the gate to be defined.
    """
    c = close.dropna()
    position = effective_position(decisions(passes.reindex(c.index), schedule), delay)
    live = position.notna()
    if not live.any():
        return {"error": f"fewer_than_{sma_window}_bars"}
    position = position[live]
    r = c.pct_change()[live]
    switched = position.diff().abs().fillna(0.0)
    rule_r = position * r - switched * cost_bps / 1e4
    years = (position.index[-1] - position.index[0]).days / 365.25
    hold_cagr, hold_vol, hold_dd = _curve_stats(r, years)
    rule_cagr, rule_vol, rule_dd = _curve_stats(rule_r, years)
    n_switch = int(switched.sum())
    cash_cagr = float("nan")
    if cash_rate is not None:
        known = cash_rate.reindex(cash_rate.index.union(c.index)).ffill().reindex(c.index)
        per_day = known.shift(1).fillna(0.0) / ta.TRADING_DAYS
        cash_cagr, _, _ = _curve_stats(rule_r + (1 - position) * per_day[live], years)
    return {
        "start": position.index[0].strftime("%Y-%m-%d"),
        "end": position.index[-1].strftime("%Y-%m-%d"),
        "years": float(years),
        "hold_cagr": hold_cagr,
        "rule_cagr": rule_cagr,
        "cagr_diff": rule_cagr - hold_cagr,
        "rule_cagr_cash": cash_cagr,
        "cagr_diff_cash": cash_cagr - hold_cagr,
        "hold_max_dd": hold_dd,
        "rule_max_dd": rule_dd,
        "dd_diff": rule_dd - hold_dd,
        "hold_vol": hold_vol,
        "rule_vol": rule_vol,
        "time_in_market": float(position.mean()),
        "switches": n_switch,
        "switches_per_year": float(n_switch / years) if years > 0 else float("nan"),
    }


def rule_replay(
    closes: Mapping[str, pd.Series],
    fresh_death_cross_days: int = 10,
    delay: int = 1,
    schedule: str = "daily",
    cost_bps: float = 0.0,
    cash_rate: pd.Series | None = None,
) -> pd.DataFrame:
    """One row per fund, in the given order. A fund with too little history has `error`."""
    rows = []
    for ticker, close in closes.items():
        passes = gate_passes(close, fresh_death_cross_days)
        res = replay(close, passes, delay, schedule, cost_bps, cash_rate=cash_rate)
        rows.append({"ticker": ticker, **res})
    return pd.DataFrame(rows, columns=["ticker", *REPLAY_COLS]).set_index("ticker")


def summary(table: pd.DataFrame) -> dict:
    """Across the funds that could be replayed: medians and how often the rule helped."""
    ok = table[table["error"].isna()] if "error" in table else table
    if ok.empty:
        return {"n_funds": 0}
    cash = {}
    if "cagr_diff_cash" in ok and ok["cagr_diff_cash"].notna().any():
        cash = {
            "median_cagr_diff_cash": float(ok["cagr_diff_cash"].median()),
            "share_cagr_higher_cash": float((ok["cagr_diff_cash"].dropna() > 0).mean()),
        }
    return {
        **cash,
        "n_funds": len(ok),
        "median_years": float(ok["years"].median()),
        "median_cagr_diff": float(ok["cagr_diff"].median()),
        "share_cagr_higher": float((ok["cagr_diff"] > 0).mean()),
        "median_dd_diff": float(ok["dd_diff"].median()),
        "share_dd_shallower": float((ok["dd_diff"] > 0).mean()),
        "median_time_in_market": float(ok["time_in_market"].median()),
        "median_switches_per_year": float(ok["switches_per_year"].median()),
    }


def rule_replay_md(
    table: pd.DataFrame,
    schedule: str,
    delay: int,
    cost_bps: float,
    fresh_death_cross_days: int,
    held: list[str] | None = None,
    cash_label: str | None = None,
) -> str:
    s = summary(table)
    with_cash = "median_cagr_diff_cash" in s
    cash_label = cash_label or "a short rate"
    hidden = ["error"] if with_cash else ["error", "rule_cagr_cash", "cagr_diff_cash"]
    lines = [
        "# Rule replay: the trend gate next to holding",
        "",
        f"Rule: hold a fund only while its close is above its SMA200 and no death cross "
        f"is within {fresh_death_cross_days} sessions (the trend gate of `make review`); "
        f"cash otherwise. Decisions: {schedule}. The position changes {delay} bar(s) after "
        f"the verdict's close; {cost_bps:g} bp charged per switch. Decimals: 0.12 = 12%.",
        "",
        "- `cagr_diff` — rule minus hold, per year (negative = the rule cost return)",
        *(
            [
                f"- `cagr_diff_cash` — the same with idle cash earning {cash_label} (`rule_cagr_cash`)"
            ]
            if with_cash
            else []
        ),
        "- `dd_diff` — rule minus hold, worst drawdown (positive = shallower with the rule)",
        "- `time_in_market` — share of days held; `switches_per_year` — trades the rule asked for",
        "",
    ]
    if s["n_funds"]:
        lines += [
            f"## Across {s['n_funds']} funds (median history {s['median_years']:.1f} years)",
            "",
            f"- return: the rule beat holding in {s['share_cagr_higher']:.0%} of funds; "
            f"median difference {s['median_cagr_diff']:+.1%} a year",
            *(
                [
                    f"- with idle cash earning {cash_label}: the rule beat holding in "
                    f"{s['share_cagr_higher_cash']:.0%} of funds; median difference "
                    f"{s['median_cagr_diff_cash']:+.1%} a year"
                ]
                if with_cash
                else []
            ),
            f"- worst drawdown: shallower with the rule in {s['share_dd_shallower']:.0%} of "
            f"funds; median difference {s['median_dd_diff']:+.1%}",
            f"- median time in market {s['median_time_in_market']:.0%}; "
            f"median {s['median_switches_per_year']:.1f} switches a year",
            "",
        ]
    if held:
        rows = table.loc[[t for t in held if t in table.index]]
        if len(rows):
            lines += ["## Funds in holdings.yaml", "", frame_md(rows.drop(columns=hidden)), ""]
    cols = [c for c in REPLAY_COLS if c not in hidden or (c == "error" and table[c].notna().any())]
    lines += ["## Every fund", "", frame_md(table[cols]), ""]
    lines += [
        "## What this does not show",
        "",
        "- The business gate is not replayed: fundamentals and estimates have no history here.",
        "- `wait_for` / `exit_if` levels, the cluster cap and replacements are not replayed.",
        "- Survivorship: only funds that exist today.",
        (
            f"- `rule_cagr` leaves idle cash at 0%; `rule_cagr_cash` pays it {cash_label}. "
            "What a broker pays on idle cash lies between the two."
            if with_cash
            else "- Cash earns 0% here; a T-bill would have favoured the rule in high-rate years."
        ),
        "- One rule, one set of parameters, one history: a result, not a promise.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse

    import collect
    import holdings
    import review
    import runmeta
    from etf_universe import ranking_universe

    p = argparse.ArgumentParser(description="Replay the trend gate of make review on history.")
    p.add_argument("--tickers", nargs="*", default=None, help="default = ranking universe + held")
    p.add_argument("--period", default="max", help="yfinance history per fund")
    p.add_argument("--schedule", default="weekly", choices=SCHEDULES, help="when verdicts are read")
    p.add_argument("--delay", type=int, default=1, help="bars between the verdict and the trade")
    p.add_argument("--cost-bps", type=float, default=5.0, help="cost per switch, basis points")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    p.add_argument("--stem", default=None, help="output path stem (default data/rule_replay)")
    p.add_argument(
        "--cash-series",
        default="DFF",
        help="FRED series paid on idle cash in the *_cash columns ('' = none; default DFF)",
    )
    args = p.parse_args()

    rules = review.load_target().rules
    held = [
        str(t) for t in holdings.positions_frame(holdings.load_holdings(allow_empty=True)).index
    ]
    ticks = args.tickers or list(dict.fromkeys([*ranking_universe(), *held]))
    px = collect._download(sorted(ticks), args.period)
    done = collect.completed_closes(px, args.as_of)
    closes = {t: done[t] for t in ticks if t in done}
    cash_rate = None
    if args.cash_series:
        import fred

        try:  # percent a year -> decimal; without it the *_cash columns stay empty
            cash_rate = fred.fetch_fred_series(args.cash_series, as_of=args.as_of).dropna() / 100
        except Exception as exc:
            print(f"cash rate {args.cash_series} unavailable ({exc}): *_cash columns left empty")
        if cash_rate is not None and cash_rate.empty:
            cash_rate = None
    table = rule_replay(
        closes,
        rules.fresh_death_cross_days,
        args.delay,
        args.schedule,
        args.cost_bps,
        cash_rate=cash_rate,
    )
    # review reads data/rule_replay.csv as today's record: a point-in-time replay goes elsewhere
    name = "rule_replay" if args.as_of is None else f"rule_replay_asof_{args.as_of}"
    stem = Path(args.stem or _ROOT / "data" / name)
    stem.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(stem.with_suffix(".csv"))
    md = rule_replay_md(
        table,
        args.schedule,
        args.delay,
        args.cost_bps,
        rules.fresh_death_cross_days,
        held,
        cash_label=f"FRED {args.cash_series}"
        + (" (the effective fed funds rate)" if args.cash_series == "DFF" else ""),
    )
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(
        stem.with_suffix(".csv"),
        runmeta.run_meta(as_of=args.as_of, schedule=args.schedule, delay=args.delay),
    )
    print(md)
