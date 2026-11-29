"""Signal test: did a pack fact rank this watchlist's forward returns in the past? Measurement.

On each observation day every fund's fact is computed from data up to that day
only, the funds are ranked on it, and that rank is compared with the rank of their
return over the next `bars` bars:

  ic      Spearman rank correlation between the fact and the forward return
          (+1 = the fact ordered the funds exactly as the future did, 0 = no relation)
  spread  mean forward return of the top third by the fact minus the bottom third

Observation days are exactly `bars` apart, so forward windows never overlap and
the t-statistics are not inflated by counting one move several times. That costs
sample size at long horizons: say `n_periods` when quoting a row.

It is evidence about a fact, not a trading rule:
  - today's funds only: closed funds are missing (survivorship), and thematic
    funds have short histories, so early periods rank fewer, older funds;
  - many facts x horizons are tested at once: among ~40 rows about two pass
    |t| > 2 by luck alone. Prefer rows that hold in BOTH halves of the history;
  - an ic of 0.05-0.10 tilts the odds, it does not call a winner;
  - facts without a history are not tested here: fundamentals and analyst
    estimates (yfinance keeps none) and the volume facts (OBV, CMF).

Signals carry the evidence pack's column names and definitions (a test checks each
against the function the pack uses), except that a fund is ranked on `ann_vol_1y`
only once it has a full year of bars.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
from digest import frame_md  # noqa: E402

SIGNALS: tuple[str, ...] = (
    "ret_1m",
    "ret_3m",
    "ret_6m",
    "ret_12m",
    "ret_12_1",
    "ret_12_1_over_vol",
    "fip_id_12_1",
    "close_over_sma50",
    "close_over_sma200",
    "dist_from_252d_high",
    "rsi14",
    "ann_vol_1y",
    "rrg_ratio",
    "rrg_momentum",
)
NOT_TESTED = (
    "fundamentals.csv (growth, margins, multiples, est_* revisions): no history to test on",
    "volume facts (obv_trend_*, cmf*, dollar volume)",
    "macro betas, RRG quadrant names, moving-average cross age",
)
DEFAULT_HORIZONS: dict[str, int] = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
PERIOD_COLS = ["date", "ic", "spread", "n_funds"]
Composite = Callable[[Mapping[str, pd.DataFrame]], pd.DataFrame]


def fund_signals(
    close: pd.Series,
    bench: pd.Series | None = None,
    *,
    lookback: int = 252,
    skip: int = 21,
    rrg_window: int = 63,
    rrg_momentum_window: int = 10,
) -> pd.DataFrame:
    """Daily value of every signal for one fund; each row uses bars up to its own day only."""
    c = close.dropna()
    r = c.pct_change()
    out = pd.DataFrame(index=c.index)
    for label, bars in ta.DEFAULT_RETURN_WINDOWS.items():
        if f"ret_{label}" in SIGNALS:
            out[f"ret_{label}"] = c / c.shift(bars) - 1
    formation = lookback - skip  # daily returns inside the 12-1 window
    out["ret_12_1"] = c.shift(skip) / c.shift(lookback) - 1
    vol = r.shift(skip).rolling(formation).std() * np.sqrt(ta.TRADING_DAYS)
    out["ret_12_1_over_vol"] = out["ret_12_1"] / vol.where(vol >= 1e-12)
    down = (r < 0).astype(float).where(r.notna())
    up = (r > 0).astype(float).where(r.notna())
    tilt = (down.rolling(formation).mean() - up.rolling(formation).mean()).shift(skip)
    out["fip_id_12_1"] = np.sign(out["ret_12_1"]) * tilt
    out["close_over_sma50"] = c / ta.sma(c, 50) - 1
    out["close_over_sma200"] = c / ta.sma(c, 200) - 1
    out["dist_from_252d_high"] = c / c.rolling(lookback, min_periods=1).max() - 1
    out["rsi14"] = ta.rsi(c, 14)
    out["ann_vol_1y"] = r.rolling(lookback - 1).std() * np.sqrt(ta.TRADING_DAYS)
    out["rrg_ratio"] = out["rrg_momentum"] = np.nan
    if bench is not None:
        rrg = ta._rrg_series(c, bench, rrg_window, rrg_momentum_window)
        out["rrg_ratio"] = rrg["rs_ratio"].reindex(c.index)
        out["rrg_momentum"] = rrg["rs_momentum"].reindex(c.index)
    return out[list(SIGNALS)]


def observation_dates(index: pd.DatetimeIndex, bars: int) -> pd.DatetimeIndex:
    """Every `bars`-th day from the first, keeping only days with `bars` bars after them."""
    last_start = len(index) - 1 - bars
    return index[[p for p in range(0, max(last_start, -1) + 1, bars)]]


def ic_series(
    signal: pd.DataFrame, closes: pd.DataFrame, bars: int, min_funds: int = 15
) -> pd.DataFrame:
    """Per observation day: rank IC, top-minus-bottom third spread, funds ranked.

    `signal` and `closes` are wide (days x funds). The forward return runs from the
    observation day's close to the close `bars` bars later. A day with fewer than
    `min_funds` funds holding both a signal and a forward return is skipped.
    """
    fwd = closes.shift(-bars) / closes - 1
    rows = []
    for day in observation_dates(closes.index, bars):
        if day not in signal.index:
            continue
        s, f = signal.loc[day].reindex(closes.columns), fwd.loc[day]
        ok = s.notna() & f.notna()
        if ok.sum() < min_funds or s[ok].nunique() < 2 or f[ok].nunique() < 2:
            continue
        s, f = s[ok].astype(float), f[ok].astype(float)
        pct = s.rank(pct=True)
        rows.append(
            {
                "date": day,
                "ic": float(s.rank().corr(f.rank())),
                "spread": float(f[pct > 2 / 3].mean() - f[pct <= 1 / 3].mean()),
                "n_funds": int(ok.sum()),
            }
        )
    return pd.DataFrame(rows, columns=PERIOD_COLS)


def _t_stat(x: pd.Series) -> float:
    sd = x.std(ddof=1) if len(x) > 1 else float("nan")
    return float(x.mean() / (sd / np.sqrt(len(x)))) if sd and sd > 0 else float("nan")


def summarise(per: pd.DataFrame) -> dict:
    """One signal at one horizon: means, t-statistics and the mean IC of each half."""
    n = len(per)
    if n == 0:
        return {"n_periods": 0}
    ic, spread = per["ic"].astype(float), per["spread"].astype(float)
    half = n // 2
    return {
        "n_periods": n,
        "first_date": pd.Timestamp(per["date"].iloc[0]).strftime("%Y-%m-%d"),
        "last_date": pd.Timestamp(per["date"].iloc[-1]).strftime("%Y-%m-%d"),
        "avg_funds": float(per["n_funds"].mean()),
        "mean_ic": float(ic.mean()),
        "t_ic": _t_stat(ic),
        "ic_pos_share": float((ic > 0).mean()),
        "ic_first_half": float(ic.iloc[:half].mean()) if half else float("nan"),
        "ic_second_half": float(ic.iloc[half:].mean()),
        "mean_spread": float(spread.mean()),
        "t_spread": _t_stat(spread),
    }


def signal_frames(
    closes: Mapping[str, pd.Series], benchmarks: Mapping[str, pd.Series] | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Wide closes (days x funds) and one wide frame per signal on the same days."""
    wide = pd.DataFrame({t: c.dropna() for t, c in closes.items()}).sort_index()
    per_fund = {t: fund_signals(wide[t], (benchmarks or {}).get(t)) for t in wide.columns}
    frames = {
        name: pd.DataFrame({t: sig[name] for t, sig in per_fund.items()}).reindex(wide.index)
        for name in SIGNALS
    }
    return wide, frames


def signal_test(
    closes: Mapping[str, pd.Series],
    benchmarks: Mapping[str, pd.Series] | None = None,
    horizons: Mapping[str, int] | None = None,
    min_funds: int = 15,
    extra: Mapping[str, Composite] | None = None,
) -> dict:
    """Every signal at every horizon. Returns {"summary", "periods", "n_funds", "start", "end"}.

    `benchmarks` maps a fund to its benchmark's closes (needed by the rrg signals).
    `extra` adds signals built from the wide signal frames, e.g. a composite.
    A signal that could not be scored on any day has no row.
    """
    horizons = dict(horizons or DEFAULT_HORIZONS)
    wide, frames = signal_frames(closes, benchmarks)
    for name, build in (extra or {}).items():
        frames[name] = build(frames)
    summary, periods = [], []
    for label, bars in horizons.items():
        for name, frame in frames.items():
            per = ic_series(frame, wide, bars, min_funds)
            if per.empty:
                continue
            summary.append({"signal": name, "horizon": label, **summarise(per)})
            periods.append(per.assign(signal=name, horizon=label))
    return {
        "summary": pd.DataFrame(summary),
        "periods": pd.concat(periods, ignore_index=True) if periods else pd.DataFrame(),
        "n_funds": wide.shape[1],
        "start": wide.index[0].strftime("%Y-%m-%d") if len(wide) else None,
        "end": wide.index[-1].strftime("%Y-%m-%d") if len(wide) else None,
    }


def signal_test_md(res: dict, period: str) -> str:
    table = res["summary"]
    lines = [
        "# Signal test: which pack facts ranked forward returns on this watchlist",
        "",
        f"History: {period} of daily closes (yfinance, auto-adjusted), {res['n_funds']} funds, "
        f"{res['start']} to {res['end']}. On each observation day funds are ranked on the "
        "fact as it stood that day and compared with their rank by return over the horizon. "
        "Observation days are one horizon apart, so windows do not overlap.",
        "",
        "- `mean_ic` — mean Spearman rank correlation, fact vs forward return (0 = no relation)",
        "- `t_ic` — its t-statistic over `n_periods` non-overlapping periods",
        "- `ic_pos_share` — share of periods with a positive ic",
        "- `ic_first_half` / `ic_second_half` — mean ic in each half of the history; "
        "a fact that works in one half only is suspect",
        "- `mean_spread` / `t_spread` — top third minus bottom third, mean forward return "
        "(decimal: 0.02 = 2 points over the horizon)",
        "- `avg_funds` — funds ranked per period",
        "",
    ]
    for label in dict.fromkeys(table["horizon"]) if len(table) else []:
        part = table[table["horizon"] == label].drop(columns=["horizon"])
        part = part.sort_values("t_ic", ascending=False).set_index("signal")
        lines += [f"## Forward {label}", "", frame_md(part), ""]
    lines += [
        "## Caveats",
        "",
        "- Survivorship: only funds that exist today; early periods rank fewer, older funds.",
        f"- {len(table)} rows were tested at once: about {max(round(len(table) * 0.05), 1)} "
        "pass |t| > 2 by luck alone. Lean on rows that hold in both halves.",
        "- An ic of 0.05-0.10 tilts the odds across many picks; it does not call one winner.",
        "- Past ranks carry no promise: momentum-type facts have had sharp reversals.",
        "",
        "## Not tested",
        "",
        *[f"- {item}" for item in NOT_TESTED],
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse

    import collect
    import runmeta
    from etf_universe import RUN_CONFIG, ranking_universe, universe_frame

    p = argparse.ArgumentParser(description="Which pack facts ranked forward returns (history).")
    p.add_argument("--tickers", nargs="*", default=None, help="default = ranking universe")
    p.add_argument("--period", default="max", help="yfinance history per fund")
    p.add_argument("--min-funds", type=int, default=15, help="funds needed to score a day")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    p.add_argument("--stem", default=None, help="output path stem (default data/signal_test)")
    args = p.parse_args()

    ticks = args.tickers or ranking_universe()
    meta = universe_frame()
    bench_of = {t: meta.loc[t, "benchmark"] for t in ticks if t in meta.index}
    px = collect._download(sorted(set(ticks) | set(bench_of.values())), args.period)
    close = collect.completed_closes(px, args.as_of)
    funds = {t: close[t] for t in ticks if t in close}
    benches = {t: close[b] for t, b in bench_of.items() if b in close and t in funds}

    import prior

    signs = prior.configured_signals(RUN_CONFIG)
    res = signal_test(
        funds,
        benches,
        min_funds=args.min_funds,
        extra={"prior": lambda frames: prior.composite(frames, signs)},
    )
    stem = Path(args.stem or _ROOT / "data" / "signal_test")
    stem.parent.mkdir(parents=True, exist_ok=True)
    res["summary"].to_csv(stem.with_suffix(".csv"), index=False)
    res["periods"].to_csv(stem.with_name(stem.name + "_periods.csv"), index=False)
    md = signal_test_md(res, args.period)
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(
        stem.with_suffix(".csv"),
        runmeta.run_meta(as_of=args.as_of, period=args.period, n_funds=res["n_funds"]),
    )
    print(md)
