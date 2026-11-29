"""Business test: did funds whose holdings grew revenue faster go on to do better? Measurement.

The business gate of `make review` reads the consensus revenue growth of what a fund
owns. No free source keeps a history of consensus, so the gate itself cannot be
replayed. This module tests the nearest thing that does have a point-in-time history,
all of it from SEC filings:

  holdings    each fund's N-PORT filings since 2019 (`edgar.holdings_history`), each
              used from the day it was filed
  revenue     each holding's reported quarterly revenue (`xbrl`), each figure used from
              the day its 10-Q / 10-K was due
  growth_wt   weight-averaged year-on-year revenue growth of the holdings read
  growth_med  the weighted median of the same (one company cannot move it)
  growth_chg  growth_wt minus its value `CHANGE_MONTHS` month-ends earlier

and asks two questions of the funds' forward returns:
  1. ranking: the rank IC across the ranking universe on non-overlapping windows, the
     same arithmetic as `make signal-test`;
  2. the gate as a rule: funds above a threshold (`min_growth`, `slow_growth` of
     target.yaml) next to the funds at or below it.

What it is not, and must be said when quoting:
  - TRAILING reported growth, not the consensus the live gate reads, and a plain
    weighted mean, not the owned-sales look-through (that needs a price-to-sales history);
  - US GAAP filers with a US ticker only: foreign holdings are not covered, and a fund
    is scored only when `min_cov` of the weight read is;
  - today's funds only (survivorship), and a company since delisted maps to no ticker,
    so early years are covered less;
  - about seven years: a few dozen independent quarters at most. A result, not a law.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import signal_test as st  # noqa: E402
from digest import frame_md  # noqa: E402
from fund_holdings import root  # noqa: E402

TOP_N = 25  # holdings read per filing: the depth of the live look-through
MIN_COV = 0.5  # weight of those holdings that must have a growth figure
CLIP = (-0.9, 3.0)  # year-on-year growth is cut to this range: a tiny base is not a signal
STALE_DAYS = 200  # a growth figure older than this no longer describes the company
HOLDINGS_STALE_DAYS = 250  # a filing whose report date is older than this is not used
CHANGE_MONTHS = 6
MIN_SIDE = 3  # funds needed on each side of a threshold
SIGNALS = ("growth_wt", "growth_med", "growth_chg")
GATE_SIGNAL = "growth_wt"
DEFAULT_HORIZONS = {"1m": 21, "3m": 63, "6m": 126}
GATE_COLS = ["date", "above", "below", "diff", "n_above", "n_below"]


def cik_by_symbol(company_tickers: Mapping) -> dict[str, int]:
    """Symbol root -> CIK from SEC's company_tickers.json. The first listing of a root wins
    (the file runs from the largest company down, so that is the main share class)."""
    out: dict[str, int] = {}
    for row in company_tickers.values():
        try:
            out.setdefault(root(row["ticker"]), int(row["cik_str"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="stable")
    share = np.cumsum(weights[order]) / weights.sum()
    return float(values[order][np.searchsorted(share, 0.5)])


def fund_growth(
    holdings: list[dict],
    cik_of: Mapping[str, int | None],
    growth: Mapping[int, float],
    clip: tuple[float, float] = CLIP,
    min_cov: float = MIN_COV,
) -> dict:
    """One fund on one day: weighted mean and median growth of its holdings, and what was read.

    `cov` is the weight with a growth figure over the weight of `holdings`; below
    `min_cov` the two growth figures are NaN (unknown, not zero).
    """
    total = sum(float(h["weight"]) for h in holdings)
    seen = []
    for h in holdings:
        cik = cik_of.get(h.get("cusip") or "")
        g = growth.get(cik) if cik is not None else None
        if g is not None and np.isfinite(g):
            seen.append((float(h["weight"]), float(np.clip(g, *clip))))
    covered = sum(w for w, _ in seen)
    out = {
        "growth_wt": float("nan"),
        "growth_med": float("nan"),
        "cov": covered / total if total else 0.0,
        "n": len(seen),
    }
    if seen and out["cov"] >= min_cov:
        w, g = (np.array(x) for x in zip(*seen, strict=True))
        out["growth_wt"] = float((w * g).sum() / w.sum())
        out["growth_med"] = _weighted_median(g, w)
    return out


def growth_on(
    table: pd.DataFrame, day: pd.Timestamp, stale_days: int = STALE_DAYS, key: str = "cik"
) -> dict:
    """{key value: growth} as it could be known on `day`: each company's latest quarter
    already due (`available` <= day) and not older than `stale_days`. `key` names the
    company column (`cik` for SEC data, cast to int; anything else is kept as is)."""
    ok = table[(table["available"] <= day) & (table["end"] >= day - pd.Timedelta(days=stale_days))]
    last = ok.sort_values("end").drop_duplicates(key, keep="last")
    keys = last[key].astype(int) if key == "cik" else last[key]
    return dict(zip(keys, last["growth"].astype(float), strict=True))


def holdings_on(
    history: list[dict] | None, day: pd.Timestamp, stale_days: int = HOLDINGS_STALE_DAYS
) -> list[dict] | None:
    """The holdings of the latest filing made on or before `day`, or None (none yet, or too old)."""
    made = [h for h in history or [] if pd.Timestamp(h["filed"]) <= day]
    if not made:
        return None
    last = max(made, key=lambda h: h["filed"])
    if (day - pd.Timestamp(last["report_date"])).days > stale_days:
        return None
    return last["holdings"]


def growth_change(growth_wt: pd.DataFrame, months: int = CHANGE_MONTHS) -> pd.DataFrame:
    """Growth now minus growth `months` rows (month-ends) earlier: is it speeding up?"""
    return growth_wt - growth_wt.shift(months)


def metric_panel(
    histories: Mapping[str, list[dict] | None],
    cik_of: Mapping[str, Any],
    growth: pd.DataFrame,
    dates: pd.DatetimeIndex,
    top_n: int = TOP_N,
    min_cov: float = MIN_COV,
    stale_days: int = STALE_DAYS,
    key: str = "cik",
) -> dict[str, pd.DataFrame]:
    """growth_wt, growth_med, growth_chg, cov and n as frames of dates x funds, point-in-time.

    On each date a fund is described by its latest filing already made and each
    holding by its latest revenue already due. A fund with no usable filing is NaN.
    `cik_of` maps a CUSIP to the company key named by `key` (a CIK, or a ticker symbol).
    """
    funds = list(histories)
    cells: dict[str, dict] = {k: {} for k in ("growth_wt", "growth_med", "cov", "n")}
    for day in dates:
        known = growth_on(growth, day, stale_days, key)
        for fund in funds:
            held = holdings_on(histories[fund], day)
            if held is None:
                continue
            res = fund_growth(held[:top_n], cik_of, known, min_cov=min_cov)
            for k in cells:
                cells[k][(day, fund)] = res[k]
    panel = {}
    for k, values in cells.items():
        frame = pd.DataFrame(np.nan, index=dates, columns=funds)
        for (day, fund), v in values.items():
            frame.at[day, fund] = v
        panel[k] = frame
    panel["growth_chg"] = growth_change(panel["growth_wt"])
    return panel


def trailing_inputs(
    histories: Mapping[str, list[dict]], cusips: list[str]
) -> tuple[dict[str, str | None], dict[str, int | None], pd.DataFrame]:
    """(tickers, cik_of, growth): CUSIP -> ticker (OpenFIGI), CUSIP -> CIK, and the XBRL
    year-on-year growth table. The network steps `make business-test` runs, in a function
    so `consensus_test` can reuse them. `histories` is accepted for the caller's symmetry
    and not read."""
    import edgar
    import openfigi
    import xbrl

    tickers = openfigi.lookup([("cusip", c) for c in cusips])
    symbols = cik_by_symbol(edgar.company_tickers() or {})
    cik_of = {c: symbols.get(root(t)) for c, t in tickers.items() if t}
    wanted = {c for c in cik_of.values() if c is not None}
    growth = xbrl.yoy_growth(xbrl.quarterly_revenue(xbrl.load_frames(), ciks=wanted))
    return tickers, cik_of, growth


def gate_split(
    signal: pd.DataFrame,
    closes: pd.DataFrame,
    bars: int,
    threshold: float,
    min_side: int = MIN_SIDE,
) -> pd.DataFrame:
    """Per observation day: mean forward return of funds above `threshold` and of the rest.

    Same days and forward return as `signal_test.ic_series`. A day with fewer than
    `min_side` funds on either side is skipped.
    """
    fwd = closes.shift(-bars) / closes - 1
    rows = []
    for day in st.observation_dates(closes.index, bars):
        if day not in signal.index:
            continue
        s, f = signal.loc[day].reindex(closes.columns), fwd.loc[day]
        ok = s.notna() & f.notna()
        above, below = f[ok & (s > threshold)], f[ok & (s <= threshold)]
        if len(above) < min_side or len(below) < min_side:
            continue
        rows.append(
            {
                "date": day,
                "above": float(above.mean()),
                "below": float(below.mean()),
                "diff": float(above.mean() - below.mean()),
                "n_above": len(above),
                "n_below": len(below),
            }
        )
    return pd.DataFrame(rows, columns=GATE_COLS)


def business_test(
    panel: Mapping[str, pd.DataFrame],
    closes: pd.DataFrame,
    horizons: Mapping[str, int] | None = None,
    min_funds: int = 15,
    thresholds: Mapping[str, float] | None = None,
    signals: tuple[str, ...] = SIGNALS,
    gate_signal: str = GATE_SIGNAL,
) -> dict:
    """Rank IC of each signal and the above / below split of each threshold, per horizon.

    `panel` frames are carried forward onto the trading days of `closes`, so a day
    uses the last figure computed on or before it. Returns {"summary", "periods",
    "gate", "gate_periods"}.
    """
    horizons = dict(horizons or DEFAULT_HORIZONS)
    daily = {
        k: v.sort_index().reindex(closes.index, method="ffill")
        for k, v in panel.items()
        if k in signals
    }
    summary, periods, gate, gate_periods = [], [], [], []
    for label, bars in horizons.items():
        for name, frame in daily.items():
            per = st.ic_series(frame, closes, bars, min_funds)
            if per.empty:
                continue
            summary.append({"signal": name, "horizon": label, **st.summarise(per)})
            periods.append(per.assign(signal=name, horizon=label))
        for rule, level in (thresholds or {}).items():
            if gate_signal not in daily:
                continue
            per = gate_split(daily[gate_signal], closes, bars, level)
            if per.empty:
                continue
            diff = per["diff"].astype(float)
            gate.append(
                {
                    "rule": rule,
                    "threshold": level,
                    "horizon": label,
                    "n_periods": len(per),
                    "mean_above": float(per["above"].mean()),
                    "mean_below": float(per["below"].mean()),
                    "mean_diff": float(diff.mean()),
                    "t_diff": st._t_stat(diff),
                    "diff_pos_share": float((diff > 0).mean()),
                    "avg_above": float(per["n_above"].mean()),
                    "avg_below": float(per["n_below"].mean()),
                }
            )
            gate_periods.append(per.assign(rule=rule, horizon=label))
    return {
        "summary": pd.DataFrame(summary),
        "periods": pd.concat(periods, ignore_index=True) if periods else pd.DataFrame(),
        "gate": pd.DataFrame(gate),
        "gate_periods": pd.concat(gate_periods, ignore_index=True)
        if gate_periods
        else pd.DataFrame(),
    }


def business_test_md(res: dict, info: Mapping) -> str:
    """The report. `info` carries what was read: funds, first / last date, and optional
    filings, mapped_share, cov_median."""
    lines = [
        "# Business test: revenue growth of the holdings against the fund's next return",
        "",
        f"{info.get('funds')} funds, {info.get('first')} to {info.get('last')}. Each fund is "
        "described on each day by its latest SEC N-PORT already filed, each holding by its "
        "latest quarterly revenue already due (SEC XBRL), so no later figure is used. "
        "Decimals: 0.12 = 12%.",
        "",
        "- `growth_wt` — weight-averaged year-on-year revenue growth of the holdings read "
        f"(top {TOP_N}); `growth_med` — its weighted median; `growth_chg` — growth_wt minus "
        f"its value {CHANGE_MONTHS} months earlier",
        "- `mean_ic` — average rank correlation between the signal and the forward return "
        "across funds (above 0 = faster growth went with a better return); `t_ic` above about "
        "2 is unlikely to be chance; `ic_first_half` / `ic_second_half` should agree",
        "- `mean_spread` — forward return of the top third minus the bottom third",
        "",
    ]
    extra = [
        f"filings read: {info['filings']}" if info.get("filings") else None,
        f"holdings mapped to a company with revenue history: {info['mapped_share']:.0%}"
        if info.get("mapped_share") is not None
        else None,
        f"median weight covered where a fund is scored: {info['cov_median']:.0%}"
        if info.get("cov_median") is not None
        else None,
    ]
    extra = [x for x in extra if x]
    if extra:
        lines += ["Coverage: " + "; ".join(extra) + ".", ""]
    lines += ["## 1. Does it rank funds?", ""]
    if len(res["summary"]):
        lines += [frame_md(res["summary"].set_index("signal"), digits=3), ""]
    else:
        lines += ["No day had enough funds with a figure.", ""]
    lines += [
        "## 2. As a gate: funds above the threshold next to the rest",
        "",
        "`mean_diff` = mean forward return above the threshold minus at or below it "
        f"(`{GATE_SIGNAL}`); `avg_above` / `avg_below` = funds on each side.",
        "",
    ]
    if len(res["gate"]):
        lines += [frame_md(res["gate"].set_index("rule"), digits=3), ""]
    else:
        lines += ["No day had enough funds on both sides of a threshold.", ""]
    lines += [
        "## What this does not show",
        "",
        "- The live gate reads analysts' consensus for next year; this is TRAILING reported "
        "growth. No free source keeps a history of consensus.",
        "- A plain weighted mean, not the owned-sales look-through of the pack (that needs "
        "a history of price-to-sales).",
        "- US GAAP filers with a US ticker only. Foreign holdings are not covered; a fund "
        f"is scored only when {MIN_COV:.0%} of the weight read is.",
        "- Survivorship: today's funds only, and a company since delisted maps to no "
        "ticker, so the early years are covered less.",
        "- Revenue values are the latest filed (restatements included) and their dates are "
        "filing deadlines, not actual filing dates.",
        "- About seven years of history: few independent periods, several signals and "
        "horizons tried. A result, not a law.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse

    import analytics as ta
    import collect
    import edgar
    import review
    import runmeta
    from etf_universe import ranking_universe

    p = argparse.ArgumentParser(description="Point-in-time test of the business layer (SEC data).")
    p.add_argument("--tickers", nargs="*", default=None, help="default = ranking universe")
    p.add_argument("--min-funds", type=int, default=15, help="funds needed to score a day")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    p.add_argument("--stem", default=None, help="output path stem (default data/business_test)")
    args = p.parse_args()

    rules = review.load_target().rules
    ticks = args.tickers or ranking_universe()
    histories = {t: edgar.holdings_history(t) for t in ticks}
    used = {t: h for t, h in histories.items() if h}
    if not used:
        sys.exit("no filing history: set SEC_EDGAR_CONTACT in .env (see .env.example)")
    cusips = sorted(
        {x["cusip"] for h in used.values() for f in h for x in f["holdings"][:TOP_N] if x["cusip"]}
    )
    _, cik_of, growth = trailing_inputs(used, cusips)
    with_history = set(growth["cik"])

    first = min(pd.Timestamp(h[0]["filed"]) for h in used.values())
    last = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.today().normalize()
    dates = pd.date_range(first, last, freq="ME")
    panel = metric_panel(used, cik_of, growth, dates, min_cov=rules.min_coverage)

    px = collect._download(sorted(used), "max")
    done = collect.completed_closes(px, args.as_of)
    closes = pd.DataFrame({t: done[t] for t in used if t in done}).sort_index().loc[dates[0] :]
    res = business_test(
        panel,
        closes,
        min_funds=args.min_funds,
        thresholds={"min_growth": rules.min_growth, "slow_growth": rules.slow_growth},
    )
    scored = panel["cov"].where(panel["growth_wt"].notna())
    info = {
        "funds": len(used),
        "first": f"{dates[0]:%Y-%m-%d}",
        "last": f"{closes.index[-1]:%Y-%m-%d}",
        "filings": sum(len(h) for h in used.values()),
        "mapped_share": sum(1 for c in cusips if cik_of.get(c) in with_history) / len(cusips),
        "cov_median": float(scored.stack().median()) if scored.notna().any().any() else None,
    }
    stem = Path(args.stem or _ROOT / "data" / "business_test")
    stem.parent.mkdir(parents=True, exist_ok=True)
    res["summary"].to_csv(stem.with_suffix(".csv"), index=False)
    res["gate"].to_csv(stem.with_name(stem.name + "_gate.csv"), index=False)
    res["periods"].to_csv(stem.with_name(stem.name + "_periods.csv"), index=False)
    panel["growth_wt"].to_csv(stem.with_name(stem.name + "_growth_wt.csv"))
    panel["cov"].to_csv(stem.with_name(stem.name + "_cov.csv"))
    md = business_test_md(res, info)
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(
        stem.with_suffix(".csv"), runmeta.run_meta(as_of=args.as_of, n_funds=len(used))
    )
    print(md)
