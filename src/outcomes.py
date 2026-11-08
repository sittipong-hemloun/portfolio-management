"""What happened after each recorded pick: realised returns and level breaches. Facts.

A REPORT's picks are recorded by the analyst in `analysis/runs/<date>/picks.json`
(schema below). This module only measures what prices did afterwards. It never
grades the analyst, averages a hit rate or ranks picks; reading the table is a job
for the conversation. Rows keep the ledger's order (run date, then the file's order).

picks.json:
    {
      "run_date": "2026-10-19",            # the pack folder the REPORT lives in
      "base_date": "2026-10-16",           # the close the REPORT quoted prices at
      "source": "REPORT.md",
      "picks": [
        {"ticker": "SMH", "rank": 1,        # the REPORT's own order, recorded as data
         "base_close": 539.79,              # price as quoted in the REPORT
         "upside": [0.10, 0.25],            # the REPORT's range, decimals (optional)
         "horizon_months": [6, 12],         # optional
         "levels": [                        # optional; long picks: breached at or below
           {"label": "stop", "price": 470.55, "basis": "close"},
           {"label": "invalidation", "price": 51.29, "basis": "weekly_close"}],
         "benchmark": "XLK",                # optional; default = watchlist benchmark
         "note": "..."}],
      "considered": ["SOXX", "DRAM"]        # optional: compared and passed over
    }

Returns use auto-adjusted closes (distributions included); level breaches use raw
closes, because the levels were written as raw prices. A weekly-close level is
checked on each week's last bar; at the data end a week whose last bar is before
Friday is treated as still open and skipped.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import runmeta  # noqa: E402
import yfretry  # noqa: E402
from digest import frame_md  # noqa: E402
from etf_universe import universe_frame  # noqa: E402

RUNS_DIR = _ROOT / "analysis" / "runs"
PICKS_FILE = "picks.json"
LEVEL_BASES = ("close", "weekly_close")

OUTCOME_LEGEND: dict[str, str] = {
    "role": "pick = in the REPORT's table; considered = compared and passed over",
    "rank": "the REPORT's own order, as recorded (data, not computed)",
    "base_close": "raw close on base_date in the price data",
    "base_close_recorded": "the price the REPORT quoted; a gap vs base_close means a data or quote mismatch",
    "trading_days": "bars after base_date up to end_date",
    "ret": "total return base_date -> end_date (auto-adjusted closes), decimal",
    "ref_ret": "same window, the reference fund (default SPY), decimal",
    "excess_vs_ref": "ret - ref_ret",
    "bench_ret": "same window, the pick's benchmark (picks.json, else the watchlist tag)",
    "excess_vs_bench": "ret - bench_ret",
    "max_gain": "highest adjusted close after base_date / base - 1, decimal",
    "max_loss": "lowest adjusted close after base_date / base - 1, decimal",
    "reached_upside_low": "max_gain >= the low end of the REPORT's upside range",
    "horizon_elapsed": "end_date is at least horizon_months_min months after base_date",
    "first_breach_date": "first bar a recorded level was breached (raw close <= level)",
    "breaches": "every breached level as label@date",
}


def _number(x: object, what: str) -> float:
    """A JSON number (not a string, bool or NaN), else ValueError naming `what`."""
    if isinstance(x, bool) or not isinstance(x, int | float) or x != x:
        raise ValueError(f"{what}: expected a number, got {x!r}")
    return float(x)


def _low_high(value: object, what: str) -> list:
    """An optional [low, high] pair of numbers with low <= high; [None, None] if absent."""
    if not value:
        return [None, None]
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{what}: expected [low, high], got {value!r}")
    low, high = (_number(x, what) for x in value)
    if low > high:
        raise ValueError(f"{what}: low {low} is above high {high}")
    return list(value)


def _entry(doc: dict, item: dict | str, role: str) -> dict:
    item = {"ticker": item} if isinstance(item, str) else dict(item)
    ticker = str(item.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError(f"{doc['run_date']}: a {role} has no ticker")
    where = f"{doc['run_date']} {ticker}"
    rank = item.get("rank")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int)):
        raise ValueError(f"{where}: rank must be an integer, got {rank!r}")
    base_close = item.get("base_close")
    if base_close is not None and _number(base_close, f"{where} base_close") <= 0:
        raise ValueError(f"{where}: base_close must be positive, got {base_close!r}")
    upside = _low_high(item.get("upside"), f"{where} upside")
    horizon = _low_high(item.get("horizon_months"), f"{where} horizon_months")
    levels = []
    for lv in item.get("levels") or []:
        if "label" not in lv:
            raise ValueError(f"{where}: a level has no label: {lv!r}")
        basis = lv.get("basis", "close")
        if basis not in LEVEL_BASES:
            raise ValueError(f"{where}: level basis {basis!r}")
        price = _number(lv.get("price"), f"{where} level {lv['label']!r} price")
        if price <= 0:
            raise ValueError(f"{where}: level {lv['label']!r} price must be positive")
        levels.append({"label": str(lv["label"]), "price": price, "basis": basis})
    return {
        "run_date": doc["run_date"],
        "base_date": doc["base_date"],
        "role": role,
        "rank": rank,
        "ticker": ticker,
        "base_close_recorded": base_close,
        "upside_low": upside[0],
        "upside_high": upside[1],
        "horizon_months_min": horizon[0],
        "benchmark": item.get("benchmark"),
        "levels": levels,
    }


def load_ledger(runs_dir: Path | str | None = None) -> list[dict]:
    """Every picks.json under `runs_dir`, flattened to one entry per ticker, by run date.

    Raises ValueError on a malformed file: bad JSON or date, a run_date that is not
    the folder it sits in, base_date after run_date, no picks, a ticker listed twice,
    or a field of the wrong type (see the schema in the module docstring).
    `python src/outcomes.py --check` runs only this validation, offline.
    """
    root = Path(runs_dir or RUNS_DIR)
    entries: list[dict] = []
    for path in sorted(root.glob(f"*/{PICKS_FILE}")):
        try:
            doc = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON: {exc}") from exc
        for key in ("run_date", "base_date"):
            doc[key] = ta.iso_date(str(doc.get(key, "")))
        # adhoc folders are named <date>_<tickers>, dated ones <date>
        if not path.parent.name.startswith(doc["run_date"]):
            raise ValueError(f"{path}: run_date {doc['run_date']} is not the folder it sits in")
        if doc["base_date"] > doc["run_date"]:
            raise ValueError(f"{path}: base_date {doc['base_date']} is after run_date")
        if not doc.get("picks"):
            raise ValueError(f"{path}: no picks")
        found = [_entry(doc, p, "pick") for p in doc["picks"]]
        found += [_entry(doc, c, "considered") for c in doc.get("considered") or []]
        tickers = [e["ticker"] for e in found]
        twice = sorted({t for t in tickers if tickers.count(t) > 1})
        if twice:
            raise ValueError(f"{path}: listed more than once: {twice}")
        entries += found
    return entries


def _first_breach(raw: pd.Series, level: dict) -> pd.Timestamp | None:
    s = raw.dropna()
    if level["basis"] == "weekly_close" and not s.empty:
        s = s.groupby(s.index.to_period("W-FRI")).tail(1)
        if s.index[-1].weekday() < 4:  # week still open at the data end
            s = s.iloc[:-1]
    hit = s[s <= level["price"]]
    return hit.index[0] if not hit.empty else None


def pick_outcomes(
    entries: list[dict],
    close: pd.DataFrame,
    adj_close: pd.DataFrame,
    *,
    ref: str = "SPY",
    benchmarks: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """One row per ledger entry: what prices did from its base_date to the data end.

    `close` / `adj_close` are wide daily frames (raw and auto-adjusted) whose last
    row is the end date; truncate them first for a point-in-time view. A ticker
    missing from the prices gets an `error` and no figures.
    """
    benchmarks = benchmarks or {}
    rows = []
    for e in entries:
        row = {k: e[k] for k in ("run_date", "role", "rank", "ticker", "base_date")}
        t = e["ticker"]
        bench = e["benchmark"] or benchmarks.get(t)
        row["benchmark"] = bench
        if t not in adj_close or adj_close[t].dropna().empty:
            rows.append({**row, "error": "no_price_data"})
            continue
        adj = adj_close[t].dropna()
        if pd.Timestamp(e["base_date"]) > adj.index[-1]:
            rows.append({**row, "error": "base_date_after_end"})
            continue
        base_ts = adj.index[adj.index <= pd.Timestamp(e["base_date"])]
        if base_ts.empty:
            rows.append({**row, "error": "no_bar_on_or_before_base_date"})
            continue
        b = base_ts[-1]
        after = adj[adj.index > b]
        row["base_close"] = float(close[t].loc[b]) if t in close else None
        row["base_close_recorded"] = e["base_close_recorded"]
        row["end_date"] = adj.index[-1].strftime("%Y-%m-%d")
        row["trading_days"] = len(after)
        row["ret"] = float(adj.iloc[-1] / adj.loc[b] - 1)
        for key, other in (("ref", ref), ("bench", bench)):
            if other and other in adj_close and pd.notna(adj_close[other].get(b)):
                o = adj_close[other].dropna()
                row[f"{key}_ret"] = float(o.iloc[-1] / o.loc[b] - 1)
                row[f"excess_vs_{key}"] = row["ret"] - row[f"{key}_ret"]
        row["max_gain"] = float(after.max() / adj.loc[b] - 1) if len(after) else None
        row["max_loss"] = float(after.min() / adj.loc[b] - 1) if len(after) else None
        row["upside_low"] = e["upside_low"]
        row["upside_high"] = e["upside_high"]
        if e["upside_low"] is not None and row["max_gain"] is not None:
            row["reached_upside_low"] = bool(row["max_gain"] >= e["upside_low"])
        row["horizon_months_min"] = e["horizon_months_min"]
        if e["horizon_months_min"]:
            due = pd.Timestamp(e["base_date"]) + pd.DateOffset(months=int(e["horizon_months_min"]))
            row["horizon_elapsed"] = bool(adj.index[-1] >= due)
        raw_after = close[t][close[t].index > b] if t in close else pd.Series(dtype=float)
        hits = []
        for lv in e["levels"]:
            when = _first_breach(raw_after, lv)
            if when is not None:
                hits.append((when, lv["label"]))
        hits.sort()
        row["first_breach_date"] = hits[0][0].strftime("%Y-%m-%d") if hits else None
        row["first_breach_label"] = hits[0][1] if hits else None
        row["breaches"] = "; ".join(f"{lab}@{d:%Y-%m-%d}" for d, lab in hits) or None
        rows.append(row)
    out = pd.DataFrame(rows)
    if "rank" in out:
        out["rank"] = out["rank"].astype("Int64")
    return out


def _download(tickers: list[str], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw and adjusted daily closes from `start` (wide). Network."""
    import yfinance as yf

    raw = yfretry.call(
        lambda: yf.download(tickers, start=start, interval="1d", auto_adjust=False, progress=False)
    )
    close, adj = raw["Close"], raw["Adj Close"]
    if isinstance(close, pd.Series):
        close, adj = close.to_frame(tickers[0]), adj.to_frame(tickers[0])
    return close.dropna(how="all"), adj.dropna(how="all")


def outcomes_md(df: pd.DataFrame) -> str:
    cols = [
        c
        for c in (
            "run_date", "role", "rank", "ticker", "base_date", "end_date", "trading_days",
            "ret", "ref_ret", "excess_vs_ref", "bench_ret", "excess_vs_bench", "max_gain",
            "max_loss", "upside_low", "reached_upside_low", "horizon_elapsed", "breaches",
        )
        if c in df.columns
    ]  # fmt: skip
    legend = "\n".join(f"- `{k}` — {v}" for k, v in OUTCOME_LEGEND.items())
    return (
        "# Outcomes of recorded picks\n\nDecimals: 0.12 = +12%. Facts only: no grade, "
        "no hit rate, no ranking.\n\n" + frame_md(df[cols].set_index("run_date")) + "\n\n"
        "**Legend**\n" + legend + "\n"
    )


def write(df: pd.DataFrame, stem: str | Path | None = None, meta: dict | None = None) -> dict:
    stem = Path(stem or _ROOT / "data" / "outcomes")
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {"csv": stem.with_suffix(".csv"), "md": stem.with_suffix(".md")}
    df.to_csv(paths["csv"], index=False)
    paths["md"].write_text(outcomes_md(df))
    paths["meta"] = runmeta.write_sidecar(paths["csv"], meta or runmeta.run_meta())
    return paths


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Realised outcomes of recorded picks (facts).")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD end of the window")
    p.add_argument("--ref", default="SPY", help="reference fund for excess returns")
    p.add_argument("--runs-dir", default=None, help="folder holding <date>/picks.json")
    p.add_argument("--stem", default=None, help="output path stem (default data/outcomes)")
    p.add_argument(
        "--check", action="store_true", help="only validate every picks.json (offline), then exit"
    )
    args = p.parse_args()

    try:
        ledger = load_ledger(args.runs_dir)
    except ValueError as exc:
        sys.exit(f"invalid ledger: {exc}")
    if not ledger:
        sys.exit(f"no {PICKS_FILE} under {args.runs_dir or RUNS_DIR}")
    if args.check:
        files = len({e["run_date"] for e in ledger})
        print(f"ok: {len(ledger)} entries in {files} {PICKS_FILE} files")
        sys.exit(0)
    meta_wl = universe_frame()
    bench = meta_wl["benchmark"].to_dict()
    tickers = sorted(
        {e["ticker"] for e in ledger}
        | {args.ref}
        | {e["benchmark"] or bench.get(e["ticker"]) for e in ledger} - {None}
    )
    start = min(e["base_date"] for e in ledger)
    close, adj = _download(
        tickers, (pd.Timestamp(start) - pd.Timedelta(days=10)).date().isoformat()
    )
    close, adj = ta.as_of(close, args.as_of), ta.as_of(adj, args.as_of)
    out = pick_outcomes(ledger, close, adj, ref=args.ref, benchmarks=bench)
    paths = write(out, args.stem, runmeta.run_meta(as_of=args.as_of, ref=args.ref, n=len(out)))
    pd.set_option("display.width", 240)
    print(out.drop(columns=["breaches"], errors="ignore").to_string(index=False))
    for k, v in paths.items():
        print(f"  {k:5} -> {v}")
