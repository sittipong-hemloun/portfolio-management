"""Discover and load evidence packs written by `make brief` (analysis/runs/<date>/).

Read-only. A "run" is a dated folder that holds `run_meta.json` (the marker of a completed
pack); `asof/` and `adhoc/` subfolders are point-in-time and subset runs, not live ones,
so they are never listed. A pack may lack tables (`--no-fundamentals`), so each table
loads as None when its file is absent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import analytics as ta

RUNS_DIR = Path(__file__).resolve().parent.parent / "analysis" / "runs"
_RUN_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class Run:
    """One evidence pack. `facts` is indexed by ticker, `fundamentals` by etf."""

    date: str
    meta: dict
    facts: pd.DataFrame | None
    fundamentals: pd.DataFrame | None
    constituents: pd.DataFrame | None
    macro: pd.DataFrame | None
    macro_ratios: dict | None


def list_runs(runs_dir: Path | str | None = None) -> list[str]:
    """Completed live run dates, ascending. Zero-padded dates sort correctly as strings."""
    root = Path(runs_dir or RUNS_DIR)
    if not root.is_dir():
        return []
    return sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir() and _RUN_DATE.match(d.name) and (d / "run_meta.json").exists()
    )


def _csv(path: Path, index_col: str | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=index_col)


def _method_number(method: str) -> int:
    return int(str(method).lstrip("v"))


def _with_facts_method(df: pd.DataFrame) -> pd.DataFrame:
    """Facts written before the `facts_method` column existed are v1."""
    if "facts_method" in df.columns:
        return df
    return df.assign(facts_method=ta.LEGACY_FACTS_METHOD)


def load_run(run_date: str, runs_dir: Path | str | None = None) -> Run:
    """Load one pack. Raises FileNotFoundError if `run_date` is not a completed run."""
    rdir = Path(runs_dir or RUNS_DIR) / run_date
    meta_path = rdir / "run_meta.json"
    if not _RUN_DATE.match(run_date) or not meta_path.exists():
        raise FileNotFoundError(f"no completed run at {rdir}")
    ratios_path = rdir / "macro_ratios.json"
    facts = _csv(rdir / "facts.csv", index_col="ticker")
    return Run(
        date=run_date,
        meta=json.loads(meta_path.read_text()),
        facts=_with_facts_method(facts) if facts is not None else None,
        fundamentals=_csv(rdir / "fundamentals.csv", index_col="etf"),
        constituents=_csv(rdir / "constituents.csv"),
        macro=_csv(rdir / "macro.csv"),
        macro_ratios=json.loads(ratios_path.read_text()) if ratios_path.exists() else None,
    )


def facts_history(
    metric: str,
    tickers: list[str],
    runs_dir: Path | str | None = None,
) -> pd.DataFrame:
    """One `metric` per run for each ticker: rows = quote_date, columns = ticker.

    Each point is a run's own last bar, so it only moves when a new run is made. If two
    runs share a quote_date the later run wins. Runs that lack the metric or the ticker
    are skipped; the result may be empty. For a metric in
    `analytics.FACTS_COMPARABLE_SINCE`, only rows from that `facts_method` on are
    kept, so a formula change never shows up as a move in the series.
    """
    frames = []
    for run_date in list_runs(runs_dir):
        path = Path(runs_dir or RUNS_DIR) / run_date / "facts.csv"
        if not path.exists():
            continue
        head = pd.read_csv(path, nrows=0).columns
        if metric not in head or "quote_date" not in head:
            continue
        cols = [c for c in ("ticker", "quote_date", metric, "facts_method") if c in head]
        df = _with_facts_method(pd.read_csv(path, usecols=cols))
        since = ta.FACTS_COMPARABLE_SINCE.get(metric)
        if since is not None:
            df = df[df["facts_method"].map(_method_number) >= _method_number(since)]
        df = df[df["ticker"].isin(tickers)].assign(run_date=run_date)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    long = pd.concat(frames).dropna(subset=["quote_date", metric])
    long = long.sort_values("run_date").drop_duplicates(["ticker", "quote_date"], keep="last")
    return long.pivot(index="quote_date", columns="ticker", values=metric).sort_index()
