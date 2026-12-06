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
SNAPSHOTS_DIR = Path(__file__).resolve().parent.parent / "analysis" / "snapshots"
_RUN_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PACK_REPORTS = (
    "REPORT.md",
    "FIVE_YEAR_PLAYBOOK.md",
    "prior.md",
    "facts.md",
    "macro.md",
)
_MULTIPLE_PREFIXES = ("fwd_pe_", "trail_pe_", "ps_", "ev_ebitda_")
_CURRENT_ROLLUP_METHOD = "v2-harmonic"
_LEGACY_ROLLUP_METHOD = "v1-arithmetic"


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
    fmp_ratings: pd.DataFrame | None = None
    analyst_trends: pd.DataFrame | None = None
    catalysts: pd.DataFrame | None = None
    correlation_1y: pd.DataFrame | None = None
    prior: pd.DataFrame | None = None
    report_files: dict[str, Path] | None = None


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


def _discover_reports(rdir: Path) -> dict[str, Path]:
    """Markdown reports present in one pack, in reader-friendly order."""
    found: dict[str, Path] = {}
    for name in _PACK_REPORTS:
        p = rdir / name
        if p.exists():
            found[name] = p
    for p in sorted(rdir.glob("*.md")):
        if p.name not in found and p.name != "README.md":
            found[p.name] = p
    return found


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
        fmp_ratings=_csv(rdir / "fmp_ratings.csv", index_col="etf"),
        analyst_trends=_csv(rdir / "analyst_trends.csv", index_col="etf"),
        catalysts=_csv(rdir / "catalysts.csv", index_col="etf"),
        correlation_1y=_csv(rdir / "correlation_1y.csv", index_col="ticker"),
        prior=_csv(rdir / "prior.csv", index_col="ticker"),
        report_files=_discover_reports(rdir),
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


def _is_multiple_metric(metric: str) -> bool:
    return metric.startswith(_MULTIPLE_PREFIXES) and metric.endswith(("_wt", "_fill_wt"))


def _dated_subdirs(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir() if d.is_dir() and _RUN_DATE.match(d.name))


def fundamentals_history(
    metric: str,
    tickers: list[str],
    runs_dir: Path | str | None = None,
    snapshots_dir: Path | str | None = None,
) -> pd.DataFrame:
    """One fundamental `metric` across completed live runs and weekly snapshots.

    Rows = YYYY-MM-DD (run or snapshot date), columns = ETF ticker. When both a run and a
    snapshot exist on the same date, the live run wins. Weighted valuation multiples filter to
    `rollup_method == 'v2-harmonic'` so arithmetic and harmonic runs are never plotted together.
    """
    r_root = Path(runs_dir) if runs_dir is not None else RUNS_DIR
    s_root = Path(snapshots_dir) if snapshots_dir is not None else SNAPSHOTS_DIR
    sources: list[tuple[int, str, Path]] = []
    for d in _dated_subdirs(s_root):
        p = s_root / d / "fundamentals.csv"
        if p.exists():
            sources.append((0, d, p))
    for d in list_runs(r_root):
        p = r_root / d / "fundamentals.csv"
        if p.exists():
            sources.append((1, d, p))

    frames = []
    need_harmonic = _is_multiple_metric(metric)
    for priority, obs_date, path in sources:
        head = pd.read_csv(path, nrows=0).columns
        if metric not in head or "etf" not in head:
            continue
        cols = [c for c in ("etf", metric, "rollup_method") if c in head]
        df = pd.read_csv(path, usecols=cols)
        if "rollup_method" not in df.columns:
            df = df.assign(rollup_method=_LEGACY_ROLLUP_METHOD)
        if need_harmonic:
            df = df[df["rollup_method"] == _CURRENT_ROLLUP_METHOD]
        df = df[df["etf"].isin(tickers)].assign(obs_date=obs_date, priority=priority)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    long = pd.concat(frames).dropna(subset=["obs_date", metric])
    if long.empty:
        return pd.DataFrame()
    long = long.sort_values(["obs_date", "priority"]).drop_duplicates(
        ["etf", "obs_date"], keep="last"
    )
    return long.pivot(index="obs_date", columns="etf", values=metric).sort_index()
