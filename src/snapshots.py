"""Weekly snapshots of today-only data that no free source keeps a history of.

yfinance analyst consensus (`est_*`) and ETF assets exist only as of today, so each
run records them under `analysis/snapshots/<New York date>/`, in the same layout as
an evidence pack's `fundamentals.csv` / `constituents.csv`. Facts only; the data
cannot be backfilled, so one failing ticker yields NaN, never an aborted snapshot.
A run where no fund came back with estimates is refused (nothing written, exit 2)
so a rate-limited week does not take the date folder; one with estimates but no
ETF assets is written with a warning (exit 3). `fundamentals.csv` is written last:
it is the "done" marker the overwrite check reads.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import fundamentals  # noqa: E402
import runmeta  # noqa: E402
from etf_universe import universe_tickers  # noqa: E402

SNAPSHOT_DIR = _ROOT / "analysis" / "snapshots"
NY = ZoneInfo("America/New_York")


def snapshot_date(now: datetime | None = None) -> str:
    """Today's New York date (America/New_York) as YYYY-MM-DD."""
    now = now or datetime.now(UTC)
    return now.astimezone(NY).date().isoformat()


def _info(ticker: str) -> dict:
    """yfinance `.info` for one ticker; any failure -> empty dict."""
    try:
        import yfinance as yf

        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}


def etf_assets(tickers: list[str]) -> pd.DataFrame:
    """Index ticker; total_assets, nav_price, fetched_at (UTC ISO). Failures -> NaN."""
    rows = []
    for t in tickers:
        try:
            info = _info(t)
        except Exception:
            info = {}
        if not isinstance(info, dict):
            info = {}
        ta = fundamentals._num(info.get("totalAssets"))
        nav = fundamentals._num(info.get("navPrice"))
        rows.append(
            {
                "ticker": t,
                "total_assets": float("nan") if ta is None else float(ta),
                "nav_price": float("nan") if nav is None else float(nav),
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


ESTIMATE_COL = "est_rev_growth_1y_lookthru"  # fund-level consensus: the irreplaceable part


@dataclass(frozen=True)
class Snapshot:
    """What one fetch returned: funds, funds with estimates, funds with ETF assets.
    `path` is the written folder (None when nothing was written)."""

    n_funds: int
    n_estimates: int
    n_assets: int
    path: Path | None = None

    def summary(self) -> str:
        return (
            f"snapshot: {self.n_funds} funds, {self.n_estimates} with estimates, "
            f"{self.n_assets} with assets"
        )


class SnapshotEmpty(RuntimeError):
    """Nothing worth recording: every fund failed, or no fund came back with estimates."""

    def __init__(self, reason: str, snapshot: Snapshot):
        self.reason, self.snapshot = reason, snapshot
        super().__init__(f"snapshot not written: {reason}")


def _failed_count(fund: pd.DataFrame) -> int:
    return int(fund["error"].notna().sum()) if "error" in fund.columns else 0


def _notna_count(frame: pd.DataFrame, col: str) -> int:
    return int(frame[col].notna().sum()) if col in frame.columns else 0


def write_snapshot(
    tickers: list[str],
    *,
    out_root: Path | None = None,
    date: str | None = None,
    force: bool = False,
) -> Snapshot:
    """Write <out_root>/<date>/{constituents,etf_assets}.csv, the sidecar, then
    fundamentals.csv last. Raises SnapshotEmpty (writing nothing) when every fund
    failed or no fund has `est_rev_growth_1y_lookthru`."""
    date = date or snapshot_date()
    out = Path(out_root or SNAPSHOT_DIR) / date
    if (out / "fundamentals.csv").exists() and not force:
        raise FileExistsError(f"snapshot {out} already exists (use --force to overwrite)")
    # no FMP: a snapshot keeps what no source has a history of, and its tracked files must
    # not change shape with whether FMP_API_KEY was set that week
    fund, cons = fundamentals.fundamentals_table(tickers, with_constituents=True, with_fmp=False)
    assets = etf_assets(tickers)
    snap = Snapshot(
        n_funds=len(fund),
        n_estimates=_notna_count(fund, ESTIMATE_COL),
        n_assets=_notna_count(assets, "total_assets"),
    )
    n_failed = _failed_count(fund)
    if cons.empty or (len(fund) > 0 and n_failed == len(fund)):
        reason = f"{n_failed} of {len(fund)} funds failed (no usable holdings)"
        raise SnapshotEmpty(reason, snap)
    if snap.n_estimates == 0:
        reason = (
            f"no fund came back with analyst estimates ({ESTIMATE_COL} all NaN, "
            "likely rate-limited); estimates are the irreplaceable part, re-run later"
        )
        raise SnapshotEmpty(reason, snap)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    cons.to_csv(out / "constituents.csv", index=False)
    assets.to_csv(out / "etf_assets.csv")
    meta = runmeta.run_meta(
        snapshot_date=date,
        n_tickers=len(tickers),
        n_funds=snap.n_funds,
        n_estimates=snap.n_estimates,
        n_assets=snap.n_assets,
    )
    runmeta.write_sidecar(out / "fundamentals.csv", meta)
    fund.to_csv(out / "fundamentals.csv", index_label="etf")  # last: the "done" marker
    return Snapshot(snap.n_funds, snap.n_estimates, snap.n_assets, path=out)


def main(argv: list[str] | None = None) -> int:
    """0 written; 1 date folder already done; 2 nothing written (no holdings / no
    estimates); 3 written but every fund's total_assets is missing."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tickers", nargs="+", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-root", type=Path, default=None)
    a = ap.parse_args(argv)
    tickers = [t.upper() for t in a.tickers] if a.tickers else universe_tickers()
    try:
        snap = write_snapshot(tickers, out_root=a.out_root, force=a.force)
    except FileExistsError as e:
        print(str(e), file=sys.stderr)
        return 1
    except SnapshotEmpty as e:
        print(e.snapshot.summary())
        print(str(e), file=sys.stderr)
        return 2
    print(snap.summary())
    print(f"snapshot written -> {snap.path}")
    if snap.n_assets == 0:
        print(
            "warning: total_assets is NaN for every fund (ETF assets missing from this "
            "snapshot; estimates were recorded)",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
