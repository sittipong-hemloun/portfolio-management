"""Weekly snapshots of today-only data that no free source keeps a history of.

yfinance analyst consensus (`est_*`) and ETF assets exist only as of today, so each
run records them under `analysis/snapshots/<New York date>/`, in the same layout as
an evidence pack's `fundamentals.csv` / `constituents.csv`. Facts only; the data
cannot be backfilled, so one failing ticker yields NaN, never an aborted snapshot.
"""

from __future__ import annotations

import argparse
import shutil
import sys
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


class SnapshotEmpty(RuntimeError):
    """Every fund failed (or no holdings came back): nothing worth recording."""

    def __init__(self, n_failed: int, n_funds: int):
        self.n_failed, self.n_funds = n_failed, n_funds
        super().__init__(
            f"snapshot not written: {n_failed} of {n_funds} funds failed (no usable holdings)"
        )


def _failed_count(fund: pd.DataFrame) -> int:
    return int(fund["error"].notna().sum()) if "error" in fund.columns else 0


def write_snapshot(
    tickers: list[str],
    *,
    out_root: Path | None = None,
    date: str | None = None,
    force: bool = False,
) -> Path:
    """Write <out_root>/<date>/{fundamentals,constituents,etf_assets}.csv + sidecar."""
    date = date or snapshot_date()
    out = Path(out_root or SNAPSHOT_DIR) / date
    if (out / "fundamentals.csv").exists() and not force:
        raise FileExistsError(f"snapshot {out} already exists (use --force to overwrite)")
    fund, cons = fundamentals.fundamentals_table(tickers, with_constituents=True)
    n_failed = _failed_count(fund)
    if cons.empty or (len(fund) > 0 and n_failed == len(fund)):
        raise SnapshotEmpty(n_failed, len(fund))
    assets = etf_assets(tickers)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    fund.to_csv(out / "fundamentals.csv", index_label="etf")
    cons.to_csv(out / "constituents.csv", index=False)
    assets.to_csv(out / "etf_assets.csv")
    meta = runmeta.run_meta(snapshot_date=date, n_tickers=len(tickers))
    runmeta.write_sidecar(out / "fundamentals.csv", meta)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tickers", nargs="+", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-root", type=Path, default=None)
    a = ap.parse_args(argv)
    tickers = [t.upper() for t in a.tickers] if a.tickers else universe_tickers()
    try:
        out = write_snapshot(tickers, out_root=a.out_root, force=a.force)
    except FileExistsError as e:
        print(str(e), file=sys.stderr)
        return 1
    except SnapshotEmpty as e:
        print(str(e), file=sys.stderr)
        return 2
    print(f"snapshot written -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
