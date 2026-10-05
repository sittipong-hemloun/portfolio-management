"""Local DuckDB analytics engine over Parquet fact tables.

Provides in-process SQL execution across historical and current ETF facts,
constituent fundamentals, and macro indicators stored in Parquet format
under `data/parquet/`.

Facts only — no scoring, no ranking, no recommendations. SQL queries allow
analysts to filter, aggregate, and join fact tables at runtime with sub-second
latency.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = _ROOT / "data" / "analytics.duckdb"
DEFAULT_PARQUET_DIR = _ROOT / "data" / "parquet"
DEFAULT_RUNS_DIR = _ROOT / "analysis" / "runs"

TABLE_NAMES = ("facts", "fundamentals", "constituents", "macro")


def get_connection(
    db_path: Path | str | None = None,
    *,
    read_only: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection.

    If `db_path` is None, connects to `data/analytics.duckdb`.
    Pass `":memory:"` for an isolated in-memory instance (e.g. tests).
    """
    if db_path == ":memory:":
        return duckdb.connect(":memory:")

    target = Path(db_path or DEFAULT_DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(target), read_only=read_only)


def init_db(
    conn: duckdb.DuckDBPyConnection | None = None,
    parquet_dir: Path | str | None = None,
) -> duckdb.DuckDBPyConnection:
    """Ensure Parquet directories exist and register DuckDB SQL views."""
    pdir = Path(parquet_dir or DEFAULT_PARQUET_DIR)
    pdir.mkdir(parents=True, exist_ok=True)
    for tbl in TABLE_NAMES:
        (pdir / tbl).mkdir(parents=True, exist_ok=True)

    c = conn if conn is not None else get_connection()

    # Register views for each table having at least one parquet file
    available_views = set()
    for tbl in TABLE_NAMES:
        pattern = str(pdir / tbl / "*.parquet")
        files = list((pdir / tbl).glob("*.parquet"))
        if files:
            # Using union_by_name allows evolving schemas across runs safely
            c.execute(
                f"CREATE OR REPLACE VIEW {tbl} AS "
                f"SELECT * FROM read_parquet('{pattern}', union_by_name=True);"
            )
            available_views.add(tbl)

            # Convenience view: latest run snapshot (matching valid YYYY-MM-DD date)
            c.execute(
                f"CREATE OR REPLACE VIEW latest_{tbl} AS "
                f"SELECT * FROM {tbl} WHERE run_date = ("
                f"SELECT max(run_date) FROM {tbl} WHERE regexp_matches(run_date, '^[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}$'));"
            )
        else:
            # no files left (e.g. a re-saved run dropped them): an old view would
            # now fail on an empty glob, so remove it
            c.execute(f"DROP VIEW IF EXISTS latest_{tbl};")
            c.execute(f"DROP VIEW IF EXISTS {tbl};")

    # Latest facts joined with fundamentals from the SAME run. A run without
    # fundamentals gets NULLs, never an older run's figures.
    if "facts" in available_views and "fundamentals" in available_views:
        fund_cols = {row[0] for row in c.execute("DESCRIBE fundamentals").fetchall()}
        exclude_cols = [col for col in ("etf", "run_date") if col in fund_cols]
        exclude_clause = f" EXCLUDE ({', '.join(exclude_cols)})" if exclude_cols else ""
        c.execute(f"""
            CREATE OR REPLACE VIEW etf_summary AS
            SELECT
                f.*,
                u.*{exclude_clause}
            FROM latest_facts f
            LEFT JOIN fundamentals u ON f.ticker = u.etf AND f.run_date = u.run_date;
        """)
    else:
        c.execute("DROP VIEW IF EXISTS etf_summary;")

    return c


def save_run(
    run_dir: Path | str,
    parquet_dir: Path | str | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, Path]:
    """Convert an evidence pack run folder (CSVs) into Parquet format with run_date.

    Re-saving a run mirrors the folder: a table whose CSV is gone loses its
    parquet for that date. Fundamentals from packs that predate the
    `rollup_method` column are stamped v1-arithmetic; facts that predate
    `facts_method` are stamped v1.
    """
    from analytics import LEGACY_FACTS_METHOD  # local: keeps `make query` light
    from fundamentals import LEGACY_ROLLUP_METHOD

    rdir = Path(run_dir)
    pdir = Path(parquet_dir or DEFAULT_PARQUET_DIR)
    pdir.mkdir(parents=True, exist_ok=True)
    run_date = rdir.name

    saved: dict[str, Path] = {}
    csv_map = {
        "facts": rdir / "facts.csv",
        "fundamentals": rdir / "fundamentals.csv",
        "constituents": rdir / "constituents.csv",
        "macro": rdir / "macro.csv",
    }

    for tbl, csv_path in csv_map.items():
        if not csv_path.exists():
            (pdir / tbl / f"{run_date}.parquet").unlink(missing_ok=True)
            continue
        try:
            df = pd.read_csv(csv_path)
            if "run_date" not in df.columns:
                df.insert(0, "run_date", run_date)
            if tbl == "fundamentals" and "rollup_method" not in df.columns:
                df["rollup_method"] = LEGACY_ROLLUP_METHOD
            if tbl == "facts" and "facts_method" not in df.columns:
                df["facts_method"] = LEGACY_FACTS_METHOD

            out_dir = pdir / tbl
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{run_date}.parquet"
            df.to_parquet(out_file, index=False)
            saved[tbl] = out_file
        except Exception as e:
            print(f"warning: failed to convert {csv_path} to parquet: {e}", file=sys.stderr)

    if saved:
        init_db(conn, parquet_dir=pdir)

    return saved


def sync_from_runs(
    runs_dir: Path | str | None = None,
    parquet_dir: Path | str | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, int]:
    """Discover all historical runs under `analysis/runs/` and sync into Parquet."""
    r_root = Path(runs_dir or DEFAULT_RUNS_DIR)
    if not r_root.exists():
        return {"runs_synced": 0, "files_created": 0}

    runs = sorted(
        [d for d in r_root.iterdir() if d.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}$", d.name)]
    )
    total_files = 0
    synced_runs = 0

    pdir = Path(parquet_dir or DEFAULT_PARQUET_DIR)
    c = conn if conn is not None else get_connection()

    for r in runs:
        res = save_run(r, parquet_dir=pdir, conn=c)
        if res:
            synced_runs += 1
            total_files += len(res)

    init_db(c, parquet_dir=pdir)
    return {"runs_synced": synced_runs, "files_created": total_files}


def query(
    sql: str,
    params: list | dict | None = None,
    conn: duckdb.DuckDBPyConnection | None = None,
    parquet_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Execute SQL query against DuckDB and return a pandas DataFrame."""
    c = conn if conn is not None else get_connection(read_only=False)
    existing_views = {row[0] for row in c.execute("SHOW TABLES").fetchall()}
    if not existing_views:
        init_db(c, parquet_dir=parquet_dir)

    res = c.execute(sql, params) if params else c.execute(sql)
    return res.df()


def tables(
    conn: duckdb.DuckDBPyConnection | None = None,
    parquet_dir: Path | str | None = None,
) -> list[str]:
    """List all available tables and views in DuckDB."""
    c = conn if conn is not None else get_connection()
    init_db(c, parquet_dir=parquet_dir)
    rows = c.execute("SHOW TABLES").fetchall()
    return [r[0] for r in rows]


def schema_info(
    table_or_view: str,
    conn: duckdb.DuckDBPyConnection | None = None,
    parquet_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Return schema column definitions for a given table or view."""
    c = conn if conn is not None else get_connection()
    init_db(c, parquet_dir=parquet_dir)
    return c.execute(f"DESCRIBE {table_or_view}").df()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DuckDB Local Analytics Engine.")
    parser.add_argument("query", nargs="?", help="SQL query to execute")
    parser.add_argument("--sync", action="store_true", help="sync analysis/runs into Parquet store")
    parser.add_argument("--tables", action="store_true", help="list all available tables and views")
    parser.add_argument("--schema", metavar="TABLE", help="show schema for a table/view")
    args = parser.parse_args()

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 60)

    if args.sync:
        print("Syncing historical runs from analysis/runs/ into Parquet store ...")
        stats = sync_from_runs()
        print(f"Done: synced {stats['runs_synced']} runs ({stats['files_created']} parquet files).")
        available = tables()
        print(f"Available views: {', '.join(available)}")
    elif args.tables:
        available = tables()
        print("Available DuckDB tables & views:")
        for t in available:
            count = query(f"SELECT count(*) FROM {t}").iloc[0, 0]
            print(f"  - {t:<22} ({count} rows)")
    elif args.schema:
        print(schema_info(args.schema).to_string(index=False))
    elif args.query:
        df_out = query(args.query)
        print(df_out.to_string(index=False))
    else:
        parser.print_help()
