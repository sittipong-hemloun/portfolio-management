"""Unit tests for local DuckDB analytics engine (src/db.py). Offline, synthetic data."""

from __future__ import annotations

import pandas as pd
import pytest

import db


@pytest.fixture
def memory_conn():
    conn = db.get_connection(":memory:")
    yield conn
    conn.close()


def test_module_has_no_scoring_symbols():
    banned = {"score", "rank", "composite", "recommend", "signal", "rating"}
    present = {n for n in dir(db) if not n.startswith("_")}
    assert banned.isdisjoint(present), f"scoring leaked in: {banned & present}"


def test_save_run_and_views_creation(tmp_path, memory_conn):
    parquet_dir = tmp_path / "parquet"
    run_dir = tmp_path / "runs" / "2026-09-10"
    run_dir.mkdir(parents=True)

    # Write mock CSV files
    pd.DataFrame(
        [
            {"ticker": "AAA", "name": "Triple A", "close": 100.0, "ret_1m": 0.05, "rsi14": 55.0},
            {"ticker": "BBB", "name": "Triple B", "close": 50.0, "ret_1m": -0.02, "rsi14": 42.0},
        ]
    ).to_csv(run_dir / "facts.csv", index=False)

    pd.DataFrame(
        [
            {
                "etf": "AAA",
                "rev_growth_wt": 0.15,
                "net_margin_wt": 0.22,
                "fwd_pe_wt": 18.5,
                "n_holdings": 10,
            },
            {
                "etf": "BBB",
                "rev_growth_wt": -0.05,
                "net_margin_wt": 0.08,
                "fwd_pe_wt": 24.0,
                "n_holdings": 10,
            },
        ]
    ).to_csv(run_dir / "fundamentals.csv", index=False)

    pd.DataFrame(
        [
            {"etf": "AAA", "symbol": "STK1", "weight": 0.10, "holding": "Stock 1"},
            {"etf": "BBB", "symbol": "STK2", "weight": 0.15, "holding": "Stock 2"},
        ]
    ).to_csv(run_dir / "constituents.csv", index=False)

    pd.DataFrame(
        [
            {"proxy": "^TNX", "desc": "10Y yield", "last": 4.25, "chg_1m": -0.10},
        ]
    ).to_csv(run_dir / "macro.csv", index=False)

    saved = db.save_run(run_dir, parquet_dir=parquet_dir, conn=memory_conn)
    assert set(saved.keys()) == {"facts", "fundamentals", "constituents", "macro"}

    # Verify views exist in DuckDB
    tbls = db.tables(memory_conn, parquet_dir=parquet_dir)
    assert "facts" in tbls
    assert "fundamentals" in tbls
    assert "constituents" in tbls
    assert "macro" in tbls
    assert "latest_facts" in tbls
    assert "latest_fundamentals" in tbls
    assert "etf_summary" in tbls


def test_query_cross_table_join(tmp_path, memory_conn):
    parquet_dir = tmp_path / "parquet"
    run_dir = tmp_path / "runs" / "2026-09-12"
    run_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "ticker": "COPX",
                "name": "Copper Miners",
                "close": 45.2,
                "ret_1m": 0.08,
                "rsi14": 62.0,
            },
            {
                "ticker": "URNM",
                "name": "Uranium Miners",
                "close": 52.1,
                "ret_1m": 0.12,
                "rsi14": 58.0,
            },
        ]
    ).to_csv(run_dir / "facts.csv", index=False)

    pd.DataFrame(
        [
            {
                "etf": "COPX",
                "rev_growth_wt": 0.32,
                "net_margin_wt": 0.16,
                "fwd_pe_wt": 18.5,
                "n_holdings": 10,
            },
            {
                "etf": "URNM",
                "rev_growth_wt": 0.47,
                "net_margin_wt": 0.02,
                "fwd_pe_wt": 34.5,
                "n_holdings": 10,
            },
        ]
    ).to_csv(run_dir / "fundamentals.csv", index=False)

    db.save_run(run_dir, parquet_dir=parquet_dir, conn=memory_conn)

    # Test joining facts and fundamentals
    sql = """
        SELECT
            f.ticker,
            f.close,
            f.ret_1m,
            u.rev_growth_wt,
            u.fwd_pe_wt
        FROM latest_facts f
        JOIN latest_fundamentals u ON f.ticker = u.etf
        ORDER BY f.ticker
    """
    df = db.query(sql, conn=memory_conn)
    assert len(df) == 2
    assert list(df["ticker"]) == ["COPX", "URNM"]
    assert df.loc[df["ticker"] == "COPX", "rev_growth_wt"].iloc[0] == 0.32
    assert df.loc[df["ticker"] == "URNM", "close"].iloc[0] == 52.1

    # Test pre-joined etf_summary view
    summary = db.query(
        "SELECT ticker, ret_1m, rev_growth_wt FROM etf_summary ORDER BY ticker", conn=memory_conn
    )
    assert len(summary) == 2
    assert list(summary["ticker"]) == ["COPX", "URNM"]


def test_sync_from_runs_historical(tmp_path, memory_conn):
    runs_dir = tmp_path / "runs"
    parquet_dir = tmp_path / "parquet"

    # Create 2 historical run dates
    for d, close_val in [("2026-08-01", 10.0), ("2026-08-15", 12.5)]:
        rdir = runs_dir / d
        rdir.mkdir(parents=True)
        pd.DataFrame([{"ticker": "AAA", "close": close_val, "ret_1m": 0.01}]).to_csv(
            rdir / "facts.csv", index=False
        )

    stats = db.sync_from_runs(runs_dir=runs_dir, parquet_dir=parquet_dir, conn=memory_conn)
    assert stats["runs_synced"] == 2
    assert stats["files_created"] == 2

    # Query historical facts across all dates
    df_hist = db.query(
        "SELECT run_date, ticker, close FROM facts ORDER BY run_date", conn=memory_conn
    )
    assert len(df_hist) == 2
    assert list(df_hist["run_date"]) == ["2026-08-01", "2026-08-15"]
    assert list(df_hist["close"]) == [10.0, 12.5]

    # Query latest view - should only return the newest date
    df_latest = db.query("SELECT run_date, ticker, close FROM latest_facts", conn=memory_conn)
    assert len(df_latest) == 1
    assert df_latest["run_date"].iloc[0] == "2026-08-15"
    assert df_latest["close"].iloc[0] == 12.5


def test_inspection_helpers_do_not_touch_default_parquet_dir(tmp_path, memory_conn, monkeypatch):
    """tables()/schema_info()/query() used to rebind views to the real data/parquet."""
    default = tmp_path / "default_parquet"
    monkeypatch.setattr(db, "DEFAULT_PARQUET_DIR", default)
    parquet_dir = tmp_path / "parquet"
    run_dir = tmp_path / "runs" / "2026-09-10"
    run_dir.mkdir(parents=True)
    pd.DataFrame([{"ticker": "AAA", "close": 100.0}]).to_csv(run_dir / "facts.csv", index=False)
    db.save_run(run_dir, parquet_dir=parquet_dir, conn=memory_conn)

    assert "facts" in db.tables(memory_conn, parquet_dir=parquet_dir)
    assert "close" in set(
        db.schema_info("facts", memory_conn, parquet_dir=parquet_dir)["column_name"]
    )
    fresh = db.get_connection(":memory:")
    assert (
        db.query("SELECT count(*) AS n FROM facts", conn=fresh, parquet_dir=parquet_dir)["n"][0]
        == 1
    )
    fresh.close()
    assert not default.exists()


def _write_run(runs_dir, run_date, *, facts=True, fund=None):
    rdir = runs_dir / run_date
    rdir.mkdir(parents=True, exist_ok=True)
    if facts:
        pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).to_csv(rdir / "facts.csv", index=False)
    if fund is not None:
        pd.DataFrame([{"etf": "AAA", "fwd_pe_wt": 20.0, **fund}]).to_csv(
            rdir / "fundamentals.csv", index=False
        )
    return rdir


def test_pre_v2_fundamentals_are_stamped_v1_arithmetic(tmp_path, memory_conn):
    """Packs before the harmonic roll-up carry no rollup_method column; in DuckDB
    they came through as NULL and were silently compared with v2 figures."""
    runs, pdir = tmp_path / "runs", tmp_path / "parquet"
    _write_run(runs, "2026-09-12", fund={})
    _write_run(runs, "2026-09-26", fund={"rollup_method": "v2-harmonic"})
    db.sync_from_runs(runs_dir=runs, parquet_dir=pdir, conn=memory_conn)
    got = db.query(
        "SELECT run_date, rollup_method FROM fundamentals ORDER BY run_date", conn=memory_conn
    )
    assert list(got["rollup_method"]) == ["v1-arithmetic", "v2-harmonic"]


def test_pre_v2_facts_are_stamped_v1(tmp_path, memory_conn):
    """Packs before the YTD / Sortino fix carry no facts_method column; their
    ret_ytd and sortino_1y must not be compared with v2 values unlabelled."""
    import analytics as ta

    runs, pdir = tmp_path / "runs", tmp_path / "parquet"
    _write_run(runs, "2026-10-02")
    rdir = _write_run(runs, "2026-10-05")
    pd.DataFrame([{"ticker": "AAA", "close": 10.0, "facts_method": ta.FACTS_METHOD}]).to_csv(
        rdir / "facts.csv", index=False
    )
    db.sync_from_runs(runs_dir=runs, parquet_dir=pdir, conn=memory_conn)
    got = db.query("SELECT run_date, facts_method FROM facts ORDER BY run_date", conn=memory_conn)
    assert list(got["facts_method"]) == [ta.LEGACY_FACTS_METHOD, ta.FACTS_METHOD]


def test_etf_summary_never_pairs_facts_with_another_days_fundamentals(tmp_path, memory_conn):
    """A --no-fundamentals run left today's facts joined to an older run's fundamentals."""
    runs, pdir = tmp_path / "runs", tmp_path / "parquet"
    _write_run(runs, "2026-09-25", fund={"rollup_method": "v2-harmonic"})
    _write_run(runs, "2026-09-26")  # facts only
    db.sync_from_runs(runs_dir=runs, parquet_dir=pdir, conn=memory_conn)
    s = db.query("SELECT run_date, fwd_pe_wt FROM etf_summary", conn=memory_conn)
    assert list(s["run_date"]) == ["2026-09-26"]
    assert s["fwd_pe_wt"].isna().all()


def test_resaving_a_run_drops_tables_whose_csv_is_gone(tmp_path, memory_conn):
    """--force --no-fundamentals removes fundamentals.csv; the old parquet must go too."""
    runs, pdir = tmp_path / "runs", tmp_path / "parquet"
    rdir = _write_run(runs, "2026-09-26", fund={"rollup_method": "v2-harmonic"})
    db.save_run(rdir, parquet_dir=pdir, conn=memory_conn)
    assert (pdir / "fundamentals" / "2026-09-26.parquet").exists()
    (rdir / "fundamentals.csv").unlink()
    db.save_run(rdir, parquet_dir=pdir, conn=memory_conn)
    assert not (pdir / "fundamentals" / "2026-09-26.parquet").exists()
    assert (pdir / "facts" / "2026-09-26.parquet").exists()


def test_views_are_dropped_when_their_last_parquet_is_removed(tmp_path, memory_conn):
    runs, pdir = tmp_path / "runs", tmp_path / "parquet"
    rdir = _write_run(runs, "2026-09-26", fund={"rollup_method": "v2-harmonic"})
    db.save_run(rdir, parquet_dir=pdir, conn=memory_conn)
    (rdir / "fundamentals.csv").unlink()
    db.save_run(rdir, parquet_dir=pdir, conn=memory_conn)
    names = db.tables(memory_conn, parquet_dir=pdir)
    assert "fundamentals" not in names
    assert "etf_summary" not in names
    assert "latest_facts" in names
