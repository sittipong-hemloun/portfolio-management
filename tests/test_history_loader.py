"""Unit tests for Local Snapshot History Loader. Offline, mock runs directory."""

from __future__ import annotations

import pandas as pd
import pytest

import fund_profile
import fundamentals as fu


@pytest.fixture
def mock_runs(tmp_path):
    """Create mock analysis/runs/ folders with historical fundamentals and constituents."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)

    # Run 1: 2026-08-15
    r1 = runs_dir / "2026-08-15"
    r1.mkdir()
    pd.DataFrame(
        [
            {"etf": "AAA", "rev_growth_wt": 0.10, "n_holdings": 10},
            {"etf": "BBB", "rev_growth_wt": 0.20, "n_holdings": 10},
        ]
    ).to_csv(r1 / "fundamentals.csv", index=False)
    pd.DataFrame(
        [
            {"etf": "AAA", "symbol": "STK1", "weight": 0.6, "holding": "Stock One"},
            {"etf": "AAA", "symbol": "STK2", "weight": 0.4, "holding": "Stock Two"},
            {"etf": "BBB", "symbol": "STK3", "weight": 1.0, "holding": "Stock Three"},
        ]
    ).to_csv(r1 / "constituents.csv", index=False)

    # Run 2: 2026-09-01
    r2 = runs_dir / "2026-09-01"
    r2.mkdir()
    pd.DataFrame(
        [
            {"etf": "AAA", "rev_growth_wt": 0.15, "n_holdings": 10},
            {"etf": "BBB", "rev_growth_wt": 0.25, "n_holdings": 10},
        ]
    ).to_csv(r2 / "fundamentals.csv", index=False)
    pd.DataFrame(
        [
            {"etf": "AAA", "symbol": "STK1", "weight": 0.5, "holding": "Stock One"},
            {"etf": "AAA", "symbol": "STK4", "weight": 0.5, "holding": "Stock Four"},
        ]
    ).to_csv(r2 / "constituents.csv", index=False)

    return runs_dir


def test_find_snapshot_date(mock_runs):
    # Exact match
    assert fu.find_snapshot_date("2026-09-01", runs_dir=mock_runs) == "2026-09-01"
    assert fu.find_snapshot_date("2026-08-15", runs_dir=mock_runs) == "2026-08-15"

    # Prior date (between runs)
    assert fu.find_snapshot_date("2026-08-25", runs_dir=mock_runs) == "2026-08-15"
    assert fu.find_snapshot_date("2026-09-10", runs_dir=mock_runs) == "2026-09-01"

    # Date earlier than earliest run
    assert fu.find_snapshot_date("2026-07-01", runs_dir=mock_runs) is None


def test_load_snapshot(mock_runs):
    snapshot = fu.load_snapshot("2026-08-20", runs_dir=mock_runs)
    assert snapshot is not None
    fund_df, cons_df, snap_date = snapshot
    assert snap_date == "2026-08-15"
    assert "AAA" in fund_df.index
    assert fund_df.loc["AAA", "rev_growth_wt"] == 0.10
    assert len(cons_df) == 3


def test_constituents_with_as_of(mock_runs):
    # Should load from 2026-09-01 snapshot
    df = fu.constituents("AAA", as_of="2026-09-05", runs_dir=mock_runs)
    assert len(df) == 2
    assert list(df["symbol"]) == ["STK1", "STK4"]

    # When no snapshot exists <= as_of, returns empty frame (no look-ahead)
    df_empty = fu.constituents("AAA", as_of="2026-01-01", runs_dir=mock_runs)
    assert df_empty.empty


def test_fundamentals_table_with_as_of(mock_runs):
    # Table filtered to requested ticker
    table, cons = fu.fundamentals_table(
        ["AAA"], with_constituents=True, as_of="2026-09-01", runs_dir=mock_runs
    )
    assert list(table.index) == ["AAA"]
    assert table.loc["AAA", "rev_growth_wt"] == 0.15
    assert len(cons) == 2

    # Date before any run returns empty
    table_empty, cons_empty = fu.fundamentals_table(
        ["AAA"], with_constituents=True, as_of="2026-01-01", runs_dir=mock_runs
    )
    assert table_empty.empty
    assert cons_empty.empty


def test_fund_profile_as_of_loads_holdings(mock_runs, monkeypatch):
    monkeypatch.setattr(fu, "DEFAULT_RUNS_DIR", mock_runs)

    # Profile AAA as_of 2026-08-20 (should resolve to 2026-08-15 snapshot)
    prof = fund_profile.profile("AAA", as_of="2026-08-20", with_prices=False)
    assert "top_holdings" in prof
    assert len(prof["top_holdings"]) == 2
    assert prof["top_holdings"][0]["symbol"] == "STK1"
    assert prof["top_holdings"][0]["weight"] == 0.6
    assert "2026-08-15" in prof["fund"]["note"]

    # Profile with as_of earlier than any snapshot should have no top_holdings
    prof_old = fund_profile.profile("AAA", as_of="2026-01-01", with_prices=False)
    assert "top_holdings" not in prof_old
    assert "skipped" in prof_old["fund"]["note"]


def test_find_snapshot_date_rejects_unpadded_as_of(mock_runs):
    """'2026-9-5' sorts after every 2026-0x folder as a string, so a later
    snapshot (2026-09-26) would be served for a 5 September cutoff."""
    (mock_runs / "2026-09-26").mkdir()
    (mock_runs / "2026-09-26" / "fundamentals.csv").write_text("etf\nAAA\n")
    with pytest.raises(ValueError):
        fu.find_snapshot_date("2026-9-5", runs_dir=mock_runs)


def test_snapshot_from_pre_v2_pack_is_stamped_v1_arithmetic(mock_runs):
    """An --as-of run fed from an old pack must say its multiples are arithmetic."""
    fund_df, _, _ = fu.load_snapshot("2026-09-01", runs_dir=mock_runs)
    assert set(fund_df["rollup_method"]) == {"v1-arithmetic"}
