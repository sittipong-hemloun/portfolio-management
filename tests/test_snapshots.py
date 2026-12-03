from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

import snapshots as sn


def _fake_table(tickers, with_constituents=False, **kw):
    fund = pd.DataFrame(
        {"est_rev_growth_1y_lookthru": [0.1] * len(tickers)}, index=pd.Index(tickers, name="etf")
    )
    cons = pd.DataFrame(
        {"etf": tickers, "symbol": ["AAA"] * len(tickers), "weight": [0.5] * len(tickers)}
    )
    return fund, cons


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", _fake_table)
    monkeypatch.setattr(sn, "_info", lambda t: {"totalAssets": 1e9, "navPrice": 50.0})


def test_snapshot_date_new_york():
    now = datetime(2026, 11, 14, 1, 0, tzinfo=UTC)
    assert sn.snapshot_date(now) == "2026-11-13"


def test_writes_four_files(tmp_path, patched):
    out = sn.write_snapshot(["IBB", "SMH"], out_root=tmp_path, date="2026-11-13").path
    assert out == tmp_path / "2026-11-13"
    for f in (
        "fundamentals.csv",
        "constituents.csv",
        "etf_assets.csv",
        "fundamentals.csv.meta.json",
    ):
        assert (out / f).exists(), f
    assert pd.read_csv(out / "fundamentals.csv").columns[0] == "etf"


def test_second_run_raises_and_force_overwrites(tmp_path, patched):
    sn.write_snapshot(["IBB"], out_root=tmp_path, date="2026-11-13")
    with pytest.raises(FileExistsError):
        sn.write_snapshot(["IBB"], out_root=tmp_path, date="2026-11-13")
    sn.write_snapshot(["IBB", "SMH"], out_root=tmp_path, date="2026-11-13", force=True)
    assert len(pd.read_csv(tmp_path / "2026-11-13" / "fundamentals.csv")) == 2


def test_etf_assets_nan_on_bad_info(monkeypatch):
    def info(t):
        if t == "BAD":
            raise RuntimeError("boom")
        if t == "STR":
            return {"totalAssets": "1.2B", "navPrice": "n/a"}
        return {}

    monkeypatch.setattr(sn, "_info", info)
    df = sn.etf_assets(["BAD", "STR", "EMPTY"])
    assert list(df.index) == ["BAD", "STR", "EMPTY"]
    assert df[["total_assets", "nav_price"]].isna().all().all()
    assert df["fetched_at"].notna().all()


def test_etf_assets_numbers(monkeypatch):
    monkeypatch.setattr(sn, "_info", lambda t: {"totalAssets": 2e9, "navPrice": 12.5})
    df = sn.etf_assets(["X"])
    assert df.loc["X", "total_assets"] == 2e9 and not np.isnan(df.loc["X", "nav_price"])


def _failed_table(tickers, with_constituents=False, **kw):
    fund = pd.DataFrame(
        {"error": ["no_holdings"] * len(tickers)}, index=pd.Index(tickers, name="etf")
    )
    return fund, pd.DataFrame()


def test_all_failed_raises_and_writes_nothing(tmp_path, patched, monkeypatch):
    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", _failed_table)
    with pytest.raises(sn.SnapshotEmpty):
        sn.write_snapshot(["IBB", "SMH"], out_root=tmp_path, date="2026-11-13")
    assert not (tmp_path / "2026-11-13").exists()
    assert sn.main(["--tickers", "IBB", "--out-root", str(tmp_path)]) == 2


def test_all_errors_with_constituents_still_raises(tmp_path, patched, monkeypatch):
    def table(tickers, with_constituents=False, **kw):
        fund, cons = _fake_table(tickers)
        fund["error"] = "no_holdings"
        return fund, cons

    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", table)
    with pytest.raises(sn.SnapshotEmpty):
        sn.write_snapshot(["IBB"], out_root=tmp_path, date="2026-11-13")
    assert not (tmp_path / "2026-11-13").exists()


def test_partial_failure_is_written(tmp_path, patched, monkeypatch):
    def table(tickers, with_constituents=False, **kw):
        fund, cons = _fake_table(tickers)
        fund["error"] = [None] + ["no_holdings"] * (len(tickers) - 1)
        return fund, cons

    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", table)
    out = sn.write_snapshot(["IBB", "SMH"], out_root=tmp_path, date="2026-11-13").path
    assert (out / "fundamentals.csv").exists()


def test_main_codes(tmp_path, patched, capsys):
    argv = ["--tickers", "IBB", "--out-root", str(tmp_path)]
    assert sn.main(argv) == 0
    capsys.readouterr()
    assert sn.main(argv) == 1
    assert "exists" in capsys.readouterr().err.lower()
    assert sn.main(argv + ["--force"]) == 0


# ---- success check: estimates are the irreplaceable part ----


def _no_estimates_table(tickers, with_constituents=False, **kw):
    fund, cons = _fake_table(tickers)
    fund["est_rev_growth_1y_lookthru"] = np.nan  # rate-limited estimates call
    return fund, cons


def test_estimates_all_nan_writes_nothing_and_exits_2(tmp_path, patched, monkeypatch, capsys):
    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", _no_estimates_table)
    with pytest.raises(sn.SnapshotEmpty, match="estimates"):
        sn.write_snapshot(["IBB", "SMH"], out_root=tmp_path, date="2026-11-13")
    assert not (tmp_path / "2026-11-13").exists()
    rc = sn.main(["--tickers", "IBB", "SMH", "--out-root", str(tmp_path)])
    cap = capsys.readouterr()
    assert rc == 2 and not any(tmp_path.iterdir())
    assert "est_rev_growth_1y_lookthru" in cap.err
    assert "2 funds, 0 with estimates, 2 with assets" in cap.out


def test_estimates_column_absent_counts_as_empty(tmp_path, patched, monkeypatch):
    def table(tickers, with_constituents=False, **kw):
        fund, cons = _fake_table(tickers)
        return fund.drop(columns="est_rev_growth_1y_lookthru"), cons

    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", table)
    with pytest.raises(sn.SnapshotEmpty):
        sn.write_snapshot(["IBB"], out_root=tmp_path, date="2026-11-13")
    assert not (tmp_path / "2026-11-13").exists()


def test_assets_all_nan_is_written_and_exits_3(tmp_path, patched, monkeypatch, capsys):
    monkeypatch.setattr(sn, "_info", lambda t: {})
    rc = sn.main(["--tickers", "IBB", "SMH", "--out-root", str(tmp_path)])
    cap = capsys.readouterr()
    assert rc == 3
    (out,) = list(tmp_path.iterdir())
    assert (out / "fundamentals.csv").exists() and (out / "etf_assets.csv").exists()
    assert "2 funds, 2 with estimates, 0 with assets" in cap.out
    assert "total_assets" in cap.err


def test_normal_run_prints_summary_and_exits_0(tmp_path, patched, monkeypatch, capsys):
    def table(tickers, with_constituents=False, **kw):
        fund, cons = _fake_table(tickers)
        fund.loc["SMH", "est_rev_growth_1y_lookthru"] = np.nan  # one fund without consensus
        return fund, cons

    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", table)
    rc = sn.main(["--tickers", "IBB", "SMH", "--out-root", str(tmp_path)])
    cap = capsys.readouterr()
    assert rc == 0 and cap.err == ""
    assert "2 funds, 1 with estimates, 2 with assets" in cap.out


def test_crash_between_files_leaves_no_fundamentals_csv(tmp_path, patched, monkeypatch):
    real = pd.DataFrame.to_csv

    def to_csv(self, path=None, *a, **kw):
        if str(path).endswith("etf_assets.csv"):
            raise OSError("disk full")
        return real(self, path, *a, **kw)

    monkeypatch.setattr(pd.DataFrame, "to_csv", to_csv)
    with pytest.raises(OSError):
        sn.write_snapshot(["IBB"], out_root=tmp_path, date="2026-11-13")
    assert not (tmp_path / "2026-11-13" / "fundamentals.csv").exists()
    monkeypatch.setattr(pd.DataFrame, "to_csv", real)
    out = sn.write_snapshot(["IBB"], out_root=tmp_path, date="2026-11-13").path  # no --force needed
    assert (out / "fundamentals.csv").exists()


def test_fundamentals_csv_is_written_last(tmp_path, patched, monkeypatch):
    order = []
    real = pd.DataFrame.to_csv

    def to_csv(self, path=None, *a, **kw):
        order.append(path.name)
        return real(self, path, *a, **kw)

    monkeypatch.setattr(pd.DataFrame, "to_csv", to_csv)
    out = sn.write_snapshot(["IBB"], out_root=tmp_path, date="2026-11-13").path
    assert order[-1] == "fundamentals.csv"
    assert (out / "fundamentals.csv.meta.json").stat().st_mtime_ns <= (
        out / "fundamentals.csv"
    ).stat().st_mtime_ns


def test_snapshot_does_not_ask_fmp(tmp_path, monkeypatch):
    """Snapshots keep what no source has a history of; FMP's TTM figures are not that,
    and the tracked files must not change shape with whether a key was set that week."""
    seen = {}

    def table(tickers, with_constituents=False, **kw):
        seen.update(kw)
        return _fake_table(tickers, with_constituents)

    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", table)
    monkeypatch.setattr(sn, "_info", lambda t: {"totalAssets": 1e9, "navPrice": 50.0})
    sn.write_snapshot(["AAA"], out_root=tmp_path, date="2026-12-05")
    assert seen.get("with_fmp") is False
