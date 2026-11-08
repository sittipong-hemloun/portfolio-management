from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

import snapshots as sn


def _fake_table(tickers, with_constituents=False):
    fund = pd.DataFrame(
        {"est_rev_growth_1y": [0.1] * len(tickers)}, index=pd.Index(tickers, name="etf")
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
    out = sn.write_snapshot(["IBB", "SMH"], out_root=tmp_path, date="2026-11-13")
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


def _failed_table(tickers, with_constituents=False):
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
    def table(tickers, with_constituents=False):
        fund, cons = _fake_table(tickers)
        fund["error"] = "no_holdings"
        return fund, cons

    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", table)
    with pytest.raises(sn.SnapshotEmpty):
        sn.write_snapshot(["IBB"], out_root=tmp_path, date="2026-11-13")
    assert not (tmp_path / "2026-11-13").exists()


def test_partial_failure_is_written(tmp_path, patched, monkeypatch):
    def table(tickers, with_constituents=False):
        fund, cons = _fake_table(tickers)
        fund["error"] = [None] + ["no_holdings"] * (len(tickers) - 1)
        return fund, cons

    monkeypatch.setattr(sn.fundamentals, "fundamentals_table", table)
    out = sn.write_snapshot(["IBB", "SMH"], out_root=tmp_path, date="2026-11-13")
    assert (out / "fundamentals.csv").exists()


def test_main_codes(tmp_path, patched, capsys):
    argv = ["--tickers", "IBB", "--out-root", str(tmp_path)]
    assert sn.main(argv) == 0
    capsys.readouterr()
    assert sn.main(argv) == 1
    assert "exists" in capsys.readouterr().err.lower()
    assert sn.main(argv + ["--force"]) == 0
