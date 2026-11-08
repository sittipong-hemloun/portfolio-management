"""Output-folder rules for brief.py — offline, tmp dirs only.

A dated run folder is an immutable record. These tests pin down that nothing
(a same-day rerun, a point-in-time run, a ticker subset) silently replaces one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import brief
import fundamentals as fu


def _completed_run(path):
    path.mkdir(parents=True)
    (path / "run_meta.json").write_text("{}")
    return path


def test_live_full_run_goes_to_dated_folder(tmp_path):
    out = brief.resolve_outdir("2026-09-26", runs_root=tmp_path)
    assert out == tmp_path / "2026-09-26"


def test_existing_run_is_refused_without_force(tmp_path):
    _completed_run(tmp_path / "2026-09-26")
    with pytest.raises(FileExistsError, match="--force"):
        brief.resolve_outdir("2026-09-26", runs_root=tmp_path)


def test_force_allows_overwrite(tmp_path):
    _completed_run(tmp_path / "2026-09-26")
    out = brief.resolve_outdir("2026-09-26", runs_root=tmp_path, force=True)
    assert out == tmp_path / "2026-09-26"


def test_partial_folder_without_run_meta_is_not_protected(tmp_path):
    """A crashed run leaves files but no run_meta.json; re-running may replace it."""
    (tmp_path / "2026-09-26").mkdir()
    (tmp_path / "2026-09-26" / "facts.csv").write_text("x")
    assert brief.resolve_outdir("2026-09-26", runs_root=tmp_path) == tmp_path / "2026-09-26"


def test_as_of_run_never_lands_in_a_live_dated_folder(tmp_path):
    """--as-of 2026-09-12 used to write into runs/2026-09-12/, over the live run."""
    _completed_run(tmp_path / "2026-09-12")
    out = brief.resolve_outdir("2026-09-12", as_of="2026-09-12", runs_root=tmp_path)
    assert out == tmp_path / "asof" / "2026-09-12"


def test_ticker_subset_goes_to_adhoc_folder(tmp_path):
    _completed_run(tmp_path / "2026-09-26")
    out = brief.resolve_outdir("2026-09-26", tickers=["DRAM", "KBWB"], runs_root=tmp_path)
    assert out == tmp_path / "adhoc" / "2026-09-26_DRAM-KBWB"


def test_long_ticker_subset_gets_short_unique_name(tmp_path):
    a = brief.resolve_outdir("2026-09-26", tickers=list("ABCDEFG"), runs_root=tmp_path)
    b = brief.resolve_outdir("2026-09-26", tickers=list("ABCDEFH"), runs_root=tmp_path)
    assert a.parent == tmp_path / "adhoc"
    assert a != b
    assert len(a.name) < 40


def test_ticker_label_is_filesystem_safe(tmp_path):
    out = brief.resolve_outdir("2026-09-26", tickers=["BRK.B", "^VIX"], runs_root=tmp_path)
    assert "/" not in out.name and "^" not in out.name


def test_explicit_outdir_is_also_guarded(tmp_path):
    target = _completed_run(tmp_path / "custom")
    with pytest.raises(FileExistsError):
        brief.resolve_outdir("2026-09-26", outdir=target, runs_root=tmp_path)


def test_only_live_full_runs_are_indexed_into_duckdb():
    """db.save_run keys parquet by folder name: runs/asof/2026-06-30 would
    overwrite the live 2026-06-30.parquet."""
    assert brief.is_canonical_run(as_of=None, tickers=None, outdir=None)
    assert not brief.is_canonical_run(as_of="2026-06-30", tickers=None, outdir=None)
    assert not brief.is_canonical_run(as_of=None, tickers=["GDXJ"], outdir=None)
    assert not brief.is_canonical_run(as_of=None, tickers=None, outdir="elsewhere")


def test_build_refuses_before_fetching_anything(tmp_path, monkeypatch):
    target = _completed_run(tmp_path / "custom")

    def _no_fetch(*a, **k):
        raise AssertionError("fetched data before checking the output folder")

    monkeypatch.setattr(brief.collect, "collect_watchlist", _no_fetch)
    with pytest.raises(FileExistsError):
        brief.build(outdir=target)


def test_snapshot_lookup_ignores_non_date_folders(tmp_path):
    """asof/ and adhoc/ packs, or a renamed '2026-08-20-rerun', must never be
    mistaken for a live snapshot."""
    for name in ("2026-08-15", "2026-08-20-rerun"):
        (tmp_path / name).mkdir()
        pd.DataFrame([{"etf": "AAA"}]).to_csv(tmp_path / name / "fundamentals.csv", index=False)
    assert fu.find_snapshot_date("2026-09-01", runs_dir=tmp_path) == "2026-08-15"


def test_force_rebuild_clears_stale_generated_files_but_keeps_write_ups(tmp_path, monkeypatch):
    """--force --no-fundamentals used to leave the previous fundamentals.csv in place,
    labelled by the new run_meta.json as skipped."""
    out = _completed_run(tmp_path / "custom")
    for name in ("fundamentals.csv", "constituents.csv", "facts.md"):
        (out / name).write_text("stale")
    (out / "REPORT.md").write_text("analyst write-up")

    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)

    brief.build(["AAA"], outdir=out, force=True, with_fundamentals=False)

    assert not (out / "fundamentals.csv").exists()
    assert not (out / "constituents.csv").exists()
    assert (out / "facts.md").read_text() != "stale"
    assert (out / "REPORT.md").read_text() == "analyst write-up"
    assert json.loads((out / "run_meta.json").read_text())["fundamentals_source"] == "skipped"


def test_failed_force_rebuild_leaves_the_old_pack_intact(tmp_path, monkeypatch):
    """Clearing must wait until every fetch succeeded: a network error mid-run
    used to leave neither the old pack nor a new one."""
    out = _completed_run(tmp_path / "custom")
    (out / "fundamentals.csv").write_text("previous")

    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)

    def _down(**k):
        raise ConnectionError("network down")

    monkeypatch.setattr(brief.macro, "snapshot", _down)
    with pytest.raises(ConnectionError):
        brief.build(["AAA"], outdir=out, force=True, with_fundamentals=False)

    assert (out / "run_meta.json").exists()
    assert (out / "fundamentals.csv").read_text() == "previous"


def test_build_writes_the_correlation_matrix(tmp_path, monkeypatch):
    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    facts.attrs["correlation_1y"] = {
        "AAA": {"AAA": 1.0, "BBB": 0.5},
        "BBB": {"AAA": 0.5, "BBB": 1.0},
    }
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)

    out = brief.build(["AAA"], outdir=tmp_path / "custom", with_fundamentals=False)

    corr = pd.read_csv(out / "correlation_1y.csv", index_col="ticker")
    assert corr.loc["AAA", "BBB"] == pytest.approx(0.5)
    assert "correlation_1y.csv" in brief.GENERATED_FILES


def test_search_ignore_covers_every_generated_file():
    """`.ignore` hides generated pack files from ripgrep-based code search; a new
    file in GENERATED_FILES must be listed there too or it floods search again."""
    ignore = (Path(__file__).resolve().parent.parent / ".ignore").read_text()
    lines = {ln.strip() for ln in ignore.splitlines()}
    missing = [f for f in brief.GENERATED_FILES if f"analysis/runs/**/{f}" not in lines]
    assert not missing, f"add to .ignore: {missing}"
