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


def _facts_with_signals(n: int) -> pd.DataFrame:
    import prior

    signs = prior.configured_signals(brief.RUN_CONFIG)
    rows = [{"ticker": f"F{i:02d}", "close": 10.0, **{s: i / 100 for s in signs}} for i in range(n)]
    return pd.DataFrame(rows).set_index("ticker")


def _build(tmp_path, monkeypatch, facts):
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)
    monkeypatch.setattr(brief, "ranking_universe", lambda: list(facts.index))
    return brief.build(list(facts.index), outdir=tmp_path / "custom", with_fundamentals=False)


def test_build_writes_the_evidence_prior_for_a_full_cross_section(tmp_path, monkeypatch):
    out = _build(tmp_path, monkeypatch, _facts_with_signals(30))
    table = pd.read_csv(out / "prior.csv", index_col="ticker")
    assert (
        table.loc["F29", "prior_tercile"] == "top" and table.loc["F00", "prior_tercile"] == "bottom"
    )
    assert "prior_pctile" in (out / "prior.md").read_text()
    assert {"prior.csv", "prior.md"} <= set(brief.GENERATED_FILES)


def test_build_writes_no_prior_when_too_few_funds_can_be_ranked(tmp_path, monkeypatch):
    out = _build(tmp_path, monkeypatch, _facts_with_signals(3))
    assert not (out / "prior.csv").exists() and not (out / "prior.md").exists()


def test_bad_prior_config_fails_before_the_old_pack_is_cleared(tmp_path, monkeypatch):
    out = _completed_run(tmp_path / "custom")
    (out / "facts.md").write_text("previous")
    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)
    monkeypatch.setattr(brief, "RUN_CONFIG", {**brief.RUN_CONFIG, "prior_signals": {"ret_6m": 2}})

    with pytest.raises(ValueError, match="prior_signals"):
        brief.build(["AAA"], outdir=out, force=True, with_fundamentals=False)

    assert (out / "run_meta.json").exists() and (out / "facts.md").read_text() == "previous"


def test_run_config_always_carries_prior_signals():
    import etf_universe
    import prior

    assert prior.configured_signals(etf_universe.load_run_config())


def test_build_writes_dated_catalysts_when_the_calendar_answers(tmp_path, monkeypatch):
    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    table = pd.DataFrame(
        {"earn_weight_7d": [0.2], "next_earnings": ["NVDA 11-17 amc (20.0%)"]},
        index=pd.Index(["AAA"], name="etf"),
    )
    seen = []

    def fake(cons):
        seen.append(cons)
        return table

    monkeypatch.setattr(brief.catalysts, "pack_catalysts", fake)
    out = _build(tmp_path, monkeypatch, facts)  # no fundamentals pass in this helper
    assert not (out / "catalysts.csv").exists() and seen == []  # nothing to join without holdings
    assert "catalysts.csv" in brief.GENERATED_FILES


def test_catalysts_follow_the_constituents_and_a_missing_answer_writes_no_file(
    tmp_path, monkeypatch
):
    import fundamentals as fu

    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    fund = pd.DataFrame([{"etf": "AAA", "weight_covered": 0.5}]).set_index("etf")
    cons = pd.DataFrame([{"etf": "AAA", "symbol": "NVDA", "weight": 0.2}])
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)
    monkeypatch.setattr(brief, "ranking_universe", lambda: ["AAA"])
    monkeypatch.setattr(
        fu, "fundamentals_table", lambda ticks, with_constituents=True: (fund, cons)
    )
    table = pd.DataFrame({"earn_weight_7d": [0.2]}, index=pd.Index(["AAA"], name="etf"))
    monkeypatch.setattr(brief.catalysts, "pack_catalysts", lambda c: table if c is cons else None)

    out = brief.build(["AAA"], outdir=tmp_path / "with")
    assert pd.read_csv(out / "catalysts.csv", index_col="etf").loc["AAA", "earn_weight_7d"] == 0.2

    monkeypatch.setattr(brief.catalysts, "pack_catalysts", lambda c: None)  # no key, or it failed
    out = brief.build(["AAA"], outdir=tmp_path / "without")
    assert not (out / "catalysts.csv").exists() and (out / "run_meta.json").exists()


def test_build_writes_flows_and_analyst_trends_when_their_sources_answer(tmp_path, monkeypatch):
    import fundamentals as fu

    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    fund = pd.DataFrame([{"etf": "AAA", "weight_covered": 0.5}]).set_index("etf")
    cons = pd.DataFrame([{"etf": "AAA", "symbol": "NVDA", "weight": 0.2}])
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)
    monkeypatch.setattr(brief, "ranking_universe", lambda: ["AAA"])
    monkeypatch.setattr(
        fu, "fundamentals_table", lambda ticks, with_constituents=True: (fund, cons)
    )
    flows = pd.DataFrame({"net_flow_3m_pct": [0.04]}, index=pd.Index(["AAA"], name="etf"))
    trends = pd.DataFrame({"rec_chg_3m_wt": [0.1]}, index=pd.Index(["AAA"], name="etf"))
    monkeypatch.setattr(
        brief.edgar, "pack_flows", lambda ticks: flows if ticks == ["AAA"] else None
    )
    monkeypatch.setattr(
        brief.analyst_trends, "pack_trends", lambda c: trends if c is cons else None
    )

    out = brief.build(["AAA"], outdir=tmp_path / "with")
    assert pd.read_csv(out / "flows.csv", index_col="etf").loc["AAA", "net_flow_3m_pct"] == 0.04
    assert (
        pd.read_csv(out / "analyst_trends.csv", index_col="etf").loc["AAA", "rec_chg_3m_wt"] == 0.1
    )
    assert {"flows.csv", "analyst_trends.csv"} <= set(brief.GENERATED_FILES)

    monkeypatch.setattr(brief.edgar, "pack_flows", lambda ticks: None)
    monkeypatch.setattr(brief.analyst_trends, "pack_trends", lambda c: None)
    out = brief.build(["AAA"], outdir=tmp_path / "without")
    assert not (out / "flows.csv").exists() and not (out / "analyst_trends.csv").exists()


def test_filings_are_read_before_the_fundamentals_pass(tmp_path, monkeypatch):
    """The look-through takes names past the top ten from the filing cache pack_flows fills."""
    import fundamentals as fu

    order = []
    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    fund = pd.DataFrame([{"etf": "AAA", "weight_covered": 0.5}]).set_index("etf")
    cons = pd.DataFrame([{"etf": "AAA", "symbol": "NVDA", "weight": 0.2}])
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)
    monkeypatch.setattr(brief, "ranking_universe", lambda: ["AAA"])
    monkeypatch.setattr(brief.edgar, "pack_flows", lambda ticks: order.append("filings"))
    monkeypatch.setattr(
        fu,
        "fundamentals_table",
        lambda ticks, with_constituents=True: (order.append("fundamentals"), (fund, cons))[1],
    )
    out = brief.build(["AAA"], outdir=tmp_path / "p")
    assert order == ["filings", "fundamentals"]
    # the stub holding carries no figures at all: the pack says so
    assert json.loads((out / "run_meta.json").read_text())["holdings_without_data_share"] == 1.0


def test_a_point_in_time_pack_carries_no_flows_or_trends(tmp_path, monkeypatch):
    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)
    monkeypatch.setattr(brief, "ranking_universe", lambda: ["AAA"])
    monkeypatch.setattr(brief.edgar, "pack_flows", lambda ticks: pytest.fail("not for a past date"))
    out = brief.build(["AAA"], outdir=tmp_path / "p", as_of="2026-06-30", with_fundamentals=False)
    assert not (out / "flows.csv").exists()


def test_build_writes_fmp_ratings_live_and_as_of(tmp_path, monkeypatch):
    """The rating history has months, so a point-in-time pack gets it too, cut at as_of."""
    import fundamentals as fu

    facts = pd.DataFrame([{"ticker": "AAA", "close": 10.0}]).set_index("ticker")
    macro_snap = pd.DataFrame([{"proxy": "^TNX", "last": 4.2}]).set_index("proxy")
    fund = pd.DataFrame([{"etf": "AAA", "weight_covered": 0.5}]).set_index("etf")
    cons = pd.DataFrame([{"etf": "AAA", "symbol": "NVDA", "weight": 0.2}])
    monkeypatch.setattr(brief.collect, "collect_watchlist", lambda *a, **k: facts)
    monkeypatch.setattr(brief.macro, "snapshot", lambda **k: macro_snap)
    monkeypatch.setattr(brief, "ranking_universe", lambda: ["AAA"])
    monkeypatch.setattr(fu, "fundamentals_table", lambda ticks, **k: (fund, cons))
    monkeypatch.setattr(fu, "find_snapshot_date", lambda as_of: "2026-06-01")
    seen = []

    def ratings(c, as_of=None):
        seen.append(as_of)
        idx = pd.Index(["AAA"], name="etf")
        return pd.DataFrame({"fmp_rec_chg_3m_wt": [0.2]}, index=idx) if c is cons else None

    monkeypatch.setattr(brief.fmp, "pack_ratings", ratings)

    out = brief.build(["AAA"], outdir=tmp_path / "live")
    table = pd.read_csv(out / "fmp_ratings.csv", index_col="etf")
    assert table.loc["AAA", "fmp_rec_chg_3m_wt"] == 0.2
    assert "fmp_ratings.csv" in brief.GENERATED_FILES
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["fmp_key_present"] is False and meta["fmp_calls_stopped"] is False

    out = brief.build(["AAA"], as_of="2026-06-30", outdir=tmp_path / "asof")
    assert (out / "fmp_ratings.csv").exists() and seen == [None, "2026-06-30"]

    monkeypatch.setattr(brief.fmp, "pack_ratings", lambda c, as_of=None: None)  # no key
    out = brief.build(["AAA"], outdir=tmp_path / "without")
    assert not (out / "fmp_ratings.csv").exists()
