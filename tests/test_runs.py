"""Run discovery + loading (src/runs.py) against synthetic packs. Offline."""

from __future__ import annotations

import json

import pandas as pd
import pytest

import runs


def _pack(root, date, *, facts=None, fundamentals=None, complete=True):
    d = root / date
    d.mkdir(parents=True)
    if complete:
        (d / "run_meta.json").write_text(json.dumps({"run_date": date, "git_sha": "abc"}))
    if facts is not None:
        pd.DataFrame(facts).to_csv(d / "facts.csv", index=False)
    if fundamentals is not None:
        pd.DataFrame(fundamentals).to_csv(d / "fundamentals.csv", index=False)
    return d


def test_list_runs_only_completed_live_dated_folders(tmp_path):
    _pack(tmp_path, "2026-10-02")
    _pack(tmp_path, "2026-09-26")
    _pack(tmp_path, "2026-09-30", complete=False)  # no run_meta.json -> unfinished
    (tmp_path / "asof" / "2026-06-30").mkdir(parents=True)
    (tmp_path / "asof" / "2026-06-30" / "run_meta.json").write_text("{}")
    (tmp_path / "adhoc").mkdir()
    (tmp_path / "2026-9-5").mkdir()  # not zero-padded
    assert runs.list_runs(tmp_path) == ["2026-09-26", "2026-10-02"]


def test_list_runs_missing_dir_is_empty(tmp_path):
    assert runs.list_runs(tmp_path / "nope") == []


def test_load_run_indexes_tables_and_tolerates_absent_ones(tmp_path):
    _pack(
        tmp_path,
        "2026-10-02",
        facts=[{"ticker": "AIS", "close": 76.1, "quote_date": "2026-10-01"}],
    )
    r = runs.load_run("2026-10-02", tmp_path)
    assert r.meta["git_sha"] == "abc"
    assert list(r.facts.index) == ["AIS"]
    assert r.fundamentals is None and r.constituents is None and r.macro is None
    assert r.macro_ratios is None


def test_load_run_rejects_incomplete_or_malformed(tmp_path):
    _pack(tmp_path, "2026-09-30", complete=False)
    with pytest.raises(FileNotFoundError):
        runs.load_run("2026-09-30", tmp_path)
    with pytest.raises(FileNotFoundError):
        runs.load_run("../etc", tmp_path)


def test_facts_history_pivots_by_quote_date_and_skips_runs_without_the_metric(tmp_path):
    _pack(
        tmp_path,
        "2026-09-26",
        facts=[
            {"ticker": "AIS", "ret_1m": 0.10, "quote_date": "2026-09-25"},
            {"ticker": "URA", "ret_1m": 0.01, "quote_date": "2026-09-25"},
        ],
    )
    _pack(
        tmp_path, "2026-09-28", facts=[{"ticker": "AIS", "close": 70.0, "quote_date": "2026-09-27"}]
    )
    _pack(
        tmp_path,
        "2026-10-02",
        facts=[
            {"ticker": "AIS", "ret_1m": 0.15, "quote_date": "2026-10-01"},
            {"ticker": "URA", "ret_1m": 0.02, "quote_date": "2026-10-01"},
        ],
    )
    h = runs.facts_history("ret_1m", ["AIS", "URA"], tmp_path)
    assert list(h.index) == ["2026-09-25", "2026-10-01"]
    assert h.loc["2026-10-01", "AIS"] == pytest.approx(0.15)
    assert h.loc["2026-09-25", "URA"] == pytest.approx(0.01)


def test_facts_history_later_run_wins_a_shared_quote_date(tmp_path):
    for date, v in (("2026-10-01", 0.10), ("2026-10-02", 0.11)):
        _pack(tmp_path, date, facts=[{"ticker": "AIS", "ret_1m": v, "quote_date": "2026-10-01"}])
    h = runs.facts_history("ret_1m", ["AIS"], tmp_path)
    assert len(h) == 1 and h.loc["2026-10-01", "AIS"] == pytest.approx(0.11)


def test_facts_history_empty_when_nothing_matches(tmp_path):
    _pack(
        tmp_path, "2026-10-02", facts=[{"ticker": "AIS", "ret_1m": 0.1, "quote_date": "2026-10-01"}]
    )
    assert runs.facts_history("ret_1m", ["ZZZ"], tmp_path).empty
    assert runs.facts_history("nope", ["AIS"], tmp_path).empty


def test_facts_history_keeps_only_current_method_points_for_changed_metrics(tmp_path):
    """ret_ytd / sortino_1y changed formula in v2; a v1 point on the same chart
    would show a jump that is a code change, not a market move."""
    import analytics as ta

    _pack(
        tmp_path,
        "2026-10-02",  # pre-stamp pack: no facts_method column -> v1
        facts=[{"ticker": "SMH", "ret_ytd": 0.689, "rsi14": 60.0, "quote_date": "2026-10-02"}],
    )
    _pack(
        tmp_path,
        "2026-10-05",
        facts=[
            {
                "ticker": "SMH",
                "ret_ytd": 0.751,
                "rsi14": 62.0,
                "quote_date": "2026-10-05",
                "facts_method": ta.FACTS_METHOD,
            }
        ],
    )
    ytd = runs.facts_history("ret_ytd", ["SMH"], tmp_path)
    assert list(ytd.index) == ["2026-10-05"]
    # unchanged formulas keep their full history
    assert list(runs.facts_history("rsi14", ["SMH"], tmp_path).index) == [
        "2026-10-02",
        "2026-10-05",
    ]


def test_load_run_stamps_legacy_facts_method(tmp_path):
    import analytics as ta

    _pack(tmp_path, "2026-10-02", facts=[{"ticker": "SMH", "close": 1.0}])
    assert set(runs.load_run("2026-10-02", tmp_path).facts["facts_method"]) == {
        ta.LEGACY_FACTS_METHOD
    }


def test_facts_history_keeps_each_metric_from_the_method_it_became_comparable(tmp_path):
    """v3 changed only the macro betas: ret_ytd from a v2 pack still belongs on
    the chart, beta_tnx_1y from a v2 pack (yield % change) does not."""
    for date, method, beta in (("2026-10-05", "v2", -0.58), ("2026-10-06", "v3", -0.13)):
        _pack(
            tmp_path,
            date,
            facts=[
                {
                    "ticker": "TLT",
                    "ret_ytd": 0.01,
                    "beta_tnx_1y": beta,
                    "quote_date": date,
                    "facts_method": method,
                }
            ],
        )
    assert list(runs.facts_history("ret_ytd", ["TLT"], tmp_path).index) == [
        "2026-10-05",
        "2026-10-06",
    ]
    assert list(runs.facts_history("beta_tnx_1y", ["TLT"], tmp_path).index) == ["2026-10-06"]


def test_load_run_loads_extra_pack_tables_and_reports(tmp_path):
    d = _pack(tmp_path, "2026-12-04", facts=[{"ticker": "SMH", "close": 100.0}])
    pd.DataFrame([{"etf": "SMH", "fmp_rec_chg_3m_wt": 0.05}]).to_csv(
        d / "fmp_ratings.csv", index=False
    )
    pd.DataFrame([{"etf": "SMH", "earn_weight_7d": 0.12}]).to_csv(d / "catalysts.csv", index=False)
    pd.DataFrame([{"ticker": "SMH", "SMH": 1.0}]).to_csv(d / "correlation_1y.csv", index=False)
    (d / "REPORT.md").write_text("# Report", encoding="utf-8")
    (d / "README.md").write_text("# Ignore me", encoding="utf-8")

    r = runs.load_run("2026-12-04", tmp_path)
    assert r.fmp_ratings is not None and r.fmp_ratings.loc["SMH", "fmp_rec_chg_3m_wt"] == 0.05
    assert r.catalysts is not None and r.catalysts.loc["SMH", "earn_weight_7d"] == 0.12
    assert r.correlation_1y is not None and r.correlation_1y.loc["SMH", "SMH"] == 1.0
    assert r.report_files is not None and list(r.report_files) == ["REPORT.md"]


def test_fundamentals_history_merges_snapshots_and_filters_multiples(tmp_path):
    runs_dir = tmp_path / "runs"
    snaps_dir = tmp_path / "snapshots"
    _pack(
        runs_dir,
        "2026-10-01",
        fundamentals=[{"etf": "SMH", "est_rev_growth_1y_lookthru": 0.20, "fwd_pe_wt": 35.0}],
    )
    _pack(
        runs_dir,
        "2026-12-04",
        fundamentals=[
            {
                "etf": "SMH",
                "est_rev_growth_1y_lookthru": 0.25,
                "fwd_pe_wt": 24.0,
                "rollup_method": "v2-harmonic",
            }
        ],
    )
    sdir = snaps_dir / "2026-11-20"
    sdir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "etf": "SMH",
                "est_rev_growth_1y_lookthru": 0.22,
                "fwd_pe_wt": 25.0,
                "rollup_method": "v2-harmonic",
            }
        ]
    ).to_csv(sdir / "fundamentals.csv", index=False)

    growth = runs.fundamentals_history(
        "est_rev_growth_1y_lookthru", ["SMH"], runs_dir=runs_dir, snapshots_dir=snaps_dir
    )
    assert list(growth.index) == ["2026-10-01", "2026-11-20", "2026-12-04"]

    pe = runs.fundamentals_history("fwd_pe_wt", ["SMH"], runs_dir=runs_dir, snapshots_dir=snaps_dir)
    assert list(pe.index) == ["2026-11-20", "2026-12-04"]
