"""dolthub: parsing, chunking, splitting on the row limit, and the on-disk cache. Offline."""

from __future__ import annotations

import re
import urllib.error

import numpy as np
import pandas as pd
import pytest

import dolthub as dh


def _doc(rows, status="Success"):
    return {"query_execution_status": status, "rows": rows}


ROW = {
    "date": "2023-06-04",
    "act_symbol": "NVDA",
    "period": "Next Year",
    "period_end_date": "2025-01-31",
    "consensus": "60000000000",
    "year_ago": "30000000000",
}
DAY = pd.Timestamp("2023-06-04")
PERIODS = ["Next Year"]


def _symbols_in(sql: str) -> list[str]:
    inside = re.search(r"act_symbol IN \((.*?)\)", sql).group(1)
    return re.findall(r"'([^']*)'", inside)


def _row_fetch(log: list[str], limit: int | None = None, bad: str | None = None):
    def fetch(sql: str) -> dict:
        log.append(sql)
        syms = _symbols_in(sql)
        if bad and bad in syms:
            raise urllib.error.URLError("boom")
        if limit is not None and len(syms) > limit:
            return _doc([], "RowLimit")
        return _doc([{**ROW, "act_symbol": s} for s in syms])

    return fetch


def _snap(fetch, cache, symbols, **kw):
    return dh.fetch_snapshot(
        "sales_estimate",
        DAY,
        symbols,
        PERIODS,
        fetch=fetch,
        cache_dir=cache,
        pause=0,
        sleep=lambda s: None,
        **kw,
    )


def test_parse_rows_types_values_and_blanks():
    df = dh.parse_rows(_doc([ROW, {**ROW, "act_symbol": "X", "year_ago": None}]))
    assert list(df.columns) == dh.COLS
    assert df.loc[0, "consensus"] == 6e10 and np.isnan(df.loc[1, "year_ago"])
    assert df.loc[0, "date"] == pd.Timestamp("2023-06-04")


def test_parse_rows_raises_row_limit_and_other_errors_apart():
    with pytest.raises(dh.DoltError) as e:
        dh.parse_rows(_doc([], "RowLimit"))
    assert e.value.row_limit
    with pytest.raises(dh.DoltError) as e:
        dh.parse_rows(_doc([], "Error"))
    assert not e.value.row_limit


def test_chunks_stay_under_the_row_budget():
    out = dh.chunks([f"S{i}" for i in range(1000)], n_periods=2, budget=900)
    assert all(len(c) * 2 <= 900 for c in out) and sum(map(len, out)) == 1000


def test_row_limit_splits_the_chunk_and_still_returns_every_row(tmp_path):
    log: list[str] = []
    syms = [f"S{i}" for i in range(8)]
    rows, failed = _snap(_row_fetch(log, limit=3), tmp_path, syms)
    assert sorted(rows["act_symbol"]) == sorted(syms) and failed == []
    assert len(log) > 1


def test_a_failing_chunk_is_reported_and_not_cached_as_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(dh, "ROW_BUDGET", 1)  # one symbol per chunk
    rows, failed = _snap(_row_fetch([], bad="BAD1"), tmp_path, ["A", "BAD1", "B"])
    assert failed == ["BAD1"] and sorted(rows["act_symbol"]) == ["A", "B"]
    log: list[str] = []
    rows, failed = _snap(_row_fetch(log), tmp_path, ["A", "BAD1", "B"])
    assert failed == [] and sorted(rows["act_symbol"]) == ["A", "B", "BAD1"]
    assert all(_symbols_in(q) == ["BAD1"] for q in log) and log


def test_failed_chunk_is_retried_max_retries_times_with_pause(tmp_path):
    log: list[str] = []
    naps: list[float] = []
    _, failed = dh.fetch_snapshot(
        "sales_estimate",
        DAY,
        ["BAD1"],
        PERIODS,
        fetch=_row_fetch(log, bad="BAD1"),
        cache_dir=tmp_path,
        pause=0.5,
        sleep=naps.append,
    )
    assert failed == ["BAD1"] and len(log) == dh.MAX_RETRIES and naps


def test_a_cached_date_is_not_fetched_again_and_only_new_symbols_are_asked(tmp_path):
    _snap(_row_fetch([]), tmp_path, ["A", "B"])
    log: list[str] = []
    _snap(_row_fetch(log), tmp_path, ["A", "B", "C"])
    assert len(log) == 1 and "'C'" in log[0] and "'A'" not in log[0]
    log2: list[str] = []
    rows, failed = _snap(_row_fetch(log2), tmp_path, ["A", "B", "C"])
    assert log2 == [] and failed == []
    assert sorted(rows["act_symbol"]) == ["A", "B", "C"]


def test_symbols_with_forbidden_characters_never_reach_sql(tmp_path):
    log: list[str] = []
    rows, failed = _snap(_row_fetch(log), tmp_path, ["NVDA", "X'); DROP", "brk.b"])
    assert failed == [] and log
    assert all("DROP" not in q for q in log)
    assert "'NVDA'" in log[0] and "'BRK.B'" in log[0]


def test_sql_shape(tmp_path):
    log: list[str] = []
    _snap(_row_fetch(log), tmp_path, ["NVDA"])
    assert log[0] == (
        "SELECT date, act_symbol, period, period_end_date, consensus, year_ago "
        "FROM sales_estimate WHERE date = '2023-06-04' AND act_symbol IN ('NVDA') "
        "AND period IN ('Next Year')"
    )


def test_unknown_table_is_refused():
    with pytest.raises(ValueError):
        dh.fetch_snapshot(
            "users",
            DAY,
            ["A"],
            ["Next Year"],
            fetch=lambda q: _doc([]),
            cache_dir="unused",
            pause=0,
        )


def test_has_snapshot_caches_true_and_old_false_but_not_recent_false(tmp_path):
    today = pd.Timestamp("2026-11-29")
    calls: list[str] = []

    def fetch(sql):
        calls.append(sql)
        return _doc([ROW] if "2026-01-04" in sql else [])

    old_true = pd.Timestamp("2026-01-04")
    old_false = pd.Timestamp("2026-01-11")
    recent = pd.Timestamp("2026-11-22")
    for day, want in ((old_true, True), (old_false, False), (recent, False)):
        assert dh.has_snapshot(day, fetch=fetch, cache_dir=tmp_path, today=today) is want
    n = len(calls)
    for day, want in ((old_true, True), (old_false, False)):
        assert dh.has_snapshot(day, fetch=fetch, cache_dir=tmp_path, today=today) is want
    assert len(calls) == n  # both answers came from disk
    dh.has_snapshot(recent, fetch=fetch, cache_dir=tmp_path, today=today)
    assert len(calls) == n + 1  # a recent False is asked again


def test_has_snapshot_retries_with_pause_then_succeeds(tmp_path):
    n = {"k": 0}
    naps: list[float] = []

    def fetch(sql):
        n["k"] += 1
        if n["k"] <= 2:
            raise urllib.error.URLError("boom")
        return _doc([ROW])

    ok = dh.has_snapshot(
        DAY,
        fetch=fetch,
        cache_dir=tmp_path,
        today=pd.Timestamp("2026-11-29"),
        pause=0.5,
        sleep=naps.append,
    )
    assert ok is True and n["k"] == 3 and len(naps) == 2


def test_has_snapshot_raises_after_max_retries_and_caches_nothing(tmp_path):
    n = {"k": 0}

    def fetch(sql):
        n["k"] += 1
        raise urllib.error.URLError("boom")

    with pytest.raises(dh.DoltError):
        dh.has_snapshot(
            DAY,
            fetch=fetch,
            cache_dir=tmp_path,
            today=pd.Timestamp("2026-11-29"),
            pause=0,
            sleep=lambda s: None,
        )
    assert n["k"] == dh.MAX_RETRIES and not list(tmp_path.glob("*"))


def test_symbol_na_survives_the_cache(tmp_path):
    rows, _ = _snap(_row_fetch([]), tmp_path, ["NA", "NULL"])
    assert sorted(rows["act_symbol"]) == ["NA", "NULL"]
    log2: list[str] = []
    rows, failed = _snap(_row_fetch(log2), tmp_path, ["NA", "NULL"])
    assert log2 == [] and failed == [] and sorted(rows["act_symbol"]) == ["NA", "NULL"]


def test_error_status_chunk_is_retried_then_failed_and_not_asked(tmp_path):
    log: list[str] = []

    def fetch(sql):
        log.append(sql)
        return {"query_execution_status": "Error", "rows": []}

    rows, failed = _snap(fetch, tmp_path, ["A"])
    assert failed == ["A"] and len(log) == dh.MAX_RETRIES and rows.empty
    log2: list[str] = []
    _snap(_row_fetch(log2), tmp_path, ["A"])
    assert len(log2) == 1
