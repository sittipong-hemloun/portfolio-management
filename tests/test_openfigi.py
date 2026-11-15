"""OpenFIGI: CUSIP / ISIN -> US ticker. Offline (answers are fixtures)."""

from __future__ import annotations

import json

import pytest

import openfigi

_KNOWN = {"037833100": "AAPL", "67066G104": "NVDA"}


def _fetch(sent):
    def fetch(jobs, key):
        sent.append(jobs)
        return [
            {"data": [{"ticker": _KNOWN[j["idValue"]], "marketSector": "Equity"}]}
            if j["idValue"] in _KNOWN
            else {"warning": "No identifier found."}
            for j in jobs
        ]

    return fetch


def test_parse_answer_takes_the_first_equity_ticker_in_yfinance_spelling():
    doc = [
        {"data": [{"ticker": "AAPL", "marketSector": "Equity"}]},
        {"data": [{"ticker": "BRK/B", "marketSector": "Equity"}]},
        {"warning": "No identifier found."},
        {
            "data": [
                {"ticker": "XYZ 4 01/01/30", "marketSector": "Corp"},
                {"ticker": "XYZ", "marketSector": "Equity"},
            ]
        },
        {"error": "Invalid idValue"},
    ]
    assert openfigi.parse_answer(doc) == ["AAPL", "BRK-B", None, "XYZ", None]


def test_lookup_asks_in_batches_and_never_twice(tmp_path):
    sent = []
    ids = [("cusip", "037833100"), ("cusip", "67066G104"), ("isin", "KR7000720003")]
    out = openfigi.lookup(
        ids, cache_dir=tmp_path, fetch=_fetch(sent), today="2026-11-14", pause=0, jobs_per_request=2
    )
    assert out == {"037833100": "AAPL", "67066G104": "NVDA", "KR7000720003": None}
    assert [len(batch) for batch in sent] == [2, 1]
    assert sent[0][0] == {"idType": "ID_CUSIP", "idValue": "037833100", "exchCode": "US"}
    assert sent[1][0]["idType"] == "ID_ISIN"

    again = openfigi.lookup(
        ids, cache_dir=tmp_path, fetch=lambda j, k: pytest.fail("cached"), today="2026-11-20"
    )
    assert again == out


def test_a_miss_is_asked_again_after_a_month_and_a_hit_never(tmp_path):
    sent = []
    ids = [("cusip", "037833100"), ("cusip", "999999999")]
    openfigi.lookup(ids, cache_dir=tmp_path, fetch=_fetch(sent), today="2026-01-05", pause=0)
    openfigi.lookup(ids, cache_dir=tmp_path, fetch=_fetch(sent), today="2026-03-01", pause=0)
    assert [[j["idValue"] for j in batch] for batch in sent] == [
        ["037833100", "999999999"],
        ["999999999"],
    ]


def test_a_failed_request_leaves_the_ids_unknown_and_uncached(tmp_path):
    def down(jobs, key):
        raise ConnectionError("offline")

    ids = [("cusip", "037833100")]
    assert openfigi.lookup(ids, cache_dir=tmp_path, fetch=down, today="2026-11-14", pause=0) == {}
    # an error body, or an answer that does not line up with the question, is not trusted either
    for bad in ({"error": "Too Many Requests"}, [], [{"data": []}, {"data": []}]):
        out = openfigi.lookup(
            ids, cache_dir=tmp_path, fetch=lambda j, k, bad=bad: bad, today="2026-11-14", pause=0
        )
        assert out == {}
    assert (
        not (tmp_path / "map.json").exists()
        or json.loads((tmp_path / "map.json").read_text()) == {}
    )


def test_a_batch_that_fails_twice_stops_the_run_and_keeps_what_came_before(tmp_path):
    calls, waits = [], []

    def flaky(jobs, key):
        calls.append(jobs)
        if len(calls) >= 2:
            raise ConnectionError("rate limit")
        return _fetch([])(jobs, key)

    ids = [("cusip", "037833100"), ("cusip", "67066G104"), ("cusip", "111111111")]
    out = openfigi.lookup(
        ids,
        cache_dir=tmp_path,
        fetch=flaky,
        today="2026-11-14",
        pause=0,
        jobs_per_request=1,
        sleep=waits.append,
    )
    # the second batch is asked again once, after a longer wait, then the run ends
    assert out == {"037833100": "AAPL"} and len(calls) == 3
    assert waits == [openfigi.RETRY_WAIT]


def test_a_batch_that_fails_once_is_asked_again_and_the_run_goes_on(tmp_path):
    calls = []

    def hiccup(jobs, key):
        calls.append(jobs)
        if len(calls) == 2:
            raise ConnectionError("rate limit")
        return _fetch([])(jobs, key)

    ids = [("cusip", "037833100"), ("cusip", "67066G104")]
    out = openfigi.lookup(
        ids,
        cache_dir=tmp_path,
        fetch=hiccup,
        today="2026-11-14",
        pause=0,
        jobs_per_request=1,
        sleep=lambda s: None,
    )
    assert out == {"037833100": "AAPL", "67066G104": "NVDA"} and len(calls) == 3


def test_the_key_is_optional_and_raises_the_batch_size(tmp_path, monkeypatch):
    sent = []
    ids = [("cusip", f"{i:09d}") for i in range(25)]
    openfigi.lookup(ids, cache_dir=tmp_path / "a", fetch=_fetch(sent), today="2026-11-14", pause=0)
    assert [len(b) for b in sent] == [10, 10, 5]
    monkeypatch.setenv(openfigi.KEY_ENV, "k")
    sent.clear()
    openfigi.lookup(ids, cache_dir=tmp_path / "b", fetch=_fetch(sent), today="2026-11-14", pause=0)
    assert [len(b) for b in sent] == [25]
