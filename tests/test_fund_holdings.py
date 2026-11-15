"""Full fund holdings: parsing, the on-disk cache, the daily call budget, merging. Offline."""

from __future__ import annotations

import json

import pytest

import fund_holdings as fh

PROFILE = {
    "net_assets": "3300000000",
    "holdings": [
        {"symbol": "MSFT", "description": "MICROSOFT CORP", "weight": "0.0375"},
        {"symbol": "P", "description": "EVERPURE INC", "weight": "0.0462"},
        {"symbol": "n/a", "description": "CASH", "weight": "0.0100"},
        {"symbol": "ZERO", "description": "NOTHING", "weight": "0"},
        {"symbol": "IBM", "description": "IBM", "weight": "0.039"},
        {"symbol": "", "description": "BLANK", "weight": "0.02"},
        {"symbol": "BAD", "description": "BAD WEIGHT", "weight": "n/a"},
    ],
}


def test_parse_profile_keeps_real_holdings_heaviest_first():
    rows = fh.parse_profile(PROFILE)
    assert rows == [
        {"symbol": "P", "name": "EVERPURE INC", "weight": 0.0462},
        {"symbol": "IBM", "name": "IBM", "weight": 0.039},
        {"symbol": "MSFT", "name": "MICROSOFT CORP", "weight": 0.0375},
    ]
    assert fh.parse_profile({"Information": "rate limit"}) == []


def test_extend_adds_the_heaviest_new_names_and_never_duplicates_the_trusted_top():
    top = [  # yfinance's own symbols are kept as they are: they carry the exchange suffix
        {"symbol": "KAP.IL", "name": "Kazatomprom", "weight": 0.20},
        {"symbol": "CCJ", "name": "Cameco", "weight": 0.18},
    ]
    full = [
        {"symbol": "KAP", "name": "NAC KAZATOMPROM", "weight": 0.21},  # same holding, no suffix
        {"symbol": "ccj", "name": "CAMECO CORP", "weight": 0.17},
        {"symbol": "NXE", "name": "NEXGEN", "weight": 0.06},
        {"symbol": "UEC", "name": "URANIUM ENERGY", "weight": 0.05},
        {"symbol": "DNN", "name": "DENISON", "weight": 0.04},
    ]
    out = fh.extend(top, full, max_holdings=4)
    assert [h["symbol"] for h in out] == ["KAP.IL", "CCJ", "NXE", "UEC"]
    assert out[0]["weight"] == 0.20  # the top list's own weight stands
    assert fh.extend(top, full, max_holdings=2) == top  # already at the cap
    assert fh.extend(top, [], max_holdings=10) == top


def test_cache_round_trip_and_expiry(tmp_path):
    rows = fh.parse_profile(PROFILE)
    fh.write_cache("skyy", rows, tmp_path, today="2026-11-13")
    assert fh.read_cache("SKYY", tmp_path, max_age_days=30, today="2026-12-01") == rows
    assert fh.read_cache("SKYY", tmp_path, max_age_days=30, today="2026-12-20") is None  # 37 days
    assert fh.read_cache("NONE", tmp_path, max_age_days=30, today="2026-11-13") is None
    (tmp_path / "SKYY.json").write_text("{broken")
    assert fh.read_cache("SKYY", tmp_path, max_age_days=30, today="2026-11-13") is None


def test_a_cached_fund_costs_no_call(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "k")
    fh.write_cache("SKYY", fh.parse_profile(PROFILE), tmp_path, today="2026-11-13")

    def boom(ticker, key):
        raise AssertionError("no call expected")

    rows = fh.full_holdings("SKYY", fetch=boom, cache_dir=tmp_path, today="2026-11-14")
    assert rows is not None and [h["symbol"] for h in rows] == ["P", "IBM", "MSFT"]


def test_without_a_key_nothing_is_fetched(tmp_path):
    def boom(ticker, key):
        raise AssertionError("no call expected")

    assert fh.full_holdings("SKYY", fetch=boom, cache_dir=tmp_path, today="2026-11-13") is None


def test_a_fetch_is_cached_and_counted_against_the_daily_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "k")
    calls = []

    def fetch(ticker, key):
        calls.append(ticker)
        return PROFILE

    kw = dict(fetch=fetch, cache_dir=tmp_path, today="2026-11-13", daily_calls=2)
    assert len(fh.full_holdings("AAA", **kw) or []) == 3
    assert len(fh.full_holdings("AAA", **kw) or []) == 3  # second time from the cache
    assert len(fh.full_holdings("BBB", **kw) or []) == 3
    assert fh.full_holdings("CCC", **kw) is None  # the day's two calls are spent
    assert calls == ["AAA", "BBB"]
    assert json.loads((tmp_path / "_calls.json").read_text()) == {"date": "2026-11-13", "used": 2}
    # a new day has a new budget
    assert len(fh.full_holdings("CCC", **{**kw, "today": "2026-11-14"}) or []) == 3


def test_a_rate_limit_answer_spends_the_day_and_caches_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "k")
    calls = []

    def limited(ticker, key):
        calls.append(ticker)
        return {"Information": "our standard API rate limit is 25 requests per day"}

    kw = dict(fetch=limited, cache_dir=tmp_path, today="2026-11-13", daily_calls=25)
    assert fh.full_holdings("AAA", **kw) is None and fh.full_holdings("BBB", **kw) is None
    assert calls == ["AAA"] and not (tmp_path / "AAA.json").exists()


def test_a_failed_request_is_not_fatal_and_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "k")

    def down(ticker, key):
        raise ConnectionError("network down")

    kw = dict(fetch=down, cache_dir=tmp_path, today="2026-11-13")
    assert fh.full_holdings("AAA", **kw) is None and not (tmp_path / "AAA.json").exists()


def test_a_fund_with_no_holdings_is_remembered_so_it_is_not_asked_again(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "k")
    calls = []

    def empty(ticker, key):
        calls.append(ticker)
        return {"net_assets": "1", "holdings": []}

    kw = dict(fetch=empty, cache_dir=tmp_path, today="2026-11-13")
    assert fh.full_holdings("UUP", **kw) is None and fh.full_holdings("UUP", **kw) is None
    assert calls == ["UUP"]


@pytest.mark.parametrize(
    "symbol,root", [("KAP.IL", "KAP"), (" ccj ", "CCJ"), ("BRK-B", "BRK"), ("BRK.B", "BRK")]
)
def test_symbols_match_on_their_root(symbol, root):
    assert fh.root(symbol) == root


BURST = {
    "Information": "Please consider spreading out your free API requests (1 request per second)."
}


def test_a_burst_limit_answer_waits_and_retries_instead_of_ending_the_day(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "k")
    answers, naps = [BURST, PROFILE], []

    def fetch(ticker, key):
        return answers.pop(0)

    kw = dict(fetch=fetch, cache_dir=tmp_path, today="2026-11-13", sleep=naps.append, pause=1.5)
    assert len(fh.full_holdings("AAA", **kw) or []) == 3
    assert naps == [1.5, 3.0]  # the usual gap, then a longer one before the retry
    assert json.loads((tmp_path / "_calls.json").read_text())["used"] == 2  # both requests count


def test_a_burst_limit_twice_gives_up_on_that_fund_but_not_on_the_day(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "k")
    kw = dict(cache_dir=tmp_path, today="2026-11-13", sleep=lambda s: None)
    assert fh.full_holdings("AAA", fetch=lambda t, k: BURST, **kw) is None
    assert len(fh.full_holdings("BBB", fetch=lambda t, k: PROFILE, **kw) or []) == 3


def test_every_request_is_spaced_out(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "k")
    monkeypatch.setattr(fh, "DEFAULT_PAUSE", 1.5)
    naps = []
    kw = dict(fetch=lambda t, k: PROFILE, cache_dir=tmp_path, today="2026-11-13", sleep=naps.append)
    fh.full_holdings("AAA", **kw)
    fh.full_holdings("AAA", **kw)  # cached: no request, no wait
    fh.full_holdings("BBB", **kw)
    assert naps == [1.5, 1.5]


def test_a_share_class_written_two_ways_is_one_holding():
    top = [{"symbol": "BRK-B", "name": "Berkshire", "weight": 0.03}]  # yfinance spelling
    full = [
        {"symbol": "BRK.B", "name": "BERKSHIRE HATHAWAY", "weight": 0.03},  # the other spelling
        {"symbol": "ZZZ", "name": "Z", "weight": 0.01},
    ]
    assert [h["symbol"] for h in fh.extend(top, full, max_holdings=5)] == ["BRK-B", "ZZZ"]


def test_extend_can_refuse_rows_heavier_than_the_lightest_trusted_one():
    """A filed list is months old and may spell a foreign holding another way: a row heavier
    than the top list's lightest is that holding again, or one that has shrunk since."""
    top = [
        {"symbol": "KAP.IL", "name": "Kazatomprom", "weight": 0.20},
        {"symbol": "CCJ", "name": "Cameco", "weight": 0.10},
    ]
    full = [
        {"symbol": "NATKY", "name": "NAC KAZATOMPROM GDR", "weight": 0.19},  # KAP.IL again
        {"symbol": "NXE", "name": "NEXGEN", "weight": 0.10},
        {"symbol": "UEC", "name": "URANIUM ENERGY", "weight": 0.05},
    ]
    out = fh.extend(top, full, max_holdings=5, max_weight=0.10)
    assert [h["symbol"] for h in out] == ["KAP.IL", "CCJ", "NXE", "UEC"]
    assert len(fh.extend(top, full, max_holdings=5)) == 5  # no ceiling: every new root is added
