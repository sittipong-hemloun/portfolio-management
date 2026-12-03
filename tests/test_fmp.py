"""FMP REST client: key handling, cache, plan-gated answers, pacing. Offline."""

from __future__ import annotations

import pytest

import fmp

KEY = "test-key"


class Server:
    """Answers (status, body) in order; the last answer repeats. Records every call."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list[tuple[str, dict, str]] = []

    def __call__(self, endpoint, params, key):
        self.calls.append((endpoint, dict(params), key))
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv(fmp.KEY_ENV, KEY)


@pytest.fixture
def clock(monkeypatch):
    t = {"now": 1_000_000.0}
    monkeypatch.setattr(fmp, "_now", lambda: t["now"])
    return t


@pytest.mark.parametrize(
    ("raw", "sent"),
    [
        ("AAPL", "AAPL"),
        ("brk.b", "BRK-B"),
        ("BRK-B", "BRK-B"),
        ("0700.HK", None),
        ("ASML.AS", None),
        ("KAP.L", None),  # a one-letter exchange suffix is not a share class
        ("7203.T", None),
        ("00916", None),
        ("SCA B", None),
        ("", None),
        (float("nan"), None),
    ],
)
def test_fmp_symbol_keeps_us_listings_only(raw, sent):
    assert fmp.fmp_symbol(raw) == sent


def test_no_key_means_no_call():
    server = Server((200, [{"symbol": "AAPL"}]))
    assert fmp.get("ratios-ttm", "AAPL", fetch=server) is None
    assert server.calls == []


def test_key_goes_in_a_header_never_the_url(key, monkeypatch):
    from curl_cffi import requests as http

    seen = {}

    class Resp:
        status_code = 200

        def json(self):
            return [{"symbol": "AAPL"}]

    def fake_get(url, params=None, headers=None, timeout=None):
        seen.update(url=url, params=dict(params or {}), headers=dict(headers or {}))
        return Resp()

    monkeypatch.setattr(http, "get", fake_get)
    assert fmp.get("ratios-ttm", "AAPL") == [{"symbol": "AAPL"}]
    assert seen["url"] == "https://financialmodelingprep.com/stable/ratios-ttm"
    assert seen["headers"]["apikey"] == KEY
    assert KEY not in seen["url"] and KEY not in seen["params"].values()
    assert seen["params"] == {"symbol": "AAPL"}


def test_answer_is_cached_until_its_ttl(key, clock):
    server = Server((200, [{"v": 1}]), (200, [{"v": 2}]))
    assert fmp.get("ratios-ttm", "AAPL", fetch=server, max_age_hours=20) == [{"v": 1}]
    clock["now"] += 19 * 3600
    assert fmp.get("ratios-ttm", "AAPL", fetch=server, max_age_hours=20) == [{"v": 1}]
    assert len(server.calls) == 1
    clock["now"] += 2 * 3600
    assert fmp.get("ratios-ttm", "AAPL", fetch=server, max_age_hours=20) == [{"v": 2}]
    assert len(server.calls) == 2


def test_each_endpoint_and_parameter_set_has_its_own_cache_entry(key):
    server = Server((200, [{"v": 1}]), (200, [{"v": 2}]), (200, [{"v": 3}]))
    fmp.get("ratios-ttm", "AAPL", fetch=server)
    fmp.get("key-metrics-ttm", "AAPL", fetch=server)
    fmp.get("income-statement", "AAPL", params={"period": "quarter"}, fetch=server)
    assert fmp.get("income-statement", "AAPL", params={"period": "quarter"}, fetch=server) == [
        {"v": 3}
    ]
    assert len(server.calls) == 3


def test_plan_gated_402_is_not_asked_again_for_30_days(key, clock):
    server = Server((402, "Premium Query Parameter"), (200, [{"v": 1}]))
    assert fmp.get("etf/holdings", "SMH", fetch=server) is None
    clock["now"] += 29 * 86400
    assert fmp.get("etf/holdings", "SMH", fetch=server) is None
    assert len(server.calls) == 1
    clock["now"] += 2 * 86400
    assert fmp.get("etf/holdings", "SMH", fetch=server) == [{"v": 1}]


def test_429_waits_and_retries_once(key, monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(fmp, "_sleep", waits.append)
    monkeypatch.setattr(fmp, "RETRY_WAIT", 60.0)
    server = Server((429, "Limit Reach"), (200, [{"v": 1}]))
    assert fmp.get("ratios-ttm", "AAPL", fetch=server) == [{"v": 1}]
    assert len(server.calls) == 2 and 60.0 in waits

    again = Server((429, "Limit Reach"))
    assert fmp.get("ratios-ttm", "MSFT", fetch=again) is None
    assert len(again.calls) == 2  # once, then one retry


def test_error_body_is_not_cached(key):
    server = Server((200, {"Error Message": "busy"}), (200, [{"v": 1}]))
    assert fmp.get("ratios-ttm", "AAPL", fetch=server) is None
    assert fmp.get("ratios-ttm", "AAPL", fetch=server) == [{"v": 1}]


def test_an_empty_list_is_an_answer(key):
    server = Server((200, []))
    assert fmp.get("ratios-ttm", "ZZZZQQ", fetch=server) == []
    assert fmp.get("ratios-ttm", "ZZZZQQ", fetch=server) == []
    assert len(server.calls) == 1


def test_401_stops_calls_for_the_run(key, capsys):
    server = Server((401, {"Error Message": "Invalid API KEY."}))
    assert fmp.get("ratios-ttm", "AAPL", fetch=server) is None
    assert fmp.get("ratios-ttm", "MSFT", fetch=server) is None
    assert len(server.calls) == 1
    assert "FMP_API_KEY" in capsys.readouterr().err


def test_a_network_error_is_not_cached(key):
    def broken(endpoint, params, key):
        raise ConnectionError("down")

    assert fmp.get("ratios-ttm", "AAPL", fetch=broken) is None
    server = Server((200, [{"v": 1}]))
    assert fmp.get("ratios-ttm", "AAPL", fetch=server) == [{"v": 1}]


def test_non_us_symbol_is_skipped_without_a_call(key):
    server = Server((200, [{"v": 1}]))
    assert fmp.get("ratios-ttm", "ASML.AS", fetch=server) is None
    assert server.calls == []


def test_class_shares_are_sent_with_a_dash(key):
    server = Server((200, [{"v": 1}]))
    fmp.get("ratios-ttm", "BRK.B", fetch=server)
    assert server.calls[0][1] == {"symbol": "BRK-B"}


def test_calls_are_paced(key, monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(fmp, "_sleep", waits.append)
    monkeypatch.setattr(fmp, "DEFAULT_PAUSE", 0.25)
    monkeypatch.setattr(fmp, "_clock", lambda: 100.0)  # no time passes between calls
    server = Server((200, [{"v": 1}]))
    fmp.get("ratios-ttm", "AAPL", fetch=server)
    fmp.get("ratios-ttm", "MSFT", fetch=server)
    assert waits and waits[-1] == pytest.approx(0.25)


def test_ratios_ttm_maps_fields_and_drops_strings(key):
    row = {
        "symbol": "RIVN",
        "priceToEarningsRatioTTM": -5.46,
        "priceToSalesRatioTTM": 2.77,
        "priceToBookRatioTTM": "3.1",  # a string is not a number here
        "enterpriseValueMultipleTTM": -10.96,
        "netProfitMarginTTM": -0.459,
        "grossProfitMarginTTM": 0.092,
    }
    got = fmp.ratios_ttm("RIVN", fetch=Server((200, [row])))
    assert got == {
        "fmp_trail_pe": -5.46,
        "fmp_ps": 2.77,
        "fmp_pb": None,
        "fmp_ev_ebitda": -10.96,
        "fmp_net_margin": -0.459,
        "fmp_gross_margin": 0.092,
    }
    assert fmp.ratios_ttm("ZZZZQQ", fetch=Server((200, []))) is None


def test_key_metrics_ttm_gives_roe(key):
    got = fmp.key_metrics_ttm("TSM", fetch=Server((200, [{"returnOnEquityTTM": 0.41}])))
    assert got == {"fmp_roe": 0.41}


def test_grades_historical_takes_finnhubs_shape(key):
    rows = [
        {
            "symbol": "NVDA",
            "date": "2026-12-01",
            "analystRatingsStrongBuy": 10,
            "analystRatingsBuy": 39,
            "analystRatingsHold": 12,
            "analystRatingsSell": 2,
            "analystRatingsStrongSell": 0,
        },
        {"symbol": "NVDA", "analystRatingsBuy": 3},  # no date: dropped
    ]
    got = fmp.grades_historical("NVDA", fetch=Server((200, rows)))
    assert got == [
        {"period": "2026-12-01", "strongBuy": 10, "buy": 39, "hold": 12, "sell": 2, "strongSell": 0}
    ]


def test_income_statement_asks_for_the_period_and_keeps_filing_dates(key):
    server = Server((200, [{"date": "2026-07-27", "filingDate": "2026-08-27", "revenue": 1.0}]))
    rows = fmp.income_statement("NVDA", period="quarter", limit=8, fetch=server)
    assert rows is not None and rows[0]["filingDate"] == "2026-08-27"
    assert server.calls[0][1] == {"symbol": "NVDA", "period": "quarter", "limit": 8}
