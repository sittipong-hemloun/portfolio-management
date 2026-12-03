"""FMP REST client: key handling, cache, plan-gated answers, pacing. Offline."""

from __future__ import annotations

import pandas as pd
import pytest

import fmp

KEY = "test-key"
REAL_FETCH_HTTP = fmp._fetch_http  # conftest replaces it with an offline stub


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
        ("6273:XTKS", None),
        ("BRK/B", None),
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
    monkeypatch.setattr(fmp, "_fetch_http", REAL_FETCH_HTTP)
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


# ---- pack_ratings: analyst rating history rolled up per fund


def _grades(date, strong_buy, buy, hold, sell=0, strong_sell=0):
    return {
        "date": date,
        "analystRatingsStrongBuy": strong_buy,
        "analystRatingsBuy": buy,
        "analystRatingsHold": hold,
        "analystRatingsSell": sell,
        "analystRatingsStrongSell": strong_sell,
    }


HISTORY = {  # newest first, as FMP returns
    "NVDA": [
        _grades("2026-12-01", 10, 39, 12, 2),
        _grades("2026-11-01", 9, 38, 14, 2),
        _grades("2026-09-01", 8, 35, 18, 2),
        _grades("2026-08-01", 8, 30, 20, 3),
    ],
    "TSM": [
        _grades("2026-12-01", 5, 12, 2),
        _grades("2026-11-01", 5, 11, 3),
        _grades("2026-09-01", 4, 10, 5),
        _grades("2026-08-01", 4, 9, 6),
    ],
    "AIR": [_grades("2026-12-01", 0, 0, 0, 5, 5)],  # AAR Corp, not Airbus
}


def _history_server(history=HISTORY):
    calls: list[str] = []

    def fetch(endpoint, params, key):
        assert endpoint == "grades-historical"
        calls.append(params["symbol"])
        return 200, history.get(params["symbol"], [])

    return fetch, calls


def _ratings_cons():
    return pd.DataFrame(
        {"etf": ["SMH", "SMH", "XAR"], "symbol": ["NVDA", "TSM", "AIR.PA"], "weight": [0.2, 0.1, 0.05]}
    )  # fmt: skip


def test_pack_ratings_rolls_up_like_analyst_trends(key):
    import analyst_trends as at

    fetch, _ = _history_server()
    got = fmp.pack_ratings(_ratings_cons(), fetch=fetch)
    assert got is not None and list(got.columns) == fmp.RATING_COLS
    trends = {s: at.symbol_trend(fmp.grades_historical(s, fetch=fetch)) for s in ("NVDA", "TSM")}
    want = at.fund_trends(_ratings_cons().iloc[:2], trends).loc["SMH"]
    smh = got.loc["SMH"]
    for col in at.TREND_COLS:
        assert smh[f"fmp_{col}"] == pytest.approx(want[col]), col
    assert smh["fmp_rec_month"] == "2026-12-01"


def test_pack_ratings_as_of_uses_only_months_that_ended_before_it(key):
    """A row dated 2026-11-01 may be revised until November ends, so a cutoff of
    2026-11-15 reads months up to October (like FRED's release gate: late, never early)."""
    fetch, _ = _history_server()
    cut = {s: [r for r in rows if r["date"] < "2026-11-01"] for s, rows in HISTORY.items()}
    fetch_cut, _ = _history_server(cut)
    as_of = fmp.pack_ratings(_ratings_cons(), as_of="2026-11-15", fetch=fetch)
    before = fmp.pack_ratings(_ratings_cons(), fetch=fetch_cut, cache_dir=fmp.CACHE_DIR / "cut")
    assert as_of is not None and before is not None
    pd.testing.assert_frame_equal(as_of, before)
    assert as_of.loc["SMH", "fmp_rec_month"] == "2026-09-01"


def test_pack_ratings_skips_foreign_listings(key):
    fetch, calls = _history_server()
    got = fmp.pack_ratings(_ratings_cons(), fetch=fetch)
    assert "AIR" not in calls and sorted(calls) == ["NVDA", "TSM"]
    assert got is not None
    assert got.loc["XAR", "fmp_rec_n"] == 0 and got.loc["XAR", "fmp_rec_cov"] == 0


def test_pack_ratings_without_a_key_or_holdings_is_none(monkeypatch):
    fetch, calls = _history_server()
    assert fmp.pack_ratings(_ratings_cons(), fetch=fetch) is None
    monkeypatch.setenv(fmp.KEY_ENV, KEY)
    assert fmp.pack_ratings(pd.DataFrame(), fetch=fetch) is None
    assert fmp.pack_ratings(None, fetch=fetch) is None
    assert calls == []


def test_every_rating_column_has_a_legend_entry():
    import digest

    missing = [c for c in fmp.RATING_COLS if "fmp_rec_*" not in digest._legend_for([c])]
    assert missing == []


def test_pack_ratings_with_no_answer_at_all_is_none(key):
    """A lapsed plan or an outage must not write a table of zero coverage."""

    def gated(endpoint, params, key):
        return 402, "Premium Query Parameter"

    assert fmp.pack_ratings(_ratings_cons(), fetch=gated) is None


def test_a_malformed_month_is_dropped(key):
    rows = [_grades("2026-12-01", 1, 2, 3), _grades("Dec 2026", 1, 2, 3), _grades("", 1, 1, 1)]
    got = fmp.grades_historical("NVDA", fetch=Server((200, rows)))
    assert [r["period"] for r in got or []] == ["2026-12-01"]


def test_a_429_after_its_retry_stops_calls_for_the_run(key, capsys):
    server = Server((429, "Limit Reach"))
    assert fmp.get("ratios-ttm", "AAPL", fetch=server) is None
    assert fmp.get("ratios-ttm", "MSFT", fetch=server) is None
    assert len(server.calls) == 2  # AAPL and its one retry; MSFT never asked
    assert "429" in capsys.readouterr().err


def test_network_errors_in_a_row_stop_calls_for_the_run(key, capsys):
    calls = []

    def broken(endpoint, params, key):
        calls.append(params["symbol"])
        raise ConnectionError("down")

    for i in range(fmp.MAX_NETWORK_ERRORS + 3):
        fmp.get("ratios-ttm", f"S{i}", fetch=broken)
    assert len(calls) == fmp.MAX_NETWORK_ERRORS
    assert "FMP" in capsys.readouterr().err


def test_a_success_resets_the_network_error_count(key):
    answers = iter([ConnectionError("x")] * (fmp.MAX_NETWORK_ERRORS - 1) + [None] * 10)

    def flaky(endpoint, params, key):
        a = next(answers)
        if a is not None:
            raise a
        return 200, [{"v": 1}]

    for i in range(fmp.MAX_NETWORK_ERRORS - 1):
        fmp.get("ratios-ttm", f"E{i}", fetch=flaky)
    assert fmp.get("ratios-ttm", "OK", fetch=flaky) == [{"v": 1}]
    assert fmp.get("ratios-ttm", "OK2", fetch=flaky) == [{"v": 1}]


def test_after_calls_stop_fresh_cached_answers_are_still_served(key):
    fmp.get("ratios-ttm", "AAPL", fetch=Server((200, [{"v": 1}])))
    fmp.get("ratios-ttm", "MSFT", fetch=Server((401, {"Error Message": "Invalid API KEY."})))
    assert fmp.get("ratios-ttm", "AAPL", fetch=Server((200, [{"v": 2}]))) == [{"v": 1}]
