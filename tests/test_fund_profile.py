"""fund_profile.profile against a faked yf.Ticker. Offline."""

from __future__ import annotations

import pandas as pd

import fund_profile
import yfretry


def _ticker_class(top_holdings_results):
    results = iter(top_holdings_results)

    class Funds:
        @property
        def top_holdings(self):
            return next(results)

    class FakeTicker:
        def __init__(self, sym):
            self.info = {"longName": "Fake ETF", "totalAssets": 1.0e9}
            self.funds_data = Funds()

    return FakeTicker


def test_profile_retries_holdings_swallowed_by_a_rate_limit(monkeypatch):
    """yfinance logs a 429 on funds_data and returns None; BTAL, URAA, UUP and
    VIXY lost their holdings that way on 2026-10-05."""
    th = pd.DataFrame({"Name": ["Cameco"], "Holding Percent": [0.22]}, index=["CCJ"])
    monkeypatch.setattr(fund_profile.yf, "Ticker", _ticker_class([None, th]))
    monkeypatch.setattr(yfretry, "_sleep", lambda s: None)
    p = fund_profile.profile("URA", with_prices=False)
    assert [h["symbol"] for h in p["top_holdings"]] == ["CCJ"]


def test_profile_does_not_retry_a_fund_without_holdings(monkeypatch):
    slept: list[float] = []
    empty = pd.DataFrame(columns=["Name", "Holding Percent"])
    monkeypatch.setattr(fund_profile.yf, "Ticker", _ticker_class([empty]))
    monkeypatch.setattr(yfretry, "_sleep", slept.append)
    p = fund_profile.profile("DBMF", with_prices=False)
    assert "top_holdings" not in p
    assert slept == []
