"""Shared test setup: the suite is offline and must not depend on this machine's secrets."""

from __future__ import annotations

import pytest

API_KEYS = (
    "FRED_API_KEY",
    "ALPHAVANTAGE_API_KEY",
    "FINNHUB_API_KEY",
    "SEC_EDGAR_CONTACT",
    "OPENFIGI_API_KEY",
    "FMP_API_KEY",
)


@pytest.fixture(autouse=True)
def _no_local_secrets_or_caches(monkeypatch, tmp_path):
    """`.env` is loaded at import on a developer's machine. Tests run without those keys,
    and with the holdings cache pointed at an empty folder, so none can reach the network
    or read what a real run left behind."""
    for name in API_KEYS:
        monkeypatch.delenv(name, raising=False)
    import fund_holdings

    monkeypatch.setattr(fund_holdings, "CACHE_DIR", tmp_path / "holdings-cache")
    monkeypatch.setattr(fund_holdings, "DEFAULT_PAUSE", 0.0)  # no real waiting in tests
    import price_check

    def _offline(ticker, start, end):
        raise ConnectionError("tests are offline")

    monkeypatch.setattr(price_check, "_fetch_nasdaq", _offline)
    monkeypatch.setattr(price_check, "DEFAULT_PAUSE", 0.0)
    import edgar
    import openfigi

    def _no_figi(jobs, key):
        raise ConnectionError("tests are offline")

    import fundamentals

    monkeypatch.setattr(fundamentals, "INFO_CACHE_DIR", tmp_path / "holding-info-cache")
    monkeypatch.setattr(edgar, "CACHE_DIR", tmp_path / "edgar-cache")
    monkeypatch.setattr(openfigi, "CACHE_DIR", tmp_path / "openfigi-cache")
    monkeypatch.setattr(openfigi, "_fetch_openfigi", _no_figi)
    monkeypatch.setattr(openfigi, "DEFAULT_PAUSE", 0.0)
    import fmp

    monkeypatch.setattr(fmp, "CACHE_DIR", tmp_path / "fmp-cache")
    monkeypatch.setattr(fmp, "DEFAULT_PAUSE", 0.0)
    monkeypatch.setattr(fmp, "RETRY_WAIT", 0.0)
    monkeypatch.setattr(fmp, "_STATE", {"disabled": False, "last_call": float("-inf"), "errors": 0})

    def _no_fmp(endpoint, params, key):
        raise ConnectionError("tests are offline")

    monkeypatch.setattr(fmp, "_fetch_http", _no_fmp)
