"""Sanity checks for the editable watchlist config — no network."""

from __future__ import annotations

import etf_universe as u


def test_tickers_unique():
    ticks = u.universe_tickers()
    assert len(ticks) == len(set(ticks))
    assert len(ticks) > 20


def test_frame_has_required_columns():
    df = u.universe_frame()
    for col in ("name", "sub_sector", "group", "benchmark"):
        assert col in df.columns
    assert df.index.is_unique


def test_every_row_has_ticker_and_benchmark():
    for row in u.ETF_UNIVERSE:
        assert row["ticker"] and isinstance(row["ticker"], str)
        assert row["benchmark"] and isinstance(row["benchmark"], str)


def test_macro_proxies_are_mapping_of_str():
    assert isinstance(u.MACRO_PROXIES, dict)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in u.MACRO_PROXIES.items())
    assert "^TNX" in u.MACRO_PROXIES


def test_fred_series_configured():
    assert isinstance(u.FRED_SERIES, dict)
    for sid in ("DFF", "T10YIE", "T5YIE", "BAMLH0A0HYM2", "STLFSI4", "M2SL"):
        assert sid in u.FRED_SERIES


def test_run_config_loads_from_yaml_with_defaults():
    cfg = u.load_run_config()
    for key in ("price_period", "return_windows", "rs_windows", "rrg", "cache_ttl_hours"):
        assert key in cfg
    assert cfg["rrg"]["window"] > 0
    assert isinstance(cfg["return_windows"], dict)


def test_watchlist_loader_dedupes_and_uppercases():
    wl = u.load_watchlist()
    ticks = [r["ticker"] for r in wl]
    assert ticks == [t.upper() for t in ticks]
    assert len(ticks) == len(set(ticks))
    assert all(r["benchmark"] for r in wl)


def test_every_fred_series_has_a_release_lag():
    """A series without a lag would be gated at 0 days, i.e. leak in --as-of runs."""
    assert set(u.FRED_SERIES) <= set(u.FRED_RELEASE_LAG)
    assert all(isinstance(v, int) and v >= 0 for v in u.FRED_RELEASE_LAG.values())


def test_leverage_tags_are_parsed_and_only_on_tagged_rows():
    rows = {r["ticker"]: r for r in u.ETF_UNIVERSE}
    assert rows["URAA"]["leverage"] == 2.0 and rows["URAA"]["underlying"] == "URA"
    assert rows["SH"]["leverage"] == -1.0 and rows["SH"]["underlying"] == "SPY"
    assert rows["TTXU"]["leverage"] == 2.0 and rows["TTXU"]["underlying"] is None
    assert rows["URA"]["leverage"] is None and rows["URA"]["underlying"] is None
    assert u.LETF_WINDOWS and all(v > 0 for v in u.LETF_WINDOWS.values())
