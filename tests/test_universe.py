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


def test_ranking_universe_drops_leveraged_rows_and_the_excluded_groups():
    rows = [
        {"ticker": "AAA", "group": "semis", "leverage": None},
        {"ticker": "LEV", "group": "semis", "leverage": 2.0},
        {"ticker": "HDG", "group": "hedge", "leverage": None},
    ]
    assert u.ranking_universe(rows, exclude_groups=["hedge"]) == ["AAA"]
    assert u.ranking_universe(rows, exclude_groups=[]) == ["AAA", "HDG"]


def test_ranking_universe_of_the_watchlist_keeps_ordinary_funds_only():
    ranked = u.ranking_universe()
    assert "SMH" in ranked
    # 2x funds repeat their underlying's bet; hedges are not candidates for a pick
    assert not {"URAA", "TTXU", "SH", "VIXY"} & set(ranked)


def test_dotenv_fills_missing_variables_and_never_overrides(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text(
        "# a comment\nNEW_KEY=abc123\nexport QUOTED='q v'\nSET_ALREADY=from_file\n\nBAD LINE\nEMPTY=\n"
    )
    monkeypatch.delenv("NEW_KEY", raising=False)
    monkeypatch.delenv("QUOTED", raising=False)
    monkeypatch.delenv("EMPTY", raising=False)
    monkeypatch.setenv("SET_ALREADY", "from_shell")
    loaded = u.load_dotenv(f)
    import os

    assert os.environ["NEW_KEY"] == "abc123" and os.environ["QUOTED"] == "q v"
    assert os.environ["SET_ALREADY"] == "from_shell" and "EMPTY" not in os.environ
    assert loaded == ["NEW_KEY", "QUOTED"]  # names only: values are never returned or printed
    assert u.load_dotenv(tmp_path / "missing.env") == []


def test_dotenv_strips_a_trailing_comment_from_an_unquoted_value(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("WITH_NOTE=value123   # where it came from\n")
    monkeypatch.delenv("WITH_NOTE", raising=False)
    u.load_dotenv(f)
    import os

    assert os.environ["WITH_NOTE"] == "value123"
