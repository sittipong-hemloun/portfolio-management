from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import fred


def test_parse_fred_csv_standard():
    raw = """observation_date,DFF
2026-08-01,3.65
2026-08-02,3.65
2026-08-03,.
2026-08-04,3.63
"""
    s = fred.parse_fred_csv(raw, "DFF")
    assert isinstance(s, pd.Series)
    assert len(s) == 3  # observation with '.' dropped
    assert s.name == "DFF"
    assert s.iloc[-1] == 3.63
    assert str(s.index[-1].date()) == "2026-08-04"


def test_parse_fred_csv_empty():
    s = fred.parse_fred_csv("", "DFF")
    assert s.empty
    assert s.name == "DFF"


def test_time_lookback_change_daily():
    dates = pd.date_range("2026-08-01", "2026-09-10", freq="B")
    # Series with monotonic increment 0.1 per business day
    vals = [round(3.0 + 0.1 * i, 2) for i in range(len(dates))]
    s = pd.Series(vals, index=dates)

    # Lookback 6 calendar days on daily business days (roughly 1 week)
    chg_1w = fred._time_lookback_change(s, 6)
    # The cutoff is 2026-09-10 - 6d = 2026-09-04
    val_prior = s.loc[s.index <= s.index[-1] - pd.Timedelta(days=6)].iloc[-1]
    assert chg_1w == pytest.approx(s.iloc[-1] - val_prior, abs=1e-4)

    # 1-month percentage change
    pct_1m = fred._time_lookback_pct(s, 25)
    val_1m_prior = s.loc[s.index <= s.index[-1] - pd.Timedelta(days=25)].iloc[-1]
    assert pct_1m == pytest.approx(s.iloc[-1] / val_1m_prior - 1.0, abs=1e-4)


def test_time_lookback_change_monthly():
    dates = pd.date_range("2025-01-01", periods=12, freq="MS")
    s = pd.Series([100.0 + 10.0 * i for i in range(12)], index=dates)

    # For monthly data, a 6-day lookback with max_gap_days=14 returns NaN
    chg_1w = fred._time_lookback_change(s, 6, max_gap_days=14)
    assert np.isnan(chg_1w)
    # But 25-day lookback with max_gap_days=45 captures the previous month
    chg_1m = fred._time_lookback_change(s, 25, max_gap_days=45)
    assert chg_1m == pytest.approx(10.0, abs=1e-4)


def test_time_lookback_negative_or_zero():
    # When prior value is negative or zero, percentage change should return NaN
    dates = pd.date_range("2026-08-01", periods=10, freq="W")
    s = pd.Series([-1.5 + 0.1 * i for i in range(10)], index=dates)
    pct_1m = fred._time_lookback_pct(s, 25)
    assert np.isnan(pct_1m)


def test_fetch_fred_series_offline_cache(tmp_path, monkeypatch):
    """Verify fetch_fred_series reads from local parquet cache without network."""
    dates = pd.date_range("2026-01-01", periods=10, freq="B")
    test_df = pd.DataFrame({"date": dates, "TEST_FRED": np.linspace(2.0, 3.0, 10)})
    cache_file = tmp_path / "TEST_FRED.parquet"
    test_df.to_parquet(cache_file, index=False)

    # Make network fetch raise an error to prove it uses cache
    def mock_fetch_raw(sid, api_key=None):
        raise RuntimeError("No network allowed in offline test")

    monkeypatch.setattr(fred, "fetch_raw_fred_csv", mock_fetch_raw)

    s = fred.fetch_fred_series("TEST_FRED", cache_dir=tmp_path, use_cache=True)
    assert not s.empty
    assert len(s) == 10
    assert s.name == "TEST_FRED"
    assert s.iloc[-1] == 3.0


def test_fetch_fred_series_as_of(tmp_path, monkeypatch):
    """Verify point-in-time cutoff works strictly on FRED series."""
    dates = pd.date_range("2026-01-01", periods=5, freq="MS")
    # 2026-01-01, 2026-02-01, 2026-03-01, 2026-04-01, 2026-05-01
    test_df = pd.DataFrame({"date": dates, "M2_TEST": [10, 20, 30, 40, 50]})
    cache_file = tmp_path / "M2_TEST.parquet"
    test_df.to_parquet(cache_file, index=False)

    monkeypatch.setattr(fred, "fetch_raw_fred_csv", lambda sid, **kwargs: "")

    s_cutoff = fred.fetch_fred_series("M2_TEST", as_of="2026-03-15", cache_dir=tmp_path)
    assert len(s_cutoff) == 3
    assert s_cutoff.iloc[-1] == 30
    assert str(s_cutoff.index[-1].date()) == "2026-03-01"


def test_fred_snapshot_structure(tmp_path, monkeypatch):
    """Verify fred_snapshot returns the standard macro DataFrame shape."""
    dates = pd.date_range("2026-08-01", periods=30, freq="B")
    df1 = pd.DataFrame({"date": dates, "S1": np.linspace(1.0, 2.0, 30)})
    df2 = pd.DataFrame({"date": dates, "S2": np.linspace(5.0, 4.0, 30)})
    df1.to_parquet(tmp_path / "S1.parquet", index=False)
    df2.to_parquet(tmp_path / "S2.parquet", index=False)

    monkeypatch.setattr(fred, "fetch_raw_fred_csv", lambda sid, **kwargs: "")

    series_map = {"S1": "Series 1 Desc", "S2": "Series 2 Desc"}
    snap = fred.fred_snapshot(series_map=series_map, cache_dir=tmp_path)

    assert isinstance(snap, pd.DataFrame)
    assert list(snap.index) == ["S1", "S2"]
    for expected_col in ("desc", "last", "chg_1w", "chg_1m", "chg_3m", "pct_1m", "as_of"):
        assert expected_col in snap.columns
    assert snap.loc["S1", "desc"] == "Series 1 Desc"
    assert snap.loc["S1", "last"] == 2.0
    assert snap.loc["S2", "last"] == 4.0


def test_fred_has_no_scoring_or_ranking_symbols():
    """Enforce the project invariant: code never scores, ranks, or recommends."""
    disallowed_substrings = [
        "score",
        "rank",
        "bullish",
        "bearish",
        "attractive",
        "signal",
        "recommend",
        "buy",
        "sell",
    ]
    symbols = [name for name, _ in inspect.getmembers(fred) if not name.startswith("__")]
    for sym in symbols:
        sym_lower = sym.lower()
        for bad in disallowed_substrings:
            assert bad not in sym_lower, f"Disallowed keyword '{bad}' found in fred symbol: '{sym}'"


# ---- release-lag gate: an observation counts only once FRED could have shown it


def test_release_gate_holds_back_unpublished_monthly_value():
    """M2SL is dated the 1st of its month and published weeks later."""
    idx = pd.to_datetime(["2026-06-01", "2026-07-01", "2026-08-01"])
    s = pd.Series([1.0, 2.0, 3.0], index=idx)
    got = fred.release_gate(s, "2026-09-15", lag_bdays=40)
    assert got.index[-1] == pd.Timestamp("2026-07-01")


def test_release_gate_friday_value_is_not_known_on_saturday():
    """DFF is 7-day; Friday's rate appears the next business day (Monday)."""
    idx = pd.date_range("2026-09-21", "2026-09-26", freq="D")  # Mon..Sat
    s = pd.Series(range(len(idx)), index=idx, dtype=float)
    got = fred.release_gate(s, "2026-09-26", lag_bdays=1)
    assert got.index[-1] == pd.Timestamp("2026-09-24")  # Thursday


def test_release_gate_skips_us_federal_holidays():
    """Friday 2026-09-04 before Labor Day is next published Tuesday 09-08."""
    s = pd.Series([1.0], index=pd.to_datetime(["2026-09-04"]))
    assert fred.release_gate(s, "2026-09-07", lag_bdays=1).empty
    assert len(fred.release_gate(s, "2026-09-08", lag_bdays=1)) == 1


def test_release_gate_zero_lag_is_a_plain_cutoff():
    idx = pd.date_range("2026-09-01", periods=5, freq="D")
    s = pd.Series(range(5), index=idx, dtype=float)
    assert fred.release_gate(s, "2026-09-03", lag_bdays=0).index[-1] == pd.Timestamp("2026-09-03")


def test_fetch_as_of_applies_the_configured_lag(tmp_path, monkeypatch):
    dates = pd.date_range("2026-05-01", periods=4, freq="MS")  # May..Aug
    pd.DataFrame({"date": dates, "LAGGED": [1.0, 2.0, 3.0, 4.0]}).to_parquet(
        tmp_path / "LAGGED.parquet", index=False
    )
    monkeypatch.setattr(fred, "fetch_raw_fred_csv", lambda sid, **kwargs: "")
    monkeypatch.setattr(fred, "FRED_RELEASE_LAG", {"LAGGED": 40})

    s = fred.fetch_fred_series("LAGGED", as_of="2026-09-15", cache_dir=tmp_path)
    assert s.index[-1] == pd.Timestamp("2026-07-01")
    live = fred.fetch_fred_series("LAGGED", cache_dir=tmp_path)
    assert live.index[-1] == pd.Timestamp("2026-08-01")  # live reads are not gated
