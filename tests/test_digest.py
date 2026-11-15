"""METRIC_LEGEND must cover every column the pipeline writes. Offline, synthetic data.

The column lists come from running the real code (collect_watchlist with a faked
download, fund_fundamentals on synthetic holdings), so a new column without a
legend entry fails here instead of reaching a prompt unexplained.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import collect
import digest
import fundamentals as fu
from etf_universe import universe_frame


def _uncovered(cols) -> list[str]:
    return [c for c in cols if not digest._legend_for([c])]


def _ohlcv(n: int = 520, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-06-03", periods=n, freq="B")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    return pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(200_000, 2_000_000, n).astype(float),
        },
        index=idx,
    )


class _FakeTicker:
    fast_info = {"lastPrice": 10.0, "yearHigh": 12.0, "yearLow": 8.0}
    info = {
        "totalAssets": 1.0e9,
        "netExpenseRatio": 0.35,
        "category": "Equity",
        "yield": 0.012,
        "navPrice": 9.9,
    }


def _facts_frame(monkeypatch, ticker: str | None = None) -> pd.DataFrame:
    meta = universe_frame()
    ticker = ticker or meta.index[0]
    extra = set(meta["benchmark"]) | {u for u in meta["underlying"] if isinstance(u, str)}

    def fake_download(ticks, period, use_cache=True):
        return {t: _ohlcv(seed=i) for i, t in enumerate(sorted(set(ticks) | extra))}

    monkeypatch.setattr(collect, "_download", fake_download)
    monkeypatch.setattr(collect.yf, "Ticker", lambda _t: _FakeTicker())
    return collect.collect_watchlist([ticker], rf_annual=0.0)


def test_every_facts_column_has_a_legend_entry(monkeypatch):
    df = _facts_frame(monkeypatch)
    # guard against a vacuous pass: these only appear when benchmarks, factors
    # and fund facts all flowed through
    for must in (
        "rs_3m",
        "rrg_ratio",
        "beta_tnx_1y",
        "beta_tnx_1y_tstat",
        "sma200",
        "price",
        "aum",
        "yield",
    ):
        assert must in df.columns, must
    assert _uncovered(df.columns) == []
    # a t-stat must not be explained only by the beta_tnx* entry
    assert "*_tstat" in digest._legend_for(["beta_tnx_1y_tstat"])


def test_momentum_and_nearest_fund_columns_flow_through(monkeypatch):
    meta = universe_frame()
    pair = list(meta.index[:2])

    def fake_download(ticks, period, use_cache=True):
        return {
            t: _ohlcv(seed=i) for i, t in enumerate(sorted(set(ticks) | set(meta["benchmark"])))
        }

    monkeypatch.setattr(collect, "_download", fake_download)
    df = collect.collect_watchlist(pair, rf_annual=0.0, with_fund_facts=False)
    for col in ("ret_12_1", "ret_12_1_over_vol", "fip_id_12_1", "nearest_fund_corr_1y"):
        assert df[col].notna().all(), col
    assert set(df["nearest_fund_1y"]) == set(pair)  # each other's nearest
    corr = collect.correlation_frame(df)
    assert list(corr.index) == sorted(pair) and corr.loc[pair[0], pair[0]] == pytest.approx(1.0)
    assert digest.is_pct_col("ret_12_1") and not digest.is_pct_col("ret_12_1_over_vol")


def test_leveraged_fund_columns_have_legend_entries(monkeypatch):
    df = _facts_frame(monkeypatch, "URAA")
    letf = [c for c in df.columns if c.startswith("letf_")]
    assert {"letf_leverage", "letf_beta_1y", "letf_var_drag_1y", "letf_path_12m"} <= set(letf)
    assert _uncovered(letf) == []
    assert digest.is_pct_col("letf_cost_3m") and not digest.is_pct_col("letf_beta_1y")


def test_facts_rows_carry_the_facts_method(monkeypatch):
    """Every fact row says which formulas produced it, so DuckDB history can
    tell v2 ret_ytd / sortino_1y apart from older packs."""
    import analytics as ta

    df = _facts_frame(monkeypatch)
    assert (df["facts_method"] == ta.FACTS_METHOD).all()


def test_every_fundamentals_column_has_a_legend_entry():
    cons = pd.DataFrame(
        [
            {
                "etf": "TEST",
                "weight": 0.2,
                "fwd_pe": 20.0,
                "trail_pe": 25.0,
                "pb": 3.0,
                "ev_ebitda": 12.0,
                "ps": 4.0,
                "net_margin": 0.1,
                "gross_margin": 0.4,
                "rev_growth": 0.08,
                "earnings_growth": 0.12,
                "roe": 0.15,
                "ccy_mismatch": False,
                "est_rev_growth_0y": 0.1,
                "est_rev_growth_1y": 0.12,
                "est_eps_1y": 2.2,
                "est_eps_1y_90d": 2.0,
                "est_eps_up30_1y": 3,
                "est_eps_down30_1y": 1,
            },
            {
                "etf": "TEST",
                "weight": 0.1,
                "fwd_pe": -5.0,
                "trail_pe": 0.5,
                "pb": 2.0,
                "ev_ebitda": 9.0,
                "ps": 1.5,
                "net_margin": -0.2,
                "gross_margin": 0.3,
                "rev_growth": 0.3,
                "earnings_growth": -0.4,
                "roe": -0.05,
                "ccy_mismatch": True,
            },
        ]
    )
    row = fu.fund_fundamentals("TEST", cons=cons)
    empty = fu.fund_fundamentals("NONE", cons=cons.iloc[0:0])
    cols = (set(row) | set(empty)) - {"etf"}
    assert {"fwd_pe_nonpos_weight", "ccy_mismatch_weight", "error"} <= cols
    assert {"rev_growth_lookthru", "earnings_growth_lookthru_cov", "roe_lookthru"} <= cols
    assert {"est_rev_growth_1y_lookthru", "est_eps_up90_1y_share", "est_eps_up30_1y_n"} <= cols
    assert _uncovered(sorted(cols)) == []


def test_legend_supports_suffix_globs():
    assert "*_med" in digest._legend_for(["roe_med"])
    assert "*_nonpos" in digest._legend_for(["pb_nonpos"])
    assert "*_nonpos" not in digest._legend_for(["pb_nonpos_weight"])


@pytest.mark.parametrize("v, shown", [(0.75, "0.75"), (0.19, "0.19")])
def test_expense_ratio_is_percent_points_not_decimal(v, shown):
    """yfinance netExpenseRatio 0.75 means 0.75%/yr; it used to render as +75.0%."""
    assert digest._fmt("expense_ratio", v) == shown
    assert "PERCENT" in digest.METRIC_LEGEND["expense_ratio"]


# ------------------------------------------------------------------ today's unfinished bar
def _collect_at(monkeypatch, now):
    """Facts for the first watchlist fund from bars whose last one is dated 2026-05-29."""
    meta = universe_frame()
    ticker = meta.index[0]
    extra = set(meta["benchmark"]) | {u for u in meta["underlying"] if isinstance(u, str)}
    bars = _ohlcv()  # 520 business days from 2024-06-03: the last is Friday 2026-05-29
    assert f"{bars.index[-1]:%Y-%m-%d}" == "2026-05-29"

    def fake_download(ticks, period, use_cache=True):
        return {t: bars.copy() for t in sorted(set(ticks) | extra)}

    monkeypatch.setattr(collect, "_download", fake_download)
    monkeypatch.setattr(collect.yf, "Ticker", lambda _t: _FakeTicker())
    monkeypatch.setattr(collect, "_now", lambda: now)
    return collect.collect_watchlist([ticker], rf_annual=0.0, with_fund_facts=False), bars


def test_a_pack_built_during_the_session_does_not_call_the_live_price_a_close(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    df, bars = _collect_at(monkeypatch, datetime(2026, 5, 29, 10, 10, tzinfo=ny))
    row = df.iloc[0]
    assert row["quote_date"] == "2026-05-28"  # the last COMPLETED session
    assert row["close"] == pytest.approx(bars["Close"].iloc[-2], abs=1e-4)
    assert df.attrs["dropped_unfinished_bar"] == "2026-05-29"


def test_after_the_close_and_on_later_days_the_last_bar_stands(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    after, _ = _collect_at(monkeypatch, datetime(2026, 5, 29, 16, 5, tzinfo=ny))
    assert (
        after.iloc[0]["quote_date"] == "2026-05-29"
        and after.attrs["dropped_unfinished_bar"] is None
    )
    weekend, _ = _collect_at(monkeypatch, datetime(2026, 5, 30, 9, 0, tzinfo=ny))
    assert weekend.iloc[0]["quote_date"] == "2026-05-29"


def test_a_point_in_time_run_is_not_touched_by_the_clock(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    meta = universe_frame()
    ticker = meta.index[0]
    extra = set(meta["benchmark"]) | {u for u in meta["underlying"] if isinstance(u, str)}
    bars = _ohlcv()
    monkeypatch.setattr(
        collect,
        "_download",
        lambda ticks, period, use_cache=True: {t: bars.copy() for t in sorted(set(ticks) | extra)},
    )
    ny = ZoneInfo("America/New_York")
    monkeypatch.setattr(collect, "_now", lambda: datetime(2026, 5, 29, 10, 10, tzinfo=ny))
    df = collect.collect_watchlist([ticker], rf_annual=0.0, as_of="2026-05-29")
    assert df.iloc[0]["quote_date"] == "2026-05-29"  # as-of names the bar; nothing is dropped


# ------------------------------------------------------------------ the price cache and the close
def _cache_file(tmp_path, written):
    import os

    f = tmp_path / "px.parquet"
    f.write_text("x")
    os.utime(f, (written.timestamp(), written.timestamp()))
    return f


def test_a_cache_written_during_the_session_is_stale_once_the_market_has_closed(tmp_path):
    """Its last bar was a live price; after 16:00 New York the real close exists."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    f = _cache_file(tmp_path, datetime(2026, 11, 13, 10, 10, tzinfo=ny))
    assert collect._fresh(f, 12, now=datetime(2026, 11, 13, 15, 0, tzinfo=ny)) is True
    assert collect._fresh(f, 12, now=datetime(2026, 11, 13, 16, 0, tzinfo=ny)) is False
    assert collect._fresh(f, 12, now=datetime(2026, 11, 13, 19, 36, tzinfo=ny)) is False


def test_a_cache_written_after_the_close_serves_until_the_next_close_or_its_ttl(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    f = _cache_file(tmp_path, datetime(2026, 11, 12, 17, 0, tzinfo=ny))
    assert collect._fresh(f, 24, now=datetime(2026, 11, 13, 10, 0, tzinfo=ny)) is True
    assert (
        collect._fresh(f, 24, now=datetime(2026, 11, 13, 16, 30, tzinfo=ny)) is False
    )  # a new close
    assert (
        collect._fresh(f, 12, now=datetime(2026, 11, 13, 6, 0, tzinfo=ny)) is False
    )  # 13 hours old
    assert collect._fresh(tmp_path / "missing.parquet", 12) is False


def test_completed_closes_is_the_one_place_other_commands_get_closes_from(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    bars = _ohlcv()  # last bar Friday 2026-05-29
    monkeypatch.setattr(collect, "_now", lambda: datetime(2026, 5, 29, 11, 0, tzinfo=ny))
    live = collect.completed_closes({"AAA": bars}, None)
    assert f"{live['AAA'].index[-1]:%Y-%m-%d}" == "2026-05-28"  # the open session is left out
    past = collect.completed_closes({"AAA": bars}, "2026-05-29")
    assert f"{past['AAA'].index[-1]:%Y-%m-%d}" == "2026-05-29"  # an as-of run names its bar
    assert collect.completed_closes({"AAA": bars.assign(Close=float("nan"))}, None) == {}
