from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import beat_qqq_data as bd  # noqa: E402
import kfrench  # noqa: E402

N_IND, N_MONTHS = 8, 10


def _daily(cols: list[str], rng: np.random.Generator) -> pd.DataFrame:
    idx = pd.bdate_range("2000-01-03", "2000-10-31")
    return pd.DataFrame(rng.normal(0, 0.01, (len(idx), len(cols))), index=idx, columns=cols)


def _kf(rng_seed: int = 0) -> kfrench.KFData:
    rng = np.random.default_rng(rng_seed)
    inds = [f"I{i}" for i in range(N_IND)]
    ind49_d = _daily(inds, rng)
    ind10_d = _daily(["J0", "J1"], rng)
    p6_d = _daily(["BIG LoBM", "SMALL LoBM"], rng)
    ff_d = _daily(["Mkt-RF", "SMB", "HML", "RF"], rng)
    ff_d["RF"] = 0.0001

    def monthly(d: pd.DataFrame) -> pd.DataFrame:
        return bd.compound_monthly(d)

    ind49_m, ind10_m, p6_m, ff_m = monthly(ind49_d), monthly(ind10_d), monthly(p6_d), monthly(ff_d)
    firms49 = pd.DataFrame(50, index=ind49_m.index, columns=ind49_m.columns)
    firms10 = pd.DataFrame(5, index=ind10_m.index, columns=ind10_m.columns)  # all ineligible
    return kfrench.KFData(
        ind49_d=ind49_d,
        ind49_m=ind49_m,
        ind49_m_xd=ind49_m,
        firms49_m=firms49,
        size49_m=firms49,
        ind10_d=ind10_d,
        ind10_m=ind10_m,
        ind10_m_xd=ind10_m,
        firms10_m=firms10,
        p6_d=p6_d,
        p6_m=p6_m,
        p6_m_xd=p6_m,
        ff_d=ff_d,
        ff_m=ff_m,
    )


def _levels(rng_seed: int = 1) -> dict[str, pd.Series]:
    rng = np.random.default_rng(rng_seed)
    idx = pd.bdate_range("2000-01-03", "2000-10-31")
    base = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    return {"ndx": base, "ndx_second": base.copy(), "qqq": base * 0.5, "qqq_second": base * 0.5}


def _fix_market(kf: kfrench.KFData) -> kfrench.KFData:
    """Make ff_m's Mkt-RF consistent with the compounded daily Mkt-RF + RF."""
    mkt = (kf.ff_d["Mkt-RF"] + kf.ff_d["RF"]).to_frame("m")
    mkt_m = bd.compound_monthly(mkt)["m"]
    ff_m = kf.ff_m.copy()
    ff_m["Mkt-RF"] = mkt_m - ff_m["RF"]
    return kfrench.KFData(**{**kf.__dict__, "ff_m": ff_m})


def _run(kf: kfrench.KFData, lv: dict[str, pd.Series | None]) -> list[str]:
    return bd.gate(
        _fix_market(kf),
        ndx=lv["ndx"],  # type: ignore[arg-type]
        ndx_second=lv["ndx_second"],  # type: ignore[arg-type]
        qqq=lv["qqq"],  # type: ignore[arg-type]
        qqq_second=lv["qqq_second"],
    )


def _bump(kf: kfrench.KFData, n: int, size: float) -> kfrench.KFData:
    m = kf.ind49_m.copy()
    for i in range(n):
        m.iloc[i, 0] += size
    return kfrench.KFData(**{**kf.__dict__, "ind49_m": m})


def test_compound_monthly_is_exact_and_nan_on_gaps() -> None:
    idx = pd.bdate_range("2000-01-03", "2000-02-29")
    d = pd.DataFrame({"a": 0.01}, index=idx)
    d.loc["2000-02-10", "a"] = np.nan
    out = bd.compound_monthly(d)
    jan = (1.01 ** int((idx.month == 1).sum())) - 1
    assert out.loc["2000-01-31", "a"] == pytest.approx(jan)
    assert np.isnan(out.loc["2000-02-29", "a"])


def test_gate_aborts_on_non_positive_level() -> None:
    lv: dict[str, pd.Series | None] = dict(_levels())
    bad = lv["ndx"].copy()  # type: ignore[union-attr]
    bad.iloc[5] = 0.0
    lv["ndx"] = bad
    with pytest.raises(bd.DataGateError, match="level <= 0"):
        _run(_kf(), lv)


def test_gate_aborts_when_a_month_differs_more_than_2pp() -> None:
    with pytest.raises(bd.DataGateError, match="2.0pp"):
        _run(_bump(_kf(), 1, 0.03), dict(_levels()))


def test_gate_aborts_when_over_2pct_of_months_differ_over_25bp() -> None:
    # 80 industry-months + 20 benchmark-like months = 100 eligible; 3 off by 0.30pp = 3% > 2%
    with pytest.raises(bd.DataGateError, match="> 2%"):
        _run(_bump(_kf(), 3, 0.003), dict(_levels()))
    # two of 100 is exactly 2%: not above the line
    _run(_bump(_kf(), 2, 0.003), dict(_levels()))


def test_gate_ignores_ineligible_industries() -> None:
    kf = _bump(_kf(), 1, 0.03)
    firms = kf.firms49_m.copy()
    firms.iloc[:, 0] = 3
    kf = kfrench.KFData(**{**kf.__dict__, "firms49_m": firms})
    _run(kf, dict(_levels()))


def test_gate_passes_small_noise_and_reports_distribution() -> None:
    kf = _bump(_kf(), 1, 0.0005)
    lines = _run(kf, dict(_levels()))
    dist = [ln for ln in lines if "distribution" in ln]
    assert len(dist) == 1 and "p99" in dist[0] and "max" in dist[0]


def test_gate_aborts_on_second_source_gap_over_50bp() -> None:
    lv: dict[str, pd.Series | None] = dict(_levels())
    sec = lv["qqq_second"].copy()  # type: ignore[union-attr]
    sec.loc["2000-05-15":] *= 1.01  # a 1% jump inside one month
    lv["qqq_second"] = sec
    with pytest.raises(bd.DataGateError, match="QQQ adjusted"):
        _run(_kf(), lv)
    lv2: dict[str, pd.Series | None] = dict(_levels())
    sec2 = lv2["ndx_second"].copy()  # type: ignore[union-attr]
    sec2.loc["2000-05-15":] *= 1.01
    lv2["ndx_second"] = sec2
    with pytest.raises(bd.DataGateError, match=r"\^NDX"):
        _run(_kf(), lv2)


def test_gate_warns_when_no_fmp_second_source() -> None:
    lv: dict[str, pd.Series | None] = dict(_levels())
    lv["qqq_second"] = None
    lines = _run(_kf(), lv)
    assert any("no FMP key" in ln for ln in lines)


def test_gate_warns_on_daily_move_over_40pct_without_abort() -> None:
    kf = _kf()
    d = kf.ind49_d.copy()
    d.iloc[3, 0] = 0.45
    # keep monthly consistent with the daily file so only the warning fires
    m = kf.ind49_m.copy()
    m.loc[:, :] = bd.compound_monthly(d)[m.columns]
    kf = kfrench.KFData(**{**kf.__dict__, "ind49_d": d, "ind49_m": m})
    lines = _run(kf, dict(_levels()))
    assert any("40%" in ln and "I0" in ln for ln in lines)


def test_second_source_ignores_partial_last_month() -> None:
    lv: dict[str, pd.Series | None] = dict(_levels())
    sec = lv["qqq_second"].iloc[:-1].copy()  # type: ignore[union-attr]
    first = lv["qqq"].copy()  # type: ignore[union-attr]
    first.iloc[-1] *= 1.05  # big move on the final day the other series lacks
    # end both mid-month so the last month is partial in the shorter series
    cut = pd.Timestamp("2000-10-18")
    lv["qqq"] = first.loc[: cut + pd.Timedelta(days=1)]
    lv["qqq_second"] = sec.loc[:cut]
    lv["qqq"].iloc[-1] *= 1.05  # type: ignore[union-attr]
    _run(_kf(), lv)


def test_second_source_never_spans_a_missing_month() -> None:
    lv: dict[str, pd.Series | None] = dict(_levels())
    sec = lv["ndx_second"].copy()  # type: ignore[union-attr]
    sec = sec[sec.index.month != 5]
    sec.loc["2000-06-01":] *= 1.02  # a 2% level shift: only a return spanning the gap shows it
    lv["ndx_second"] = sec
    _run(_kf(), lv)
    assert "2000-05-31" not in bd._monthly_returns(sec).index
    assert "2000-06-30" not in bd._monthly_returns(sec).index
    assert "2000-07-31" in bd._monthly_returns(sec).index


# ---- part 2: beds and point-in-time signals ---------------------------------

from etf_universe import load_run_config  # noqa: E402

CFG = load_run_config()["beat_qqq_test"]


def _panel_daily(seed: int = 3, start: str = "2018-01-01", end: str = "2021-12-31") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    d = pd.DataFrame(rng.normal(0.0004, 0.01, (len(idx), 3)), index=idx, columns=["a", "b", "c"])
    d.loc[: idx[40], "b"] = np.nan  # b starts later
    return d


def _month_ends(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(bd.fill_dates(days).index)


def test_fill_dates_skip_holidays_and_weekends() -> None:
    days = pd.bdate_range("2020-12-01", "2021-02-26")
    days = days.drop([pd.Timestamp("2020-12-25"), pd.Timestamp("2021-01-01")])
    fd = bd.fill_dates(days)
    assert list(fd.index) == [
        pd.Timestamp("2020-12-31"),
        pd.Timestamp("2021-01-29"),
        pd.Timestamp("2021-02-26"),
    ]
    assert fd[pd.Timestamp("2020-12-31")] == pd.Timestamp("2021-01-04")
    assert fd[pd.Timestamp("2021-01-29")] == pd.Timestamp("2021-02-01")
    assert pd.isna(fd[pd.Timestamp("2021-02-26")])  # no trading day after the calendar


def test_hi365_uses_calendar_days_not_rows() -> None:
    wk = pd.bdate_range("2019-01-01", "2021-03-31")
    peak = pd.Timestamp("2020-03-02")
    up = np.arange(len(wk)) * 0.002
    level = pd.Series(np.where(wk <= peak, 1 + up, 1 + up[wk.get_loc(peak)]), index=wk)
    level[wk > peak] -= 0.0005 * np.arange(1, int((wk > peak).sum()) + 1)
    ret_wk = (level / level.shift(1) - 1).to_frame("x")
    sats = pd.date_range("2019-01-05", "2021-03-27", freq="W-SAT")
    ret_sat = ret_wk.reindex(wk.union(sats))
    ret_sat.loc[sats, "x"] = 0.0  # a Saturday session that leaves Friday's level unchanged
    me = _month_ends(wk)
    p_wk = bd.build_signal_panel(ret_wk, None, me)
    p_sat = bd.build_signal_panel(ret_sat, None, me)
    np.testing.assert_allclose(p_wk.hi365, p_sat.hi365, equal_nan=True)
    lv = bd.levels(ret_wk)["x"]
    t = int(np.flatnonzero(me == pd.Timestamp("2021-01-29"))[0])
    window = lv[(lv.index > me[t] - pd.Timedelta(days=365)) & (lv.index <= me[t])]
    assert p_sat.hi365[t, 0] == pytest.approx(window.max())
    # the peak is 333 days back: a 252-row window on the Saturday calendar misses it
    rows = bd.levels(ret_sat)["x"].rolling(252, min_periods=1).max()
    assert rows[me[t]] < p_sat.hi365[t, 0] - 1e-9


def test_signal_panel_has_no_lookahead() -> None:
    daily = _panel_daily()
    daily.loc["2019-06-12", "c"] = np.nan  # an internal gap
    firms = pd.DataFrame(
        20.0, index=pd.date_range("2018-01-31", "2021-12-31", freq="ME"), columns=["a", "b"]
    )
    me = _month_ends(pd.DatetimeIndex(daily.index))
    t = 20
    shocked = daily.copy()
    shocked.loc[shocked.index > me[t]] *= 3.0
    p1 = bd.build_signal_panel(daily, firms, me)
    p2 = bd.build_signal_panel(shocked, firms, me)
    for field in ("me_level", "hi365", "rv_month", "vol182", "firms", "alive", "month_ok"):
        np.testing.assert_array_equal(
            getattr(p1, field)[: t + 1], getattr(p2, field)[: t + 1], err_msg=field
        )
    # fill t is the first trading day after month-end t: fill fields legitimately move
    np.testing.assert_array_equal(p1.fill_level[:t], p2.fill_level[:t])
    np.testing.assert_array_equal(p1.month_ret[: t - 1], p2.month_ret[: t - 1])
    assert not np.allclose(p1.fill_level[t], p2.fill_level[t])
    for a, b in ((12, 1), (6, 0)):
        np.testing.assert_array_equal(p1.trailing(t, a, b), p2.trailing(t, a, b))
    np.testing.assert_array_equal(p1.sma(t, 10), p2.sma(t, 10))


def test_eligible_needs_full_lookback_and_min_firms() -> None:
    daily = _panel_daily(start="2018-01-01", end="2020-12-31")
    daily["d"] = daily["a"]
    daily.loc["2019-03-13", "d"] = np.nan  # a missing day inside March 2019
    me = _month_ends(pd.DatetimeIndex(daily.index))
    daily.loc[: me[2], "b"] = np.nan  # b's first value is the fill after month-end 2
    firms = pd.DataFrame(
        20.0, index=pd.date_range("2018-01-31", "2020-12-31", freq="ME"), columns=["a", "b", "c"]
    )
    firms["c"] = 9.0
    p = bd.build_signal_panel(daily, firms, me)
    lb = 12
    a, b, c, d = 0, 1, 2, 3
    assert not p.eligible(lb - 1, lb, 10)[a]  # month-end t - 12 does not exist
    assert p.eligible(lb, lb, 10)[a]
    assert np.isinf(p.firms[:, d]).all()  # not an industry: no firm-count rule
    assert not p.eligible(lb + 2, lb, 10)[b] and p.eligible(lb + 3, lb, 10)[b]
    assert not p.eligible(30, lb, 10)[c] and p.eligible(30, lb, 9)[c]
    mar19 = int(np.flatnonzero(me == pd.Timestamp("2019-03-29"))[0])
    assert not p.month_ok[mar19, d] and p.alive[mar19, d]
    assert not p.eligible(mar19 + lb - 1, lb, 10)[d]
    assert p.eligible(mar19 + lb, lb, 10)[d]
    assert p.eligible(mar19 - 1, lb, 10)[d]


def _flat_ndx(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(1000.0, index=idx)


def test_qqq_proxy_continuous_at_splice() -> None:
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2021-01-04", "2021-06-30")
    ndx = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    qqq = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.012, len(idx)))), index=idx)
    splice = "2021-03-10"
    s = pd.Timestamp(splice)
    proxy = bd.qqq_proxy(ndx, qqq, y=0.01, er=0.002, splice=splice)
    prev = idx[idx.get_loc(s) - 1]
    assert proxy[s] / proxy[prev] - 1 == pytest.approx(qqq[s] / qqq[prev] - 1, abs=1e-12)
    after = proxy[proxy.index >= s]
    np.testing.assert_allclose(after / after.iloc[0], qqq[qqq.index >= s] / qqq[s], rtol=1e-12)
    n = len(idx)  # the calendar's only year counts its own rows
    before = proxy[proxy.index <= prev]
    exp = ndx[ndx.index <= prev].pct_change().iloc[1:] + (0.01 - 0.002) / n
    np.testing.assert_allclose(before.pct_change().iloc[1:], exp, rtol=1e-10)
    assert proxy.notna().all()


def test_qqq_proxy_splice_day_without_prior_qqq_close_steps_on_ndx() -> None:
    idx = pd.bdate_range("2021-01-04", "2021-06-30")
    ndx = pd.Series(np.linspace(1000, 1100, len(idx)), index=idx)
    s = pd.Timestamp("2021-03-10")
    qqq = pd.Series(np.linspace(50, 60, int((idx >= s).sum())), index=idx[idx >= s])
    proxy = bd.qqq_proxy(ndx, qqq, y=0.01, er=0.002, splice="2021-03-10")
    prev = idx[idx.get_loc(s) - 1]
    n = len(idx)
    assert proxy[s] / proxy[prev] - 1 == pytest.approx(ndx[s] / ndx[prev] - 1 + 0.008 / n)
    nxt = idx[idx.get_loc(s) + 1]
    assert proxy[nxt] / proxy[s] - 1 == pytest.approx(qqq[nxt] / qqq[s] - 1)
    assert proxy.notna().all()


def test_qqq_proxy_adds_yield_minus_er_before_splice() -> None:
    days_2021 = pd.bdate_range("2021-01-01", "2021-12-31").drop(
        pd.to_datetime(
            [
                "2021-01-01",
                "2021-01-18",
                "2021-02-15",
                "2021-04-02",
                "2021-05-31",
                "2021-07-05",
                "2021-09-06",
                "2021-11-25",
                "2021-12-24",
            ]
        )
    )
    assert len(days_2021) == 252
    idx = pd.DatetimeIndex([pd.Timestamp("2020-12-31")]).append(days_2021)
    qqq = pd.Series(1.0, index=pd.bdate_range("2021-12-31", "2022-01-10"))
    ndx = _flat_ndx(idx)
    proxy = bd.qqq_proxy(ndx, qqq, y=0.01, er=0.002, splice="2022-01-03", calendar=idx)
    growth = proxy[pd.Timestamp("2021-12-31")] / proxy[pd.Timestamp("2020-12-31")]
    assert growth == pytest.approx((1 + (0.01 - 0.002) / 252) ** 252, rel=1e-12)


def test_qqq_proxy_partial_first_year_uses_the_calendar_count() -> None:
    cal = pd.bdate_range("2020-01-01", "2023-12-31")
    n21 = int((cal.year == 2021).sum())
    ndx = _flat_ndx(cal[(cal >= "2021-10-01") & (cal < "2023-01-01")])
    qqq = pd.Series(1.0, index=cal[cal >= "2023-01-02"][:5])
    ndx = pd.concat([ndx, _flat_ndx(qqq.index)])
    with_cal = bd.qqq_proxy(ndx, qqq, y=0.01, er=0.002, splice="2023-01-02", calendar=cal)
    oct_step = with_cal.pct_change().loc["2021-10-05"]
    assert oct_step == pytest.approx(0.008 / n21)
    # without a calendar the cut first year takes the count of the year after it
    own = bd.qqq_proxy(ndx, qqq, y=0.01, er=0.002, splice="2023-01-02")
    n22 = int((ndx.index.year == 2022).sum())
    assert own.pct_change().loc["2021-10-05"] == pytest.approx(0.008 / n22)


def test_cost_schedule_steps_on_locked_dates() -> None:
    dates = pd.DatetimeIndex(
        ["1975-04-30", "1975-05-01", "1998-12-31", "1999-01-01", "2026-09-01", pd.NaT]
    )
    np.testing.assert_allclose(
        bd.cost_per_side(dates, CFG), [0.005, 0.0025, 0.0025, 0.0015, 0.0015, np.nan]
    )
    np.testing.assert_allclose(
        bd.cost_per_side(dates, CFG, mult=CFG["cost_mult_stress"])[:4],
        [0.010, 0.005, 0.005, 0.003],
    )
    gap = {"cost_per_side": [[None, "1975-04-30", 0.005], ["1975-05-02", None, 0.0025]]}
    with pytest.raises(ValueError, match="1975-05-01"):
        bd.cost_per_side(pd.DatetimeIndex(["1975-05-01"]), gap)


def test_dead_asset_month_ret_is_nan_after_last_valid() -> None:
    days = pd.bdate_range("2020-01-01", "2020-08-31")
    daily = pd.DataFrame({"x": 0.01, "y": 0.0}, index=days)
    last = pd.Timestamp("2020-04-15")
    daily.loc[daily.index > last, "x"] = np.nan
    me = _month_ends(days)
    p = bd.build_signal_panel(daily, None, me)
    lv = bd.levels(daily)["x"]
    assert (lv[lv.index > last] == lv[last]).all()  # flat after its last value
    dead = bd.dead_mask(daily)["x"]
    assert not dead[last] and dead[dead.index > last].all()
    fills = p.fills
    assert fills is not None
    k = int(np.flatnonzero((fills[:-1] < last) & (fills[1:] > last))[0])  # dies inside row k
    assert p.month_ret[k, 0] == pytest.approx(lv[last] / lv[fills[k]] - 1)
    assert np.isnan(p.month_ret[k + 1 :, 0]).all()
    assert np.isfinite(p.month_ret[:k, 0]).all()
    assert p.alive[: k + 1, 0].all() and not p.alive[k + 1 :, 0].any()
    # fill t+1 is missing on the last two rows: the last fill is NaT
    assert np.isfinite(p.month_ret[:-2, 1]).all() and np.isnan(p.month_ret[-2:, 1]).all()
    # a death exactly on a fill day leaves that row's month_ret NaN
    daily2 = daily.copy()
    daily2["x"] = 0.01
    daily2.loc[daily2.index > fills[k], "x"] = np.nan
    p2 = bd.build_signal_panel(daily2, None, me)
    assert np.isfinite(p2.month_ret[k - 1, 0]) and np.isnan(p2.month_ret[k, 0])


def test_levels_nan_before_first_value_and_flat_through_gaps() -> None:
    days = pd.bdate_range("2020-01-01", "2020-01-31")
    d = pd.DataFrame({"x": 0.01}, index=days)
    d.loc[: days[2], "x"] = np.nan
    d.loc[days[5], "x"] = np.nan
    lv = bd.levels(d)["x"]
    assert lv[: days[2]].isna().all()
    assert lv[days[3]] == pytest.approx(1.01)
    assert lv[days[5]] == lv[days[4]]
    assert not bd.dead_mask(d)["x"].any()


def test_net_of_er_uses_the_calendar_year_count_and_keeps_nan() -> None:
    days = pd.bdate_range("2019-07-01", "2022-03-31")
    d = pd.DataFrame({"x": 0.001, "y": 0.001}, index=days)
    d.loc[:"2020-06-30", "y"] = np.nan  # y starts later: still the calendar's count
    out = bd.net_of_er(d, 0.004)
    n20, n21 = int((days.year == 2020).sum()), int((days.year == 2021).sum())
    assert out.loc["2020-08-03", "y"] == pytest.approx(0.001 - 0.004 / n20)
    assert out.loc["2020-08-03", "x"] == pytest.approx(0.001 - 0.004 / n20)
    assert out.loc["2019-08-01", "x"] == pytest.approx(0.001 - 0.004 / n20)  # cut first year
    assert out.loc["2022-02-01", "x"] == pytest.approx(0.001 - 0.004 / n21)  # cut last year
    assert out.loc[:"2020-06-30", "y"].isna().all()


def _long_kf(start: str, end: str, seed: int = 11) -> kfrench.KFData:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)

    def daily(cols: list[str]) -> pd.DataFrame:
        return pd.DataFrame(
            rng.normal(0.0003, 0.01, (len(idx), len(cols))), index=idx, columns=cols
        )

    ind49 = daily(["Telcm", "Chips", "Softw"])
    ind10 = daily(["Telcm", "HiTec"])
    p6 = daily(["SMALL LoBM", "BIG LoBM"])
    ff = daily(["Mkt-RF", "SMB", "HML", "RF"])
    ff["RF"] = 0.0001
    months = pd.date_range(idx[0], idx[-1], freq="ME")
    firms49 = pd.DataFrame(30.0, index=months, columns=ind49.columns)
    firms10 = pd.DataFrame(30.0, index=months, columns=ind10.columns)
    m = pd.DataFrame(index=months)
    return kfrench.KFData(
        ind49_d=ind49,
        ind49_m=m,
        ind49_m_xd=m,
        firms49_m=firms49,
        size49_m=firms49,
        ind10_d=ind10,
        ind10_m=m,
        ind10_m_xd=m,
        firms10_m=firms10,
        p6_d=p6,
        p6_m=m,
        p6_m_xd=m,
        ff_d=ff,
        ff_m=m,
    )


def _closes(rng_seed: int = 13) -> dict[str, pd.Series]:
    rng = np.random.default_rng(rng_seed)

    def walk(start: str, end: str, p0: float) -> pd.Series:
        idx = pd.bdate_range(start, end)
        return pd.Series(p0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)

    return {
        "^IXIC": walk("1984-01-02", "1994-12-30", 250.0),
        "^NDX": walk("1985-10-01", "1994-12-30", 110.0),
        "QQQ": walk("1990-03-12", "1994-12-30", 40.0),
    }


def test_design_bed_columns_benchmark_and_starts() -> None:
    kf = _long_kf("1984-01-02", "1993-09-30")
    cfg = {
        **CFG,
        "qqq_splice": "1990-03-12",
        "design": {"first_start": "1985-11", "outcome_end": "1993-06"},
    }
    bed = bd.build_design_bed(kf, _closes(), cfg)
    p = bed.panel
    assert p.assets == (
        "kf49:Telcm",
        "kf49:Chips",
        "kf49:Softw",
        "kf10:Telcm",
        "kf10:HiTec",
        "B",
        "M",
        "RF",
    )
    assert bed.benchmarks == ("B",)
    assert bed.col == {"B": 5, "M": 6, "RF": 7}
    np.testing.assert_array_equal(bed.universes["kf49"], [0, 1, 2])
    np.testing.assert_array_equal(bed.universes["kf10"], [3, 4])
    assert len(bed.universes["u1"]) == 0 and len(bed.universes["u2"]) == 0
    fills = p.fills
    assert fills is not None
    b = bed.col["B"]
    pre = np.asarray(fills < pd.Timestamp("1985-10-01"))
    assert np.isnan(p.fill_level[pre, b]).all() and np.isnan(p.month_ret[pre, b]).all()
    assert np.isfinite(p.me_level[pre, b][-12:]).all()  # ^IXIC history feeds the signals
    on = int(np.flatnonzero(~pre)[0])
    assert fills[on] == pd.Timestamp("1985-10-01") and np.isfinite(p.month_ret[on, b])
    assert np.isinf(p.firms[:, b]).all() and np.isfinite(p.firms[:, 0]).all()
    np.testing.assert_allclose(bed.costs[:-1], bd.cost_per_side(fills[:-1], cfg))
    # starts: labels 1985-11.. while row s + 83 <= last_outcome
    labels = fills[bed.starts].to_period("M")
    assert str(labels[0]) == "1985-11"
    assert int(bed.starts[-1]) + max(cfg["horizons"]) - 1 == bed.last_outcome
    assert str(fills[bed.last_outcome + 1].to_period("M")) == "1993-06"
    assert np.array_equal(bed.starts, np.arange(bed.starts[0], bed.starts[-1] + 1))
    assert len(bed.starts) == 8  # labels 1985-11 .. 1986-06


def test_design_bed_market_and_sleeves_are_net_of_their_fees() -> None:
    kf = _long_kf("1984-01-02", "1993-09-30")
    cfg = {
        **CFG,
        "qqq_splice": "1990-03-12",
        "design": {"first_start": "1985-11", "outcome_end": "1993-06"},
    }
    bed = bd.build_design_bed(kf, _closes(), cfg)
    p, fills = bed.panel, bed.panel.fills
    assert fills is not None
    t = 30
    span = (kf.ff_d.index > fills[t]) & (kf.ff_d.index <= fills[t + 1])
    n = 261.0  # weekdays in 1986, the synthetic calendar's count
    mkt = (kf.ff_d["Mkt-RF"] + kf.ff_d["RF"])[span] - cfg["er_bench"] / n
    chips = kf.ind49_d["Chips"][span] - cfg["er_sleeve"] / n
    assert fills[t].year == 1986 and fills[t + 1].year == 1986
    assert p.month_ret[t, bed.col["M"]] == pytest.approx(float(np.prod(1 + mkt) - 1))
    assert p.month_ret[t, 1] == pytest.approx(float(np.prod(1 + chips) - 1))
    rf = kf.ff_d["RF"][span]
    assert p.month_ret[t, bed.col["RF"]] == pytest.approx(float(np.prod(1 + rf) - 1))


def test_confirm_bed_benchmarks_and_starts() -> None:
    kf = _long_kf("1999-01-04", "2010-12-31")
    cfg = {
        **CFG,
        "confirm": {"first_start": "2001-01", "last_start": "2002-01", "outcome_end": "2008-12"},
    }
    bed = bd.build_confirm_bed(kf, cfg)
    p = bed.panel
    assert p.assets[-3:] == ("B", "B1", "RF")
    assert bed.benchmarks == ("B1", "B")
    assert bed.col["M"] == bed.col["B1"] and bed.col["B"] != bed.col["B1"]
    fills = p.fills
    assert fills is not None
    labels = fills[bed.starts].to_period("M")
    assert str(labels[0]) == "2001-01" and str(labels[-1]) == "2002-01"
    assert len(bed.starts) == 13
    assert str(fills[bed.last_outcome].to_period("M")) == "2008-12"  # the Dec 2008 return
    assert int(bed.starts[-1]) + max(cfg["horizons"]) - 1 == bed.last_outcome
    t = 40
    span = (kf.p6_d.index > fills[t]) & (kf.p6_d.index <= fills[t + 1])
    n = float((kf.p6_d.index.year == fills[t].year).sum())
    assert fills[t].year == fills[t + 1].year
    big = kf.p6_d["BIG LoBM"][span] - cfg["er_bench"] / n
    assert p.month_ret[t, bed.col["B"]] == pytest.approx(float(np.prod(1 + big) - 1))
