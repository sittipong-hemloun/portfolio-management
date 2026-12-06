from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import beat_qqq_data as bd  # noqa: E402
import kfrench  # noqa: E402
from etf_universe import load_run_config  # noqa: E402

N_IND, N_MONTHS = 8, 10
CFG = load_run_config()["beat_qqq_test"]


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
    # 80 eligible industry-months: 2 off by 0.30pp = 2.5% > 2%; 1 off = 1.25% <= 2%
    with pytest.raises(bd.DataGateError, match="> 2%"):
        _run(_bump(_kf(), 2, 0.003), dict(_levels()))
    _run(_bump(_kf(), 1, 0.003), dict(_levels()))


def test_gate_aborts_on_benchmark_diff_over_1pp() -> None:
    kf = _fix_market(_kf())
    p6_m = kf.p6_m.copy()
    p6_m.iloc[2, p6_m.columns.get_loc("BIG LoBM")] += 0.015
    kf_bad = kfrench.KFData(**{**kf.__dict__, "p6_m": p6_m})
    with pytest.raises(bd.DataGateError, match="benchmark BIG_LoBM"):
        bd.gate(
            kf_bad,
            ndx=_levels()["ndx"],
            ndx_second=_levels()["ndx_second"],
            qqq=_levels()["qqq"],
            qqq_second=_levels()["qqq_second"],
        )


def test_gate_ndx_pre_splice_strict_and_post_splice_warning() -> None:
    idx = pd.bdate_range("1998-01-02", "2000-06-30")
    rng = np.random.default_rng(7)
    base = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    ndx2 = base.copy()
    ndx2.loc["2000-03-15":] *= 1.02  # post-splice jump -> warning only, no abort
    lines = bd.gate(
        _fix_market(_kf()),
        ndx=base,
        ndx_second=ndx2,
        qqq=base * 0.5,
        qqq_second=base * 0.5,
        ndx_splice="1999-03-10",
    )
    assert any("post-splice" in ln for ln in lines)
    ndx2_pre = base.copy()
    ndx2_pre.loc["1998-08-15":] *= 1.01  # pre-splice jump -> abort!
    with pytest.raises(bd.DataGateError, match="pre-splice"):
        bd.gate(
            _fix_market(_kf()),
            ndx=base,
            ndx_second=ndx2_pre,
            qqq=base * 0.5,
            qqq_second=base * 0.5,
            ndx_splice="1999-03-10",
        )


def test_gate_qqq_allows_reversing_single_day_tick_and_aborts_permanent_shift() -> None:
    idx = pd.bdate_range("1999-04-01", "2020-06-30")
    rng = np.random.default_rng(11)
    base = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    sec_tick = base.copy()
    # One single month-end tick (+0.8%) that snaps back next day: 2/254 < 1%, net 2m ~ 0 -> PASS
    sec_tick.loc["2000-11-30"] *= 1.008
    lines = bd._check_second_source("QQQ adjusted", base, sec_tick, allow_single_tick=True)
    assert any("single-month breach" in ln for ln in lines)
    # Permanent +0.8% shift stays in 2-month cumulative -> ABORT
    sec_perm = base.copy()
    sec_perm.loc["2000-11-30":] *= 1.008
    with pytest.raises(bd.DataGateError, match="2-month cumulative"):
        bd._check_second_source("QQQ adjusted", base, sec_perm, allow_single_tick=True)


def _qqq_pair_base(seed: int = 11) -> pd.Series:
    idx = pd.bdate_range("1999-04-01", "2020-06-30")
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)


def _drift_from(level: pd.Series, month_ends: list[str], step: float) -> pd.Series:
    """`level` shifted up by `step` (compounding) at each listed month-end, kept afterwards:
    each listed month's return is ~`step` higher, every other month unchanged."""
    out = level.copy()
    for me in month_ends:
        out.loc[pd.Timestamp(me) :] *= 1.0 + step
    return out


def test_gate_qqq_two_month_rule_catches_same_sign_drift_below_50bp() -> None:
    """Ruling R26: every consecutive pair of common months is checked, so two +0.40pp months
    (0.80pp over two months, neither over 0.5pp alone) abort, and so does a year of +0.45pp."""
    base = _qqq_pair_base()
    two = _drift_from(base, ["2005-03-31", "2005-04-29"], 0.004)
    with pytest.raises(bd.DataGateError, match="same-sign drift"):
        bd._check_second_source("QQQ adjusted", base, two, allow_single_tick=True)
    year = [str(d.date()) for d in pd.bdate_range("2010-01-01", "2010-12-31", freq="BME")]
    drift = _drift_from(base, year, 0.0045)
    with pytest.raises(bd.DataGateError, match="2-month cumulative"):
        bd._check_second_source("QQQ adjusted", base, drift, allow_single_tick=True)
    # One isolated +0.40pp month is under every threshold: passes.
    one = _drift_from(base, ["2005-03-31"], 0.004)
    bd._check_second_source("QQQ adjusted", base, one, allow_single_tick=True)


def test_gate_qqq_breach_month_nets_with_neighbour_and_true_max_is_reported() -> None:
    """Spec v2's own example: one bad day on 1999-11-30 puts Nov and Dec each over 0.5pp with
    opposite signs; they net to ~0 over the two months, so the gate passes. The report gives
    the max over non-breach pairs (the binding rule), the TRUE max over all pairs (here a
    breach month paired with its other neighbour, above 50bp) and each breach's netting."""
    base = _qqq_pair_base(seed=5)
    tick = base.copy()
    tick.loc["1999-11-30"] *= 1.0 - 0.0076
    lines = bd._check_second_source("QQQ adjusted", base, tick, allow_single_tick=True)
    head = next(ln for ln in lines if "consecutive 2-month pairs" in ln)
    assert "max over non-breach pairs" in head and "max over all pairs" in head
    all_bp = float(head.split("max over all pairs ")[1].split("bp")[0])
    non_bp = float(head.split("max over non-breach pairs ")[1].split("bp")[0])
    assert all_bp > 50.0 > non_bp
    breaches = [ln for ln in lines if "single-month breach" in ln]
    assert [ln.split(": ")[1][:7] for ln in breaches] == ["1999-11", "1999-12"]
    assert "nets with 1999-12" in breaches[0] and "nets with 1999-11" in breaches[1]
    netted = float(breaches[0].split(" to ")[1].split("bp")[0])
    assert netted < 50.0


def test_two_month_gaps_cover_every_consecutive_pair_only() -> None:
    a = pd.Series(
        [0.01, 0.02, -0.01, 0.03],
        index=pd.DatetimeIndex(["2001-01-31", "2001-02-28", "2001-03-31", "2001-05-31"]),
    )
    b = a.copy()
    b.iloc[1] += 0.003
    pairs = bd._two_month_gaps(a, b, pd.DatetimeIndex(a.index))
    # Mar -> May is not consecutive (April missing): two pairs only.
    assert list(pairs["second"].dt.strftime("%Y-%m")) == ["2001-02", "2001-03"]
    assert pairs["gap2"].iloc[0] == pytest.approx(1.01 * 0.003)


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


def _rows365(cal: pd.DatetimeIndex, dates: pd.DatetimeIndex | list[pd.Timestamp]) -> np.ndarray:
    """Brute force: rows of `cal` in the 365 calendar days up to and including each date."""
    year = pd.Timedelta(days=365)
    return np.array([float(((cal > d - year) & (cal <= d)).sum()) for d in dates])


def _accrual(cal: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> np.ndarray:
    """Expected fee divisor: `_rows365`, with the calendar's first full window inside its
    first 365 days."""
    full_from = cal[0] + pd.Timedelta(days=365)
    first_full = cal[cal >= full_from][0]
    n = _rows365(cal, dates)
    n[np.asarray(dates < full_from)] = _rows365(cal, [first_full])[0]
    return n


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
    idx = pd.bdate_range("2019-01-01", "2021-06-30")
    ndx = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    qqq = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.012, len(idx)))), index=idx)
    splice = "2021-03-10"
    s = pd.Timestamp(splice)
    proxy = bd.qqq_proxy(ndx, qqq, y=0.01, er=0.002, splice=splice)
    prev = idx[idx.get_loc(s) - 1]
    assert proxy[s] / proxy[prev] - 1 == pytest.approx(qqq[s] / qqq[prev] - 1, abs=1e-12)
    after = proxy[proxy.index >= s]
    np.testing.assert_allclose(after / after.iloc[0], qqq[qqq.index >= s] / qqq[s], rtol=1e-12)
    pre = idx[(idx > idx[0]) & (idx <= prev)]
    exp = ndx.pct_change()[pre] + (0.01 - 0.002) / _accrual(idx, pre)
    np.testing.assert_allclose(proxy.pct_change()[pre], exp, rtol=1e-10)
    assert proxy.notna().all()


def test_qqq_proxy_splice_day_without_prior_qqq_close_steps_on_ndx() -> None:
    idx = pd.bdate_range("2020-01-01", "2021-06-30")
    ndx = pd.Series(np.linspace(1000, 1100, len(idx)), index=idx)
    s = pd.Timestamp("2021-03-10")
    qqq = pd.Series(np.linspace(50, 60, int((idx >= s).sum())), index=idx[idx >= s])
    proxy = bd.qqq_proxy(ndx, qqq, y=0.01, er=0.002, splice="2021-03-10")
    prev = idx[idx.get_loc(s) - 1]
    n = _rows365(idx, [s])[0]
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
    year = pd.Timedelta(days=365)
    # a calendar that repeats every 365 days: every trailing 365-day window holds 252 rows
    cal = (days_2021 - year).append(days_2021).append(days_2021 + year)
    assert set(_rows365(cal, days_2021)) == {252.0}
    idx = pd.DatetimeIndex([pd.Timestamp("2020-12-31")]).append(days_2021)
    qqq = pd.Series(1.0, index=pd.bdate_range("2021-12-31", "2022-01-10"))
    proxy = bd.qqq_proxy(_flat_ndx(idx), qqq, y=0.01, er=0.002, splice="2022-01-03", calendar=cal)
    growth = proxy[pd.Timestamp("2021-12-31")] / proxy[pd.Timestamp("2020-12-31")]
    assert growth == pytest.approx((1 + (0.01 - 0.002) / 252) ** 252, rel=1e-12)


def _wednesdays_dropped(days: pd.DatetimeIndex, start: str, end: str) -> pd.DatetimeIndex:
    """A calendar whose years differ in length: Wednesdays closed in [start, end]."""
    return days[~((days >= start) & (days <= end) & (days.dayofweek == 2))]


def test_qqq_proxy_accrual_reads_no_later_calendar() -> None:
    cal = _wednesdays_dropped(
        pd.bdate_range("2018-01-01", "2021-12-31"), "2020-07-01", "2020-12-31"
    )
    ndx = pd.Series(np.linspace(1000, 1500, len(cal)), index=cal)
    qqq = pd.Series(1.0, index=pd.bdate_range("2021-12-01", "2021-12-31"))
    full = bd.qqq_proxy(ndx, qqq, y=0.01, er=0.002, splice="2021-12-02", calendar=cal)
    cut = pd.Timestamp("2020-05-29")
    ndx_cut, cal_cut = ndx[:cut], cal[cal <= cut]
    q_cut = pd.Series(1.0, index=[cut])
    part = bd.qqq_proxy(ndx_cut, q_cut, y=0.01, er=0.002, splice=str(cut.date()), calendar=cal_cut)
    np.testing.assert_allclose(part[: ndx_cut.index[-2]], full[: ndx_cut.index[-2]], rtol=1e-13)
    step = full.pct_change()["2020-11-05"] - ndx.pct_change()["2020-11-05"]
    assert step == pytest.approx(0.008 / _rows365(cal, [pd.Timestamp("2020-11-05")])[0])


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


def test_net_of_er_accrues_over_trailing_365_day_rows_and_keeps_nan() -> None:
    days = _wednesdays_dropped(
        pd.bdate_range("2019-07-01", "2022-03-31"), "2020-07-01", "2020-12-31"
    )
    d = pd.DataFrame({"x": 0.001, "y": 0.001}, index=days)
    d.loc[:"2020-06-30", "y"] = np.nan  # y starts later: still the calendar's count
    out = bd.net_of_er(d, 0.004)
    np.testing.assert_allclose(out["x"].to_numpy(), 0.001 - 0.004 / _accrual(days, days))
    live = days[days > pd.Timestamp("2020-06-30")]
    np.testing.assert_allclose(out.loc[live, "y"].to_numpy(), 0.001 - 0.004 / _accrual(days, live))
    assert out.loc[:"2020-06-30", "y"].isna().all()
    # point in time: a later run (more calendar, later closures) leaves earlier days alone
    cut = pd.Timestamp("2020-08-31")
    early = bd.net_of_er(d.loc[:cut], 0.004)
    np.testing.assert_allclose(early.to_numpy(), out.loc[:cut].to_numpy(), equal_nan=True)
    with pytest.raises(ValueError, match="365 days"):
        bd.net_of_er(d.loc[:"2020-03-31"], 0.004)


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
    np.testing.assert_allclose(bed.costs[:-1], 0.0025)  # every fill is 1975-05..1998
    assert np.isnan(bed.costs[-1])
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
    n = _rows365(pd.DatetimeIndex(kf.ff_d.index), kf.ff_d.index[span])
    mkt = (kf.ff_d["Mkt-RF"] + kf.ff_d["RF"])[span] - cfg["er_bench"] / n
    chips = kf.ind49_d["Chips"][span] - cfg["er_sleeve"] / n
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
    n = _rows365(pd.DatetimeIndex(kf.p6_d.index), kf.p6_d.index[span])
    big = kf.p6_d["BIG LoBM"][span] - cfg["er_bench"] / n
    assert p.month_ret[t, bed.col["B"]] == pytest.approx(float(np.prod(1 + big) - 1))


def test_confirm_bed_refuses_a_last_start_that_does_not_fit() -> None:
    kf = _long_kf("1999-01-04", "2010-12-31")
    cfg = {
        **CFG,
        "confirm": {"first_start": "2001-01", "last_start": "2003-01", "outcome_end": "2008-12"},
    }
    with pytest.raises(ValueError, match="last_start 2003-01"):
        bd.build_confirm_bed(kf, cfg)


def test_bed_costs_step_at_the_locked_fill_dates() -> None:
    kf = _long_kf("1974-01-02", "1999-06-30")
    cfg = {
        **CFG,
        "confirm": {"first_start": "1975-01", "last_start": "1975-06", "outcome_end": "1999-01"},
    }
    bed = bd.build_confirm_bed(kf, cfg)
    fills = bed.panel.fills
    assert fills is not None
    want = {"1975-04-01": 0.005, "1975-05-01": 0.0025, "1998-12-01": 0.0025, "1999-01-01": 0.0015}
    for day, cost in want.items():
        t = int(np.flatnonzero(fills == pd.Timestamp(day))[0])
        assert bed.costs[t] == pytest.approx(cost), day


def test_signal_panel_truncation_equivalence() -> None:
    rng = np.random.default_rng(17)
    wk = pd.bdate_range("2017-01-02", "2020-12-31")
    sats = pd.date_range("2017-01-07", "2017-12-30", freq="W-SAT")  # Saturday sessions
    days = _wednesdays_dropped(wk.union(sats), "2019-07-01", "2019-12-31")
    daily = pd.DataFrame(
        rng.normal(0.0003, 0.01, (len(days), 3)), index=days, columns=["a", "b", "c"]
    )
    daily.loc[:"2017-05-15", "b"] = np.nan  # starts later
    daily.loc["2018-03-14", "c"] = np.nan  # an internal gap
    firms = pd.DataFrame(
        15.0, index=pd.date_range("2017-01-31", "2020-12-31", freq="ME"), columns=["a", "b"]
    )
    size = firms * pd.DataFrame(
        np.arange(len(firms))[:, None] + np.array([[1.0, 2.0]]),
        index=firms.index,
        columns=["a", "b"],
    )
    me = _month_ends(days)
    full = bd.build_signal_panel(daily, firms, me, size)
    signals = (
        "me_level", "hi365", "rv_month", "vol182", "firms", "alive", "month_ok", "size",
        "me_day_pos",
    )  # fmt: skip
    for when in ("2017-11-30", "2019-09-30", "2019-12-31"):
        t = int(np.flatnonzero(me == pd.Timestamp(when))[0])
        part = bd.build_signal_panel(daily.loc[: me[t]], firms, me[: t + 1], size)
        for field in signals:
            np.testing.assert_array_equal(
                getattr(part, field), getattr(full, field)[: t + 1], err_msg=f"{field} {when}"
            )
        # daily rows up to month-end t (ruling R8): the same returns on the same days
        assert part.daily_ret is not None and full.daily_ret is not None
        assert part.days is not None and full.days is not None and full.me_day_pos is not None
        d = int(full.me_day_pos[t]) + 1
        np.testing.assert_array_equal(part.daily_ret, full.daily_ret[:d])
        assert part.days.equals(full.days[:d])
        # a fill lies after its month-end: only fills up to month-end t exist in `part`
        np.testing.assert_array_equal(part.fill_level[:t], full.fill_level[:t])
        np.testing.assert_array_equal(part.month_ret[: t - 1], full.month_ret[: t - 1])
        assert part.fills is not None and full.fills is not None
        assert part.fills[:t].equals(full.fills[:t])


def test_signal_panel_keeps_daily_returns_and_their_calendar() -> None:
    """Ruling R8: the panel carries the daily returns, their dates and each month-end's row,
    so a rule can form a sleeve's daily series over a calendar-day window."""
    wk = pd.bdate_range("2017-01-02", "2019-12-31")
    days = _wednesdays_dropped(wk, "2018-07-01", "2018-12-31")
    daily = pd.DataFrame(
        np.random.default_rng(5).normal(0, 0.01, (len(days), 2)), index=days, columns=["a", "b"]
    )
    daily.loc[:"2017-03-15", "b"] = np.nan
    me = _month_ends(days)
    p = bd.build_signal_panel(daily, None, me)
    assert p.daily_ret is not None and p.days is not None and p.me_day_pos is not None
    np.testing.assert_array_equal(p.daily_ret, daily.to_numpy())
    assert p.days.equals(days)
    np.testing.assert_array_equal(p.days[p.me_day_pos], me)
    t = int(np.flatnonzero(me == pd.Timestamp("2018-12-31"))[0])
    for span, n_days in (("182D", 182), ("365D", 365)):
        rows = p.window_rows(t, span)
        inside = (days > me[t] - pd.Timedelta(days=n_days)) & (days <= me[t])
        np.testing.assert_array_equal(np.arange(len(days))[rows], np.flatnonzero(inside))
    assert p.window_rows(t, "365D").stop == p.me_day_pos[t] + 1
    # the panel's own vol182 is the SD over the 182-day rows, annualized by the 365-day rows
    rows, year = p.window_rows(t, "182D"), p.window_rows(t, "365D")
    n_year = year.stop - year.start
    assert p.vol182[t, 0] == pytest.approx(daily["a"].to_numpy()[rows].std(ddof=1) * n_year**0.5)


def test_signal_panel_size_is_firm_size_times_firms_for_kf49_only() -> None:
    """Ruling R13: size = KF49 Average Firm Size x Number of Firms by calendar month; NaN on
    every other column."""
    kf = _long_kf("1984-01-02", "1993-09-30")
    months = kf.firms49_m.index
    avg = pd.DataFrame(
        np.arange(len(months))[:, None] + np.array([[1.0, 2.0, 3.0]]),
        index=months,
        columns=kf.firms49_m.columns,
    )
    firms = kf.firms49_m.copy()
    firms["Chips"] = 12.0
    kf = kfrench.KFData(**{**kf.__dict__, "size49_m": avg, "firms49_m": firms})
    cfg = {
        **CFG,
        "qqq_splice": "1990-03-12",
        "design": {"first_start": "1985-11", "outcome_end": "1993-06"},
    }
    bed = bd.build_design_bed(kf, _closes(), cfg)
    p = bed.panel
    assert p.size is not None and p.size.shape == p.me_level.shape
    want = (avg * firms).to_numpy()
    rows = np.searchsorted(pd.DatetimeIndex(months).to_period("M"), p.month_ends.to_period("M"))
    np.testing.assert_allclose(p.size[:, :3], want[rows])
    assert np.isnan(p.size[:, 3:]).all()  # kf10, B, M, RF
    # a hand-made panel without sizes reads as all-NaN, not as a crash
    q = bd.build_signal_panel(
        _panel_daily(), None, _month_ends(pd.DatetimeIndex(_panel_daily().index))
    )
    assert q.size is not None and np.isnan(q.size).all()


# ---- Task 11: ETF bed, MEM variants/drag & U2 tracking table ---------------------------


def _synthetic_etf_closes(
    start: str = "2000-01-03", end: str = "2010-12-31", seed: int = 101
) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)

    def walk(mu: float, sig: float, p0: float = 100.0, s_idx: pd.DatetimeIndex = idx) -> pd.Series:
        r = rng.normal(mu, sig, len(s_idx))
        return pd.Series(p0 * np.cumprod(1.0 + r), index=s_idx)

    closes: dict[str, pd.Series] = {
        "QQQ": walk(0.0003, 0.012, 50.0),
        "SPY": walk(0.00025, 0.010, 100.0),
        "XLK": walk(0.00035, 0.012),
        "XLE": walk(0.00025, 0.014),
        "XLF": walk(0.00020, 0.013),
        "XLU": walk(0.00020, 0.009),
        "SMH": walk(0.00045, 0.018),
        "VGT": walk(0.00035, 0.012),
        "IGV": walk(0.00032, 0.013),
        "MU": walk(0.0005, 0.025, 20.0),
        "000660.KS": walk(0.0004, 0.022, 30000.0),
        "005930.KS": walk(0.00035, 0.018, 40000.0),
        "KRW=X": pd.Series(1100.0 + np.linspace(0.0, 100.0, n), index=idx),
    }
    # Late-listed ETF: XLRE lists 2002-06-03
    late_idx = idx[idx >= pd.Timestamp("2002-06-03")]
    closes["XLRE"] = walk(0.0002, 0.011, 30.0, s_idx=late_idx)
    return closes


def test_mem_never_in_u1_or_u2() -> None:
    etf_cfg = load_run_config()["beat_qqq_test"]
    closes = _synthetic_etf_closes()
    mem = pd.Series(
        np.linspace(1.0, 2.5, len(closes["QQQ"])), index=closes["QQQ"].index, name="MEM"
    )
    # Even if MEM is also placed in closes, it must NEVER enter u1, u2, kf49 or kf10
    closes_with_mem = {**closes, "MEM": mem}
    for umap in ("u1", "u2"):
        bed = bd.build_etf_bed(closes_with_mem, etf_cfg, mem=mem, universe_map=umap)
        assert "MEM" in bed.panel.assets
        mem_idx = bed.panel.assets.index("MEM")
        for u_key in ("u1", "u2", "kf49", "kf10"):
            assert mem_idx not in bed.universes[u_key], f"MEM leaked into {u_key} (map={umap})"
        if umap == "u1":
            np.testing.assert_array_equal(bed.universes["kf49"], bed.universes["u1"])
            np.testing.assert_array_equal(bed.universes["kf10"], bed.universes["u1"])
        else:
            np.testing.assert_array_equal(bed.universes["kf49"], bed.universes["u2"])
            np.testing.assert_array_equal(bed.universes["kf10"], bed.universes["u1"])


def test_etf_eligible_after_12_months_listing() -> None:
    etf_cfg = load_run_config()["beat_qqq_test"]
    closes = _synthetic_etf_closes(start="2000-01-03", end="2010-12-31")
    bed = bd.build_etf_bed(closes, etf_cfg, universe_map="u1")
    p = bed.panel
    xlre = p.assets.index("XLRE")
    xlk = p.assets.index("XLK")
    min_firms = int(etf_cfg["min_firms"])
    me = p.month_ends

    # XLRE starts 2002-06-03: 11 months later (2003-05-30) NOT eligible; 12 months (2003-06-30) YES
    t_11m = int(np.flatnonzero(me == pd.Timestamp("2003-05-30"))[0])
    t_12m = int(np.flatnonzero(me == pd.Timestamp("2003-06-30"))[0])
    assert not bool(p.eligible(t_11m, 0, min_firms)[xlre])
    assert not bool(p.eligible(t_11m, 12, min_firms)[xlre])
    assert bool(p.eligible(t_12m, 0, min_firms)[xlre])
    assert bool(p.eligible(t_12m, 12, min_firms)[xlre])

    # XLK starts 2000-01-03: not eligible at month 11 (2000-12-29), eligible at month 12 (2001-01-31)
    t_xlk_11 = int(np.flatnonzero(me == pd.Timestamp("2000-12-29"))[0])
    t_xlk_12 = int(np.flatnonzero(me == pd.Timestamp("2001-01-31"))[0])
    assert not bool(p.eligible(t_xlk_11, 0, min_firms)[xlk])
    assert bool(p.eligible(t_xlk_12, 0, min_firms)[xlk])
    # All ETF costs on 1999+ fills are 15 bp
    assert np.allclose(bed.costs[bed.starts], 0.0015)


def test_drag_and_swap_spread_reduce_mem_daily_return_exactly() -> None:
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
    year = pd.Timedelta(days=365)
    cal = (days_2021 - year).append(days_2021)
    r = pd.Series(0.001, index=cal, name="MEM")
    r.iloc[5] = np.nan

    out = bd.apply_mem_drag(r, drag_annual=-0.03, swap_spread=0.007)
    assert np.isnan(out.iloc[5])
    # In the 2021 year every trailing 365-day window has exactly 252 rows
    np.testing.assert_allclose(
        out.loc[days_2021].to_numpy(), 0.001 + (-0.03 - 0.007) / 252.0, rtol=1e-13, atol=1e-15
    )

    out_swap = bd.apply_mem_drag(r, drag_annual=0.0, swap_spread=0.007)
    np.testing.assert_allclose(
        out_swap.loc[days_2021].to_numpy(), 0.001 - 0.007 / 252.0, rtol=1e-13, atol=1e-15
    )

    with pytest.raises(ValueError, match="drag_annual"):
        bd.apply_mem_drag(r, drag_annual=0.03)
    with pytest.raises(ValueError, match="swap_spread"):
        bd.apply_mem_drag(r, drag_annual=-0.03, swap_spread=-0.001)

    # Also verify build_mem_variants builds both equal and kr_45_45_10 with exact weighting
    full_cfg = load_run_config()
    lev_cfg = {
        **full_cfg["leverage_test"],
        "basket": {**full_cfg["leverage_test"]["basket"], "start": "2004-01-02"},
    }
    idx = pd.bdate_range("2004-01-02", "2006-12-29")
    # Constant daily returns in USD: MU +0.001, 000660.KS +0.002, 005930.KS +0.003, flat FX
    mu = pd.Series(10.0 * (1.001 ** np.arange(len(idx))), index=idx)
    sk = pd.Series(10000.0 * (1.002 ** np.arange(len(idx))), index=idx)
    ss = pd.Series(20000.0 * (1.003 ** np.arange(len(idx))), index=idx)
    fx = pd.Series(1000.0, index=idx)
    variants = bd.build_mem_variants(
        {"MU": mu, "000660.KS": sk, "005930.KS": ss, "KRW=X": fx},
        lev_cfg,
        full_cfg["beat_qqq_test"],
    )
    assert set(variants.keys()) == {"equal", "kr_45_45_10"}
    # kr_45_45_10 puts 90% in higher-drift KR stocks -> strictly above equal-weight
    assert float(variants["kr_45_45_10"].iloc[-1]) > float(variants["equal"].iloc[-1])
    # Check exact daily return difference: (0.45*0.003 + 0.45*0.002 + 0.10*0.001) - mean(0.001,0.002,0.003)
    exp_diff = (0.45 * 0.003 + 0.45 * 0.002 + 0.10 * 0.001) - (0.001 + 0.002 + 0.003) / 3.0
    got_diff = float(
        variants["kr_45_45_10"].pct_change().iloc[10] - variants["equal"].pct_change().iloc[10]
    )
    assert got_diff == pytest.approx(exp_diff, abs=1e-12)


def test_u2_tracking_table_reports_corr_te_and_return_gap() -> None:
    etf_cfg = load_run_config()["beat_qqq_test"]
    kf = _long_kf("2005-01-03", "2008-12-31", seed=23)
    # Build real monthly returns in kf.ind49_m from kf.ind49_d
    ind49_m = bd.compound_monthly(kf.ind49_d)
    kf = kfrench.KFData(**{**kf.__dict__, "ind49_m": ind49_m})
    # SMH tracks Chips exactly + 0.001/mo extra; IGV tracks Softw with small noise
    chips_lv = (1.0 + kf.ind49_d["Chips"] + 0.00005).cumprod() * 100.0
    softw_lv = (1.0 + kf.ind49_d["Softw"]).cumprod() * 100.0
    tbl = bd.u2_tracking_table(kf, {"SMH": chips_lv, "IGV": softw_lv}, etf_cfg)
    by_ind = tbl.set_index("kf49_industry")
    assert "Chips" in by_ind.index and "Softw" in by_ind.index
    assert by_ind.loc["Chips", "etf"] == "SMH"
    assert by_ind.loc["Chips", "monthly_corr"] == pytest.approx(1.0, abs=1e-4)
    assert by_ind.loc["Chips", "ann_return_gap"] > 0.0
    assert by_ind.loc["Softw", "tracking_error_ann"] == pytest.approx(0.0, abs=1e-4)
    assert int(by_ind.loc["Chips", "n_months"]) >= 40
