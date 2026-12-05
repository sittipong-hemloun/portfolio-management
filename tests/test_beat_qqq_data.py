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
