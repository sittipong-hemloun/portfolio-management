"""Rules (`src/beat_qqq_rules.py`), parts 1 and 2 and the registry: hand-made or synthetic
panels only, never a real Ken French bed (the confirmation sample stays sealed)."""

from __future__ import annotations

import collections
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import beat_qqq_data as bd  # noqa: E402
import beat_qqq_rules as br  # noqa: E402
import beat_qqq_sim as sim  # noqa: E402
from beat_qqq_data import Bed, SignalPanel  # noqa: E402
from etf_universe import load_run_config  # noqa: E402

CFG = load_run_config()["beat_qqq_test"]
H = max(int(h) for h in CFG["horizons"])  # 84
MIN_FIRMS = int(CFG["min_firms"])


# ---- hand-made beds -----------------------------------------------------------------


def _assets(n49: int, n10: int = 0) -> tuple[str, ...]:
    return (
        tuple(f"kf49:I{i}" for i in range(n49))
        + tuple(f"kf10:J{i}" for i in range(n10))
        + ("B", "M", "RF")
    )


def _bed_from_panel(panel: SignalPanel) -> Bed:
    names = panel.assets
    n_rows = len(panel.month_ends)
    return Bed(
        panel=panel,
        universes={
            "kf49": np.array([j for j, n in enumerate(names) if n.startswith("kf49:")], dtype=int),
            "kf10": np.array([j for j, n in enumerate(names) if n.startswith("kf10:")], dtype=int),
            "u1": np.array([], dtype=int),
            "u2": np.array([], dtype=int),
        },
        col={n: names.index(n) for n in ("B", "M", "RF")},
        benchmarks=("B",),
        costs=np.zeros(n_rows),
        starts=np.array([0]),
        last_outcome=n_rows - 3,
    )


def _hand_bed(
    me_level: np.ndarray,
    assets: tuple[str, ...],
    *,
    firms: np.ndarray | None = None,
    rv_month: np.ndarray | None = None,
    size: np.ndarray | None = None,
    hi365: np.ndarray | None = None,
) -> Bed:
    """A bed whose panel is given by its month-end levels (trailing returns are exact);
    industries get `MIN_FIRMS` + 5 firms unless `firms` says otherwise; the 52-week high is
    the level itself (no drawdown) unless `hi365` says otherwise."""
    lv = np.asarray(me_level, dtype=float)
    n_rows, n_assets = lv.shape
    if firms is None:
        firms = np.where([a.startswith("kf") for a in assets], MIN_FIRMS + 5.0, np.inf)
        firms = np.broadcast_to(firms, (n_rows, n_assets)).copy()
    panel = SignalPanel(
        assets=assets,
        month_ends=pd.date_range("1990-01-31", periods=n_rows, freq="ME"),
        fill_level=lv,
        month_ret=np.zeros((n_rows, n_assets)),
        me_level=lv,
        hi365=lv if hi365 is None else hi365,
        rv_month=np.full((n_rows, n_assets), 1e-4) if rv_month is None else rv_month,
        vol182=np.full((n_rows, n_assets), 0.2),
        firms=firms,
        alive=np.isfinite(lv),
        size=size,
    )
    return _bed_from_panel(panel)


def _growth(rets: np.ndarray) -> np.ndarray:
    """Month-end levels from monthly returns (row 0 = 1)."""
    r = np.asarray(rets, dtype=float)
    return np.vstack([np.ones((1, r.shape[1])), np.cumprod(1.0 + r, axis=0)])


def _unit(t: int, rule: sim.Rule, bed: Bed) -> sim.Decision:
    """A path-independent rule's decision for one unit cohort (cash 1) at row t."""
    held = np.zeros((1, len(bed.panel.assets)))
    memo = {sim.CASH_KEY: np.array([1.0])}
    return rule.decide(t, bed, held, np.array([0]), np.array([t]), memo)


def _target(t: int, rule: sim.Rule, bed: Bed) -> np.ndarray:
    dec = _unit(t, rule, bed)
    assert dec.target is not None and dec.buy_only is None and dec.contrib is None
    return dec.target[0]


# ---- synthetic daily beds -----------------------------------------------------------


def _daily_frame(
    assets: tuple[str, ...], years: float, seed: int, start: str = "1990-01-01"
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=int(years * 261))
    vols = np.linspace(0.006, 0.02, len(assets))
    d = pd.DataFrame(
        rng.normal(0.0003, 1.0, (len(days), len(assets))) * vols, index=days, columns=list(assets)
    )
    d["RF"] = 0.0001
    return d


def _monthly(assets: tuple[str, ...], days: pd.DatetimeIndex, value: float) -> pd.DataFrame:
    months = pd.date_range(days[0], days[-1] + pd.offsets.MonthEnd(0), freq="ME")
    cols = [a for a in assets if a.startswith("kf")]
    return pd.DataFrame(value, index=months, columns=cols)


def _daily_bed(
    daily: pd.DataFrame, firms: pd.DataFrame | None = None, size: pd.DataFrame | None = None
) -> Bed:
    days = pd.DatetimeIndex(daily.index)
    assets = tuple(str(c) for c in daily.columns)
    firms = _monthly(assets, days, MIN_FIRMS + 10.0) if firms is None else firms
    if size is None:
        size = _monthly(assets, days, 1.0) * np.arange(1.0, len(firms.columns) + 1.0)
    panel = bd.build_signal_panel(daily, firms, pd.DatetimeIndex(bd.fill_dates(days).index), size)
    bed = _bed_from_panel(panel)
    return Bed(**{**bed.__dict__, "costs": np.full(len(panel.month_ends), 0.001)})


# ---- helpers ------------------------------------------------------------------------


def test_top_frac_rounds_and_floors_at_one() -> None:
    s = np.arange(49.0)
    everyone = np.ones(49, dtype=bool)
    for frac, n in ((1 / 3, 16), (0.15, 7), (0.30, 15), (0.20, 10), (0.25, 12)):
        pick = br.top_frac(s, everyone, frac)
        assert pick.sum() == n
        assert pick[49 - n :].all()  # the highest scores
    two = np.zeros(49, dtype=bool)
    two[[3, 40]] = True
    assert np.flatnonzero(br.top_frac(s, two, 0.15)).tolist() == [40]  # round(0.3) -> floor 1
    # an exact half rounds up (Python's round would give 2 and 10)
    assert br.frac_count(0.25, 10) == 3 and br.frac_count(0.3, 35) == 11
    assert br.frac_count(0.7, 45) == 32  # 0.7 * 45 is 31.4999... in floating point
    assert br.frac_count(0.3, 0) == 0
    # NaN scores are not selectable and do not count; ties go to the lower column
    nan = s.copy()
    nan[45:] = np.nan
    assert br.top_frac(nan, everyone, 0.2).sum() == 9  # round(0.2 * 45)
    tie = np.array([1.0, 5.0, 5.0, 5.0, 0.0])
    assert np.flatnonzero(br.top_n(tie, np.ones(5, dtype=bool), 2)).tolist() == [1, 2]
    assert br.top_n(tie, np.ones(5, dtype=bool), 9).sum() == 5
    assert not br.top_frac(s, np.zeros(49, dtype=bool), 0.3).any()


# ---- A00, A02 -----------------------------------------------------------------------


def test_a00_holds_the_benchmark_only() -> None:
    bed = _hand_bed(np.ones((3, 5)), _assets(2))
    w = _target(1, br.NULL_RULE, bed)
    assert w[bed.col["B"]] == 1.0 and w.sum() == 1.0
    assert br.NULL_RULE.name == "A00" and not br.NULL_RULE.path_dependent


def test_a02_uses_months_t11_to_t1_and_top_tercile() -> None:
    assets = _assets(6)
    t = 13
    rets = np.zeros((t, len(assets)))
    rets[1:12, 0] = 0.03  # months t-11..t-1 (rows 2..12): the two best 12-2 movers
    rets[1:12, 1] = 0.02
    rets[1:12, 2:5] = 0.01
    rets[12, 5] = 1.00  # industry 5 jumps only in month t
    bed = _hand_bed(_growth(rets), assets)
    rule = br.Momentum("A02")
    assert rule.lookback == 12
    np.testing.assert_allclose(rule.score(t, bed)[:6], bed.panel.trailing(t, 12, 1)[:6])
    w = _target(t, rule, bed)
    np.testing.assert_allclose(w[:6], [0.5, 0.5, 0, 0, 0, 0])  # round(6 / 3) = 2 names
    # the same jump one month earlier (inside t-11..t-1) is picked
    early = rets.copy()
    early[12, 5], early[11, 5] = 0.0, 1.0
    assert _target(t, rule, _hand_bed(_growth(early), assets))[5] == pytest.approx(0.5)
    # too few firms at t: not selectable, the next best takes its place
    firms = np.full((t + 1, len(assets)), np.inf)
    firms[:, :6] = MIN_FIRMS + 5
    firms[t, 0] = MIN_FIRMS - 1
    w = _target(t, rule, _hand_bed(_growth(rets), assets, firms=firms))
    assert w[0] == 0 and w[1] == pytest.approx(0.5)
    # under 12 months of history nothing is selectable: all in T-bills
    assert _target(11, rule, bed)[bed.col["RF"]] == 1.0


def test_a02_v1_sells_leavers_and_tops_up_members_without_trimming() -> None:
    assets = _assets(6)
    t = 13
    rets = np.zeros((t, len(assets)))
    rets[1:12, 0], rets[1:12, 1] = 0.03, 0.02  # members: industries 0 and 1
    bed = _hand_bed(_growth(rets), assets)
    rule = br.Momentum("A02_v1", topup_only=True)
    assert rule.path_dependent
    held = np.zeros((2, len(assets)))
    held[0, [0, 1, 4]] = [0.70, 0.10, 0.20]  # 4 has left the tercile
    held[1, [0, 1]] = [0.20, 0.30]
    cash = np.array([0.1, 0.0])
    age = np.array([5, 70])
    dec = rule.decide(t, bed, held, age, t - age, {sim.CASH_KEY: cash})
    assert dec.target is not None and dec.buy_only is None
    book, sold = sim._apply(dec, held, cash, 0.0, "A02_v1")
    # cohort 0: 0.20 from the leaver + 0.10 cash all go to the underweight member 1; the
    # overweight member 0 keeps its 0.70 (never trimmed, never topped up)
    np.testing.assert_allclose(book[0, :6], [0.70, 0.40, 0, 0, 0, 0])
    assert sold[0] == pytest.approx(0.20)
    # cohort 1: nothing to place, nothing leaves: no trade
    np.testing.assert_allclose(book[1], held[1])
    # proceeds and cash split by dollar deficit when both members are under target
    held2 = np.zeros((1, len(assets)))
    held2[0, [0, 1, 3]] = [0.10, 0.30, 0.60]
    dec2 = rule.decide(t, bed, held2, np.array([3]), np.array([t - 3]), {sim.CASH_KEY: np.zeros(1)})
    book2, _ = sim._apply(dec2, held2, np.array([0.0]), 0.0, "A02_v1")
    # deficits 0.40 and 0.20 share the 0.60 sold: 0.40 and 0.20 -> both reach 0.50
    np.testing.assert_allclose(book2[0, :6], [0.5, 0.5, 0, 0, 0, 0])


# ---- A03, A05, A06, A07 -------------------------------------------------------------


def test_a03_faber_score_is_mean_of_1_3_6_9_12() -> None:
    assets = _assets(0, 10)
    rng = np.random.default_rng(3)
    lv = _growth(rng.normal(0.01, 0.05, (14, len(assets))))
    bed = _hand_bed(lv, assets)
    t = 14
    rule = br.Faber("A03")
    assert rule.universe == "kf10" and rule.lookback == 12
    want = np.mean([lv[t] / lv[t - h] - 1 for h in (1, 3, 6, 9, 12)], axis=0)
    np.testing.assert_allclose(rule.score(t, bed)[:10], want[:10])
    order = np.argsort(-want[:10])
    for name, frac, n in (("A03", 0.3, 3), ("A03_v1", 0.1, 1), ("A03_v2", 0.2, 2)):
        w = _target(t, br.Faber(name, frac=frac), bed)
        assert set(np.flatnonzero(w)) == set(order[:n].tolist())
        np.testing.assert_allclose(w[order[:n]], 1.0 / n)
    # a share of the eligible count (spec section 1): 9 eligible -> round(2.7) = 3 names
    firms = np.full((15, len(assets)), np.inf)
    firms[:, :10] = MIN_FIRMS + 5
    firms[t, order[0]] = 1
    w = _target(t, rule, _hand_bed(lv, assets, firms=firms))
    assert np.count_nonzero(w) == 3 and w[order[0]] == 0


def _bench_levels(n_rows: int, b12: float, m12: float, rf12: float) -> np.ndarray:
    """Levels of ("B", "M", "RF") with the given returns over the last 12 months."""
    lv = np.ones((n_rows, 3))
    for j, r in enumerate((b12, m12, rf12)):
        lv[-1, j] = 1.0 + r
    return lv


def test_a05_goes_to_rf_when_b_12m_below_tbill() -> None:
    assets = ("B", "M", "RF")
    rule = br.DualMomentum("A05")
    assert rule.lookback == 12
    t = 12

    def pick(b12: float, m12: float, rf12: float) -> str:
        w = _target(t, rule, _hand_bed(_bench_levels(t + 1, b12, m12, rf12), assets))
        assert w.max() == 1.0
        return assets[int(np.argmax(w))]

    assert pick(0.02, 0.30, 0.04) == "RF"  # B under T-bills: T-bills, whatever M did
    assert pick(0.10, 0.08, 0.04) == "B"
    assert pick(0.10, 0.15, 0.04) == "M"
    assert pick(0.10, 0.10, 0.04) == "B"  # a tie stays in the benchmark
    assert pick(0.04, 0.10, 0.04) == "RF"  # B must beat T-bills strictly
    with pytest.raises(ValueError, match="A05"):
        _target(11, rule, _hand_bed(_bench_levels(13, 0.1, 0.1, 0.0), assets))


def test_a06_rf_below_sma10() -> None:
    assets = ("B", "M", "RF")
    rule = br.TrendOnBenchmark("A06")
    assert rule.lookback == 9
    t = 12
    lv = np.ones((t + 1, 3))
    lv[:, 0] = np.linspace(1.0, 2.0, t + 1)  # rising: above its 10-month mean
    assert _target(t, rule, _hand_bed(lv, assets))[0] == 1.0
    lv[t, 0] = lv[t - 9 : t, 0].mean() - 0.05  # one bad month puts it below
    assert _target(t, rule, _hand_bed(lv, assets))[2] == 1.0
    flat = np.ones((t + 1, 3))  # level equals its SMA: stays in B
    assert _target(t, rule, _hand_bed(flat, assets))[0] == 1.0
    v1 = br.TrendOnBenchmark("A06_v1", mode="excess")
    assert v1.lookback == 12
    assert _target(t, v1, _hand_bed(_bench_levels(t + 1, 0.05, 0.0, 0.04), assets))[0] == 1.0
    assert _target(t, v1, _hand_bed(_bench_levels(t + 1, 0.03, 0.0, 0.04), assets))[2] == 1.0
    assert _target(t, v1, _hand_bed(_bench_levels(t + 1, 0.04, 0.0, 0.04), assets))[2] == 1.0


def test_a07_position_is_base_times_positive_signals_over_3() -> None:
    assets = _assets(4, 3)
    t = 12
    lv = np.ones((t + 1, len(assets)))
    rf = assets.index("RF")
    lv[t - 12 :, rf] = np.linspace(1.0, 1.012, 13)  # T-bills earn 1.2% a year

    def path(r12: float, r3: float, r1: float) -> np.ndarray:
        """Levels with the given 12-, 3- and 1-month returns at row t."""
        p = np.ones(t + 1)
        p[t] = 1.0 + r12
        p[t - 3] = p[t] / (1.0 + r3)
        p[t - 1] = p[t] / (1.0 + r1)
        p[t - 2] = p[t - 1]
        p[t - 11 : t - 3] = np.linspace(1.0, p[t - 3], 8)
        return p

    lv[:, 0] = path(0.20, 0.05, 0.02)  # 3 of 3 above T-bills
    lv[:, 1] = path(0.20, 0.05, -0.01)  # 2 of 3
    lv[:, 2] = path(0.20, -0.02, -0.01)  # 1 of 3
    lv[:, 3] = path(-0.10, -0.02, -0.01)  # 0 of 3
    bed = _hand_bed(lv, assets)
    rule = br.IndustryTSMOM("A07")
    assert rule.lookback == 12
    w = _target(t, rule, bed)
    np.testing.assert_allclose(w[:4], np.array([3, 2, 1, 0]) / 3 / 4)
    assert w[rf] == pytest.approx(0.5) and w[4:7].sum() == 0
    np.testing.assert_allclose(rule.signal(t, bed)[:4], [1, 2 / 3, 1 / 3, 0])
    v1 = br.IndustryTSMOM("A07_v1", universe="kf10")
    w1 = _target(t, v1, bed)  # flat KF10 levels: no signal above T-bills, all in RF
    assert w1[rf] == 1.0


# ---- A09, A10, A11 ------------------------------------------------------------------


def _a09_bed(n_rows: int, seed: int = 9) -> Bed:
    rng = np.random.default_rng(seed)
    assets = ("B", "M", "RF")
    rv = np.ones((n_rows, 3)) * 1e-4
    rv[:, 0] = rng.uniform(0.5e-4, 4e-4, n_rows)
    rets = np.zeros((n_rows - 1, 3))
    rets[:, 0] = rng.normal(0.01, 1.0, n_rows - 1) * np.sqrt(rv[:-1, 0] * 21)
    return _hand_bed(_growth(rets), assets, rv_month=rv)


def _a09_weight(bed: Bed, t: int) -> float:
    lv, rv = bed.panel.me_level[:, 0], bed.panel.rv_month[:, 0]
    f = lv[1 : t + 1] / lv[:t] - 1  # f_s, s = 1..t
    lag = rv[:t]  # RV_{s-1}
    c = np.sqrt(np.var(f, ddof=1) / np.var(f / lag, ddof=1))
    return min(c / rv[t], 1.0)


def test_a09_weight_capped_at_one_and_c_uses_only_past() -> None:
    bed = _a09_bed(200)
    rule = br.VolManaged("A09")
    assert rule.min_months == 120
    t = 150
    w = _target(t, rule, bed)
    want = _a09_weight(bed, t)
    assert 0 < want < 1
    assert w[0] == pytest.approx(want) and w[2] == pytest.approx(1 - want)
    # changing rows after t (later returns and later RV) leaves w_t unchanged
    p = bed.panel
    lv, rv = p.me_level.copy(), p.rv_month.copy()
    lv[t + 1 :, 0] *= 3.0
    rv[t + 1 :, 0] = 1e-2
    later = _hand_bed(lv, p.assets, rv_month=rv)
    assert _target(t, rule, later)[0] == w[0]
    # a calm month t: c_t / RV_t above 1 is capped at 1
    rv2 = p.rv_month.copy()
    rv2[t, 0] = 1e-9
    assert _target(t, rule, _hand_bed(p.me_level, p.assets, rv_month=rv2))[0] == 1.0
    # fewer than min_months (f, RV) pairs: hold B fully; ruling R14's confirm variant (60)
    assert _target(100, rule, bed)[0] == 1.0
    short = br.VolManaged("A09", min_months=60)
    assert _target(100, short, bed)[0] == pytest.approx(_a09_weight(bed, 100))


def _realized_sigma(bed: Bed, daily: pd.DataFrame, t: int) -> tuple[float, list[frozenset]]:
    """Ruling R16, by dates: each day d in (month-end t - 182 days, month-end t] earns the
    equal-weight return of the A02 picks of the last month-end before d; the SD of those
    returns, annualized by the trading days of the 365 calendar days to month-end t. Also
    the pick sets used, oldest first."""
    a02, me = br.Momentum("A02"), bed.panel.month_ends
    end = me[t]
    days = daily.index[(daily.index > end - pd.Timedelta(days=182)) & (daily.index <= end)]
    rets, used = [], []
    for d in days:
        m = int(np.flatnonzero(me < d)[-1])
        cols = np.flatnonzero(a02.selected(m, bed))
        rets.append(float(daily.loc[d].iloc[cols].mean()))
        if not used or used[-1] != frozenset(cols.tolist()):
            used.append(frozenset(cols.tolist()))
    n_year = ((daily.index > end - pd.Timedelta(days=365)) & (daily.index <= end)).sum()
    return float(np.std(rets, ddof=1) * np.sqrt(n_year)), used


def test_a10_scale_min_12pct_over_vol182_capped_one_rest_in_b() -> None:
    assets = _assets(6)
    daily = _daily_frame(assets, 3, seed=10)
    daily.iloc[:, :6] *= 2.5  # an industry sleeve near 25-50% a year
    bed = _daily_bed(daily)
    t = 30
    rule = br.VolScaledMomentum("A10")
    a02 = br.Momentum("A02")
    assert rule.lookback == 12 and not rule.path_dependent
    pick = a02.selected(t, bed)
    np.testing.assert_array_equal(rule.selected(t, bed), pick)
    np.testing.assert_allclose(rule.score(t, bed), a02.score(t, bed))
    sigma, _ = _realized_sigma(bed, daily, t)
    assert rule.sleeve_vol(t, bed) == pytest.approx(sigma, rel=1e-12)
    assert sigma > 0.12
    s = 0.12 / sigma
    w = _target(t, rule, bed)  # the scale applies to the picks of month-end t
    np.testing.assert_allclose(w[pick], s / pick.sum())
    assert w[bed.col["B"]] == pytest.approx(1 - s) and w[bed.col["RF"]] == 0
    # a calm sleeve: s = 1, nothing in B
    calm = daily.copy()
    calm.iloc[:, :6] *= 0.05
    w_calm = _target(t, rule, _daily_bed(calm))
    assert w_calm[bed.col["B"]] == 0 and w_calm[:6].sum() == pytest.approx(1.0)


def test_a10_sigma_follows_the_sleeves_realized_picks() -> None:
    """Ruling R16: inside the 182-day window the sleeve holds the old picks until the month
    they are replaced and the new ones after; data after month-end t leaves sigma_t alone."""
    assets = _assets(6)
    days = pd.bdate_range("1990-01-01", periods=3 * 261)
    noise = np.random.default_rng(16).normal(0.0, 0.01, (len(days), 2))
    swing = np.where(np.arange(len(days)) % 2 == 0, 1.0, -1.0)[:, None]  # +a, -a, ...
    daily = pd.DataFrame(0.0, index=days, columns=list(assets))
    switch = 520  # day 0..519: industries 0, 1 lead; then 2, 3 take over
    daily.iloc[:switch, [0, 1]] = 0.004
    daily.iloc[switch:, [0, 1]] = -0.004
    daily.iloc[switch:, [2, 3]] = 0.008
    daily.iloc[:, :2] += swing * 0.03  # the old leaders are stormy
    daily.iloc[:, 2:6] += swing * 0.004  # the new ones calm
    daily[["B", "M"]] = noise
    daily["RF"] = 0.0001
    bed = _daily_bed(daily)
    a02, rule = br.Momentum("A02"), br.VolScaledMomentum("A10")
    first_new = next(m for m in range(13, 36) if a02.selected(m, bed)[2:4].all())
    assert a02.selected(first_new - 1, bed)[:2].all()
    t = first_new + 3  # the change sits inside the 182 days to month-end t
    sigma, used = _realized_sigma(bed, daily, t)
    assert used == [frozenset({0, 1}), frozenset({2, 3})]
    assert rule.sleeve_vol(t, bed) == pytest.approx(sigma, rel=1e-12)
    # neither the old picks nor the current ones alone over the whole window
    me = bed.panel.month_ends[t]
    span = (daily.index > me - pd.Timedelta(days=182)) & (daily.index <= me)
    n_year = ((daily.index > me - pd.Timedelta(days=365)) & (daily.index <= me)).sum()
    for cols in ([0, 1], [2, 3]):
        one = daily.iloc[:, cols].mean(axis=1)[span].std(ddof=1) * np.sqrt(n_year)
        assert abs(one - sigma) > 0.01
    # later data does not move sigma_t
    shocked = daily.copy()
    shocked.loc[shocked.index > me] *= 5.0
    assert br.VolScaledMomentum("A10").sleeve_vol(t, _daily_bed(shocked)) == rule.sleeve_vol(t, bed)


def test_a11_lowest_quintile_by_60m_sd() -> None:
    assets = _assets(10)
    rng = np.random.default_rng(11)
    n = 70
    sd = np.r_[np.linspace(0.02, 0.11, 10), 0.03, 0.03, 0.0]
    rets = rng.normal(0.005, 1.0, (n, len(assets))) * sd
    lv = _growth(rets)
    t = n
    lv[: t - 30, 3] = np.nan  # 30 complete months: selectable, SD over those 30
    lv[: t - 19, 4] = np.nan  # 20 months: under the 24-month minimum
    lv[t - 40, 5] = np.nan  # a gap 40 months back: SD over the 39 months after it
    size = np.full(lv.shape, np.nan)
    size[:, :10] = np.arange(1.0, 11.0)
    bed = _hand_bed(lv, assets, size=size)
    rule = br.LowVol("A11")
    assert rule.lookback == 24 and rule.frac == 0.2
    score = rule.score(t, bed)
    r = lv[1:] / lv[:-1] - 1
    np.testing.assert_allclose(score[0], -np.std(r[t - 60 : t, 0], ddof=1))
    np.testing.assert_allclose(score[3], -np.std(r[t - 30 : t, 3], ddof=1))
    np.testing.assert_allclose(score[5], -np.std(r[t - 39 : t, 5], ddof=1))
    assert np.isnan(score[4])
    w = _target(t, rule, bed)
    # 9 selectable -> round(1.8) = 2 names: the two calmest
    calm = np.argsort(-np.where(np.isfinite(score[:10]), score[:10], -np.inf))[:2]
    assert set(np.flatnonzero(w)) == set(calm.tolist())
    np.testing.assert_allclose(w[calm], 0.5)
    # v1: cap weights from size (ruling R13)
    w1 = _target(t, br.LowVol("A11_v1", cap_weight=True), bed)
    np.testing.assert_allclose(w1[calm], size[t, calm] / size[t, calm].sum())


# ---- A12, A14 -----------------------------------------------------------------------


def _ew_bed(n49: int, n10: int = 0, n_rows: int = 3) -> Bed:
    return _hand_bed(np.ones((n_rows, len(_assets(n49, n10)))), _assets(n49, n10))


def test_a12_cashflow_buys_underweights_by_dollar_shortfall() -> None:
    """A12 trades to 1/N every month; A12_v1's cash between checks goes to the assets under
    target in proportion to their dollar deficit (ruling R15): the most underweight gets the
    most, the overweight nothing."""
    bed = _ew_bed(4)
    t = 1
    base = br.EqualWeight("A12")
    w = _target(t, base, bed)
    np.testing.assert_allclose(w[:4], 0.25)
    v1 = br.EqualWeight("A12_v1", upkeep="annual_band")
    assert v1.path_dependent and not base.path_dependent
    held = np.zeros((1, len(bed.panel.assets)))
    held[0, :4] = [0.40, 0.25, 0.20, 0.15]
    cash = np.array([0.20])
    dec = v1.decide(t, bed, held, np.array([5]), np.array([t - 5]), {sim.CASH_KEY: cash})
    assert dec.target is not None and dec.buy_only is not None and dec.buy_only.all()
    book, sold = sim._apply(dec, held, cash, 0.0, "A12_v1")
    add = book[0, :4] - held[0, :4]
    assert sold[0] == 0 and add[0] == 0  # overweight: no cash, no sale
    assert add[3] > add[2] > add[1] > 0  # deficits 0.15, 0.10, 0.05 (target 0.30 each)
    np.testing.assert_allclose(add[1:], np.array([0.05, 0.10, 0.15]) * 0.20 / 0.30)


def test_a12_v1_rebalances_only_at_annual_checks_beyond_5pp() -> None:
    bed = _ew_bed(4)
    t = 1
    v1 = br.EqualWeight("A12_v1", upkeep="annual_band")
    held = np.zeros((4, len(bed.panel.assets)))
    held[:, :4] = [0.40, 0.25, 0.20, 0.15]
    cash = np.zeros(4)
    age = np.array([12, 11, 24, 0])
    held[2, :4] = [0.27, 0.25, 0.25, 0.23]  # 2pp off at its check: no rebalance
    dec = v1.decide(t, bed, held, age, t - age, {sim.CASH_KEY: cash})
    assert dec.buy_only is not None
    assert dec.buy_only.tolist() == [False, True, True, True]
    # the check reads weights after the month's cash: cash that closes the gap avoids it
    held5 = np.zeros((1, len(bed.panel.assets)))
    held5[0, :4] = [0.30, 0.25, 0.25, 0.20]  # 5pp off before the cash
    cash5 = np.array([0.10])  # by deficit: 0.30 / 1.10 is then 2.3pp over 0.25
    dec5 = v1.decide(t, bed, held5, np.array([36]), np.array([t - 36]), {sim.CASH_KEY: cash5})
    assert dec5.buy_only is not None and dec5.buy_only.tolist() == [True]


def test_a14_four_methods_differ_only_in_maintenance() -> None:
    assets = _assets(2, 10)
    daily = _daily_frame(assets, 21, seed=14)
    daily.iloc[:, 2:12] += np.linspace(-0.0015, 0.0015, 10)  # KF10 drift apart
    bed = _daily_bed(daily)
    upkeep = {"a": "monthly", "b": "annual_band", "c": "cash_only", "d": "drift"}
    rules = {k: br.EqualWeight(f"A14_{k}", universe="kf10", upkeep=u) for k, u in upkeep.items()}
    assert [r.path_dependent for r in rules.values()] == [False, True, True, True]
    t = 100
    w = br.EqualWeight("x", universe="kf10").target(t, bed)
    np.testing.assert_allclose(w[2:12], 0.1)
    n_a = len(assets)
    held = np.zeros((1, n_a))
    held[0, 2:12] = np.linspace(0.02, 0.18, 10)
    age, memo = np.array([12]), {sim.CASH_KEY: np.array([0.0133])}
    decs = {k: r.decide(t, bed, held, age, t - age, memo) for k, r in rules.items()}
    for k in "abc":
        np.testing.assert_allclose(decs[k].target[0], w)  # type: ignore[index]
    assert decs["a"].buy_only is None
    assert decs["b"].buy_only.tolist() == [False]  # type: ignore[union-attr]  # 5pp at age 12
    assert decs["c"].buy_only.tolist() == [True]  # type: ignore[union-attr]
    assert decs["d"].target is None
    np.testing.assert_allclose(decs["d"].contrib[0], w)  # type: ignore[index]
    # the same cash flows through the engine: the same first purchase, different paths
    start = np.array([150])
    res = {k: sim.simulate(r, bed, starts=start) for k, r in rules.items()}
    for k in "bcd":
        np.testing.assert_allclose(res[k].wealth[:, 0], res["a"].wealth[:, 0])
        np.testing.assert_allclose(res[k].wealth[:, 1], res["a"].wealth[:, 1])
    finals = [float(res[k].wealth[0, H]) for k in "abcd"]
    assert len(set(np.round(finals, 12))) == 4
    assert res["c"].turnover[0] == 0 and res["d"].turnover[0] == 0
    assert res["a"].turnover[0] > res["b"].turnover[0] > 0


# ---- every part-1 rule --------------------------------------------------------------


def test_part1_configs_names_and_path_dependence() -> None:
    cfgs = br.part1_configs()
    assert list(cfgs) == [
        "A02", "A02_v1", "A03", "A03_v1", "A03_v2", "A05", "A06", "A06_v1", "A07", "A07_v1",
        "A09", "A10", "A11", "A11_v1", "A12", "A12_v1", "A14_a", "A14_b", "A14_c", "A14_d",
    ]  # fmt: skip
    assert all(r.name == k for k, r in cfgs.items())
    dependent = {k for k, r in cfgs.items() if r.path_dependent}
    assert dependent == {"A02_v1", "A12_v1", "A14_b", "A14_c", "A14_d"}  # ruling R15
    assert cfgs["A09"].min_months == 120  # type: ignore[attr-defined]
    assert cfgs["A02"].frac == pytest.approx(1 / 3)  # type: ignore[attr-defined]


def _wide_daily(years: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    assets = _assets(12, 10)
    daily = _daily_frame(assets, years, seed=seed)
    daily.iloc[:, :12] *= 3.0  # a KF49 sleeve above A10's 12% target
    size = _monthly(assets, pd.DatetimeIndex(daily.index), 1.0)
    size *= np.random.default_rng(seed).uniform(1, 9, len(size.columns))
    return daily, size


def test_rules_read_nothing_after_month_end_t() -> None:
    """Spec section 11: a signal at t does not change when data after t changes. Every
    later daily return (so every fill, fill-to-fill return and later signal row), firm count
    and size is replaced; each rule's decision at t stays the same."""
    daily, size = _wide_daily(13, seed=21)
    t = 140
    me = _daily_bed(daily, size=size).panel.month_ends[t]
    month_t = (daily.index > me - pd.offsets.MonthBegin(1)) & (daily.index <= me)
    daily.loc[month_t, "B"] *= 3.0  # a stormy month t: A09 holds B below its 1x cap
    bed = _daily_bed(daily, size=size)
    after = daily.index > me
    shocked = daily.copy()
    shocked.loc[after] = shocked.loc[after] * -3.0 + 0.002
    shocked.loc[after, "RF"] = 0.0004
    firms = _monthly(bed.panel.assets, pd.DatetimeIndex(daily.index), MIN_FIRMS + 10.0)
    later = pd.DatetimeIndex(firms.index).to_period("M") > bed.panel.month_ends.to_period("M")[t]
    firms.loc[later] = 1.0
    size2 = size.copy()
    size2.loc[later] = 1e6
    bed2 = _daily_bed(shocked, firms=firms, size=size2)
    assert not np.allclose(bed.panel.month_ret[t], bed2.panel.month_ret[t])
    # the scaled rules are inside their caps here, so their estimates move the weights
    b = bed.col["B"]
    assert 0 < br.VolManaged("A09").weight(t, bed) < 1
    assert 0 < br.VolScaledMomentum("A10").target(t, bed)[b] < 1
    n_a = len(bed.panel.assets)
    held = np.abs(np.random.default_rng(2).normal(0.1, 0.05, (3, n_a)))
    age = np.array([0, 5, 12])
    memo = {sim.CASH_KEY: np.array([0.2133, 0.0133, 0.0133])}
    for key, rule in {**br.part1_configs(), "A00": br.NULL_RULE}.items():
        d1 = rule.decide(t, bed, held.copy(), age, t - age, dict(memo))
        d2 = rule.decide(t, bed2, held.copy(), age, t - age, dict(memo))
        for field in ("target", "contrib", "buy_only"):
            a, b = getattr(d1, field), getattr(d2, field)
            assert (a is None) == (b is None), f"{key} {field}"
            if a is not None:
                np.testing.assert_array_equal(a, b, err_msg=f"{key} {field}")


# ---- part 2: the registry -------------------------------------------------------------

PART1_DEPENDENT = {"A02_v1", "A12_v1", "A14_b", "A14_c", "A14_d"}
PART2_DEPENDENT = {
    "A01", "A01_v1", "A01_v2", "A08", "A08_v1", "A13", "A13_v1", "A13_v2", "A13_v3",
    "A15", "A15_v1", "A15_v2", "A16_v1", "A17_i", "A17_ii", "A17_iii",
    "A18_on_A01", "A18_on_A03", "A18_on_A08", "A18_on_A17_ii",
}  # fmt: skip
WEIGHTS_17 = (0.35, 0.30, 0.20, 0.15)


def _lump_share() -> float:
    """The lump's share of the age-0 cash (spec section 4), from config."""
    lump, n = float(CFG["lump"]), int(CFG["months_contrib"])
    return lump / (lump + (1.0 - lump) / n)


def test_registry_has_exactly_43_configs_plus_null() -> None:
    cfgs = br.CONFIGS
    assert list(cfgs) == [
        "A01", "A01_v1", "A01_v2", "A02", "A02_v1", "A03", "A03_v1", "A03_v2", "A04", "A04_v1",
        "A05", "A06", "A06_v1", "A07", "A07_v1", "A08", "A08_v1", "A09", "A10", "A11", "A11_v1",
        "A12", "A12_v1", "A13", "A13_v1", "A13_v2", "A13_v3", "A14_a", "A14_b", "A14_c",
        "A14_d", "A15", "A15_v1", "A15_v2", "A16", "A16_v1", "A17_i", "A17_ii", "A17_iii",
        "A18_on_A01", "A18_on_A03", "A18_on_A08", "A18_on_A17_ii",
    ]  # fmt: skip
    assert len(cfgs) == 43
    assert all(r.name == k for k, r in cfgs.items())
    assert "A00" not in cfgs and all(r is not br.NULL_RULE for r in cfgs.values())
    # the configuration count per family of the spec table (section 6)
    per_family = collections.Counter(k[:3] for k in cfgs)
    assert per_family == {
        "A01": 3, "A02": 2, "A03": 3, "A04": 2, "A05": 1, "A06": 2, "A07": 2, "A08": 2, "A09": 1,
        "A10": 1, "A11": 2, "A12": 2, "A13": 4, "A14": 4, "A15": 3, "A16": 2, "A17": 3, "A18": 4,
    }  # fmt: skip
    assert set(br.part1_configs()) < set(cfgs)
    dependent = {k for k, r in cfgs.items() if r.path_dependent}
    assert dependent == PART1_DEPENDENT | PART2_DEPENDENT


def test_part2_configs_carry_the_specs_locked_values() -> None:
    c = br.CONFIGS
    a01, a01v1, a01v2 = c["A01"], c["A01_v1"], c["A01_v2"]
    assert isinstance(a01, br.ShortMomentum) and isinstance(a01v1, br.ShortMomentum)
    assert isinstance(a01v2, br.ShortMomentum)
    assert (a01.frac, a01.start, a01.skip, a01.hold) == (0.15, 6, 0, 6)
    assert (a01v1.frac, a01v1.start, a01v1.skip) == (0.15, 7, 1)
    assert (a01v2.frac, a01v2.start, a01v2.skip) == (0.30, 6, 0)
    a08, a08v1 = c["A08"], c["A08_v1"]
    assert isinstance(a08, br.HighProximity) and isinstance(a08v1, br.HighProximity)
    assert (a08.frac, a08v1.frac, a08.hold, a08.lookback) == (0.30, 0.15, 6, 12)
    a04, a04v1 = c["A04"], c["A04_v1"]
    assert isinstance(a04, br.FaberHedge) and isinstance(a04v1, br.FaberHedge)
    assert (a04.hedge, a04v1.hedge, a04.sma_months, a04.frac) == ("market", "sector", 10, 0.3)
    assert a04.universe == "kf10" and a04.market == "M"
    a13 = [c[k] for k in ("A13", "A13_v1", "A13_v2", "A13_v3")]
    assert all(isinstance(r, br.CoreSatellite) for r in a13)
    assert [r.core_weight for r in a13] == [0.80, 0.80, 0.70, 0.60]  # type: ignore[attr-defined]
    sats = [type(r.satellite) for r in a13]  # type: ignore[attr-defined]
    assert sats == [br.HighProximity, br.Momentum, br.HighProximity, br.HighProximity]
    assert all((r.band, r.check_every) == (0.05, 12) for r in a13)  # type: ignore[attr-defined]
    a15, a15v1, a15v2 = c["A15"], c["A15_v1"], c["A15_v2"]
    assert isinstance(a15, br.Reversal) and isinstance(a15v1, br.Reversal)
    assert isinstance(a15v2, br.Reversal)
    assert (a15.frac, a15.start, a15.skip, a15.lump_in) == (0.25, 60, 12, None)
    assert (a15v1.start, a15v1.skip, a15v1.lump_in) == (60, 12, "B")
    assert (a15v2.start, a15v2.skip, a15v2.lump_in) == (60, 0, None)
    a16, a16v1 = c["A16"], c["A16_v1"]
    assert isinstance(a16, br.ValueMomentum) and isinstance(a16v1, br.ValueMomentum)
    assert a16.momentum.frac == pytest.approx(1 / 3) and a16.value.frac == pytest.approx(1 / 3)
    assert (a16.value.start, a16.value.skip, a16.split_books) == (60, 12, False)
    assert (
        a16v1.split_books
        and a16v1.value.frac == 0.25
        and a16v1.momentum.frac == pytest.approx(1 / 3)
    )
    for key, mode, cap in (("A17_i", "band_5pp", None), ("A17_ii", "deep_dip", None),
                           ("A17_iii", "deep_dip", 0.15)):  # fmt: skip
        r = c[key]
        assert isinstance(r, br.RepoSleeves)
        assert (r.mode, r.cap, r.weights, r.months) == (mode, cap, WEIGHTS_17, 60)
        assert (r.band, r.dip_dd, r.fixed) == (0.05, -0.25, None)
        assert r.lump_share == pytest.approx(_lump_share())
    for key, inner in (("A18_on_A01", "A01"), ("A18_on_A03", "A03"), ("A18_on_A08", "A08"),
                       ("A18_on_A17_ii", "A17_ii")):  # fmt: skip
        r = c[key]
        assert isinstance(r, br.RunupExit)
        assert r.inner.name == inner and r.universe == r.inner.universe
        assert (r.raw_months, r.raw_min, r.excess_min, r.long_months, r.long_min) == (
            24,
            1.0,
            1.0,
            60,
            1.0,
        )
        assert (r.dest, r.market) == ("M", "M")


# ---- part 2: A01, A08 (six overlapping cohorts) ------------------------------------------


def test_a01_age_aware_target_is_mean_of_six_cohorts_from_t0() -> None:
    assets = _assets(20)
    n_a = len(assets)
    rng = np.random.default_rng(1)
    lv = _growth(rng.normal(0.01, 0.06, (20, n_a)))
    bed = _hand_bed(lv, assets)
    t = 18
    rule = br.CONFIGS["A01"]
    assert rule.path_dependent and rule.lookback == 6

    def ew_top(s: int) -> np.ndarray:
        """Brute force: equal weight on the 3 best 6-month returns at s (15% of 20)."""
        r = lv[s, :20] / lv[s - 6, :20] - 1
        w = np.zeros(n_a)
        w[np.argsort(-r)[:3]] = 1 / 3
        return w

    assert len({tuple(np.flatnonzero(ew_top(s))) for s in range(9, t + 1)}) > 3
    t0 = np.array([18, 16, 13, 11, 9])  # ages 0, 2, 5, 7, 9
    held = np.zeros((len(t0), n_a))
    dec = rule.decide(t, bed, held, t - t0, t0, {sim.CASH_KEY: np.full(len(t0), 0.1)})
    assert dec.target is not None and dec.buy_only is None and dec.contrib is None
    for c in range(len(t0)):
        want = sum(ew_top(max(t - k, int(t0[c]))) for k in range(6)) / 6
        np.testing.assert_allclose(dec.target[c], want, atol=1e-12)
    np.testing.assert_allclose(dec.target[0], ew_top(t))  # age 0: the lump at the start ranking
    assert not np.allclose(dec.target[0], dec.target[1])  # the age matters through age 5 ...
    np.testing.assert_allclose(dec.target[2], dec.target[3])  # ... and not after it
    # a name picked at a past month-end that is no longer alive at t: its weight to T-bills
    gone = next(j for j in np.flatnonzero(ew_top(t - 3)) if ew_top(t)[j] == 0)
    dead = lv.copy()
    dead[t, gone] = np.nan
    d2 = rule.decide(t, _hand_bed(dead, assets), held[3:4], np.array([7]), t0[3:4], {})
    assert d2.target is not None and d2.target[0, gone] == 0
    rf = assets.index("RF")
    assert d2.target[0, rf] == pytest.approx(dec.target[3, gone])


def test_a01_v1_skips_last_month() -> None:
    assets = _assets(10)
    t = 8
    rets = np.zeros((t, len(assets)))
    rets[:, 0] = 0.02  # steady: in both windows
    rets[t - 1, 5] = 0.5  # month t only
    rets[t - 7, 6] = 0.5  # month t-6 only
    bed = _hand_bed(_growth(rets), assets)
    a01, v1, v2 = br.CONFIGS["A01"], br.CONFIGS["A01_v1"], br.CONFIGS["A01_v2"]
    assert (a01.lookback, v1.lookback) == (6, 7)
    np.testing.assert_allclose(a01.score(t, bed), bed.panel.trailing(t, 6, 0))  # type: ignore[attr-defined]
    np.testing.assert_allclose(v1.score(t, bed), bed.panel.trailing(t, 7, 1))  # type: ignore[attr-defined]
    # age 0 (t0 = t): the target is the pick of month-end t; 15% of 10 -> 2 names
    assert set(np.flatnonzero(_age0(a01, bed, t)[:10])) == {0, 5}
    assert set(np.flatnonzero(_age0(v1, bed, t)[:10])) == {0, 6}
    assert set(np.flatnonzero(_age0(v2, bed, t)[:10])) == {0, 5, 1}  # 30%: 3 names, a tie low


def _age0(rule: sim.Rule, bed: Bed, t: int) -> np.ndarray:
    """A rule's target for a cohort starting at row t."""
    held = np.zeros((1, len(bed.panel.assets)))
    dec = rule.decide(t, bed, held, np.array([0]), np.array([t]), {sim.CASH_KEY: np.ones(1)})
    assert dec.target is not None
    return dec.target[0]


def test_a08_ratio_is_me_level_over_hi365() -> None:
    assets = _assets(20)
    t = 13
    rng = np.random.default_rng(8)
    ratio = rng.uniform(0.5, 1.0, 20)
    lv = np.ones((t + 1, len(assets)))
    hi = lv.copy()
    hi[:, :20] = 2.0
    lv[t, :20] = 2.0 * ratio
    bed = _hand_bed(lv, assets, hi365=hi)
    rule, v1 = br.CONFIGS["A08"], br.CONFIGS["A08_v1"]
    np.testing.assert_allclose(rule.score(t, bed)[:20], ratio)  # type: ignore[attr-defined]
    order = np.argsort(-ratio)
    w = _age0(rule, bed, t)
    np.testing.assert_allclose(w[order[:6]], 1 / 6)  # 30% of 20
    assert w.sum() == pytest.approx(1.0)
    assert set(np.flatnonzero(_age0(v1, bed, t))) == set(order[:3].tolist())  # 15%: 3 names
    # the 52-week high is the denominator: the weakest name back at its high leads
    hi2 = hi.copy()
    worst = int(order[-1])
    hi2[t, worst] = lv[t, worst]
    assert _age0(v1, _hand_bed(lv, assets, hi365=hi2), t)[worst] == pytest.approx(1 / 3)


# ---- part 2: A04 -------------------------------------------------------------------------


def _faber_levels(t: int) -> np.ndarray:
    """KF10 levels growing 0 to 0.6% a month (J0-J6) and 3, 4, 5% (J7-J9), a rising M."""
    g = np.r_[np.arange(7) * 0.001, 0.03, 0.04, 0.05]
    lv = np.ones((t + 1, 13))
    lv[:, :10] = (1.0 + g) ** np.arange(t + 1)[:, None]
    lv[:, 11] = np.linspace(1.0, 2.0, t + 1)
    return lv


def test_a04_hedge_moves_all_to_rf_and_holds_contributions_there() -> None:
    assets = _assets(0, 10)
    m, rf = assets.index("M"), assets.index("RF")
    t = 14
    lv = _faber_levels(t)
    bed = _hand_bed(lv, assets)
    a03, a04, v1 = br.CONFIGS["A03"], br.CONFIGS["A04"], br.CONFIGS["A04_v1"]
    assert not a04.path_dependent and not v1.path_dependent and a04.lookback == 12
    np.testing.assert_array_equal(_target(t, a04, bed), _target(t, a03, bed))
    assert set(np.flatnonzero(_target(t, a03, bed))) == {7, 8, 9}
    # the market below its 10-month SMA: all T-bills, holdings and the month's cash
    low = lv.copy()
    low[t, m] = lv[t - 9 : t, m].mean() - 0.05
    hedged = _hand_bed(low, assets)
    assert _target(t, a04, hedged)[rf] == 1.0
    held = np.zeros((2, len(assets)))
    held[0, [7, 8, 9]] = 0.3
    held[1, rf] = 1.0  # already hedged: the cash joins it, nothing is sold
    cash = np.array([0.1, 0.1])
    dec = a04.decide(t, hedged, held, np.array([5, 6]), np.array([t - 5, t - 6]), {})
    book, sold = sim._apply(dec, held, cash, 0.0, "A04")
    np.testing.assert_allclose(book[:, rf], [1.0, 1.1])
    assert book[:, :10].sum() == 0 and sold[1] == 0
    # a level equal to its SMA is not below it
    flat = lv.copy()
    flat[:, m] = 1.0
    np.testing.assert_array_equal(_target(t, a04, _hand_bed(flat, assets)), _target(t, a03, bed))
    # v1 ignores the market; a pick below its own SMA sends its third to T-bills
    assert _target(t, v1, hedged)[rf] == 0
    dip = lv.copy()
    dip[t, 9] = lv[t - 1, 9] * 0.80
    assert dip[t, 9] < dip[t - 9 : t + 1, 9].mean()
    dbed = _hand_bed(dip, assets)
    assert set(np.flatnonzero(_target(t, a03, dbed))) == {7, 8, 9}  # still picked
    w = _target(t, v1, dbed)
    np.testing.assert_allclose(w[[7, 8, 9, rf]], [1 / 3, 1 / 3, 0, 1 / 3])


# ---- part 2: A13 -------------------------------------------------------------------------


def test_a13_rebalances_only_on_annual_check_beyond_5pp() -> None:
    assets = _assets(6)
    t = 13
    rets = np.zeros((t, len(assets)))
    rets[1:12, 0], rets[1:12, 1] = 0.03, 0.02  # A02's tercile: industries 0 and 1
    bed = _hand_bed(_growth(rets), assets)
    b = assets.index("B")
    rule = br.CONFIGS["A13_v1"]  # satellite = A02
    assert rule.path_dependent
    held = np.zeros((5, len(assets)))
    held[0, [b, 0, 4]] = [0.70, 0.20, 0.10]  # age 11: no check (4 has left the tercile)
    held[1] = held[0]  # age 12: 0.80 / 1.10 after the cash, 7.3pp under 80%
    held[2, [b, 0, 1]] = [0.77, 0.20, 0.03]  # age 24: 3pp off: kept
    held[3, [b, 0]] = [0.95, 0.05]  # age 36: 15pp over: the core sells back to 80%
    held[4, [b, 0, 1]] = [0.74, 0.13, 0.13]  # age 48: 6pp under, 3.6pp after the cash: kept
    cash = np.array([0.1, 0.1, 0.0, 0.0, 0.1])
    age = np.array([11, 12, 24, 36, 48])
    dec = rule.decide(t, bed, held, age, t - age, {sim.CASH_KEY: cash})
    assert dec.target is not None and dec.buy_only is None
    book, _ = sim._apply(dec, held, cash, 0.0, "A13_v1")
    cols = [b, 0, 1, 4]
    np.testing.assert_allclose(book[0, cols], [0.80, 0.15, 0.15, 0.0])  # cash to the core
    np.testing.assert_allclose(book[1, cols], [0.88, 0.11, 0.11, 0.0])  # the split resets
    np.testing.assert_allclose(book[2, cols], [0.77, 0.115, 0.115, 0.0])  # satellite monthly
    np.testing.assert_allclose(book[3, cols], [0.80, 0.10, 0.10, 0.0])
    np.testing.assert_allclose(book[4, cols], [0.84, 0.13, 0.13, 0.0])
    core, sat, reb = rule.split(bed, held, cash, age)  # type: ignore[attr-defined]
    assert reb.tolist() == [False, True, False, True, False]
    np.testing.assert_allclose(core + sat, held.sum(axis=1) + cash)
    # both sides under target after the cash: each reaches it; v2 / v3 hold 70% / 60%
    for key, core_w in (("A13", 0.80), ("A13_v2", 0.70), ("A13_v3", 0.60)):
        r = br.CONFIGS[key]
        h = np.zeros((1, len(assets)))
        h[0, [b, 0]] = [core_w - 0.01, 0.99 - core_w]
        c2, s2, _ = r.split(bed, h, np.array([0.02]), np.array([3]))  # type: ignore[attr-defined]
        np.testing.assert_allclose([c2[0], s2[0]], [core_w, 1 - core_w])  # value 1.00
    # A13's satellite is A08 with the cohort's own start: its part of the book is A08's target
    a13, a08 = br.CONFIGS["A13"], br.CONFIGS["A08"]
    d13 = a13.decide(t, bed, held[:1], age[:1], t - age[:1], {sim.CASH_KEY: cash[:1]})
    d08 = a08.decide(t, bed, held[:1], age[:1], t - age[:1], {sim.CASH_KEY: cash[:1]})
    assert d13.target is not None and d08.target is not None
    sat_part = d13.target[0] * 1.1
    sat_part[b] -= 0.80
    np.testing.assert_allclose(sat_part, d08.target[0] * 0.30, atol=1e-12)


# ---- part 2: A15, A16 --------------------------------------------------------------------


def _reversal_bed(t: int, seed: int) -> tuple[Bed, np.ndarray]:
    assets = _assets(12)
    lv = _growth(np.random.default_rng(seed).normal(0.008, 0.05, (t + 1, len(assets))))
    return _hand_bed(lv, assets), lv


def test_a15_contributions_buy_bottom_quartile_and_never_sell() -> None:
    t = 62
    bed, lv = _reversal_bed(t, 15)
    n_a = lv.shape[1]
    b = bed.col["B"]
    rule = br.CONFIGS["A15"]
    assert rule.path_dependent and rule.lookback == 60
    r = lv[t - 12, :12] / lv[t - 60, :12] - 1  # months t-59..t-12
    losers = np.zeros(n_a)
    losers[np.argsort(r)[:3]] = 1 / 3  # 25% of 12
    held = np.abs(np.random.default_rng(2).normal(0.1, 0.05, (3, n_a)))
    held[0] = 0.0
    cash = np.array([0.2133, 0.0133, 0.0])
    age = np.array([0, 7, 70])
    dec = rule.decide(t, bed, held, age, t - age, {sim.CASH_KEY: cash})
    assert dec.target is None and dec.contrib is not None
    np.testing.assert_allclose(dec.contrib, np.tile(losers, (3, 1)))
    book, sold = sim._apply(dec, held, cash, 0.0, "A15")
    assert (sold == 0).all()
    np.testing.assert_allclose(book - held, cash[:, None] * losers)
    # the last 11 months do not move the ranking (the window ends at t-12)
    late = lv.copy()
    late[t - 11 : t + 1, :12] *= np.random.default_rng(3).uniform(0.5, 2.0, (12, 12))
    dl = rule.decide(t, _hand_bed(late, bed.panel.assets), held, age, t - age, {})
    np.testing.assert_array_equal(dl.contrib, dec.contrib)  # type: ignore[arg-type]
    # v1: the lump goes to B at age 0, the month's contribution to the losers
    v1 = br.CONFIGS["A15_v1"]
    d1 = v1.decide(t, bed, held, age, t - age, {sim.CASH_KEY: cash})
    assert d1.contrib is not None
    share = _lump_share()
    np.testing.assert_allclose(d1.contrib[0], share * np.eye(n_a)[b] + (1 - share) * losers)
    np.testing.assert_allclose(d1.contrib[1:], np.tile(losers, (2, 1)))
    # v2: months t-59..t, no skip
    r2 = lv[t, :12] / lv[t - 60, :12] - 1
    d2 = br.CONFIGS["A15_v2"].decide(t, bed, held, age, t - age, {})
    assert d2.contrib is not None
    assert set(np.flatnonzero(d2.contrib[1])) == set(np.argsort(r2)[:3].tolist())


def _ew(cols: np.ndarray, n_a: int) -> np.ndarray:
    w = np.zeros(n_a)
    w[cols] = 1.0 / len(cols)
    return w


def test_a16_half_momentum_half_value_terciles() -> None:
    t = 62
    bed, lv = _reversal_bed(t, 16)
    n_a = lv.shape[1]
    rule = br.CONFIGS["A16"]
    assert not rule.path_dependent and rule.lookback == 60
    mom = np.argsort(-(lv[t - 1, :12] / lv[t - 12, :12] - 1))[:4]  # tercile of 12
    val = np.argsort(lv[t - 12, :12] / lv[t - 60, :12] - 1)[:4]  # most negative t-59..t-12
    want = 0.5 * _ew(mom, n_a) + 0.5 * _ew(val, n_a)
    np.testing.assert_allclose(_target(t, rule, bed), want)


def test_a16_v1_lump_in_momentum_book_cash_buys_losers_never_sold() -> None:
    t = 62
    bed, lv = _reversal_bed(t + 2, 63)
    n_a = lv.shape[1]
    v1 = br.CONFIGS["A16_v1"]
    assert v1.path_dependent

    def a02(s: int) -> np.ndarray:
        return _ew(np.argsort(-(lv[s - 1, :12] / lv[s - 12, :12] - 1))[:4], n_a)

    def a15(s: int) -> np.ndarray:
        return _ew(np.argsort(lv[s - 12, :12] / lv[s - 60, :12] - 1)[:3], n_a)

    assert not np.allclose(a02(t), a02(t + 1)) and not np.allclose(a15(t), a15(t + 1))
    memo: dict = {}
    c0, c1 = 0.2133, 0.0133
    share = _lump_share()
    t0 = np.array([t])
    memo[sim.CASH_KEY] = np.array([c0])
    zero = np.zeros((1, n_a))
    d0 = v1.decide(t, bed, zero, np.array([0]), t0, memo)
    book0, _ = sim._apply(d0, zero, np.array([c0]), 0.0, "A16_v1")
    mom0, con0 = share * c0 * a02(t), (1 - share) * c0 * a15(t)
    np.testing.assert_allclose(book0[0], mom0 + con0)
    # a month later, each book has followed its assets' returns; the momentum book trades to
    # A02's new target within its own dollars, the contrarian book keeps what it bought
    g = np.random.default_rng(5).uniform(0.9, 1.1, n_a)
    held1 = book0 * g
    memo[sim.CASH_KEY] = np.array([c1])
    d1 = v1.decide(t + 1, bed, held1, np.array([1]), t0, memo)
    book1, sold = sim._apply(d1, held1, np.array([c1]), 0.0, "A16_v1")
    want = (mom0 * g).sum() * a02(t + 1) + con0 * g + c1 * a15(t + 1)
    np.testing.assert_allclose(book1[0], want, atol=1e-12)
    assert sold[0] > 0
    # a position the engine moved to T-bills (its asset stopped reporting) keeps its owners:
    # T-bills, empty before, now belong to the books in proportion to that position
    mom1 = (mom0 * g).sum() * a02(t + 1)
    con1 = book1[0] - mom1
    gone = int(np.flatnonzero((mom1 > 0) & (con1 > 1e-12))[0])  # held by both books
    g2 = np.random.default_rng(6).uniform(0.9, 1.1, n_a)
    held2 = book1 * g2
    rf = bed.col["RF"]
    held2[0, rf] += held2[0, gone]
    held2[0, gone] = 0.0
    memo[sim.CASH_KEY] = np.array([c1])
    d2 = v1.decide(t + 2, bed, held2, np.array([2]), t0, memo)
    book2, _ = sim._apply(d2, held2, np.array([c1]), 0.0, "A16_v1")
    con2 = con1 * g2
    con2[rf] += con2[gone]
    con2[gone] = 0.0
    want2 = (mom1 * g2).sum() * a02(t + 2) + con2 + c1 * a15(t + 2)
    np.testing.assert_allclose(book2[0], want2, atol=1e-12)
    # a cohort past age 0 whose books were never seen cannot be split
    with pytest.raises(ValueError, match="A16_v1"):
        v1.decide(t + 1, bed, held1, np.array([4]), np.array([t - 3]), {sim.CASH_KEY: np.ones(1)})


# ---- part 2: A17 -------------------------------------------------------------------------


def test_a17_selects_top4_by_60m_at_t0_and_keeps_them() -> None:
    assets = _assets(49)
    n_a = len(assets)
    t0, t = 61, 70
    rng = np.random.default_rng(17)
    rets = rng.normal(0.005, 0.03, (t, n_a))
    lv0 = _growth(rets)
    order = np.argsort(-(lv0[t0, :49] / lv0[t0 - 60, :49] - 1))[:4]
    rets[t0:, order] = -0.08  # the leaders slump after t0
    lv = _growth(rets)
    bed = _hand_bed(lv, assets)
    now = np.argsort(-(lv[t, :49] / lv[t - 60, :49] - 1))[:4]
    assert set(now.tolist()) != set(order.tolist())
    rule = br.CONFIGS["A17_ii"]
    assert isinstance(rule, br.RepoSleeves) and rule.path_dependent and rule.lookback == 60
    want = np.zeros(n_a)
    want[order] = WEIGHTS_17
    memo: dict = {sim.CASH_KEY: np.array([0.2133])}
    zero = np.zeros((1, n_a))
    d0 = rule.decide(t0, bed, zero, np.array([0]), np.array([t0]), memo)
    assert d0.target is not None
    np.testing.assert_allclose(d0.target[0], want, atol=1e-12)
    memo[sim.CASH_KEY] = np.array([0.0133])
    d = rule.decide(t, bed, want[None] * 1.0, np.array([t - t0]), np.array([t0]), memo)
    assert d.target is not None and d.buy_only is not None and d.buy_only.all()
    np.testing.assert_allclose(d.target[0], want, atol=1e-12)  # the same sleeves, months later
    picks = rule.sleeve_weights(t, bed, np.array([t0]), {})
    np.testing.assert_allclose(picks[0], want)
    # ruling R20: a fixed four, not a share of the eligible count; fewer only when fewer
    # are eligible (11 eligible -> 4 at 35/30/20/15; 3 eligible -> 3 at 35/30/20 renormalized)
    others = [j for j in range(49) if j not in order]
    for keep, n_sleeves in ((list(order) + others[:7], 4), (list(order[:3]), 3)):
        firms = np.full((t + 1, n_a), np.inf)
        firms[:, :49] = MIN_FIRMS + 5
        firms[t0, [j for j in range(49) if j not in keep]] = MIN_FIRMS - 1
        few = rule.sleeve_weights(t0, _hand_bed(lv, assets, firms=firms), np.array([t0]), {})
        want_k = np.zeros(n_a)
        top = np.array(WEIGHTS_17[:n_sleeves])
        want_k[order[:n_sleeves]] = top / top.sum()
        assert len(keep) in (11, 3)
        np.testing.assert_allclose(few[0], want_k)
    np.testing.assert_array_equal(rule.selected(t0, bed), want > 0)
    # a sleeve that is no longer alive drops out and the others renormalize (ruling R19)
    dead = lv.copy()
    dead[t, order[1]] = np.nan
    dd = rule.decide(
        t,
        _hand_bed(dead, assets),
        want[None],
        np.array([9]),
        np.array([t0]),
        {sim.CASH_KEY: np.array([0.0133])},
    )
    assert dd.target is not None
    renorm = want.copy()
    renorm[order[1]] = 0
    np.testing.assert_allclose(dd.target[0], renorm / renorm.sum(), atol=1e-12)
    # fixed sleeves (ruling R2) bypass the selection
    fx = dataclasses.replace(rule, name="H", fixed={"kf49:I5": 0.6, "kf49:I7": 0.4})
    fw = fx.sleeve_weights(t, bed, np.array([t0]), {})
    assert np.flatnonzero(fw[0]).tolist() == [5, 7]
    np.testing.assert_allclose(fw[0, [5, 7]], [0.6, 0.4])
    with pytest.raises(ValueError, match="XLK"):
        dataclasses.replace(rule, fixed={"XLK": 1.0}).sleeve_weights(t, bed, np.array([t0]), {})


SLEEVES_17 = [48, 47, 46, 45]  # the top four of `_a17_bed` at any start


def _a17_bed(t: int, dd: dict[int, float] | None = None) -> Bed:
    """49 industries growing 0..2% a month (so the top four by 60 months are always 48, 47,
    46, 45) and a 52-week high giving drawdown `dd[j]` at row t."""
    assets = _assets(49)
    g = np.linspace(0.0, 0.02, 49)
    lv = np.ones((t + 1, len(assets)))
    lv[:, :49] = (1.0 + g) ** np.arange(t + 1)[:, None]
    hi = lv.copy()
    for j, x in (dd or {}).items():
        hi[t, j] = lv[t, j] / (1.0 + x)
    return _hand_bed(lv, assets, hi365=hi)


def _a17_book(rule: sim.Rule, bed: Bed, held: np.ndarray, cash: float, age: int, t: int):
    dec = rule.decide(
        t, bed, held, np.array([age]), np.array([t - age]), {sim.CASH_KEY: np.array([cash])}
    )
    return dec, *sim._apply(dec, held, np.array([cash]), 0.0, rule.name)


def _held17(*w: float) -> np.ndarray:
    held = np.zeros((1, 52))
    held[0, SLEEVES_17] = w
    return held


def test_a17_deep_dip_sends_whole_contribution_to_deepest_below_minus25() -> None:
    t = 70
    rule = br.CONFIGS["A17_ii"]
    c = 0.0133
    held = _held17(0.40, 0.25, 0.20, 0.15)  # 48 overweight
    bed = _a17_bed(t, {47: -0.30, 45: -0.40, 10: -0.70})  # 10 is not a sleeve
    dec, book, sold = _a17_book(rule, bed, held, c, 9, t)
    assert dec.buy_only is not None and dec.buy_only.all() and sold[0] == 0
    want = held.copy()
    want[0, 45] += c
    np.testing.assert_allclose(book, want)
    # exactly -25% triggers ...
    edge = _a17_bed(t)
    edge.panel.hi365[t, 45] = 4.0
    edge.panel.me_level[t, 45] = 3.0
    _, book_e, _ = _a17_book(rule, edge, held, c, 9, t)
    assert book_e[0, 45] == pytest.approx(0.15 + c)
    # ... -24.9% does not: the cash goes by dollar deficit, never selling the overweight
    _, book_n, sold_n = _a17_book(rule, _a17_bed(t, {47: -0.249, 45: -0.20}), held, c, 9, t)
    v = 1.0 + c
    deficit = np.clip(np.array(WEIGHTS_17) * v - held[0, SLEEVES_17], 0.0, None)
    np.testing.assert_allclose(
        book_n[0, SLEEVES_17], held[0, SLEEVES_17] + c * deficit / deficit.sum()
    )
    assert sold_n[0] == 0
    # age 0: the lump goes in at the target weights, only the month's contribution dips
    c0 = float(sim.cash_schedule()[0])
    share = _lump_share()
    _, book0, _ = _a17_book(rule, bed, np.zeros((1, 52)), c0, 0, t)
    want0 = np.zeros(52)
    want0[SLEEVES_17] = share * c0 * np.array(WEIGHTS_17)
    want0[45] += (1 - share) * c0
    np.testing.assert_allclose(book0[0], want0)


def test_a17_iii_cap_blocks_sleeve_over_target_plus_15pp() -> None:
    t = 70
    c = 0.0133
    ii, iii = br.CONFIGS["A17_ii"], br.CONFIGS["A17_iii"]
    bed = _a17_bed(t, {47: -0.30, 45: -0.40})
    held = _held17(0.29, 0.25, 0.15, 0.31)  # 45: 31% against a 15% target, over by 16pp
    _, book2, _ = _a17_book(ii, bed, held, c, 9, t)
    _, book3, _ = _a17_book(iii, bed, held, c, 9, t)
    assert book2[0, 45] == pytest.approx(0.31 + c)  # no cap: the deepest
    assert book3[0, 47] == pytest.approx(0.25 + c)  # capped: the next deepest below -25%
    under = _held17(0.31, 0.25, 0.15, 0.29)  # 45 at 29% (under 15% + 15pp): not blocked
    _, book_u, _ = _a17_book(iii, bed, under, c, 9, t)
    assert book_u[0, 45] == pytest.approx(0.29 + c)
    # every dipped sleeve over its cap: the cash goes by deficit instead
    both = _held17(0.13, 0.46, 0.10, 0.31)
    _, book_b, sold_b = _a17_book(iii, bed, both, c, 9, t)
    v = 1.0 + c
    deficit = np.clip(np.array(WEIGHTS_17) * v - both[0, SLEEVES_17], 0.0, None)
    np.testing.assert_allclose(
        book_b[0, SLEEVES_17], both[0, SLEEVES_17] + c * deficit / deficit.sum()
    )
    assert sold_b[0] == 0


def test_a17_i_band_rebalances_after_cash_when_5pp_off() -> None:
    t = 70
    c = 0.0133
    rule = br.CONFIGS["A17_i"]
    bed = _a17_bed(t, {45: -0.40})  # a dip changes nothing in the band arm
    w = np.zeros(52)
    w[SLEEVES_17] = WEIGHTS_17
    dec, book, sold = _a17_book(rule, bed, _held17(0.41, 0.27, 0.17, 0.15), c, 9, t)
    assert dec.buy_only is not None and not dec.buy_only[0] and sold[0] > 0  # 5.5pp over
    np.testing.assert_allclose(book[0] / book[0].sum(), w)
    dec2, book2, sold2 = _a17_book(rule, bed, _held17(0.38, 0.29, 0.18, 0.15), c, 9, t)
    assert dec2.buy_only is not None and dec2.buy_only[0] and sold2[0] == 0  # 2.5pp: cash only


# ---- part 2: A18 -------------------------------------------------------------------------


def _runup_bed(t: int, hi_dd: dict[int, float] | None = None) -> Bed:
    """20 flat industries, M up 2% a month; at row 66 industry 0 spikes to 4x (all three
    run-up conditions), 1 to 2.5x (net of market +89% only), 2 to 3x from a 2.0 level 60
    months before (a 60-month return of +50% only)."""
    assets = _assets(20)
    lv = np.ones((t + 1, len(assets)))
    lv[:, assets.index("M")] = 1.02 ** np.arange(t + 1)
    lv[66, 0] = 4.0
    lv[66, 1] = 2.5
    lv[:7, 2] = 2.0
    lv[66, 2] = 3.0
    hi = lv.copy()
    for j, x in (hi_dd or {}).items():
        hi[t, j] = lv[t, j] / (1.0 + x)
    return _hand_bed(lv, assets, hi365=hi)


def test_a18_flags_after_all_three_runup_conditions_and_never_rebuys() -> None:
    t = 70
    bed = _runup_bed(t)
    m = bed.col["M"]
    rule = br.CONFIGS["A18_on_A01"]
    assert isinstance(rule, br.RunupExit) and rule.path_dependent
    t0 = np.array([60, 66, 67])
    flags = rule.flags(t, bed, t0)
    # industry 0 met all three at 66 only: flagged for cohorts that started by then and
    # still flagged at 70 although the condition lapsed; not for a cohort that started later
    assert flags[:, 0].tolist() == [True, True, False]
    assert not flags[:, 1:].any()  # two of three conditions never flag
    assert not rule.flags(65, bed, np.array([60])).any()
    # A01's target with industry 0's weight moved to M; cash is never routed to it
    a01 = br.CONFIGS["A01"]
    held = np.zeros((3, len(bed.panel.assets)))
    memo = {sim.CASH_KEY: np.full(3, 0.1)}
    base = a01.decide(t, bed, held, t - t0, t0, dict(memo)).target
    over = rule.decide(t, bed, held, t - t0, t0, dict(memo)).target
    assert base is not None and over is not None
    assert (base[:, 0] > 0).all()  # every cohort's A01 mix still holds industry 0
    want = base.copy()
    want[:2, m] += want[:2, 0]
    want[:2, 0] = 0.0
    np.testing.assert_allclose(over, want)
    # on A17(ii): the flagged sleeve is sold into M; neither it nor M takes dip money
    base17, base18 = br.CONFIGS["A17_ii"], br.CONFIGS["A18_on_A17_ii"]
    assert isinstance(base17, br.RepoSleeves) and isinstance(base18, br.RunupExit)
    a17 = dataclasses.replace(base17, fixed={"kf49:I0": 0.5, "kf49:I3": 0.5})
    a18 = dataclasses.replace(base18, inner=a17)
    dbed = _runup_bed(t, {0: -0.40, m: -0.30})
    one = np.zeros((1, len(bed.panel.assets)))
    one[0, [0, 3]] = [0.4, 0.6]
    cash = np.array([0.1])
    plain = a17.decide(t, dbed, one, np.array([10]), np.array([60]), {sim.CASH_KEY: cash})
    book_p, _ = sim._apply(plain, one, cash, 0.0, "A17_ii")
    assert book_p[0, 0] == pytest.approx(0.5)  # without the overlay the dip buys industry 0
    dec = a18.decide(t, dbed, one, np.array([10]), np.array([60]), {sim.CASH_KEY: cash})
    book, sold = sim._apply(dec, one, cash, 0.0, "A18_on_A17_ii")
    assert sold[0] == pytest.approx(0.4)
    np.testing.assert_allclose(book[0, [0, 3, m]], [0.0, 0.6, 0.5])  # cash by deficit to M
    # the month after: nothing flagged left to sell, the flagged sleeve is never rebought
    dec2 = a18.decide(t, dbed, book, np.array([11]), np.array([60]), {sim.CASH_KEY: cash})
    assert dec2.buy_only is not None and dec2.buy_only.all()
    book2, sold2 = sim._apply(dec2, book, cash, 0.0, "A18_on_A17_ii")
    assert book2[0, 0] == 0 and sold2[0] == 0


# ---- every rule: look-ahead and the engine -------------------------------------------------


def _part2_daily(years: float, seed: int) -> pd.DataFrame:
    """49 KF49 and 10 KF10 industries; B and M calm (daily SD 0.6%) so the market's 24-month
    return stays near +16%."""
    daily = _daily_frame(_assets(49, 10), years, seed=seed)
    daily[["B", "M"]] = np.random.default_rng(seed + 1).normal(0.0003, 0.006, (len(daily), 2))
    return daily


def _months_mask(daily: pd.DataFrame, me: pd.DatetimeIndex, lo: int, hi: int) -> np.ndarray:
    """Days of calendar months lo..hi (month-end rows of `me`)."""
    idx = pd.DatetimeIndex(daily.index)
    after = idx > me[lo - 1] if lo > 0 else np.ones(len(idx), dtype=bool)
    return np.asarray(after & (idx <= me[hi]))


def _scripted_daily(t: int, seed: int) -> pd.DataFrame:
    """`_part2_daily` with kf49:I0 scripted around month-end t: a strong run in months
    t-74..t-40 (top of the 60-month ranking at t-14 and later), quiet to t-12, a run-up in
    t-11..t-4 that meets A18's three conditions only after t-14, a 40% fall in month t-3."""
    daily = _part2_daily(13, seed)
    me = pd.DatetimeIndex(bd.fill_dates(pd.DatetimeIndex(daily.index)).index)
    col = daily.columns.get_loc("kf49:I0")
    daily.iloc[_months_mask(daily, me, t - 74, t - 40), col] += 0.003
    daily.iloc[_months_mask(daily, me, t - 11, t - 4), col] += 0.006
    crash = _months_mask(daily, me, t - 3, t - 3)
    daily.iloc[crash, col] = 0.6 ** (1.0 / crash.sum()) - 1.0
    return daily


def _step(rule: sim.Rule, bed: Bed, t: int, t0s: np.ndarray) -> list[tuple]:
    """Each cohort stepped from its start to row t with one fresh memo and the same
    synthetic holdings on any bed: (row, decision, held, age, t0) per step."""
    memo: dict = {}
    out = []
    n_a = len(bed.panel.assets)
    for s in range(int(t0s.min()), t + 1):
        live = t0s[t0s <= s]
        age = s - live
        held = np.abs(np.random.default_rng(1000 + s).normal(0.1, 0.05, (len(live), n_a)))
        held[age == 0] = 0.0
        memo[sim.CASH_KEY] = np.where(age == 0, 0.2133, 0.0133)
        dec = rule.decide(s, bed, held.copy(), age, live.copy(), memo)
        out.append((s, dec, held, age, live))
    return out


def test_every_rule_reads_nothing_after_month_end_t_through_its_history() -> None:
    """Spec section 11 for all 43 configurations and A00, stateful ones included: each
    cohort steps from its start to t with its own memo on two beds that differ only after
    month-end t (daily returns, two industries that stop reporting, firm counts, sizes);
    every decision on the way is the same. One cohort starts at t itself. The scripted
    industry makes A17 dip, A18 flag and sell, and A13 check at age 12."""
    t = 140
    daily = _scripted_daily(t, seed=31)
    bed = _daily_bed(daily)
    me = bed.panel.month_ends[t]
    after = daily.index > me
    shocked = daily.copy()
    shocked.loc[after] = shocked.loc[after] * -3.0 + 0.002
    shocked.loc[after, "RF"] = 0.0004
    shocked.loc[after, ["kf49:I0", "kf49:I48"]] = np.nan  # dead after t: no return for month t
    days = pd.DatetimeIndex(daily.index)
    firms = _monthly(bed.panel.assets, days, MIN_FIRMS + 10.0)
    later = pd.DatetimeIndex(firms.index).to_period("M") > bed.panel.month_ends.to_period("M")[t]
    firms.loc[later] = 1.0
    size = _monthly(bed.panel.assets, days, 1.0) * np.arange(1.0, len(firms.columns) + 1.0)
    size.loc[later] = 1e6
    bed2 = _daily_bed(shocked, firms=firms, size=size)
    assert not np.allclose(bed.panel.month_ret[t], bed2.panel.month_ret[t], equal_nan=True)
    assert np.isnan(bed2.panel.month_ret[t, 0]) and np.isfinite(bed.panel.month_ret[t, 0])
    t0s = np.array([t - 14, t - 6, t - 1, t])
    runs = {}
    for key, rule in {**br.CONFIGS, "A00": br.NULL_RULE}.items():
        one, two = _step(rule, bed, t, t0s), _step(rule, bed2, t, t0s)
        runs[key] = one
        for (s, d1, *_), (_, d2, *_) in zip(one, two, strict=True):
            for name in ("target", "contrib", "buy_only"):
                a, b = getattr(d1, name), getattr(d2, name)
                assert (a is None) == (b is None), f"{key} row {s} {name}"
                if a is not None:
                    np.testing.assert_array_equal(a, b, err_msg=f"{key} row {s} {name}")
    # the triggers fired inside the window
    i0 = bed.panel.assets.index("kf49:I0")
    dips = [(s, d) for s, d, _, age, _ in runs["A17_ii"] for r in range(len(age))
            if d.buy_only[r] and d.target[r].max() == 1.0]  # fmt: skip
    assert dips  # some month's whole contribution went to one sleeve
    a18 = br.CONFIGS["A18_on_A17_ii"]
    assert isinstance(a18, br.RunupExit)
    first = np.array([t - 14])
    assert not a18.flags(t - 14, bed, first)[0, i0] and a18.flags(t - 4, bed, first)[0, i0]
    # the month I0 is first flagged, cohort t-14 sells it into M; the month before, it kept it
    flag_row = next(s for s in range(t - 13, t + 1) if a18.flags(s, bed, first)[0, i0])
    steps = {s: (d, held, age, live) for s, d, held, age, live in runs["A18_on_A17_ii"]}
    for row, sells in ((flag_row - 1, False), (flag_row, True)):
        d, held, age, live = steps[row]
        cash = np.where(age == 0, 0.2133, 0.0133)
        book, _ = sim._apply(d, held, cash, 0.0, "A18_on_A17_ii")
        c = int(np.flatnonzero(live == t - 14)[0])
        assert (book[c, i0] == 0) == sells and book[c, i0] >= (0 if sells else held[c, i0] - 1e-12)
    a13 = br.CONFIGS["A13"]
    checks = [a13.split(bed, held, np.where(age == 0, 0.2133, 0.0133), age)[2][age == 12]  # type: ignore[attr-defined]
              for _, _, held, age, _ in runs["A13"] if (age == 12).any()]  # fmt: skip
    assert checks and np.concatenate(checks).any()


def test_every_rule_runs_in_the_engine() -> None:
    bed = _daily_bed(_part2_daily(14, seed=23))
    starts = np.array([70, 71])
    never_sell = {"A14_c", "A14_d", "A15", "A15_v1", "A15_v2", "A17_ii", "A17_iii"}
    for key, rule in {**br.CONFIGS, "A00": br.NULL_RULE}.items():
        res = sim.simulate(rule, bed, starts=starts)
        assert np.isfinite(res.wealth).all() and (res.wealth[:, H] > 0).all(), key
        if key in never_sell:
            assert (res.turnover == 0).all(), key
