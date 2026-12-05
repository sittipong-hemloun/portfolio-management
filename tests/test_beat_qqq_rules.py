"""Rules, part 1 (`src/beat_qqq_rules.py`): hand-made or synthetic panels only, never a real
Ken French bed (the confirmation sample stays sealed)."""

from __future__ import annotations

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
) -> Bed:
    """A bed whose panel is given by its month-end levels (trailing returns are exact);
    industries get `MIN_FIRMS` + 5 firms unless `firms` says otherwise."""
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
        hi365=lv,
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


def test_every_part1_rule_runs_in_the_engine() -> None:
    daily, size = _wide_daily(19, seed=23)
    bed = _daily_bed(daily, size=size)
    starts = np.array([130, 131])
    for key, rule in {**br.part1_configs(), "A00": br.NULL_RULE}.items():
        res = sim.simulate(rule, bed, starts=starts)
        assert np.isfinite(res.wealth).all() and (res.wealth[:, H] > 0).all(), key
