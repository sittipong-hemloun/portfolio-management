"""Cohort engine (`src/beat_qqq_sim.py`): synthetic beds only, never a real Ken French bed."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import beat_qqq_sim as sim  # noqa: E402
from beat_qqq_data import Bed, SignalPanel  # noqa: E402
from etf_universe import load_run_config  # noqa: E402

CFG = load_run_config()["beat_qqq_test"]
H = max(int(h) for h in CFG["horizons"])  # 84


def _bed(
    month_ret: np.ndarray,
    assets: tuple[str, ...],
    *,
    costs: np.ndarray | None = None,
    starts: np.ndarray | None = None,
    last_outcome: int | None = None,
) -> Bed:
    """A synthetic bed: only month_ret, costs, col, starts and last_outcome matter here."""
    ret = np.asarray(month_ret, dtype=float)
    n_rows, n_assets = ret.shape
    ones = np.ones((n_rows, n_assets))
    panel = SignalPanel(
        assets=assets,
        month_ends=pd.date_range("2000-01-31", periods=n_rows, freq="ME"),
        fill_level=ones,
        month_ret=ret,
        me_level=ones,
        hi365=ones,
        rv_month=ones,
        vol182=ones,
        firms=np.full((n_rows, n_assets), np.inf),
        alive=np.ones((n_rows, n_assets), dtype=bool),
    )
    last = n_rows - 3 if last_outcome is None else last_outcome
    col = {n: assets.index(n) for n in ("B", "M", "RF") if n in assets}
    inds = np.array([j for j, n in enumerate(assets) if n not in col], dtype=int)
    return Bed(
        panel=panel,
        universes={"kf49": inds},
        col=col,
        benchmarks=("B",) if "B" in col else (),
        costs=np.zeros(n_rows) if costs is None else np.asarray(costs, dtype=float),
        starts=np.arange(last - H + 2) if starts is None else np.asarray(starts),
        last_outcome=last,
    )


@dataclass(frozen=True, eq=False)
class _Fixed:
    """Target `w` for every live cohort every month (frozen, as rules may well be)."""

    w: np.ndarray
    path_dependent: bool = True
    name: str = "fixed"
    universe: str = "kf49"
    lookback: int = 0

    def decide(self, t, bed, held, age, t0, memo) -> sim.Decision:
        return sim.Decision(target=np.tile(self.w, (len(age), 1)))


@dataclass
class _ByRow:
    """Target `W[t]` (path independent: depends on the calendar row only)."""

    W: np.ndarray
    path_dependent: bool = False
    name: str = "by_row"
    universe: str = "kf49"
    lookback: int = 0

    def decide(self, t, bed, held, age, t0, memo) -> sim.Decision:
        return sim.Decision(target=np.tile(self.W[t], (len(age), 1)))


@dataclass
class _ByAge:
    """Target `f(age)` per cohort, optionally reached with cash only."""

    f: Callable[[np.ndarray], np.ndarray]
    buy_only: bool = False
    path_dependent: bool = True
    name: str = "by_age"
    universe: str = "kf49"
    lookback: int = 0

    def decide(self, t, bed, held, age, t0, memo) -> sim.Decision:
        mask = np.full(len(age), self.buy_only) if self.buy_only else None
        return sim.Decision(target=self.f(age), buy_only=mask)


@dataclass
class _Contrib:
    """No rebalance: the month's cash buys `w`, nothing is ever sold."""

    w: np.ndarray
    path_dependent: bool = True
    name: str = "contrib"
    universe: str = "kf49"
    lookback: int = 0

    def decide(self, t, bed, held, age, t0, memo) -> sim.Decision:
        return sim.Decision(target=None, contrib=np.tile(self.w, (len(age), 1)))


@dataclass
class _Recorder:
    """Wraps a rule and keeps every call's arguments."""

    inner: sim.Rule
    calls: list[dict] = field(default_factory=list)
    name: str = "recorder"
    universe: str = "kf49"
    lookback: int = 0

    @property
    def path_dependent(self) -> bool:  # a property satisfies the read-only protocol member
        return self.inner.path_dependent

    def decide(self, t, bed, held, age, t0, memo) -> sim.Decision:
        self.calls.append(
            {
                "t": t,
                "held": held.copy(),
                "age": age.copy(),
                "t0": t0.copy(),
                "cash": np.array(memo[sim.CASH_KEY], dtype=float),
                "memo": memo,  # the object itself, so its id cannot be reused
            }
        )
        return self.inner.decide(t, bed, held, age, t0, memo)


def _calls_at_age(rec: _Recorder, a: int) -> list[dict]:
    return [c for c in rec.calls if a in c["age"]]


def test_cash_schedule_sums_to_one():
    c = sim.cash_schedule(CFG)
    assert c.shape == (84,)
    assert c[0] == pytest.approx(0.20 + 0.80 / 60, abs=1e-15)
    np.testing.assert_allclose(c[1:60], 0.80 / 60, rtol=0, atol=1e-15)
    assert (c[60:] == 0).all()
    assert c.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_array_equal(sim.cash_schedule(), c)  # the default reads the locked block


def test_single_asset_matches_closed_form_dca():
    """W(a) = sum_{j<a} c_j (1 - k_{s+j}) prod_{i=j}^{a-1} (1 + r_{s+i}); W(0) is the value right
    after the first purchase. Distinct monthly returns and a cost step mid-cohort pin the rows."""
    rng = np.random.default_rng(4)
    n = 130
    r = np.column_stack([rng.uniform(-0.06, 0.08, n), np.full(n, 0.002)])  # X, RF
    costs = np.where(np.arange(n) < 40, 0.005, 0.0015)
    bed = _bed(r, ("X", "RF"), costs=costs)
    c = sim.cash_schedule(CFG)
    for dep in (True, False):
        res = sim.simulate(_Fixed(np.array([1.0, 0.0]), path_dependent=dep), bed)
        np.testing.assert_array_equal(res.starts, bed.starts)
        assert res.wealth.shape == (len(bed.starts), H + 1)
        for i, s in enumerate(res.starts):
            k, g = costs[s : s + H], 1.0 + r[s : s + H, 0]
            gp = np.concatenate([[1.0], np.cumprod(g)])  # gp[a] = prod g[0:a]
            want = np.empty(H + 1)
            want[0] = c[0] * (1 - k[0])
            want[1:] = gp[1:] * np.cumsum(c * (1 - k) / gp[:-1])
            np.testing.assert_allclose(res.wealth[i], want, rtol=1e-12, atol=0)
            assert res.turnover[i] == 0.0
    free = sim.simulate(_Fixed(np.array([1.0, 0.0])), bed, cost_mult=0.0)
    for i, s in enumerate(free.starts):  # at zero cost the cohort earns the asset's return
        np.testing.assert_allclose(free.cohort_ret[i], r[s : s + H, 0], rtol=0, atol=1e-13)


def test_costs_charged_on_buys_and_sells_per_side():
    """Convention (growth_replay._apply_rebalance): fee = k * sum|V*T - h| on the pre-fee
    orders, V = holdings + cash; the post-trade book is (V - fee) * T. Sells and buys (the
    month's cash included) each pay once."""
    n = H + 3
    bed = _bed(np.zeros((n, 3)), ("X", "Y", "RF"), costs=np.full(n, 0.005), starts=np.array([0]))
    cash = np.zeros(H)
    cash[0], cash[3] = 1.0, 0.5

    def target(age: np.ndarray) -> np.ndarray:
        return np.where((age < 3)[:, None], [1.0, 0.0, 0.0], [0.25, 0.75, 0.0])

    rec = _Recorder(_ByAge(target))
    res = sim.simulate(rec, bed, contrib=cash, cost_mult=2.0)  # k = 0.01
    k = 0.01
    assert res.wealth[0, 0] == pytest.approx(1.0 - k, abs=1e-15)  # buy 1.0 of X
    np.testing.assert_allclose(res.wealth[0, 1:4], 0.99, rtol=0, atol=1e-15)  # no trades
    v = 0.99 + 0.5
    orders = v * np.array([0.25, 0.75, 0.0]) - np.array([0.99, 0.0, 0.0])  # sell X, buy Y
    sells, buys = 0.6175, 1.1175
    np.testing.assert_allclose(orders, [-sells, buys, 0.0], atol=1e-15)
    fee = k * (sells + buys)
    after = (v - fee) * np.array([0.25, 0.75, 0.0])
    np.testing.assert_allclose(res.wealth[0, 4:], v - fee, rtol=1e-14)
    np.testing.assert_allclose(_calls_at_age(rec, 4)[0]["held"][0], after, rtol=1e-14)
    assert res.cohort_ret[0, 0] == pytest.approx(-k, abs=1e-15)
    assert res.cohort_ret[0, 3] == pytest.approx((v - fee) / v - 1.0, abs=1e-15)
    assert res.turnover[0] == pytest.approx(12 / H * sells / v, abs=1e-15)


def test_buy_only_never_sells():
    n = H + 3
    r = np.zeros((n, 3))
    r[0, 0] = 1.0  # X doubles in the first month, then nothing moves
    k = 0.002
    bed = _bed(r, ("X", "Y", "RF"), costs=np.full(n, k), starts=np.array([0]))
    c = sim.cash_schedule(CFG)

    def target(age: np.ndarray) -> np.ndarray:  # 50/50 lump, then all-Y: X is overweight forever
        return np.where((age == 0)[:, None], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0])

    rec = _Recorder(_ByAge(target, buy_only=True))
    res = sim.simulate(rec, bed)
    x_held = np.array([call["held"][0, 0] for call in rec.calls])
    np.testing.assert_allclose(x_held[1:], c[0] * (1 - k), rtol=1e-14)  # never sold, never bought
    assert (res.turnover == 0).all()
    assert res.wealth[0, -1] == pytest.approx((1 - k) * (1 + c[0] / 2), rel=1e-13)

    rec2 = _Recorder(_ByAge(lambda age: np.tile([0.5, 0.5, 0.0], (len(age), 1)), buy_only=True))
    sim.simulate(rec2, bed)
    x2 = np.array([call["held"][0, 0] for call in rec2.calls])
    assert (np.diff(x2) >= -1e-15).all()  # cash fills Y's deficit first, X is never cut back


def test_dead_asset_moves_to_rf():
    """Review Focus 1: a held asset with no return for month t moves to RF at its last valid
    value at fill t (before decide, so `held` is truthful); no NaN reaches wealth."""
    n = H + 3
    r = np.zeros((n, 3))  # X, Y, RF
    r[:, 0], r[:, 2] = 0.01, 0.005
    r[10:, 0] = np.nan  # X stops reporting from fill 10 on
    bed = _bed(r, ("X", "Y", "RF"), starts=np.array([0]))
    lump = np.zeros(H)
    lump[0] = 1.0
    want = 1.01**10 * 1.005 ** (H - 10)
    for dep in (True, False):
        rec = _Recorder(_Fixed(np.array([1.0, 0.0, 0.0]), path_dependent=dep))
        res = sim.simulate(rec, bed, contrib=lump)
        assert np.isfinite(res.wealth).all() and np.isfinite(res.cohort_ret).all()
        assert res.wealth[0, -1] == pytest.approx(want, rel=1e-13)
        if dep:
            seen = [call for call in rec.calls if call["t"] == 10][0]["held"][0]
            np.testing.assert_allclose(seen, [0.0, 0.0, 1.01**10], rtol=1e-14)

    gap = r.copy()  # an internal gap: X is back from fill 15 and is bought again
    gap[:, 0] = 0.01
    gap[10:15, 0] = np.nan
    rec = _Recorder(_Contrib(np.array([1.0, 0.0, 0.0])))
    res = sim.simulate(rec, _bed(gap, ("X", "Y", "RF"), starts=np.array([0])))
    c = sim.cash_schedule(CFG)
    a = np.arange(H)
    want_gap = (
        (c[:10] * 1.01 ** (10 - a[:10]) * 1.005 ** (H - 10)).sum()
        + (c[10:15] * 1.005 ** (H - a[10:15])).sum()
        + (c[15:] * 1.01 ** (H - a[15:])).sum()
    )
    assert np.isfinite(res.wealth).all()
    assert res.wealth[0, -1] == pytest.approx(want_gap, rel=1e-13)
    after = [call for call in rec.calls if call["t"] == 16][0]["held"][0]
    assert after[0] > 0 and after[2] > 0  # X held again; the moved money stays in RF


def test_cohorts_past_last_outcome_are_excluded_and_counted():
    """Review Focus 2: a cohort whose 84 returns run past last_outcome is dropped and counted,
    never truncated; the rows of a 2-D cash schedule follow their start."""
    n = H + 13
    r = np.zeros((n, 2))
    r[:, 0] = 0.01
    bed = _bed(r, ("X", "RF"))
    last = bed.last_outcome
    starts = np.array([0, 5, last - H + 1, last - H + 2, last - H + 5])
    cash = np.tile(sim.cash_schedule(CFG), (5, 1)) * np.arange(1, 6)[:, None]
    rule = _Fixed(np.array([1.0, 0.0]))
    res = sim.simulate(rule, bed, starts=starts, contrib=cash)
    assert res.n_excluded == 2
    np.testing.assert_array_equal(res.starts, starts[:3])
    assert res.wealth.shape == (3, H + 1) and res.cohort_ret.shape == (3, H)
    kept = sim.simulate(rule, bed, starts=starts[:3], contrib=cash[:3])
    assert kept.n_excluded == 0
    np.testing.assert_allclose(res.wealth, kept.wealth, rtol=0, atol=0)
    one = sim.simulate(rule, bed, starts=starts[:3])
    np.testing.assert_allclose(res.wealth, one.wealth * np.arange(1, 4)[:, None], rtol=1e-13)
    default = sim.simulate(rule, bed)
    assert default.n_excluded == 0
    np.testing.assert_array_equal(default.starts, bed.starts)
    with pytest.raises(ValueError, match="negative"):
        sim.simulate(rule, bed, starts=np.array([-1, 0]))
    with pytest.raises(ValueError, match="no start"):
        sim.simulate(rule, bed, starts=np.array([last - H + 2]))


def test_fast_path_equals_full_path_for_path_independent_rule():
    """Ruling R11: the fast path asks the rule once a month (one unit cohort, C = 1) and every
    live cohort trades to that target with the full-path accounting, so the two paths agree
    with costs too."""
    rng = np.random.default_rng(7)
    n = 260
    assets = ("X0", "X1", "X2", "RF")
    r = rng.normal(0.008, 0.05, (n, 4))
    r[:, 3] = 0.003
    r[60:, 2] = np.nan  # X2 stops reporting
    r[30:35, 1] = np.nan  # X1 has an internal gap
    w = rng.dirichlet(np.ones(4), size=n)  # rebalancing targets, weight on dead assets too
    gap = np.array([0, 1, 2, 150, 151])  # no cohort is live at rows 87..149
    for costs in (np.zeros(n), np.full(n, 0.0025)):
        for starts in (np.arange(20), gap):
            bed = _bed(r, assets, costs=costs, starts=starts)
            fast = sim.simulate(_ByRow(w, path_dependent=False), bed)
            full = sim.simulate(_ByRow(w, path_dependent=True), bed)
            assert np.isfinite(fast.wealth).all() and np.isfinite(full.wealth).all()
            np.testing.assert_allclose(fast.wealth, full.wealth, rtol=0, atol=1e-9)
            np.testing.assert_allclose(fast.cohort_ret, full.cohort_ret, rtol=0, atol=1e-9)
            np.testing.assert_allclose(fast.turnover, full.turnover, rtol=0, atol=1e-9)
            assert (full.turnover > 0).all()
    free = sim.simulate(_ByRow(w), _bed(r, assets, starts=gap))
    assert (fast.wealth[:, -1] < free.wealth[:, -1]).all()  # the 25 bp costs bite

    rec = _Recorder(_ByRow(w, path_dependent=False))
    sim.simulate(rec, _bed(r, assets, starts=gap))
    rows = [call["t"] for call in rec.calls]
    assert rows == list(range(0, 151 + H))  # once a month, through the rows nobody holds
    assert all(len(call["age"]) == 1 and call["t0"][0] == 0 for call in rec.calls)
    assert [float(call["cash"][0]) for call in rec.calls[:2]] == [1.0, 0.0]


def test_flex_exit_values_both_arms_on_same_date():
    rng = np.random.default_rng(11)
    n_c = 5
    w_k = rng.uniform(0.8, 2.0, (n_c, H + 1))
    w_b = np.ones((n_c, H + 1))  # flat: as a trigger it never fires
    trig = np.ones((n_c, H + 1))
    trig[:, 55] = 1.2  # trailing 12-month peak (ages 48..60)
    trig[0, 60] = 1.0  # -16.7%: not triggered -> tau 60
    trig[1:, 60] = 0.85  # -29.2%: triggered (<= -25%)
    trig[1:, 61:] = 0.9  # below the recovery level 1.2 * 0.9 = 1.08
    trig[1, 69], trig[1, 70] = 1.07, 1.09  # recovers at age 70
    trig[3, 70] = 1.09
    w_b[3, 75] = np.nan  # cohort 3: an arm lacks 24 months after 60
    trig[4, 80] = np.nan  # cohort 4: the trigger lacks them
    wk_tau, wb_tau, tau = sim.flex_exit(w_k, w_b, trig, CFG)
    np.testing.assert_array_equal(tau[:3], [60, 70, 84])  # cohort 2 never recovers
    assert np.isnan(tau[3:]).all() and np.isnan(wk_tau[3:]).all() and np.isnan(wb_tau[3:]).all()
    rows = np.arange(3)
    cols = tau[:3].astype(int)
    np.testing.assert_array_equal(wk_tau[:3], w_k[rows, cols])
    np.testing.assert_array_equal(wb_tau[:3], w_b[rows, cols])

    _, _, tau_b = sim.flex_exit(w_k, w_b, w_b, CFG)  # the trigger path, not an arm, decides tau
    np.testing.assert_array_equal(tau_b[:3], [60, 60, 60])

    short = sim.flex_exit(w_k[:, :61], w_b[:, :61], trig[:, :61], CFG)
    assert all(np.isnan(x).all() for x in short)


def test_decide_sees_live_cohorts_with_age_t0_cash_and_one_memo():
    n = H + 20
    r = np.full((n, 2), 0.004)
    bed = _bed(r, ("X", "RF"))
    c = sim.cash_schedule(CFG)
    rec = _Recorder(_Fixed(np.array([1.0, 0.0])))
    sim.simulate(rec, bed)
    for call in rec.calls:
        t, age, t0 = call["t"], call["age"], call["t0"]
        assert ((age == t - t0) & (age >= 0) & (age < H)).all()
        live = {int(s) for s in bed.starts if s <= t < s + H}
        assert set(t0.tolist()) == live
        assert call["held"].shape == (len(age), 2)
        assert (call["held"][age == 0] == 0).all()
        np.testing.assert_array_equal(call["cash"], c[age])
    assert len({id(call["memo"]) for call in rec.calls}) == 1
    rec2 = _Recorder(_Fixed(np.array([1.0, 0.0])))
    sim.simulate(rec2, bed)
    assert rec2.calls[0]["memo"] is not rec.calls[0]["memo"]  # a fresh memo per run


def test_asset_ret_replaces_month_ret():
    rng = np.random.default_rng(3)
    n = H + 10
    r1 = np.column_stack([rng.normal(0.01, 0.04, n), np.full(n, 0.002)])
    r2 = np.column_stack([rng.normal(0.01, 0.04, n), np.full(n, 0.001)])
    rule = _Fixed(np.array([0.7, 0.3]))
    res = sim.simulate(rule, _bed(r1, ("X", "RF")), asset_ret=r2)
    np.testing.assert_allclose(res.wealth, sim.simulate(rule, _bed(r2, ("X", "RF"))).wealth)
    with pytest.raises(ValueError, match="shape"):
        sim.simulate(rule, _bed(r1, ("X", "RF")), asset_ret=r2[:, :1])


def test_bad_decisions_and_inputs_raise():
    n = H + 5
    r = np.full((n, 3), 0.004)  # X, B, RF
    bed = _bed(r, ("X", "B", "RF"))

    def run(target, **kw):
        return sim.simulate(_Fixed(np.asarray(target, dtype=float), **kw), bed)

    for bad in ([0.5, 0.4, 0.0], [1.2, -0.2, 0.0], [np.nan, 1.0, 0.0]):
        with pytest.raises(ValueError, match="target"):
            run(bad)

    @dataclass
    class _Empty:
        path_dependent: bool = True
        name: str = "empty"
        universe: str = "kf49"
        lookback: int = 0

        def decide(self, t, bed, held, age, t0, memo) -> sim.Decision:
            return sim.Decision()

    with pytest.raises(ValueError, match="cash"):
        sim.simulate(_Empty(), bed)
    with pytest.raises(ValueError, match="path_dependent"):
        sim.simulate(_Empty(path_dependent=False), bed)
    with pytest.raises(ValueError, match="path_dependent"):
        sim.simulate(_ByAge(lambda a: np.tile([1.0, 0, 0], (len(a), 1)), True, False), bed)
    bad_b = r.copy()
    bad_b[H // 2, 1] = np.nan
    with pytest.raises(ValueError, match="B"):
        sim.simulate(_Fixed(np.array([1.0, 0, 0])), _bed(bad_b, ("X", "B", "RF")))
    bad_cost = np.zeros(n)
    bad_cost[3] = np.nan
    with pytest.raises(ValueError, match="cost"):
        sim.simulate(_Fixed(np.array([1.0, 0, 0])), _bed(r, ("X", "B", "RF"), costs=bad_cost))
    no_first = sim.cash_schedule(CFG)
    no_first[0] = 0.0
    with pytest.raises(ValueError, match="first"):
        sim.simulate(_Fixed(np.array([1.0, 0, 0])), bed, contrib=no_first)
