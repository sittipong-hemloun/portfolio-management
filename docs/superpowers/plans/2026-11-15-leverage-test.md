# Leverage Timing Test (RAM beside DRAM) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `make leverage-test` replays six locked RAM entry/exit rules beside a held core (DRAM-like) on a memory basket and three holdouts, and writes a PASS / FAIL / UNPROVEN verdict per rule × size to `data/leverage_test.md`.

**Architecture:** Three pure modules plus one CLI. `leverage_rules.py` turns a signal series into ON/OFF states (R1–R6); `leverage_sim.py` builds the basket and the two legs, runs the portfolio engine, and computes metrics and cycles; `leverage_test.py` runs the grid (pair × scenario × rule × size × check offset), applies the spec's pass criteria, and writes the report. Micron revenue with real filing dates comes from SEC companyfacts through new functions in `xbrl.py`.

**Tech Stack:** Python 3.13 (`.venv`), pandas, numpy, yfinance through `collect._download`, FRED through `fred.fetch_fred_series`, SEC XBRL companyfacts, pytest, ruff, pyright.

**Spec:** `docs/superpowers/specs/2026-11-15-ram-timing-test-design.md` (Thai, approved by the owner 2026-11-15). Read it before any task: every value below comes from it and is locked.

## Global Constraints

- Run Python only through `.venv/bin/python` or `make`. `make check` must pass at the end of every task. Run ruff only on the files you changed (another session edits `src/dashboard.py`; never touch it).
- Work in a git worktree, never by switching branches in this checkout, because another session works in it at the same time. Create it with `git worktree add ../portfolio-management-leverage-test -b feat/leverage-test main`, then symlink `.venv`, `.env` and `data/.cache` from the main checkout into it. The first commit on the branch is the spec and this plan. Stage only the files a task names. Never commit `data/`. Do not edit `config/target.yaml`, `config/edca.yaml` or `config/watchlist.yaml`, which carry the owner's uncommitted changes.
- Locked values (spec §2–§7). No grid search. No value is changed after a real-data run:
  - sizes `[0.25, 0.50, 1.00]`; `cost_per_side 0.0015`, so one switch pays `2 × 0.0015 × moved`; `delay 1` bar
  - fees: DRAM-like core `0.0065`, RAM-like leg `0.0125`, leverage 2; H1 uses the same fees
  - `observed_extra_cost 0.17` a year, frozen and never recomputed for the verdict
  - R1: SMA 200. R2: vol window 21, μ̂ needs at least 756 returns. R4: enter at drawdown ≤ −0.40 from the 252-bar high with close > SMA50; exit when close < SMA50 or drawdown > −0.10. R5: lookback 252, skip 21.
  - cycle drop 0.40; anomaly threshold |r| > 0.25 (show these days, never drop them)
  - stress k = std(DRAM daily) / std(basket daily) over their common days, floored at 1, needing ≥ 60 common returns
- Leveraged leg: `r_lev = L·r_core − (L−1)·DFF/252 − fee_lev/252 − extra/252`, where `r_core = r − fee_core/252`. R2 carry: `c = DFF + fee_core + fee_lev/(L−1)`, always nominal.
- Point-in-time: closes come through `collect.completed_closes(px, as_of)`. `--as-of` is parsed with `analytics.iso_date`. R6 knows a quarter only from its SEC `filed` date.
- Stressed scenarios change only the two legs' returns (`r' = mean + k(r − mean)`, using the whole-sample mean). Rules always read the unstressed signal.
- The verdict uses the median over the 5 weekly offsets (Mon…Fri). The daily schedule is reported but never scored.

## Review Focus

1. **Korean and US holidays don't line up.** One basket member has no bar on a day the others trade. Prices are forward-filled, so that day's return is 0 and the day is kept. Test is in Task 3.
2. **FRED DFF ends a few days before the last close (release lag 2).** R2 must still give a state on the last bar, using the last known rate carried forward. Test is in Task 2.
3. **The leveraged leg loses 100% or more in one day.** Example: L=3 on a −40% day. That leg's weight goes to 0, the portfolio keeps the core part, and no value goes negative. Test is in Task 3.
4. **A pair or `--as-of` cut has too little history for the scoring window.** That pair × scenario is reported as "insufficient history", not a crash, and the verdict says which criterion could not be evaluated. Test is in Task 4.
5. **A check day falls on the last bar, so its trade would execute after the data ends.** The pending trade is dropped, with no IndexError. Test is in Task 3.

---

### Task 1: Micron revenue with filing dates (SEC companyfacts)

R6 needs Micron's revenue before 2018. Before then Micron filed under `SalesRevenueNet` (2008-12 → 2018-05), which `xbrl.REVENUE_CONCEPTS` lacks. Companyfacts also carries the real `filed` date.

**Files:**
- Modify: `src/xbrl.py` (append after `yoy_growth`; extend the module docstring by one paragraph)
- Test: `tests/test_xbrl.py`

**Interfaces:**
- Produces:
  - `COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"`
  - `COMPANY_REVENUE_CONCEPTS = ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet")`
  - `load_company_facts(cik: int, *, cache_dir: Path | str | None = None, fetch: Fetch | None = None, contact: str | None = "env", today: str | None = None, max_age_days: int = DEFAULT_MAX_AGE_DAYS) -> dict | None`
  - `company_quarterly_revenue(doc: dict, concepts: tuple[str, ...] = COMPANY_REVENUE_CONCEPTS) -> pd.DataFrame`, with columns `end, revenue, filed, derived`
  - `company_revenue_growth(quarters: pd.DataFrame) -> pd.DataFrame`, with columns `end, growth, available`

- [ ] **Step 1: Write the failing tests** in `tests/test_xbrl.py`. Use a hand-built doc of the form `{"facts": {"us-gaap": {concept: {"units": {"USD": [ {start, end, val, filed, form}, ... ]}}}}}`.

```python
def test_company_revenue_joins_concepts_and_keeps_the_first_filing():
    # SalesRevenueNet quarters FY2016-17; RevenueFromContract... from FY2018; one 2017 quarter
    # re-filed a year later with a different value
    q = xbrl.company_quarterly_revenue(DOC)
    assert set(q["end"].dt.year) >= {2016, 2017, 2018}
    row = q[q["end"] == "2017-03-02"].iloc[0]
    assert row["revenue"] == 4_648e6 and row["filed"] == pd.Timestamp("2017-03-29")  # first filing wins

def test_company_q4_is_the_year_minus_three_quarters_known_at_the_10k():
    q = xbrl.company_quarterly_revenue(DOC)
    q4 = q[q["derived"]].iloc[0]
    assert q4["revenue"] == pytest.approx(YEAR_VAL - sum(THREE_Q_VALS))
    assert q4["filed"] == pd.Timestamp(YEAR_10K_FILED)

def test_company_growth_is_known_on_its_filing_date():
    g = xbrl.company_revenue_growth(xbrl.company_quarterly_revenue(DOC))
    r = g[g["end"] == "2018-03-01"].iloc[0]
    assert r["growth"] == pytest.approx(REV_2018Q2 / REV_2017Q2 - 1)
    assert r["available"] == pd.Timestamp("2018-03-28")

def test_load_company_facts_needs_a_contact_and_caches(tmp_path):
    assert xbrl.load_company_facts(723125, contact=None, cache_dir=tmp_path) is None
    calls = []
    fetch = lambda url, contact: (calls.append(url), json.dumps(DOC).encode())[1]
    a = xbrl.load_company_facts(723125, fetch=fetch, contact="x y@z", cache_dir=tmp_path, today="2026-11-15")
    b = xbrl.load_company_facts(723125, fetch=fetch, contact="x y@z", cache_dir=tmp_path, today="2026-11-20")
    assert a == b and len(calls) == 1 and "CIK0000723125" in calls[0]
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `.venv/bin/python -m pytest tests/test_xbrl.py -k company -v`. Expected: FAIL, because the attributes don't exist.

- [ ] **Step 3: Implement the three functions in `src/xbrl.py`.**
  - `load_company_facts` resolves the contact the same way `load_frames` does. It caches `cache_dir / f"companyfacts_{cik}.json"` as `{"fetched", "doc"}`, keeping only the `COMPANY_REVENUE_CONCEPTS` entries of `us-gaap`, and reads the cache again after `max_age_days`.
  - `company_quarterly_revenue` merges the USD facts of every listed concept, keeping, for each `(start, end)`, the row with the earliest `filed`. On ties, the concept listed first wins. It then reuses `quarterly_revenue` on those facts with `cik=0, concept="merged"`, which handles the quarters and the derived Q4. Finally it attaches `filed`: a reported quarter takes the filing date of its own fact, and a derived Q4 takes the filing date of its fiscal-year fact.
  - `company_revenue_growth` reuses `yoy_growth` (with `cik=0` added), then replaces `available` with that quarter's `filed` and drops `cik`.

- [ ] **Step 4: Run the tests and confirm they pass.** Run `.venv/bin/python -m pytest tests/test_xbrl.py -v`. Expected: PASS, including the existing frame tests.

- [ ] **Step 5: Commit.**
```bash
git add src/xbrl.py tests/test_xbrl.py
git commit -m "feat(xbrl): one company's revenue from companyfacts with filing dates"
```

---

### Task 2: Rules R1–R6 (`src/leverage_rules.py`)

**Files:**
- Create: `src/leverage_rules.py` (the docstring states its job, the locked values and their sources: Gayed & Bilello 2016, Giese 2009 / Moreira & Muir 2017, Moskowitz-Ooi-Pedersen 2012, and that R4's values are the spec author's)
- Test: `tests/test_leverage_rules.py`

**Interfaces:**
- Consumes: `analytics.sma`, `analytics.as_of`, `analytics.skip_month_return` (as the test oracle); the growth frame from Task 1 (`end, growth, available`).
- Produces. Every rule returns a pandas `"boolean"` Series on `s.index`: `True` = RAM on, `<NA>` = cannot decide yet.
  - `RULES = ("R1", "R2", "R3", "R4", "R5", "R6")`
  - `@dataclass(frozen=True) class RuleParams: sma_window=200; vol_window=21; mu_min_bars=756; dip_enter=-0.40; dip_exit=-0.10; dip_high_window=252; dip_sma=50; mom_lookback=252; mom_skip=21`
  - `trend(s: pd.Series, window: int = 200) -> pd.Series`: R1, `s > SMA(window)`
  - `vol_hurdle(s: pd.Series, dff: pd.Series, exposure: float, carry: float, vol_window: int = 21, min_bars: int = 756) -> pd.Series`: R2. `dff` is in percent. It is reindexed to `s.index` and forward-filled.
  - `dip_then_calm(s: pd.Series, enter_dd: float = -0.40, exit_dd: float = -0.10, high_window: int = 252, sma_window: int = 50) -> pd.Series`: R4
  - `momentum(s: pd.Series, lookback: int = 252, skip: int = 21) -> pd.Series`: R5
  - `revenue_acceleration(index: pd.DatetimeIndex, growth: pd.DataFrame) -> pd.Series`: R6
  - `rule_states(s: pd.Series, dff: pd.Series, exposure: float, carry: float, growth: pd.DataFrame | None, p: RuleParams = RuleParams()) -> pd.DataFrame`: one column per `RULES`. R3 = R1 & R2, which is `<NA>` if either is. R6 is all `<NA>` when `growth` is None.

- [ ] **Step 1: Write the failing tests** in `tests/test_leverage_rules.py`. Use synthetic walks like `_walk` in `tests/test_rule_replay.py`, with n = 1200.

```python
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("cut", [300, 700, 800, 1000, 1199])
def test_every_rule_on_a_past_day_equals_the_rule_on_data_cut_at_that_day(seed, cut):
    s, dff, growth = _walk(seed), _dff(), _growth()
    day = s.index[cut]
    full = lr.rule_states(s, dff, exposure=1.5, carry=0.019, growth=growth)
    cut_ = lr.rule_states(ta.as_of(s, day), ta.as_of(dff, day), 1.5, 0.019,
                          growth[growth["available"] <= day])
    pd.testing.assert_series_equal(full.loc[day], cut_.iloc[-1], check_names=False)

def test_trend_is_na_until_sma200_then_close_above_it():
    s = _walk(1); st = lr.trend(s)
    assert st.iloc[:199].isna().all()
    assert bool(st.iloc[300]) is bool(s.iloc[300] > ta.sma(s, 200).iloc[300])

def test_momentum_matches_the_12_1_fact():
    s = _walk(2)
    for i in (252, 600, 1199):
        assert bool(lr.momentum(s).iloc[i]) is (ta.skip_month_return(s.iloc[: i + 1]) > 0)

def test_vol_hurdle_threshold_rises_with_exposure():
    # constant mu, chosen so (E+1)σ²/2 sits between the two exposures' hurdles
    s = _walk_const(mu_ann=0.30, vol_ann=0.35, n=1200)
    dff = pd.Series(0.0, index=s.index)
    lo = lr.vol_hurdle(s, dff, exposure=1.25, carry=0.019)
    hi = lr.vol_hurdle(s, dff, exposure=2.0, carry=0.019)
    assert lo.iloc[:756].isna().all() and (lo.iloc[-200:].astype(float).mean() >= hi.iloc[-200:].astype(float).mean())

def test_vol_hurdle_defined_on_last_bar_when_dff_lags():
    s = _walk(1); dff = pd.Series(4.0, index=s.index[:-3])
    assert lr.vol_hurdle(s, dff, 1.5, 0.019).iloc[-1] is not pd.NA

def test_dip_then_calm_enters_after_a_deep_fall_and_turn_and_exits_on_recovery():
    s = _path([100] * 260 + list(np.linspace(100, 50, 60)) + list(np.linspace(50, 70, 60)) + list(np.linspace(70, 95, 80)))
    st = lr.dip_then_calm(s)
    first_on = st[st.fillna(False)].index[0]
    assert s[first_on] / s.rolling(252, min_periods=252).max()[first_on] - 1 <= -0.40
    assert s[first_on] > ta.sma(s, 50)[first_on]
    assert not bool(st.iloc[-1])       # back within 10% of the high -> off

def test_revenue_acceleration_uses_only_filed_quarters():
    growth = pd.DataFrame({"end": pd.to_datetime(["2015-03-01", "2015-06-01", "2015-09-01"]),
                           "growth": [0.10, 0.20, 0.15],
                           "available": pd.to_datetime(["2015-04-01", "2015-07-01", "2015-10-01"])})
    idx = pd.bdate_range("2015-03-02", "2015-11-30")
    st = lr.revenue_acceleration(idx, growth)
    assert st[: "2015-06-30"].isna().all()
    assert bool(st["2015-07-01"]) is True and bool(st["2015-10-01"]) is False
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `.venv/bin/python -m pytest tests/test_leverage_rules.py -v`. Expected: FAIL, because the module doesn't exist.

- [ ] **Step 3: Implement `src/leverage_rules.py`.**
  - R2: μ̂ is the expanding mean of the daily simple returns × 252, `<NA>` until `min_bars` returns. σ̂ is the rolling std(`vol_window`) × √252. `c = dff/100 + carry`. ON ⇔ `μ̂ > c + (exposure + 1)·σ̂²/2`.
  - R4 is the only stateful rule; loop over numpy arrays:

```python
dd = s / s.rolling(high_window, min_periods=high_window).max() - 1
ma = s.rolling(sma_window, min_periods=sma_window).mean()
state, out = False, []
for d, c, m in zip(dd, s, ma):
    if np.isnan(d) or np.isnan(m): out.append(pd.NA); continue
    if not state and d <= enter_dd and c > m: state = True
    elif state and (c < m or d > exit_dd): state = False
    out.append(state)
```

  - R6: for each day, the latest row with `available ≤ day` and the row before it in `end` order. ON ⇔ the latest growth > the previous one. `<NA>` until two figures are known.

- [ ] **Step 4: Run the tests and confirm they pass.** Run `.venv/bin/python -m pytest tests/test_leverage_rules.py -v`. Expected: PASS.

- [ ] **Step 5: Commit.**
```bash
git add src/leverage_rules.py tests/test_leverage_rules.py
git commit -m "feat(leverage): locked RAM entry/exit rules R1-R6, point-in-time"
```

---

### Task 3: Basket, legs and portfolio engine (`src/leverage_sim.py`)

**Files:**
- Create: `src/leverage_sim.py`
- Test: `tests/test_leverage_sim.py`

**Interfaces:**
- Produces:
  - `memory_basket(closes: dict[str, pd.Series], fx: pd.Series, krw: tuple[str, ...], start: str) -> pd.Series`: a level series (first value 1.0) built from the equal-weight daily returns of the members in USD. KRW members are divided by `fx`. Prices are forward-filled on the union of weekdays from `start`, before any return is taken.
  - `leg_returns(r: pd.Series, dff: pd.Series, leverage: float, fee_core: float, fee_lev: float, extra: float = 0.0, k: float = 1.0) -> pd.DataFrame`: columns `core, lev` (daily, decimals). `dff` is in percent, forward-filled.
  - `real_legs(core_close: pd.Series, lev_close: pd.Series) -> pd.DataFrame`: columns `core, lev`, daily pct change on common dates.
  - `stress_k(r_dram: pd.Series, r_basket: pd.Series, min_days: int = 60) -> float | None`: None if fewer than 60 common returns, otherwise `max(1, std ratio)`.
  - `observed_cost(ram: pd.Series, dram: pd.Series, dff: pd.Series, fee_lev: float, leverage: float = 2) -> dict`: keys `total, excess, se, weeks, start, end`. It uses weekly sums of `log1p(ram r)` minus `log1p(L·dram r)`, mean × 52, SE = std/√n × 52, and `excess = -total - (fee_lev + mean DFF/100)`. It is printed only, never used in the verdict.
  - `check_days(index: pd.DatetimeIndex, weekday: int | None) -> pd.DatetimeIndex`: `None` gives every day. Otherwise it gives, per calendar week, the last trading day whose `dayofweek ≤ weekday`; a week with no such day is skipped.
  - `run_rule(legs: pd.DataFrame, on: pd.Series, checks: pd.DatetimeIndex, size: float, cost_side: float = 0.0015, delay: int = 1) -> pd.DataFrame`
  - `run_fixed(legs: pd.DataFrame, weight: float, checks: pd.DatetimeIndex, cost_side: float = 0.0015, delay: int = 1) -> pd.DataFrame`
  - Both runs return columns `value` (starting at 1.0 before day 1's return), `w_lev`, `traded`.
  - `metrics(run: pd.DataFrame) -> dict[str, float]`: `cagr, max_dd, worst_12m, time_on, switches_py, avg_w_lev`
  - `cycles(level: pd.Series, drop: float = 0.40) -> list[tuple[pd.Timestamp, pd.Timestamp | None]]`
  - `anomalies(r: pd.Series, threshold: float = 0.25) -> pd.Series`: the days with |r| > threshold

- [ ] **Step 1: Write the failing tests** in `tests/test_leverage_sim.py`.

```python
def test_lev_leg_with_no_costs_compounds_L_times_daily():
    r = pd.Series([0.01, -0.02, 0.03], index=pd.bdate_range("2020-01-01", periods=3))
    legs = ls.leg_returns(r, pd.Series(0.0, index=r.index), 2, 0.0, 0.0)
    assert (1 + legs["lev"]).prod() == pytest.approx(np.prod(1 + 2 * r))

def test_lev_leg_pays_core_fee_L_times_plus_financing_and_its_fee():
    r = pd.Series(0.0, index=pd.bdate_range("2020-01-01", periods=252))
    legs = ls.leg_returns(r, pd.Series(4.0, index=r.index), 2, 0.0065, 0.0125, extra=0.17)
    assert legs["lev"].iloc[0] * 252 == pytest.approx(-(2 * 0.0065 + 0.04 + 0.0125 + 0.17))

def test_stress_keeps_the_mean_and_scales_the_std():
    r = _noise(1); legs = ls.leg_returns(r, _zero(r), 1, 0, 0, k=1.14)
    assert legs["core"].mean() == pytest.approx(r.mean()) and legs["core"].std() == pytest.approx(1.14 * r.std())

def test_basket_forward_fills_a_holiday_instead_of_dropping_it():
    # three 10-day series; 000660.KS has no bar on HOLIDAY (day 5); fx flat at 1000
    b = ls.memory_basket({"MU": mu, "000660.KS": hy_missing_one_day, "005930.KS": ss}, fx, ("000660.KS", "005930.KS"), mu.index[0].strftime("%Y-%m-%d"))
    assert b.isna().sum() == 0 and HOLIDAY in b.index
    r = b.pct_change()
    assert r[HOLIDAY] == pytest.approx((mu.pct_change()[HOLIDAY] + 0.0 + ss.pct_change()[HOLIDAY]) / 3)

def test_rule_run_trades_one_bar_after_the_check_and_floats_while_on():
    run = ls.run_rule(LEGS, on=ON_FROM_DAY_5, checks=LEGS.index, size=0.5, cost_side=0.0)
    assert run["w_lev"].iloc[5] == 0 and run["w_lev"].iloc[6] == 0.5          # decided day 5, filled day 6
    assert run["w_lev"].iloc[7] != 0.5                                       # drifts, no rebalance

def test_a_switch_costs_two_sides_of_the_moved_fraction():
    run = ls.run_rule(FLAT_LEGS, ON_FROM_DAY_5, FLAT_LEGS.index, size=0.5, cost_side=0.0015)
    assert run["value"].iloc[6] == pytest.approx(1 - 2 * 0.0015 * 0.5)

def test_fixed_run_rebalances_to_weight_on_check_days():
    run = ls.run_fixed(LEGS, 0.3, ls.check_days(LEGS.index, 4), cost_side=0.0)
    assert np.allclose(run["w_lev"].loc[_day_after_each_friday(LEGS)], 0.3)

def test_lev_leg_wipeout_floors_at_zero_never_negative():
    # bought at day 1's close (check day 0, delay 1); wiped out on day 2
    legs = pd.DataFrame({"core": [0, 0, -0.40, 0.01], "lev": [0, 0, -1.20, 0.03]},
                        index=pd.bdate_range("2020-01-01", periods=4))
    run = ls.run_fixed(legs, 0.5, legs.index[:1], cost_side=0.0)
    assert run["w_lev"].iloc[1] == 0.5 and run["w_lev"].iloc[2] == 0
    assert (run["value"] >= 0).all() and run["value"].iloc[2] == pytest.approx(0.5 * 0.60)

def test_check_on_last_bar_drops_the_pending_trade():
    run = ls.run_rule(LEGS, on=ON_ONLY_LAST_DAY, checks=LEGS.index, size=0.5)
    assert run["w_lev"].iloc[-1] == 0

def test_check_days_take_the_last_trading_day_up_to_the_weekday():
    idx = pd.bdate_range("2024-01-01", "2024-01-14").drop(pd.Timestamp("2024-01-05"))  # Friday holiday
    assert list(ls.check_days(idx, 4)) == [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-12")]

def test_cycles_run_peak_to_peak_after_40pct_falls():
    lvl = _path([100, 50, 120, 60, 130, 120])   # drops of 50% each time
    assert ls.cycles(lvl) == [(lvl.index[0], lvl.index[2]), (lvl.index[2], None)]

def test_observed_cost_recovers_a_known_drag():
    dram = _noise(3); ram = (1 + 2 * dram) * np.exp(-0.20 / 252) - 1
    out = ls.observed_cost(_px(ram), _px(dram), _flat_dff(dram, 0.0), fee_lev=0.0)
    assert out["total"] == pytest.approx(-0.20, abs=0.01)
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `.venv/bin/python -m pytest tests/test_leverage_sim.py -v`. Expected: FAIL, because the module doesn't exist.

- [ ] **Step 3: Implement `src/leverage_sim.py`.** Both runs share one engine over numpy arrays. The engine's timing is not fixed by the signatures, so implement exactly this:

```python
is_check = idx.isin(checks)                               # numpy mask, built once per run
w, V, pending, state = 0.0, 1.0, {}, False
for i, day in enumerate(idx):
    gc, gl = 1 + core[i], max(1 + lev[i], 0.0)          # a leg cannot go below zero
    grow = (1 - w) * gc + w * gl
    w = w * gl / grow if grow > 0 else 0.0
    V *= grow
    if i in pending:                                      # trade at this close
        tgt = pending.pop(i); moved = abs(tgt - w); V *= 1 - 2 * cost_side * moved; w = tgt
    if is_check[i] and i + delay < len(idx):              # decide now, fill `delay` bars later
        # run_rule: on[day] True and not state -> size, state=True; not True and state -> 0, state=False
        # run_fixed: always schedule `weight`
        pending[i + delay] = tgt
    record(V, w, traded)
```

  - After a wipeout, `run_fixed` buys the leg again at its next check. The simulated daily-reset leg keeps its returns, and no locked pair has a daily move that large: the basket's worst day is −22%, and KORU is real data. Say so in the docstring.
  - `metrics`: `time_on` is the share of days with `w_lev > 0`. `switches_py` is the number of traded days per year. `worst_12m` is the min of `value / value.shift(252) - 1`.

- [ ] **Step 4: Run the tests and confirm they pass.** Run `.venv/bin/python -m pytest tests/test_leverage_sim.py -v`. Expected: PASS.

- [ ] **Step 5: Commit.**
```bash
git add src/leverage_sim.py tests/test_leverage_sim.py
git commit -m "feat(leverage): basket, legs, switch engine, metrics, cycles"
```

---

### Task 4: Grid, comparators and verdict (`src/leverage_test.py`, pure part)

**Files:**
- Create: `src/leverage_test.py` (functions only; the CLI comes in Task 5)
- Test: `tests/test_leverage_test.py`

**Interfaces:**
- Consumes: `leverage_rules.rule_states`, `RuleParams`, `RULES`; `leverage_sim.run_rule`, `run_fixed`, `check_days`, `metrics`, `cycles`.
- Produces:
  - `@dataclass(frozen=True) class Pair: name: str; signal: pd.Series; legs: dict[str, pd.DataFrame]; leverage: float; carry: float; growth: pd.DataFrame | None = None`. `legs` is keyed by scenario: `"nominal/as-is"`, `"observed/as-is"`, `"nominal/stressed"`, `"observed/stressed"`, `"real"`.
  - `OFFSETS = (0, 1, 2, 3, 4)` (weekday checks) and `DAILY = None`
  - `scoring_start(states: pd.DataFrame, rules: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5")) -> pd.Timestamp | None`: the first day all the given columns are non-NA
  - `run_pair(pair: Pair, sizes: list[float], cost_side: float, delay: int, p: RuleParams, dff: pd.Series) -> pd.DataFrame`. It returns one row per scenario × rule × size × schedule, where `schedule` ∈ `{"mon","tue","wed","thu","fri","daily"}`. Columns: `pair, scenario, rule, size, schedule, start, end, cagr, cagr_hold, cagr_const, cagr_always, d_hold, d_const, max_dd, worst_12m, time_on, switches_py, avg_w_lev, status`. `status` is `"ok"` or `"insufficient history"`.
  - Comparators run on the same window and checks. `hold` is `run_fixed` at 0.0 (the core alone, never trades). `const` is `run_fixed` at `avg_w_lev` (the day-weighted mean of the rule's actual lev weight). `always` is `run_fixed` at `size`. `hold` and `always` don't depend on the rule, so run them once per pair × scenario × schedule (× size for `always`).
  - **Window start** = the later of the rule-set start and the first day both legs have a return. The rule-set start is `scoring_start(...)` over R1–R5, or R6's own first non-NA day. Signals are computed on their full history before the cut: H2's SOXX from 2001 and H3's EWY from 2000, while their legs start 2007-02 and 2013-04.
  - `cycle_table(pair: Pair, scenario: str, sizes: list[float], cost_side: float, delay: int, p: RuleParams, dff: pd.Series, drop: float = 0.40) -> pd.DataFrame`. One row per completed cycle fully inside the window × weekday schedule: `rule, size, schedule, cycle_start, cycle_end, ret_rule, ret_hold, ret_const, win`. Returns are cut from each schedule's continuous run. `win` = `ret_rule > ret_hold`, strictly.
  - `summarize(table: pd.DataFrame) -> pd.DataFrame`: per `pair, scenario, rule, size`, the median and min over the 5 weekday schedules of `d_hold` and `d_const`, plus the medians of the other metrics
  - `verdict(summary: pd.DataFrame, cycle_tab: pd.DataFrame) -> pd.DataFrame`: index `(rule, size)`, columns `status` ∈ `{"PASS","FAIL","UNPROVEN","INCOMPLETE"}` and `failed` (for example `"1,3"`). It applies spec §7:
    1. BASKET, all 4 scenarios: `d_hold_med > 0` and `d_const_med > 0`.
    2. BASKET nominal/as-is: the median over the 5 weekday schedules of the win share across completed cycles is ≥ 2/3.
    3. H1 observed/as-is passes both, and H2 real or H3 real passes both.
    4. BASKET nominal/as-is: `d_hold_min > 0`.
    - R6 has no criterion 3. If 1, 2 and 4 hold, its status is "UNPROVEN".
    - A criterion whose rows are missing or "insufficient history" gives "INCOMPLETE" and is named in `failed`.

- [ ] **Step 1: Write the failing tests** in `tests/test_leverage_test.py`, on synthetic pairs (about 1,500 bars of seeded walks; legs from `leverage_sim.leg_returns`).

```python
def test_const_runs_at_the_rules_average_lev_weight(monkeypatch):
    seen = []
    real = ls.run_fixed
    monkeypatch.setattr(ls, "run_fixed", lambda legs, w, *a, **k: (seen.append(w), real(legs, w, *a, **k))[1])
    t = lt.run_pair(PAIR, [0.5], 0.0, 1, lr.RuleParams(), DFF)
    row = t[(t.rule == "R1") & (t.schedule == "fri") & (t.scenario == "nominal/as-is")].iloc[0]
    assert 0 < row.avg_w_lev < 0.5 + 1e-9
    assert any(w == pytest.approx(row.avg_w_lev) for w in seen)   # const used exactly that weight
    assert 0.0 in seen and 0.5 in seen                             # hold and always ran too

def test_all_rules_share_one_scoring_start_except_r6():
    t = lt.run_pair(PAIR_WITH_GROWTH, [0.5], 0.0, 1, lr.RuleParams(), DFF)
    starts = t[t.rule != "R6"].groupby("rule").start.first()
    assert starts.nunique() == 1 and t[t.rule == "R6"].start.iloc[0] >= starts.iloc[0]

def test_window_starts_when_both_legs_exist_not_when_the_signal_is_ready():
    # signal 2000 bars, real legs only for the last 600 bars (like SOXX vs USD)
    t = lt.run_pair(PAIR_LONG_SIGNAL_SHORT_LEGS, [0.5], 0.0, 1, lr.RuleParams(), DFF)
    assert (t.start == LEG_FIRST_RETURN_DAY).all() and t[["cagr", "cagr_hold"]].notna().all().all()

def test_short_history_is_reported_not_raised():
    t = lt.run_pair(SHORT_PAIR_300_BARS, [0.5], 0.0, 1, lr.RuleParams(), DFF)
    assert (t.status == "insufficient history").all()

@pytest.mark.parametrize("broken,expected", [
    ("none", ("PASS", "")), ("basket_stressed_const", ("FAIL", "1")), ("cycles", ("FAIL", "2")),
    ("h1", ("FAIL", "3")), ("h2_and_h3", ("FAIL", "3")), ("one_offset", ("FAIL", "4")),
])
def test_verdict_names_the_failed_criterion(broken, expected):
    summary, cyc = _synthetic_results(broken)      # hand-built frames in the summarize() shape
    v = lt.verdict(summary, cyc).loc[("R1", 0.5)]
    assert (v.status, v.failed) == expected

def test_r6_without_holdouts_is_unproven_when_basket_passes():
    summary, cyc = _synthetic_results("none", rule="R6", holdouts=False)
    assert lt.verdict(summary, cyc).loc[("R6", 0.5)].status == "UNPROVEN"
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `.venv/bin/python -m pytest tests/test_leverage_test.py -v`. Expected: FAIL, because the module doesn't exist.

- [ ] **Step 3: Implement the functions.** Compute rule states once per pair and size: `exposure = 1 + size·(L−1)`, `carry = pair.carry`. Only the legs change across scenarios. The pair × scenario × rule × size × schedule grid should run in under 3 minutes on 6,000 bars, so keep the engine on numpy arrays.

- [ ] **Step 4: Run the tests and confirm they pass.** Run `.venv/bin/python -m pytest tests/test_leverage_test.py -v`. Expected: PASS.

- [ ] **Step 5: Commit.**
```bash
git add src/leverage_test.py tests/test_leverage_test.py
git commit -m "feat(leverage): rule grid, same-exposure comparator, spec verdict"
```

---

### Task 5: Report, today line, CLI, config, Makefile, docs

**Files:**
- Modify: `src/leverage_test.py` (add `today_snapshot`, `report_md`, `__main__`)
- Modify: `config/run.yaml` (append the `leverage_test:` block below)
- Modify: `Makefile` (`.PHONY` plus the target after `rule-replay`)
- Modify: `AGENTS.md` (Commands block line plus a "Where things go" bullet), `docs/AI_PLAYBOOK.md` §1 table row, `README.md` (file-map row and command line). Follow the `rule_replay` rows' wording style.
- Test: `tests/test_leverage_test.py`

**Interfaces:**
- Consumes: Tasks 1–4; `collect._download`, `collect.completed_closes`, `fred.fetch_fred_series`, `xbrl.load_company_facts`, `xbrl.company_quarterly_revenue`, `xbrl.company_revenue_growth`, `runmeta.run_meta`, `runmeta.write_sidecar`, `digest.frame_md`, `etf_universe.RUN_CONFIG`.
- Produces:
  - `today_snapshot(signal: pd.Series, dff: pd.Series, growth: pd.DataFrame | None, sizes: list[float], leverage: float, carry: float, p: RuleParams, dram: pd.Series | None = None) -> pd.DataFrame`. Rows are `R1, R2@0.25, R2@0.5, R2@1.0, R3@…, R4, R5, R6`, plus `R1 (DRAM)` when DRAM has ≥ 200 bars, or else a row reading `"no SMA200 yet (<n> bars)"`. Columns are `state` (`ON`/`OFF`/`n/a`) and `inputs`, a short text giving the gap to the SMA200, σ̂ against the R2 threshold, the drawdown from the 252-bar high, the 12-1 return, and Micron's last two growth figures with their dates.
  - `report_md(meta: dict, today: pd.DataFrame, verdict: pd.DataFrame, summary: pd.DataFrame, cycle_tab: pd.DataFrame, anomalies: dict[str, pd.Series]) -> str`

`config/run.yaml` block, values copied from the spec. Look up the H2/H3 fees once from each issuer's page or yfinance `netExpenseRatio`, and write them as decimals with a comment naming the source and date:

```yaml
# make leverage-test: RAM-style leveraged sleeve beside a held core. Values LOCKED by the owner's
# approval of docs/superpowers/specs/2026-11-15-ram-timing-test-design.md - never tune them to a result.
leverage_test:
  sizes: [0.25, 0.5, 1.0]
  cost_per_side: 0.0015
  delay: 1
  observed_extra_cost: 0.17      # frozen 2026-11-15: RAM vs 2x DRAM, weekly log, 2026-06-24..11-13, t -4.3
  cycle_drop: 0.40
  anomaly_abs_return: 0.25
  basket: {members: [MU, 000660.KS, 005930.KS], krw: [000660.KS, 005930.KS], fx: KRW=X, start: "2003-12-01"}
  rules: {sma_window: 200, vol_window: 21, mu_min_bars: 756, dip_enter: -0.40, dip_exit: -0.10,
          dip_high_window: 252, dip_sma: 50, mom_lookback: 252, mom_skip: 21, r6_cik: 723125}
  pairs:
    BASKET: {signal: basket, leverage: 2, fee_core: 0.0065, fee_lev: 0.0125,
             scenarios: [nominal/as-is, observed/as-is, nominal/stressed, observed/stressed]}
    H1:     {signal: MU, end: "2003-11-30", leverage: 2, fee_core: 0.0065, fee_lev: 0.0125,
             scenarios: [nominal/as-is, observed/as-is]}
    H2:     {signal: SOXX, lev: USD, leverage: 2, fee_core: <SOXX>, fee_lev: <USD>, scenarios: [real]}
    H3:     {signal: EWY, lev: KORU, leverage: 3, fee_core: <EWY>, fee_lev: <KORU>, scenarios: [real]}
  live: {core: DRAM, lev: RAM}
```

- [ ] **Step 1: Write the failing tests.**

```python
def test_report_has_every_section_in_spec_order():
    md = lt.report_md(META, TODAY, VERDICT, SUMMARY, CYCLES, {"BASKET": ANOM})
    heads = [l for l in md.splitlines() if l.startswith("## ")]
    assert heads == ["## Today", "## Verdict", "## Full table", "## By memory cycle", "## Read before quoting"]
    assert "อดีตภายใต้กฎที่ล็อก ไม่ใช่คำพยากรณ์" in md
    assert "observed_extra_cost 0.17 (frozen)" in md and "latest measured" in md
    assert "6 rules × 3 sizes = 18" in md
    for caveat in ("survivorship", "R4 values are the spec author's", "R6", "few cycles"):
        assert caveat in md

def test_report_lists_anomalous_days_instead_of_dropping_them():
    md = lt.report_md(META, TODAY, VERDICT, SUMMARY, CYCLES, {"BASKET": pd.Series([0.31], index=[pd.Timestamp("2008-10-30")])})
    assert "2008-10-30" in md

def test_today_marks_dram_sma200_missing_until_200_bars():
    snap = lt.today_snapshot(SIG, DFF, None, [0.5], 2, 0.019, lr.RuleParams(), dram=SIG.iloc[-157:])
    assert snap.loc["R1 (DRAM)", "state"] == "n/a" and "157" in snap.loc["R1 (DRAM)", "inputs"]

def test_run_yaml_block_holds_the_locked_values():
    cfg = RUN_CONFIG["leverage_test"]
    assert cfg["sizes"] == [0.25, 0.5, 1.0] and cfg["observed_extra_cost"] == 0.17
    assert cfg["rules"]["dip_enter"] == -0.40 and cfg["cost_per_side"] == 0.0015
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `.venv/bin/python -m pytest tests/test_leverage_test.py -k "report or today or yaml" -v`. Expected: FAIL.

- [ ] **Step 3: Implement it.**
  - Build the `Pair`s from `pairs:`.
    - `signal: basket` uses `memory_basket`; any other signal is that ticker's close, cut at `end` when one is given.
    - A pair with `lev:` gets `real_legs(core close, lev close)` under `real`.
    - A pair without it gets `leg_returns` per scenario: `observed` adds `extra = observed_extra_cost`, and `stressed` passes `k`.
    - `carry = fee_core + fee_lev / (leverage − 1)`. Only BASKET gets `growth`.
  - `report_md`: the header is the data date, the frozen and latest-measured observed cost (with weeks and SE), k, and the anomaly days per series. Then come the sections, in the order the test lists.
  - `__main__` arguments: `--as-of` (`ta.iso_date`), `--refresh` (passes `use_cache=False`), `--stem` (default `data/leverage_test`, or `data/leverage_test_asof_<date>` with `--as-of`).
  - Fetch every ticker in one `collect._download(..., "max")` call, through `completed_closes`.
  - DFF comes from `fred.fetch_fred_series("DFF", as_of=...)`.
  - R6 growth: if `load_company_facts` returns None, R6 is reported as "skipped: no SEC_EDGAR_CONTACT".
  - If `stress_k` gives None, the stressed scenarios are skipped and the verdict shows INCOMPLETE for criterion 1.
  - Write `.md` and `.csv` (the full table), plus a `runmeta` sidecar, then print the md.

- [ ] **Step 4: Add the Makefile target.** Add `leverage-test` to `.PHONY`, then add:
```make
leverage-test: ## RAM-style leveraged sleeve: locked entry/exit rules vs holding the core -> data/leverage_test.md (ARGS="--as-of 2026-06-30")
	$(PY) src/leverage_test.py $(ARGS)
```

- [ ] **Step 5: Run the tests and the full check, and confirm both pass.** Run `.venv/bin/python -m pytest tests/test_leverage_test.py -v && make check`. Expected: PASS. If `make check` fails only in files this plan never touched, report it and leave them alone.

- [ ] **Step 6: Commit.**
```bash
git add src/leverage_test.py tests/test_leverage_test.py config/run.yaml Makefile AGENTS.md docs/AI_PLAYBOOK.md README.md
git commit -m "feat(leverage): make leverage-test report, today line, docs"
```

---

### Task 6: First real-data run and sanity check

This runs only after Tasks 1–5 are merged on the branch. The owner approved the spec on 2026-11-15, which locks the criteria.

**Files:** none are committed (`data/` is git-ignored).

- [ ] **Step 1: Run it.** Run `make leverage-test`. Expected: it finishes in under 5 minutes and writes `data/leverage_test.md`, `.csv` and `.csv.meta.json`.
- [ ] **Step 2: Check the numbers against the spec's recon.**
  - BASKET runs from 2003-12. The scoring start is about 2006-12. H1 runs 1984-06 → 2003-11. H2 starts 2007-02 and H3 2013-04.
  - k is about 1.1. The latest measured observed cost totals about −0.22/yr over about 21 weeks.
  - In the recon (2003-12 onward, flat 3% financing), BASKET hold had a CAGR of about 0.25 and the 2x leg a max DD of about −0.98. The scored window starts about 2006-12 and uses actual DFF, so a gap of a few points is expected. Before calling a larger gap a bug, recompute the anchor on the same window, for example with `leverage_sim.metrics` on the hold run.
  - 2008-10-30 is listed among the anomalies.
- [ ] **Step 3: Check that it is point-in-time.** Run `make leverage-test ARGS="--as-of 2026-06-30"`. Expected: it writes `data/leverage_test_asof_2026-06-30.md`, and the observed-cost line reads n/a, because RAM did not exist yet.
- [ ] **Step 4: Report to the owner in Thai.** Give the verdict table first, then the "today" line, then the limits from "Read before quoting". Change no rule, value or criterion after seeing the result.
