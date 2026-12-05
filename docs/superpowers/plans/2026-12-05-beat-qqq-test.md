# Beat-QQQ Procedure Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `make beat-qqq-test ARGS="--stage design|confirm|etf"` tests 43 locked portfolio procedures for a lump + monthly DCA, 1x-only investor and writes a PASS / FAIL / UNPROVEN verdict per procedure, plus ETF-stage facts on the owner's current plan, to `data/beat_qqq_test_<stage>.md`.

**Architecture:** `kfrench.py` loads the Ken French zips. `beat_qqq_data.py` turns daily total-return series into a "bed": fill-date levels, a `SignalPanel` of point-in-time signals, eligibility masks and costs, for each stage. `beat_qqq_rules.py` holds the 43 configurations. Each one is a vectorized `decide()` over all live cohorts. `beat_qqq_sim.py` runs every cohort at once, one calendar month at a time. `beat_qqq_stats.py` holds the inference. `beat_qqq_test.py` is the CLI: stages, verdicts, report, trial ledger and spec lock.

**Tech Stack:** Python 3.13 (`.venv`), numpy, pandas, yfinance through `collect._download`, FRED through `fred.fetch_fred_series`, FMP through `fmp.get`, pytest, ruff, pyright. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-05-beat-qqq-procedure-test-design.md` (Thai, approved and committed 2026-12-05 as `0a9cde0`, blob `765d8af3bdb39fe0a6f25429dac7134172dbac54`). Read it before any task. Every value below comes from it and is locked. §n refers to its sections.

## Global Constraints

- **Running Python:** only through `.venv/bin/python` or `make`.
- **End of every task:** `make check` must pass. Run ruff only on the files you changed.
- **Worktree:** another session uses the main checkout, so work in a worktree on the existing branch:
  - `git worktree add ../portfolio-management-beat-qqq feat/beat-qqq-test`
  - Symlink `.venv`, `.env` and `data/.cache` from the main checkout into it. The Ken French zips are already in `data/.cache/kfrench/2026-12-05/` with `SHA256SUMS`.
- **Spec lock:** `SPEC_BLOB_SHA = "765d8af3bdb39fe0a6f25429dac7134172dbac54"` goes into `beat_qqq_test.py`. Never edit the spec file.
- **Confirmation data is sealed.** Until Task 10 is committed, no code, test or ad-hoc script may compute any portfolio, benchmark or rule outcome whose cohort start falls in 1932–1984.
  - Loading and validating those files is allowed (Task 2). Results are not.
  - Unit tests use synthetic data only.
- **Locked values:** put them in `config/run.yaml` under a new `beat_qqq_test:` block, commented `# locked by spec 765d8af — never tune` (Task 3). Code reads them from there; no inline literals.
  - `lump: 0.20`, `months_contrib: 60`, `horizons: [60, 84]`, `min_firms: 10`
  - `cost_per_side: [[null, "1975-04-30", 0.0050], ["1975-05-01", "1998-12-31", 0.0025], ["1999-01-01", null, 0.0015]]`, `cost_mult_stress: 2.0`
  - `er_sleeve: 0.0040`, `er_bench: 0.0020`, `ndx_yield: 0.01`, `ndx_yield_sens: [0.0, 0.02]`, `qqq_er: 0.0020`, `qqq_splice: "1999-03-10"`
  - `design: {first_start: "1985-11", outcome_end: "2026-09"}`, `confirm: {first_start: "1932-01", last_start: "1978-01", outcome_end: "1984-12"}`
  - `flex: {trigger: -0.25, recover: -0.10, trail_months: 12}`
  - `boot: {output_B: 9999, input_B: 1000, cohort_B: 2000, cohort_block: 60, blocks: ["pw", 12, 24, 60], seed: 20261205}`
  - `stepm_alpha: 0.10`, `spa_max_p: 0.20`, `pbo: {S: 8, S_sens: 16, embargo: 12, max: 0.5}`, `dsr: {min: 0.5, strong: 0.95, m_floor: 100}`, `carry_max: 2`, `alpha: 0.05`
  - `episode: {dd: -0.20, max_after_trough: 36}`, `concentration: {block: 60, max_share: 0.50}`, `placebo_n: 1000`, `whd_tax: 0.15`
  - `etf_universe` (U1, U2), `named` (H1–H4) and `dram_stress`, as in Task 11
- **Calendar windows:** "252 days" means 365 calendar days, "126 days" means 182 calendar days, and annualizing uses the real trading-day count of that year (§1; the daily files have Saturdays through 1952).
- **Facts only:** no ranking or target weight for today is printed (`prior.py` is the one ranking place). The report gives facts and verdicts.
- **Type hints and style:** `from __future__ import annotations`, type hints on public functions, and functions over about 60 lines split into named steps.

## Review Focus

1. **A held industry stops reporting mid-window.** Its daily value turns −99.99 when its firm count reaches 0. The position moves to RF at its last valid level on the next fill. No NaN reaches wealth. Test is in Task 4.
2. **A cohort whose 84 months run past the stage's last outcome month.** It is excluded, and the report prints the count. It is never truncated silently. Test is in Task 4.
3. **The QQQ-proxy splice on 1999-03-10.** The proxy is continuous: no level jump, and the splice day's return equals QQQ's. Test is in Task 3.
4. **The strategy holds exactly the benchmark** (A06 while in trend, A13's core month). W_k equals W_B, and that counts as not beating. The p-value code does not divide by a zero variance. Test is in Task 7.
5. **`--stage confirm` run a second time, or with edited code.** It refuses unless `--rerun` is given. A rerun appends a ledger row marked `rerun` and puts a header in the report. Test is in Task 10.

---

### Task 1: Ken French loader (`src/kfrench.py`)

**Files:**
- Create: `src/kfrench.py`
- Test: `tests/test_kfrench.py`

**Interfaces:**
- Produces:
  - `KF_URL`, `KF_FILES: tuple[str, ...]` (the 13 names in spec §ข้อเท็จจริง), `KF_ROOT = _ROOT / "data" / ".cache" / "kfrench"`
  - `read_section(zip_path: Path, title: str, *, scale: float = 0.01) -> pd.DataFrame`: index is month-end `Timestamp` for YYYYMM rows and the date for YYYYMMDD rows; column names stripped; −99.99 and −999 become NaN before scaling
  - `@dataclass(frozen=True) class KFData` with DataFrames `ind49_d, ind49_m, ind49_m_xd, firms49_m, size49_m, ind10_d, ind10_m, ind10_m_xd, firms10_m, p6_d, p6_m, p6_m_xd, ff_d, ff_m` (returns as decimals; firms and size with `scale=1`; `ff_*` columns `Mkt-RF`, `RF`)
  - `load(vdir: Path) -> KFData`; `sha256s(vdir: Path) -> dict[str, str]`; `latest_vintage(root: Path = KF_ROOT) -> Path`, which raises `FileNotFoundError` naming `--download`; `download(vintage: str, root: Path = KF_ROOT) -> Path`, which writes `SHA256SUMS`

- [ ] **Step 1: Write failing tests.** Build a tiny zip in `tmp_path` with three stacked sections. The tests are `test_read_section_splits_stacked_tables_and_scales`, `test_missing_codes_become_nan`, `test_annual_rows_do_not_leak_into_monthly` and `test_daily_dates_parse`.
  - `"Average Value Weighted Returns -- Monthly"` rows `192607,   1.44, -99.99` and `192608, 2.00, -999`
  - an `Annual` section with row `1927, 5.0, 6.0`
  - `"Number of Firms in Portfolios"` with row `192607, 12, 3`
  - a daily file with `19260701, 0.5, 1.0`

```python
df = kfrench.read_section(z, "Average Value Weighted Returns -- Monthly")
assert df.index[0] == pd.Timestamp("1926-07-31") and df.iloc[0, 0] == pytest.approx(0.0144)
assert np.isnan(df.iloc[0, 1]) and np.isnan(df.iloc[1, 1]) and len(df) == 2
assert kfrench.read_section(z, "Number of Firms in Portfolios", scale=1).iloc[0, 0] == 12
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_kfrench.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the interfaces. A section ends at the first line that is not `^\s*\d{6,8}\s*,`; that stops it at the annual and next-title lines. `load` maps each `KFData` field to its zip and title. `download` uses `urllib.request` and is never called by tests.
- [ ] **Step 4: Run** the tests. Expected: PASS. Then run `.venv/bin/python -c "import sys; sys.path[:0]=['src','config']; import kfrench; d=kfrench.load(kfrench.latest_vintage()); print(d.ind49_d.shape, d.ff_m.columns.tolist())"`. Expected: `(26338, 49)` or near it, and `['Mkt-RF', 'SMB', 'HML', 'RF']`.
- [ ] **Step 5: Commit** `feat(kfrench): Ken French zip loader with section parser`.

### Task 2: Data gate (`src/beat_qqq_data.py`, part 1)

**Files:**
- Create: `src/beat_qqq_data.py`
- Modify: `config/run.yaml` (add `NASDAQ100: 1` and `DEXTHUS: 1` to `fred_release_lag_bdays`)
- Test: `tests/test_beat_qqq_data.py`

**Interfaces:**
- Consumes: `KFData`
- Produces:
  - `class DataGateError(RuntimeError)`
  - `compound_monthly(daily: pd.DataFrame) -> pd.DataFrame`
  - `gate(kf: KFData, *, ndx: pd.Series, ndx_second: pd.Series, qqq: pd.Series, qqq_second: pd.Series | None) -> list[str]`. It raises `DataGateError` on any abort rule of spec §1 and returns the warning lines.

- [ ] **Step 1: Write failing tests:**
  - `test_gate_aborts_on_non_positive_level`
  - `test_gate_aborts_when_a_month_differs_more_than_2pp`
  - `test_gate_aborts_when_over_2pct_of_months_differ_over_25bp`
  - `test_gate_passes_small_noise_and_reports_distribution`
  - `test_gate_aborts_on_second_source_gap_over_50bp`
  - `test_gate_warns_on_daily_move_over_40pct_without_abort`

  Monthly from daily is compared only where firms ≥ `min_firms`. Example: a fixture with 100 eligible industry-months, 3 of them off by 0.30pp, must raise (3% > 2%).
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** Compare price with price for the second source: `^NDX` against FRED `NASDAQ100`, and QQQ adjusted against FMP `historical-price-eod/dividend-adjusted`, on monthly returns over common months. `qqq_second=None`, when FMP has no key, is a warning, not an abort. The FRED RF source change at 2024-06 is a warning line.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat(beat_qqq): data gate for Ken French and benchmark series`.

### Task 3: Beds and signals (`src/beat_qqq_data.py`, part 2)

**Files:**
- Modify: `src/beat_qqq_data.py`, `config/run.yaml` (the `beat_qqq_test:` block, without `etf_universe` and `named`, which Task 11 adds)
- Test: `tests/test_beat_qqq_data.py`

**Interfaces:**
- Produces:
  - `levels(daily_ret: pd.DataFrame) -> pd.DataFrame`: total-return level; NaN before the first valid value; after the last valid value the level holds flat and a `dead` mask marks it
  - `fill_dates(days: pd.DatetimeIndex) -> pd.Series`: month-end → first trading day after that month-end
  - `cost_per_side(dates: pd.DatetimeIndex, cfg: dict, mult: float = 1.0) -> np.ndarray`
  - `net_of_er(daily_ret: pd.DataFrame, er: float) -> pd.DataFrame`: subtracts `er` spread over the year's actual trading-day count
  - `qqq_proxy(ndx: pd.Series, qqq: pd.Series, *, y: float, er: float, splice: str) -> pd.Series`: daily total-return level, `ndx_ret + y/n_days − er/n_days` before the splice and QQQ's adjusted return from the splice day on
  - `@dataclass(frozen=True) class SignalPanel` with `assets: tuple[str, ...]`, `month_ends: pd.DatetimeIndex` (T), and numpy (T × N) arrays:
    - `fill_level` (levels at the fill after each month-end); `month_ret` (fill-to-fill, NaN where dead)
    - `me_level` (month-end level); `hi365` (max daily level over the 365 calendar days to t); `rv_month` (variance of daily returns inside month t); `vol182` (annualized SD of daily returns over the 182 days to t)
    - `firms` (month-end firm count; `inf` for non-industry assets); `alive`
  - Methods: `trailing(t: int, a: int, b: int) -> np.ndarray` (return from month-end t−a to t−b), `sma(t: int, n: int) -> np.ndarray` (on `me_level`), `eligible(t: int, lookback: int, min_firms: int) -> np.ndarray[bool]`
  - `build_signal_panel(daily_ret: pd.DataFrame, firms_m: pd.DataFrame | None, month_ends: pd.DatetimeIndex) -> SignalPanel`
  - `@dataclass(frozen=True) class Bed` with `panel: SignalPanel`, `universes: dict[str, np.ndarray]` (column indices for `"kf49"`, `"kf10"`, `"u1"`, `"u2"`), `col: dict[str, int]` (`"B"`, `"M"`, `"RF"`, and in confirm also `"B1"`), `benchmarks: tuple[str, ...]`, `costs: np.ndarray` (T), `starts: np.ndarray` (indices of allowed cohort starts), `last_outcome: int`
  - `build_design_bed(kf: KFData, closes: Mapping[str, pd.Series], cfg: dict) -> Bed`
    - assets: KF49 and KF10 net of `er_sleeve`; B = `qqq_proxy` (no extra ER); M = KF market net of `er_bench`; RF
    - B's signal history before 1985-10 is `^IXIC`, used in `me_level`/`hi365`/`rv_month`/`vol182` only; `fill_level` and `month_ret` stay NaN before 1985-10-01
  - `build_confirm_bed(kf: KFData, cfg: dict) -> Bed`: B = KF `BIG LoBM` net of `er_bench` (the asset rules hold and benchmark B2); B1 = KF VW market net of `er_bench`; M = B1; benchmarks `("B1", "B")`

- [ ] **Step 1: Write failing tests:**
  - `test_fill_dates_skip_holidays_and_weekends`: 2020-12-31 → 2021-01-04 when Jan 1 and the weekend are absent
  - `test_hi365_uses_calendar_days_not_rows`: a series with Saturday rows gives the same `hi365` as without them
  - `test_signal_panel_has_no_lookahead`: build twice, the second time with all daily returns after month-end t multiplied by 3; every field at rows ≤ t must be identical
  - `test_eligible_needs_full_lookback_and_min_firms`
  - `test_qqq_proxy_continuous_at_splice` (Review Focus 3): there is no jump, and the return on the splice day equals QQQ's
  - `test_qqq_proxy_adds_yield_minus_er_before_splice`: over 252 flat NDX days, growth equals `(1 + (0.01 − 0.002)/252)**252`
  - `test_cost_schedule_steps_on_locked_dates`: 1975-04-30 → 0.005, 1975-05-01 → 0.0025, 1999-01-01 → 0.0015
  - `test_dead_asset_month_ret_is_nan_after_last_valid`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** Build `hi365`, `vol182` and `rv_month` with pandas time-based rolling (`"365D"`, `"182D"`) on daily levels and returns, then sample them at month-ends. Allowed starts:
  - design: from `design.first_start` while the start plus 84 months ≤ `last_outcome`
  - confirm: from `first_start` to `last_start` with outcomes ≤ 1984-12
- [ ] **Step 4: Run** them. Expected: PASS. On real data, print `len(bed.starts)` for design and confirm (expect about 407 and 553), plus shapes. Print nothing else for confirm.
- [ ] **Step 5: Commit** `feat(beat_qqq): beds, QQQ proxy and point-in-time signal panel`.

### Task 4: Cohort engine (`src/beat_qqq_sim.py`)

**Files:**
- Create: `src/beat_qqq_sim.py`
- Test: `tests/test_beat_qqq_sim.py`

**Interfaces:**
- Consumes: `Bed`, `SignalPanel`
- Produces:
  - `@dataclass class Decision`:
    - `target: np.ndarray | None` (C × N weights, rows sum to 1, or None meaning no rebalance)
    - `contrib: np.ndarray | None` (C × N weights for the month's cash, used when `target` is None)
    - `buy_only: np.ndarray | None` (C bool: reach `target` with cash only, the cash-flow deficit rule of `growth_replay._contribute_cashflow`; never sell)
  - `class Rule(Protocol)` with `name: str`, `universe: str`, `path_dependent: bool`, `lookback: int`, and `decide(self, t: int, bed: Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict) -> Decision`. `held` is C × N dollar values before this month's cash.
  - `@dataclass class SimResult` with `wealth: np.ndarray` (C × 85, at fills, ages 0..84), `cohort_ret: np.ndarray` (C × 84, monthly portfolio return net of costs), `turnover: np.ndarray` (C), `starts: np.ndarray`
  - `simulate(rule: Rule, bed: Bed, *, starts: np.ndarray | None = None, cost_mult: float = 1.0, contrib: np.ndarray | None = None, asset_ret: np.ndarray | None = None) -> SimResult`. `contrib` overrides the per-age cash schedule (length 84); the default is `0.20 + 0.80/60` at age 0, `0.80/60` at ages 1..59, then 0. `asset_ret` replaces `panel.month_ret`; it is used by the input bootstrap and the Task 11 stresses.
  - `flex_exit(w_k: np.ndarray, w_b: np.ndarray, trigger: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: wealth of both arms at the same exit age τ per cohort, plus τ. `trigger` is the wealth path that decides τ. A cohort without 24 months after month 60 is returned as NaN.

- [ ] **Step 1: Write failing tests** (synthetic beds with two or three assets):
  - `test_cash_schedule_sums_to_one`
  - `test_single_asset_matches_closed_form_dca`: wealth equals `Σ c_j·Π(1+r)` minus costs
  - `test_costs_charged_on_buys_and_sells_per_side`
  - `test_buy_only_never_sells`
  - `test_dead_asset_moves_to_rf` (Review Focus 1)
  - `test_cohorts_past_last_outcome_are_excluded_and_counted` (Review Focus 2)
  - `test_fast_path_equals_full_path_for_path_independent_rule`: within 1e-9 when costs are 0
  - `test_flex_exit_values_both_arms_on_same_date`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** Loop over calendar months. Keep C × N holdings for live cohorts. At each fill:
  1. add the cash
  2. apply the `Decision`, charging `costs[t] · cost_mult · |trades|`
  3. grow by `month_ret[t]`. A dead asset's value goes to the `RF` column at the next fill.

  `path_dependent=False` uses the fast path: one unit portfolio's monthly net return series, then DCA through it, charging cost on each contribution.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat(beat_qqq): vectorized cohort engine with same-date flexible exit`.

### Task 5: Rules, part 1 (`src/beat_qqq_rules.py`)

**Files:**
- Create: `src/beat_qqq_rules.py`
- Test: `tests/test_beat_qqq_rules.py`

**Interfaces:**
- Consumes: `Rule`, `Decision`, `Bed`
- Produces:
  - rule classes for A00, A02 (+v1), A03 (+v1, v2), A05, A06 (+v1), A07 (+v1), A09, A10, A11 (+v1), A12 (+v1), A14 (a–d), exactly as specified in spec appendix ก
  - helpers `top_frac(scores: np.ndarray, mask: np.ndarray, frac: float) -> np.ndarray` (count `max(1, round(frac·n_eligible))`) and `top_n(...)`

- [ ] **Step 1: Write failing tests.** Each one gives a hand-made `SignalPanel` with known trailing returns:
  - `test_a02_uses_months_t11_to_t1_and_top_tercile`: an industry that jumps only in month t is not picked
  - `test_a03_faber_score_is_mean_of_1_3_6_9_12`
  - `test_a05_goes_to_rf_when_b_12m_below_tbill`
  - `test_a06_rf_below_sma10`
  - `test_a07_position_is_base_times_positive_signals_over_3`
  - `test_a09_weight_capped_at_one_and_c_uses_only_past`: changing future RV leaves c_t unchanged
  - `test_a10_scale_min_12pct_over_vol182_capped_one_rest_in_b`
  - `test_a11_lowest_quintile_by_60m_sd`
  - `test_a12_cashflow_buys_most_underweight_first`
  - `test_a14_four_methods_differ_only_in_maintenance`
  - `test_top_frac_rounds_and_floors_at_one`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** Every rule reads `bed.panel` at rows ≤ t only, and selects within `bed.universes[self.universe]` masked by `eligible(t, self.lookback, min_firms)`.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat(beat_qqq): rules A00 A02 A03 A05-A07 A09-A12 A14`.

### Task 6: Rules, part 2 and the registry

**Files:**
- Modify: `src/beat_qqq_rules.py`
- Test: `tests/test_beat_qqq_rules.py`

**Interfaces:**
- Produces:
  - A01 (+v1, v2), A04 (+v1), A08 (+v1), A13 (+v1, v2, v3), A15 (+v1, v2), A16 (+v1), A17 (i, ii, iii), and A18 on A01, A03, A08 and A17(ii)
  - `CONFIGS: dict[str, Rule]`, whose keys are like `"A01"`, `"A01_v1"`, `"A14_c"`, `"A17_ii"`, `"A18_on_A01"`, giving 43 entries without A00
  - `NULL_RULE: Rule` (A00), kept out of `CONFIGS`

- [ ] **Step 1: Write failing tests:**
  - `test_registry_has_exactly_43_configs_plus_null`
  - `test_a01_age_aware_target_is_mean_of_six_cohorts_from_t0`: target = ⅙ Σ_{k=0..5} EW(top at max(t−k, t0))
  - `test_a01_v1_skips_last_month`
  - `test_a08_ratio_is_me_level_over_hi365`
  - `test_a04_hedge_moves_all_to_rf_and_holds_contributions_there`
  - `test_a13_rebalances_only_on_annual_check_beyond_5pp`
  - `test_a15_contributions_buy_bottom_quartile_and_never_sell`
  - `test_a17_selects_top4_by_60m_at_t0_and_keeps_them`
  - `test_a17_deep_dip_sends_whole_contribution_to_deepest_below_minus25`
  - `test_a17_iii_cap_blocks_sleeve_over_target_plus_15pp`
  - `test_a18_flags_after_all_three_runup_conditions_and_never_rebuys`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** Rules that depend on `t0` or holdings set `path_dependent=True`. A17 stores its t0 selection per cohort in `memo`.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat(beat_qqq): rules A01 A04 A08 A13 A15-A18 and the 43-config registry`.

### Task 7: Statistics, part 1 (`src/beat_qqq_stats.py`)

**Files:**
- Create: `src/beat_qqq_stats.py`
- Test: `tests/test_beat_qqq_stats.py`

**Interfaces:**
- Produces:
  - `endpoints(w_k: np.ndarray, w_b: np.ndarray) -> dict[str, float]`:
    - `E1 = ln(median w_k) − ln(median w_b)`
    - `E2 = mean(w_k > w_b·(1+1e−9)) − 0.5`
    - also `p10_ratio`, `p_ratio_gt_110`, `p_ratio_lt_080`, `median_w`
  - `scorecard(res_k: SimResult, res_b: SimResult) -> dict[str, float]`: TWR max DD, max cost-basis loss, relative-path max DD and longest trailing months, P(trail > 20% at any month-end), turnover
  - `calendar_series(res_k: SimResult, res_b: SimResult, h: int, T: int) -> np.ndarray`: C series (length T, NaN where no live cohort) with weights `w_j = 0.2 + 0.8·min(j+1, 60)/60`, and `w_j = 1` for 60 ≤ j < 84
  - `stationary_indices(T: int, mean_block: float, rng: np.random.Generator) -> np.ndarray`; `politis_white(x: np.ndarray) -> float`
  - `output_pvalues(C: np.ndarray, blocks: Sequence[float], B: int, seed: int) -> np.ndarray`: K × len(blocks), one-sided p for mean > 0, studentized, recentered on the log mean
  - `cohort_block_ci(w_k, w_b, block: int, B: int, seed: int) -> dict`: 90% CIs of E1 and E2 and `n_eff = p̂(1−p̂)/Var_boot(p̂)`
  - `hac_se(d: np.ndarray, lag: int, kind: str) -> float`

- [ ] **Step 1: Write failing tests:**
  - `test_e2_counts_ties_as_not_beating` (Review Focus 4)
  - `test_output_pvalues_near_uniform_under_null`: mean p of 200 null series in [0.4, 0.6]
  - `test_output_pvalues_small_for_strong_drift`
  - `test_zero_variance_column_gets_p_one_not_nan` (Review Focus 4)
  - `test_recentering_uses_log_mean`
  - `test_calendar_weights_follow_schedule`
  - `test_cohort_block_n_eff_below_window_count_for_overlap`
  - `test_politis_white_positive_and_finite`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement** with numpy only (`statistics.NormalDist` where Φ is needed). Stationary bootstrap uses a geometric block length with mean L and circular wrap. The `"pw"` grid entry is `max(politis_white, 3)`.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat(beat_qqq): endpoints, calendar-time series and bootstraps`.

### Task 8: Statistics, part 2

**Files:**
- Modify: `src/beat_qqq_stats.py`
- Test: `tests/test_beat_qqq_stats.py`

**Interfaces:**
- Produces:
  - `stepm(C: np.ndarray, alpha: float, B: int, block: float, seed: int) -> np.ndarray[bool]` (Romano–Wolf studentized stepdown)
  - `spa(C: np.ndarray, B: int, block: float, seed: int) -> dict[str, float]` (`lower`, `consistent`, `upper`; Hansen 2005)
  - `pbo_cscv(M: np.ndarray, S: int, embargo: int) -> float`
  - `deflated_sharpe(ir: float, T: int, skew: float, kurt: float, ir_var: float, n_trials: int, rho_bar: float) -> float`, with `N̂ = rho_bar + (1 − rho_bar)·n_trials`
  - `episodes(bench_level_m: np.ndarray, dd: float, max_after: int) -> list[tuple[int, int]]`
  - `loeo(C: np.ndarray, episodes: list[tuple[int, int]]) -> np.ndarray`
  - `top2_block_share(C: np.ndarray, block: int) -> float`

- [ ] **Step 1: Write failing tests:**
  - `test_stepm_rejects_only_true_positive_column`
  - `test_spa_consistent_between_lower_and_upper`
  - `test_pbo_near_half_on_iid_noise`: within [0.35, 0.65] for a 480 × 30 noise matrix
  - `test_pbo_low_when_one_column_dominates`
  - `test_deflated_sharpe_matches_worked_example`: the Bailey & López de Prado (2014) example values
  - `test_episode_runs_from_peak_to_recovery_or_36m_after_trough`
  - `test_loeo_drops_episode_months`
  - `test_top2_block_share`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** For CSCV, use contiguous blocks; the in-sample (IS) set is any S/2 of them. Drop the first `embargo` months of each out-of-sample (OOS) block. PBO = share of logit(rank of IS-best in OOS) ≤ 0.
- [ ] **Step 4: Run** them. Expected: PASS.
- [ ] **Step 5: Commit** `feat(beat_qqq): StepM, SPA, CSCV, deflated Sharpe, episodes`.

### Task 9: Design stage, verdict logic, report and CLI (`src/beat_qqq_test.py`)

**Files:**
- Create: `src/beat_qqq_test.py`, `analysis/beat_qqq_trials.csv` (header only)
- Modify: `Makefile` (target `beat-qqq-test`, ARGS passthrough, `.PHONY`), `tests/test_cli.py` (`beat_qqq_test.py` in `CLIS`)
- Test: `tests/test_beat_qqq_test.py`

**Interfaces:**
- Consumes: everything above
- Produces:
  - `SPEC_BLOB_SHA`
  - `design_verdicts(rows: pd.DataFrame, family: dict, cfg: dict) -> tuple[pd.DataFrame, list[str]]`: the verdict per config and the carried keys (≤ 2), following spec §8:
    - FAIL if E1 ≤ 0 or E2 ≤ 0 at m = 60 or 84
    - carry by the largest `min(t_C60, t_C84)` among the right-signed
    - none carried if PBO ≥ 0.5 or SPA consistent > 0.20
    - every other row is UNPROVEN ("not carried")
  - `run_design(cfg: dict, *, kf: KFData, closes: Mapping[str, pd.Series]) -> dict`
  - `append_trial(path: Path, *, stage: str, configs: int, spec_sha: str, git_sha: str, rerun: bool) -> None`
  - `main(argv: Sequence[str] | None = None) -> None`, with flags `--stage {design,confirm,etf}`, `--download`, `--rerun`, `--stem`
  - The design run also writes `data/beat_qqq_carried.json` (the carried keys, the family stats, and the KF sha256s it used).

- [ ] **Step 1: Write failing tests:**
  - `test_design_fail_when_wrong_sign_at_either_horizon`
  - `test_design_carry_picks_top_two_by_min_t`
  - `test_design_carries_none_when_pbo_or_spa_fails`
  - `test_not_carried_right_signed_is_unproven`
  - `test_append_trial_writes_row`
  - `test_report_md_has_read_first_and_sha_sections` (synthetic bed, 2 configs, small B)
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement `run_design`.** For each of the 43 configs and A00:
  1. `simulate`
  2. endpoints at m = 60 and 84
  3. C series at h = 60 and 84
  4. output p-values on the block grid, with `hac_se` (Newey–West, Hansen–Hodrick) beside them as a cross-check, flagged when it is more than 20% below the bootstrap SE
  5. cohort-block CI
  6. scorecard
  7. flex rows (τ_s, τ_B, τ_mkt)

  Then the family stats: StepM on 2 × 43, SPA, PBO with S = 8 and 16, DSR for the carried config. M = 43 + the earlier trials counted from `docs/` and git log (write the count and method into the report), floored at `m_floor`.

  Sensitivity rows: `cost_mult_stress`, `ndx_yield_sens`, and the 15% dividend-tax row from the `_xd` files and QQQ distributions.

  The Fidelity Select report section is optional. If it is built, label it survivor-only and no-load.

  Write the report sections of spec §10, then `runmeta.write_sidecar`.
- [ ] **Step 4: Run** the tests, then `make check`. Expected: PASS.
- [ ] **Step 5: Run the real design stage:** `make beat-qqq-test ARGS="--stage design"`. Expected: the report is written, the ledger gets one row, and `data/beat_qqq_carried.json` exists. Read the report. Do not change any rule or value because of it.
- [ ] **Step 6: Commit** the code and `analysis/beat_qqq_trials.csv`: `feat(beat_qqq): design stage, verdicts, report and trial ledger`.

### Task 10: Confirmation stage

**Files:**
- Modify: `src/beat_qqq_test.py`, `src/beat_qqq_stats.py`
- Test: `tests/test_beat_qqq_test.py`, `tests/test_beat_qqq_stats.py`

**Interfaces:**
- Produces:
  - `check_spec_lock(spec_path: Path, src_glob: str = "src/beat_qqq*.py") -> None`: raises `RuntimeError` if `git hash-object` ≠ `SPEC_BLOB_SHA` or `git status --porcelain` lists a matching file
  - `confirm_verdicts(...) -> pd.DataFrame`, following spec §8:
    - C1: p ≤ 0.05/K_c for C(60) and C(84), against both B1 and B, at every block
    - C2: E1 and E2 > 0 at both m against both benchmarks
    - R1: LOEO and the top-2 share on the two pooled 1932–2026 series
    - R2: from the design JSON
    - R3: the design-stage sensitivity rows
    - R4: placebo
    - R6 is filled by Task 11
  - `placebo(rule_key: str, bed: Bed, n: int, seed: int) -> np.ndarray`: for each random procedure, (E1, E2) at m = 60 and 84. Same mechanics, random point-in-time picks (`decide` with a seeded random score in place of the signal).
  - `input_bootstrap(rule_key: str, bed_builder: Callable[[np.ndarray], Bed], B: int, seed: int) -> dict`: resamples blocks of whole months (each month carries its daily returns and firm counts), rebuilds the bed, re-simulates, and returns CIs and `n_eff` of E1 and E2
  - R5 walk-forward meta-selection is reported as exploratory.

- [ ] **Step 1: Write failing tests:**
  - `test_confirm_refuses_on_spec_hash_mismatch`
  - `test_confirm_refuses_on_dirty_src`
  - `test_confirm_refuses_second_run_without_rerun_flag` (Review Focus 5, via the ledger)
  - `test_confirm_verdict_truth_table` (PASS, FAIL on the wrong sign at m = 84 against B1 only, and UNPROVEN on p > α at one block)
  - `test_placebo_keeps_mechanics_and_varies_picks`
  - `test_input_bootstrap_keeps_months_whole`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** `--stage confirm` performs these steps in order:
  1. `check_spec_lock`
  2. refuse unless `data/beat_qqq_carried.json` exists, and confirm its KF sha256s equal `kfrench.sha256s` of the vintage in use
  3. refuse a second run without `--rerun`
  4. build the confirm bed
  5. simulate only the carried configs and A00
  6. compute C1, C2, R1–R4 and R5
  7. write the report and the ledger row

  With zero carried configs it writes the design verdicts as final and touches no confirmation outcome.
- [ ] **Step 4: Run** the tests and `make check`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(beat_qqq): confirmation stage with spec lock, placebo and input bootstrap`. The code must be committed **before** the real confirmation run.
- [ ] **Step 6: Run once:** `make beat-qqq-test ARGS="--stage confirm"`. Expected: the report and one ledger row. Commit the ledger: `chore(beat_qqq): confirmation run ledger row`.

### Task 11: ETF stage (Part B)

**Files:**
- Modify: `src/beat_qqq_data.py` (`build_etf_bed`), `src/beat_qqq_test.py` (`run_etf`), `config/run.yaml` (`etf_universe`, `named`, `dram_stress`)
- Test: `tests/test_beat_qqq_data.py`, `tests/test_beat_qqq_test.py`

**Interfaces:**
- Produces:
  - `build_etf_bed(closes: Mapping[str, pd.Series], cfg: dict, *, mem: pd.Series) -> Bed`:
    - universes `"u1"` (the 11 SPDRs of spec §9) and `"u2"` (spec appendix ข); `"kf49"` and `"kf10"` both map to `"u1"`, and the U2 report run maps `"kf49"` to `"u2"`
    - an ETF is eligible after 12 months of listing (365 days for drawdown rules)
    - B = QQQ total return
    - MEM is a column only for H1–H4, and is never in a universe
  - `named:` H1 = `{MEM: 1.0}`, H2 = `{SMH: .35, MEM: .30, VGT: .20, IGV: .15, mode: deep_dip}`, H3 = `{SMH: .40, MEM: .20, VGT: .25, IGV: .15, mode: deep_dip}`, H4 = `{SMH: .60, MEM: .40, mode: band_5pp}`. They run through the A17 machinery with fixed sleeves.
  - `dram_stress:`
    - `proxy: [equal, kr_45_45_10]`
    - `drag: [0.0, -0.03, -0.08, -0.15]`
    - `swap_spread: 0.007`
    - `closure: {to: SMH, cash_months: 1}`, which sells at the month of the deepest drawdown
  - Contribution shocks, applied through `simulate(contrib=...)`:
    - pause 6 or 12 months from the first month-end the market is ≥ 30% below its 12-month high, with no catch-up
    - −50% for 12 months
  - Also: leave-one-sleeve-out; a THB row (cash fixed in THB, converted at FRED `DEXTHUS`); and an abandonment row (switch everything to QQQ at the first month-end where `W_k/W_B ≤ 0.75` or drawdown ≤ −50%)
  - Every ETF-stage table is also split by decade of cohort start (spec §10).
  - `run_etf(cfg, closes) -> dict`. It fills R6 (E1 ≥ 0 and E2 ≥ 0 at m = 60 and 84 on U1 at 15 bp) and downgrades a confirmation PASS to UNPROVEN when R6 fails.

- [ ] **Step 1: Write failing tests:**
  - `test_mem_never_in_u1_or_u2`
  - `test_etf_eligible_after_12_months_listing`
  - `test_drag_and_swap_spread_reduce_mem_daily_return_exactly`
  - `test_closure_moves_to_smh_after_one_cash_month`
  - `test_contribution_pause_starts_at_first_30pct_drawdown_month`
  - `test_abandonment_switches_once_and_stays_in_qqq`
  - `test_r6_can_only_downgrade`
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.** Build MEM with `growth_replay.build_memory_proxy` (`leverage_test.basket` config, 2003-12 start; `memory_basket` now raises on bad prices). Build the 45/45/10 variant with the same function on weights.
- [ ] **Step 4: Run** the tests and `make check`. Then run `make beat-qqq-test ARGS="--stage etf"`. Expected: the report includes H1–H4 under every stress and the final verdict table.
- [ ] **Step 5: Commit** `feat(beat_qqq): ETF stage, named hypotheses and DRAM stresses`.

### Task 12: Docs

**Files:**
- Modify: `README.md` (file map: six new modules), `AGENTS.md` ("Where things go": one entry for `beat_qqq_test`, pointing to the spec and saying it never ranks today's funds), `docs/AI_PLAYBOOK.md` §1 (the three commands and the first-run results with their verdicts), `docs/RESEARCH_2026-12-05.md` (a short pointer to the results)

- [ ] **Step 1:** Write the entries. Quote the verdict table and n_eff exactly as the reports print them, with run dates.
- [ ] **Step 2:** Run `make check`. Expected: PASS.
- [ ] **Step 3: Commit** `docs: beat-qqq-test first run`.
