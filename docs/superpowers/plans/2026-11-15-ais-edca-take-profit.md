# AIS EDCA with take profit and buy-back reserve: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `make edca` buys AIS every month by the Dunham-Friesen rule, sells part of it when the owner's take-profit condition holds, parks the proceeds in a USD reserve tracked in the ledger, spends that reserve when the owner's drawdown condition holds, and `--replay` shows what the owner's levels would have done against DCA.

**Architecture:** Two new pure modules: `src/edca_rules.py` (the month-end signal and the take-profit / deploy decisions, shared by live runs and the replay) and `src/edca_replay.py` (the multi-start replay). `src/edca.py` keeps plan parsing, the ledger, the monthly table, the report and the CLI, and calls both. Config changes go in `config/target.yaml` (AIS 100, `auto_select: false`) and `config/edca.yaml` (AIS only, `on_blocked: buy`, new blocks commented out with no numbers).

**Tech Stack:** Python 3.13 (`.venv/bin/python`), pandas, numpy, PyYAML, pytest, ruff, pyright; yfinance and FRED through the existing helpers.

**Spec:** `docs/superpowers/specs/2026-11-15-ais-edca-take-profit-design.md` (Thai). Read it with this plan.

## Global Constraints

- **Run in this checkout, never in a git worktree** (no `isolation: "worktree"`, no `using-git-worktrees`). The plan builds on uncommitted and untracked work that HEAD (b1e60ca) does not have: `src/edca.py` and `tests/test_edca.py` (modified), `config/edca.yaml`, `analysis/edca/`, and several `src/` modules. Edit only each task's own files, because another session edits this checkout too.
- Run Python only as `.venv/bin/python` or through `make`; `make check` must pass before the work is called done.
- Every signal uses the **last completed calendar month's month-end close** (the month Dunham-Friesen already uses), never the latest close; the latest close only prices estimates.
- Windows are parameters with defaults: `sma_window=200`, `high_window=252`, `gap=21` (episodes), horizons `(36, 60)` months.
- `FEE_PER_SIDE = 0.0015` in `src/edca.py`; the replay's `--cost` defaults to it.
- Never write the owner's numbers (`reserve_start_usd`, levels, fractions, `replay_proxy`) into `config/edca.yaml`; the new blocks go in as comments without values.
- The ledger keeps `actual_usd` / `note` across reruns, and is written only when the plan is `confirmed: true` and the run is not `--as-of`.
- No look-ahead: signals come from data up to the signal date; `completed()` stays in front of every live read.
- Report text stays in Thai, like the existing `edca_md`.
- Lint only the files you changed (`ruff check <paths>`); another session edits this repo at the same time.
- Do not commit unless the owner asks. `src/edca.py` and `tests/test_edca.py` already carry uncommitted work from earlier sessions, so a commit would sweep that in: say so if asked.

## Review Focus

- The real ledger written by the old code (header without `kind`, 2026-11 rows for IBB / SKYY / SMH, no `actual_usd`) meets the first new run: it should migrate, drop the never-acted rows, and not crash. Test: Task 3 `test_a_ledger_from_before_kinds_reads_as_buy_rows`.
- A fund with fewer than 200 daily bars before the signal month-end: take profit / deploy are skipped with a stated reason while the monthly buy is still computed. Tests: Task 1 `test_signal_needs_200_bars`, Task 4 `test_short_history_skips_the_cycle_but_still_buys`.
- The owner types a whole percent (50 instead of 0.5): fractions above 1 are refused by `load_plan`, and a take-profit level of 2 or more is called out in the report. Tests: Task 2 parametrized rejects, Task 5 `test_report_flags_a_level_typed_as_percent`.
- The reserve is empty or negative (a typed deploy larger than computed, or no `reserve_start_usd`) when deploy fires: nothing is spent, and the row says why. Test: Task 4 `test_deploy_with_an_empty_or_negative_reserve_spends_nothing`.
- The owner typed `actual_usd` on a take-profit row, then changed the level so it no longer fires, and reran in the same month: the row stays and the reserve still counts it. Test: Task 3 `test_a_rerun_drops_rows_that_no_longer_happen_unless_the_owner_filled_them`.

---

### Task 1: Month-end signal and decisions (`src/edca_rules.py`)

**Files:**
- Create: `src/edca_rules.py`
- Modify: `src/edca.py` (move `month_end_closes` into the new module and import it back, so `edca.month_end_closes` still exists)
- Test: `tests/test_edca_rules.py`

**Interfaces:**
- Produces:
  - `month_end_closes(close: pd.Series) -> pd.Series` (moved verbatim from `edca.py`)
  - `@dataclass(frozen=True) class MonthEndSignal: signal_date: pd.Timestamp | None; close: float; sma200: float; high252: float; ext: float; drawdown: float; error: str | None`. Floats are `nan` when `error` is set.
  - `month_end_signal(close: pd.Series, month_in_progress: pd.Period | None = None, sma_window: int = 200, high_window: int = 252) -> MonthEndSignal`. The signal date is the last month-end strictly before `month_in_progress` (or before the last bar's month when None), the same rule as `edca.plan_amounts`. `sma200` = mean of the last `sma_window` closes up to and including that date, `high252` = max of the last `high_window` (or fewer when not available) closes up to it, `ext = close/sma200 - 1`, `drawdown = close/high252 - 1`. Errors: `"no_completed_month"`, `"fewer_than_200_bars"` (the literal uses `sma_window`).
  - `take_profit_fires(signal: MonthEndSignal, level: float) -> bool`: `ext > level`, False on error.
  - `deploy_fires(signal: MonthEndSignal, level: float) -> bool`: `drawdown <= -level`, False on error.
  - `deploy_amount_usd(reserve_usd: float, fraction: float) -> float`: `max(reserve_usd, 0) * fraction`.

- [ ] **Step 1: Write the failing tests**

```python
def test_signal_reads_the_last_completed_month_end():
    s = pd.Series(100.0, index=pd.bdate_range("2025-09-01", "2026-11-04"))
    s[s.index >= "2026-10-01"] = 130.0
    s[s.index >= "2026-11-01"] = 150.0  # November is still in progress
    sig = edca_rules.month_end_signal(s, pd.Period("2026-11", "M"))
    win = s.loc[:"2026-10-30"].iloc[-200:]
    assert sig.signal_date == pd.Timestamp("2026-10-30") and sig.close == 130.0
    assert sig.sma200 == pytest.approx(win.mean())
    assert sig.ext == pytest.approx(130.0 / win.mean() - 1)
    assert sig.high252 == 130.0 and sig.drawdown == 0.0 and sig.error is None

def test_signal_needs_200_bars():
    s = pd.Series(100.0, index=pd.bdate_range("2026-03-02", "2026-11-04"))
    sig = edca_rules.month_end_signal(s, pd.Period("2026-11", "M"))
    assert sig.error == "fewer_than_200_bars"
    assert not edca_rules.take_profit_fires(sig, 0.1) and not edca_rules.deploy_fires(sig, 0.1)

def test_drawdown_is_from_the_252_day_high():
    s = pd.Series(100.0, index=pd.bdate_range("2025-09-01", "2026-11-03"))
    s[s.index >= "2026-08-01"] = 200.0
    s[s.index >= "2026-10-01"] = 120.0
    sig = edca_rules.month_end_signal(s, pd.Period("2026-11", "M"))
    assert sig.high252 == 200.0 and sig.drawdown == pytest.approx(-0.4)
    assert edca_rules.deploy_fires(sig, 0.35) and not edca_rules.deploy_fires(sig, 0.45)

def test_take_profit_fires_only_strictly_above_the_level():
    sig = edca_rules.MonthEndSignal(pd.Timestamp("2026-10-30"), 150.0, 100.0, 150.0, 0.5, 0.0, None)
    assert not edca_rules.take_profit_fires(sig, 0.5) and edca_rules.take_profit_fires(sig, 0.49)

def test_deploy_amount_is_a_fraction_of_a_positive_reserve():
    assert edca_rules.deploy_amount_usd(1000.0, 0.5) == 500.0
    assert edca_rules.deploy_amount_usd(-20.0, 0.5) == 0.0
    assert edca_rules.deploy_amount_usd(0.0, 0.5) == 0.0

def test_signal_is_point_in_time():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=700)
    s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx)))), index=idx)
    for d in edca_rules.month_end_closes(s).index[12:-1:7]:
        nxt = (d.to_period("M") + 1)
        assert edca_rules.month_end_signal(s.loc[:d], nxt) == edca_rules.month_end_signal(s, nxt)
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_edca_rules.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'edca_rules'`

- [ ] **Step 3: Implement the interfaces above in `src/edca_rules.py`**, with a module docstring stating its job (pure: no I/O, no scoring). Move `month_end_closes` and replace it in `edca.py` with `from edca_rules import month_end_closes` (keep it importable as `edca.month_end_closes`).

- [ ] **Step 4: Run the new tests and the existing EDCA tests**

Run: `.venv/bin/python -m pytest tests/test_edca_rules.py tests/test_edca.py -q`
Expected: all pass.

---

### Task 2: Plan parsing for the cycle blocks (`src/edca.py`)

**Files:**
- Modify: `src/edca.py` (`_PLAN_KEYS`, `EdcaPlan`, `load_plan`; new dataclasses)
- Test: `tests/test_edca.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class TakeProfit: level: float; sell_fraction: float; when: str = "close_above_sma200_pct"`
  - `@dataclass(frozen=True) class Deploy: level: float; fraction: float; when: str = "drawdown_from_high_pct"`
  - `EdcaPlan` gains `reserve_start_usd: float | None = None`, `take_profit: TakeProfit | None = None`, `deploy: Deploy | None = None`, `replay_proxy: str | None = None` (upper-cased).
  - `_PLAN_KEYS` gains `"reserve_start_usd", "take_profit", "deploy", "replay_proxy"`.
- Rules for `load_plan` (from the spec): a block that is absent, or present with every number blank (YAML null), is not set (`None`). A block with some numbers and not others raises `ValueError` naming what is missing. `take_profit.level > 0` (no upper bound), `sell_fraction`, `deploy.level` and `deploy.fraction` in `(0, 1]`, `when` must equal its default, `reserve_start_usd >= 0`.

- [ ] **Step 1: Write the failing tests**

```python
CYCLE_YAML = PLAN_YAML + """\
reserve_start_usd: 1500
take_profit: {when: close_above_sma200_pct, level: 0.5, sell_fraction: 0.25}
deploy: {when: drawdown_from_high_pct, level: 0.35, fraction: 0.5}
replay_proxy: soxx
"""

def test_load_plan_reads_the_cycle_blocks(tmp_path):
    p = _plan(tmp_path, CYCLE_YAML)
    assert p.reserve_start_usd == 1500.0 and p.replay_proxy == "SOXX"
    assert p.take_profit == edca.TakeProfit(level=0.5, sell_fraction=0.25)
    assert p.deploy == edca.Deploy(level=0.35, fraction=0.5)

def test_cycle_blocks_left_out_or_blank_are_not_set(tmp_path):
    p = _plan(tmp_path)
    assert (p.take_profit, p.deploy, p.reserve_start_usd, p.replay_proxy) == (None, None, None, None)
    blank = PLAN_YAML + "take_profit: {when: close_above_sma200_pct, level: null, sell_fraction: null}\n"
    assert _plan(tmp_path, blank).take_profit is None

@pytest.mark.parametrize("extra", [
    "take_profit: {level: 0.5}\n",
    "take_profit: {level: 0.5, sell_fraction: 1.5}\n",
    "take_profit: {level: 0, sell_fraction: 0.2}\n",
    "take_profit: {when: close_above_sma50, level: 0.5, sell_fraction: 0.2}\n",
    "deploy: {level: 0.35, fraction: 0}\n",
    "deploy: {level: 35, fraction: 0.5}\n",
    "reserve_start_usd: -1\n",
])  # fmt: skip
def test_load_plan_rejects_a_half_set_or_out_of_range_cycle(tmp_path, extra):
    with pytest.raises(ValueError):
        _plan(tmp_path, PLAN_YAML + extra)
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_edca.py -k "cycle" -v`
Expected: FAIL (`AttributeError: module 'edca' has no attribute 'TakeProfit'`, or unknown key)

- [ ] **Step 3: Implement the dataclasses and `load_plan` rules above.** Keep `load_plan` under ~60 lines by parsing each block in its own helper (`_take_profit(doc) -> TakeProfit | None`, `_deploy(doc) -> Deploy | None`).

- [ ] **Step 4: Run the EDCA tests**

Run: `.venv/bin/python -m pytest tests/test_edca.py -q`
Expected: all pass.

---

### Task 3: Ledger kinds and the reserve balance (`src/edca.py`)

**Files:**
- Modify: `src/edca.py` (`LEDGER_COLS`, `LEDGER_DIGITS`, `upsert_ledger`, new `reserve_balance`)
- Test: `tests/test_edca.py`

**Interfaces:**
- Produces:
  - `KINDS = ("buy", "take_profit", "deploy")`
  - `LEDGER_COLS = ["buy_month", "computed_on", "ticker", "kind", "weight", "signal_month", "signal_return", "currency", "base", "rule_amount", "status", "invest_now", "held_back", "fx_per_usd", "price", "est_shares", "reserve_flow_usd", "reserve_usd", "actual_usd", "note"]`; `LEDGER_DIGITS` adds `reserve_flow_usd: 2, reserve_usd: 2`.
  - `reserve_flow_usd` is the row's signed change to the reserve (+ take-profit proceeds, + a buy sent to the reserve, − a deploy, 0 for an ordinary buy).
  - `upsert_ledger(path, rows, computed_on) -> pd.DataFrame` keeps its signature. `rows` has a `kind` column (index `ticker`). The key is `(buy_month, ticker, kind)`. A run replaces the **whole block** of each buy month it writes. Rows of that month not in the new set are dropped unless their `actual_usd` is filled. Owner columns carry over by key. An old file without `kind` / `reserve_flow_usd` / `reserve_usd` reads as `kind="buy"`, `reserve_flow_usd=0`, `reserve_usd=nan`.
  - `reserve_balance(ledger: pd.DataFrame, start_usd: float | None, before_month: str | None = None) -> tuple[float, int]` returns `(balance_usd, unconfirmed_rows)`. Balance = `start_usd or 0` + Σ over rows with `reserve_flow_usd != 0` (and `buy_month < before_month` when given) of `copysign(actual_usd, reserve_flow_usd)` if `actual_usd` is filled, else `reserve_flow_usd`. `unconfirmed_rows` counts those rows without `actual_usd`.
  - `reserve()` (sum of `held_back`) is unchanged.

- [ ] **Step 1: Write the failing tests** (helper `_rows(*specs)` builds a ticker-indexed frame with the `LEDGER_COLS` minus `computed_on` / owner columns, defaults zero / blank, from `(ticker, kind, reserve_flow_usd)` tuples, with `buy_month="2026-11"`)

```python
def test_ledger_key_is_month_ticker_kind(tmp_path):
    path = tmp_path / "ledger.csv"
    edca.upsert_ledger(path, _rows(("AAA", "buy", 150.0), ("AAA", "take_profit", 399.4)), "2026-11-03")
    led = pd.read_csv(path)
    assert list(led.columns) == edca.LEDGER_COLS
    assert list(zip(led["ticker"], led["kind"])) == [("AAA", "buy"), ("AAA", "take_profit")]

def test_a_rerun_drops_rows_that_no_longer_happen_unless_the_owner_filled_them(tmp_path):
    path = tmp_path / "ledger.csv"
    edca.upsert_ledger(path, _rows(("AAA", "buy", 0.0), ("AAA", "take_profit", 400.0), ("OLD", "buy", 0.0)), "2026-11-03")
    led = pd.read_csv(path)
    led.loc[led["kind"] == "take_profit", "actual_usd"] = 390.0
    led.to_csv(path, index=False)
    edca.upsert_ledger(path, _rows(("AAA", "buy", 0.0)), "2026-11-10")
    led = pd.read_csv(path)
    assert list(zip(led["ticker"], led["kind"])) == [("AAA", "buy"), ("AAA", "take_profit")]
    assert edca.reserve_balance(led, 100.0) == (490.0, 0)

def test_a_ledger_from_before_kinds_reads_as_buy_rows(tmp_path):
    path = tmp_path / "ledger.csv"
    path.write_text(
        "buy_month,computed_on,ticker,weight,signal_month,signal_return,currency,base,rule_amount,"
        "status,invest_now,held_back,fx_per_usd,price,est_shares,actual_usd,note\n"
        "2026-11,2026-11-14,IBB,0.35,2026-10,0.033629,THB,2625.0,1750.0,WAIT: waiting,0.0,1750.0,"
        "33.85,212.5,0.0,,\n"
        "2026-10,2026-10-02,IBB,0.35,2026-09,0.01,THB,2625.0,1750.0,ok,1750.0,0.0,33.9,200.0,0.25,51.6,\n"
    )
    edca.upsert_ledger(path, _rows(("AIS", "buy", 0.0)), "2026-11-15")
    led = pd.read_csv(path)
    assert list(led.columns) == edca.LEDGER_COLS
    assert list(zip(led["buy_month"], led["ticker"], led["kind"])) == [
        ("2026-10", "IBB", "buy"), ("2026-11", "AIS", "buy")]
    assert led.loc[0, "actual_usd"] == 51.6

def test_reserve_balance_counts_what_the_owner_typed_first():
    led = pd.DataFrame({
        "buy_month": ["2026-11", "2026-12", "2026-12"], "ticker": ["AIS"] * 3,
        "kind": ["take_profit", "deploy", "buy"], "reserve_flow_usd": [400.0, -300.0, 0.0],
        "actual_usd": [390.0, np.nan, 250.0]})  # fmt: skip
    assert edca.reserve_balance(led, 1000.0) == (1090.0, 1)
    assert edca.reserve_balance(led, 1000.0, before_month="2026-12") == (1390.0, 0)
    assert edca.reserve_balance(led.iloc[0:0], None) == (0.0, 0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_edca.py -k "ledger or reserve" -v`
Expected: the new tests FAIL (no `kind` column / no `reserve_balance`).

- [ ] **Step 3: Implement the interfaces above.** The existing ledger tests build their rows with `monthly_plan`, so they pass once Task 4 adds `kind`. Until then, have `upsert_ledger` fill a missing `kind` with `"buy"` and a missing `reserve_flow_usd` with 0 on incoming rows too.

- [ ] **Step 4: Run the EDCA tests**

Run: `.venv/bin/python -m pytest tests/test_edca.py -q`
Expected: all pass.

---

### Task 4: The monthly cycle in `monthly_plan` and `main`

**Files:**
- Modify: `src/edca.py` (`monthly_plan`, `main`, new `_holdings`, `held_shares`, `holdings_warnings`, `_max_holdings_age_days`)
- Test: `tests/test_edca.py`

**Interfaces:**
- Consumes: `edca_rules.month_end_signal / take_profit_fires / deploy_fires / deploy_amount_usd` (Task 1); `TakeProfit`, `Deploy`, `EdcaPlan` fields (Task 2); `LEDGER_COLS`, `reserve_balance` (Task 3).
- Produces:
  - `monthly_plan(plan, weights, closes, review_rows, today=None, fx_per_usd=1.0, budget=None, shares: Mapping[str, float] | None = None, reserve_before_usd: float = 0.0) -> pd.DataFrame`. Index `ticker` (duplicated when a fund has cycle rows), columns `LEDGER_COLS` minus `computed_on`, `ticker` and the owner columns. One `buy` row per fund, first, then `take_profit` and/or `deploy`. Split it into steps (`_buy_rows`, `_cycle_rows`, assemble). With no `take_profit` / `deploy` set, the output equals today's plus `kind="buy"`, `reserve_flow_usd=0`, `reserve_usd=reserve_before_usd`.
  - Per fund, in order (the reserve runs through the rows starting at `reserve_before_usd`):
    1. The buy row is computed as today (`--budget` scales only this).
    2. Take profit (when `plan.take_profit` is set and `take_profit_fires`):
       - Shares held > 0: a `take_profit` row sells `est_shares = -sell_fraction × shares` at the last close, with `reserve_flow_usd = sold × price × (1 - FEE_PER_SIDE)` and status `"take profit: close/SMA200 − 1 = {ext:.1%} > {level:.0%}"`.
       - The buy row then gets `invest_now = 0`. Its amount goes to the reserve as `reserve_flow_usd = rule_amount / fx_per_usd`, status `"to reserve: take-profit month"`.
       - When `fx_per_usd` is None, the buy row instead gets `held_back = rule_amount`, status `"take-profit month; no exchange rate: held back"`, flow 0.
       - Shares held 0: a `take_profit` row with zero flow, status `"take-profit signal, 0 shares held: nothing sold"`, and the buy is not paused.
    3. Deploy (only when step 2 did not sell, `plan.deploy` is set and `deploy_fires`):
       - The fund is buyable (`buy_status` is True or `on_blocked == "buy"`): a `deploy` row with `reserve_flow_usd = -deploy_amount_usd(reserve so far, fraction)`, `invest_now` = that USD × fx (plan currency; NaN fx leaves it NaN), `est_shares` = USD / last close, status `"deploy: drawdown {dd:.1%} ≤ −{level:.0%}"`. A zero amount gets status `"deploy signal, reserve empty"`.
       - The fund is blocked under `on_blocked: hold`: a zero row with status `"deploy signal; review blocks: {why}"`.
    4. A signal error leaves only the buy row and adds no cycle row. The buy row's status gets `" (cycle skipped: {error})"` appended when take_profit or deploy is set.
  - `_holdings() -> dict` loads `holdings.load_holdings(allow_empty=True)`, or `{}` when the file is missing. Tests monkeypatch it.
  - `held_shares(doc: Mapping, ticker: str) -> float` returns that row's `shares`, or 0.0.
  - `holdings_warnings(doc: Mapping, price_date: str, ledger: pd.DataFrame, max_age_days: int) -> list[str]` returns Thai lines:
    - `"ไม่มี config/holdings.yaml: ถือว่าไม่มีหุ้น ขายทำกำไรไม่ได้"` when doc is empty.
    - `"holdings.yaml (as_of {as_of}) เก่ากว่า {n} วันเทียบราคา {price_date}"` when older than `max_age_days`.
    - `"มีรายการที่ทำจริงหลัง holdings.yaml as_of {as_of}: อัปเดต shares ก่อนเชื่อจำนวนขาย"` when any ledger row with `actual_usd` has `computed_on > as_of`.
  - `_max_holdings_age_days() -> int` returns `review.load_target().rules.max_holdings_age_days`.
  - `main`:
    - Fetches closes with period `"2y"` (not `"1y"`) unless `--replay`.
    - Reads shares from `_holdings()`.
    - Computes `reserve_before_usd` with `reserve_balance(old_ledger, plan.reserve_start_usd, before_month=this buy month)`.
    - Passes both to `monthly_plan`, and passes the warnings and the unconfirmed count on to the report (Task 5 consumes them; until then compute them and pass nothing).

- [ ] **Step 1: Write the failing tests** (fixtures below; `ONE_FUND_YAML` = `confirmed: true`, `base: 300`, `step: 150`, `on_blocked: buy`, `funds: [{ticker: AAA, weight: 100}]`; `_HOLD = {"AAA": {"action": "HOLD", "why": ""}}`)

```python
def _tp_closes():
    """Flat 100, then October at 160: an up month ~50% above SMA200; Nov 3 at 160."""
    s = pd.Series(100.0, index=pd.bdate_range("2025-09-01", "2026-11-03"))
    s[s.index >= "2026-10-01"] = 160.0
    return s

def _dip_closes():
    """High 200 in August, September 150, October 120: a down month, −40% from the high."""
    s = pd.Series(100.0, index=pd.bdate_range("2025-09-01", "2026-11-03"))
    s[s.index >= "2026-08-01"] = 200.0
    s[s.index >= "2026-09-01"] = 150.0
    s[s.index >= "2026-10-01"] = 120.0
    return s

TP = "take_profit: {level: 0.4, sell_fraction: 0.25}\n"
DEP = "deploy: {level: 0.35, fraction: 0.5}\n"

def test_take_profit_month_sells_and_sends_the_buy_to_the_reserve(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP)
    out = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0,
                            shares={"AAA": 10.0}, reserve_before_usd=100.0)
    buy, tp = out[out["kind"] == "buy"].iloc[0], out[out["kind"] == "take_profit"].iloc[0]
    proceeds = 2.5 * 160.0 * (1 - edca.FEE_PER_SIDE)
    assert (buy["invest_now"], buy["reserve_flow_usd"]) == (0.0, 150.0)
    assert buy["status"] == "to reserve: take-profit month"
    assert tp["est_shares"] == -2.5 and tp["reserve_flow_usd"] == pytest.approx(proceeds)
    assert tp["reserve_usd"] == pytest.approx(100.0 + 150.0 + proceeds)

def test_take_profit_without_shares_sells_nothing_and_still_buys(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP)
    out = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0, shares={})
    assert out[out["kind"] == "buy"].iloc[0]["invest_now"] == 150.0
    assert out[out["kind"] == "take_profit"].iloc[0]["status"] == "take-profit signal, 0 shares held: nothing sold"

def test_take_profit_month_without_a_rate_holds_the_buy_back(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML.replace("base: 300", "currency: THB\nbase: 300") + TP)
    out = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", None,
                            shares={"AAA": 10.0})
    buy = out[out["kind"] == "buy"].iloc[0]
    assert (buy["held_back"], buy["reserve_flow_usd"]) == (150.0, 0.0)
    assert buy["status"] == "take-profit month; no exchange rate: held back"

def test_deploy_spends_a_fraction_of_the_reserve_and_a_budget_does_not_cut_it(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + DEP)
    out = edca.monthly_plan(plan, plan.funds, {"AAA": _dip_closes()}, _HOLD, "2026-11-03", 1.0,
                            budget=0, shares={"AAA": 10.0}, reserve_before_usd=1000.0)
    buy, dep = out[out["kind"] == "buy"].iloc[0], out[out["kind"] == "deploy"].iloc[0]
    assert buy["invest_now"] == 0.0
    assert dep["reserve_flow_usd"] == -500.0 and dep["est_shares"] == pytest.approx(500 / 120)
    assert dep["reserve_usd"] == 500.0

def test_deploy_with_an_empty_or_negative_reserve_spends_nothing(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + DEP)
    for before in (0.0, -20.0):
        dep = edca.monthly_plan(plan, plan.funds, {"AAA": _dip_closes()}, _HOLD, "2026-11-03", 1.0,
                                reserve_before_usd=before).query("kind == 'deploy'").iloc[0]
        assert dep["reserve_flow_usd"] == 0.0 and dep["status"] == "deploy signal, reserve empty"

def test_deploy_follows_on_blocked_hold(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML.replace("on_blocked: buy", "on_blocked: hold") + DEP)
    wait = {"AAA": {"action": "WAIT", "why": "waiting"}}
    dep = edca.monthly_plan(plan, plan.funds, {"AAA": _dip_closes()}, wait, "2026-11-03", 1.0,
                            reserve_before_usd=1000.0).query("kind == 'deploy'").iloc[0]
    assert dep["reserve_flow_usd"] == 0.0 and dep["status"] == "deploy signal; review blocks: WAIT: waiting"

def test_take_profit_wins_when_both_fire(tmp_path, monkeypatch):
    sig = edca_rules.MonthEndSignal(pd.Timestamp("2026-10-30"), 160.0, 100.0, 300.0, 0.6, -0.47, None)
    monkeypatch.setattr(edca_rules, "month_end_signal", lambda *a, **k: sig)
    plan = _plan(tmp_path, ONE_FUND_YAML + TP + DEP)
    out = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0,
                            shares={"AAA": 10.0}, reserve_before_usd=1000.0)
    assert list(out["kind"]) == ["buy", "take_profit"]

def test_short_history_skips_the_cycle_but_still_buys(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP + DEP)
    out = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes().loc["2026-03-01":]}, _HOLD,
                            "2026-11-03", 1.0, shares={"AAA": 10.0})
    assert list(out["kind"]) == ["buy"] and out.iloc[0]["invest_now"] == 150.0
    assert out.iloc[0]["status"].endswith("(cycle skipped: fewer_than_200_bars)")

def test_holdings_warnings_name_a_stale_or_overtaken_file():
    led = pd.DataFrame({"computed_on": ["2026-11-20"], "actual_usd": [300.0]})
    doc = {"as_of": "2026-11-02", "holdings": [{"ticker": "AAA", "shares": 10.0}]}
    w = edca.holdings_warnings(doc, "2026-11-28", led, 7)
    assert any("เก่ากว่า" in x for x in w) and any("อัปเดต shares" in x for x in w)
    assert edca.holdings_warnings({}, "2026-11-28", led.iloc[0:0], 7) == [
        "ไม่มี config/holdings.yaml: ถือว่าไม่มีหุ้น ขายทำกำไรไม่ได้"]
    assert edca.held_shares(doc, "AAA") == 10.0 and edca.held_shares(doc, "ZZZ") == 0.0

def test_main_reads_shares_and_the_reserve_and_writes_cycle_rows(tmp_path, monkeypatch):
    import json
    plan = tmp_path / "edca.yaml"
    plan.write_text(ONE_FUND_YAML + "reserve_start_usd: 100\n" + TP)
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps({"price_date": "2026-11-03", "rows": _HOLD}))
    seen = {}
    def fake_closes(tickers, period, as_of):
        seen["period"] = period
        return {"AAA": _tp_closes()}
    monkeypatch.setattr(edca, "_closes", fake_closes)
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    monkeypatch.setattr(edca, "_holdings", lambda: {"as_of": "2026-11-02", "holdings": [{"ticker": "AAA", "shares": 10.0}]})
    monkeypatch.setattr(edca, "_max_holdings_age_days", lambda: 7)
    ledger = tmp_path / "ledger.csv"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(ledger), "--stem", str(tmp_path / "e")]
    assert edca.main(args) == 0
    led = pd.read_csv(ledger)
    assert seen["period"] == "2y" and list(led["kind"]) == ["buy", "take_profit"]
    assert led["reserve_usd"].iloc[-1] == pytest.approx(100 + 150 + 2.5 * 160 * (1 - edca.FEE_PER_SIDE), abs=0.01)
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_edca.py -k "take_profit or deploy or short_history or holdings_warnings or cycle_rows" -v`
Expected: FAIL (`monthly_plan() got an unexpected keyword argument 'shares'`).

- [ ] **Step 3: Implement `monthly_plan`, the holdings helpers and the `main` wiring above.** Have `main` read the old ledger before calling `monthly_plan`, so the reserve comes from earlier months only. A missing ledger file is `pd.DataFrame(columns=LEDGER_COLS)`, not `pd.DataFrame()`, so `reserve_balance` and `holdings_warnings` find their columns. Call the rules as `edca_rules.month_end_signal(...)` (module attribute, not a `from` import) so the test can monkeypatch it, and add `import edca_rules` to `tests/test_edca.py`.

- [ ] **Step 4: Run all EDCA tests**

Run: `.venv/bin/python -m pytest tests/test_edca.py tests/test_edca_rules.py -q`
Expected: all pass, including the pre-existing tests unchanged.

---

### Task 5: The report (`edca_md`)

**Files:**
- Modify: `src/edca.py` (`edca_md`, `main`'s call to it)
- Test: `tests/test_edca.py`

**Interfaces:**
- Consumes: the Task 4 frame (`kind`, `reserve_flow_usd`, `reserve_usd`), `MonthEndSignal`, `holdings_warnings`, `reserve_balance`.
- Produces: `edca_md(rows, plan, reserve_by_fund, review_date, replays=None, price_date=None, budget=None, point_in_time=None, signals: Mapping[str, MonthEndSignal] | None = None, reserve_before_usd: float | None = None, unconfirmed: int = 0, warnings: Sequence[str] = (), cycle_replays: Mapping[str, str] | None = None) -> str`. The new lines below are exact copy (format specs included):
  - When any row's status starts with `"review ignored"`: `"- **แผนนี้ซื้อสวนผลของ review**: review ไม่ให้ซื้อ {tickers} แต่ on_blocked: buy สั่งซื้อตามกฎ EDCA"`
  - `"- take_profit: ยังไม่ได้ตั้ง"` / `"- deploy: ยังไม่ได้ตั้ง"` when the block is None. Otherwise, per fund with a signal: `"- {t}: ขายทำกำไรเมื่อปิดสิ้นเดือนเหนือ {sma200*(1+level):,.2f} (ตอนนี้ close/SMA200 − 1 = {ext:.1%})"` and `"- {t}: ใช้เงินสำรองเมื่อปิดสิ้นเดือนต่ำกว่า {high252*(1-level):,.2f} (ตอนนี้ต่ำกว่าจุดสูงสุด {-drawdown:.1%})"`
  - `"- เงินสำรอง: {before:,.2f} → {after:,.2f} USD"`, plus `" ({before*fx:,.2f} → {after*fx:,.2f} {cur})"` when fx > 0 and the currency is not USD. `after` = last row's `reserve_usd`.
  - `"- ยังไม่ยืนยัน {n} แถว (ไม่มี actual_usd): ยอดสำรองใช้ค่าที่คำนวณแทน"` when `unconfirmed > 0`.
  - `"- เตือน: {w}"` per warning.
  - When `take_profit.level >= 2`: `"- เตือน: take_profit level {level:g} = {level:.0%} เหนือ SMA200; ถ้าตั้งใจ 50% ให้ใส่ 0.5"`
  - Always, when either block is set: `"- กฎขายทำกำไรเป็นเครื่องมือคุม drawdown ไม่ใช่ตัวเพิ่มผลตอบแทน: ดูต้นทุนของระดับของคุณใน make edca ARGS=--replay"`
  - `cycle_replays` blocks are appended verbatim after the existing replay blocks.

- [ ] **Step 1: Write the failing tests**

```python
def test_report_shows_the_cycle_levels_reserve_and_dissent(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP + DEP)
    wait = {"AAA": {"action": "WAIT", "why": "cluster_cap"}}
    rows = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, wait, "2026-11-03", 1.0,
                             shares={"AAA": 10.0}, reserve_before_usd=100.0)
    sig = edca_rules.month_end_signal(_tp_closes(), pd.Period("2026-11", "M"))
    md = edca.edca_md(rows, plan, {}, "2026-11-03", signals={"AAA": sig}, reserve_before_usd=100.0,
                      unconfirmed=2, warnings=["holdings.yaml เก่า"])
    assert "**แผนนี้ซื้อสวนผลของ review**" in md
    assert f"ขายทำกำไรเมื่อปิดสิ้นเดือนเหนือ {sig.sma200 * 1.4:,.2f}" in md
    assert f"ใช้เงินสำรองเมื่อปิดสิ้นเดือนต่ำกว่า {sig.high252 * 0.65:,.2f}" in md
    assert f"เงินสำรอง: 100.00 → {rows['reserve_usd'].iloc[-1]:,.2f} USD" in md
    assert "ยังไม่ยืนยัน 2 แถว" in md and "- เตือน: holdings.yaml เก่า" in md
    assert "ไม่ใช่ตัวเพิ่มผลตอบแทน" in md

def test_report_says_which_cycle_blocks_are_not_set(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML)
    rows = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0)
    md = edca.edca_md(rows, plan, {}, "2026-11-03")
    assert "- take_profit: ยังไม่ได้ตั้ง" in md and "- deploy: ยังไม่ได้ตั้ง" in md
    assert "ซื้อสวนผลของ review" not in md

def test_report_flags_a_level_typed_as_percent(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + "take_profit: {level: 50, sell_fraction: 0.25}\n")
    rows = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0)
    assert "ถ้าตั้งใจ 50% ให้ใส่ 0.5" in edca.edca_md(rows, plan, {}, "2026-11-03")
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_edca.py -k report -v`
Expected: the three new tests FAIL; the existing report tests pass.

- [ ] **Step 3: Implement the new lines in `edca_md`**, split into a helper `_cycle_lines(...) -> list[str]` so `edca_md` does not grow past its current size. Have `main` pass the signals (recomputed with `edca_rules.month_end_signal(closes[t], buy month)`), `reserve_before_usd`, the unconfirmed count and the warnings.

- [ ] **Step 4: Run all EDCA tests**

Run: `.venv/bin/python -m pytest tests/test_edca.py tests/test_edca_rules.py -q`
Expected: all pass.

---

### Task 6: Multi-start replay (`src/edca_replay.py`, `--replay`)

**Files:**
- Create: `src/edca_replay.py`
- Modify: `src/edca.py` (`main`: `--cost`, the proxy fetch, `_cash_rate`, rendering)
- Test: `tests/test_edca_replay.py`, `tests/test_edca.py`

**Interfaces:**
- Consumes: `edca.edca_amount`, `edca.FEE_PER_SIDE`, `TakeProfit`, `Deploy` (import `edca` inside functions or at module level; `edca` imports `edca_replay` only inside `main`, so there is no cycle); `edca_rules.month_end_closes`.
- Produces:
  - `episodes(mask: pd.Series, gap: int = 21) -> int`: runs of True whose positions are at most `gap` rows apart count as one.
  - `month_table(close: pd.Series, sma_window: int = 200, high_window: int = 252) -> pd.DataFrame`, indexed by each month-end that has a next trading day and ≥ `sma_window` bars. Columns: `exec_date` (next trading day), `exec_price`, `month_return` (that month's return), `ext`, `drawdown`. Vectorised with rolling windows. It must equal `edca_rules.month_end_signal` on data truncated to that date (test).
  - `simulate(table: pd.DataFrame, variant: str, base: float, step: float, tp: TakeProfit | None, deploy: Deploy | None, cost: float, cash_rate: pd.Series | None) -> tuple[float, float]` returns `(terminal_wealth, cash_share)` for `variant` in `("dca", "edca", "cycle")`. Algorithm per row, in order:

```text
cash *= 1 + rate/12            # rate = cash_rate as of the decision date (0 when None)
cash += base
dca:   buy = base
edca:  buy = edca_amount(month_return, base, step)
cycle: buy = edca_amount(month_return, base, step)
       if tp and ext > tp.level and shares > 0:
           sold = shares * tp.sell_fraction; shares -= sold
           cash += sold * exec_price * (1 - cost); buy = 0
       elif deploy and drawdown <= -deploy.level:
           buy += deploy.fraction * max(cash - buy, 0)
buy = min(buy, cash); shares += buy * (1 - cost) / exec_price; cash -= buy
terminal = shares * last exec_price + cash
```

  - `cycle_replay(close, base, step, tp, deploy, horizons=(36, 60), cost=FEE_PER_SIDE, cash_rate=None) -> pd.DataFrame` with one row per (variant, horizon, cash in `("0%", "DFF")`, the DFF rows only when `cash_rate` is given). Columns: `variant, horizon, cash, starts, median_vs_dca, p10, p90, win_rate, cash_share_end, status`. `median_vs_dca` etc. are `wealth / dca_wealth - 1` over every start month. A horizon longer than the table has `status="insufficient"` and NaN numbers; otherwise `status="ok"`. `reserve_start_usd` is not used (every variant starts at cash 0).
  - `cycle_replay_md(name: str, close: pd.Series, table: pd.DataFrame, tp: TakeProfit | None, deploy: Deploy | None) -> str`:
    - Heading `"## Replay รอบซื้อ-ขาย {name}"`.
    - The table.
    - Episode counts on daily `ext > tp.level` and `drawdown <= -deploy.level`: `"- take_profit เกิด {n} ครั้ง (episode) ใน {start}–{end}"`, likewise `deploy`.
    - `"- หลักฐานไม่พอ: เงื่อนไขเกิดน้อยกว่า 3 ครั้ง"` when either count is below 3.
    - The fixed line `"- replay เริ่มเงินสด 0 ทุกแบบ (ไม่รวม reserve_start_usd) และเป็นอดีต ไม่ใช่การพยากรณ์; ไม่ใช้ปรับระดับ"`.
  - `edca._cash_rate() -> pd.Series | None`: `fred.fetch_fred_series("DFF") / 100`, or None on any error.
  - `main --replay`:
    - Fetches `weights` plus `plan.replay_proxy` with `args.period`.
    - For each fund and the proxy, renders `cycle_replay_md` with `cycle_replay(close, base share, step share, plan.take_profit, plan.deploy, cost=args.cost, cash_rate=_cash_rate())`.
    - Passes the blocks to `edca_md(cycle_replays=...)`.
    - Parses `--cost` (float, default `FEE_PER_SIDE`).

- [ ] **Step 1: Write the failing tests**

```python
def _walk(n=900, seed=0, drift=0.0005, vol=0.02):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(drift, vol, n))), index=idx)

def test_episodes_merge_runs_within_the_gap():
    m = pd.Series(False, index=range(200))
    m[0:5] = True; m[20:23] = True; m[100:102] = True
    assert edca_replay.episodes(m) == 2 and edca_replay.episodes(m, gap=5) == 3

def test_month_table_matches_the_live_signal():
    s = _walk()
    t = edca_replay.month_table(s)
    for d in t.index[::9]:
        sig = edca_rules.month_end_signal(s.loc[:d], d.to_period("M") + 1)
        assert t.loc[d, "ext"] == pytest.approx(sig.ext) and t.loc[d, "drawdown"] == pytest.approx(sig.drawdown)
        assert t.loc[d, "exec_date"] == s.index[s.index.get_loc(d) + 1]

def test_dca_against_itself_is_zero_and_a_steady_rise_leaves_edca_behind():
    s = _walk(n=2600, drift=0.0008, vol=0.0)  # a straight rise: every month is up
    r = edca_replay.cycle_replay(s, 300, 150, None, None)
    ok = r[r["status"] == "ok"].set_index(["variant", "horizon", "cash"])
    assert ok.loc[("dca", 36, "0%"), "median_vs_dca"] == 0.0
    assert ok.loc[("edca", 36, "0%"), "median_vs_dca"] < 0 and ok.loc[("edca", 36, "0%"), "cash_share_end"] > 0

def test_a_horizon_longer_than_the_history_is_reported_not_computed():
    r = edca_replay.cycle_replay(_walk(n=40 * 21 + 210), 300, 150, None, None)
    row = r[(r["variant"] == "edca") & (r["horizon"] == 60)].iloc[0]
    assert row["status"] == "insufficient" and np.isnan(row["median_vs_dca"])

def test_take_profit_in_the_replay_sells_and_pauses_the_buy():
    t = pd.DataFrame({"exec_date": pd.bdate_range("2026-01-02", periods=2), "exec_price": [100.0, 100.0],
                      "month_return": [-0.1, 0.1], "ext": [0.0, 0.9], "drawdown": [0.0, 0.0]})
    w, cash = edca_replay.simulate(t, "cycle", 300, 150, edca.TakeProfit(0.5, 0.5), None, 0.0, None)
    # month 1: rule asks 450, cash is 300 → 3 sh, cash 0; month 2: +300, sell 1.5 sh → cash 450, no buy
    assert w == pytest.approx(1.5 * 100 + 450) and cash == pytest.approx(450 / 600)

def test_cash_earning_a_rate_lifts_the_variant_that_holds_cash():
    s = _walk(n=1800)
    rate = pd.Series(0.12, index=s.index)
    r = edca_replay.cycle_replay(s, 300, 150, None, None, horizons=(36,), cash_rate=rate)
    ok = r[r["status"] == "ok"].set_index(["variant", "cash"])
    assert ok.loc[("edca", "DFF"), "median_vs_dca"] > ok.loc[("edca", "0%"), "median_vs_dca"]

def test_thin_evidence_is_said():
    s = _walk()
    tp = edca.TakeProfit(5.0, 0.25)  # never fires
    md = edca_replay.cycle_replay_md("AAA", s, edca_replay.cycle_replay(s, 300, 150, tp, None), tp, None)
    assert "## Replay รอบซื้อ-ขาย AAA" in md and "take_profit เกิด 0 ครั้ง" in md and "หลักฐานไม่พอ" in md
```

In `tests/test_edca.py`:

```python
def test_main_replay_renders_the_fund_and_its_proxy(tmp_path, monkeypatch):
    import json
    plan = tmp_path / "edca.yaml"
    plan.write_text(ONE_FUND_YAML + TP + "replay_proxy: PPP\n")
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps({"price_date": "2026-11-03", "rows": _HOLD}))
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: {t: _tp_closes() for t in tickers})
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    monkeypatch.setattr(edca, "_holdings", lambda: {})
    monkeypatch.setattr(edca, "_max_holdings_age_days", lambda: 7)
    monkeypatch.setattr(edca, "_cash_rate", lambda: None)
    stem = tmp_path / "e"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(tmp_path / "l.csv"),
            "--stem", str(stem), "--replay", "--cost", "0.001"]
    assert edca.main(args) == 0
    md = stem.with_suffix(".md").read_text()
    assert "## Replay รอบซื้อ-ขาย AAA" in md and "## Replay รอบซื้อ-ขาย PPP" in md
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/test_edca_replay.py tests/test_edca.py -k "replay" -v`
Expected: FAIL (`No module named 'edca_replay'`; unknown `--cost`).

- [ ] **Step 3: Implement `src/edca_replay.py` and the `main` wiring above**, with a module docstring that states the cash model and that the replay is evidence, never a tuner.

- [ ] **Step 4: Run all EDCA tests**

Run: `.venv/bin/python -m pytest tests/test_edca.py tests/test_edca_rules.py tests/test_edca_replay.py -q`
Expected: all pass.

---

### Task 7: Owner config, docs and live verification

**Files:**
- Modify: `config/target.yaml`, `config/edca.yaml`, `src/edca.py` (module docstring), `AGENTS.md` (the `src/edca.py` paragraph), `docs/AI_PLAYBOOK.md` (EDCA table row near line 47 and the `make edca` bullet near line 269)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Edit `config/target.yaml`** (everything above `rules:` stays, comments kept):
  - `as_of: "2026-11-15"`, `note: "owner 2026-11-15: ALL IN AIS (EDCA plan in config/edca.yaml); auto_select off"`.
  - `auto_select: false`.
  - Uncomment `on_trend_fail: keep` (the line under `rules:`).
  - `targets:` becomes exactly the block below, with the XBI / IGV / FDN rows removed:

```yaml
targets:                     # weights in percent; the remainder to 100 is CASH
# owner 2026-11-15: ALL IN AIS. XBI / IGV / FDN (auto 2026-11-13) removed; the auto swaps stay in
# analysis/target_changes.csv. review shows AIS as WAIT (theme cap, trend) — the EDCA plan buys anyway.
- ticker: AIS
  weight: 100
- ticker: TTXU
  freeze: true               # undecided: show facts, compute no trade
```

- [ ] **Step 2: Edit `config/edca.yaml`**:
  - `on_blocked: buy` with the comment `# owner 2026-11-15: ALL IN AIS — buy by the EDCA rule even when make review says WAIT / SELL / FROZEN`.
  - Replace the commented `funds:` example with `funds:` / `- {ticker: AIS, weight: 100}`.
  - Append the commented block below, verbatim, with no values:

```yaml
# --- Take profit and buy-back reserve (design 2026-11-15). The numbers are yours: until you
# --- fill them in, nothing is sold and the reserve is not spent. Fractions, not percent.
# reserve_start_usd:       # USD set aside as the starting reserve
# take_profit:             # sell part of the fund when the last month-end close is far above its SMA200
#   when: close_above_sma200_pct
#   level:                 # 0.5 = more than 50% above SMA200
#   sell_fraction:         # 0.25 = sell a quarter of the shares held
# deploy:                  # spend part of the reserve when the fund is far below its 252-day high
#   when: drawdown_from_high_pct
#   level:                 # 0.35 = 35% or more below the high
#   fraction:              # 0.5 = half of what is left, each month the condition holds
# replay_proxy:            # a longer-history fund to test your levels on, e.g. SOXX
```

- [ ] **Step 3: Update the docs**:
  - `src/edca.py` docstring: the monthly system now also sells on `take_profit`, spends the reserve on `deploy`, keeps the reserve in the ledger (`kind`, `reserve_flow_usd`, `reserve_usd`), and `--replay` adds the multi-start cycle replay.
  - `AGENTS.md`: add one sentence to the `src/edca.py` paragraph. It names `src/edca_rules.py` / `src/edca_replay.py`, says signals use the last completed month-end close, and says the owner's levels are never filled in for them.
  - `docs/AI_PLAYBOOK.md`: one line in each EDCA spot saying the same.

- [ ] **Step 4: Verify review honours the new target**

Run: `before=$(shasum analysis/target_changes.csv); make review; [ "$before" = "$(shasum analysis/target_changes.csv)" ] && echo unchanged; grep -n "| AIS |" data/review.md | head -2`
Expected: `unchanged` (no swap logged), and the AIS action row reads `| AIS | WAIT | cluster_cap; gate_fail_trend |`. No `ADD` row for XBI / IGV / FDN.

- [ ] **Step 5: Verify the live monthly run**

Run: `make edca && grep -n "ซื้อสวนผลของ review\|take_profit: ยังไม่ได้ตั้ง\|deploy: ยังไม่ได้ตั้ง\|| AIS |" data/edca.md && head -5 analysis/edca/ledger.csv`
Expected:
- The dissent line and both "ยังไม่ได้ตั้ง" lines are present.
- AIS has `status` `review ignored (WAIT: …)` and a positive `invest_now` (October 2026 was −20.3%, so 10,000 THB). At the 2026-10-30 close (59.58), AIS was 3.9% below its SMA200 and 32.6% below its 252-day high (88.41), so neither take profit nor a −35% deploy would fire this month.
- The ledger header has `kind`, and the 2026-11 IBB / SKYY / SMH rows are gone.

- [ ] **Step 6: Run the whole check**

Run: `make check`
Expected: ruff, pyright and pytest all pass. A failure in a file this plan did not touch is reported to the owner, not fixed.

- [ ] **Step 7: Report to the owner.** Say what changed and what the new `data/edca.md` says for this month. Remind them that the reserve and the levels wait for their numbers. Leave committing to them; the files carry earlier uncommitted work.
