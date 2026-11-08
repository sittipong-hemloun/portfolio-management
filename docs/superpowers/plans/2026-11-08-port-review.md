# Port Review (`make review`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `make review` applies the owner's `config/target.yaml` rules to their real holdings and writes `data/review.md`: gate status of held funds, challengers, drift, rule-implied actions (HOLD / ADD / TRIM / SELL / WAIT / FROZEN with USD and shares), and risk of current vs rule-implied mix.

**Architecture:** One new module `src/review.py` in the repo's existing pattern (pure functions + thin `__main__`, like `src/watch.py`). Business facts come from the latest pack via `runs.py`; trend and current values from fresh yfinance closes; entry / stop conditions are evaluated with `watch.check()`; risk with `holdings.compare_mixes()`. `holdings.yaml` is the only state.

**Tech Stack:** Python 3.13 (`.venv`), pandas, numpy, PyYAML, yfinance, pytest, ruff, pyright. No new dependency.

**Spec:** `docs/superpowers/specs/2026-11-08-port-review-design.md` — read it first; section numbers (§) below refer to it.

## Global Constraints

- Run Python only as `.venv/bin/python` or via `make` (a hook blocks bare `python`).
- `make check` (ruff lint + format check, `pyright --level error`, pytest) must pass before any task is called done. Tests are offline.
- No new dependency; `requirements.txt` unchanged.
- `from __future__ import annotations` at top; type hints on public functions; `snake_case` / `PascalCase` / `UPPER_CASE`.
- No threshold literal inside logic: every gate / band / age value comes from `Rules` (loaded from `config/target.yaml`). Function-parameter defaults are allowed only where named below.
- The code never invents a target weight and never adds a ticker to the mix; new tickers appear only in the challenger list.
- Output carries this line verbatim near the top: `ผลของกฎในไฟล์ของคุณ ไม่ใช่คำแนะนำ`
- Never commit anything under `data/`. Never edit `config/watchlist.yaml`. Never edit the scheduled task `portfolio-weekly-watch` without the owner's explicit OK (Task 8).
- **Shared checkout:** at plan time the working tree held another agent's uncommitted tooling work in `Makefile`, `AGENTS.md`, `CLAUDE.md`, `README.md`, `docs/AI_PLAYBOOK.md`, `.claude/skills/cio-brief/SKILL.md`, `pyproject.toml`. Start execution only after that work is committed (or branch from it); do not stage or commit files you did not change in your task.

## Review Focus

1. A target ticker that is not in the pack (not on the watchlist): business gate `unknown`, trend gate still computed from fresh closes; nothing crashes (test in Task 3 and Task 4).
2. A held ticker with no fresh price: weights over a partial total are wrong, so `current_weights` raises `ValueError` naming the ticker; the CLI exits with that message (Task 4).
3. yfinance trailing `NaN` close: the trend gate uses the last real close (Task 3).
4. All-cash account after selling (empty `holdings:` list but `cash_usd` set): the review still runs; `load_holdings(..., allow_empty=True)` is the only path that accepts it (Task 1, Task 4).
5. Owner writes `ticker: CASH` in `targets`: rejected with a clear `ValueError` (the remainder is cash) (Task 2).

---

### Task 1: `cash_usd` in holdings

**Files:**
- Modify: `src/holdings.py` (`load_holdings`, new `cash_usd`)
- Modify: `tests/test_holdings.py`

**Interfaces:**
- Produces: `load_holdings(path: Path | str | None = None, allow_empty: bool = False) -> dict` — unchanged behaviour when `allow_empty` is False; when True, an empty / missing `holdings:` list is accepted (returned as `[]`).
- Produces: `cash_usd(doc: Mapping) -> float | None` — top-level `cash_usd` as float; `None` when absent; `ValueError` when negative or not a number.

- [ ] **Step 1: Write the failing tests** in `tests/test_holdings.py`

```python
def test_cash_usd_reads_value_and_absence(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("cash_usd: 1234.5\nholdings:\n- {ticker: ais, shares: 1, cost_usd: 1}\n")
    assert h.cash_usd(h.load_holdings(p)) == 1234.5
    p.write_text("holdings:\n- {ticker: ais, shares: 1, cost_usd: 1}\n")
    assert h.cash_usd(h.load_holdings(p)) is None

def test_cash_usd_rejects_negative(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("cash_usd: -1\nholdings:\n- {ticker: ais, shares: 1, cost_usd: 1}\n")
    with pytest.raises(ValueError):
        h.cash_usd(h.load_holdings(p))

def test_allow_empty_accepts_all_cash_account(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("cash_usd: 2500\nholdings: []\n")
    with pytest.raises(ValueError):
        h.load_holdings(p)
    doc = h.load_holdings(p, allow_empty=True)
    assert doc["holdings"] == [] and h.cash_usd(doc) == 2500.0
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_holdings.py -v` — expect the three new tests to FAIL (`cash_usd` / `allow_empty` undefined), the rest PASS.
- [ ] **Step 3: Implement** both in `src/holdings.py`. Keep `account_total_gaps` and every existing caller untouched.
- [ ] **Step 4: Run** `make check` — expect PASS.
- [ ] **Step 5: Commit**

```bash
git add src/holdings.py tests/test_holdings.py
git commit -m "feat(holdings): optional cash_usd and all-cash accounts"
```

---

### Task 2: `config/target.yaml` and its loader

**Files:**
- Create: `config/target.yaml` — exactly the §6 example (IBB 35 with `wait_for close_below 212.00` / `exit_if close_below 196.04`; SKYY 35 with `wait_for close_above 155.76` / `exit_if close_below 135.23`; SMH 30 with `wait_for close_above_sma200`; TTXU and AIS `freeze: true`), plus `min_fund_cov: 0.5` under `rules`.
- Create: `src/review.py` (module docstring stating the §1 boundary, dataclasses, `load_target`)
- Create: `tests/test_review.py`

**Interfaces:**
- Produces (in `src/review.py`):

```python
TARGET_PATH = _ROOT / "config" / "target.yaml"
GATE_POLICIES = ("cash", "keep")

@dataclass(frozen=True)
class Rules:
    band_pp: float = 5.0
    min_growth: float = 0.0
    slow_growth: float = 0.07
    min_coverage: float = 0.5
    min_fund_cov: float = 0.5
    fresh_death_cross_days: int = 10
    on_gate_fail: str = "cash"
    on_unknown: str = "keep"
    max_pack_age_days: int = 14
    max_holdings_age_days: int = 7

@dataclass(frozen=True)
class TargetRow:
    ticker: str
    weight: float | None          # percent; None only when freeze
    freeze: bool = False
    wait_for: dict | None = None  # watch.py condition dict: ticker, when, level, note
    exit_if: dict | None = None
    on_gate_fail: str | None = None
    on_unknown: str | None = None

@dataclass(frozen=True)
class Target:
    as_of: str | None
    rules: Rules
    rows: list[TargetRow]

def load_target(path: Path | str | None = None) -> Target: ...
```

- Condition dicts use `watch.py`'s shape and kinds (`watch.KINDS`, `watch.SMA_KINDS`): `{"ticker", "when", "level", "note"}`; `level` required unless the kind is in `SMA_KINDS`; `note` is `"wait_for"` / `"exit_if"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_real_target_file_loads():
    t = rv.load_target()
    assert [r.ticker for r in t.rows] == ["IBB", "SKYY", "SMH", "TTXU", "AIS"]
    ibb = t.rows[0]
    assert ibb.weight == 35 and ibb.wait_for["when"] == "close_below" and ibb.wait_for["level"] == 212.0
    assert ibb.exit_if["level"] == 196.04
    assert t.rows[3].freeze and t.rows[3].weight is None
    assert t.rules.band_pp == 5 and t.rules.on_gate_fail == "cash"

@pytest.mark.parametrize("body", [
    "targets:\n- {ticker: A, weight: 60}\n- {ticker: B, weight: 41}\n",          # sum > 100
    "targets:\n- {ticker: A, weight: 10, freeze: true}\n",                       # freeze + weight
    "targets:\n- {ticker: A, weight: 10}\n- {ticker: a, weight: 10}\n",          # duplicate (case-insensitive)
    "targets:\n- {ticker: A, weight: 0}\n",                                      # weight not > 0
    "targets:\n- {ticker: A}\n",                                                 # no weight, not frozen
    "targets:\n- {ticker: CASH, weight: 10}\n",                                  # CASH is the remainder
    "targets:\n- {ticker: A, weight: 10, wait_for: {when: close_above}}\n",      # missing level
    "targets:\n- {ticker: A, weight: 10, exit_if: {when: crosses, level: 1}}\n", # unknown kind
    "rules: {on_gate_fail: sell}\ntargets:\n- {ticker: A, weight: 10}\n",        # bad policy
    "rules: {band_pp: -1}\ntargets:\n- {ticker: A, weight: 10}\n",               # out of range
    "rules: {min_coverage: 1.5}\ntargets:\n- {ticker: A, weight: 10}\n",         # out of range
])
def test_load_target_rejects(tmp_path, body):
    p = tmp_path / "t.yaml"; p.write_text(body)
    with pytest.raises(ValueError):
        rv.load_target(p)

def test_frozen_weight_does_not_count_toward_100(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text("targets:\n- {ticker: A, weight: 100}\n- {ticker: B, freeze: true}\n")
    assert rv.load_target(p).rows[1].freeze
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_review.py -v` — expect FAIL (module missing).
- [ ] **Step 3: Implement** the dataclasses and `load_target` in `src/review.py`. Unknown keys under `rules` raise `ValueError` (typos must not silently fall back to defaults). Ranges: `band_pp ≥ 0`; `min_coverage`, `min_fund_cov` in [0, 1]; ages and `fresh_death_cross_days` ≥ 0; policies in `GATE_POLICIES`.
- [ ] **Step 4: Run** `make check` — expect PASS.
- [ ] **Step 5: Commit**

```bash
git add config/target.yaml src/review.py tests/test_review.py
git commit -m "feat(review): owner target file and loader"
```

---

### Task 3: The gate (§7)

**Files:**
- Modify: `src/review.py`
- Modify: `tests/test_review.py`

**Interfaces:**
- Consumes: `Rules` (Task 2); `analytics.sma`, `analytics.last_ma_cross`.
- Produces:

```python
def business_gate(ticker: str, fundamentals: pd.DataFrame | None,
                  facts: pd.DataFrame | None, rules: Rules) -> dict:
    """Keys: metric, cov, via (str | None), fund_cov, low_fund_cov (bool),
    breadth, trailing, profitable, status ('pass'|'fail'|'unknown'), slow (bool), flip (str | None)."""

def trend_status(close_vs_sma200: float | None, cross_dir: str | None,
                 cross_days: int | None, rules: Rules) -> tuple[str, list[str]]:
    """('pass'|'fail'|'unknown', fail reasons ⊆ ['below_sma200', 'fresh_death_cross'])."""

def trend_gate(close: pd.Series, rules: Rules, sma_window: int = 200, fast: int = 50) -> dict:
    """Keys: last_close, bar_date, sma200, close_vs_sma200, cross_dir, cross_days,
    status, fail (list[str]), flip (str | None)."""

def gate_verdict(business: dict, trend: dict) -> tuple[str, list[str]]:
    """('pass'|'fail'|'unknown', reasons ⊆ ['gate_fail_business', 'gate_fail_trend',
    'gate_fail_death_cross']). Any fail -> 'fail' (even if the other is unknown);
    else any unknown -> 'unknown'."""

def gate(ticker: str, close: pd.Series | None, fundamentals: pd.DataFrame | None,
         facts: pd.DataFrame | None, rules: Rules) -> dict:
    """{'business': dict, 'trend': dict, 'verdict': str, 'reasons': list[str]}.
    `close` None or empty -> trend status 'unknown'. Later tasks consume this shape as `gates[ticker]`."""

def gate_table(gates: Mapping[str, dict], tickers: list[str]) -> pd.DataFrame:
    """Section 1 rows, index = tickers: verdict, metric, via, cov, fund_cov, low_fund_cov,
    breadth, close_vs_sma200, cross_dir, cross_days, flip ('; '-joined business + trend flips)."""
```

- Columns used (pack): `est_rev_growth_1y_lookthru`, `est_rev_growth_1y_lookthru_cov`, `weight_covered`, `est_eps_up90_1y_share`, `rev_growth_lookthru`, `profitable_share_of_covered` (fundamentals, index `etf`); `letf_underlying` (facts, index `ticker`). `fund_cov = weight_covered × est_rev_growth_1y_lookthru_cov`.
- Fallback: own `cov < min_coverage` and `letf_underlying` set and present in fundamentals → use the underlying's row, `via = underlying`.
- Flip text: trend → `"close > {sma200:.2f} (SMA200, {pct:+.1%})"`; business → `"consensus > {min_growth:.0%} (now {metric:+.1%})"`.

- [ ] **Step 1: Write the failing tests** (synthetic frames built in the test file; numbers from the 11-08 pack)

```python
def _fund(**rows):  # etf -> dict of columns
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("etf")

R = rv.Rules()

def test_letf_falls_back_to_underlying():
    f = _fund(URAA={"est_rev_growth_1y_lookthru": np.nan, "est_rev_growth_1y_lookthru_cov": 0.0, "weight_covered": 0.231},
              URA={"est_rev_growth_1y_lookthru": 0.0994, "est_rev_growth_1y_lookthru_cov": 0.761, "weight_covered": 0.492})
    x = pd.DataFrame({"letf_underlying": ["URA", np.nan]}, index=pd.Index(["URAA", "URA"], name="ticker"))
    b = rv.business_gate("URAA", f, x, R)
    assert b["via"] == "URA" and b["status"] == "pass" and b["metric"] == pytest.approx(0.0994)

def test_own_row_used_without_underlying_and_low_fund_cov_only_flags():
    f = _fund(TTXU={"est_rev_growth_1y_lookthru": 0.1377, "est_rev_growth_1y_lookthru_cov": 1.0, "weight_covered": 0.072})
    b = rv.business_gate("TTXU", f, None, R)
    assert b["via"] is None and b["status"] == "pass"
    assert b["fund_cov"] == pytest.approx(0.072) and b["low_fund_cov"] is True

def test_business_unknown_and_slow():
    f = _fund(A={"est_rev_growth_1y_lookthru": 0.2, "est_rev_growth_1y_lookthru_cov": 0.3, "weight_covered": 1.0},
              B={"est_rev_growth_1y_lookthru": 0.05, "est_rev_growth_1y_lookthru_cov": 0.9, "weight_covered": 1.0},
              C={"est_rev_growth_1y_lookthru": -0.01, "est_rev_growth_1y_lookthru_cov": 0.9, "weight_covered": 1.0})
    assert rv.business_gate("A", f, None, R)["status"] == "unknown"
    assert rv.business_gate("ZZZ", f, None, R)["status"] == "unknown"      # not in pack (Review Focus 1)
    b = rv.business_gate("B", f, None, R); assert b["status"] == "pass" and b["slow"] is True
    c = rv.business_gate("C", f, None, R); assert c["status"] == "fail" and "now -1.0%" in c["flip"]

@pytest.mark.parametrize("vs, d, days, status, fail", [
    (0.067, "up", 102, "pass", []),
    (-0.111, "up", 342, "fail", ["below_sma200"]),
    (0.05, "down", 10, "fail", ["fresh_death_cross"]),   # = fresh_death_cross_days -> veto
    (0.05, "down", 11, "pass", []),
    (0.05, None, None, "pass", []),                       # no cross in history (AIS / TTXU)
    (None, None, None, "unknown", []),
])
def test_trend_status(vs, d, days, status, fail):
    assert rv.trend_status(vs, d, days, R) == (status, fail)

def test_trend_gate_on_closes_skips_trailing_nan_and_short_history():
    idx = pd.bdate_range("2025-01-01", periods=260)
    up = pd.Series(np.linspace(100, 160, 260), index=idx)
    g = rv.trend_gate(pd.concat([up, pd.Series([np.nan], index=[idx[-1] + pd.offsets.BDay()])]), R)
    assert g["status"] == "pass" and g["last_close"] == pytest.approx(160.0)   # Review Focus 3
    assert rv.trend_gate(up.tail(150), R)["status"] == "unknown"
    down = pd.Series(np.linspace(160, 100, 260), index=idx)
    g = rv.trend_gate(down, R)
    assert g["status"] == "fail" and g["flip"].startswith("close > ")

def test_gate_verdict_combines():
    assert rv.gate_verdict({"status": "pass"}, {"status": "pass", "fail": []}) == ("pass", [])
    assert rv.gate_verdict({"status": "unknown"}, {"status": "fail", "fail": ["below_sma200"]}) == ("fail", ["gate_fail_trend"])
    assert rv.gate_verdict({"status": "fail"}, {"status": "fail", "fail": ["fresh_death_cross"]}) == ("fail", ["gate_fail_business", "gate_fail_death_cross"])
    assert rv.gate_verdict({"status": "unknown"}, {"status": "pass", "fail": []}) == ("unknown", [])

def test_gate_without_closes_and_gate_table():
    f = _fund(A={"est_rev_growth_1y_lookthru": 0.2, "est_rev_growth_1y_lookthru_cov": 0.9, "weight_covered": 1.0})
    g = rv.gate("A", None, f, None, R)
    assert g["trend"]["status"] == "unknown" and g["verdict"] == "unknown"
    t = rv.gate_table({"A": g}, ["A"])
    assert t.loc["A", "verdict"] == "unknown" and "flip" in t.columns
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_review.py -v` — expect the new tests to FAIL.
- [ ] **Step 3: Implement** the six functions. `trend_gate` does `close.dropna()` first and maps `cross_days` from `analytics.last_ma_cross(...)["days_since"]`.
- [ ] **Step 4: Run** `make check` — expect PASS.
- [ ] **Step 5: Commit** `git add src/review.py tests/test_review.py && git commit -m "feat(review): business and trend gate"`

---

### Task 4: Current weights, conditions, effective targets, actions (§8)

**Files:**
- Modify: `src/review.py`
- Modify: `tests/test_review.py`

**Interfaces:**
- Consumes: Task 1 (`holdings.positions_frame`, `holdings.mark_to_prices`, `holdings.cash_usd`), Task 2 (`Target`, `TargetRow`, `Rules`), Task 3 (gate dicts and `gate_verdict`), `watch.check`.
- Produces:

```python
def current_weights(positions: pd.DataFrame, prices: Mapping[str, float],
                    cash: float | None) -> tuple[pd.DataFrame, float]:
    """Frame indexed by ticker: shares, price_usd, value_usd, current_pct (of positions + cash).
    Returns (frame, total_usd). ValueError naming every held ticker (shares > 0) without a price."""

def evaluate_conditions(target: Target, closes: pd.DataFrame,
                        breadth: Mapping[str, float] | None,
                        breadth_date: str | None) -> dict[tuple[str, str], dict]:
    """Key (ticker, 'wait_for' | 'exit_if') -> {met: bool | None, distance: float | None,
    level: float | None, error: str | None, when: str}. Uses watch.check(lookback=1)."""

def effective_targets(cur: pd.DataFrame, target: Target,
                      gates: Mapping[str, dict],
                      conds: Mapping[tuple[str, str], dict]) -> pd.DataFrame:
    """Index = held ∪ targeted tickers (held first, file order; then targets order).
    Columns: held (bool), current_pct (0 when not held), target_pct (NaN if not targeted / frozen),
    effective_pct, reasons (list[str], every reason that applies), primary_reason (str | None).
    `gates[t]` is Task 3's `gate()` dict; a ticker missing from `gates` counts as verdict 'unknown'."""

def actions(eff: pd.DataFrame, prices: Mapping[str, float], total_usd: float,
            band_pp: float) -> pd.DataFrame:
    """eff + columns gap_pp (effective − current), action ('HOLD'|'ADD'|'TRIM'|'SELL'|'WAIT'|'FROZEN'),
    from_pct, to_pct, trade_usd (rounded to cents, 0 for HOLD/WAIT/FROZEN),
    trade_shares (trade_usd / price, NaN if no price).
    Appends a 'CASH' row: effective_pct = 100 − Σ effective_pct, current_pct = cash share, no action."""
```

- Effective-target rules = the §8 table, rows 1–9, first match wins; `reasons` also collects every later reason that applies (gate reasons are always added for a gate `fail` / `unknown`). Reason strings exactly: `frozen`, `not_in_target`, `stop_hit`, `gate_fail_business`, `gate_fail_trend`, `gate_fail_death_cross`, `gate_unknown`, `in_stop_zone`, `waiting`.
- Per-row `on_gate_fail` / `on_unknown` override `rules`.
- A condition with `met is None` (no price / no breadth): `wait_for` counts as **not met**; `exit_if` counts as **not met** and adds reason `condition_error` (rendered as a warning in Task 6).
- Action table = §8 action table; band edge: `|current − effective| == band_pp` → `HOLD`.

- [ ] **Step 1: Write the failing tests**

```python
def _cur(rows):  # ticker -> (shares, price)
    pos = pd.DataFrame({"shares": [s for s, _ in rows.values()], "cost_usd": 1.0},
                       index=pd.Index(list(rows), name="ticker"))
    return pos, {t: p for t, (_, p) in rows.items()}

def test_current_weights_include_cash_and_reject_missing_price():
    pos, px = _cur({"A": (10, 10.0)})
    cur, total = rv.current_weights(pos, px, 100.0)
    assert total == 200.0 and cur.loc["A", "current_pct"] == pytest.approx(50.0)
    with pytest.raises(ValueError, match="B"):
        rv.current_weights(*_cur({"A": (1, 1.0), "B": (1, np.nan)}), None)   # Review Focus 2

def test_current_weights_all_cash():                                      # Review Focus 4
    cur, total = rv.current_weights(pd.DataFrame(columns=["shares", "cost_usd"]).rename_axis("ticker"), {}, 500.0)
    assert total == 500.0 and cur.empty
```

Then one parametrized test over the §8 table, building `cur`, a one-row `Target`, `gates` (dicts with `verdict` / `reasons` / `business` / `trend`) and `conds` by hand and asserting `(effective_pct, primary_reason, action)`:

| case | held | row | verdict | conds | expect |
|---|---|---|---|---|---|
| frozen | yes 6% | `freeze` | fail | — | (6, `frozen`, `FROZEN`), trade_usd 0 |
| not in target | yes 88% | none | fail trend | — | (0, `not_in_target`, `SELL`), reasons ⊇ {`not_in_target`, `gate_fail_trend`} |
| stop hit | yes 35% | 35 + exit_if | pass | exit met | (0, `stop_hit`, `SELL`) |
| gate fail cash | yes 35% | 35 | fail business | — | (0, `gate_fail_business`, `SELL`) |
| gate fail keep (row override) | yes 35% | 35, `on_gate_fail: keep` | fail | — | (35, `gate_fail_business`, `HOLD`) |
| unknown keep | yes 29% | 35 | unknown | — | (35, `gate_unknown`, `ADD`) |
| stop zone | no | 35 + exit_if | pass | exit met | (0, `in_stop_zone`, `WAIT`) |
| waiting | no | 35 + wait_for | pass | wait not met | (0, `waiting`, `WAIT`) |
| wait ignored once held | yes 35% | 35 + wait_for | pass | wait not met | (35, None, `HOLD`) |
| not held gate fail | no | 35 | fail | — | (0, `gate_fail_trend`, `WAIT`) |
| entry | no | 35 + wait_for | pass | wait met | (35, None, `ADD`), trade_usd = 0.35 × total |
| band edge | yes 30% | 35 | pass | — | (35, None, `HOLD`) |
| over band | yes 29.99% | 35 | pass | — | (35, None, `ADD`) |
| trim | yes 45% | 35 | pass | — | (35, None, `TRIM`), trade_usd < 0 |
| condition error | yes 35% | 35 + exit_if | pass | exit `met None` | (35, None, `HOLD`), reasons ∋ `condition_error` |
| target not in pack | no | 35 | unknown (business) + pass (trend) | — | (0, `gate_unknown`, `WAIT`) — Review Focus 1 |

```python
def test_cash_row_is_the_remainder():
    # held A 88% (not in target) + targets IBB 35 waiting, SKYY 35 waiting -> CASH effective 100
    ...
    assert out.loc["CASH", "effective_pct"] == pytest.approx(100.0)

def test_evaluate_conditions_uses_watch_vocabulary():
    # IBB closes ending at 213.63 -> wait_for close_below 212 not met, distance ≈ +0.0077
    ...
    assert c[("IBB", "wait_for")]["met"] is False and c[("IBB", "wait_for")]["distance"] == pytest.approx(213.63 / 212 - 1, abs=1e-4)
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_review.py -v` — expect the new tests to FAIL.
- [ ] **Step 3: Implement** the four functions. `current_weights` reuses `holdings.mark_to_prices` for value, then divides by positions + cash.
- [ ] **Step 4: Run** `make check` — expect PASS.
- [ ] **Step 5: Commit** `git add src/review.py tests/test_review.py && git commit -m "feat(review): effective targets and rule-implied actions"`

---

### Task 5: Challengers and replacement options (§9, §8 options)

**Files:**
- Modify: `src/review.py`
- Modify: `tests/test_review.py`

**Interfaces:**
- Consumes: Task 3 gate dicts; pack `facts` (`group`, `letf_leverage`), `correlation_1y.csv` loaded as a square frame (index and columns = tickers).
- Produces:

```python
def challengers(facts: pd.DataFrame, gates: Mapping[str, dict], exclude: set[str],
                corr_1y: pd.DataFrame | None, mix_corr: pd.Series | None,
                same_bet_rho: float = 0.9) -> pd.DataFrame:
    """Passing funds (verdict 'pass') not in `exclude` (held ∪ targeted), sorted by business
    metric desc. Columns: group, metric, via, cov, fund_cov, low_fund_cov, breadth, trailing,
    close_vs_sma200, leverage, same_bet_as (comma-joined passing, non-excluded tickers with
    ρ ≥ same_bet_rho, excluding itself), corr_to_rule_mix (from `mix_corr`, NaN when None).
    `gates[t]` is Task 3's `gate()` dict."""

def corr_to_mix(returns: pd.DataFrame, mix: Mapping[str, float]) -> pd.Series:
    """1y daily-return correlation of every column with the non-CASH part of `mix`
    (weights rescaled). All-NaN Series when that part is empty."""

def replacement_options(ticker: str, facts: pd.DataFrame, ranked: pd.DataFrame, n: int = 3) -> list[str]:
    """Top n of `ranked` in `ticker`'s group; if none there, the top n overall."""
```

- [ ] **Step 1: Write the failing tests.** Fixtures in the test file: `facts` with `group` — SKYY / IGV / CIBR / XSW = `software`, PHO = `water`, URA / URAA = `energy_transition`, UUP = `macro`, AIS = `ai_automation`; `gates` built with Task 3's dict shape and the metrics in the comment below; `corr` a symmetric frame with ρ(IGV, CIBR) = 0.95, ρ(SKYY, IGV) = 0.91, all other off-diagonal 0.3; `ranked = rv.challengers(facts, gates, {"SKYY", "AIS"}, corr, None)`; `rets` a small frame of synthetic daily returns.

```python
def test_challengers_exclude_held_targeted_unknown_and_failing():
    # gates: SKYY pass .246 (targeted), IGV pass .211, CIBR pass .19, PHO pass .084, URA fail, UUP unknown, AIS pass (held)
    out = rv.challengers(facts, gates, exclude={"SKYY", "AIS"}, corr_1y=corr, corr_to_mix=None)
    assert list(out.index) == ["IGV", "CIBR", "PHO"]
    assert out.loc["IGV", "same_bet_as"] == "CIBR"       # ρ(IGV, CIBR) = 0.95 ≥ 0.9; SKYY excluded
    assert out.loc["PHO", "same_bet_as"] == ""

def test_replacement_options_same_group_then_overall():
    assert rv.replacement_options("XSW", facts, ranked) == ["IGV", "CIBR"]          # software group
    assert rv.replacement_options("URAA", facts, ranked) == ["IGV", "CIBR", "PHO"]  # no energy passer

def test_corr_to_mix_empty_part_is_nan():
    assert rv.corr_to_mix(rets, {"CASH": 1.0}).isna().all()
```

- [ ] **Step 2: Run** — expect FAIL. **Step 3: Implement.** **Step 4: Run** `make check` — expect PASS.
- [ ] **Step 5: Commit** `git add src/review.py tests/test_review.py && git commit -m "feat(review): challengers and replacement options"`

---

### Task 6: Warnings and the markdown report (§10)

**Files:**
- Modify: `src/review.py`
- Modify: `tests/test_review.py`

**Interfaces:**
- Consumes: outputs of Tasks 3–5; `digest.frame_md`; `holdings.compare_mixes` output (summary frame, per-mix dict).
- Produces:

```python
def staleness_warnings(price_date: str, pack_date: str | None, holdings_as_of: str | None,
                       rules: Rules, missing_from_watchlist: list[str],
                       cash_present: bool, condition_errors: list[str]) -> list[str]:
    """Holdings-age warning first when holdings_as_of is older than max_holdings_age_days vs
    price_date (calendar days); then pack age > max_pack_age_days, no pack, missing tickers,
    cash_usd absent, each condition error."""

def review_md(*, price_date: str, pack_date: str | None, holdings_as_of: str | None,
              warnings: list[str], held_gates: pd.DataFrame, challengers: pd.DataFrame,
              n_passing: int, actions: pd.DataFrame, options: Mapping[str, list[str]],
              risk_summary: pd.DataFrame | None, risk_per_mix: Mapping[str, pd.DataFrame] | None) -> str: ...
```

- Section headings exactly (in this order): `# Port review`, `## 1. ตัวที่ถือ: ผ่าน gate ไหม`, `## 2. ตัวท้าชิง`, `## 3. Drift จากเป้า`, `## 4. การปรับตามกฎของคุณ`, `## 5. Risk: พอร์ตตอนนี้ vs พอร์ตตามกฎ`, `## 6. ข้อจำกัด`. Header block lists price date, pack date, holdings `as_of`, then the verbatim line `ผลของกฎในไฟล์ของคุณ ไม่ใช่คำแนะนำ`, then warnings, each as `- **…**` (bold). Under every `SELL` in §4: `options, not chosen: A, B, C` (or `options, not chosen: none passing`). §6 states: one price source (yfinance), pack coverage, LETF proxy via underlying, "replay ≠ forecast".

- [ ] **Step 1: Write the failing tests**

```python
def test_holdings_age_warning_comes_first():
    w = rv.staleness_warnings("2026-11-06", "2026-11-08", "2026-10-02", rv.Rules(), ["XYZ"], False, [])
    assert "holdings.yaml" in w[0] and "2026-10-02" in w[0]
    assert any("XYZ" in x for x in w) and any("cash_usd" in x for x in w)
    assert rv.staleness_warnings("2026-11-06", "2026-11-08", "2026-11-05", rv.Rules(), [], True, []) == []

def test_pack_age_and_missing_pack():
    assert any("pack" in x for x in rv.staleness_warnings("2026-12-01", "2026-11-08", "2026-12-01", rv.Rules(), [], True, []))
    assert any("pack" in x for x in rv.staleness_warnings("2026-12-01", None, "2026-12-01", rv.Rules(), [], True, []))

# `sample_inputs` fixture: warnings ["holdings.yaml as_of 2026-10-02 ..."]; an `actions` frame with
# URAA SELL (reasons not_in_target, gate_fail_trend), AIS FROZEN, IBB WAIT, CASH row; options
# {"URAA": ["IGV", "CIBR", "PHO"]}; a 3-row challengers frame; n_passing 12; risk_summary None.
def test_review_md_layout(sample_inputs):
    md = rv.review_md(**sample_inputs)
    heads = [l for l in md.splitlines() if l.startswith("#")]
    assert heads[:7] == ["# Port review", "## 1. ตัวที่ถือ: ผ่าน gate ไหม", "## 2. ตัวท้าชิง",
                         "## 3. Drift จากเป้า", "## 4. การปรับตามกฎของคุณ",
                         "## 5. Risk: พอร์ตตอนนี้ vs พอร์ตตามกฎ", "## 6. ข้อจำกัด"]
    assert "ผลของกฎในไฟล์ของคุณ ไม่ใช่คำแนะนำ" in md
    assert md.index("- **") < md.index("## 1.")                 # warnings above section 1
    assert "options, not chosen: IGV, CIBR, PHO" in md            # under URAA's SELL
```

- [ ] **Step 2: Run** — expect FAIL. **Step 3: Implement.** **Step 4: Run** `make check` — expect PASS.
- [ ] **Step 5: Commit** `git add src/review.py tests/test_review.py && git commit -m "feat(review): warnings and markdown report"`

---

### Task 7: CLI, Makefile target, live run

**Files:**
- Modify: `src/review.py` (`__main__`)
- Modify: `Makefile` (`review` target + `.PHONY`)

**Interfaces:**
- Consumes: everything above; `runs.list_runs`, `runs.load_run`; `watch._breadth` pattern for breadth; `holdings.load_holdings(allow_empty=True)`, `holdings.missing_from_watchlist`, `holdings.aligned_returns`, `holdings.compare_mixes`, `holdings.parse_mix`; `runmeta.run_meta`, `runmeta.write_sidecar`; `etf_universe.universe_tickers()` for the watchlist.
- CLI flags: `--mix TEXT` (repeatable, added to the risk comparison), `--top N` (default 10), `--stem PATH` (default `data/review`), `--target PATH`, `--holdings PATH`.
- Flow: load target + holdings + latest pack (`correlation_1y.csv` read from the pack folder) → one `yf.download(held ∪ targeted ∪ pack tickers, period="2y", interval="1d", auto_adjust=True, progress=False)` (flat-vs-MultiIndex handled as in `holdings._download_closes`) → gates → conditions → weights (on `ValueError` exit with its message) → effective targets → actions → challengers + options → `compare_mixes({"current": …, "rule-implied": …, **--mix})` over `aligned_returns` of the non-CASH tickers → `review_md` → write `<stem>.md` and `runmeta.write_sidecar(<stem>.md, runmeta.run_meta())` → print the markdown.
- Makefile:

```make
review: ## your rules applied to your holdings -> data/review.md  (MIX="IBB=50,CASH=50" ARGS="--top 15")
	$(PY) src/review.py $(if $(MIX),--mix "$(MIX)") $(ARGS)
```

- [ ] **Step 1: Write a CLI smoke test** in `tests/test_review.py` that monkeypatches the download function to return synthetic closes and points `--target` / `--holdings` / `--stem` at `tmp_path` files; assert the written `.md` contains `## 4. การปรับตามกฎของคุณ` and a `.meta.json` sidecar exists. (Pattern: `tests/test_cli.py`.)
- [ ] **Step 2: Run** — expect FAIL. **Step 3: Implement** `__main__` and the Makefile target.
- [ ] **Step 4: Run** `make check` — expect PASS.
- [ ] **Step 5: Live run (network):** `make review`. Expected on today's data: first warning line names `holdings.yaml` as_of 2026-10-02; §4 shows URAA `SELL` with reasons `not_in_target`, `gate_fail_trend` and an options line; TTXU and AIS `FROZEN`; SKYY and SMH `WAIT` unless their triggers fired; IBB `WAIT` or `ADD` depending on whether the latest close is below 212. Paste the §4 table into the task report.
- [ ] **Step 6: Commit** `git add src/review.py tests/test_review.py Makefile && git commit -m "feat(review): make review CLI"`

---

### Task 8: Docs and operations

**Files:**
- Modify: `AGENTS.md` — in "Where things go", add after the facts-only bullet: `` `review` applies the owner's `config/target.yaml` rules to `config/holdings.yaml`: it prints rule-implied actions but never invents a target weight or adds a ticker to the mix; new tickers appear only as challengers. ``; add `review` to the `make help` comment in Commands.
- Modify: `README.md` file map — rows for `src/review.py` and `config/target.yaml`.
- Modify: `docs/AI_PLAYBOOK.md` §1 (commands) and §3b (past picks and the owner's mix) — one entry each for `make review` and how to read §4.
- Modify: `.claude/skills/cio-brief/SKILL.md` step 2 — add `make review` → `data/review.md` after `make holdings`.

- [ ] **Step 1:** Make the four edits. Keep them to the lines named; do not reflow other text.
- [ ] **Step 2: Run** `make check` — expect PASS.
- [ ] **Step 3: Commit** `git add AGENTS.md README.md docs/AI_PLAYBOOK.md .claude/skills/cio-brief/SKILL.md && git commit -m "docs: make review and config/target.yaml"`
- [ ] **Step 4: Ask the owner** whether to append `make review` after `make watch` in the scheduled task `portfolio-weekly-watch` (Sat 08:02). Edit it only on an explicit yes.
- [ ] **Step 5: Remind the owner** that `config/holdings.yaml` is stale (as_of 2026-10-02) and needs a fresh Dime! screenshot, including the cash balance for `cash_usd`.
