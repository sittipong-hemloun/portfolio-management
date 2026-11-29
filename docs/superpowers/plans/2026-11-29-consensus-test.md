# Consensus Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `make consensus-test` measures, point-in-time from 2021-05, whether funds whose holdings carry higher analyst consensus revenue growth (and more upward EPS revisions) went on to return more, next to the trailing-growth signal of `business_test` on the same dates.

**Architecture:** A new fetch-and-cache module (`src/dolthub.py`) reads weekly consensus snapshots from DoltHub's hosted SQL API, one snapshot date at a time, with symbols chunked under the 1,000-row limit. A new measurement module (`src/consensus_test.py`) turns snapshots into per-holding tables, builds fund panels with `business_test`'s existing machinery (slightly generalised), and reports rank IC, a gate split, a matched comparison with trailing growth, and the pre-registered verdict.

**Tech Stack:** Python 3.13 (`.venv/bin/python`), pandas, numpy, stdlib `urllib.request` + `json` (no new dependency), pytest offline.

**Spec:** `docs/superpowers/specs/2026-11-29-consensus-test-design.md` (Thai; owner approved 2026-11-29). Read it before Task 1.

## Global Constraints

- Run Python only as `.venv/bin/python` (or `make`); bare `python`/`pip` are blocked by a hook.
- No new dependency: HTTP via stdlib `urllib.request`; nothing added to `requirements.txt` / `pyproject.toml`; no `dolt` CLI.
- Tests are offline: every network call goes through an injectable `fetch`; tests never reach DoltHub, SEC or OpenFIGI.
- `from __future__ import annotations` at the top of each new module; type hints on public functions; module docstring states the job and the limits (as `business_test.py` does).
- Functions over ~60 lines are split into named steps (fetch → compute → assemble); this applies to the CLI `main` of `consensus_test.py`.
- Lint/format only files you touched (`.venv/bin/ruff check <paths>`); another session edits this repo concurrently. If `make check` fails on a file you did not touch, report it and leave it.
- Locked values (spec): `PIT_START = 2021-05-02`; `LAG_DAYS = 2`; consensus `STALE_DAYS = 35`; trailing stale stays `200`; revision look-back `REVISION_DAYS = 91`; snapshot fall-back at most 3 weeks; first month-end `2021-06-30`; `TOP_N = 25`; growth clip `(-0.9, 3.0)`; min coverage = `rules.min_coverage` (0.5); horizons `1m/3m/6m` = 21/63/126 bars; gate thresholds `rules.min_growth`, `rules.slow_growth`; DoltHub rows per query ≤ 900; retries ≤ 3; symbols allowed in SQL match `^[A-Z0-9.\-]+$`.
- Locked signal names: `cons_growth_wt` (primary), `cons_growth_med`, `eps_up_share`, `trailing_growth_wt`.
- Locked verdict for the primary (`cons_growth_wt` at `3m`): **evidence** if `mean_ic > 0` and `t_ic >= 2` and `ic_first_half > 0` and `ic_second_half > 0`; **no evidence** if `t_ic < 1` or the two halves have opposite signs; otherwise **inconclusive**; fewer than 2 periods → **not tested**.
- Do not change the gate, `prior_signals`, `config/target.yaml` or `config/watchlist.yaml`. Do not tune any locked value after seeing results.
- Raw DoltHub data stays under `data/.cache/dolthub/` (git-ignored). Never commit `data/`.
- **No commits without the owner's word.** Each task ends with a `make check` checkpoint instead of a commit; the final task asks the owner.

## Review Focus

1. **DoltHub fails mid-run** (HTTP error, timeout, `"query_execution_status": "Error"`): the run should finish, leave the failed symbols out of that snapshot, list them in the report, and not mark them as asked in the cache, so a re-run asks again. Owner: Task 2.
2. **Share-class spelling** (`BRK/B` from OpenFIGI, `BRK-B` in yfinance, `BRK.B` or `BRK` in DoltHub): a holding should match whichever spelling DoltHub uses, and two rows for one company should give one figure. Owner: Task 3.
3. **A missing Sunday snapshot** (gap in DoltHub): the month-end should fall back up to 3 weeks; with none found the month is NaN and reported, not a crash. Owner: Task 3.
4. **`--as-of` before the window** (e.g. `2021-05-15`): a clear exit message, not an empty traceback. Owner: Task 4.
5. **A re-run after a partial first run**: cached dates are not fetched again and only new symbols are asked. Owner: Task 2.

---

### Task 1: Generalise `business_test` for a second source

**Files:**
- Modify: `src/business_test.py` (`growth_on`, `metric_panel`, `business_test`, and the `__main__` block's CUSIP → CIK → revenue steps)
- Test: `tests/test_business_test.py`

**Interfaces:**
- Produces:
  - `growth_on(table: pd.DataFrame, day: pd.Timestamp, stale_days: int = STALE_DAYS, key: str = "cik") -> dict` — `{key value: growth}`; the key column is cast to `int` only when `key == "cik"`.
  - `metric_panel(histories, cik_of, growth, dates, top_n=TOP_N, min_cov=MIN_COV, stale_days: int = STALE_DAYS, key: str = "cik") -> dict[str, pd.DataFrame]` — unchanged output keys (`growth_wt`, `growth_med`, `cov`, `n`, `growth_chg`); `cik_of` may map a CUSIP to any hashable key.
  - `business_test(panel, closes, horizons=None, min_funds=15, thresholds=None, signals: tuple[str, ...] = SIGNALS, gate_signal: str = GATE_SIGNAL) -> dict` — same return shape.
  - `trailing_inputs(histories: Mapping[str, list[dict]], cusips: list[str]) -> tuple[dict[str, str | None], dict[str, int | None], pd.DataFrame]` — `(tickers, cik_of, growth)`: CUSIP → ticker (OpenFIGI), CUSIP → CIK, and the XBRL growth table; the network steps the `__main__` block runs today, moved into a function so `consensus_test` can reuse them.

- [ ] **Step 1: Write the failing tests**

```python
def test_growth_on_accepts_a_symbol_key_and_a_shorter_staleness():
    table = pd.DataFrame(
        [
            {"key": "NVDA", "end": D("2024-04-28"), "growth": 0.7, "available": D("2024-04-30")},
            {"key": "MU", "end": D("2024-03-10"), "growth": 0.4, "available": D("2024-03-12")},
        ]
    )
    assert bt.growth_on(table, D("2024-04-30"), stale_days=35, key="key") == {"NVDA": 0.7}


def test_metric_panel_passes_staleness_and_key_through():
    hist = {"F": [{"filed": "2024-01-15", "report_date": "2023-12-31", "holdings": _HELD}]}
    table = pd.DataFrame(
        [{"key": "A", "end": D("2024-03-03"), "growth": 0.2, "available": D("2024-03-05")}]
    )
    sym = {"AAA": "A", "BBB": "A"}
    dates = pd.DatetimeIndex([D("2024-03-31"), D("2024-05-31")])
    p = bt.metric_panel(hist, sym, table, dates, stale_days=35, key="key")
    assert p["growth_wt"].loc[D("2024-03-31"), "F"] == pytest.approx(0.2)
    assert np.isnan(p["growth_wt"].loc[D("2024-05-31"), "F"])  # 89 days old > 35


def test_business_test_runs_on_named_signals_and_gate():
    # reuse the module's existing synthetic closes helper if there is one; otherwise build
    # 20 funds x 300 days where fund i's return rises with its signal value i
    ...
    res = bt.business_test({"cons_growth_wt": sig}, closes, signals=("cons_growth_wt",),
                           gate_signal="cons_growth_wt", thresholds={"min_growth": 0.0})
    assert set(res["summary"]["signal"]) == {"cons_growth_wt"}
    assert set(res["gate"]["rule"]) == {"min_growth"}
```

The third test's setup: `sig` is a dates × 20-funds frame with fund *i* holding the constant value `i / 20 - 0.5` (so funds sit on both sides of 0.0); `closes` grow at a daily rate proportional to that value plus small noise (fixed seed). Assert `mean_ic > 0` at `3m` as well.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_business_test.py -k "symbol_key or passes_staleness or named_signals" -v`
Expected: FAIL (`unexpected keyword argument 'key'` / `'signals'`).

- [ ] **Step 3: Implement the four interface changes in `src/business_test.py`**

`trailing_inputs` is the body of today's `__main__` lines from `tickers = openfigi.lookup(...)` through `growth = xbrl.yoy_growth(...)`, returning `(tickers, cik_of, growth)`; `__main__` then calls it. Imports of `openfigi`, `edgar`, `xbrl` move inside the function (as today they are inside `__main__`). Behaviour of `make business-test` must not change.

- [ ] **Step 4: Run the whole business-test file**

Run: `.venv/bin/python -m pytest tests/test_business_test.py -v`
Expected: all PASS (old tests unchanged).

- [ ] **Step 5: Checkpoint**

Run: `make check`
Expected: lint, pyright and tests pass.

---

### Task 2: `src/dolthub.py` — snapshot fetch and cache

**Files:**
- Create: `src/dolthub.py`
- Test: `tests/test_dolthub.py`

**Interfaces:**
- Produces:
  - `API_URL = "https://www.dolthub.com/api/v1alpha1/post-no-preference/earnings/master"`; `ROW_BUDGET = 900`; `MAX_RETRIES = 3`; `TIMEOUT = 90`; `DEFAULT_PAUSE = 1.0`; `CACHE_DIR = <repo>/data/.cache/dolthub`; `COLS = ["date", "act_symbol", "period", "period_end_date", "consensus", "year_ago"]`.
  - `Fetch = Callable[[str], dict]` — SQL in, decoded JSON document out.
  - `class DoltError(RuntimeError)` with attribute `row_limit: bool`.
  - `parse_rows(doc: dict) -> pd.DataFrame` — `COLS`, `date`/`period_end_date` as `Timestamp`, `consensus`/`year_ago` as float (blank → NaN); raises `DoltError(row_limit=True)` when status is `"RowLimit"`, `DoltError(row_limit=False)` for any other non-`"Success"` status.
  - `chunks(symbols: list[str], n_periods: int, budget: int = ROW_BUDGET) -> list[list[str]]` — each chunk has `len(chunk) * n_periods <= budget`.
  - `fetch_snapshot(table: str, day: pd.Timestamp, symbols: Iterable[str], periods: Sequence[str], *, fetch: Fetch | None = None, cache_dir: Path | str | None = None, pause: float = DEFAULT_PAUSE, sleep: Callable[[float], None] = time.sleep) -> tuple[pd.DataFrame, list[str]]` — `(rows for the asked symbols, symbols that failed)`.
  - `has_snapshot(day: pd.Timestamp, *, probe: str = "MSFT", fetch: Fetch | None = None, cache_dir: Path | str | None = None, today: pd.Timestamp | None = None) -> bool`.

Cache layout (builder may choose csv or parquet): per `(table, day)` one rows file plus one file listing the symbols asked successfully. `has_snapshot` answers are kept in one file; a `False` is kept only for days more than 14 days before `today` (a recent Sunday may not be committed yet).

SQL per chunk: `SELECT date, act_symbol, period, period_end_date, consensus, year_ago FROM <table> WHERE date = '<YYYY-MM-DD>' AND act_symbol IN (...) AND period IN (...)`. `table` must be `sales_estimate` or `eps_estimate` (anything else → `ValueError`). Symbols failing `^[A-Z0-9.\-]+$` are dropped before SQL and never reported as failed. On `DoltError(row_limit=True)` split the chunk in half and retry each half; on any other error retry up to `MAX_RETRIES` with `pause` between, then put the chunk's symbols in the failed list. Default `fetch` uses `urllib.request` with `TIMEOUT`, a generic User-Agent (`portfolio-research/1.0`, no personal data), and `urllib.parse.urlencode({"q": sql})`.

- [ ] **Step 1: Write the failing tests**

```python
def _doc(rows, status="Success"):
    return {"query_execution_status": status, "rows": rows}

ROW = {"date": "2023-06-04", "act_symbol": "NVDA", "period": "Next Year",
       "period_end_date": "2025-01-31", "consensus": "60000000000", "year_ago": "30000000000"}

def test_parse_rows_types_values_and_blanks():
    df = dh.parse_rows(_doc([ROW, {**ROW, "act_symbol": "X", "year_ago": None}]))
    assert list(df.columns) == dh.COLS
    assert df.loc[0, "consensus"] == 6e10 and np.isnan(df.loc[1, "year_ago"])
    assert df.loc[0, "date"] == pd.Timestamp("2023-06-04")

def test_parse_rows_raises_row_limit_and_other_errors_apart():
    with pytest.raises(dh.DoltError) as e:
        dh.parse_rows(_doc([], "RowLimit"))
    assert e.value.row_limit
    with pytest.raises(dh.DoltError) as e:
        dh.parse_rows(_doc([], "Error"))
    assert not e.value.row_limit

def test_chunks_stay_under_the_row_budget():
    out = dh.chunks([f"S{i}" for i in range(1000)], n_periods=2, budget=900)
    assert all(len(c) * 2 <= 900 for c in out) and sum(map(len, out)) == 1000

def test_row_limit_splits_the_chunk_and_still_returns_every_row(tmp_path): ...
    # fake fetch: answers "RowLimit" when the IN list has more than 3 symbols, else one row each
    # ask 8 symbols -> 8 rows, failed == []

def test_a_failing_chunk_is_reported_and_not_cached_as_asked(tmp_path): ...
    # fake fetch raises URLError for any SQL containing 'BAD1'; budget forces BAD1 into its own chunk
    # first call: failed == ['BAD1'], other rows returned
    # second call with a fetch that now succeeds: only 'BAD1' appears in any SQL sent   (Review Focus 1)

def test_a_cached_date_is_not_fetched_again_and_only_new_symbols_are_asked(tmp_path): ...
    # call 1 asks [A, B]; call 2 asks [A, B, C] -> second fetch's SQL contains 'C' and not 'A'
    # call 3 asks [A, B, C] -> fetch not called; rows for A, B, C all returned   (Review Focus 5)

def test_symbols_with_forbidden_characters_never_reach_sql(tmp_path):
    # ask ["NVDA", "X'); DROP", "brk.b"] with a recording fetch:
    # no SQL sent contains "DROP"; the SQL contains 'NVDA' and 'BRK.B' (upper-cased before the check);
    # failed == []

def test_unknown_table_is_refused():
    with pytest.raises(ValueError):
        dh.fetch_snapshot("users", pd.Timestamp("2023-06-04"), ["A"], ["Next Year"],
                          fetch=lambda q: _doc([]), cache_dir="unused", pause=0)

def test_has_snapshot_caches_true_and_old_false_but_not_recent_false(tmp_path): ...
```

All tests pass `pause=0` and a `sleep` that records calls.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_dolthub.py -v`
Expected: FAIL (`ModuleNotFoundError: dolthub`).

- [ ] **Step 3: Implement `src/dolthub.py` to the interfaces above**

Module docstring: what DoltHub `post-no-preference/earnings` is, that rows before 2021-05 were bulk-loaded (not point-in-time), CC BY-SA with undisclosed upstream (personal research only), the 1,000-row limit and why queries go by date (primary key `(date, act_symbol, period)`).

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_dolthub.py -v`
Expected: all PASS.

- [ ] **Step 5: Checkpoint**

Run: `make check`
Expected: pass.

---

### Task 3: `src/consensus_test.py` — snapshots to signals

**Files:**
- Create: `src/consensus_test.py` (this task: constants and pure signal functions; the CLI comes in Task 4)
- Test: `tests/test_consensus_test.py`

**Interfaces:**
- Consumes: `fund_holdings.root`, `openfigi.yf_symbol`, `business_test.holdings_on`, `business_test.CLIP`, `business_test.TOP_N`.
- Produces:
  - Constants: `PIT_START = pd.Timestamp("2021-05-02")`, `FIRST_DAY = pd.Timestamp("2021-06-30")`, `LAG_DAYS = 2`, `STALE_DAYS = 35`, `REVISION_DAYS = 91`, `MAX_BACK_WEEKS = 3`, `SALES_PERIODS = ("Next Year",)`, `EPS_PERIODS = ("Current Year", "Next Year")`, `PRIMARY = ("cons_growth_wt", "3m")`, `SIGNALS = ("cons_growth_wt", "cons_growth_med", "eps_up_share", "trailing_growth_wt")`.
  - `pick_snapshot(day: pd.Timestamp, available: Callable[[pd.Timestamp], bool], lag_days: int = LAG_DAYS, max_back: int = MAX_BACK_WEEKS, start: pd.Timestamp = PIT_START) -> pd.Timestamp | None` — the latest Sunday `s` with `s + lag_days <= day`, then `s - 7`, … up to `max_back` steps back, the first one `available` says yes to and `>= start`; else `None`.
  - `query_symbols(tickers: Iterable[str]) -> dict[str, str]` — every spelling to ask DoltHub → the holding's `root()`: for each ticker, `yf_symbol(t)`, the same with `-` → `.`, and `root(t)`.
  - `growth_table(rows: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.DataFrame` — columns `key, end, available, growth` from `period == "Next Year"` rows: `key = root(act_symbol)`, `end = date`, `available = date + lag_days`, `growth = consensus / year_ago - 1`, dropped where `year_ago <= 0` or either value is NaN; one row per `(key, end)` (first after sorting `act_symbol`).
  - `eps_up(now: pd.DataFrame, then: pd.DataFrame) -> pd.DataFrame` — columns `key, up, nearer`: per `root(act_symbol)` in `now`, compare `now`'s "Next Year" consensus with the `then` row of the same `period_end_date` (any period label); if `then` has no such date, compare `now`'s "Current Year" row with the `then` row of its `period_end_date` and set `nearer = True`; neither → no row. `up = now > then` (equal is not up).
  - `share_up(holdings: list[dict], sym_of: Mapping[str, str | None], up: Mapping[str, bool], min_cov: float) -> dict` — `{"share", "cov", "n"}` as `fund_growth` reports them: `share` = weight up / weight with an answer; NaN when `cov < min_cov`.
  - `eps_panel(histories: Mapping[str, list[dict]], sym_of: Mapping[str, str | None], revisions: Mapping[pd.Timestamp, pd.DataFrame], dates: pd.DatetimeIndex, top_n: int = TOP_N, min_cov: float = 0.5) -> dict[str, pd.DataFrame]` — keys `eps_up_share`, `eps_cov`, `nearer_share` (dates × funds); `revisions[day]` is `eps_up(...)` for that month-end; a month-end missing from `revisions` is NaN.
  - `verdict(row: Mapping | None) -> str` — the locked rule in Global Constraints; returns `"evidence"`, `"no evidence"`, `"inconclusive"` or `"not tested"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_growth_table_is_consensus_over_year_ago_and_dated_by_the_lag():
    rows = pd.DataFrame([
        {"date": D("2023-06-04"), "act_symbol": "NVDA", "period": "Next Year",
         "period_end_date": D("2025-01-31"), "consensus": 60.0, "year_ago": 30.0},
        {"date": D("2023-06-04"), "act_symbol": "ZZ", "period": "Next Year",
         "period_end_date": D("2024-12-31"), "consensus": 5.0, "year_ago": 0.0},
        {"date": D("2023-06-04"), "act_symbol": "NVDA", "period": "Current Year",
         "period_end_date": D("2024-01-31"), "consensus": 30.0, "year_ago": 25.0},
    ])
    t = ct.growth_table(rows)
    assert t.to_dict("records") == [{"key": "NVDA", "end": D("2023-06-04"),
                                     "available": D("2023-06-06"), "growth": 1.0}]

def test_a_snapshot_one_day_before_is_not_used_but_two_days_is():
    sundays_ok = lambda s: True
    assert ct.pick_snapshot(D("2023-06-05"), sundays_ok) == D("2023-05-28")  # 06-04 + 2 > 06-05
    assert ct.pick_snapshot(D("2023-06-06"), sundays_ok) == D("2023-06-04")

def test_snapshots_before_the_point_in_time_start_are_never_picked():
    assert ct.pick_snapshot(D("2021-05-03"), lambda s: True) is None  # 05-02 + 2 > 05-03; 04-25 < start

def test_a_missing_sunday_falls_back_up_to_three_weeks_then_gives_none():      # Review Focus 3
    have = {D("2023-05-14")}
    assert ct.pick_snapshot(D("2023-06-06"), have.__contains__) == D("2023-05-14")
    assert ct.pick_snapshot(D("2023-06-06"), set().__contains__) is None

def test_fiscal_roll_does_not_create_a_false_up_and_uses_the_nearer_year():
    then = pd.DataFrame([  # before the roll: FY2026 is "Next Year"
        {"act_symbol": "AAA", "period": "Current Year", "period_end_date": D("2025-12-31"), "consensus": 4.0},
        {"act_symbol": "AAA", "period": "Next Year", "period_end_date": D("2026-12-31"), "consensus": 5.0},
    ])
    now = pd.DataFrame([   # after: FY2026 is "Current Year", FY2027 "Next Year" (new, higher)
        {"act_symbol": "AAA", "period": "Current Year", "period_end_date": D("2026-12-31"), "consensus": 4.8},
        {"act_symbol": "AAA", "period": "Next Year", "period_end_date": D("2027-12-31"), "consensus": 6.0},
    ])
    out = ct.eps_up(now, then).set_index("key")
    assert out.loc["AAA", "up"] == False and out.loc["AAA", "nearer"] == True  # 4.8 vs 5.0, same FY2026

def test_eps_up_without_a_common_period_gives_no_answer():
    then = pd.DataFrame([{"act_symbol": "AAA", "period": "Next Year",
                          "period_end_date": D("2024-12-31"), "consensus": 5.0}])
    now = pd.DataFrame([{"act_symbol": "AAA", "period": "Next Year",
                         "period_end_date": D("2027-12-31"), "consensus": 6.0}])
    assert ct.eps_up(now, then).empty

def test_share_class_spellings_all_map_to_one_holding():                        # Review Focus 2
    q = ct.query_symbols(["BRK/B", "NVDA"])
    assert {"BRK-B", "BRK.B", "BRK", "NVDA"} <= set(q) and q["BRK.B"] == "BRK"
    rows = pd.DataFrame([
        {"date": D("2023-06-04"), "act_symbol": s, "period": "Next Year",
         "period_end_date": D("2023-12-31"), "consensus": 110.0, "year_ago": 100.0}
        for s in ("BRK.B", "BRK.A")])
    assert len(ct.growth_table(rows)) == 1

def test_share_up_is_weighted_over_holdings_with_an_answer_and_unknown_when_thin():
    held = [{"cusip": "A", "weight": 0.5}, {"cusip": "B", "weight": 0.3}, {"cusip": "C", "weight": 0.2}]
    out = ct.share_up(held, {"A": "AAA", "B": "BBB", "C": None}, {"AAA": True, "BBB": False}, 0.5)
    assert out["share"] == pytest.approx(0.5 / 0.8) and out["cov"] == pytest.approx(0.8)
    thin = ct.share_up(held, {"A": "AAA", "B": None, "C": None}, {"AAA": True}, 0.6)
    assert np.isnan(thin["share"])

@pytest.mark.parametrize("row, want", [
    ({"n_periods": 21, "mean_ic": 0.15, "t_ic": 2.3, "ic_first_half": 0.1, "ic_second_half": 0.2}, "evidence"),
    ({"n_periods": 21, "mean_ic": 0.05, "t_ic": 0.8, "ic_first_half": 0.1, "ic_second_half": 0.0}, "no evidence"),
    ({"n_periods": 21, "mean_ic": 0.10, "t_ic": 2.5, "ic_first_half": 0.2, "ic_second_half": -0.01}, "no evidence"),
    ({"n_periods": 21, "mean_ic": 0.08, "t_ic": 1.5, "ic_first_half": 0.1, "ic_second_half": 0.06}, "inconclusive"),
    ({"n_periods": 1, "mean_ic": 0.3, "t_ic": float("nan")}, "not tested"),
    (None, "not tested"),
])
def test_verdict_follows_the_locked_rule(row, want):
    assert ct.verdict(row) == want
```

Add one test for `eps_panel`: two funds, one month-end present in `revisions` and one absent → the absent month-end is NaN for both funds, `nearer_share` is the weight share of holdings answered with `nearer = True`.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_consensus_test.py -v`
Expected: FAIL (`ModuleNotFoundError: consensus_test`).

- [ ] **Step 3: Implement the constants and functions above in `src/consensus_test.py`**

`eps_panel` reads holdings with `business_test.holdings_on(histories[fund], day)[:top_n]`. Module docstring: the question, the four signals, the locked verdict, and the limits listed in the spec's "ข้อจำกัดที่รายงานต้องพูด" (in English).

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_consensus_test.py -v`
Expected: all PASS.

- [ ] **Step 5: Checkpoint**

Run: `make check`
Expected: pass.

---

### Task 4: Report, CLI, `make consensus-test`, docs

**Files:**
- Modify: `src/consensus_test.py` (add report, matched comparison, CLI)
- Modify: `Makefile` (`.PHONY` and a `consensus-test` target after `business-test`)
- Modify: `README.md` (file map rows for `src/dolthub.py`, `src/consensus_test.py`)
- Modify: `AGENTS.md` (one bullet under "Where things go", after the `business_test` bullet)
- Modify: `docs/AI_PLAYBOOK.md` (§1 command table row; a short `make consensus-test` paragraph beside the `make business-test` one, numbers left as "first run pending")
- Test: `tests/test_consensus_test.py`

**Interfaces:**
- Consumes: Task 1 (`metric_panel(..., stale_days=, key=)`, `business_test(..., signals=, gate_signal=)`, `trailing_inputs`), Task 2 (`fetch_snapshot`, `has_snapshot`), Task 3 (all).
- Produces:
  - `matched(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]` — both frames masked to cells where both are non-NaN (same index/columns).
  - `consensus_test_md(res: dict, matched_res: dict, info: Mapping) -> str` — sections: header with what was read and the decimals note; **Verdict** (primary only: the `verdict()` word, the four numbers it used, and the locked rule in one line); **1. Does it rank funds?** (`res["summary"]`, all four signals, each on its own coverage); **1b. Matched fund-days** (`matched_res["summary"]`: `cons_growth_wt` vs `trailing_growth_wt`; the only table that says which ranked better); **2. As a gate** (`res["gate"]` on `cons_growth_wt`); **Coverage** (holdings with a consensus figure, median weight covered, share of EPS answers on the nearer year, snapshots used, month-ends with no snapshot, symbols that failed); **What this does not show** (the spec's limits, incl. that 12 months cannot be tested and that "inconclusive" is not "does not work").
  - CLI `src/consensus_test.py` with `--tickers`, `--min-funds` (15), `--as-of` (`analytics.iso_date`), `--stem` (default `data/consensus_test`), `--pause` (1.0). Writes `<stem>.md`, `<stem>.csv` (summary), `<stem>_gate.csv`, `<stem>_matched.csv`, `<stem>_periods.csv`, `<stem>_cons_growth_wt.csv`, `<stem>_cov.csv`, and a `runmeta` sidecar on `<stem>.csv`; prints the md. Progress lines (one per snapshot fetched) go to stderr.

CLI steps (each its own function; names are the builder's): (1) holdings: `ranking_universe()` (or `--tickers`), `edgar.holdings_history`, exit with the `business_test` message when no history; CUSIPs of the top 25 of filings filed on or after `PIT_START - 250 days`. (2) symbols: `trailing_inputs` → `tickers`, `cik_of`, trailing `growth`; `sym_of = {cusip: root(ticker)}`; `query_symbols` over the tickers. (3) snapshots: month-ends `FIRST_DAY .. last` (`freq="ME"`); for each, `pick_snapshot(day, has_snapshot)` and `pick_snapshot(day - REVISION_DAYS days, has_snapshot)`; fetch `sales_estimate` / `SALES_PERIODS` for the first and `eps_estimate` / `EPS_PERIODS` for both, asking the query spellings of holdings held by any fund that month. (4) panels: consensus via `metric_panel(histories, sym_of, growth_table(all sales rows), dates, min_cov=rules.min_coverage, stale_days=STALE_DAYS, key="key")` renamed to `cons_growth_wt` / `cons_growth_med`; `eps_panel(..., min_cov=rules.min_coverage)` from `eps_up(now, then)` per month-end; trailing via `metric_panel(histories, cik_of, trailing growth, dates, min_cov=rules.min_coverage)` → `trailing_growth_wt`. (5) closes exactly as `business_test` does (`collect._download`, `collect.completed_closes`, from the first date). (6) `business_test(...)` on all four signals with `signals=SIGNALS`, `gate_signal="cons_growth_wt"`, thresholds `min_growth` / `slow_growth`; then on `matched(cons, trailing)` with signals `("cons_growth_wt", "trailing_growth_wt")` and no thresholds. (7) write.

- [ ] **Step 1: Write the failing tests**

```python
def test_matched_keeps_only_cells_both_signals_have():
    a = pd.DataFrame({"F": [0.1, np.nan, 0.3], "G": [0.2, 0.1, np.nan]})
    b = pd.DataFrame({"F": [0.0, 0.5, np.nan], "G": [np.nan, 0.4, 0.2]})
    ma, mb = ct.matched(a, b)
    assert ma.notna().sum().sum() == 2 and (ma.notna() == mb.notna()).all().all()

def test_end_to_end_growth_that_drives_returns_ranks_positive_and_noise_does_not():
    # 20 funds, month-ends 2021-06..2026-06; fund i has consensus growth g_i = i/20 - 0.25 every month;
    # closes: daily return = 0.0004 * (1 + 4 * g_i) + N(0, 0.01) with a fixed seed;
    # run business_test on {"cons_growth_wt": panel} with signals=("cons_growth_wt",)
    #   -> 3m mean_ic > 0.2 and verdict(row) == "evidence"
    # same with g_i shuffled independently of the closes -> abs(3m mean_ic) < 0.15

def test_report_states_the_verdict_and_the_locked_rule():
    md = ct.consensus_test_md(res, matched_res, info)   # small hand-built res frames
    assert "## Verdict" in md and "inconclusive" in md and "t_ic >= 2" in md
    assert "Matched fund-days" in md and "12 months" in md

def test_cli_refuses_an_as_of_before_the_window(capsys):                        # Review Focus 4
    with pytest.raises(SystemExit) as e:
        ct.main(["--as-of", "2021-05-15"])
    assert "2021-06-30" in str(e.value)
```

`main(argv: list[str] | None = None)` exists so the last test can call it; the as-of check runs before any network step.

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_consensus_test.py -k "matched or end_to_end or report or as_of" -v`
Expected: FAIL (`AttributeError: module 'consensus_test' has no attribute 'matched'`).

- [ ] **Step 3: Implement `matched`, `consensus_test_md`, `main` and the CLI steps; add the Makefile target**

Makefile line, in the style of `business-test`:
`consensus-test: ## point-in-time test of consensus revenue growth + EPS revisions of the holdings (DoltHub, from 2021-05) -> data/consensus_test.md` with recipe `$(PY) src/consensus_test.py $(ARGS)`.

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_consensus_test.py -v`
Expected: all PASS.

- [ ] **Step 5: Docs**

README rows (one line each, like the `business_test` row). AGENTS.md bullet (≤ 6 lines): what `consensus_test` measures, that it is a close cousin of the gate's input (other consensus source, plain weighted mean, N-PORT top 25), window from 2021-05, verdict rule locked in the spec, "do not tune to it", and that `src/dolthub.py` is the only DoltHub client. AI_PLAYBOOK §1 row: "Whether consensus growth / EPS revisions ranked fund returns (DoltHub history)" → `make consensus-test` → `data/consensus_test.md`.

- [ ] **Step 6: Checkpoint**

Run: `make check`
Expected: pass. Also `make help | grep consensus-test` shows the target.

---

### Task 5: First real run and the owner's summary

**Files:**
- Modify: `docs/AI_PLAYBOOK.md` and `AGENTS.md` (replace "first run pending" with the dated numbers)

- [ ] **Step 1: Run in the background**

Run: `make consensus-test` with the Bash tool's background mode (expected 20–30 minutes on the first run; needs `SEC_EDGAR_CONTACT` in `.env`, already set on this machine).
Expected: exit 0, `data/consensus_test.md` written, stderr progress lines per snapshot.

- [ ] **Step 2: Sanity checks before quoting**

Read `data/consensus_test.md`: coverage block shows holdings with a consensus figure (expect well above the 53% of `business_test`), month-ends with no snapshot (expect few), failed symbols (expect few). Spot-check one fund-month: the `cons_growth_wt` of SMH on the latest month-end against the 2026-11-27 snapshot's `est_rev_growth_1y` roll-up — same sign and same rough size. If coverage or the spot-check is off, stop and report instead of quoting.

- [ ] **Step 3: Record the dated result**

AI_PLAYBOOK paragraph and AGENTS.md bullet: run date, window, the primary's verdict word with `mean_ic`, `t_ic`, both halves, and the matched comparison in one line.

- [ ] **Step 4: Checkpoint**

Run: `make check`
Expected: pass.

- [ ] **Step 5: Owner summary and commit question**

Tell the owner in Thai: the verdict word, what it means for the business gate and for the DRAM choice (evidence about the yardstick, not an instruction), the matched comparison, coverage, and the limits. Ask whether to commit (`src/dolthub.py`, `src/consensus_test.py`, `src/business_test.py`, tests, Makefile, README, AGENTS.md, AI_PLAYBOOK, the spec, this plan, `docs/RESEARCH_2026-11-29.md`). Do not commit until they say so.
