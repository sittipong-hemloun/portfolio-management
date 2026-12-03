# FMP Client Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `src/fmp.py` (the one FMP REST client) plus two pack outputs: `fmp_ratings.csv` and TTM fill columns.

**Architecture:** `fmp.py` = transport, disk cache, endpoint wrappers, and `pack_ratings`
(reusing `analyst_trends.symbol_trend` / `fund_trends`). `fundamentals.py` fetches
TTM figures through `fmp` (imported inside the function: fmp imports
`fundamentals._num`) and rolls up `<field>_fill_*`. `brief.py` writes `fmp_ratings.csv`.

**Tech Stack:** Python 3.13, pandas, curl_cffi (already a dependency), pytest offline.

**Spec:** `docs/superpowers/specs/2026-12-03-fmp-client-design.md`

## Global Constraints

- Base URL `https://financialmodelingprep.com/stable/`; key `FMP_API_KEY` in an `apikey` header, never in a URL or params.
- Cache under `data/.cache/fmp/`; TTL: TTM = `holding_info_ttl_hours` (20), `grades-historical` 7 days, statements 30 days; HTTP 402 cached 30 days.
- Pace 0.25 s between calls (Starter allows ~300 a minute); 429 → wait 60 s, retry once.
- Numbers through `fundamentals._num`.
- yfinance columns never overwritten; FMP never read by `review` / `edca`.
- Every new column in `digest.METRIC_LEGEND`; tests offline (`FMP_API_KEY` in `conftest.API_KEYS`).

## Review Focus

- A holding whose yfinance P/S is present but excluded as a currency mismatch (TSM): FMP converts currency, so the fill must use FMP's value there (yfinance's stays excluded when FMP has none).
- A loss-maker: yfinance leaves `trail_pe` blank, FMP returns a negative P/E; it must count as non-positive, not enter `*_fill_wt`.
- A bad / expired key (HTTP 401): stop calling for the rest of the run instead of ~1,000 failing calls.
- A foreign listing whose root is a different US ticker (`AIR.PA` → AAR Corp): skipped, never looked up by root.
- `--as-of` ratings: rows dated after the cut-off must not change the result.

---

### Task 1: `src/fmp.py` client

**Files:** Create `src/fmp.py`, `tests/test_fmp.py`; modify `tests/conftest.py`.

**Interfaces (produces):**
- `fmp_symbol(symbol: str) -> str | None` — `AAPL`→`AAPL`, `BRK.B`/`BRK-B`→`BRK-B`, `0700.HK`/`ASML.AS`/`00916`/`SCA B`/``→`None`.
- `get(endpoint: str, symbol: str, *, params: dict | None = None, max_age_hours: float | None = None, cache_dir: Path | None = None, fetch: Fetch | None = None) -> list | None` where `Fetch = Callable[[str, dict, str], tuple[int, object]]` (endpoint, params, key) → (status, body).
- `ratios_ttm(symbol, **kw) -> dict[str, float | None] | None` → keys `fmp_trail_pe, fmp_ps, fmp_pb, fmp_ev_ebitda, fmp_net_margin, fmp_gross_margin`.
- `key_metrics_ttm(symbol, **kw) -> dict[str, float | None] | None` → `fmp_roe`.
- `grades_historical(symbol, **kw) -> list[dict] | None` → rows `{"period", "strongBuy", "buy", "hold", "sell", "strongSell"}` (Finnhub's shape).
- `income_statement(symbol, *, period="quarter", limit=40, **kw) -> list[dict] | None` (raw rows, `filingDate` kept).
- Module names tests patch: `CACHE_DIR`, `DEFAULT_PAUSE`, `RETRY_WAIT`, `_fetch_http`, `_sleep`, `_now`.

- [ ] Tests (`tests/test_fmp.py`): `test_fmp_symbol_keeps_us_listings_only`; `test_no_key_means_no_call`; `test_key_goes_in_a_header_never_the_url` (patch curl_cffi get, assert `headers["apikey"]`, key absent from url and params); `test_answer_is_cached_until_its_ttl`; `test_plan_gated_402_is_not_asked_again_for_30_days`; `test_429_waits_and_retries_once`; `test_error_body_is_not_cached`; `test_401_stops_calls_for_the_run`; `test_non_us_symbol_is_skipped_without_a_call`; `test_ratios_ttm_maps_fields_and_drops_strings`; `test_grades_historical_takes_finnhubs_shape`.
- [ ] Run `.venv/bin/python -m pytest tests/test_fmp.py` → fail (no module).
- [ ] Implement; conftest: add `FMP_API_KEY`, point `fmp.CACHE_DIR` at tmp, `DEFAULT_PAUSE`/`RETRY_WAIT` 0, `_fetch_http` raising `ConnectionError`.
- [ ] Run → pass. Commit `feat(fmp): REST client with disk cache`.

### Task 2: rating history → `fmp_ratings.csv`

**Files:** Modify `src/fmp.py`, `src/brief.py`, `src/digest.py`; test `tests/test_fmp.py`.

**Interfaces:** `pack_ratings(constituents: pd.DataFrame | None, *, as_of: str | None = None, **kw) -> pd.DataFrame | None` indexed by `etf`, columns `RATING_COLS = ["fmp_rec_cov", "fmp_rec_score_wt", "fmp_rec_chg_3m_wt", "fmp_rec_up_share", "fmp_rec_down_share", "fmp_rec_n", "fmp_rec_month"]`. None without key or holdings.

- [ ] Tests: `test_pack_ratings_rolls_up_like_analyst_trends` (values equal `analyst_trends.fund_trends` on the same rows); `test_pack_ratings_as_of_ignores_later_months` (adding a later month changes nothing); `test_pack_ratings_skips_foreign_listings` (`AIR.PA` row with a US `AIR` answer available is not scored).
- [ ] Implement; brief: `GENERATED_FILES` + write + `_README` row + docstring; legend key `fmp_rec_*`; run_meta `fmp_key_present`.
- [ ] Run → pass. Commit `feat(fmp): analyst rating history per fund in the pack`.

### Task 3: TTM fill

**Files:** Modify `src/fundamentals.py`, `src/digest.py`; tests `tests/test_fundamentals_fmp.py`, `tests/test_digest.py`.

**Interfaces:** `FMP_FILL = {"trail_pe": "fmp_trail_pe", "ps": "fmp_ps", "pb": "fmp_pb", "ev_ebitda": "fmp_ev_ebitda", "net_margin": "fmp_net_margin", "gross_margin": "fmp_gross_margin", "roe": "fmp_roe"}`; `add_fmp_ttm(cons: pd.DataFrame, *, ratios=fmp.ratios_ttm, metrics=fmp.key_metrics_ttm) -> pd.DataFrame`; `_fill(d) -> dict` called by `fund_fundamentals` when any `fmp_*` column exists, giving `<field>_fill_wt/_med/_cov`; `fundamentals_table(..., with_fmp: bool = True)` (live only).

- [ ] Tests: `test_fill_uses_fmp_only_where_yfinance_is_blank_or_invalid`; `test_fill_uses_fmp_ps_for_a_currency_mismatched_holding`; `test_fmp_negative_pe_is_not_in_the_filled_weighted_pe`; `test_no_fmp_columns_no_fill_keys`; `test_add_fmp_ttm_asks_only_for_holdings_that_need_it` (one call per symbol across funds; none for foreign or complete rows); legend test covers `_fill_*` and `fmp_*`.
- [ ] Implement; legend `fmp_*` (constituents), `*_fill_wt`, `*_fill_med`, `*_fill_cov`.
- [ ] Run → pass. Commit `feat(fmp): fill yfinance blanks with FMP TTM figures`.

### Task 4: docs + check

- [ ] After the parent session's FMP doc edits are committed: rebase; update `AGENTS.md`, `docs/DATA_SOURCES.md` (which pack columns come from FMP), `docs/AI_PLAYBOOK.md`, `README.md` file map, `.env.example` comment.
- [ ] `make check` passes; live smoke: `fmp.pack_ratings` on two funds and `add_fmp_ttm` on SMH with the real key.
- [ ] Commit `docs: FMP columns in the pack`.
