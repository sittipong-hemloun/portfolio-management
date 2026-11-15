# Data sources — status & routing

> **Operating manual: [AI_PLAYBOOK.md](AI_PLAYBOOK.md).** That file has the full gap
> table and the workaround for each. This one is the raw vendor status.
>
> Last verified **2026-08-30**. Re-verify whenever a call fails — plan tiers change.

The Python toolkit's price engine is **yfinance** (keyless, in the venv), with the
free APIs below for holdings, filings, calendars and macro; it only **fetches +
computes facts**, the analysis happens in the conversation. Which tool answers which
question: [TOOLS.md](TOOLS.md). The status tables below were verified on the dates
shown (mostly 2026-08-29/30 for MCP tools, 2026-11-13/14 for the free APIs).

The MCP tools below live in the Claude agent session, not the venv — the analyst
calls them directly and merges results, and which of them are loaded varies by
session. Simulated "today" in this environment is the date in the session prompt
(2026-11-15 at the time of writing); yfinance history is real up to that point.

## Toolkit engine

| Source | Where | Status | Use for |
|--------|-------|--------|---------|
| **yfinance** `1.7.0` | venv (`.venv`) | ✅ working | prices, OHLCV history, fund holdings, sector weights, AUM, expense ratio, fast_info, analyst consensus per holding (`revenue_estimate` / `eps_trend` / `eps_revisions`, one earningsTrend call; thin or empty for small non-US names, e.g. 7610.TW). Consumed by `analytics.py` (indicator math), `collect.py` (fact table), `fund_profile.py`, `macro.py`. |
| **FRED (St. Louis Fed)** | venv (`src/fred.py`) | ✅ working (API with `FRED_API_KEY` in `.env` since 2026-11-13; keyless CSV as the fallback) | Official macro series: Fed Funds (`DFF`), M2 (`M2SL`), 5Y/10Y Breakeven Inflation (`T5YIE`, `T10YIE`), Financial Stress (`STLFSI4`), High Yield OAS Spread (`BAMLH0A0HYM2`). Keyless via `curl_cffi` + optional `FRED_API_KEY`. Consumed by `macro.py`. |

## Free APIs called from code (keys in `.env`, verified 2026-11-13/14)

Preferred over MCP tools where both exist: `make` and the scheduled tasks can use
them; MCP tools only work inside a conversation.

| Source | Key | Status | Use for |
|--------|-----|--------|---------|
| **Alpha Vantage** `ETF_PROFILE` | `ALPHAVANTAGE_API_KEY` (free: 25 calls a day AND one a second) | ✅ working | every holding of a fund with its weight → `src/fund_holdings.py`, cached a month. Weak for funds full of foreign listings (URA: 16 names, 26% of the fund). |
| **Finnhub** | `FINNHUB_API_KEY` (free: 60 calls a minute) | ⚠️ partial | ✅ `calendar/earnings` (one call returns every company in a ≤30-day window; longer windows are cut to 1,500 rows) → `src/catalysts.py`. ✅ `stock/recommendation` (monthly rating counts, with history; one call a company) → `src/analyst_trends.py`, cached a week, 300 new companies a run. ✅ also free, not used yet: `stock/earnings` (surprises), `stock/metric`. ❌ `etf/holdings`, `stock/eps-estimate` → 403 on the free tier. Do not retry. |
| **SEC EDGAR** `data.sec.gov`, full-text search | none; `SEC_EDGAR_CONTACT` goes in the User-Agent, as SEC asks | ✅ reachable | N-PORT filings → `src/edgar.py`: fund flows and net assets (`flows.csv`), and every position with CUSIP and weight (the look-through's fallback list). 69 of 74 watchlist funds have one (not URNM, URNJ, SILJ, VIXY, UUP). One to five months old. History back to 2019: `edgar.holdings_history` (each filing fetched once, kept in `data/.cache/edgar/history/`). Also on `data.sec.gov`: XBRL frames `api/xbrl/frames/us-gaap/<concept>/USD/CY2024Q1.json` (one request = one concept for every filer for one period, no filing date in it) → `src/xbrl.py`; `files/company_tickers.json` (ticker → CIK). |
| **Nasdaq quote API** `api.nasdaq.com/api/quote/{T}/historical?assetclass=etf` | none | ✅ reachable | a second source for daily closes (matched yfinance on IBB and SKYY, 2026-11-12) → `src/price_check.py`: `make review` checks every close it uses. Can be a session behind yfinance; that is reported as `second_source_behind`, not as a mismatch. |
| **OpenFIGI** `api.openfigi.com/v3/mapping` | none (25 requests a minute, 10 identifiers each); `OPENFIGI_API_KEY` optional (free: 100 each) | ✅ working | CUSIP → US ticker → `src/openfigi.py`, cached for good. No answer for a security without a US listing. |
| **CFTC COT** `cftc.gov/dea/newcot/deafut.txt` | none | ✅ reachable | futures positioning for gold, copper, oil. Not wired in yet. |
| Stooq, Global X fund pages, Invesco holdings download | — | ❌ blocked (browser check / 429 / 406) from scripts | — |

## MCP tools (agent-side)

| Server | Status | Working endpoints | Blocked / notes |
|--------|--------|-------------------|-----------------|
| **FMP** (`e4f41552…`) | ⚠️ partial | `quote` (real-time ETF/stock/index/commodity/fx), `economics` → `treasury-rates`, `economics-calendar`, `economics-indicators`, `market-risk-premium` | `chart`, `etfAndMutualFunds`, `technicalIndicators` → **ACCESS DENIED** (plan tier). Do not retry. |
| **Massive Market Data** (`Massive_Market_Data`) | ✅ working | `search_endpoints`, `call_api` → `/v2/aggs/ticker/{T}/range/1/day/{from}/{to}` (OHLCV for ETFs), `/v3/reference/tickers/{T}` | Polygon-style. Good backup / cross-check for yfinance prices. Use `store_as` + `query_data` for SQL over pulled tables. |
| **Bigdata.com** (`3f0fb9b5…`) | ⚠️ partial | `find_securities` (entity resolve → `rp_entity_id`) | `bigdata_search`, tearsheets, `sentiment_tearsheet` untested / likely need `plugin:bigdata-com` OAuth (not authorized this session). Try for sentiment + filings; fall back to WebSearch. |
| **TradingView** (`tradingview`) | ⚠️ needs chart | `tv_launch` OK (pid running, CDP :9223), `tv_health_check` OK | `quote_get` errored until a chart is loaded. Run `tv_launch` → `chart_set_symbol` → then `data_get_ohlcv` / `data_get_study_values`. Optional; yfinance covers OHLCV. |
| **WebSearch / WebFetch** | ✅ working | news, narrative, fund-flow commentary, analyst notes | Cite sources. Use for fund flows (no clean API on this plan) and catalyst dates. |

## Gaps & how the analyst fills them

- **ETF valuation (P/E, P/B of the basket)** — yfinance ETF `.info` P/E is unreliable.
  Pull top holdings via `fund_profile.profile()`, then batch-quote the holdings
  through FMP `quote` and weight the multiples, or use WebSearch for the
  issuer's stated fund P/E as of a date.
- **Fund flows / creations-redemptions** — no API on current plans. Use WebSearch
  (etf.com, issuer flow reports, VettaFi) and label as of a date.
- **Precise Treasury curve & CPI/PCE prints** — FMP `economics` (`treasury-rates`,
  `economics-indicators` name="CPI"/"PCE"), not yfinance proxies.
- **Intraday / real-time last price** — FMP `quote` (batch up to ~50 symbols) or
  Massive aggs; yfinance `fast_info` lags slightly.

## Point-in-time notes

- `collect_watchlist(as_of=...)` / `profile(as_of=...)` / `macro.snapshot(as_of=...)`
  truncate the yfinance **price** history to the given date — safe for
  reconstructing a past technical snapshot.
- yfinance keeps **no history** for fund holdings, AUM, sector weights, or
  `.info` fields — those are always "today". `as_of` runs skip them rather than
  stamp today's value onto a past date.
- If you need as-reported fundamentals with a reporting lag (true point-in-time),
  that is not available here — note the limitation in the analysis.


## Additionally verified blocked (2026-08-29/30)

| Call | Result |
|---|---|
| FMP `quote` → `batch-quote` | ACCESS DENIED (Premium+). Single-symbol `quote` works. |
| Massive `/stocks/financials/v1/ratios` | HTTP 403 — not entitled |
| Massive `/etf-global/v1/fund-flows` | HTTP 403 — not entitled |
| yfinance `Ticker.get_shares_full()` | returns `None` for ETFs — no flow proxy |
| WebFetch etf.com / etfdb.com / sprott.com | HTTP 403 — use WebSearch snippets, and say the as-of date is uncertain |
| FMP `economics` (any indicator) | works, but returns **only 2 rows per request** on this plan — y/y cannot be computed from it |

**Net effect:** ETF-level valuation multiples and fund flows cannot be obtained
programmatically. Build valuation from constituents (`src/fundamentals.py`) and
label it as a top-holdings roll-up with its coverage; get flows from the web with
an explicit date caveat, or state that they are unavailable.
