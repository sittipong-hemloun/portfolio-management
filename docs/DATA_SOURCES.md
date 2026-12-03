# Data sources — status & routing

> **Operating manual: [AI_PLAYBOOK.md](AI_PLAYBOOK.md).** That file has the full gap
> table and the workaround for each. This one is the raw vendor status.
>
> Last verified **2026-08-30**; FMP re-verified **2026-12-03** on the paid Starter
> plan. Re-verify whenever a call fails — plan tiers change.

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
| **FMP** (`fmp`, Starter plan since 2026-12-03) | ✅ working (US listings) | 23 tools: `quote`, `chart` (EOD + intraday), `statements`, `analyst`, `calendar`, `company`, `etfAndMutualFunds` (info, sector / country weights), `economics`, `technicalIndicators`, `marketPerformance`, `news`, `secFilings`, `insiderTrades`, … | `batch-quote`, ETF holdings, 13F, transcripts, non-US symbols, quarterly estimates → HTTP 402. Do not retry. Setup and full matrix: [FMP — Starter plan](#fmp--starter-plan-verified-2026-12-03) below. |
| **Massive Market Data** (`Massive_Market_Data`) | ✅ working | `search_endpoints`, `call_api` → `/v2/aggs/ticker/{T}/range/1/day/{from}/{to}` (OHLCV for ETFs), `/v3/reference/tickers/{T}` | Polygon-style. Good backup / cross-check for yfinance prices. Use `store_as` + `query_data` for SQL over pulled tables. |
| **Bigdata.com** (`3f0fb9b5…`) | ⚠️ partial | `find_securities` (entity resolve → `rp_entity_id`) | `bigdata_search`, tearsheets, `sentiment_tearsheet` untested / likely need `plugin:bigdata-com` OAuth (not authorized this session). Try for sentiment + filings; fall back to WebSearch. |
| **TradingView** (`tradingview`) | ⚠️ needs chart | `tv_launch` OK (pid running, CDP :9223), `tv_health_check` OK | `quote_get` errored until a chart is loaded. Run `tv_launch` → `chart_set_symbol` → then `data_get_ohlcv` / `data_get_study_values`. Optional; yfinance covers OHLCV. |
| **WebSearch / WebFetch** | ✅ working | news, narrative, fund-flow commentary, analyst notes | Cite sources. Use for fund flows (no clean API on this plan) and catalyst dates. |

## FMP — Starter plan (verified 2026-12-03)

The owner bought FMP Starter on 2026-12-03. The key is `FMP_API_KEY` in `.env`
(git-ignored); it is in no tracked file.

- **Agents reach it as the `fmp` MCP server** (remote, `https://financialmodelingprep.com/mcp`):
  - Claude Code: `.mcp.json`. Its `headersHelper` (`.claude/mcp/fmp_headers.sh`)
    reads the key from `.env` (in a worktree, from the main checkout's `.env`) and
    sends it as `X-API-Key`. Claude Code asks once to approve a project server.
  - Gemini CLI: `.gemini/settings.json`, header `X-API-Key: $FMP_API_KEY`, which
    Gemini expands from `.env`. Gemini enables project MCP servers only in a
    trusted folder.
  - Each tool takes `endpoint` (an enum) plus that endpoint's parameters; `from_date`
    / `to_date` are REST's `from` / `to`. A call longer than 25 s errors: fewer
    symbols, a shorter range, a lower `limit`. Sessions expire after 15 idle minutes.
- **REST works from the venv too:** `https://financialmodelingprep.com/stable/<endpoint>`
  with the key in an `apikey` header (not in the URL, so it stays out of logs).
  `src/fmp.py` is the one client in code; what it puts in the pack is below
  ([Pack columns from FMP](#pack-columns-from-fmp)). Endpoint reference: `docs/FMP_API_DOCUMENT.md` (612 KB:
  grep for the endpoint name or `**Endpoint:**`, do not read it whole).
- **Freshness:** data runs to the last completed session (2026-12-02 when checked on
  12-03). Closes matched the 2026-11-28 pack (yfinance) for SMH and IGV on 2026-11-27.
  A close used in a decision still gets a second source.
- **Coverage:** US listings only. `PTT.BK` and `2330.TW` return 402; a US ADR such as
  `TSM` works.

| Area | Works (HTTP 200) | HTTP 402 on Starter — do not retry |
|---|---|---|
| Quotes | `quote`, `quote-short`, `aftermarket-quote`, `stock-price-change` (1D … 10Y returns); index (`^GSPC`, `^VIX`), commodity (`GCUSD`), FX (`USDTHB`), crypto | `batch-quote`, `batch-quote-short`, `batch-etf-quotes` (one symbol per call) |
| Prices | `historical-price-eod/light`, `/full`, `/dividend-adjusted`: SMH back to 2000-05, at most 5000 rows a call (page with `from` / `to`); intraday `historical-chart/5min`, `/1hour` (a default call returned ~10 sessions of 5-min and ~65 of hourly bars) | — |
| ETFs | `etf/info` (expense ratio, AUM, …), `etf/sector-weightings`, `etf/country-weightings`, `etf-list` | `etf/holdings`, `etf/asset-exposure` (which funds hold a stock), `funds/disclosure-*` |
| Fundamentals | income / balance-sheet / cash-flow statements, annual and quarterly, each row with `filingDate` and `acceptedDate` (NVDA: annual to 1999; quarterly at least to 2002, where `limit=100` capped the probe); `key-metrics`, `key-metrics-ttm`, `ratios-ttm`, `financial-growth`, `financial-scores`, `enterprise-values`, revenue product / geographic segments, `discounted-cash-flow`, `shares-float`, `historical-market-capitalization`, `stock-peers` | `income-statement-ttm` (use `key-metrics-ttm` / `ratios-ttm`, or sum four quarters) |
| Analysts | `analyst-estimates` annual (NVDA out to FY2031), `price-target-consensus`, `price-target-summary`, `grades` (each rating action since 2012; ignores `limit`), `grades-historical` (monthly buy / hold / sell counts), `grades-consensus`, `ratings-snapshot`, `earnings` (EPS and revenue, actual vs estimate), `earnings-calendar` | `analyst-estimates?period=quarter`, `earning-call-transcript*` |
| Macro | `treasury-rates` (daily curve), `economic-indicators` (about a year of rows a call: CPI gave 11; FRED stays the series in code), `economic-calendar`, `market-risk-premium` | `commitment-of-traders-*` (the CFTC file above is free) |
| Market | sector / industry performance and P/E (snapshot and history), `biggest-gainers`, `most-actives`, `company-screener`, `search-symbol`, `search-name`, `exchange-market-hours` | `sp500-constituent`, `historical-sp500-constituent` |
| News, filings | `news/stock`, `news/stock-latest`, `news/general-latest`, `fmp-articles`, `sec-filings-search/symbol`, `insider-trading/search`, `insider-trading/statistics`, `senate-latest` | `news/press-releases`, `institutional-ownership/*` (13F), `esg-*` |
| Technicals | `technical-indicators/rsi`, `/sma`, … (daily) | — |
| Bulk | — | `eod-bulk`, `profile-bulk` and the other `*-bulk` files |

The pack computes its own indicators and returns: quote FMP's only for a ticker the
pack does not cover, and say where the number came from.

### Pack columns from FMP

`src/fmp.py` (since 2026-12-03, owner's choice of scope): one call per US company and
endpoint, paced at about 240 a minute, cached in `data/.cache/fmp/` (TTM 20 hours,
rating history a week, statements 30 days; a 402 is kept 30 days and not asked again).
Foreign listings (`.HK`, `.AS`, `.L`, numeric codes) are skipped without a call. Without
`FMP_API_KEY` none of this is written. No rule (`review`, `edca`) reads these columns.
A 401, a 429 that outlasts its one retry, or five network errors in a row stop FMP calls
for the run (`run_meta.json` `fmp_calls_stopped`); answers already cached are still used.
After a plan change (a lapse, an upgrade), delete `data/.cache/fmp/`: its 402s are kept
30 days. `make snapshot` does not call FMP.

| Pack file | Columns | Endpoint | Point-in-time |
|---|---|---|---|
| `fmp_ratings.csv` | `fmp_rec_cov`, `fmp_rec_score_wt`, `fmp_rec_chg_3m_wt`, `fmp_rec_up_share`, `fmp_rec_down_share`, `fmp_rec_n`, `fmp_rec_month` — the `analyst_trends.csv` measure (Finnhub) from FMP's monthly counts, every US holding in one run | `grades-historical` (monthly since 2019-01) | yes, when it has a fundamentals snapshot for its holdings (the first is 2026-08-29): it reads only months that ended before the cutoff (a month's row may change until it ends). Counts are FMP's history today, not a vintage |
| `constituents.csv` | `fmp_trail_pe`, `fmp_ps`, `fmp_pb`, `fmp_ev_ebitda`, `fmp_net_margin`, `fmp_gross_margin`; `fmp_roe` — asked only for holdings whose yfinance figure is blank or excluded as a data error | `ratios-ttm`; `key-metrics-ttm` | no: today's TTM figures, live packs only |
| `fundamentals.csv` | `<field>_fill_wt`, `<field>_fill_med`, `<field>_fill_cov` for those seven fields — the usual roll-up with FMP standing in where yfinance has no usable value. yfinance's own columns are unchanged: `<field>_fill_cov − <field>_cov` is what FMP added | computed | no |

The fill counts a currency-mismatched holding because FMP converts the statements
(TSM P/S 12.1 on FMP, 0.37 on yfinance in the 2026-11-28 pack; SMH `ps_cov` 0.82 →
`ps_fill_cov` 1.00). ROE is filled only over a book known to be positive: FMP reports a
loss over negative equity as a positive ROE (RBRK +0.48). EV/EBITDA is filled only for a
holding yfinance has no figures for at all: yfinance leaves lenders blank on purpose (KBWB,
KRE), while FMP reports one (JPM 19.2). Not filled: `fwd_pe`,
`rev_growth`, `earnings_growth` (no forward EPS or quarter-on-year growth on these
endpoints). `fmp.income_statement` (quarterly rows with `filingDate`) is in the client
for point-in-time tests; nothing in the pack reads it.

## Gaps & how the analyst fills them

- **ETF valuation (P/E, P/B of the basket)** — yfinance ETF `.info` P/E is unreliable.
  The pack's `fundamentals.csv` builds them from constituents; its `*_fill_*`
  columns already use FMP's `ratios-ttm` / `key-metrics-ttm` where yfinance had no
  usable figure. Beyond that, use WebSearch for the issuer's stated fund P/E as of a
  date.
- **Fund flows / creations-redemptions** — no API on current plans. Use WebSearch
  (etf.com, issuer flow reports, VettaFi) and label as of a date.
- **Precise Treasury curve & CPI/PCE prints** — FMP `economics` (`treasury-rates`,
  `economics-indicators` name="CPI"/"PCE"), not yfinance proxies.
- **Intraday / real-time last price** — FMP `quote` (one symbol per call; batch is
  402 on Starter), `aftermarket-quote`, `historical-chart/5min` or `/1hour`, or
  Massive aggs; yfinance `fast_info` lags slightly.

## Point-in-time notes

- `collect_watchlist(as_of=...)` / `profile(as_of=...)` / `macro.snapshot(as_of=...)`
  truncate the yfinance **price** history to the given date — safe for
  reconstructing a past technical snapshot.
- yfinance keeps **no history** for fund holdings, AUM, sector weights, or
  `.info` fields — those are always "today". `as_of` runs skip them rather than
  stamp today's value onto a past date.
- As-reported fundamentals with a reporting lag: SEC XBRL in code
  (`src/xbrl.py`, used by `make business-test`), or FMP statements, whose rows
  carry `filingDate` / `acceptedDate` (agent-side, or `fmp.income_statement` in code;
  not in the pack). Values are FMP's latest, not the vintage known then.
- `fmp_ratings.csv` in an `--as-of` pack reads only months that ended before the cutoff (a month's row may change until it ends), but the
  counts are FMP's history as it stands today.


## Additionally verified blocked (2026-08-29/30)

| Call | Result |
|---|---|
| FMP `quote` → `batch-quote` | ACCESS DENIED (Premium+). Single-symbol `quote` works. Still HTTP 402 on Starter (2026-12-03). |
| Massive `/stocks/financials/v1/ratios` | HTTP 403 — not entitled |
| Massive `/etf-global/v1/fund-flows` | HTTP 403 — not entitled |
| yfinance `Ticker.get_shares_full()` | returns `None` for ETFs — no flow proxy |
| WebFetch etf.com / etfdb.com / sprott.com | HTTP 403 — use WebSearch snippets, and say the as-of date is uncertain |
| FMP `economics` (any indicator) | returned **only 2 rows per request** on the old plan. On Starter (2026-12-03): about a year of rows a call with `from` / `to` (CPI: 11), one or two without — FRED stays the series in code |

**Net effect:** ETF-level valuation multiples and fund flows cannot be obtained
programmatically. Build valuation from constituents (`src/fundamentals.py`) and
label it as a top-holdings roll-up with its coverage; get flows from the web with
an explicit date caveat, or state that they are unavailable.
