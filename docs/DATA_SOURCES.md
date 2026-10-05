# Data sources — status & routing

> **Operating manual: [AI_PLAYBOOK.md](AI_PLAYBOOK.md).** That file has the full gap
> table and the workaround for each. This one is the raw vendor status.
>
> Last verified **2026-08-30**. Re-verify whenever a call fails — plan tiers change.

The Python toolkit runs on **yfinance only** (keyless, in the venv) and only
**fetches + computes facts** — no scoring, no ranking, no recommendations. All
judgement is the analyst's / Claude's.

The MCP tools below live in the Claude agent session, not the venv — the analyst
calls them directly and merges results. Simulated "today" in this environment is
~2026-08-29; yfinance history is real up to that point.

## Toolkit engine

| Source | Where | Status | Use for |
|--------|-------|--------|---------|
| **yfinance** `1.7.0` | venv (`.venv`) | ✅ working | prices, OHLCV history, fund holdings, sector weights, AUM, expense ratio, fast_info, analyst consensus per holding (`revenue_estimate` / `eps_trend` / `eps_revisions`, one earningsTrend call; thin or empty for small non-US names, e.g. 7610.TW). Consumed by `analytics.py` (indicator math), `collect.py` (fact table), `fund_profile.py`, `macro.py`. |
| **FRED (St. Louis Fed)** | venv (`src/fred.py`) | ✅ working (keyless) | Official macro series: Fed Funds (`DFF`), M2 (`M2SL`), 5Y/10Y Breakeven Inflation (`T5YIE`, `T10YIE`), Financial Stress (`STLFSI4`), High Yield OAS Spread (`BAMLH0A0HYM2`). Keyless via `curl_cffi` + optional `FRED_API_KEY`. Consumed by `macro.py`. |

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
