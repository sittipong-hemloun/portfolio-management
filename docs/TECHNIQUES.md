# Comparable projects & borrowed techniques

Notes from a scan of similar open-source / research work (2026-08), and which
ideas this repo adopted. Context: this toolkit only **fetches + computes facts**;
a Claude session does the analysis.

## Comparable projects

| project | what it is | relevance |
|---|---|---|
| **virattt/ai-hedge-fund** (GitHub) | multi-agent "fund": valuation / sentiment / fundamentals / technicals agents + risk + portfolio manager | clean data-fetch ↔ reasoning split; YAML "mandate" files, no hardcoded tickers; JSON records **and** human summary; separate backtest vs live path; lazy credentials |
| **MarketSenseAI 2.0** (arXiv 2502.00415) | LLM agents over SEC filings, earnings calls, macro reports | layered ingestion pipeline (collect → process → store); RAG for unstructured text |
| **"11-sector ETF screener"** (GitHub `sector-rotation`) | seasonality + cycle + relative-strength composite + 15y backtest | RS composite is useful, but their scoring is exactly the layer we deliberately keep OUT of code |
| **Relative Rotation Graph engines** | normalize price vs benchmark → RS-Ratio / RS-Momentum → 4 quadrants | adopted as `analytics.rrg_coordinates()` |
| **Look-Ahead-Bench** (arXiv 2601.13770), López de Prado *purged CV* | benchmarks / methods for decision-time leakage | motivated the `as_of` point-in-time gate |
| **pandera** 0.29+ | schema validation for DataFrames, Pydantic-style | adopted as `src/schemas.py` |

## Adopted in this repo

- **Point-in-time gate** — `analytics.as_of()`, threaded through `collect` /
  `profile` / `macro`. One truncation point; downstream never sees the future.
  Fund holdings/AUM skipped for `as_of` runs (no history available).
- **Schema validation** — `schemas.py`; `collect_watchlist` validates the OHLCV
  input and the fact-table output. yfinance shape drift now fails loud.
- **RRG coordinates** — `rrg_coordinates()`: rolling z-score RS-Ratio + RS-Momentum
  + geometric quadrant. Transparent approximation (exact JdK formula is proprietary).
- **LLM-facing output** — `digest.facts_digest()` / `macro_digest()`: compact
  markdown + a `METRIC_LEGEND` pinning every unit, so a model never misreads a
  decimal as a percent. `collect` also writes JSON records alongside CSV.
- **Config as data** — `config/watchlist.yaml` + `config/run.yaml`; the `.py` is a
  thin loader. Edit the list without touching code.
- **Provenance** — `runmeta.py` writes `<artifact>.meta.json` (utc time, lib
  versions, git sha, `as_of`) so "why did this number change" is answerable.
- **On-disk cache** — `collect` caches the yfinance pull under `data/.cache/`
  (TTL from `run.yaml`); same-day reruns are ~20× faster.
- **Pick ledger** (2026-11-01) — `analysis/runs/<date>/picks.json` + `src/outcomes.py`:
  realised return vs SPY / benchmark and stop-level breaches of every recorded pick.
  Out-of-sample evidence on the process (Bailey & López de Prado on selection bias).
- **Portfolio risk facts** — `holdings.portfolio_risk`: per-position risk share,
  vol and drawdown of the current mix.
- **Leveraged-fund decomposition** — `analytics.letf_tracking`: return vs L x
  underlying = path effect (ideal daily reset) + costs, and the L(L-1)/2 sigma^2
  variance drag (Avellaneda & Zhang 2010; Cheng & Madhavan 2009).

- **Research-grade momentum** — `ret_12_1` (skip-month), `ret_12_1_over_vol`
  (vol-scaled, Moskowitz–Ooi–Pedersen) and `fip_id_12_1` (information
  discreteness, Da–Gurun–Warachka 2014).
- **Correlation output** — `correlation_1y.csv` per pack + `nearest_fund_*`.
  Hierarchical cluster order (HRP-style) skipped: it would add scipy.

- **Base rates (outside view)** (2026-11-08) — `src/base_rates.py`: episode starts of a
  stated condition across every fund's history, forward-return stats next to an
  all-days baseline, with distinct event months as the honest sample size.
- **Owner tools** — `make holdings MIX=...` (what-if risk of weights the owner types)
  and `make watch` (`config/watch.yaml` conditions; weekly scheduled task).

## Considered, deliberately skipped

- **Full backtest engine / walk-forward** — out of scope; `as_of` is enough to
  reconstruct a past snapshot on demand.
- **Multi-agent orchestration** (AI-hedge-fund style) — one Claude session with
  this toolkit + MCP covers it; agents would add moving parts, not signal.
- **RAG over filings** — MCP (`bigdata`, FMP) + WebSearch already cover unstructured.
- **polars / Dask** — 59 rows; pandas is fine.
- **A `composite_score`** — skipped while judgement was kept out of code. That rule was
  lifted on 2026-11-08 at the owner's request; revisit if a score is wanted.

## Still open (not yet done)

- Weighted fund P/E from holdings (needs a batch quote for the constituents —
  FMP `quote` via MCP, then weight by `top_holdings`).
- Fund-flow history — no clean free source; WebSearch (etf.com / VettaFi), dated.
- Survivorship: the watchlist is funds that exist today; fine for forward-looking
  work, a caveat for any historical `as_of` study.
- Research scan 2026-10-31 → [RESEARCH_2026-10-31.md](RESEARCH_2026-10-31.md) §4:
  pick ledger + outcomes, portfolio risk facts, LETF decay facts, 12-1 / vol-adjusted /
  frog-in-the-pan momentum, correlation output, own-history percentiles, constituent
  breadth, FRED leading indicators, CFTC COT, fund inception age. All are facts
  (bucket A); allocation / optimizer weights stay out of code.
