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

- **Signal test + evidence prior** (2026-11-12) — `src/signal_test.py`: point-in-time
  rank IC of each price fact against forward 1m / 3m / 6m returns on this watchlist,
  non-overlapping windows, both halves reported (Grinold & Kahn's information
  coefficient; Harvey, Liu & Zhu 2016 on testing many signals at once). `src/prior.py`
  writes each fund's percentile on the configured signals into the pack. The first
  ranking in the code, at the owner's request; price history only.
- **Ledger diagnostics + calibration** (2026-11-12) — `outcomes`: a pick's rank inside
  its own universe (selection vs market), the return after a broken level, the prior
  on the pick date, and the Brier score of stated probabilities (Tetlock; proposal A2
  of RESEARCH_2026-11-08).
- **Loss at exit + chandelier level** (2026-11-12) — `review` adds what the owner's
  `exit_if` levels bound in points of the account; facts gain `chandelier_stop`
  (LeBeau's chandelier exit) as a trailing reference.

- **Rule replay** (2026-11-13) — `src/rule_replay.py`: the owner's trend gate replayed
  per fund against holding, decided weekly, traded a bar later (Faber 2007's
  10-month-SMA timing result on asset classes: lower drawdown, similar return; here on
  thematic funds the drawdown result holds and the return result does not). `review`
  quotes it per position; `on_trend_fail` / `on_business_fail` and
  `max_loss_per_position_pp` are the owner-side rules it informs. Since 2026-11-14 the
  replay also pays idle cash the fed funds rate (`*_cash` columns): the 0% figure
  overstated what the rule cost in high-rate years.

- **Wider look-through** (2026-11-14) — `src/fund_holdings.py`: the business roll-up reads
  25 holdings instead of ten. Chan, Jegadeesh & Lakonishok (1996) is why the estimate
  columns matter (revisions in consensus forecasts predict returns for 6-12 months);
  reading only a fund's ten largest names overstated them for cap-weighted funds.
- **Dated catalysts** (2026-11-14) — `src/catalysts.py`: weight of a fund's holdings
  reporting earnings within 7 / 14 / 30 days.
- **Official fund flows** (2026-11-14) — `src/edgar.py`: sales minus redemptions from each
  fund's SEC N-PORT → `flows.csv`. Read as a crowding gauge: Brown, Davies &
  Ringgenberg (2021, Review of Finance) found high-flow ETFs returned less afterwards
  (non-fundamental demand that reverses). Quarterly and one to five months old here,
  so weaker than the monthly flows of that study.
- **Filed holdings for the look-through** (2026-11-14) — the same filing lists every
  position by CUSIP; `src/openfigi.py` maps CUSIP → ticker, so funds without an Alpha
  Vantage list are also read past their top ten.
- **Analyst rating changes** (2026-11-14) — `src/analyst_trends.py`: the change, not the
  level (Womack 1996; Jegadeesh, Kim, Krische & Lee 2004).
- **Second price source** (2026-11-14) — `src/price_check.py`: `review` compares each
  close it uses with Nasdaq's and warns on a mismatch.
- **Monthly EDCA system** (2026-11-13) — `src/edca.py` on `config/edca.yaml`, following
  the review, with a ledger (Dunham & Friesen 2012).

## Considered, deliberately skipped

- **Volatility-managed exposure** (Moreira & Muir 2017) — scaling a position down when
  recent variance is high looked good in spanning regressions but did not beat the
  unmanaged version in direct, real-time comparisons (Cederburg, O'Doherty, Wang &
  Yan 2020, 103 strategies; DeMiguel et al. 2024 on costs). Not added as a rule.
- **Bands and slower schedules for the trend gate** — tested in a spike on 2026-11-13
  (3%, 5%, 10% bands; monthly decisions): the return cost stayed at 2-4% a year.
  Consistent with Kaminski & Lo (2014): a stop rule lowers expected return unless
  returns trend, and helps only where they do.

- **Full backtest engine / walk-forward** — still out of scope: no trades, costs or
  position sizing are simulated. `make signal-test` covers the narrow question of
  whether a fact ranked forward returns; `as_of` reconstructs a past snapshot.
- **Multi-agent orchestration** (AI-hedge-fund style) — one Claude session with
  this toolkit + MCP covers it; agents would add moving parts, not signal.
- **RAG over filings** — MCP (`bigdata`, FMP) + WebSearch already cover unstructured.
- **polars / Dask** — 59 rows; pandas is fine.
- **A `composite_score`** — skipped while judgement was kept out of code. That rule was
  lifted on 2026-11-08 at the owner's request; revisit if a score is wanted.

## Still open (not yet done)

- Weighted fund P/E from holdings (needs a batch quote for the constituents —
  FMP `quote` via MCP, then weight by `top_holdings`).
- Fund-flow history — N-PORT filings go back to 2019: a quarterly flow series per fund
  could be built and put through `make signal-test`. Not done.
- Business-demand history — built 2026-11-14 as `make business-test` (XBRL frames times
  N-PORT holdings by quarter). It covers trailing reported growth only: consensus has
  no free history, so the live gate's own input is still untested. First result: rank
  IC about zero at 1, 3 and 6 months (64 funds, 2019-12 to 2026-11).
- Fund age — Ben-David, Franzoni, Kim & Moussawi (2023, RFS): specialised ETFs are
  launched on attention-grabbing, overvalued themes. `fund_profile` reads the
  inception date; no fact uses it yet.
- Survivorship: the watchlist is funds that exist today; fine for forward-looking
  work, a caveat for any historical `as_of` study.
- Research scan 2026-10-31 → [RESEARCH_2026-10-31.md](RESEARCH_2026-10-31.md) §4:
  pick ledger + outcomes, portfolio risk facts, LETF decay facts, 12-1 / vol-adjusted /
  frog-in-the-pan momentum, correlation output, own-history percentiles, constituent
  breadth, FRED leading indicators, CFTC COT, fund inception age. All are facts
  (bucket A); allocation / optimizer weights stay out of code.
