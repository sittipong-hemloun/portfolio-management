# AI playbook — how to get data out of this project

Read this before answering any market question with this repo. It tells you what
to run, what the numbers mean, what is missing, and how to fill the gaps.

**The rule that governs everything here:** the code produces *facts*. It never
scores, ranks or recommends. The judgement is yours, made in the conversation,
from the tables below.

---

## 0. Sixty-second version

```bash
make brief                    # full evidence pack -> analysis/runs/<today>/
```

Then read, in this order:

1. `analysis/runs/<date>/macro.md` — what regime you are in
2. `analysis/runs/<date>/fundamentals.csv` — **is the business growing?** ← the priority
3. `analysis/runs/<date>/facts.md` — what price is doing, and whether it contradicts #2
4. `analysis/runs/<date>/run_meta.json` — when this was pulled, so you can date every claim

Then fill the gaps in §4 from the web and MCP tools, and only then form a view.

---

## 1. Commands

| Goal | Command |
|---|---|
| Everything, dated folder | `make brief` |
| Everything, point-in-time | `make brief ARGS="--as-of 2026-06-30"` |
| Just some names | `.venv/bin/python src/brief.py --tickers GDXJ COPX ARKG` |
| Fast (skip constituent pass) | `make brief ARGS="--no-fundamentals"` |
| Business metrics only | `make fundamentals T="GDXJ COPX ARKG"` |
| Price/trend facts only | `make collect` |
| Macro only | `make macro ARGS="--md"` |
| One fund in depth | `make profile T=GDXJ` |
| Verify the toolkit | `make test && make lint` |

**Always use `.venv/bin/python`.** Bare `python` is 3.14 here with a broken
`ensurepip`; the venv is 3.13.

Runs are written to `analysis/runs/<date>/` and never overwrite each other. Put
your own write-ups in that same dated folder.

---

## 2. Reading `fundamentals.csv` — the business-demand table

This is the file that answers "which sub-industry actually has demand." Lead with it.

| Column | Meaning |
|---|---|
| `rev_growth_wt` / `rev_growth_med` | revenue growth, weighted and median, decimal |
| `earnings_growth_wt` | earnings growth, decimal |
| `net_margin_wt`, `gross_margin_wt`, `roe_wt` | profitability |
| `profitable_weight` | how much of the basket **earns money** |
| `n_profitable` | how many of the holdings are profitable |
| `fwd_pe_wt`, `trail_pe_wt` | forward and trailing P/E |
| `fwd_over_trail_pe` | **below 1 = market expects earnings to grow.** The single most useful forward-looking number in the file |
| `ev_ebitda_wt`, `ps_wt`, `ps_med`, `pb_wt` | valuation |
| `top1_weight`, `top3_weight` | concentration — how much is really one stock |
| `weight_covered`, `*_cov` | **how much of the fund these numbers describe** |

### Three traps, all of which have already bitten

1. **Always quote the median next to the weighted figure.** When they diverge, the
   weighted number is describing one or two outliers. Real case: ARKG's weighted
   P/S was 139x while the median was 15.7x — two holdings (Absci ~958x,
   CRISPR ~417x) produced the entire gap. Quoting only the weighted figure
   materially misstates the fund.
2. **Check `profitable_weight` before calling anything a growth story.** A basket
   can post triple-digit revenue growth with 14% of its weight profitable. That is
   a different risk than the same growth at 100% profitable.
3. **Check `weight_covered`.** These are top-holdings roll-ups, typically 40–60% of
   the fund. Say so when you quote them. They are *not* vendor ETF multiples.

---

## 3. Reading `facts.md` / `facts.csv` — price and structure

Units are documented in `src/digest.py::METRIC_LEGEND` and printed under every
digest. Returns and ratios are **decimals** (0.12 = +12%), never percents.

The columns that carry the most information, and why:

- `last_ma_cross_dir` + `last_ma_cross_days_since` — **the discriminator.** A +29%
  month inside a 42-day-old *death* cross with the trough 21 days back is a
  counter-trend bounce. A +27% month in a 291-day-old *golden* cross at a new
  high is a trend. These look identical in a returns column and opposite here.
- `dist_from_252d_high`, `close_over_sma200` — extension. `+52%` over the SMA200
  is a very different entry than `+10%`.
- `rrg_ratio` / `rrg_momentum` / `rrg_quadrant` — relative rotation vs the fund's
  own benchmark. Quadrant names are geometric, not advice.
- `obv_trend_63d` — **volume confirmation.** Positive means the advance is being
  bought. Price highs with negative OBV is a non-confirmation worth naming.
- `sharpe_1y`, `max_dd_1y`, `ann_vol_1y` — risk. `sharpe_1y` uses a live 3M T-bill.
- `pivots_below` / `pivots_above` + `atr14` — build entry and stop levels from
  these, not from round numbers.

---

### Macro: watch the per-row `as_of`

`macro.csv` carries an `as_of` column **per proxy**, and they do not always agree —
futures (gold, copper, WTI) often settle a session ahead of the equity-linked
series. A recent run had commodities at 2026-08-28 while yields and VIX were still
2026-08-27. That is not a bug; it is why the column exists. **Quote the per-row
date, never a single "as of" for the whole macro table**, and be careful comparing
a commodity move against a yield move pulled from different sessions.

## 4. What the code CANNOT give you, and where to get it

This is the important section. Do not silently omit these — state them.

| Gap | Status | How to fill it |
|---|---|---|
| **Fund flows** | No source reachable from code. `yfinance.get_shares_full()` returns `None`; Massive `etf-global/fund-flows` returns **403**; FMP `etfAndMutualFunds` is **plan-gated**. | WebSearch for `"<TICKER> ETF net flows"` (etf.com, VettaFi, etfdb). **Direct WebFetch of etf.com and etfdb.com returns HTTP 403** — the numbers surface only through search snippets, which blend providers and as-of dates. Say that when you quote them. |
| **Vendor ETF multiples** | Not obtainable. | Use `fundamentals.csv` (constituent roll-up) and label it as your own construction. The issuer's own fund page (e.g. globalxetfs.com) often publishes a headline P/E — and it can differ a lot from the constituent roll-up, because methodologies differ on loss-makers. Quote the range, not one number. |
| **Analyst estimate revisions** | Not in yfinance. | FMP `analyst` per constituent, or WebSearch. |
| **Inflation / Treasury curve / Fed** | Partial. | FMP `economics` → `treasury-rates`, `economics-indicators`, `economics-calendar`. **Returns only 2 rows per request on this plan** — so year-over-year CPI cannot be computed from it; get y/y from the web. |
| **Real-time / latest quote** | yfinance daily bars can lag a session. | **Massive** `/v2/aggs/ticker/{T}/range/1/day/{from}/{to}` is authoritative and has been a full day ahead of yfinance. Always cross-check the last close before quoting a price. |
| **Dated catalysts** | None. | WebSearch. Demand a *date* — "strong secular demand" is not a catalyst. |

### MCP tool status (verified 2026-08-29/30 — re-verify if a call fails)

| Server | Works | Blocked |
|---|---|---|
| **Massive Market Data** | `/v2/aggs/...`, `/v3/reference/tickers/...` | `/stocks/financials/v1/ratios` → 403; `/etf-global/v1/fund-flows` → 403 |
| **FMP** | `quote` (single), `economics` (treasury-rates, indicators, calendar) | `chart`, `etfAndMutualFunds`, `technicalIndicators`, `batch-quote` → ACCESS DENIED. **Do not retry these.** |
| **Bigdata.com** | `find_securities` | search/tearsheets need OAuth |
| **TradingView** | `tv_launch`, `tv_health_check` | data tools need a chart loaded first (`chart_set_symbol`) |
| **WebSearch / WebFetch** | news, flows, catalysts, analyst views | etf.com, etfdb.com, sprott.com → 403 on direct fetch |

---

## 5. Editing the watchlist

`config/watchlist.yaml` is **yours** — pure data, no logic. Add or remove tickers
freely; only `ticker` is required. `sub_sector`, `group` and `benchmark` are
editorial tags used for grouping and relative-strength comparison.

`config/run.yaml` holds run parameters: `price_period`, return/RS windows, RRG
settings, benchmarks, macro proxies, cache TTL, and `risk_free_annual` (`auto`
fetches the live 3M bill; set a decimal to pin it).

---

## 6. Discipline when you write the answer

- **Date every number.** "GDXJ $128.80 (2026-08-28 close)". Never an undated price.
- **Separate fact from opinion** explicitly. Measurements are facts; the regime
  label, the ranking and any "cheap/expensive" call are opinions.
- **Say what you could not verify.** An honest "fund flows unavailable" beats an
  invented figure. Every gap in §4 belongs in a limitations section.
- **Do not add scoring code.** If you catch yourself writing weights for a
  `composite_score()`, stop — that belongs in your reasoning, not the repo. A test
  (`test_analytics_has_no_scoring_or_ranking_symbols`) enforces this.
- **Cross-check the latest close** against Massive before quoting a price.
- **Prefer the median** when weighted and median diverge, and show both.
