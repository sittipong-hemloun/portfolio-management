---
name: market-lookup
description: Look up stock or ETF data in this repo — price, trend, returns, holdings, valuation / growth, fund flows, earnings dates, macro, owner's holdings and past picks. Use for any quick data question ("what is SMH's P/E", "which funds own NVDA", "how did AAPL do this month", "what is the latest close"), before running a full brief.
---

# Stock / ETF lookup (portfolio-management)

The routing table is `docs/TOOLS.md`: read it first, it maps each question to the
cheapest tool. This skill is the order of work.

1. **Disk before network.** Newest `analysis/runs/<date>/` holding `run_meta.json`
   (`facts.csv`, `fundamentals.csv`, `constituents.csv`, `flows.csv`, `macro.md`, ...) or
   `make query SQL="SELECT ... FROM latest_facts ..."` (DuckDB views and schema:
   `.venv/bin/python src/db.py --tables`). Pack files are hidden from ripgrep: read by
   path or `rg --no-ignore`.
2. **Fetch only what the pack lacks.** A ticker outside the watchlist, or a date
   after the pack: `src/data_fetcher.py` (prices) or `src/collect.py <TICKERS> --stem
   <scratch path>` (facts; without `--stem` it overwrites `data/etf_facts.*`). Do not
   edit `config/watchlist.yaml` to look something up.
3. **Agent-side tools last** (TradingView, Massive when loaded, WebSearch for news /
   flows / catalysts). Check what is loaded; skip any call `docs/DATA_SOURCES.md`
   lists as blocked.
4. **Answer with provenance.** Date every number (pack date or fetch time). Cross-check
   a close that feeds a decision: for an ETF, `price_check.check` (Nasdaq, no key; recipe
   in `docs/TOOLS.md`); for a stock, Massive or TradingView if loaded, else say the
   close is single-sourced. Name what no tool here gives (`docs/TOOLS.md`, last section)
   instead of filling it in.

Always `.venv/bin/python` or `make`. A request for new picks, a re-check of current
picks, or a ranking is the `cio-brief` skill, not this one. Facts only here: no score,
rank or buy / sell call. The owner's framing for analysis answers is in `AGENTS.md`.
