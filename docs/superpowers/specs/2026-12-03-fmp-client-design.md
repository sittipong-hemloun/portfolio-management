# FMP REST client and what it adds to the pack — design (2026-12-03)

Approved by the owner 2026-12-03.

## Why

The owner bought FMP Starter on 2026-12-03. Agents reach it through the `fmp` MCP
server; no `src/` module reads it. The owner's priority is business demand over price
action, so FMP enters the pack where it adds facts about what the funds own.

## Scope the owner chose

1. **Analyst rating history in the pack** (`grades-historical`): monthly
   buy / hold / sell counts per holding since 2019-01 (about 94 months, probed on NVDA
   and SMCI). Finnhub, behind `analyst_trends.csv`, gives a few months and fills over
   several runs; FMP gives full coverage in one run and works in `--as-of` packs.
2. **Fill yfinance blanks with TTM figures** (`ratios-ttm`, `key-metrics-ttm`), as
   separate columns. Measured on the 2026-11-28 pack: the real gaps (not loss-makers,
   not non-US) are about 1–5% of fund weight per field.
3. **Statements with `filingDate`**: in the client only, for later point-in-time tests.
   Not in the pack (it would repeat trailing growth, which `business_test` found no
   ranking power in).

Approaches considered: client only with no pack change (the owner wanted the data in
the pack); all three in the pack (statements add a repeat of trailing growth);
overwriting yfinance values with FMP's (rejected: coverage would shift between runs
without a trace, the comparability problem `rollup_method` exists to prevent).

## Goals, non-goals, anti-goals

- Goal: one client, `src/fmp.py`; two new pack outputs; every new column in
  `digest.METRIC_LEGEND`; tests offline.
- Non-goal: testing whether rating changes predict returns (a follow-up with its own
  locked verdict rule); quarter-on-quarter growth or forward P/E from FMP.
- Anti-goal: an FMP value silently replacing a yfinance one; a 402 retried every run;
  the key in a URL or a log; any rule (`review`, `edca`) reading the new columns.

## Design

### `src/fmp.py` — the one REST client

- `https://financialmodelingprep.com/stable/<endpoint>`, key from `FMP_API_KEY` in an
  `apikey` header. Without a key: return None, no call.
- Cache: `data/.cache/fmp/<endpoint>/<SYMBOL>.json` holding `{saved, status, data}`.
  TTL per endpoint: TTM 20 h (like `holding_info_ttl_hours`), `grades-historical` 7 days,
  statements 30 days.
- HTTP 402 is cached as plan-gated for 30 days and not asked again. Non-US symbols
  (an exchange suffix such as `.HK`, a numeric code, a space) are skipped without a
  call; `BRK.B` is sent as `BRK-B`.
- Pacing about 240 calls a minute (Starter allows about 300); HTTP 429 → wait 60 s,
  retry once. An error body (not a JSON list) is not cached.
- Numbers through `fundamentals._num` (fmp imports fundamentals; fundamentals imports
  fmp inside a function, so there is no import cycle).
- Wrappers: `ratios_ttm`, `key_metrics_ttm`, `grades_historical`,
  `income_statement(period, limit)`.

### Pack, part 1: `fmp_ratings.csv`

Per fund: `fmp_rec_score_wt`, `fmp_rec_chg_3m_wt`, `fmp_rec_up_share`,
`fmp_rec_down_share`, `fmp_rec_cov`, `fmp_rec_n`, `fmp_rec_month`. Same math as
`analyst_trends.csv` (5 = strong buy … 1 = strong sell; change against the snapshot
about three months back), reusing `analyst_trends.symbol_trend` / `fund_trends`.
Live and `--as-of` (monthly rows cut at the as-of date; holdings from the snapshot the
as-of pack uses). Values are FMP's current history, not a vintage known then.

### Pack, part 2: TTM fill

- `constituents.csv`: `fmp_trail_pe`, `fmp_ps`, `fmp_pb`, `fmp_ev_ebitda`,
  `fmp_net_margin`, `fmp_gross_margin` (`ratios-ttm`), `fmp_roe` (`key-metrics-ttm`),
  fetched only for US holdings whose yfinance value is blank in at least one of the
  fields the endpoint supplies.
- `fundamentals.csv`: `<field>_fill_wt`, `<field>_fill_med`, `<field>_fill_cov` for the
  seven fields: the same roll-up rules (harmonic, positive only, invalid masks),
  yfinance where it has a value, FMP otherwise. yfinance columns unchanged.
- Live packs only (FMP TTM has no history); an `--as-of` pack carries whatever its
  snapshot's files hold.

### Left to the builder

Column order, helper names, how `brief` reports FMP progress, the `run_meta` field
recording whether FMP was used.
