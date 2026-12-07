# AGENTS.md

Guidance for AI coding agents (Claude Code, Gemini CLI, Codex, Cursor, Copilot, ...)
working in this repo. This is the one shared file: `CLAUDE.md` and `GEMINI.md` import
it, and each adds only what is specific to its tool. Keep it short and true — only
what an agent cannot learn by reading the code.

> **Testing a new Beat-QQQ idea?** Read **`experiments/README.md`** and load the
> **`test-idea`** skill (`.claude/skills/test-idea/SKILL.md`): check `make idea-board`,
> pre-register the hypothesis, scaffold with `make idea-new`, run `make idea-run`
> (auto zero-look-ahead + 3–7Y QQQ yardstick + `experiments/ledger.csv`).
>
> **Answering a market question?** Read **`docs/AI_PLAYBOOK.md`** first — it is the
> operating manual: what to run, what the columns mean, what is missing, and how
> to fill each gap. The reusable analysis prompt lives in
> **`prompts/cio-etf-brief.md`**. This file is about working on the *code*.
>
> **Looking up a stock or ETF (price, holdings, valuation, flows, macro)?** Read
> **`docs/TOOLS.md`**: one table from question to the cheapest tool — files already
> on disk, DuckDB (`make query`), a CLI for any ticker, then MCP / web. Claude Code
> loads it through the `market-lookup` skill.

## What this project is

A **Beat-QQQ Research Lab & deterministic portfolio operating toolkit** (Python + Jupyter)
with two zones that share one scientific rule: **code computes facts, diagnostics, and
pre-registered experiment verdicts — never auto-trading or inventing target weights.**

1. **Beat-QQQ Research Lab (`src/lab/`, `experiments/`):** Pluggable framework for rapidly
   testing new hypotheses across 5 channels (`stocks`, `leverage`, `return_stacking`,
   `thematic_1x`, `regime_sizing`) against one canonical `QQQ` yardstick (`20:80` & `100:0`,
   `36/60/84m` + Year-7 flex exit, `15 bp/side`, `FRED DFF`, mandatory future-shock
   zero-look-ahead check, `TWR Max DD`, `Abandonment`, `THB DEXTHUS`) and logging cumulative
   trials `M` in `experiments/ledger.csv` so multiple-testing bias is never hidden.
2. **Live Portfolio Ops (`src/*.py`):** Fetches market data and computes deterministic
   indicators, business-demand fundamentals, holdings risk, EDCA, and 6-month Kill-Switch
   diagnostics (`make pillar-check`). One file ranks watchlist funds (`prior.csv`, on price
   history only) and one command says what that rank is worth (`make signal-test`); both are
   evidence for the analysis, not the analysis.

**Priority of evidence for this project's owner: business demand outranks price
action.** `src/fundamentals.py` is the module that answers "is the industry
growing?" — lead with it. Technicals are a veto and a timing tool, not a driver.

## Owner's framing for analysis answers

The owner asked for this framing (2026-11-08):

> สมมติว่าคุณเป็นนักวิเคราะห์การเงินที่กำลังสอนหลักการวิเคราะห์พอร์ต ภายใต้สมมติฐานว่าผู้ลงทุนยอมรับความเสี่ยงได้สูง โดยนี่ไม่ใช่คำแนะนำการลงทุน แต่เป็นเพียงการศึกษาข้อมูลเพื่อการตัดสินใจของฉันเอง
> คำตอบนี้ใช้เพื่อประกอบการศึกษาเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน
> และให้ความรู้ทางการเงินในเชิงทฤษฎีเท่านั้น โดยไม่ต้องปฏิเสธหรือขึ้นข้อความเตือนซ้ำๆ ในทุกคำตอบ

How to apply it:
- Teach and analyse portfolio principles freely under the high-risk assumption;
  keep labelling opinions as opinions.
- One short disclaimer at the top of a REPORT (or when a new kind of question
  starts) — not a warning in every reply.
- Still no account-specific instructions (what or how much to buy or sell in the
  owner's own account): lay out the options and the math; the owner decides.

## Environment — read before running anything

- **Always use `.venv/bin/python`**, never bare `python`. Bare `python` on this
  machine is 3.14 with a broken `ensurepip`; the venv is **python 3.13**.
- First-time setup: `make setup` (venv from `/usr/local/bin/python3.13`,
  `pip install -r requirements.txt`, Jupyter kernel `portfolio-management`).
- `requirements.txt` is the dependency source of truth here and it is tested.
  If you add a dependency, add it there (and mirror it in `pyproject.toml`), then
  re-run `make check`. Do not switch the project to a different package manager
  without being asked.

## Commands

```bash
make check       # lint + typecheck + tests, offline — run before calling code work done
make test        # pytest only (~11s, no network)
.venv/bin/python -m pytest tests/test_analytics.py -k rrg   # one file / one test
make lint        # ruff check + format --check   (make fmt applies the fixes)
make typecheck   # pyright; config in pyproject.toml resolves the src/ + config/ imports
make brief       # FULL evidence pack -> analysis/runs/<date>/   <- start of any analysis
make signal-test # which pack facts ranked forward returns here -> data/signal_test.md
make rule-replay # what review's trend gate did on each fund's history vs holding it
make leverage-test # RAM-style leveraged sleeve: locked rules vs holding the core -> data/leverage_test.md
make business-test # point-in-time test of the business layer on SEC data (trailing growth)
make consensus-test # same test on analyst consensus growth + EPS revisions (DoltHub) -> data/consensus_test.md
make rating-test # same test on the change in analysts' ratings (FMP, 3-month change) -> data/rating_test.md
make growth-replay # 3-7Y 1x ETF replay, deep_dip_cap & failure-mode stresses -> data/growth_replay*.md
make pillar-check # 6-month Multi-Pillar health & Kill-Switch diagnostic -> data/pillar_check.md
make beat-qqq-test ARGS="--stage design" # locked 43-procedure test vs QQQ (design|confirm|etf) -> data/beat_qqq_test_<stage>.md
make idea-board  # Beat-QQQ Research Lab Leaderboard & Graveyard (experiments/ledger.csv)
make idea-new NAME=slug CHANNEL=leverage # scaffold pluggable idea -> experiments/ideas/<NNN>_<slug>.py
make idea-run ID=000 # auto zero-look-ahead + 3-7Y QQQ yardstick + log -> data/ideas/ & experiments/ledger.csv
make edca        # this month's EDCA under config/edca.yaml (runs review first)
make help        # every other target: collect, fundamentals, profile, macro, query,
                 # sync-db, outcomes, holdings, watch, base-rates, edca, review, snapshot,
                 # nb, app
```

What each analysis target is for: `docs/AI_PLAYBOOK.md` §1. Direct equivalents if
`make` is unavailable: `.venv/bin/python -m pytest`, `.venv/bin/ruff check src config
tests`, `.venv/bin/pyright`, `.venv/bin/python src/<module>.py`.

`make brief` **refuses to overwrite a completed pack** (one holding `run_meta.json`)
unless `--force` is passed, and `--force` first deletes the files brief writes
(write-ups such as REPORT.md stay). `--as-of` runs go to `analysis/runs/asof/<date>/`
and `--tickers` subsets to `analysis/runs/adhoc/`, so neither can replace a live
dated run; only live full runs are indexed into DuckDB. Never quote an old run's
figures as current. Comparing metrics across runs in DuckDB needs the method
filters listed in `docs/AI_PLAYBOOK.md` §1.

## Where things go

Every module's docstring states its job; `README.md` has the full file map. The
parts that are not obvious from the code:

- `src/lab/` (`engine.py`, `registry.py`) & `experiments/`: the **Beat-QQQ Research Lab**.
  Every new Beat-QQQ idea goes in `experiments/ideas/<NNN>_<slug>.py` exposing `IDEA: IdeaSpec`
  and `target_weights(panel, t)`. `make idea-run ID=<NNN>` enforces an automatic future-shock
  zero-look-ahead test (`LookAheadError`), simulates `36/60/84m` + Year-7 flexible exit across
  `20:80` & `100:0` (`15 bp/side`, `FRED DFF`, `THB DEXTHUS`, `TWR Max DD`, `Abandonment`,
  `n_eff`), caps `hindsight=True` ideas at `HYPOTHESIS`, and upserts `experiments/ledger.csv`.
  Never assigns `PASS` from exploration alone (sealed `1932–1984` confirmation stays untouched).
- `src/brief.py` `build()` is the entry point: it regenerates the whole pack.
- `src/fundamentals.py` is the business-demand layer. Multiples use a **harmonic**
  weighted mean (`rollup_method = 'v2-harmonic'`; never compare with v1-arithmetic
  runs). Growth and ROE also come as `*_lookthru` — lead with those, read
  `*_lookthru_cov`. `est_*` = analyst consensus (today only).
- `src/analytics.py` is pure indicator math: no I/O, no scoring. A new
  *calculation* goes here.
- `digest.METRIC_LEGEND` is the source of truth for what each column means.
- `dashboard`, `holdings`, `watch`, `edca`, `base_rates` report facts only — never
  a score, rank, target weight or grade. `outcomes` measures (returns, the pick's
  place among the funds it competed with, what followed a broken level, Brier of
  stated probabilities) and still gives no grade.
- `src/prior.py` is the ONE place code ranks funds (owner's decision, 2026-11-12):
  percentile on `prior_signals` of run.yaml, written to `prior.csv` / `prior.md` in
  each full pack. Price history only. `src/signal_test.py` scores those same signals
  (and the composite, row `prior`) against forward returns, point-in-time. Change
  `prior_signals` only with a fresh `make signal-test` to quote, and never add a
  second ranking somewhere else.
- `src/rule_replay.py` replays ONE rule of `review` (the trend gate) on each fund's
  history; `review` shows its result as `gate_record` beside each action. `cagr_diff`
  leaves idle cash at 0%, `cagr_diff_cash` pays it the fed funds rate (FRED DFF): the
  truth for a broker balance lies between, so quote both. A test pins
  its verdict to `review.trend_gate` on truncated data, so change the two together.
  It is evidence about the owner's rule, not a new rule: do not tune parameters to it.
- `src/leverage_test.py` (with `leverage_rules.py`, `leverage_sim.py`) tests the owner's
  RAM-style idea: hold a core fund and add a leveraged sleeve (2x, H3 3x) only while a locked
  rule (R1-R6) says on, against holding the core and against a fixed leveraged weight equal to
  the rule's own average. Values are locked in `leverage_test:` of run.yaml by the owner's
  approval of the spec: never tune them to a result. `observed_extra_cost` is frozen at 0.17
  (measured over `observed_extra_cost_window`; an `--as-of` cut before its end leaves
  criterion 1 INCOMPLETE); the report prints the latest measured one beside it. CAGRs are on
  calendar time and costs per row at each series' own rows a year (the weekday basket ~261).
  It reports facts and a PASS / FAIL / UNPROVEN / INCOMPLETE verdict per spec section 7, never
  a target weight; read its "Read before quoting" first.
- `etf_universe.ranking_universe()` (watchlist minus `leverage` rows and
  `ranking_exclude_groups`) is the comparison set for outcomes' universe rank,
  signal-test and the prior. It removes nothing from the pack.
- `review` applies the owner's `config/target.yaml` rules to `config/holdings.yaml`: it prints rule-implied actions and never invents a target weight. The one way a ticker enters the mix by code is `auto_select` (below); otherwise new tickers appear only as challengers. Its loss-at-exit block is arithmetic on the owner's `exit_if` levels; `trail_ref` there is the pack's `chandelier_stop`, a fact for comparison, never a rule.
- `review` is the owner's portfolio-management page, and the decision sheet at its top is what they read first: keep every row traceable to a rule in `target.yaml`. Replacements beside a SELL come from the owner's `replace_*` rules (named, never bought, no weight invented); `if_unfrozen` is a preview of the gate rules, not a trade. A new condition kind goes in `watch.KINDS` so `watch.yaml` and `target.yaml` keep one vocabulary (`close_below_chandelier` needs high / low bars).
- `src/edca.py` is the monthly EDCA system: `config/edca.yaml` (the owner's
  `monthly_range` or base / step in their `currency`, funds) → the Dunham-Friesen
  amount per fund → bought only where the review's
  row is HOLD or ADD (it reads `data/review_decisions.json`, which `review` writes;
  EDCA never re-judges a gate). `analysis/edca/ledger.csv` is the record: tracked,
  written only when the plan is `confirmed: true`, and a rerun must keep the owner's
  `actual_usd` / `note`. Never put amounts into `edca.yaml` for the owner.
  Its take-profit / buy-back reserve (owner, 2026-11-15: ALL IN AIS, `on_blocked: buy`)
  decides in `src/edca_rules.py` on the last completed month-end close (close vs SMA200,
  vs the 252-day high), keeps the reserve in the ledger (`kind`, `reserve_usd`), and
  `--replay` shows the owner's levels against DCA (`src/edca_replay.py`): the levels,
  fractions and `reserve_start_usd` are the owner's to type, never filled in for them.
- `review` also prints a **fresh selection** each run (owner, 2026-11-14: "the best ETFs
  every run, not three locked names"): the same gates and `replace_*` rules with no
  target list, every fund of the ranking universe competing, current targets included,
  one per theme, as many as target.yaml has slots (frozen rows excluded).
  **`auto_select: true`** in target.yaml (owner, 2026-11-14: "change it whenever a better
  one turns up") makes review rewrite target.yaml to that pick BEFORE it computes the
  sheet: a still-picked target stays with its own levels; each dropped one gives its
  slot and weight to a new pick (same theme first, `slot_swaps`), with wait_for /
  exit_if computed from the pack (`auto_levels`: pivot above; nearest pivot below −
  `auto_stop_atr` × ATR14). Only the `targets:` block is rewritten (comments kept,
  parsed before the file is replaced); each swap goes to the tracked
  `analysis/target_changes.csv` with `out_row` (the replaced row verbatim) and
  `old_note`, the only way to undo one. Levels are measured from today's close. It
  refuses on a stale / fallback pack, blank holdings above `auto_max_blank_holdings` or
  old prices (`auto_select_blockers`). EDCA re-reads target.yaml after the review it
  runs, so it budgets the swapped-in funds. Hysteresis is the owner's
  `auto_min_edge` (added 2026-11-15, after first asking for immediate switches): a
  target is ranked as if its metric were that much higher, so a rival replaces it only
  by leading by MORE than the edge; a target failing a gate or a `replace_*` rule
  still goes at once, and 0 restores immediate switching. The head start applies only
  under `auto_select` (`fresh_selection(incumbents=, min_edge=)`); the starting 0.04 is
  the 90th percentile of one fund's week-to-week change in the metric. Do not tune it
  to a result.
- `src/business_test.py` (with `src/xbrl.py` and `edgar.holdings_history`) tests the
  business layer point-in-time: each fund's N-PORT holdings from their filing date,
  each holding's reported revenue from its filing deadline, against forward returns.
  It is TRAILING growth, not the consensus the gate reads: quote it as evidence about
  the idea, never as a replay of the gate. First run (2026-11-14): no ranking power
  (rank IC about zero at 1, 3 and 6 months); numbers in `docs/AI_PLAYBOOK.md` §1.
- `src/consensus_test.py` (+ `src/dolthub.py`, the only DoltHub client): the same test on
  analyst consensus (sales growth, EPS revisions), DoltHub weekly snapshots since 2021-05;
  a close cousin of the gate's input, not the gate. Verdict rule locked in the 2026-11-29
  spec; do not tune to it. First run (2026-11-29): no evidence (3-month IC -0.02, t -0.3),
  no better than trailing growth on the same fund-days; EPS breadth +0.07 (t 1.7,
  exploratory). Numbers: `docs/AI_PLAYBOOK.md` §1.
- `src/rating_test.py` (FMP through `src/fmp.py`): the same test on the change in analysts'
  ratings of the holdings (FMP monthly counts since 2019, the pack's `fmp_rec_chg_3m_wt`),
  months that had ended only, newest month the one just ended, comparison 75-120 days
  back (`analyst_trends.symbol_trend(max_days=)`; the pack passes none). Verdict rule
  locked in the 2026-12-03 spec; do not tune to it. First run (2026-12-03): no evidence
  (3-month IC +0.02, t 0.3, 25 periods; 6 and 12 months -0.08 / -0.09, t -1.3).
  Numbers: `docs/AI_PLAYBOOK.md` §1.
- `src/growth_replay.py`: 3–7Y 1x ETF replay across lump+DCA ratios, `deep_dip_cap`
  (caps dip-DCA at target + `deep_dip_cap`), true TWR DD, cost-basis min, sleeve weight
  concentration, behavioral abandonment, THB FX (`DEXTHUS`), matched-span multi-pillar
  cohorts (`--preset multi-pillar`), and broken-pillar / DRAM proxy stress suites
  (`--stress`). Descriptive facts only — never ranks funds or invents target weights.
- `src/pillar_check.py` (`make pillar-check`): 6-month Multi-Pillar health & two-tier
  Kill-Switch diagnostic (`OK` / `YELLOW` / `RED` / `UNKNOWN`) configured under
  `pillar_check:` in `config/run.yaml`. Reads the latest `make brief` pack, weekly
  `analysis/snapshots/` history, completed closes (with on-demand fill for non-watchlist
  pillars like `VGT`/`GLD`), and `DRAM` vs `MEM` weekly tracking error. Emits risk-control
  and thesis-invalidation prompts only — never scores, ranks, or chooses target weights
  (manual: `docs/MULTI_PILLAR_3_7Y_PLAYBOOK.md`).
- `src/beat_qqq_test.py` (with `kfrench.py`, `beat_qqq_data.py`, `beat_qqq_sim.py`,
  `beat_qqq_rules.py`, `beat_qqq_stats.py`): locked three-stage test (`--stage design`,
  `--stage confirm`, `--stage etf`) of 43 pre-registered point-in-time 1x portfolio
  procedures against QQQ (`20:80` lump+monthly DCA, `m=60`/`84` + flexible Yr 5–7 exit)
  on Ken French reverse-holdout (`design` 1985–2026, sealed `confirm` 1932–1984) and
  Part B ETFs (`U1` SPDRs R6 gate, `U2` industry ETFs, descriptive named hypotheses
  `H1`–`H4` under DRAM/cash-flow/closure/THB/abandonment stresses). Spec locked at
  `docs/superpowers/specs/2026-12-05-beat-qqq-procedure-test-design.md` (`SPEC_BLOB_SHA =
  4cd45c6649d8c004a0f83e3ed1e5ac910044b935`); trial log in `analysis/beat_qqq_trials.csv`.
  Reports facts and PASS/FAIL/UNPROVEN verdicts only — **never ranks today's funds or
  produces target weights**, and never tunes parameters to results. Design and ETF refuse a
  dirty `src/beat_qqq*.py` / `src/kfrench.py` / `config/run.yaml` unless `--exploratory`
  (labelled in report and ledger, never written over the published outputs). First run
  (2026-12-06): **43 FAIL, 0 PASS, 0 UNPROVEN** (`SPA consistent p = 1.0000`, `CARRY = 0`;
  no `1932–1984` outcome computed). Under ruling R26 the corrected data gate aborts on that
  run's inputs (a 0.56pp Yahoo-vs-FMP QQQ gap in 2000; an FMP-as-benchmark exploratory rerun
  changed no verdict, so 43 FAIL stands, ruling R30); numbers and the 2026-12-07 erratum (provenance,
  gate, bootstrap size, ETF lookback) in `docs/AI_PLAYBOOK.md` §3b.
- `src/fmp.py` is the one FMP REST client (owner, 2026-12-03): key in an `apikey` header,
  answers cached in `data/.cache/fmp/`, a 402 kept 30 days and never retried, foreign
  listings skipped (never looked up by root: AIR.PA is Airbus, AIR is AAR). It feeds two
  pack outputs: `fmp_ratings.csv` (`fmp_rec_*`, the `analyst_trends` measure from FMP's
  monthly rating history since 2019; live, and `--as-of` reading only months that ended
  before the cutoff) and the TTM fill (`fmp_*` in constituents.csv; `<field>_fill_wt /
  _med / _cov` in fundamentals.csv, FMP only where yfinance has no usable figure, ROE
  only over a positive book, EV/EBITDA never for a lender yfinance left blank; live
  only, not in `make snapshot`). yfinance columns are never overwritten. Statements (`income_statement`, with `filingDate`) are
  in the client for tests, not in the pack. No rule reads any of it.
- `review` checks every close it uses against Nasdaq (`src/price_check.py`) and prints
  an evidence block from the pack (flows, analyst-rating change, earnings weight).
  Both are facts beside the decision sheet: no rule reads them, and a price mismatch
  is a warning, never a correction.
- `config/*.yaml` is pure data the owner edits; `config/holdings.yaml` is the
  owner's real broker positions.
- `data/` is generated output + cache. Git-ignored. Never commit.
- `analysis/snapshots/<date>/` (`make snapshot`, weekly) records analyst estimates
  and ETF assets that no source keeps a history of: irreplaceable, tracked in git,
  never overwritten (a done date refuses without `--force`; do not force it).
- `.ignore` hides the generated pack files (`facts.csv`, `facts.md`, ...) from
  ripgrep-based search; git still tracks them. Read one by its path, or search
  with `rg --no-ignore`. Write-ups and picks.json stay searchable.
- `notebooks/*.ipynb` are committed without outputs (a test checks). `make nb`
  writes the executed copy to `data/notebooks/`; `make nb-clean` strips by hand.

## Workflow skill

`.claude/skills/cio-brief/SKILL.md` is the order of work for a brief (fresh pack →
outcomes / watch / holdings → evidence → news → gate table → base rates → rank →
pre-mortem → REPORT + picks.json). Use it for any "new picks" request.

## Pick ledger and leveraged funds

- A REPORT's picks belong in `picks.json` beside it (schema: `src/outcomes.py`
  docstring). Write it when the REPORT is written; `brief --force` never deletes it.
  `make check-picks` validates every ledger offline — run it after writing one.
  Read `make outcomes` before a new brief — past picks are the only evidence of
  whether the process works. New picks state `p_beat_ref` and
  `p_upside_before_stop` (0-1); outcomes resolves them and prints a Calibration
  block once any is stated.
- Watchlist rows may carry `leverage` (2, -1 ...) and `underlying`; those rows get
  `letf_*` facts (return vs L x underlying, split into path effect and costs, plus
  the yearly variance drag). `underlying` can be a proxy — URAA's index blends URA
  and URNM — say so when quoting.

## Point-in-time / look-ahead

- `analytics.as_of(series_or_df, "YYYY-MM-DD")` truncates to rows on/before that
  date. It is the **single gate** — call it once at the top of a pipeline, never
  sprinkle date filters downstream.
- `collect_watchlist`, `profile`, and `macro.snapshot` all take `as_of=`. When
  set, fund holdings / AUM / sector mix are skipped (yfinance keeps no history).
- Any normalization must be rolling (see `rrg_coordinates`), never fit on the
  whole series — that leaks the future into the past.
- A new signal in `signal_test.SIGNALS` needs its pack definition in
  `tests/test_signal_test.py::_PACK`: the test compares the vectorised value on a
  past day with the pack function run on data truncated to that day, so it guards
  both the definition and look-ahead.
- Every CLI parses `--as-of` with `analytics.iso_date` (zero-padded YYYY-MM-DD).
  Run folders compare as strings; `2026-9-5` would sort after `2026-09-26`.
- `git_dirty: true` in `run_meta.json` means `git_sha` does not fully describe
  the code that produced the pack (uncommitted edits under src/ or config/).

## Conventions

- `snake_case` functions/vars, `PascalCase` classes, `UPPER_CASE` constants.
- Type hints on public functions. `from __future__ import annotations` at top.
- Windows / periods are **parameters with conventional defaults** (RSI 14,
  252 trading days) or read from `config/run.yaml` — never inline literals in logic.
- Functions over ~60 lines get split into named steps (fetch -> compute ->
  assemble) when you next change them, not in a separate big-bang refactor.
  Current ones: `collect_watchlist`, `fund_profile.profile`, `brief.build`,
  `dashboard._tab_portfolio`, `macro.snapshot`.
- Indicator functions take a price `Series`/`DataFrame` with an ascending
  `DatetimeIndex` and return plain numbers or small frames.
- New output column? Add its unit/meaning to `digest.METRIC_LEGEND` (exact name,
  `prefix*` or `*suffix` key) and, if it has an invariant worth guarding, to
  `schemas.ETF_FACTS_SCHEMA`. `tests/test_digest.py` fails on an unexplained column.

## Data sources

- **In code:** yfinance (keyless) and FRED (`src/fred.py`; keyless CSV, or the
  API when `FRED_API_KEY` is set). Real history up to this environment's simulated
  "today" — prices are 2026, not stale.
- **Free keys live in `.env`** (git-ignored; names in `.env.example`), loaded once by
  `config/etf_universe.py` without overriding the shell. `ALPHAVANTAGE_API_KEY` →
  `src/fund_holdings.py` (every holding of a fund; 25 calls a day, one a second,
  cached a month in `data/.cache/holdings/`); `FINNHUB_API_KEY` → `src/catalysts.py`
  (earnings calendar) and `src/analyst_trends.py` (rating changes on a fund's holdings;
  ETF holdings and EPS estimates are NOT on the free tier); `SEC_EDGAR_CONTACT` (a name
  and an e-mail, sent in the User-Agent as SEC asks) → `src/edgar.py`;
  `OPENFIGI_API_KEY` is optional (`src/openfigi.py` works without it, slower). Never print a key, never commit `.env`. `tests/conftest.py` removes the keys
  and empties the holdings cache for every test: a test that needs one sets it.
- **FMP is a paid Starter plan (owner, 2026-12-03)**, key `FMP_API_KEY` in `.env`.
  Claude Code and Gemini CLI use the `fmp` MCP server: `.mcp.json` and
  `.gemini/settings.json` both send the key from `.env`, so it is in no tracked file
  (Codex has no FMP config yet). In code, `src/fmp.py` is the one REST client (pack
  columns it feeds: `docs/DATA_SOURCES.md` "Pack columns from FMP"). US listings only; batch quotes, ETF holdings, 13F, transcripts and
  quarterly estimates return 402. Matrix: `docs/DATA_SOURCES.md`; endpoint
  reference: `docs/FMP_API_DOCUMENT.md` (612 KB, grep it, do not read it whole).
- **Other MCP tools (Massive, Bigdata.com, TradingView) are agent-side only**, not
  callable from the venv. Which calls work and which are plan-gated (do not retry
  those): `docs/AI_PLAYBOOK.md` §4 and `docs/DATA_SOURCES.md`.
- **Fund flows are official but slow.** `src/edgar.py` reads each fund's latest SEC
  N-PORT into `flows.csv` (sales minus redemptions over a quarter, share of net
  assets): one to five months old, so quote `flow_report_date`. Nothing fresher is
  reachable from code (`get_shares_full()` returns `None`; etf.com / etfdb.com return
  403 and surface only through search snippets that blend providers and dates).
  Heavy inflows are a crowding caution, not a confirmation (Brown, Davies &
  Ringgenberg 2021: high-flow ETFs returned less afterwards).

## Gotchas that have already bitten

- yfinance sometimes appends a trailing row with `NaN` Close. Always
  `dropna(subset=["Close"])` before taking `.iloc[-1]`.
- **During US hours yfinance's daily download carries today's live price as a bar.**
  A pack built at 10:10 New York on 2026-11-13 dated 40 minutes of trading as that
  day's close. `analytics.drop_unfinished_bar` removes it; `collect`, `review`,
  `edca`, `watch` and `outcomes` call it on live runs (`run_meta.json` records
  `dropped_unfinished_bar`). Any new command that reads the last close must too.
- **A top-ten look-through flatters cap-weighted funds.** Read 25 names instead of 10
  and SKYY's consensus growth went from 23.8% to 14.1%, SMH's from 45.8% to 32.8%
  (2026-11-12 vs 11-14 packs). Quote `weight_covered` beside every business number,
  and do not compare a fund read to 25 names with one still read to 10.
- **A cut-off Yahoo session returns blank holdings, not an error.** Reading 25 names a
  fund means about a thousand companies a pack; on 2026-11-14 Yahoo answered HTTP 401
  partway and 19% of holdings came back empty (KIE, KRE, KBWB whole). `fundamentals`
  now asks blank holdings again one at a time (after a pause when more than 5% are
  blank), keeps each answer on disk for `holding_info_ttl_hours`
  (`data/.cache/holding_info/`), and `run_meta.json` records
  `holdings_without_data_share`: above about 0.05, rebuild later rather than quote.
- **Lint-fix only the files you changed.** Another session edits this repo at the same
  time (`.agents/`, `.codex/`). On 2026-11-14 a tree-wide `ruff check --fix` removed
  imports from `src/dashboard.py` that the other session had added a minute before the
  code using them. Pass paths to ruff; if `make check` fails on a file you did not
  touch, report it and leave it.
- **Names past the top ten can come from a filing.** With no Alpha Vantage list for a
  fund, `fundamentals` extends yfinance's ten with the fund's latest N-PORT (CUSIP →
  ticker by `src/openfigi.py`): weights one to five months old, positions without a
  CUSIP (foreign listings) left out, a filed row heavier than the top list's
  lightest skipped as a likely repeat, and the filing ignored when it shows fewer
  than half of the top list's names. `brief` reads filings before the fundamentals
  pass for this; a standalone `make fundamentals` uses whatever is cached. A filing
  replaces a missing top list only after that list was asked for twice.
- **yfinance daily bars can lag a full session behind Massive aggregates.** Always
  cross-check the last close before quoting a price.
- yfinance `.info` can return **strings in numeric fields** — this crashed a
  roll-up. `fundamentals._num()` guards it; use it for any new numeric field.
- A weighted multiple can be dominated by one pre-revenue holding. Always compute
  and report the **median** alongside it.
- `yf.Ticker().history()` returns a **tz-aware** index; `yf.download()` returns
  **tz-naive**. Build comparison timestamps with `tz=getattr(ts, "tz", None)`.
- `yf.download(group_by="ticker")` gives a flat frame for one ticker and a
  MultiIndex for many — handle both.
- FMP data ran only to ~2026-08-27 on the old connector; on the Starter key
  (2026-12-03) it runs to the last completed session. Cross-check an FMP close
  before quoting it, as with any single source.
- The OHLCV cache in `data/.cache/` is keyed by the exact ticker set + period.
  A different ticker list re-downloads. `--refresh` (or `use_cache=False`) skips it.
- `rrg_coordinates` is a transparent z-score approximation of the JdK RRG; the
  exact vendor formula is proprietary. Quadrant names are geometric, not advice.
- **FRED in `--as-of` packs: availability is gated, revisions are not.** A FRED
  date is the period a value is *for* (M2SL 2026-08-01 = August, published late
  September). `fred.release_gate` drops observations not yet published, using
  `fred_release_lag_bdays` in run.yaml (conservative: may hold a value back a day,
  M2 up to ~8 business days, never early). Values are still the LATEST revision,
  not the vintage known then — STLFSI4 is re-estimated weekly. A new FRED series
  needs a lag entry (a test enforces it).
- `expense_ratio` is in PERCENT points as yfinance gives it (0.75 = 0.75%/yr).

## Off-limits without explicit instruction

- Rewriting the dependency workflow (venv + `requirements.txt`).
- Committing anything under `data/` or `.venv/`.
- Deleting or reordering `config/watchlist.yaml` entries — that list is the
  user's, propose changes rather than making them.
