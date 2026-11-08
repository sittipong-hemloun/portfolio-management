# Port review (`make review`) — design

Date: 2026-11-08 · Status: draft for owner approval · Author: Claude (with the owner)

## 1. Intent and why

The owner holds a small US-ETF account (Dime! broker, `config/holdings.yaml`) and
re-decides it by hand. The moment that triggered this work: they held URAA (2x
uranium, ~88% of the account) and sensed "something else is more interesting" —
an **opportunity-cost** question, not a price-drop question. Today that comparison
only happens inside a full CIO brief (`make brief` + Claude writing a gate table by
hand in REPORT.md, see `analysis/runs/2026-11-08/REPORT.md` §2 and §4). That is
heavy and infrequent.

The owner wants a **light, repeatable check** that answers, for their real
account: what passes, what fails, what could replace it, how far the account is
from their own target, and **what their own rules imply they should change, into
what, and by how much**.

Evidence priority is this repo's: business demand first (`src/fundamentals.py`),
technicals as a veto and a timing tool.

### The "recommendation" boundary (owner asked for recommendations)

The owner asked that the system "say what to change into what". CLAUDE.md still
forbids account-specific instructions from Claude. The design resolves this the
same way `src/edca.py` already does (it prints this month's amount per ticker under
the OWNER's base / step / weights):

- The system **applies the owner's written rules** (`config/target.yaml`) to the
  owner's holdings and prints the result: an action per position (HOLD / ADD /
  TRIM / SELL / WAIT), the rule that fired, from-% → to-%, approx USD and shares.
- Every rule, threshold and target weight is the owner's, in a file they edit.
  The code never invents a target weight and never puts a new ticker into the mix
  on its own. New tickers appear only as a **candidate list** (WATCH) the owner can
  copy into `target.yaml`.
- The output is labelled once at the top as "ผลของกฎในไฟล์ของคุณ ไม่ใช่คำแนะนำ"
  (the result of your rules, not advice). Opinions ([ความเห็น]) stay in REPORT.md /
  chat, not in this code.

## 2. Goals

1. One command, `make review`, writes `data/review.md` (+ `.meta.json` sidecar via
   `src/runmeta.py`) in seconds-to-a-minute, without running `make brief`.
2. Section 1 — **held positions vs the gate**: business gate, trend gate, verdict,
   and the exact observable that would flip a failing verdict.
3. Section 2 — **challengers**: watchlist funds that pass the gate and are neither
   held nor in the target, sorted by one business-growth metric, with "same bet as"
   (ρ ≥ 0.9) and correlation to what the rules would leave you holding.
4. Section 3 — **drift**: full target vs effective target (conditional sleeves not
   yet triggered count as CASH) vs current weight.
5. Section 4 — **rule-implied actions**: per position action + reason + from/to %
   + approx USD + approx shares, only when outside the owner's band (or a SELL /
   first entry). For each SELL caused by a gate failure, list the passing
   challengers in the same `group` as options (not chosen).
6. Section 5 — **risk of current vs rule-implied mix** via existing
   `holdings.compare_mixes` (same returns window), plus any `--mix` the owner adds.
7. Loud staleness warnings on line one when holdings, pack or prices are old.

## 3. Non-goals (v1)

- No order placement, no broker API.
- No Streamlit tab (later; v1 is markdown).
- No composite score or ranking across many metrics — sort by one metric, show the
  rest beside it.
- No automatic choice of which challenger enters the mix.
- No EDCA coupling (new monthly money as a rebalancing source) — future work.
- No tax, FX (THB↔USD) or fee modelling. Dime! supports fractional shares; USD is
  the primary unit, shares are informational.
- No change to what `make brief` writes into a pack.

## 4. Anti-goals (would be a failure even if it "works")

- Silently computing on a stale `holdings.yaml` (it is stale today: as_of
  2026-10-02, still shows URAA 88% / TTXU 6% / AIS 6%; fills after the 11-08 plan
  are not recorded).
- Wording that reads as Claude's advice rather than the owner's rule output.
- A number without its date or its source (pack date vs price date).
- Hard-coded thresholds in logic (CLAUDE.md: parameters live in config).
- Look-ahead: all gate inputs must be causal (see CLAUDE.md "Point-in-time").

## 5. Inputs

| input | source | notes |
|---|---|---|
| positions | `config/holdings.yaml` via `holdings.load_holdings` / `positions_frame` | add optional top-level `cash_usd` (owner data; uninvested USD in the account). Absent = 0, with a warning line. Must not break `account_total_gaps`. |
| owner's rules + targets | **new** `config/target.yaml` | schema in §6 |
| business facts | latest completed pack via `runs.list_runs()[-1]` + `runs.load_run()` → `fundamentals` (by `etf`) | from the pack, because fundamentals move slowly and are slow to fetch |
| fund metadata | same pack's `facts` (`group`, `letf_leverage`, `letf_underlying`, `nearest_fund_1y`) and `correlation_1y.csv` | |
| prices | **fresh** daily closes (yfinance, auto-adjusted, 2y) for held ∪ target ∪ pack tickers | trend gate and current values are computed from these, not from the pack. Reuse the download pattern in `holdings._download_closes`. `dropna(subset=Close)` gotcha applies. |

## 6. `config/target.yaml` (new, owner-edited, pure data)

```yaml
# Your target and your rules. `make review` applies them; it never edits this file.
as_of: "2026-11-08"
note: "path 2 — 30/35/35 model from REPORT 2026-11-01/11-08"

rules:
  band_pp: 5                 # act only when |current - effective target| > band (percentage points)
  min_growth: 0.0            # business gate: est_rev_growth_1y_lookthru must exceed this (0.07 = 7%)
  slow_growth: 0.07          # below this a pass is labelled "slow"
  min_coverage: 0.5          # est_rev_growth_1y_lookthru_cov below this -> business = unknown
  fresh_death_cross_days: 10 # a death cross (50<200) within this many sessions vetoes
  on_gate_fail: cash         # cash | keep — a TARGET ticker that fails the gate: its sleeve becomes cash, or stays
  on_unknown: keep           # keep | cash — gate cannot be evaluated
  max_pack_age_days: 14      # warn when the latest pack is older
  max_holdings_age_days: 7   # warn when holdings.yaml as_of is older than this vs the price date

targets:                     # weights in percent; the remainder to 100 is CASH
- ticker: IBB
  weight: 35
  wait_for: {when: close_below, level: 212.00}   # entry zone top (REPORT 11-08: 206-212)
  exit_if:  {when: close_below, level: 196.04}   # stop
- ticker: SKYY
  weight: 35
  wait_for: {when: close_above, level: 155.76}   # same vocabulary as watch.yaml
  exit_if:  {when: close_below, level: 135.23}
- ticker: SMH
  weight: 30
  wait_for: {when: close_above_sma200}
- ticker: TTXU
  freeze: true               # undecided: show facts, compute no trade
- ticker: AIS
  freeze: true
```

- **State lives in `holdings.yaml`, not in the review.** A ticker is *held* when
  it has shares > 0 there. The review stays stateless; the held / not-held split
  is what makes entry and exit conditions behave:
  - `wait_for` is an **entry** condition. It is checked only when the ticker is
    **not held**. Once bought, it is ignored (so IBB rising above 212 after entry
    does not turn into SELL).
  - `exit_if` is the owner's **stop**. When **held** and met → SELL (`stop_hit`).
    When **not held** and met → no entry (WAIT, `in_stop_zone`), so a price that
    recovers only partway does not re-trigger ADD. After a stop, the owner sells,
    updates `holdings.yaml`, and (per the REPORT practice "cash until a new entry
    condition") edits `wait_for` to the new entry level.
  - `freeze: true` = "leave this one alone": effective target = current weight,
    action `FROZEN`, no trade, gate status still shown. No `weight` needed.
  - Optional per-ticker `on_gate_fail` / `on_unknown` override the global rule.
- `wait_for` / `exit_if` reuse `watch.py` kinds (`close_above`, `close_below`,
  `close_above_sma200`, `close_below_sma200`, `breadth_above`, `breadth_below`) and
  are evaluated with `watch.check()` on the fresh closes (breadth from the pack, as
  `watch._breadth` does), latest close only.
- Validation (raise `ValueError`): weights > 0, sum of non-frozen weights ≤ 100,
  no duplicate tickers, `freeze` together with `weight` is an error, unknown
  condition kind, rule values out of range.
- Defaults above come from REPORT 2026-11-08 §2 (gate), §3 (zones / stops) and §4
  (failed sleeve → cash), and the owner's 11-08 plan (IBB in zone, SKYY / SMH on
  triggers, TTXU / AIS undecided). They are the owner's to change.

## 7. Gate (per ticker, deterministic)

**Business gate** — from the pack's `fundamentals`:

- metric: `est_rev_growth_1y_lookthru`, coverage `est_rev_growth_1y_lookthru_cov`.
- **Leveraged fund fallback:** if the fund's own coverage < `min_coverage` and
  `facts.letf_underlying` is set, use the underlying's row and say so
  (`via URA`). URAA in the 11-08 pack has own coverage 0.0 and underlying URA
  (consensus +9.94%, cov 0.761). TTXU has no `letf_underlying` but its own row
  (cov 1.0, `weight_covered` 0.072) — show it with its coverage.
- pass if metric > `min_growth`; label `slow` if < `slow_growth`; `unknown` if
  coverage < `min_coverage` or the ticker has no fundamentals row.
- Coverage caveat: `est_rev_growth_1y_lookthru_cov` is measured only within the
  fetched top holdings (`weight_covered`), not the whole fund (SKYY 1.0 of 34%,
  TTXU 1.0 of 7%). The gate keeps using it as above. Additionally show
  `fund_cov = weight_covered × est_rev_growth_1y_lookthru_cov` and flag
  `low_fund_cov` when it is below `min_fund_cov` (new rule, default 0.5) —
  **display only, never excludes**. This matches REPORT 11-08, which ranked SKYY
  while stating "coverage only 34%".
- shown beside it (not gating): `est_eps_up90_1y_share` (breadth),
  `rev_growth_lookthru` (trailing), `profitable_share_of_covered`.

**Trend gate** — from fresh closes, using `analytics.sma` and
`analytics.last_ma_cross`:

- fail if last close ≤ SMA200 (`close_vs_sma200` ≤ 0);
- fail if the latest 50/200 cross is `down` and happened within
  `fresh_death_cross_days` sessions;
- `unknown` if fewer than 200 bars. A fund with no cross in its history (NaN
  `last_ma_cross_dir`, e.g. AIS / TTXU today) is not vetoed by the cross rule.

**Verdict:** `pass` (both pass), `fail` (either fails; list which), `unknown`.

**Flip observable** for a fail, computed, e.g. "close > $46.55 (SMA200, +44%)" for
trend; "consensus > 0% (now −3.1%)" for business. For a leveraged fund whose
business gate came from its underlying, the trend flip names the fund itself.

## 8. Actions (Section 4) — exact rules

Let `total = Σ position value at fresh close + cash_usd`. Current weight =
value / total. *Held* = shares > 0 in `holdings.yaml`. Effective target per ticker
in targets ∪ held, first matching rule wins:

| # | situation | effective target | reason |
|---|---|---|---|
| 1 | `freeze: true` | current weight | `frozen` |
| 2 | held, not in `targets` | 0 | `not_in_target` |
| 3 | held, `exit_if` met | 0 | `stop_hit` |
| 4 | held, gate fail | per `on_gate_fail` (`cash` → 0, `keep` → weight) | `gate_fail_<which>` |
| 5 | held, gate unknown | per `on_unknown` | `gate_unknown` |
| 6 | not held, `exit_if` met | 0 | `in_stop_zone` |
| 7 | not held, `wait_for` not met | 0 | `waiting` (+ condition, distance %) |
| 8 | not held, gate fail or unknown | 0 (never enter a failing / unjudgeable fund) | `gate_fail_<which>` / `gate_unknown` |
| 9 | otherwise | target weight | — |

Record **every** reason that applies (e.g. URAA: `not_in_target`,
`gate_fail_trend`); the first one drives the effective target. CASH effective
target = 100 − Σ effective targets.

Action per ticker:

| condition | action |
|---|---|
| reason `frozen` | `FROZEN` (no trade) |
| effective 0 and held | `SELL` (to 0) |
| effective 0 and not held | `WAIT` (show condition + distance) |
| \|current − effective\| ≤ band | `HOLD` |
| effective − current > band | `ADD` (to effective) |
| current − effective > band | `TRIM` (to effective) |

Trade size = (effective − current) × total, rounded to cents; approx shares =
USD / fresh close (fractional). **Every SELL** (any reason) lists replacement
options: passing challengers (§9) in the same `group`, top 3 by the sort metric;
if the group has none, the top 3 overall — labelled "options, not chosen". This is
what answers "what could replace URAA".

Worked example on the 11-08 numbers (illustrative only — holdings are stale):
URAA → `SELL`, reasons `not_in_target`, `gate_fail_trend` (−57% vs SMA200, death
cross 114 days), with options listed; TTXU, AIS → `FROZEN`; IBB → `WAIT` (not
held, last close 213.63 > zone top 212, distance +0.8%); SKYY → `WAIT` (needs close
> $155.76); SMH → `WAIT` (needs close > SMA200); CASH = the rest. This follows the
owner's 11-08 plan by rule.

## 9. Challengers (Section 2)

- Universe: tickers in the latest pack's `facts`, minus held, minus targeted.
- Keep `pass` only (both gates). `unknown` is excluded (no fundamentals = cannot
  judge demand).
- Sort by `est_rev_growth_1y_lookthru` desc; show top `N` (CLI `--top`, default
  10) and the count of all passing.
- Columns: ticker, group, sort metric (+ "via" if from underlying), coverage,
  breadth, trailing growth, `close_vs_sma200`, leverage, `same_bet_as` (other
  passing funds with ρ ≥ 0.9 in `correlation_1y.csv`), `corr_to_rule_mix` (1y daily
  correlation with the non-cash part of the rule-implied mix, fresh closes; NaN
  when that part is empty).

## 10. Output layout (`data/review.md`)

Thai section headings with one-line Thai explanations; English column names
(consistent with `watch.md` / holdings output and machine-readable).

0. Header: price date, pack date, holdings `as_of`, disclaimer line, warnings
   (holdings older than `max_holdings_age_days` vs price date — printed **first and
   bold**; pack older than `max_pack_age_days`; held ticker missing from watchlist,
   via `holdings.missing_from_watchlist`; `cash_usd` absent).
1. ตัวที่ถือ: ผ่าน gate ไหม
2. ตัวท้าชิง
3. Drift: target / effective / current / gap (pp)
4. การปรับตามกฎของคุณ (actions table + options under gate-fail SELLs)
5. Risk: `compare_mixes({current, rule-implied, *--mix})` summary + per-mix tables
6. ข้อจำกัด: one-source prices, pack coverage, LETF proxy, "replay ≠ forecast"

## 11. Code layout

- **new** `src/review.py`: pure functions (no I/O) for gate, effective target,
  actions, challengers; a thin `__main__` that loads inputs, downloads closes,
  writes md + meta. Public functions type-hinted, `from __future__ import annotations`.
- `src/holdings.py`: read optional `cash_usd`; no other behaviour change.
- `Makefile`: `review` target (`make review`, `ARGS="--mix ... --top 15"`), add to `.PHONY`.
- **new** `config/target.yaml` with the owner's current plan (§6 values).
- `tests/test_review.py`: offline, synthetic frames (pattern: `tests/test_watch.py`,
  `tests/test_holdings.py`). Must cover: LETF underlying fallback; NaN cross not
  vetoing; low coverage → unknown; `low_fund_cov` flag does not exclude; every
  row of the §8 effective-target table, including held vs not-held for
  `wait_for` (ignored once held) and `exit_if` (`stop_hit` vs `in_stop_zone`);
  `freeze` → FROZEN with no trade; per-ticker override of `on_gate_fail`; band
  edges (= band is HOLD); cash in total; target sum > 100 and `freeze`+`weight`
  raise; multiple reasons recorded; options listed under a `not_in_target` SELL
  and the overall fallback when the group has no passer; challenger exclusion of
  held / targeted / unknown; staleness warnings.
- Docs: CLAUDE.md layout table + Commands; `docs/AI_PLAYBOOK.md` mention;
  `.claude/skills/cio-brief/SKILL.md` step 2 adds `make review`.
- `requirements.txt`: no new dependency expected.

## 12. Operations

- Weekly: append `make review` after `make watch` in the existing scheduled task
  `portfolio-weekly-watch` (Sat 08:02). Changing a scheduled task is persistent
  config → **ask the owner before editing it.**
- Holdings refresh stays manual: owner sends a Dime! screenshot, Claude edits
  `holdings.yaml` (incl. `cash_usd`). The review's first line nags when stale.

## 13. Decisions made by Claude (owner to check)

1. Recommendation = rule-implied actions from the owner's `target.yaml`, not
   Claude's picks; new tickers only as a candidate list (§1).
2. Business gate metric = consensus next-FY revenue growth, look-through;
   threshold 0%, "slow" below 7%; coverage floor 0.5.
3. Trend from fresh closes; fundamentals from the latest pack.
4. A target ticker that fails the gate → its sleeve becomes cash
   (`on_gate_fail: cash`), mirroring REPORT 11-08 §4; overridable per ticker.
5. Rebalance band ±5 pp.
6. Held but not in target → SELL by rule (today: URAA), with replacement options
   listed under every SELL.
7. Entry (`wait_for`) and stop (`exit_if`) conditions are in scope; the review
   stays stateless and uses `holdings.yaml` as the state (entry checked only when
   not held; stop sells when held and blocks entry when not held).
8. TTXU and AIS start as `freeze: true` (the owner left them undecided on 11-08);
   deleting the line makes them SELL by rule.
9. The coverage floor uses the within-fetched coverage; whole-fund coverage is
   shown and flagged, never used to exclude.
10. Markdown only in v1; Thai headings, English columns.
11. Weekly run appended to the existing Saturday task, after asking.

## 14. Left to the builder

Internal function boundaries, column order, markdown formatting via
`digest.frame_md`, whether to also emit `data/review.json`, exact warning wording,
CLI flag names beyond `--mix` / `--top`.
