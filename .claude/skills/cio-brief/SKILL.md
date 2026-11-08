---
name: cio-brief
description: Run the sub-sector ETF CIO brief for this repo end to end — fresh evidence pack, ledger of past picks, gates, base rates, pre-mortem, REPORT.md and picks.json. Use when the owner asks for a brief, new picks, "which ETFs now", or to re-check the current picks.
---

# CIO brief workflow (portfolio-management)

The analysis instructions live in `prompts/cio-etf-brief.md` and the operating
manual in `docs/AI_PLAYBOOK.md`. This skill is the ORDER of work, so every
session runs the same steps. Read both files before step 3.

Always use `.venv/bin/python` / `make`. Date every number. Label opinions.
Claude is not a licensed adviser: research and rankings are fine; telling the
owner what to do with their own account (sizes, sells) is not — lay out their
options and let them choose.

## Steps

1. **Fresh pack.** `make brief` (background; ~10 min). Never quote an older
   pack as current. If today's folder exists, read it instead.
2. **Look back first.**
   - `make outcomes` → `data/outcomes.md`: which recorded picks hit their stop /
     veto levels, which have a horizon that has elapsed. Say it in two lines.
   - `make watch` → `data/watch.md`: which owner conditions fired.
   - `make holdings` (and `MIX="..."` for the owner's plan) for risk facts.
   - `make review` → `data/review.md`: the owner's target rules applied to their holdings (gate, drift, rule-implied actions).
   - Check memory for the owner's current plan before suggesting anything.
3. **Evidence, in this order:** `macro.md` → `fundamentals.csv` (lookthru growth,
   consensus, revision breadth, profitable share, fwd/trail) → `facts.csv`
   (trend, `ret_12_1`, `fip_id_12_1`, OBV/CMF, RRG) → `correlation_1y.csv` →
   `run_meta.json`. Cross-check key closes with Massive `/v2/aggs` when available.
4. **News and catalysts** (WebSearch): the week's market story, dated catalysts
   for each candidate, fund flows if any surface. Cite; mark single-source items.
5. **Gate table.** Who passes (demand growing AND not vetoed: above SMA200, no
   fresh death cross), who fails and the exact observable that would make it pass.
   Count independent bets with the correlation file: ρ ≥ 0.9 marks the "same bet"
   (near-duplicates); theme clusters use `cluster_rho` (0.80, `config/target.yaml`)
   — see step 7.
6. **Outside view.** For each pick's situation, `make base-rates WHEN="..."`;
   quote median / quartiles / share_positive vs the baseline and
   `n_event_months`; say when one period dominates.
7. **Rank three** (opinion), with entry zone, stop (pivot − 2×ATR), upside range
   and named, dated catalysts. Vehicle choice vs siblings, correlation with the
   owner's holdings, shared macro betas (read the t-stats). Show each pick's cluster
   (ρ ≥ `cluster_rho`) and the ENB of the three picks; flag ENB < 2.
8. **Pre-mortem** per pick: three concrete failure reasons, each mapped to an
   invalidation line or a watch condition; name any blind risk.
9. **Write** `analysis/runs/<date>/REPORT.md` (Thai unless asked otherwise;
   disclaimer on top; limitations; asymmetric pick) and `picks.json`
   (schema: `src/outcomes.py`). Run `make check-picks` (offline) to validate it;
   in Claude Code a hook runs that check whenever picks.json is written.
10. **Offer, don't impose:** new watch conditions for the levels you named
    (owner edits `config/watch.yaml`), a what-if of any mix the owner drafts.
    Commit only when the owner says so; packs go in their own `chore:` commit.

## Do not

- Re-pitch a plan the owner already chose (see memory) — help execute it.
- Quote a figure without its date, or a weighted multiple without its median.
- Treat a base rate or a backtest as a forecast.
