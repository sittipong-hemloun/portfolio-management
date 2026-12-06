---
name: test-idea
description: Test a new Beat-QQQ investment idea end-to-end in the Beat-QQQ Research Lab — pre-register hypothesis & channel, implement pluggable idea under experiments/ideas/, run automatic zero-look-ahead audit + canonical 3-7Y QQQ yardstick (20:80 & 100:0, 36/60/84m, TWR DD, abandonment, THB), log to experiments/ledger.csv, and compare against prior trials. Use whenever the user proposes a new strategy, ETF/stock concept, leverage rule, return stacking idea, or asks "can X beat QQQ?".
---

# Beat-QQQ Research Lab: Test a New Idea

Read `experiments/README.md` and `make idea-board` first so you never re-test a dead end from
the Graveyard without knowing why it failed. Always use `.venv/bin/python` / `make`.

## Strict Scientific Rules (Never Skip)

1. **Pre-register BEFORE running.** State the economic hypothesis, research channel
   (`stocks`, `leverage`, `return_stacking`, `thematic_1x`, `regime_sizing`), exact universe,
   parameters, and invalidation criteria inside `IdeaSpec` before executing `make idea-run`.
2. **Honest `hindsight` flag.** If the tickers were selected because we know in 2026 that they
   won (e.g. picking `NVDA`, `SMH`, `DRAM` by name), you MUST set `hindsight=True` — the
   engine caps its verdict at `HYPOTHESIS` (descriptive only, never `CANDIDATE` or `PASS`).
3. **Never tune parameters to the output.** If you test `K` parameter variants, record
   `trials_count=K` honestly in `IdeaSpec` so cumulative multiple-testing burden `M` in
   `experiments/ledger.csv` stays true.
4. **Sealed `1932–1984` confirmation set stays UNTOUCHED** during exploration. Only an
   explicitly locked spec on a `CANDIDATE` idea may request out-of-sample confirmation.
5. **No account-specific trade orders.** Present the facts, risks, and trade-offs; the owner
   decides whether to adopt anything.

## Steps

1. **Check the board.** Run `make idea-board` to inspect cumulative trials `M` and prior
   results in the same channel.
2. **Scaffold the idea.**
   ```bash
   make idea-new NAME=<short_slug> CHANNEL=<stocks|leverage|return_stacking|thematic_1x|regime_sizing>
   ```
3. **Implement cleanly.** Edit `experiments/ideas/<NNN>_<slug>.py`:
   - Fill `IDEA = IdeaSpec(...)` completely (hypothesis, tickers, optional `signal_tickers`,
     optional `synthetic_legs` for daily-reset leveraged history with `FRED DFF`, `hindsight`,
     `rebalance_mode`, `invalidation`, `trials_count`).
   - Implement `target_weights(panel: LabPanel, t: int) -> Mapping[str, float]` reading ONLY
     rows `<= t` (`panel.sig_px`, `panel.sig_ext`, `panel.sig_dd`, `panel.daily_closes`).
     Unallocated weight (`1 - sum`) automatically earns `FRED DFF` cash rate.
4. **Run the canonical yardstick.**
   ```bash
   make idea-run ID=<NNN>
   ```
   - Automatically verifies zero look-ahead (`LookAheadError` if future-shock changes weights),
     evaluates `36m / 60m / 84m` + Year-7 flexible exit across `20:80` and `100:0` at
     `15 bp/side`, computes `TWR Max DD`, `Cost-Basis Min`, `Behavioral Abandonment`,
     `THB (DEXTHUS)`, `0%` cash bound (if holding cash), approximate `n_eff`, writes
     `data/ideas/<NNN>_<slug>.{md,csv}`, and updates `experiments/ledger.csv`.
5. **Stress & interpret honestly.**
   - If the idea looks promising (`CANDIDATE` or strong `WATCH`), test sensitivity to higher
     cost (`ARGS="--cost-bps 25"`), alternate proxy/drag, or regime splits, and state clearly
     what could break it.
   - Report the verdict (`CANDIDATE` / `WATCH` / `HYPOTHESIS` / `FAIL`), `n_eff`, `E1`/`E2` at
     3Y/5Y/7Y, `TWR Max DD`, `Abandonment`, `THB`, and how it compares on `make idea-board`.
