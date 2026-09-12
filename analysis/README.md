# analysis/

## `runs/<date>/` — dated evidence packs

One folder per analysis run, created by `make brief`. **Never overwritten and never
edited after the fact.** Each folder is a self-contained snapshot of what the data
said on that date, so any past claim can be traced back to the numbers behind it.

Put your write-up in the same folder as the pack it was built from. That way a
report and its evidence always travel together.

```
runs/2026-08-30/
  facts.csv/.json/.md    price, trend, momentum, volume, risk
  fundamentals.csv       constituent-weighted business metrics
  constituents.csv       holding-level detail behind the roll-up
  macro.csv/.md          yields, curve, DXY, VIX, credit, commodities
  macro_ratios.json      computed spreads
  run_meta.json          when pulled, library versions, git sha, as_of
  README.md              generated: what is here and what is missing
```

### Rules

1. **Do not quote an old run as current.** Check `run_meta.json` before using any
   figure. If it is not today's run, say the date in the text.
2. **Do not edit a pack after the fact.** Rerun instead — that is what dated
   folders are for.
3. A pack built with `--as-of` contains **no** holdings, AUM or fee data. yfinance
   keeps no history for those, so point-in-time runs skip them rather than stamp
   today's values onto a past date.

### Regenerate

```bash
make brief                              # today
make brief ARGS="--as-of 2026-06-30"    # point-in-time
make brief ARGS="--no-fundamentals"     # fast; skips the slow constituent pass
```

See [`../docs/AI_PLAYBOOK.md`](../docs/AI_PLAYBOOK.md) for how to read each file
and what the pack deliberately does not contain.

---

### `runs/2026-08-29/` — first run, kept as a worked example

Contains a finished report (`REPORT.md`), its evidence pack (`EVIDENCE.md`), a
shortlist extract, and the raw multi-agent findings JSON. Useful as a template for
the depth and the honesty about limitations expected in a write-up. **Its figures
are historical** — that run predates `brief.py`, so its layout differs from packs
generated now.
