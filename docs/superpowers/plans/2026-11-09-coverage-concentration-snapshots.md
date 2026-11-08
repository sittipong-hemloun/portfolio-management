# Snapshots, look-through quality, concentration — Implementation Plan

> **For agentic workers:** executed task-by-task with subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

**Goal:** (1) start an irreplaceable weekly history of analyst estimates and ETF assets; (2) make `make review` say how much of each fund its business gate actually sees; (3) measure and cap theme concentration so the rule-implied mix cannot pile into one correlated cluster.

**Architecture:** one new module `src/snapshots.py` (+ `make snapshot`); items 2 and 3 extend `src/review.py` (pure functions + `main`) and `config/target.yaml`. All thresholds live in `review.Rules` / `config/target.yaml`.

**Tech Stack:** Python 3.13 `.venv`, pandas, numpy, yfinance, pytest, ruff, pyright. No new dependency.

**Owner's decisions (2026-11-09, chat):** design "D" — low look-through coverage only WARNS by default; a theme over its cap turns the offending ADD into WAIT by default; both are switchable in `config/target.yaml`. Snapshot weekly before `make watch` in the Saturday task.

## Global Constraints

- `.venv/bin/python` or `make` only; `make check` (ruff, `pyright --level error`, pytest — offline) must pass before a task is done.
- No new dependency. `from __future__ import annotations`; type hints on public functions.
- No threshold literal inside logic — every threshold is a `Rules` field loaded from `config/target.yaml` (defaults below), or a named function-parameter default listed here.
- The code never invents a target weight and never adds a ticker to the mix.
- Never commit anything under `data/` or `.superpowers/`. Never edit `config/watchlist.yaml`. Untracked `.agents/` and `.codex/` belong to someone else — never stage them.
- Existing section headings of `review.md` stay byte-identical (tests pin them).
- Commit trailer: the Co-Authored-By line your own session reminder gives you.

## Review Focus

1. Snapshot run on a date folder that already exists → refuses (no overwrite) unless `--force`.
2. A fund whose `weight_covered` or constituents are missing → quality `unknown`, bound NaN, nothing crashes.
3. A leveraged fund evaluated via its underlying → quality and bound come from the underlying's rows.
4. Two ADDs into the same over-cap cluster → deterministic: target-file order, the first that fits stays ADD.
5. `correlation_1y.csv` missing or lacking a ticker → that ticker is its own cluster (never merged by accident).

---

### Task 1: Weekly estimate snapshots (`make snapshot`)

**Files:** Create `src/snapshots.py`, `tests/test_snapshots.py`; modify `Makefile` (target `snapshot`, `.PHONY`).

**Interfaces (produces):**

```python
SNAPSHOT_DIR = _ROOT / "analysis" / "snapshots"

def snapshot_date(now: datetime | None = None) -> str:
    """Today's New York date (America/New_York) as YYYY-MM-DD."""

def etf_assets(tickers: list[str]) -> pd.DataFrame:
    """Index ticker; columns total_assets, nav_price, fetched_at (UTC ISO). yfinance .info
    `totalAssets` / `navPrice` through fundamentals._num (strings-in-numeric-fields gotcha);
    a failed ticker gets NaN, never raises."""

def write_snapshot(tickers: list[str], *, out_root: Path | None = None, date: str | None = None,
                   force: bool = False) -> Path:
    """Writes <out_root>/<date>/fundamentals.csv (index etf), constituents.csv, etf_assets.csv
    and a runmeta sidecar; returns the folder. FileExistsError if the folder holds
    fundamentals.csv and force is False. Uses fundamentals.fundamentals_table(tickers,
    with_constituents=True) (live, no as_of)."""

def main(argv: list[str] | None = None) -> int:  # --tickers (default universe_tickers()), --force, --out-root
```

- Same file layout as a pack's `fundamentals.csv` / `constituents.csv` so future code can read either.
- `analysis/snapshots/` is tracked (like `analysis/runs/`): `make clean` must not touch it (it doesn't today — keep it that way).

- [ ] Tests (offline; monkeypatch `fundamentals.fundamentals_table` and the `.info` fetch): writes the four files under `tmp_path/<date>/`; a second run raises `FileExistsError`, `--force` overwrites; `etf_assets` turns a string / missing / raising `.info` into NaN; `snapshot_date` with an injected 2026-11-14 01:00 UTC returns `2026-11-13`; `main` returns 0 and 1 (on FileExistsError, message to stderr).
- [ ] Implement; `make check`; commit `feat(snapshots): weekly estimate and ETF-asset snapshots`.

### Task 2: Look-through quality tiers and worst-case bound

**Files:** modify `src/review.py`, `config/target.yaml`, `tests/test_review.py`.

**Rules changes:** remove `min_fund_cov`; add `fund_cov_ok: float = 0.60`, `fund_cov_weak: float = 0.35` (validate 0 ≤ weak ≤ ok ≤ 1), `on_low_coverage: str = "warn"` (`warn | unknown`). Update `config/target.yaml` with comments; keep every other rule untouched.

**Interfaces:**
- `business_gate(ticker, fundamentals, facts, rules, constituents: pd.DataFrame | None = None) -> dict` — replaces key `low_fund_cov` with `lookthru_quality` ∈ `ok | weak | unreliable | unknown` (`fund_cov` ≥ ok → ok; ≥ weak → weak; < weak → unreliable; NaN → unknown) and adds `metric_lo` = `fund_cov × metric + (1 − fund_cov) × min(worst, 0)`, where `worst` = min `est_rev_growth_1y` over the used row's constituents (`constituents["etf"] == used_ticker`); NaN when metric / fund_cov / constituents are missing.
- `on_low_coverage == "unknown"` and quality `unreliable` → business `status = "unknown"` (flip text says coverage). `warn` → status unchanged.
- `gate(...)` gains the same optional `constituents` keyword and passes it through.
- `gate_table`: column `low_fund_cov` → `lookthru_quality`; add `metric_lo`. `CHALLENGER_COLS` likewise.
- `staleness_warnings(..., low_coverage: list[str] | None = None)` keyword — one warning per entry (e.g. `SKYY: look-through sees 34% of the fund (unreliable); worst case +X%`).
- `main`: pass the pack's constituents to every `gate`; collect held ∪ targeted tickers whose quality is `unreliable` into `low_coverage`.
- Section 1 Thai explanation line gains one clause on quality / `metric_lo` (heading unchanged).

- [ ] Tests: tiers at 0.60 / 0.5999 / 0.35 / 0.3499 and NaN; bound with worst −0.2 and fund_cov 0.34 (exact arithmetic); worst positive → floor 0; via-underlying uses the underlying's constituents; `unknown` mode makes an unreliable PASS into `unknown` and the target WAITs with `gate_unknown`; `warn` mode keeps PASS and emits the warning; loader rejects `min_fund_cov` (removed) and `fund_cov_weak > fund_cov_ok`; real `config/target.yaml` still loads (structural test).
- [ ] Implement; `make check`; commit `feat(review): look-through quality tiers and worst-case bound`.

### Task 3: Effective number of bets and theme cap

**Files:** modify `src/review.py`, `config/target.yaml`, `tests/test_review.py`, `.claude/skills/cio-brief/SKILL.md`, `prompts/cio-etf-brief.md`, `docs/AI_PLAYBOOK.md`.

**Rules:** `cluster_rho: float = 0.80` (0–1), `max_cluster_pct: float = 50.0` (0–100), `min_bets: float = 2.0` (≥ 1), `on_cluster_cap: str = "wait"` (`wait | warn`).

**Interfaces:**

```python
def clusters(tickers: list[str], corr: pd.DataFrame | None, rho: float) -> dict[str, int]:
    """Connected components of the graph 'ρ ≥ rho' (pure pandas/python, no scipy). A ticker missing
    from corr, or corr None, is its own cluster. Cluster ids 0..k-1 by first appearance in `tickers`."""

def concentration(weights: Mapping[str, float], cluster_of: Mapping[str, int]) -> dict:
    """weights in percent of the account (CASH key ignored). Returns {"cluster_pct": {id: pct},
    "members": {id: [tickers]}, "max_cluster_pct": float, "enb": float} where
    enb = 1 / Σ (cluster share of the invested part)²; NaN when nothing is invested."""

def apply_cluster_cap(acts: pd.DataFrame, cluster_of: Mapping[str, int], rules: Rules,
                      total_usd: float, prices: Mapping[str, float]) -> pd.DataFrame:
    """on_cluster_cap == 'wait': walk ADD rows in index order; an ADD whose cluster's effective
    total would exceed max_cluster_pct becomes WAIT (effective = current, trade 0, reason
    'cluster_cap' added and made primary); recompute the CASH row. Held positions already over
    the cap are not trimmed (warning only). 'warn' returns acts unchanged."""
```

- `main`: build `cluster_of` over held ∪ targeted ∪ mix tickers from the pack's `correlation_1y.csv`; apply the cap after `actions`; compute `concentration` for the current and rule-implied mixes.
- `review_md` Section 5 starts with a `### การกระจุกตัว` sub-block (above the risk tables): per mix — clusters with members and pct, max cluster pct, ENB. Heading lines unchanged.
- `staleness_warnings(..., concentration_notes: list[str] | None = None)`: a note when the rule-implied mix's ENB < `min_bets` or a cluster stays above `max_cluster_pct` (held, not trimmed), or an ADD was turned into WAIT by the cap.
- Docs: cio-brief SKILL step 7 and `prompts/cio-etf-brief.md` pick table — show each pick's cluster (ρ ≥ cluster_rho) and the ENB of the three picks; flag ENB < 2. AI_PLAYBOOK §3b: one bullet on reading the concentration block.

- [ ] Tests: clusters chain A–B (0.85), B–C (0.82), A–C (0.5) → one cluster; missing ticker isolated; `concentration` enb for {A:50,B:50} in one cluster = 1.0, in two = 2.0, CASH ignored, all-cash NaN; cap: two ADDs 35 + 30 into one cluster with cap 50 → first ADD stays, second WAIT `cluster_cap`, CASH recomputed; `warn` mode unchanged; held 60% over cap → no TRIM, note emitted; Section 5 contains `### การกระจุกตัว` and all six headings unchanged.
- [ ] Implement; `make check`; commit `feat(review): effective bets and theme cap`; docs commit `docs: concentration check in brief and playbook`.
