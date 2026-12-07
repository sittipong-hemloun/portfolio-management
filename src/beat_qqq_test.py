"""CLI, design stage, verdicts, report and trial ledger for `make beat-qqq-test`.

Spec: docs/superpowers/specs/2026-12-05-beat-qqq-procedure-test-design.md (v2 blob 4cd45c6).
Facts and locked-spec verdicts only: never prints a ranking or target weight for today
(`src/prior.py` is the only ranking module).

Stages:
- `design`: 1985-11..2026-09 (KF49/KF10 vs QQQ proxy). Runs the data gate before any
  simulation, evaluates the 43 locked procedures + A00 reference, computes family screens
  (StepM, SPA, PBO, DSR), flexible-exit rows, R3/dividend-tax sensitivities, writes
  `data/beat_qqq_test_design.{md,csv,csv.meta.json}`, `data/beat_qqq_carried.json`, and
  appends a row to `analysis/beat_qqq_trials.csv`.
- `confirm`: sealed 1932-1984 confirmation (spec lock, vintage SHA-256 check, rerun guard,
  zero-carried fast path, C1/C2/R1-R4 gates, input bootstrap, placebo, R5 exploratory,
  `data/beat_qqq_test_confirm.{md,csv,csv.meta.json}`, `data/beat_qqq_confirm.json`).
- `etf`: Part B ETF stage (U1 R6 gate, U2 tracking + descriptive, named hypotheses H1-H4,
  DRAM proxy/swap/drag/closure stresses, contribution shocks, leave-one-sleeve-out, THB
  sensitivity, behavioral abandonment, decade splits, and `data/beat_qqq_etf.json`).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import fnmatch
import json
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))
sys.path.insert(0, str(_ROOT / "src"))

import analytics as ta  # noqa: E402
import beat_qqq_data as bd  # noqa: E402
import beat_qqq_rules as br  # noqa: E402
import beat_qqq_sim as sim  # noqa: E402
import beat_qqq_stats as st  # noqa: E402
import kfrench  # noqa: E402
import runmeta  # noqa: E402
from digest import frame_md  # noqa: E402
from etf_universe import load_run_config  # noqa: E402

SPEC_BLOB_SHA = "4cd45c6649d8c004a0f83e3ed1e5ac910044b935"
SPEC_PATH = (
    _ROOT / "docs" / "superpowers" / "specs" / "2026-12-05-beat-qqq-procedure-test-design.md"
)
TRIALS_PATH = _ROOT / "analysis" / "beat_qqq_trials.csv"
CARRIED_PATH = _ROOT / "data" / "beat_qqq_carried.json"
CONFIRM_PATH = _ROOT / "data" / "beat_qqq_confirm.json"
ETF_JSON_PATH = _ROOT / "data" / "beat_qqq_etf.json"
NAMED_MODES: tuple[str, ...] = ("drift", "band_5pp", "deep_dip")
CONFIRM_A09_MIN_MONTHS = 60  # spec appendix ก & decision #11: A09 uses 60m min window in confirm
R5_DEFAULT_EVAL_START = "1945-01"
R5_STEP_MONTHS = 60
TRIALS_COLUMNS: tuple[str, ...] = (
    "run_utc",
    "stage",
    "configs",
    "spec_sha",
    "git_sha",
    "git_dirty",
    "rerun",
    "notes",
)
# Files whose uncommitted edits change what a stage computes (finding SEAL-1 / LOCK-1): the
# stage code, the Ken French parser, and the locked values in config/run.yaml.
LOCK_GLOBS: tuple[str, ...] = ("src/beat_qqq*.py", "src/kfrench.py", "config/run.yaml")
HAC_FLAG_RATIO = 0.80  # flag HAC SE when more than 20% below bootstrap SE
# Findings D1 / reports F2 (progress ledger, Task 7 and "Note for Task 9"): the size of the
# output bootstrap, measured on null data at T = 490 with the locked block grid.
TURNOVER_NOTE = (
    "*(`turn/yr(84m)` and the CSV's `turnover_mean_60` cover all **84** months of the window "
    "on the m = 60 rows too: the simulator keeps no monthly sales, so turnover does not "
    "follow m (finding D6).)*"
)
BOOT_SIZE_CAVEAT = (
    "- **Bootstrap p-values are liberal (read before quoting any p):** they come from a "
    "**basic, recentred** stationary bootstrap of mean(C) (dividing by the same bootstrap SD "
    "gives the same ordering), not a pivotal studentized bootstrap. Measured null size at "
    "nominal 5% (T ≈ 490): **~6.5–9% per single block length** (pw / 12 / 24 / 60m: "
    "6.5 / 7 / 7 / 9%) and **~5.5% under the every-block (worst p) rule** used for "
    "decisions. A single-block p near 0.05 is weaker evidence than it reads."
)
TOP_SENS_FALLBACK = 3  # populate R3/sensitivities for top-3 by min_t when none carried
_FMP_QQQ_ENDPOINT = "historical-price-eod/dividend-adjusted"
_FMP_CHUNK_YEARS = 12  # ~3,000 trading days per call, safely below FMP's 5,000-row cap


@dataclass(frozen=True, eq=False)
class _HoldCol(br.RuleBase):
    """Hold 100% of one named bed column (used for the market `M` flex-exit path)."""

    name: str = "M_HOLD"
    col_name: str = "M"

    def target(self, t: int, bed: bd.Bed) -> np.ndarray:
        w = np.zeros(len(bed.panel.assets))
        w[bed.col[self.col_name]] = 1.0
        return w


# ---- helpers: JSON, block labels, prior trials, trial ledger ---------------------------


def _blk_label(entry: float | str) -> str:
    return "pw" if isinstance(entry, str) else f"{int(entry)}m"


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats into strict JSON values."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _complete_rows(C: np.ndarray) -> np.ndarray:
    x = np.asarray(C, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    return x[~np.isnan(x).any(axis=1)]


def _git_dirty() -> bool | None:
    """The sidecar's own `git_dirty` (runmeta: uncommitted code under src/ or config/), so a
    report header and its `.meta.json` always agree."""
    return runmeta._git_dirty()


def _dirty_txt(val: Any) -> str:
    return "unknown" if val is None else str(bool(val)).lower()


def _git_sha(repo: Path = _ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            cwd=repo,
        )
        return out.stdout.strip() or "unknown" if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _count_ledger_trials(
    trials_path: Path | None, *, stage: str | None = None, spec_sha: str | None = None
) -> tuple[int, dict[str, int]]:
    """Distinct configs in the ledger (finding D2): per (stage, spec_sha) the largest
    `configs` of its rows, since a re-run tests the same configs again; rows of the current
    (`stage`, `spec_sha`) are left out because K already counts them. Returns the total and
    the per-stage parts."""
    if trials_path is None or not trials_path.exists():
        return 0, {}
    best: dict[tuple[str, str], int] = {}
    try:
        with trials_path.open(newline="") as f:
            for row in csv.DictReader(f):
                val = row.get("configs", "").strip()
                if not val.isdigit():
                    continue
                key = (row.get("stage", "").strip(), row.get("spec_sha", "").strip())
                if stage is not None and key == (stage, spec_sha or ""):
                    continue
                best[key] = max(best.get(key, 0), int(val))
    except OSError:
        return 0, {}
    parts: dict[str, int] = {}
    for (stg, _), n in sorted(best.items()):
        parts[stg] = parts.get(stg, 0) + n
    return sum(best.values()), parts


def _count_git_test_commits(repo: Path) -> int:
    try:
        out = subprocess.run(
            [
                "git",
                "log",
                "--oneline",
                "--",
                "src/*_test.py",
                "src/*_replay.py",
                "docs/RESEARCH_*.md",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=repo,
        )
        if out.returncode != 0:
            return 0
        lines = [ln for ln in out.stdout.splitlines() if ln.strip() and "beat_qqq" not in ln]
        return len(lines)
    except Exception:
        return 0


def count_prior_trials(
    repo_root: Path = _ROOT,
    trials_path: Path | None = TRIALS_PATH,
    *,
    stage: str = "design",
    spec_sha: str = SPEC_BLOB_SHA,
) -> tuple[int, str]:
    """Count earlier portfolio/signal trials in this repo for DSR's M (spec section 7).

    Returns (count, method_description). Counts fixed arms from earlier repo test scripts
    plus the ledger's distinct configs per stage and spec (`_count_ledger_trials`: re-runs
    are not counted again, and this `stage`'s own rows for `spec_sha` are K's, not prior
    trials); falls back cleanly to 0 on an empty directory.
    """
    parts: list[str] = []
    total = 0
    src_dir = Path(repo_root) / "src"
    if (src_dir / "growth_replay.py").exists():
        import growth_replay as gr

        n_gr = len(gr.LONG_HISTORY_PORTFOLIOS) * len(gr.MODES) + 3
        total += n_gr
        parts.append(
            f"growth_replay={n_gr} ({len(gr.LONG_HISTORY_PORTFOLIOS)}x{len(gr.MODES)}+3 rot)"
        )
    if (src_dir / "leverage_rules.py").exists():
        import leverage_rules as lr

        lev_cfg = load_run_config().get("leverage_test", {})
        n_sizes = len(lev_cfg.get("sizes", [0.25, 0.5, 1.0]))
        n_lev = len(lr.RULES) * n_sizes
        total += n_lev
        parts.append(f"leverage_test={n_lev} ({len(lr.RULES)}x{n_sizes})")
    if (src_dir / "signal_test.py").exists():
        import signal_test as sigt

        n_sig = len(sigt.SIGNALS) + 1
        total += n_sig
        parts.append(f"signal_test={n_sig} ({len(sigt.SIGNALS)}+prior)")
    other = [
        name
        for name in (
            "business_test.py",
            "consensus_test.py",
            "rating_test.py",
            "rule_replay.py",
            "edca_replay.py",
        )
        if (src_dir / name).exists()
    ]
    if other:
        total += len(other)
        parts.append(f"other_tests={len(other)} ({','.join(p.removesuffix('.py') for p in other)})")
    ledger_n, ledger_parts = _count_ledger_trials(trials_path, stage=stage, spec_sha=spec_sha)
    if ledger_n:
        total += ledger_n
        detail = ", ".join(f"{k} {v}" for k, v in ledger_parts.items())
        parts.append(
            f"prior_ledger={ledger_n} (distinct configs per stage and spec: {detail}; "
            f"{stage} rows of this spec are counted in K)"
        )
    n_commits = _count_git_test_commits(Path(repo_root))
    n_docs = len(list((Path(repo_root) / "docs").glob("RESEARCH_*.md")))
    method = (
        "; ".join(parts) if parts else "no prior repo test modules found"
    ) + f" [audit context: {n_docs} RESEARCH docs, {n_commits} non-beat_qqq test/replay commits]"
    return total, method


def append_trial(
    path: Path,
    *,
    stage: str,
    configs: int,
    spec_sha: str,
    git_sha: str,
    rerun: bool,
    git_dirty: bool | None = None,
    notes: str = "",
) -> None:
    """Append one run record to the tracked trial ledger CSV (creates header if missing).

    `git_dirty` is the run's sidecar flag (True: `git_sha` does not describe the code that
    ran; None: unknown). Refuses a ledger whose header is not `TRIALS_COLUMNS` rather than
    append a misaligned row (migrate the file first)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not p.exists()) or p.stat().st_size == 0
    if not write_header:
        with p.open(newline="") as f:
            header = next(csv.reader(f), [])
        if tuple(header) != TRIALS_COLUMNS:
            raise RuntimeError(
                f"trial ledger {p} has header {header}, expected {list(TRIALS_COLUMNS)}: "
                "migrate it before appending"
            )
    row = [
        datetime.now(UTC).isoformat(timespec="seconds"),
        str(stage),
        str(int(configs)),
        str(spec_sha),
        str(git_sha),
        "" if git_dirty is None else _dirty_txt(git_dirty),
        "true" if rerun else "false",
        str(notes),
    ]
    with p.open("a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(TRIALS_COLUMNS)
        w.writerow(row)


# ---- verdict logic (spec section 8) ----------------------------------------------------


def _wrong_sign_reasons(row: pd.Series) -> list[str]:
    bad: list[str] = []
    for col in ("E1_60", "E2_60", "E1_84", "E2_84"):
        v = float(row[col])
        if not math.isfinite(v):
            bad.append(f"{col} non-finite")
        elif v <= 0.0:
            bad.append(f"{col}<=0")
    return bad


def _family_block_reason(family: Mapping[str, Any], cfg: dict) -> str | None:
    pbo = float(family.get("pbo", np.nan))
    spa_p = float(family.get("spa_consistent", np.nan))
    pbo_max = float(cfg["pbo"]["max"])
    spa_max = float(cfg["spa_max_p"])
    reasons: list[str] = []
    if not math.isfinite(pbo) or pbo >= pbo_max:
        reasons.append(f"PBO={pbo:.3f}>={pbo_max:.2f}")
    if not math.isfinite(spa_p) or spa_p > spa_max:
        reasons.append(f"SPA_p={spa_p:.3f}>{spa_max:.2f}")
    return "; ".join(reasons) if reasons else None


def _assign_carry_ranks(
    right_signed: list[int],
    keys: list[str],
    min_t: np.ndarray,
    block_reason: str | None,
    carry_max: int,
    verdicts: list[str],
    reasons: list[str],
    carried_mask: np.ndarray,
) -> list[str]:
    """Assign CARRY vs UNPROVEN among right-signed rows; return carried keys in rank order."""
    if block_reason is not None:
        for i in right_signed:
            verdicts[i] = "UNPROVEN"
            reasons[i] = f"not carried (blocked by {block_reason})"
        return []
    ranked = [i for i in right_signed if math.isfinite(float(min_t[i]))]
    ranked.sort(key=lambda i: (-float(min_t[i]), keys[i]))
    carry_n = min(carry_max, len(ranked))
    carried_keys: list[str] = []
    for rank, i in enumerate(ranked, start=1):
        if rank <= carry_n:
            verdicts[i] = "CARRY"
            carried_mask[i] = True
            carried_keys.append(keys[i])
            reasons[i] = f"carried to confirm (rank {rank}/{len(ranked)} by min_t)"
        else:
            verdicts[i] = "UNPROVEN"
            reasons[i] = f"not carried (rank {rank}/{len(ranked)} by min_t)"
    for i in right_signed:
        if not verdicts[i]:
            verdicts[i] = "UNPROVEN"
            reasons[i] = "not carried (non-finite min_t)"
    return carried_keys


def design_verdicts(
    rows: pd.DataFrame, family: Mapping[str, Any], cfg: dict
) -> tuple[pd.DataFrame, list[str]]:
    """Apply locked spec section 8 design-stage verdicts and select <= carry_max configs.

    - A00 (if present): REF (reference, no verdict, never carried)
    - FAIL if E1 <= 0 or E2 <= 0 (or non-finite) at m = 60 or m = 84
    - Carry up to `carry_max` (2) right-signed configs with highest min(t_C60, t_C84)
    - Carry NONE if PBO >= pbo.max (0.50) or SPA consistent p > spa_max_p (0.20)
    - All other right-signed configs: UNPROVEN ("not carried")
    """
    out = rows.copy()
    keys = [str(k) for k in (out["config"] if "config" in out.columns else out.index)]
    t60 = pd.to_numeric(out["t_C60"], errors="coerce").to_numpy(dtype=float)
    t84 = pd.to_numeric(out["t_C84"], errors="coerce").to_numpy(dtype=float)
    min_t = np.where(np.isfinite(t60) & np.isfinite(t84), np.minimum(t60, t84), np.nan)
    out["min_t"] = min_t

    verdicts = [""] * len(out)
    reasons = [""] * len(out)
    carried_mask = np.zeros(len(out), dtype=bool)
    right_signed: list[int] = []
    for i, key in enumerate(keys):
        if key == br.NULL_RULE.name:
            verdicts[i], reasons[i] = "REF", "reference (no verdict)"
            continue
        bad = _wrong_sign_reasons(out.iloc[i])
        if bad:
            verdicts[i], reasons[i] = "FAIL", "wrong sign: " + ", ".join(bad)
        else:
            right_signed.append(i)

    carried_keys = _assign_carry_ranks(
        right_signed,
        keys,
        min_t,
        _family_block_reason(family, cfg),
        int(cfg["carry_max"]),
        verdicts,
        reasons,
        carried_mask,
    )
    out["carried"] = carried_mask
    out["verdict"] = verdicts
    out["reason"] = reasons
    return out, carried_keys


# ---- simulation helpers: extra m=60 starts, HAC cross-check, flex exit -----------------


def _design_starts_info(bed: bd.Bed, cfg: dict) -> tuple[np.ndarray, int]:
    """All 60m-complete design starts and count of design starts excluded for lacking 84m."""
    fills = bed.panel.fills
    if fills is None:
        raise ValueError("bed panel has no fill dates")
    m0 = min(int(h) for h in cfg["horizons"])
    m1 = max(int(h) for h in cfg["horizons"])
    label = fills.to_period("M")
    first = pd.Period(str(cfg["design"]["first_start"]), "M")
    s = np.arange(len(fills))
    in_stage = np.asarray(fills.notna()) & np.asarray(label >= first) & (s <= bed.last_outcome)
    starts_60 = np.flatnonzero(in_stage & (s + m0 - 1 <= bed.last_outcome))
    n_excluded_84 = int((in_stage & (s + m1 - 1 > bed.last_outcome)).sum())
    return starts_60, n_excluded_84


def _simulate_horizon(
    rule: sim.Rule,
    bed: bd.Bed,
    starts: np.ndarray,
    hz: int,
    cfg: dict,
    *,
    cost_mult: float = 1.0,
) -> np.ndarray:
    """Simulate `rule` for `hz` months on `starts`, returning terminal wealth at age `hz`."""
    s = np.asarray(starts, dtype=int)
    if not len(s):
        return np.array([], dtype=float)
    c_row = sim.cash_schedule(cfg)[:hz]
    cash = np.broadcast_to(c_row, (len(s), hz)).copy()
    ret = bed.panel.month_ret
    k = np.asarray(bed.costs, dtype=float) * float(cost_mult)
    sim._check_rows(bed, ret, k, int(s.min()), int(s.max()) + hz - 1)
    if rule.path_dependent:
        decide = sim._full_decide(rule, bed)
    else:
        decide = sim._Unit(rule, bed, int(s.min()), k, ret).decide
    wealth, _, _ = sim._run_books(bed, s, cash, k, ret, decide, rule.name)
    return wealth[:, hz]


def _cohort_d_boot_se(w_k: np.ndarray, w_b: np.ndarray, block: int, B: int, seed: int) -> float:
    """Circular cohort-block bootstrap SE of mean(ln W_k - ln W_B) for HAC cross-check."""
    d = np.log(w_k) - np.log(w_b)
    if np.ptp(d) <= st.ZERO_VAR_TOL:
        return 0.0
    n = len(d)
    rng = np.random.default_rng(int(seed))
    heads = rng.integers(0, n, size=(int(B), math.ceil(n / int(block))))
    idx = ((heads[:, :, None] + np.arange(int(block))) % n).reshape(int(B), -1)[:, :n]
    return float(d[idx].mean(axis=1).std(ddof=1))


def _hac_crosscheck(
    w_k: np.ndarray, w_b: np.ndarray, *, m: int, block: int, B: int, seed: int
) -> dict[str, float | bool]:
    """Newey-West & Hansen-Hodrick SE on cohort log wealth diffs vs cohort-block boot SE."""
    d = np.log(w_k) - np.log(w_b)
    boot_se = _cohort_d_boot_se(w_k, w_b, block, B, seed)
    if np.ptp(d) <= st.ZERO_VAR_TOL:
        return {"boot_d_se": 0.0, "hac_nw": 0.0, "hac_hh": 0.0, "hac_flag": False}
    nw = st.hac_se(d, lag=m - 1, kind="nw")
    hh = st.hac_se(d, lag=m - 1, kind="hh")
    below_nw = boot_se > 0.0 and math.isfinite(nw) and nw < HAC_FLAG_RATIO * boot_se
    below_hh = boot_se > 0.0 and math.isfinite(hh) and hh < HAC_FLAG_RATIO * boot_se
    return {
        "boot_d_se": boot_se,
        "hac_nw": nw,
        "hac_hh": hh,
        "hac_flag": bool(below_nw or below_hh),
    }


def _is_exit_dependent(e1_s: float, e2_s: float, e1_b: float, e2_b: float) -> bool:
    """True when flexible exit is positive under strategy trigger tau_s but negative at tau_B."""
    return bool((e1_s > 0.0 and e1_b < 0.0) or (e2_s > 0.0 and e2_b < 0.0))


def _eval_flex(
    key: str, res_k: sim.SimResult, res_b: sim.SimResult, res_m: sim.SimResult, cfg: dict
) -> dict[str, Any]:
    row: dict[str, Any] = {"config": key}
    m0 = min(int(h) for h in cfg["horizons"])
    for tag, trig in (("tau_s", res_k.wealth), ("tau_B", res_b.wealth), ("tau_mkt", res_m.wealth)):
        wk, wb, tau = sim.flex_exit(res_k.wealth, res_b.wealth, trig, cfg)
        ep = st.endpoints(wk, wb)
        row[f"{tag}_E1"] = ep["E1"]
        row[f"{tag}_E2"] = ep["E2"]
        row[f"{tag}_mean_tau"] = float(np.nanmean(tau))
        row[f"{tag}_ext_share"] = float(np.nanmean(tau > m0))
    row["exit_dependent"] = _is_exit_dependent(
        row["tau_s_E1"], row["tau_s_E2"], row["tau_B_E1"], row["tau_B_E2"]
    )
    return row


# ---- per-config evaluation and family inference ----------------------------------------


def _eval_single_config(
    key: str,
    rule: sim.Rule,
    bed: bd.Bed,
    res_b: sim.SimResult,
    res_m: sim.SimResult,
    cfg: dict,
    boot_cfg: dict,
    *,
    extra_starts_60: np.ndarray,
    wb_extra_60: np.ndarray,
    seeds: Sequence[int],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Simulate one config and collect endpoints, C series, CI, HAC, scorecard, flex, supp60."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    res_k = res_b if key == br.NULL_RULE.name else sim.simulate(rule, bed)
    T = len(bed.panel.month_ends)
    c60 = st.calendar_series(res_k, res_b, m0, T)
    c84 = st.calendar_series(res_k, res_b, m1, T)

    row: dict[str, Any] = {"config": key, "universe": rule.universe}
    cblock, cB = int(boot_cfg["cohort_block"]), int(boot_cfg["cohort_B"])
    for m, ci_seed, hac_seed in ((m0, seeds[0], seeds[2]), (m1, seeds[1], seeds[3])):
        wk, wb = res_k.wealth[:, m], res_b.wealth[:, m]
        row.update({f"{k}_{m}": v for k, v in st.endpoints(wk, wb).items()})
        ci = st.cohort_block_ci(wk, wb, block=cblock, B=cB, seed=ci_seed)
        row.update({f"{k}_{m}": v for k, v in ci.items() if k != "p_beat"})
        row.update(
            {
                f"{k}_{m}": v
                for k, v in _hac_crosscheck(wk, wb, m=m, block=cblock, B=cB, seed=hac_seed).items()
            }
        )
        row.update({f"{k}_{m}": v for k, v in st.scorecard(res_k, res_b, m=m).items()})

    if len(extra_starts_60):
        wk_ex = (
            wb_extra_60
            if key == br.NULL_RULE.name
            else _simulate_horizon(rule, bed, extra_starts_60, m0, cfg)
        )
        order = np.argsort(np.concatenate([bed.starts, extra_starts_60]))
        wk_all = np.concatenate([res_k.wealth[:, m0], wk_ex])[order]
        wb_all = np.concatenate([res_b.wealth[:, m0], wb_extra_60])[order]
    else:
        wk_all, wb_all = res_k.wealth[:, m0], res_b.wealth[:, m0]
    ep_all = st.endpoints(wk_all, wb_all)
    supp = {
        "config": key,
        "E1_60_all": ep_all["E1"],
        "E2_60_all": ep_all["E2"],
        "median_w_60_all": ep_all["median_w"],
        "n_60_all": int(ep_all["n"]),
    }
    row.update({k: v for k, v in supp.items() if k != "config"})
    return row, c60, c84, _eval_flex(key, res_k, res_b, res_m, cfg), supp


def _simulate_all_configs(
    all_rules: Sequence[tuple[str, sim.Rule]],
    bed: bd.Bed,
    cfg: dict,
    boot_cfg: dict,
    extra_60: np.ndarray,
    seq: np.random.SeedSequence,
) -> tuple[
    list[dict[str, Any]], np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]
]:
    """Run A00 and all candidate rules, returning rows, C60/C84 matrices, flex and supp60."""
    m0 = min(int(h) for h in cfg["horizons"])
    res_b = sim.simulate(br.NULL_RULE, bed)
    res_m = sim.simulate(_HoldCol(), bed)
    wb_extra_60 = _simulate_horizon(br.NULL_RULE, bed, extra_60, m0, cfg)

    rows: list[dict[str, Any]] = []
    c60_cols: list[np.ndarray] = []
    c84_cols: list[np.ndarray] = []
    flex_rows: list[dict[str, Any]] = []
    supp_rows: list[dict[str, Any]] = []
    for (key, rule), sub in zip(all_rules, seq.spawn(len(all_rules)), strict=True):
        seeds = [int(x) for x in sub.generate_state(4)]
        row, c60, c84, flex_r, supp_r = _eval_single_config(
            key,
            rule,
            bed,
            res_b,
            res_m,
            cfg,
            boot_cfg,
            extra_starts_60=extra_60,
            wb_extra_60=wb_extra_60,
            seeds=seeds,
        )
        rows.append(row)
        c60_cols.append(c60)
        c84_cols.append(c84)
        flex_rows.append(flex_r)
        supp_rows.append(supp_r)
    return rows, np.column_stack(c60_cols), np.column_stack(c84_cols), flex_rows, supp_rows


def _attach_output_boot(
    rows: list[dict[str, Any]],
    c_mat: np.ndarray,
    h: int,
    blocks: Sequence[float | str],
    B: int,
    seed: int,
) -> None:
    """Run output_bootstrap on T x N matrix and attach per-block & worst stats to each row."""
    boot = st.output_bootstrap(c_mat, blocks, B, seed)
    labels = [_blk_label(b) for b in blocks]
    for j, row in enumerate(rows):
        mean_j = float(boot.mean[j])
        se_worst = float(boot.se[j].max())
        row[f"C{h}_mean"] = mean_j
        row[f"C{h}_rows"] = boot.rows
        row[f"p_C{h}_worst"] = float(boot.p[j].max())
        row[f"se_C{h}_worst"] = se_worst
        row[f"t_C{h}"] = mean_j / se_worst if se_worst > 0.0 else 0.0
        for g, lbl in enumerate(labels):
            row[f"p_C{h}_{lbl}"] = float(boot.p[j, g])
            row[f"se_C{h}_{lbl}"] = float(boot.se[j, g])
            row[f"t_C{h}_{lbl}"] = float(boot.t[j, g])
            if lbl == "pw":
                row[f"pw_block_C{h}"] = float(boot.block[j, g])


def _run_stepm(
    keys: list[str],
    C60: np.ndarray,
    C84: np.ndarray,
    alpha: float,
    blocks: Sequence[float | str],
    B: int,
    seq: np.random.SeedSequence,
) -> dict[str, Any]:
    """Romano-Wolf StepM on stacked 2 x K matrix [C60 | C84] across every grid block."""
    k = len(keys)
    stacked = np.hstack([C60, C84])
    pw_blk = st.common_pw_block(stacked)
    by_block: dict[str, dict[str, Any]] = {}
    rej60_all = np.ones(k, dtype=bool)
    rej84_all = np.ones(k, dtype=bool)
    for b, sub in zip(blocks, seq.spawn(len(blocks)), strict=True):
        lbl = _blk_label(b)
        blk = pw_blk if isinstance(b, str) else float(b)
        rej = st.stepm(stacked, alpha=alpha, B=B, block=blk, seed=int(sub.generate_state(1)[0]))
        r60, r84 = rej[:k], rej[k:]
        rej60_all &= r60
        rej84_all &= r84
        by_block[lbl] = {
            "block": blk,
            "rejected_60": [keys[i] for i in range(k) if r60[i]],
            "rejected_84": [keys[i] for i in range(k) if r84[i]],
            "rejected_both": [keys[i] for i in range(k) if r60[i] and r84[i]],
        }
    return {
        "alpha": alpha,
        "pw_block": pw_blk,
        "by_block": by_block,
        "rejected_both_all_blocks": [keys[i] for i in range(k) if rej60_all[i] and rej84_all[i]],
    }


def _run_spa_grid(
    C: np.ndarray, blocks: Sequence[float | str], B: int, seq: np.random.SeedSequence
) -> dict[str, Any]:
    pw_blk = st.common_pw_block(C)
    by_block: dict[str, dict[str, float]] = {}
    for b, sub in zip(blocks, seq.spawn(len(blocks)), strict=True):
        lbl = _blk_label(b)
        blk = pw_blk if isinstance(b, str) else float(b)
        res = st.spa(C, B=B, block=blk, seed=int(sub.generate_state(1)[0]))
        by_block[lbl] = {"block": blk, **res}
    worst = {
        v: max(float(d[v]) for d in by_block.values()) for v in ("lower", "consistent", "upper")
    }
    return {"pw_block": pw_blk, "by_block": by_block, "worst": worst}


def _run_pbo(C60: np.ndarray, cfg: dict) -> dict[str, Any]:
    pbo_cfg = cfg["pbo"]
    s_main, s_sens, emb = int(pbo_cfg["S"]), int(pbo_cfg["S_sens"]), int(pbo_cfg["embargo"])
    pbo_main = st.pbo_cscv(C60, S=s_main, embargo=emb)
    pbo_sens: float | None = None
    sens_note = ""
    try:
        pbo_sens = st.pbo_cscv(C60, S=s_sens, embargo=emb)
    except ValueError as e:
        sens_note = str(e)
    return {
        "pbo": pbo_main,
        "pbo_s16": pbo_sens,
        "S": s_main,
        "S_sens": s_sens,
        "embargo": emb,
        "pbo_strong": bool(pbo_main <= 0.25),
        "s16_note": sens_note,
    }


def _run_dsr(
    keys: list[str], C60: np.ndarray, cfg: dict, prior_trials: int, prior_method: str
) -> dict[str, Any]:
    """Monthly IR & Deflated Sharpe Ratio on C(60) for every candidate config (spec §7)."""
    x = _complete_rows(C60)
    T, k = x.shape
    irs, skews, kurts = np.zeros(k), np.zeros(k), np.full(k, 3.0)
    live = np.zeros(k, dtype=bool)
    for j in range(k):
        c = x[:, j]
        sd = float(c.std(ddof=1))
        if np.ptp(c) > st.ZERO_VAR_TOL and sd > 0.0:
            live[j] = True
            e = c - float(c.mean())
            m2 = float(np.mean(e * e))
            irs[j] = float(c.mean()) / sd
            skews[j] = float(np.mean(e**3) / (m2**1.5))
            kurts[j] = float(np.mean(e**4) / (m2**2))

    ir_var = float(np.var(irs, ddof=1)) if k >= 2 else 0.0
    if int(live.sum()) >= 2:
        corr = np.corrcoef(x[:, live].T)
        tri = corr[np.triu_indices(int(live.sum()), k=1)]
        rho_bar = float(np.clip(np.nanmean(tri), 0.0, 1.0))
    else:
        rho_bar = 0.0

    m_floor = int(cfg["dsr"]["m_floor"])
    M = max(m_floor, k + int(prior_trials))  # the spec's floor applies to M (finding D7)
    sr0 = st.expected_max_sharpe(ir_var, M, rho_bar)
    n_hat = rho_bar + (1.0 - rho_bar) * M  # effective trials inside expected_max_sharpe
    per_cfg: dict[str, dict[str, float | bool]] = {}
    for j, key in enumerate(keys):
        dsr = (
            st.deflated_sharpe(
                float(irs[j]), T, float(skews[j]), float(kurts[j]), ir_var, M, rho_bar
            )
            if live[j]
            else 0.0
        )
        per_cfg[key] = {
            "ir_C60": float(irs[j]),
            "skew_C60": float(skews[j]),
            "kurt_C60": float(kurts[j]),
            "dsr": float(dsr),
            "dsr_pass": bool(dsr >= float(cfg["dsr"]["min"])),
            "dsr_strong": bool(dsr >= float(cfg["dsr"]["strong"])),
        }
    return {
        "M": M,
        "m_floor": m_floor,
        "k_configs": k,
        "prior_trials": int(prior_trials),
        "prior_trials_method": prior_method,
        "T": T,
        "ir_var": ir_var,
        "rho_bar": rho_bar,
        "n_hat": float(n_hat),
        "sr0": sr0,
        "by_config": per_cfg,
    }


def _compute_family_stats(
    keys: list[str],
    C60: np.ndarray,
    C84: np.ndarray,
    cfg: dict,
    boot_cfg: dict,
    seq: np.random.SeedSequence,
    prior_trials: int,
    prior_method: str,
) -> dict[str, Any]:
    blocks = list(boot_cfg["blocks"])
    B = int(boot_cfg["output_B"])
    # spawn(4) keeps the first three children of the earlier spawn(3): per-horizon SPA and
    # StepM draws are unchanged; the stacked SPA gets the fourth.
    s_stepm, s_spa60, s_spa84, s_spa_stk = seq.spawn(4)
    stepm_res = _run_stepm(keys, C60, C84, float(cfg["stepm_alpha"]), blocks, B, s_stepm)
    spa_60 = _run_spa_grid(C60, blocks, B, s_spa60)
    spa_84 = _run_spa_grid(C84, blocks, B, s_spa84)
    # Ruling R23 (finding D4): the gating SPA runs once on [C60 | C84] stacked on their
    # common rows, at every grid block, and gates on the worst consistent p.
    spa_stk = _run_spa_grid(np.hstack([C60, C84]), blocks, B, s_spa_stk)
    pbo_res = _run_pbo(C60, cfg)
    dsr_res = _run_dsr(keys, C60, cfg, prior_trials, prior_method)
    return {
        "stepm": stepm_res,
        "spa_C60": spa_60,
        "spa_C84": spa_84,
        "spa_stacked": spa_stk,
        "spa_consistent": float(spa_stk["worst"]["consistent"]),
        "spa_gate_rule": (
            "worst consistent p over all blocks of SPA on stacked [C(60) | C(84)], common rows "
            "(R23); per-horizon SPA is supplementary, not gating"
        ),
        "pbo": float(pbo_res["pbo"]),
        "pbo_detail": pbo_res,
        "dsr": dsr_res,
        "M": int(dsr_res["M"]),
    }


# ---- sensitivities: 2x cost, y in {0%, 2%}, 15% dividend WHT (spec §3 & §8 R3) ---------


def _apply_monthly_div_tax(
    daily: pd.DataFrame, monthly: pd.DataFrame, monthly_xd: pd.DataFrame, whd_tax: float
) -> pd.DataFrame:
    """Subtract `whd_tax` of monthly dividend yield (monthly - monthly_xd) across valid days."""
    if whd_tax <= 0.0:
        return daily.copy()
    m_tr = monthly.copy()
    m_tr.index = pd.DatetimeIndex(m_tr.index).to_period("M")
    m_xd = monthly_xd.copy()
    m_xd.index = pd.DatetimeIndex(m_xd.index).to_period("M")
    cols = daily.columns.intersection(m_tr.columns).intersection(m_xd.columns)
    if not len(cols):
        return daily.copy()
    div = (m_tr[cols] - m_xd[cols]).clip(lower=0.0).fillna(0.0)
    denom = (1.0 + m_tr[cols]).clip(lower=0.1).fillna(1.0)
    factor_m = (1.0 - whd_tax * div / denom).clip(lower=0.5, upper=1.0).fillna(1.0)
    per = pd.DatetimeIndex(daily.index).to_period("M")
    out = daily.copy()
    valid = daily[cols].notna()
    n_days = valid.groupby(per).transform("sum").to_numpy(dtype=float)
    aligned = factor_m.reindex(per).to_numpy()
    aligned = np.where(np.isfinite(aligned), aligned, 1.0)
    safe_n = np.where(n_days > 0, n_days, 1.0)
    daily_f = np.where(valid.to_numpy() & (n_days > 0), np.power(aligned, 1.0 / safe_n), 1.0)
    out[cols] = (1.0 + daily[cols]) * daily_f - 1.0
    return out


def _after_tax_kf(kf: kfrench.KFData, whd_tax: float) -> kfrench.KFData:
    """KFData with `whd_tax` dividend withholding applied to KF49, KF10 and market (RF untaxed)."""
    if whd_tax <= 0.0:
        return kf
    ind49_d = _apply_monthly_div_tax(kf.ind49_d, kf.ind49_m, kf.ind49_m_xd, whd_tax)
    ind10_d = _apply_monthly_div_tax(kf.ind10_d, kf.ind10_m, kf.ind10_m_xd, whd_tax)
    mkt_d = (kf.ff_d["Mkt-RF"] + kf.ff_d["RF"]).to_frame("M")
    mkt_m = (kf.ff_m["Mkt-RF"] + kf.ff_m["RF"]).to_frame("M")
    p6_div = (kf.p6_m - kf.p6_m_xd).clip(lower=0.0).mean(axis=1)
    mkt_xd = (mkt_m["M"] - p6_div.reindex(mkt_m.index).fillna(0.0)).to_frame("M")
    mkt_d_tax = _apply_monthly_div_tax(mkt_d, mkt_m, mkt_xd, whd_tax)
    ff_d = kf.ff_d.copy()
    ff_d["Mkt-RF"] = mkt_d_tax["M"] - kf.ff_d["RF"]
    return dataclasses.replace(kf, ind49_d=ind49_d, ind10_d=ind10_d, ff_d=ff_d)


def _after_tax_qqq(
    qqq: pd.Series, whd_tax: float, ndx_yield: float, qqq_divs: pd.Series | None
) -> tuple[pd.Series, str]:
    """QQQ adjusted level after `whd_tax` on dividends (actual ex-date yields or proxy yield)."""
    s = qqq.dropna().astype(float)
    if whd_tax <= 0.0 or s.empty:
        return s.copy(), "none"
    r = s.pct_change()
    if qqq_divs is not None and not qqq_divs.dropna().empty:
        dy = qqq_divs.dropna().astype(float).copy()
        dy_idx = pd.DatetimeIndex(dy.index)
        if dy_idx.tz is not None:
            dy_idx = dy_idx.tz_localize(None)
        dy.index = dy_idx.normalize()
        s_idx = pd.DatetimeIndex(s.index)
        if s_idx.tz is not None:
            s_idx = s_idx.tz_localize(None)
        dy_day = dy.groupby(dy.index).sum().reindex(s_idx.normalize(), fill_value=0.0).to_numpy()
        r_tax = r - whd_tax * dy_day
        src = "actual_qqq_dividends"
    else:
        n = bd._accrual_rows(pd.DatetimeIndex(s.index), pd.DatetimeIndex(s.index))
        r_tax = r - whd_tax * float(ndx_yield) / n
        src = "proxy_ndx_yield"
    r_tax.iloc[0] = 0.0
    lv = s.iloc[0] * (1.0 + r_tax.fillna(0.0)).cumprod()
    return pd.Series(lv.to_numpy(), index=s.index, name=s.name), src


def _eval_sensitivity_arm(
    scenario: str,
    target_keys: list[str],
    configs_map: Mapping[str, sim.Rule],
    bed: bd.Bed,
    cfg: dict,
    *,
    cost_mult: float = 1.0,
    note: str = "",
) -> list[dict[str, Any]]:
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    res_b = sim.simulate(br.NULL_RULE, bed, cost_mult=cost_mult)
    out: list[dict[str, Any]] = []
    for key in target_keys:
        res_k = sim.simulate(configs_map[key], bed, cost_mult=cost_mult)
        e60 = st.endpoints(res_k.wealth[:, m0], res_b.wealth[:, m0])
        e84 = st.endpoints(res_k.wealth[:, m1], res_b.wealth[:, m1])
        out.append(
            {
                "config": key,
                "scenario": scenario,
                "E1_60": e60["E1"],
                "E2_60": e60["E2"],
                "E1_84": e84["E1"],
                "E2_84": e84["E2"],
                "note": note,
            }
        )
    return out


def _build_r3_summary(target_keys: list[str], df: pd.DataFrame, cfg: dict) -> dict[str, Any]:
    """Check spec §8 R3 (E1 >= 0 & E2 >= 0 at both m across {1x, 2x} cost x y in {0, 1, 2}%)."""
    r3_scenarios = {"base_y1", "cost_2x"}
    for y_val in cfg["ndx_yield_sens"]:
        tag = f"y_{int(round(float(y_val) * 100))}pct"
        r3_scenarios.add(tag)
        r3_scenarios.add(f"{tag}_cost_2x")
    r3: dict[str, Any] = {}
    for key in target_keys:
        if df.empty or "config" not in df.columns or "scenario" not in df.columns:
            sub = pd.DataFrame()
        else:
            sub = df[(df["config"] == key) & (df["scenario"].isin(r3_scenarios))]
        complete = (len(sub) == len(r3_scenarios)) and (set(sub["scenario"]) == r3_scenarios)
        ok = bool(
            complete
            and (sub["E1_60"] >= 0.0).all()
            and (sub["E2_60"] >= 0.0).all()
            and (sub["E1_84"] >= 0.0).all()
            and (sub["E2_84"] >= 0.0).all()
        )
        r3[key] = {
            "pass": ok,
            "scenarios": {
                str(r["scenario"]): {
                    "E1_60": float(r["E1_60"]),
                    "E2_60": float(r["E2_60"]),
                    "E1_84": float(r["E1_84"]),
                    "E2_84": float(r["E2_84"]),
                }
                for _, r in sub.iterrows()
            },
        }
    return r3


def _run_sensitivities(
    target_keys: list[str],
    configs_map: Mapping[str, sim.Rule],
    kf: kfrench.KFData,
    closes: Mapping[str, pd.Series],
    base_bed: bd.Bed,
    base_table: pd.DataFrame,
    cfg: dict,
    qqq_divs: pd.Series | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run {1x, 2x} cost x NDX yield {0%, 1%, 2%} and 15% dividend WHT sensitivities + R3."""
    if not target_keys:
        return pd.DataFrame(), {}
    by_cfg = base_table.set_index("config")
    cost_stress = float(cfg["cost_mult_stress"])
    rows: list[dict[str, Any]] = [
        {
            "config": key,
            "scenario": "base_y1",
            "E1_60": float(by_cfg.loc[key, "E1_60"]),
            "E2_60": float(by_cfg.loc[key, "E2_60"]),
            "E1_84": float(by_cfg.loc[key, "E1_84"]),
            "E2_84": float(by_cfg.loc[key, "E2_84"]),
            "note": f"y={float(cfg['ndx_yield']):.1%}, 1x cost",
        }
        for key in target_keys
    ]
    rows += _eval_sensitivity_arm(
        "cost_2x",
        target_keys,
        configs_map,
        base_bed,
        cfg,
        cost_mult=cost_stress,
        note=f"y={float(cfg['ndx_yield']):.1%}, {cost_stress:.1f}x cost",
    )
    for y_val in cfg["ndx_yield_sens"]:
        y_f = float(y_val)
        tag = f"y_{int(round(y_f * 100))}pct"
        bed_y = bd.build_design_bed(kf, closes, {**cfg, "ndx_yield": y_f})
        rows += _eval_sensitivity_arm(
            tag, target_keys, configs_map, bed_y, cfg, note=f"y={y_f:.1%}, 1x cost"
        )
        rows += _eval_sensitivity_arm(
            f"{tag}_cost_2x",
            target_keys,
            configs_map,
            bed_y,
            cfg,
            cost_mult=cost_stress,
            note=f"y={y_f:.1%}, {cost_stress:.1f}x cost",
        )

    whd = float(cfg["whd_tax"])
    kf_tax = _after_tax_kf(kf, whd)
    qqq_tax, div_src = _after_tax_qqq(closes["QQQ"], whd, float(cfg["ndx_yield"]), qqq_divs)
    cfg_tax = {**cfg, "ndx_yield": float(cfg["ndx_yield"]) * (1.0 - whd)}
    bed_tax = bd.build_design_bed(kf_tax, {**closes, "QQQ": qqq_tax}, cfg_tax)
    rows += _eval_sensitivity_arm(
        f"whd_tax_{int(round(whd * 100))}",
        target_keys,
        configs_map,
        bed_tax,
        cfg,
        note=f"{whd:.0%} div WHT both arms ({div_src})",
    )
    df = pd.DataFrame(rows)
    return df, _build_r3_summary(target_keys, df, cfg)


# ---- report formatting (spec section 10) -----------------------------------------------


def _fmt_num(v: Any, digits: int = 3, pct: bool = False, *, signed: bool = True) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    fv = float(v)
    if pct:
        return f"{fv * 100:+.{digits}f}%" if signed else f"{fv * 100:.{digits}f}%"
    return f"{fv:.{digits}f}"


def _sec_read_first(meta: dict[str, Any], family: dict[str, Any], cfg: dict) -> list[str]:
    dsr, boot = family["dsr"], meta["boot"]
    return [
        "# Beat-QQQ Procedure Test — Design Stage (`design`)",
        "",
        "> **เพื่อการศึกษาเชิงทฤษฎีเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน** — "
        "ผลต่อไปนี้คือข้อเท็จจริงและคำตัดสินตามเกณฑ์ที่ล็อกไว้ล่วงหน้า ไม่ใช่การจัดอันดับหรือน้ำหนักเป้าหมายของวันนี้ "
        "(`src/prior.py` คือที่เดียวที่โค้ดจัดอันดับกอง).",
        "",
        "## อ่านก่อนอ้าง (Read Before Quoting)",
        "",
        *_exploratory_banner(meta),
        "- **Stage:** `design` (in-sample selection period — **cannot produce `PASS`**, "
        "only `CARRY` to sealed 1932–1984 confirmation, `UNPROVEN`, or `FAIL`).",
        f"- **Spec lock:** `SPEC_BLOB_SHA = {SPEC_BLOB_SHA}` (`docs/superpowers/specs/2026-12-05-beat-qqq-procedure-test-design.md`).",
        f"- **Run UTC / git:** `{meta['generated_utc']}` | `git_sha = {meta['git_sha']}` | "
        f"`git_dirty = {_dirty_txt(meta.get('git_dirty'))}` | "
        f"`exploratory = {str(bool(meta.get('exploratory'))).lower()}`"
        + (f" | `as_of = {meta['as_of']}`" if meta.get("as_of") else "")
        + " (`git_dirty = true`: `git_sha` does not fully describe the code that ran).",
        f"- **Sample & cohorts:** starts `{cfg['design']['first_start']}`..`{meta['last_start_84']}`, "
        f"outcomes through `{cfg['design']['outcome_end']}` — **{meta['n_cohorts_84']}** common 84m-complete cohorts; "
        f"**{meta['n_excluded_84']}** later design starts excluded because 84m runs past `outcome_end` "
        f"(never truncated; **{meta['n_cohorts_60']}** starts complete 60m and appear in the supplementary m=60 table).",
        f"- **Universe & survivorship:** Ken French value-weighted industry portfolios (`KF49`, `KF10`; "
        f"eligibility: `>= {cfg['min_firms']}` firms and complete lookback). CRSP-based (survivorship-free), "
        "not investable ETFs (pre-1962 NYSE only, pre-1973 no NASDAQ; sleeve fee "
        f"`{float(cfg['er_sleeve']):.2%}/yr`, benchmark fee `{float(cfg['er_bench']):.2%}/yr`, "
        "per-side costs 50/25/15 bp).",
        f"- **Benchmark (`B = QQQ proxy`):** `^NDX` price + `{float(cfg['ndx_yield']):.1%}/yr` yield "
        f"- `{float(cfg['qqq_er']):.2%}/yr` ER before `{cfg['qqq_splice']}`; "
        + (
            "**FMP** `historical-price-eod/dividend-adjusted` QQQ close (exploratory vendor swap; "
            "Yahoo's adjusted QQQ is the gate's second source)"
            if meta.get("b_source") == "fmp"
            else "`QQQ` dividend-adjusted close (Yahoo)"
        )
        + " from the splice onward; `^IXIC` used only for pre-1985-10 signal history (never outcomes).",
        *_gate_header(meta),
        f"- **Bootstrap & seed:** `seed = {boot['seed']}`, `output_B = {boot['output_B']}`, "
        f"`cohort_B = {boot['cohort_B']}`, `cohort_block = {boot['cohort_block']}`, "
        f"block grid = `{boot['blocks']}`. Decisions use the **worst p-value and widest SE** across blocks "
        "(`t_C60` / `t_C84` = `mean(C) / max_block(se_boot)`).",
        BOOT_SIZE_CAVEAT,
        f"- **Confidence intervals & `n_eff`:** All design-stage 90% CIs and `n_eff` come from "
        f"circular cohort-block bootstrap (`block={boot['cohort_block']}`) and are **โดยประมาณ (approximate)** "
        "(input bootstrap runs only on carried configs in confirm stage).",
        "- **HAC cross-check:** Newey-West & Hansen-Hodrick SEs on overlapping cohort log wealth "
        "differences (`lag = m - 1`) are cross-checks only; rows are flagged when either is `> 20%` below "
        "the matching cohort-block bootstrap SE.",
        f"- **DSR trial count `M`:** `M = {dsr['M']}` = `max(m_floor={dsr['m_floor']}, "
        f"K={dsr['k_configs']} + prior_trials={dsr['prior_trials']})`; the floor applies to `M`. "
        f"SR0 deflates by the **effective** count `N̂ = ρ̄ + (1 − ρ̄)·M = "
        f"{_fmt_num(dsr.get('n_hat'), 1)}` (ρ̄ = {_fmt_num(dsr.get('rho_bar'), 3)}), so the hurdle "
        "is that of N̂ independent trials, not of M. "
        f"Counting method: {dsr['prior_trials_method']}.",
        "",
    ]


def _sec_provenance(meta: dict[str, Any]) -> list[str]:
    lines = [
        "## Data Integrity & Provenance (SHA-256)",
        "",
        f"- **Ken French vintage:** `{meta['kf_vintage']}`",
    ]
    if meta["gate_warnings"]:
        lines.append("- **Data gate output / warnings:**")
        lines.extend(f"  - {w}" for w in meta["gate_warnings"])
    else:
        lines.append("- **Data gate output / warnings:** none recorded (synthetic or clean run).")
    lines.append("")
    if meta["kf_shas"]:
        lines += ["| File | SHA-256 |", "|---|---|"]
        lines += [f"| `{fn}` | `{dig}` |" for fn, dig in sorted(meta["kf_shas"].items())]
        lines.append("")
    return lines


def _sec_family_grid_and_dsr(
    table: pd.DataFrame, family: dict[str, Any], carried: list[str]
) -> list[str]:
    lines = [
        "| Block | StepM rej (h=60 / h=84 / both) | SPA stacked C(60)+C(84) [L / C / U] (gating) "
        "| SPA C(60) [L / C / U] (per-horizon, not gating) "
        "| SPA C(84) [L / C / U] (per-horizon, not gating) |",
        "|---|---|---|---|---|",
    ]
    stk = family.get("spa_stacked", {}).get("by_block", {})
    for lbl, sb in family["stepm"]["by_block"].items():
        s60 = family["spa_C60"]["by_block"][lbl]
        s84 = family["spa_C84"]["by_block"][lbl]
        sk = stk.get(lbl)
        stk_txt = (
            f"{sk['lower']:.4f} / {sk['consistent']:.4f} / {sk['upper']:.4f}"
            if sk is not None
            else "n/a"
        )
        lines.append(
            f"| `{lbl}` | {len(sb['rejected_60'])} / {len(sb['rejected_84'])} / {len(sb['rejected_both'])} | "
            f"{stk_txt} | "
            f"{s60['lower']:.4f} / {s60['consistent']:.4f} / {s60['upper']:.4f} | "
            f"{s84['lower']:.4f} / {s84['consistent']:.4f} / {s84['upper']:.4f} |"
        )
    lines.append("")
    focus = carried or [
        str(k)
        for k in table[table["verdict"] != "REF"]
        .sort_values(["min_t", "config"], ascending=[False, True])["config"]
        .head(TOP_SENS_FALLBACK)
    ]
    if focus:
        tag = "carried" if carried else "top-3 by min_t (exploratory — none carried)"
        lines += [
            f"DSR on C(60) for {tag}:",
            "",
            "| config | IR (monthly) | skew | raw kurt | DSR | R2 (>=0.50) | strong (>=0.95) |",
            "|---|---|---|---|---|---|---|",
        ]
        for k in focus:
            d = family["dsr"]["by_config"][k]
            lines.append(
                f"| `{k}` | {d['ir_C60']:.4f} | {d['skew_C60']:.2f} | {d['kurt_C60']:.2f} | "
                f"{d['dsr']:.4f} | {d['dsr_pass']} | {d['dsr_strong']} |"
            )
        lines.append("")
    return lines


def _sec_family(
    table: pd.DataFrame, family: dict[str, Any], carried: list[str], cfg: dict
) -> list[str]:
    pbo, dsr, stepm = family["pbo_detail"], family["dsr"], family["stepm"]
    vc = table["verdict"].value_counts().to_dict()
    lines = [
        "## Family Screening & Carried Configs (StepM / SPA / PBO / DSR)",
        "",
        f"- **Verdict counts:** `CARRY={vc.get('CARRY', 0)}`, `UNPROVEN={vc.get('UNPROVEN', 0)}`, "
        f"`FAIL={vc.get('FAIL', 0)}`, `REF={vc.get('REF', 0)}`.",
        f"- **Carried to sealed confirm (<= {cfg['carry_max']}):** "
        + (", ".join(f"`{k}`" for k in carried) if carried else "**NONE**"),
    ]
    block_reason = _family_block_reason(family, cfg)
    n_right = int(vc.get("CARRY", 0)) + int(vc.get("UNPROVEN", 0))
    if n_right == 0:
        # Findings VL-1 / D3: the sign test removed every config, so the family gate blocked
        # nothing; say so first and give the gate only as context.
        lines.append(
            "  - No candidate config was right-signed (E1 > 0 and E2 > 0) at both m=60 and "
            "m=84: every one FAILED the sign test, so no family gate decided the carry."
        )
        if block_reason is not None:
            lines.append(
                f"  - (Context: the family gate would also have blocked: `{block_reason}`.)"
            )
    elif block_reason is not None:
        lines.append(
            f"  - Carry blocked by family gate: `{block_reason}` "
            f"({n_right} right-signed config(s) not carried)."
        )
    else:
        by_cfg = table.set_index("config")
        for k in carried:
            lines.append(
                f"  - `{k}`: `min_t = {by_cfg.loc[k, 'min_t']:.3f}` "
                f"(`t_C60 = {by_cfg.loc[k, 't_C60']:.3f}`, `t_C84 = {by_cfg.loc[k, 't_C84']:.3f}`) — "
                f"{by_cfg.loc[k, 'reason']}"
            )
    rej_all = stepm["rejected_both_all_blocks"]
    lines += [
        "",
        "| Family Statistic | Value | Gate / Reference |",
        "|---|---|---|",
        f"| PBO (CSCV S={pbo['S']}, embargo={pbo['embargo']}) | `{_fmt_num(pbo['pbo'], 4)}` | "
        f"`< {float(cfg['pbo']['max']):.2f}` (strong `<= 0.25`: `{pbo['pbo_strong']}`) |",
        f"| PBO sensitivity (S={pbo['S_sens']}, embargo={pbo['embargo']}) | "
        f"`{_fmt_num(pbo['pbo_s16'], 4)}` | sensitivity {pbo['s16_note']} |",
        f"| SPA consistent p (gating: {family['spa_gate_rule']}) | "
        f"`{_fmt_num(family['spa_consistent'], 4)}` | `<= {float(cfg['spa_max_p']):.2f}` |",
        f"| StepM (2 x {dsr['k_configs']}, alpha={stepm['alpha']:.2f}) rejected both h, all blocks | "
        f"`{len(rej_all)}` | "
        + (", ".join(f"`{k}`" for k in rej_all) if rej_all else "none")
        + " |",
        f"| DSR parameters (C60 monthly IR) | `M={dsr['M']}` (floor {dsr['m_floor']} on M), "
        f"`N̂={_fmt_num(dsr.get('n_hat'), 1)}` effective, `rho_bar={dsr['rho_bar']:.3f}`, "
        f"`ir_var={dsr['ir_var']:.5f}`, `SR0={dsr['sr0']:.4f}` (from N̂) | "
        f"R2 `>= {float(cfg['dsr']['min']):.2f}` (strong `>= {float(cfg['dsr']['strong']):.2f}`) |",
        "",
    ]
    return lines + _sec_family_grid_and_dsr(table, family, carried)


def _sec_main_table(table: pd.DataFrame) -> list[str]:
    tbl = table.set_index("config")
    lines = ["## Main Results (Common 84m-Complete Cohorts; CIs Approximate / โดยประมาณ)", ""]
    for m in (60, 84):
        disp = pd.DataFrame(
            {
                "verdict": tbl["verdict"],
                f"E1_{m}": tbl[f"E1_{m}"].map(lambda v: _fmt_num(v, 3)),
                f"E1_{m}_ci(approx)": [
                    f"[{_fmt_num(lo, 3)}, {_fmt_num(hi, 3)}]"
                    for lo, hi in zip(tbl[f"E1_lo_{m}"], tbl[f"E1_hi_{m}"], strict=True)
                ],
                f"E2_{m}": tbl[f"E2_{m}"].map(lambda v: _fmt_num(v, 3)),
                f"E2_{m}_ci(approx)": [
                    f"[{_fmt_num(lo, 3)}, {_fmt_num(hi, 3)}]"
                    for lo, hi in zip(tbl[f"E2_lo_{m}"], tbl[f"E2_hi_{m}"], strict=True)
                ],
                f"n_eff_{m}": tbl[f"n_eff_{m}"].map(lambda v: _fmt_num(v, 1)),
                f"p_C{m}_worst": tbl[f"p_C{m}_worst"].map(lambda v: _fmt_num(v, 4)),
                f"t_C{m}": tbl[f"t_C{m}"].map(lambda v: _fmt_num(v, 2)),
                "min_t": tbl["min_t"].map(lambda v: _fmt_num(v, 2)),
                "reason": tbl["reason"],
            },
            index=tbl.index,
        )
        lines += [f"### Main Results — m = {m}", "", frame_md(disp, digits=4), ""]
    return lines


def _sec_boot_hac(table: pd.DataFrame, blocks: Sequence[float | str]) -> list[str]:
    tbl = table.set_index("config")
    labels = [_blk_label(b) for b in blocks]
    cols: dict[str, Any] = {"C60_mo": tbl["C60_mean"].map(lambda v: _fmt_num(v, 4))}
    if "pw_block_C60" in tbl.columns:
        cols["pw60"] = tbl["pw_block_C60"].map(lambda v: _fmt_num(v, 1))
    for lbl in labels:
        cols[f"p60_{lbl}"] = tbl[f"p_C60_{lbl}"].map(lambda v: _fmt_num(v, 4))
    cols.update(
        {
            "dSE60_boot": tbl["boot_d_se_60"].map(lambda v: _fmt_num(v, 4)),
            "dSE60_NW": tbl["hac_nw_60"].map(lambda v: _fmt_num(v, 4)),
            "dSE60_HH": tbl["hac_hh_60"].map(lambda v: _fmt_num(v, 4)),
            "hac60_flag": tbl["hac_flag_60"],
            "C84_mo": tbl["C84_mean"].map(lambda v: _fmt_num(v, 4)),
        }
    )
    if "pw_block_C84" in tbl.columns:
        cols["pw84"] = tbl["pw_block_C84"].map(lambda v: _fmt_num(v, 1))
    for lbl in labels:
        cols[f"p84_{lbl}"] = tbl[f"p_C84_{lbl}"].map(lambda v: _fmt_num(v, 4))
    cols.update(
        {
            "dSE84_boot": tbl["boot_d_se_84"].map(lambda v: _fmt_num(v, 4)),
            "dSE84_NW": tbl["hac_nw_84"].map(lambda v: _fmt_num(v, 4)),
            "dSE84_HH": tbl["hac_hh_84"].map(lambda v: _fmt_num(v, 4)),
            "hac84_flag": tbl["hac_flag_84"],
        }
    )
    disp = pd.DataFrame(cols, index=tbl.index)
    return [
        "## Per-Block Output Bootstrap p-values & HAC Cross-Check",
        "",
        "(`hac*_flag = True` means Newey-West or Hansen-Hodrick SE on cohort log wealth "
        "differences is `> 20%` below the cohort-block bootstrap SE.)",
        "",
        frame_md(disp, digits=4),
        "",
    ]


def _sec_scorecard(table: pd.DataFrame) -> list[str]:
    tbl = table.set_index("config")
    lines = ["## Path Scorecard (m = 60 and m = 84)", ""]
    for m in (60, 84):
        disp = pd.DataFrame(
            {
                "med_W": tbl[f"median_w_{m}"].map(lambda v: _fmt_num(v, 3)),
                "p10_W/B": tbl[f"p10_ratio_{m}"].map(lambda v: _fmt_num(v, 3)),
                "P>1.10": tbl[f"p_ratio_gt_110_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
                "P<0.80": tbl[f"p_ratio_lt_080_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
                "twrDD_med": tbl[f"twr_maxdd_median_{m}"].map(lambda v: _fmt_num(v, 1, pct=True)),
                "twrDD_min": tbl[f"twr_maxdd_worst_{m}"].map(lambda v: _fmt_num(v, 1, pct=True)),
                "basis_min": tbl[f"basis_loss_worst_{m}"].map(lambda v: _fmt_num(v, 1, pct=True)),
                "relDD_min": tbl[f"rel_maxdd_worst_{m}"].map(lambda v: _fmt_num(v, 1, pct=True)),
                "trail_med": tbl[f"rel_trail_months_median_{m}"].map(lambda v: _fmt_num(v, 0)),
                "trail_max": tbl[f"rel_trail_months_worst_{m}"].map(lambda v: _fmt_num(v, 0)),
                "below1_med": tbl[f"rel_below_parity_months_median_{m}"].map(
                    lambda v: _fmt_num(v, 0)
                ),
                "below1_max": tbl[f"rel_below_parity_months_worst_{m}"].map(
                    lambda v: _fmt_num(v, 0)
                ),
                "P(rel<0.8)": tbl[f"p_trail_gt_20_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
                "turn/yr(84m)": tbl[f"turnover_mean_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
            },
            index=tbl.index,
        )
        lines += [f"### Scorecard m = {m}", "", frame_md(disp, digits=3), ""]
    lines += [TURNOVER_NOTE, ""]
    return lines


def _sec_supp_flex_sens(
    supp_60: pd.DataFrame, flex: pd.DataFrame, sens: pd.DataFrame, r3: dict[str, Any]
) -> list[str]:
    lines: list[str] = []
    if not supp_60.empty:
        s_disp = supp_60.set_index("config")[
            ["E1_60_all", "E2_60_all", "median_w_60_all", "n_60_all"]
        ]
        lines += [
            "## Supplementary m = 60 (All 60m-Complete Cohorts; Non-Gating)",
            "",
            "*(Point estimates only over all 60m-complete starts; 90% CIs and `n_eff` are "
            "reported in the common-sample Main Results table above.)*",
            "",
            frame_md(s_disp, digits=4),
            "",
        ]
    if not flex.empty:
        f_disp = flex.set_index("config")[
            [
                "tau_s_E1",
                "tau_s_E2",
                "tau_s_mean_tau",
                "tau_B_E1",
                "tau_B_E2",
                "tau_B_mean_tau",
                "tau_mkt_E1",
                "tau_mkt_E2",
                "exit_dependent",
            ]
        ]
        lines += [
            "## Flexible Exit (Descriptive Only — Same-Date Valuation)",
            "",
            "(`exit_dependent = True` / `ขึ้นกับทางออก` when positive under strategy trigger "
            "`tau_s` but negative under benchmark trigger `tau_B`.)",
            "",
            frame_md(f_disp, digits=4),
            "",
        ]
    if not sens.empty:
        lines += [
            "## Sensitivities & R3 Pre-Check (Carried / Top-3 Configs)",
            "",
            "*(Every candidate config's sensitivity endpoints are in the design CSV as "
            "`<E1|E2>_<60|84>_<scenario>` columns, ruling R4.)*",
            "",
            frame_md(sens.set_index("config"), digits=4),
            "",
        ]
        for k, info in r3.items():
            lines.append(
                f"- **R3 pre-check `{k}`** ({{1x, 2x}} cost x y in {{0%, 1%, 2%}}): "
                f"`pass = {info['pass']}`"
            )
        lines.append("")
    return lines


def format_design_report(
    table: pd.DataFrame,
    family: dict[str, Any],
    carried: list[str],
    supp_60: pd.DataFrame,
    flex: pd.DataFrame,
    sens: pd.DataFrame,
    r3: dict[str, Any],
    meta: dict[str, Any],
    cfg: dict,
) -> str:
    """Assemble all spec section 10 design-stage report sections."""
    lines: list[str] = []
    lines += _sec_read_first(meta, family, cfg)
    lines += _sec_provenance(meta)
    lines += _sec_family(table, family, carried, cfg)
    lines += _sec_main_table(table)
    lines += _sec_boot_hac(table, meta["boot"]["blocks"])
    lines += _sec_scorecard(table)
    lines += _sec_supp_flex_sens(supp_60, flex, sens, r3)
    return "\n".join(lines).rstrip() + "\n"


# ---- design stage entry point and persistence ------------------------------------------


def _build_carried_payload(
    table: pd.DataFrame,
    carried: list[str],
    family: dict[str, Any],
    r3: dict[str, Any],
    sens: pd.DataFrame,
    meta: dict[str, Any],
) -> dict[str, Any]:
    verdicts_map = {
        str(r["config"]): {
            "verdict": str(r["verdict"]),
            "reason": str(r["reason"]),
            "carried": bool(r["carried"]),
            "min_t": r["min_t"],
            "E1_60": r["E1_60"],
            "E2_60": r["E2_60"],
            "E1_84": r["E1_84"],
            "E2_84": r["E2_84"],
        }
        for _, r in table.iterrows()
    }
    return _json_safe(
        {
            "spec_sha": SPEC_BLOB_SHA,
            "git_sha": meta["git_sha"],
            "git_dirty": meta.get("git_dirty"),
            "exploratory": bool(meta.get("exploratory")),
            "b_source": meta.get("b_source", "yahoo"),
            "gate_aborts": list(meta.get("gate_aborts", [])),
            "generated_utc": meta["generated_utc"],
            "kf_vintage": meta["kf_vintage"],
            "kf_shas": meta["kf_shas"],
            "seed": int(meta["boot"]["seed"]),
            "M": int(family["M"]),
            "carried": list(carried),
            "family": family,
            "r3": r3,
            "sensitivities": sens.to_dict(orient="records") if not sens.empty else [],
            "design_verdicts": verdicts_map,
        }
    )


def _design_meta(
    bed: bd.Bed,
    n_configs: int,
    n_cohorts_60: int,
    n_excluded_84: int,
    boot_cfg: dict,
    *,
    vdir: Path | None,
    kf_shas: dict[str, str] | None,
    gate_warnings: Sequence[str],
    as_of: str | None,
    exploratory: bool = False,
    lock_problems: Sequence[str] = (),
    b_source: str = "yahoo",
    gate_aborts: Sequence[str] = (),
) -> dict[str, Any]:
    shas = dict(kf_shas) if kf_shas is not None else (kfrench.sha256s(vdir) if vdir else {})
    fills = bed.panel.fills
    last_s = str(fills[int(bed.starts[-1])].to_period("M")) if fills is not None else ""
    return {
        "stage": "design",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "exploratory": bool(exploratory),
        "lock_problems": list(lock_problems),
        "b_source": str(b_source),
        "gate_aborts": list(gate_aborts),
        "as_of": as_of,
        "kf_vintage": vdir.name if vdir is not None else "synthetic",
        "kf_shas": shas,
        "gate_warnings": list(gate_warnings),
        "boot": boot_cfg,
        "n_configs": n_configs,
        "n_cohorts_84": len(bed.starts),
        "n_cohorts_60": n_cohorts_60,
        "n_excluded_84": n_excluded_84,
        "last_start_84": last_s,
    }


def _attach_family_and_targets(
    rows: list[dict[str, Any]], family: Mapping[str, Any], cfg: dict
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Attach verdicts, DSR, StepM columns to the design table and choose sensitivity targets."""
    table, carried = design_verdicts(pd.DataFrame(rows), family, cfg)
    dsr_map = family["dsr"]["by_config"]
    table["ir_C60"] = [dsr_map[k]["ir_C60"] if k in dsr_map else 0.0 for k in table["config"]]
    table["dsr_C60"] = [dsr_map[k]["dsr"] if k in dsr_map else np.nan for k in table["config"]]
    stepm_set = set(family["stepm"]["rejected_both_all_blocks"])
    table["stepm_all_blocks"] = [k in stepm_set for k in table["config"]]
    sens_targets = list(carried) or [
        str(k)
        for k in table[table["verdict"] != "REF"]
        .sort_values(["min_t", "config"], ascending=[False, True])["config"]
        .head(TOP_SENS_FALLBACK)
    ]
    return table, carried, sens_targets


def run_design(
    cfg: dict,
    *,
    kf: kfrench.KFData,
    closes: Mapping[str, pd.Series],
    configs: Mapping[str, sim.Rule] | None = None,
    vdir: Path | None = None,
    gate_warnings: Sequence[str] = (),
    qqq_divs: pd.Series | None = None,
    boot_override: dict[str, Any] | None = None,
    kf_shas: dict[str, str] | None = None,
    prior_trials: int | None = None,
    as_of: str | None = None,
    exploratory: bool = False,
    lock_problems: Sequence[str] = (),
    b_source: str = "yahoo",
    gate_aborts: Sequence[str] = (),
) -> dict[str, Any]:
    """Run the design stage (1985-11..2026-09) on `kf` and `closes`. Pure (no disk writes).

    `exploratory` / `lock_problems` come from `stage_guard` on the CLI path and only label
    the run (report banner, carried JSON flag, ledger note)."""
    raw_cfgs = br.CONFIGS if configs is None else configs
    cand_map = {k: v for k, v in raw_cfgs.items() if k != br.NULL_RULE.name}
    cand_keys = list(cand_map.keys())
    all_rules = [(br.NULL_RULE.name, br.NULL_RULE), *[(k, cand_map[k]) for k in cand_keys]]
    boot_cfg = {**cfg["boot"], **(boot_override or {})}
    bed = bd.build_design_bed(kf, closes, cfg)
    starts_60, n_excluded_84 = _design_starts_info(bed, cfg)
    extra_60 = starts_60[~np.isin(starts_60, bed.starts)]

    s_b60, s_b84, s_fam, s_per = np.random.SeedSequence(int(boot_cfg["seed"])).spawn(4)
    rows, c60_all, c84_all, flex_rows, supp_rows = _simulate_all_configs(
        all_rules, bed, cfg, boot_cfg, extra_60, s_per
    )
    blocks, out_B = list(boot_cfg["blocks"]), int(boot_cfg["output_B"])
    _attach_output_boot(rows, c60_all, 60, blocks, out_B, int(s_b60.generate_state(1)[0]))
    _attach_output_boot(rows, c84_all, 84, blocks, out_B, int(s_b84.generate_state(1)[0]))

    n_prior, prior_method = (
        count_prior_trials()
        if prior_trials is None
        else (int(prior_trials), "injected prior_trials parameter")
    )
    family = _compute_family_stats(
        cand_keys, c60_all[:, 1:], c84_all[:, 1:], cfg, boot_cfg, s_fam, n_prior, prior_method
    )
    table, carried, sens_targets = _attach_family_and_targets(rows, family, cfg)
    # Ruling R4 (finding D5): every candidate's sensitivity endpoints go to the design CSV;
    # the report and the carried JSON show the carried (or top-3) configs' rows.
    sens_all, r3_all = _run_sensitivities(
        cand_keys, cand_map, kf, closes, bed, table, cfg, qqq_divs
    )
    sens_df = (
        sens_all[sens_all["config"].isin(sens_targets)].reset_index(drop=True)
        if not sens_all.empty
        else sens_all
    )
    r3 = {k: r3_all[k] for k in sens_targets if k in r3_all}
    meta = _design_meta(
        bed,
        len(cand_keys),
        len(starts_60),
        n_excluded_84,
        boot_cfg,
        vdir=vdir,
        kf_shas=kf_shas,
        gate_warnings=gate_warnings,
        as_of=as_of,
        exploratory=exploratory,
        lock_problems=lock_problems,
        b_source=b_source,
        gate_aborts=gate_aborts,
    )
    flex_df, supp_df = pd.DataFrame(flex_rows), pd.DataFrame(supp_rows)
    return {
        "table": table,
        "family": family,
        "carried": carried,
        "flex": flex_df,
        "sensitivities": sens_df,
        "sensitivities_all": sens_all,
        "r3": r3,
        "supp_60": supp_df,
        "report_md": format_design_report(
            table, family, carried, supp_df, flex_df, sens_df, r3, meta, cfg
        ),
        "carried_payload": _build_carried_payload(table, carried, family, r3, sens_df, meta),
        "meta": meta,
    }


def _design_csv_frame(res: Mapping[str, Any]) -> pd.DataFrame:
    """The design table plus, per config, every sensitivity scenario's endpoints as
    `<E1|E2>_<60|84>_<scenario>` (ruling R4; `base_y1` is the main table itself) and the
    flexible-exit columns as `flex_<col>` (finding D5)."""
    out = res["table"].copy()
    sens = res.get("sensitivities_all", res.get("sensitivities"))
    eps = ["E1_60", "E2_60", "E1_84", "E2_84"]
    if sens is not None and not sens.empty:
        sub = sens[sens["scenario"] != "base_y1"]
        wide = sub.pivot(index="config", columns="scenario", values=eps)
        wide.columns = [f"{ep}_{scen}" for ep, scen in wide.columns]
        out = out.merge(wide.reset_index(), on="config", how="left")
    flex = res.get("flex")
    if flex is not None and not flex.empty:
        f = flex.rename(columns={c: f"flex_{c}" for c in flex.columns if c != "config"})
        out = out.merge(f, on="config", how="left")
    return out


def write_design_outputs(
    res: Mapping[str, Any],
    *,
    stem: Path,
    carried_path: Path | None = CARRIED_PATH,
    trials_path: Path | None = TRIALS_PATH,
    as_of: str | None = None,
    rerun: bool = False,
) -> None:
    """Persist design-stage `.md`, `.csv`, `.csv.meta.json`, carried JSON, and ledger row."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    _design_csv_frame(res).to_csv(csv_path, index=False)
    stem.with_suffix(".md").write_text(str(res["report_md"]))

    meta = res["meta"]
    sidecar = runmeta.run_meta(
        as_of=as_of,
        stage="design",
        spec_sha=SPEC_BLOB_SHA,
        kf_vintage=meta["kf_vintage"],
        kf_shas=meta["kf_shas"],
        seed=int(meta["boot"]["seed"]),
        M=int(res["family"]["M"]),
        carried=list(res["carried"]),
        n_cohorts_84=int(meta["n_cohorts_84"]),
        n_cohorts_60=int(meta["n_cohorts_60"]),
        n_excluded_84=int(meta["n_excluded_84"]),
        gate_warnings=list(meta["gate_warnings"]),
        exploratory=bool(meta.get("exploratory")),
        b_source=meta.get("b_source", "yahoo"),
        gate_aborts=list(meta.get("gate_aborts", [])),
    )
    runmeta.write_sidecar(csv_path, sidecar)

    exploratory = bool(meta.get("exploratory"))
    # An exploratory run's carried JSON (flagged, refused by confirm) never takes the
    # default path that the sealed confirmation reads.
    if carried_path is not None and not (
        exploratory and Path(carried_path).resolve() == Path(CARRIED_PATH).resolve()
    ):
        cp = Path(carried_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(res["carried_payload"], indent=2, allow_nan=False) + "\n")

    if trials_path is not None:
        note = "carried=" + (",".join(res["carried"]) if res["carried"] else "NONE")
        if as_of is not None:
            note += f"; as_of={as_of}"
        if exploratory:
            b_note = f"; b_source={meta.get('b_source', 'yahoo')}"
            if meta.get("gate_aborts"):
                b_note += "; data gate ABORT (run continued, R29)"
            note = "EXPLORATORY; " + note + b_note
        append_trial(
            Path(trials_path),
            stage="design",
            configs=int(meta["n_configs"]),
            spec_sha=SPEC_BLOB_SHA,
            git_sha=str(meta["git_sha"]),
            git_dirty=meta.get("git_dirty"),
            rerun=rerun,
            notes=note,
        )


# ---- live data loading for `--stage design` --------------------------------------------


def _fetch_fmp_qqq(as_of: str | None = None) -> pd.Series | None:
    """Fetch FMP dividend-adjusted QQQ daily closes, paged below FMP's 5,000-row cap."""
    import fmp

    end_year = int(as_of[:4]) if as_of else max(2026, datetime.now(UTC).year)
    frames: list[tuple[str, float]] = []
    year = 1999
    while year <= end_year:
        hi_year = min(year + _FMP_CHUNK_YEARS - 1, end_year)
        rows = fmp.get(
            _FMP_QQQ_ENDPOINT,
            "QQQ",
            params={"from": f"{year}-01-01", "to": f"{hi_year}-12-31"},
        )
        if rows is None:
            return None
        for r in rows:
            if isinstance(r, dict) and r.get("date") and r.get("adjClose") is not None:
                frames.append((str(r["date"]), float(r["adjClose"])))
        year = hi_year + 1
    if not frames:
        return None
    df = pd.DataFrame(frames, columns=["date", "adjClose"])
    df["date"] = pd.to_datetime(df["date"])
    s = df.drop_duplicates("date").set_index("date")["adjClose"].sort_index()
    s.name = "QQQ_fmp"
    return ta.as_of(s, as_of)


def _fetch_qqq_div_yield(
    as_of: str | None = None, *, cache_path: Path | None = None
) -> pd.Series | None:
    """Fetch QQQ ex-date daily cash dividend yields (Dividends / prior unadjusted Close)."""
    import yfinance as yf

    import collect

    cpath = (
        Path(cache_path)
        if cache_path is not None
        else _ROOT / "data" / ".cache" / "qqq_div_yield.parquet"
    )
    ttl = float(load_run_config().get("cache_ttl_hours", 12))
    if collect._fresh(cpath, ttl):
        try:
            df = pd.read_parquet(cpath)
            df["date"] = pd.to_datetime(df["date"])
            s = df.set_index("date")["div_yield"].sort_index()
            return ta.as_of(s, as_of)
        except (OSError, ValueError, KeyError) as exc:
            print(
                f"warning: failed to read QQQ dividend cache ({exc}); refetching", file=sys.stderr
            )
    try:
        hist = yf.Ticker("QQQ").history(period="max", auto_adjust=False)
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"warning: failed to fetch QQQ dividends ({exc}); falling back to proxy yield",
            file=sys.stderr,
        )
        return None
    if hist.empty or "Dividends" not in hist or "Close" not in hist:
        return None
    hist = hist.dropna(subset=["Close"])
    prev = hist["Close"].shift(1)
    dy = (hist["Dividends"] / prev).where((hist["Dividends"] > 0) & (prev > 0)).dropna()
    dy = dy[dy < 0.20]
    idx = pd.DatetimeIndex(dy.index, name="date")
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s = pd.Series(dy.to_numpy(dtype=float), index=idx, name="div_yield").sort_index()
    try:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": s.index, "div_yield": s.to_numpy()}).to_parquet(cpath, index=False)
    except OSError as exc:
        print(f"warning: failed to write QQQ dividend cache ({exc})", file=sys.stderr)
    return ta.as_of(s, as_of)


B_SOURCES: tuple[str, ...] = ("yahoo", "fmp")


def _gate_collect(
    kf: kfrench.KFData,
    *,
    ndx: pd.Series,
    ndx_second: pd.Series,
    qqq: pd.Series,
    qqq_second: pd.Series | None,
    qqq_name: str,
    min_firms: int,
    ndx_splice: str | None,
) -> tuple[list[str], list[str]]:
    """Ruling R29: the full data-gate output for an exploratory vendor-swap run that must not
    stop on an abort. Runs `bd.gate`'s steps in its order with its arguments, but records each
    abort (returned second) instead of raising, so every later step still reports."""
    lines: list[str] = []
    aborts: list[str] = []

    def step(fn: Any) -> None:
        try:
            lines.extend(fn() or [])
        except bd.DataGateError as exc:
            aborts.append(str(exc))

    step(
        lambda: bd._check_levels(
            kf, {"ndx": ndx, "ndx_second": ndx_second, "qqq": qqq, "qqq_second": qqq_second}
        )
    )
    step(lambda: bd._check_daily_vs_monthly(kf, min_firms))
    step(lambda: bd._check_second_source("^NDX", ndx, ndx_second, strict_until=ndx_splice))
    if qqq_second is None:
        lines.append("QQQ second source skipped: no FMP key (not an abort)")
    else:
        step(lambda: bd._check_second_source(qqq_name, qqq, qqq_second, allow_single_tick=True))
    if len(kf.ff_m) and kf.ff_m.index.max() >= bd.RF_CHANGE:
        lines.append("FRED/KF RF source changes at 2024-06: read RF across it with care")
    lines += bd._big_daily_moves(
        {
            "ind49_d": kf.ind49_d,
            "ind10_d": kf.ind10_d,
            "p6_d": kf.p6_d,
            "ff_d": kf.ff_d[["Mkt-RF", "SMB", "HML"]],
            "ndx": ndx.dropna().pct_change().dropna(),
            "qqq": qqq.dropna().pct_change().dropna(),
        }
    )
    return lines, aborts


def _load_design_inputs(
    cfg: dict,
    *,
    download: bool,
    as_of: str | None,
    b_source: str = "yahoo",
    exploratory: bool = False,
) -> tuple[kfrench.KFData, Path, dict[str, pd.Series], list[str], pd.Series | None, list[str]]:
    """Load KF vintage, Yahoo ^NDX/^IXIC/QQQ, FRED NASDAQ100, FMP QQQ, and run the data gate.

    `b_source="fmp"` (only with `exploratory`): B takes FMP's dividend-adjusted QQQ from the
    splice instead of Yahoo's, and Yahoo becomes the QQQ second source (ruling R29); the gate
    then never stops the run, its aborts are returned last, for the report header.
    """
    import collect
    import fred

    if b_source not in B_SOURCES:
        raise ValueError(f"b_source must be one of {B_SOURCES}, got {b_source!r}")
    if b_source != "yahoo" and not exploratory:
        raise RuntimeError("--b-source fmp is a vendor-swap sensitivity: --exploratory only")
    vdir = (
        kfrench.download(datetime.now(UTC).strftime("%Y-%m-%d"))
        if download
        else kfrench.latest_vintage()
    )
    kf = kfrench.load(vdir)
    px = collect._download(["^NDX", "^IXIC", "QQQ"], "max")
    closes = collect.completed_closes(px, as_of)
    missing = [t for t in ("^NDX", "^IXIC", "QQQ") if t not in closes]
    if missing:
        raise bd.DataGateError(f"missing Yahoo close series for: {', '.join(missing)}")
    ndx_second = fred.fetch_fred_series("NASDAQ100", as_of=as_of)
    fmp_qqq = _fetch_fmp_qqq(as_of=as_of)
    gate_kw = {"min_firms": int(cfg["min_firms"]), "ndx_splice": str(cfg["qqq_splice"])}
    aborts: list[str] = []
    if b_source == "fmp":
        if fmp_qqq is None:
            raise bd.DataGateError("--b-source fmp: no FMP dividend-adjusted QQQ series")
        yahoo_qqq = closes["QQQ"]
        closes = {**closes, "QQQ": fmp_qqq.rename("QQQ")}
        warnings, aborts = _gate_collect(
            kf,
            ndx=closes["^NDX"],
            ndx_second=ndx_second,
            qqq=closes["QQQ"],
            qqq_second=yahoo_qqq,
            qqq_name="QQQ FMP (B) vs Yahoo adjusted",
            **gate_kw,
        )
    else:
        warnings = bd.gate(
            kf,
            ndx=closes["^NDX"],
            ndx_second=ndx_second,
            qqq=closes["QQQ"],
            qqq_second=fmp_qqq,
            **gate_kw,
        )
    qqq_divs = _fetch_qqq_div_yield(as_of=as_of)
    return kf, vdir, closes, warnings, qqq_divs, aborts


# ---- confirmation stage: spec lock, carried validation, rerun guard (spec §8, §11) -----


def _parse_porcelain_paths(stdout: str) -> list[str]:
    """Extract repo-relative POSIX paths from `git status --porcelain` lines."""
    paths: list[str] = []
    for raw in stdout.splitlines():
        if len(raw) < 4:
            continue
        body = raw[3:].strip()
        for part in body.split(" -> "):
            p = part.strip().strip('"').replace("\\", "/")
            if p:
                paths.append(p)
    return paths


def _spec_blob_problem(sp: Path, root: Path, expected_sha: str) -> str | None:
    """None when `sp` hashes to `expected_sha`, else the reason."""
    if not sp.exists():
        return f"spec lock: spec file not found at {sp}"
    ho = subprocess.run(
        ["git", "hash-object", str(sp)], capture_output=True, text=True, timeout=5, cwd=root
    )
    if ho.returncode != 0:
        return f"spec lock: git hash-object failed for {sp}: {ho.stderr.strip()}"
    got_sha = ho.stdout.strip()
    if got_sha != expected_sha:
        return f"spec lock mismatch: {sp} has blob {got_sha}, expected {expected_sha}"
    return None


def dirty_lock_paths(
    lock_globs: Sequence[str] = LOCK_GLOBS, *, repo_root: Path | None = None
) -> list[str]:
    """Repo-relative paths matching `lock_globs` with uncommitted edits (untracked included)."""
    root = Path(repo_root) if repo_root is not None else _ROOT
    st_proc = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        capture_output=True,
        text=True,
        timeout=5,
        cwd=root,
    )
    if st_proc.returncode != 0:
        raise RuntimeError(f"spec lock: git status failed in {root}: {st_proc.stderr.strip()}")
    return sorted(
        {
            p
            for p in _parse_porcelain_paths(st_proc.stdout)
            if any(fnmatch.fnmatch(p, g) for g in lock_globs)
        }
    )


def _resolve_spec(spec_path: Path, root: Path) -> Path:
    sp = Path(spec_path)
    return sp if sp.is_absolute() else root / sp


def check_spec_lock(
    spec_path: Path = SPEC_PATH,
    lock_globs: Sequence[str] = LOCK_GLOBS,
    *,
    repo_root: Path | None = None,
    expected_sha: str = SPEC_BLOB_SHA,
) -> None:
    """Verify the spec blob SHA matches `expected_sha` and no file matching `lock_globs`
    (stage code, `src/kfrench.py`, `config/run.yaml`: finding LOCK-1) has uncommitted edits."""
    root = Path(repo_root) if repo_root is not None else _ROOT
    problem = _spec_blob_problem(_resolve_spec(spec_path, root), root, expected_sha)
    if problem is not None:
        raise RuntimeError(problem)
    dirty = dirty_lock_paths(lock_globs, repo_root=root)
    if dirty:
        raise RuntimeError(
            f"spec lock: uncommitted changes matching {', '.join(lock_globs)}: {', '.join(dirty)}"
        )


def stage_guard(
    stage: str,
    *,
    exploratory: bool,
    spec_path: Path = SPEC_PATH,
    lock_globs: Sequence[str] = LOCK_GLOBS,
    repo_root: Path | None = None,
    expected_sha: str = SPEC_BLOB_SHA,
) -> list[str]:
    """Run-start provenance check for `--stage design` / `--stage etf` (finding SEAL-1).

    Problems: the spec file does not hash to `expected_sha`, or a `lock_globs` file has
    uncommitted edits (then `git_sha` would not describe the code that ran). Refuses on any
    problem unless `exploratory`, in which case the problems are returned so the report
    header and the ledger row label the run EXPLORATORY. Returns [] on a clean tree.
    """
    root = Path(repo_root) if repo_root is not None else _ROOT
    problems: list[str] = []
    blob = _spec_blob_problem(_resolve_spec(spec_path, root), root, expected_sha)
    if blob is not None:
        problems.append(blob)
    dirty = dirty_lock_paths(lock_globs, repo_root=root)
    if dirty:
        problems.append(f"uncommitted changes: {', '.join(dirty)}")
    if problems and not exploratory:
        raise RuntimeError(
            f"--stage {stage} refuses to run: {'; '.join(problems)}. Commit first, or pass "
            "--exploratory (report and ledger row are then labelled EXPLORATORY and no "
            "stage hand-off JSON is written)."
        )
    return problems


def _exploratory_banner(meta: Mapping[str, Any]) -> list[str]:
    if not meta.get("exploratory"):
        return []
    probs = [str(x) for x in meta.get("lock_problems", [])]
    why = (
        f"the spec lock or a clean tree did not hold at run start ({'; '.join(probs)}), so "
        "`git_sha` does not describe the code that ran"
        if probs
        else "the tree was clean and the spec hashed to the lock at run start"
    )
    swap = (
        " Benchmark B uses FMP's dividend-adjusted QQQ from the splice (vendor-swap "
        "sensitivity, `--b-source fmp`)."
        if meta.get("b_source") == "fmp"
        else ""
    )
    return [
        f"> **[EXPLORATORY RUN]** Started with `--exploratory`: {why}.{swap} Not the locked "
        "result: do not quote it as one, and its carried JSON can never feed the confirmation.",
        "",
    ]


def _gate_header(meta: Mapping[str, Any]) -> list[str]:
    """Ruling R29: an exploratory vendor-swap run prints the gate verdict and its full output
    in the header, and says in one line that an abort did not stop it."""
    if meta.get("b_source") != "fmp":
        return []
    aborts = [str(a) for a in meta.get("gate_aborts", [])]
    verdict = "**ABORT** — " + " | ".join(f"`{a}`" for a in aborts) if aborts else "**PASS**"
    return [
        f"- **Data gate (ruling R29; B = FMP QQQ, second source = Yahoo QQQ):** {verdict}.",
        "  - A gate abort does NOT stop this exploratory run (ruling R29); a locked run would "
        "have stopped here."
        if aborts
        else "  - No abort rule fired.",
        "  - Full gate output:",
        *(f"    - {w}" for w in meta.get("gate_warnings", [])),
    ]


def validate_carried_json(
    carried_path: Path,
    *,
    expected_kf_shas: Mapping[str, str] | None = None,
    expected_spec_sha: str = SPEC_BLOB_SHA,
) -> dict[str, Any]:
    """Load `beat_qqq_carried.json` and refuse if missing, spec_sha differs, or kf_shas differ."""
    p = Path(carried_path)
    if not p.exists():
        raise RuntimeError(
            f"missing carried file {p}: run `--stage design` before `--stage confirm`"
        )
    try:
        payload = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"unreadable carried JSON {p}: {exc}") from exc
    if not isinstance(payload, dict) or "carried" not in payload:
        raise RuntimeError(f"invalid carried JSON schema in {p}")
    if payload.get("exploratory"):
        raise RuntimeError(
            f"carried JSON {p} comes from an EXPLORATORY design run: it cannot feed the "
            "sealed confirmation"
        )
    got_spec = payload.get("spec_sha")
    if got_spec != expected_spec_sha:
        raise RuntimeError(
            f"carried JSON spec_sha mismatch: got {got_spec!r}, expected {expected_spec_sha!r}"
        )
    if expected_kf_shas is not None:
        got_shas = payload.get("kf_shas")
        if (
            not isinstance(got_shas, dict)
            or not got_shas
            or dict(got_shas) != dict(expected_kf_shas)
        ):
            raise RuntimeError(
                "carried JSON kf_shas mismatch: confirmation vintage differs from design vintage"
            )
    return payload


def check_confirm_rerun(trials_path: Path, *, rerun: bool = False) -> bool:
    """Refuse a second `--stage confirm` run unless `--rerun` is passed (Review Focus 5)."""
    p = Path(trials_path)
    prior_confirm = False
    if p.exists() and p.stat().st_size > 0:
        with p.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("stage", "").strip() == "confirm":
                    prior_confirm = True
                    break
    if prior_confirm and not rerun:
        raise RuntimeError(
            f"confirm stage already recorded in {p}; pass --rerun to run a new trial "
            "(will be flagged RE-RUN in report and ledger)"
        )
    return bool(rerun or prior_confirm)


def _rule_for_confirm(rule_key: str, configs_map: Mapping[str, sim.Rule] | None = None) -> sim.Rule:
    """Lookup rule for confirm stage (spec appendix ก: A09 uses min_months=60 in confirm)."""
    rule = (br.CONFIGS if configs_map is None else configs_map)[rule_key]
    if isinstance(rule, br.VolManaged):
        return dataclasses.replace(rule, min_months=CONFIRM_A09_MIN_MONTHS)
    return rule


# ---- confirmation verdict logic (spec section 8) ---------------------------------------


_CONFIRM_SIGN_COLS: tuple[str, ...] = (
    "E1_60_B1",
    "E2_60_B1",
    "E1_84_B1",
    "E2_84_B1",
    "E1_60_B2",
    "E2_60_B2",
    "E1_84_B2",
    "E2_84_B2",
)
_CONFIRM_P_COLS: tuple[str, ...] = (
    "p_C60_worst_B1",
    "p_C84_worst_B1",
    "p_C60_worst_B2",
    "p_C84_worst_B2",
)


def _to_float(val: Any) -> float:
    """Coerce scalar/None to float (None or non-numeric -> NaN, never TypeError)."""
    if val is None:
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _strict_bool(val: Any) -> bool:
    """True only for explicit Python/numpy booleans (NaN and None -> False)."""
    return bool(val) if isinstance(val, bool | np.bool_) else False


def _finite_pos(val: Any) -> bool:
    fv = _to_float(val)
    return math.isfinite(fv) and fv > 0.0


def _eval_confirm_fail_reasons(row: pd.Series) -> list[str]:
    bad: list[str] = []
    if str(row.get("design_verdict", "")).upper() == "FAIL":
        bad.append("design FAIL")
    for col in _CONFIRM_SIGN_COLS:
        if not _finite_pos(row[col]):
            bad.append(f"{col}<=0")
    for col in ("C60_mean_B1", "C60_mean_B2"):
        if not _finite_pos(row[col]):
            bad.append(f"{col}<=0")
    return bad


def _eval_r1_pass(row: pd.Series, max_share: float) -> bool:
    has_detail = all(
        c in row.index
        for c in ("R1_loeo_min_B1", "R1_top2_share_B1", "R1_loeo_min_B2", "R1_top2_share_B2")
    )
    if not has_detail:
        return _strict_bool(row.get("R1_pass", False))
    for tag in ("B1", "B2"):
        raw_ep = _to_float(row.get(f"R1_n_episodes_{tag}", 1))
        n_ep = int(raw_ep) if math.isfinite(raw_ep) else 1
        loeo_ok = n_ep == 0 or _finite_pos(row[f"R1_loeo_min_{tag}"])
        sh = _to_float(row[f"R1_top2_share_{tag}"])
        conc_ok = math.isfinite(sh) and sh <= max_share
        if not (loeo_ok and conc_ok):
            return False
    return True


def _eval_r2_pass(row: pd.Series, cfg: dict) -> tuple[bool, bool]:
    if "R2_pbo" not in row.index or "R2_dsr" not in row.index:
        return _strict_bool(row.get("R2_pass", False)), _strict_bool(row.get("R2_strong", False))
    pbo, dsr = _to_float(row["R2_pbo"]), _to_float(row["R2_dsr"])
    ok = (
        math.isfinite(pbo)
        and math.isfinite(dsr)
        and pbo < float(cfg["pbo"]["max"])
        and dsr >= float(cfg["dsr"]["min"])
    )
    strong = (
        math.isfinite(pbo)
        and math.isfinite(dsr)
        and pbo <= 0.25
        and dsr >= float(cfg["dsr"]["strong"])
    )
    return ok, strong


def _verdict_one_confirm_row(
    key: str, row: pd.Series, alpha_k: float, max_share: float, cfg: dict
) -> dict[str, Any]:
    """Compute C1, C2, R1-R4 booleans and final PASS/FAIL/UNPROVEN/REF verdict for one row."""
    if key == br.NULL_RULE.name:
        return {
            "alpha_k": alpha_k,
            "C1_pass": False,
            "C2_pass": False,
            "R1_pass": False,
            "R2_pass": False,
            "R2_strong": False,
            "R3_pass": False,
            "R4_pass": False,
            "r6_pending": False,
            "verdict": "REF",
            "reason": "reference (no verdict)",
        }

    c2 = all(_finite_pos(row[c]) for c in _CONFIRM_SIGN_COLS)
    c1 = all(
        math.isfinite(_to_float(row[c])) and _to_float(row[c]) <= alpha_k for c in _CONFIRM_P_COLS
    )
    r1 = _eval_r1_pass(row, max_share)
    r2, r2_strong = _eval_r2_pass(row, cfg)
    r3 = _strict_bool(row.get("R3_pass", False))
    r4 = _strict_bool(row.get("R4_pass", False))
    fail_reasons = _eval_confirm_fail_reasons(row)

    if fail_reasons:
        verdict, r6_pending = "FAIL", False
        reason = "FAIL: " + ", ".join(fail_reasons)
    elif c1 and c2 and r1 and r2 and r3 and r4:
        verdict, r6_pending = "PASS", True
        tag = " [R2 strong]" if r2_strong else ""
        reason = f"PASS (provisional pending R6 in --stage etf){tag}"
    else:
        failed = [
            lbl
            for lbl, ok in (
                ("C1", c1),
                ("C2", c2),
                ("R1", r1),
                ("R2", r2),
                ("R3", r3),
                ("R4", r4),
            )
            if not ok
        ]
        verdict, r6_pending = "UNPROVEN", False
        reason = "UNPROVEN: failed " + ", ".join(failed)

    return {
        "alpha_k": alpha_k,
        "C1_pass": c1,
        "C2_pass": c2,
        "R1_pass": r1,
        "R2_pass": r2,
        "R2_strong": r2_strong,
        "R3_pass": r3,
        "R4_pass": r4,
        "r6_pending": r6_pending,
        "verdict": verdict,
        "reason": reason,
    }


def confirm_verdicts(rows: pd.DataFrame, *, carried_count: int, cfg: dict) -> pd.DataFrame:
    """Apply locked spec section 8 confirmation verdicts (provisional pending R6 in Task 11).

    - K_c = `carried_count`, alpha_k = cfg["alpha"] / K_c (one-sided).
    - C1: worst p across all blocks <= alpha_k for C(60) and C(84) vs BOTH B1 and B2.
    - C2: E1 > 0 and E2 > 0 at m = 60 and 84 vs BOTH B1 and B2.
    - R1: LOEO > 0 and top-2 60m block share <= 0.50 on BOTH pooled 1932-2026 series.
    - R2: design PBO < 0.50 and DSR >= 0.50 (strong: PBO <= 0.25 and DSR >= 0.95).
    - R3: design sensitivity grid pass.
    - R4: confirm E1 & E2 strictly > placebo medians (m=60, 84 vs B1, B2).
    - FAIL: wrong sign at either m vs B1 or B2, C_k(60) <= 0 vs B1 or B2, or design FAIL.
    - PASS (provisional pending R6): C1 & C2 & R1 & R2 & R3 & R4.
    - UNPROVEN: all other cases.
    """
    out = rows.copy()
    alpha_k = float(cfg["alpha"]) / max(int(carried_count), 1)
    max_share = float(cfg["concentration"]["max_share"])
    keys = [str(k) for k in (out["config"] if "config" in out.columns else out.index)]
    recs = [
        _verdict_one_confirm_row(k, out.iloc[i], alpha_k, max_share, cfg)
        for i, k in enumerate(keys)
    ]
    if recs:
        for col_name in recs[0]:
            out[col_name] = [r[col_name] for r in recs]
    return out


# ---- confirmation evaluation: R1 pooled, R4 placebo, input bootstrap, R5 exploratory ---


def _splice_pooled_series(
    c_confirm: np.ndarray,
    c_design: np.ndarray,
    confirm_bed: bd.Bed,
    design_bed: bd.Bed,
    bench_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Splice confirm C(60) + design C(60) and confirm bench + QQQ proxy onto shared calendar."""
    d_per = design_bed.panel.month_ends.to_period("M")
    c_per = confirm_bed.panel.month_ends.to_period("M")
    T_d = len(d_per)
    c_pos = c_per.get_indexer(d_per)

    c_pool = np.full(T_d, np.nan)
    has_c = c_pos >= 0
    c_vals_on_d = np.where(has_c, c_confirm[np.maximum(c_pos, 0)], np.nan)
    c_pool = np.where(np.isfinite(c_vals_on_d), c_vals_on_d, c_pool)
    c_pool = np.where(np.isfinite(c_design), c_design, c_pool)

    r_design_b = design_bed.panel.month_ret[:, design_bed.col["B"]]
    r_conf_b = confirm_bed.panel.month_ret[:, confirm_bed.col[bench_col]]
    r_conf_on_d = np.where(has_c, r_conf_b[np.maximum(c_pos, 0)], np.nan)
    r_pool = np.where(np.isfinite(r_design_b), r_design_b, r_conf_on_d)
    return c_pool, r_pool


def _eval_r1_one_pool(c_pool: np.ndarray, r_pool: np.ndarray, cfg: dict) -> dict[str, Any]:
    """Evaluate R1 LOEO and top-2 60m block concentration strictly over [lo_c..hi_c] (1932-2026)."""
    live_c = np.flatnonzero(np.isfinite(c_pool))
    if not len(live_c):
        return {"n_episodes": 0, "loeo_min": float("nan"), "top2_share": float("inf")}
    lo_c, hi_c = int(live_c[0]), int(live_c[-1])
    r_seg = r_pool[lo_c : hi_c + 1]
    if not np.isfinite(r_seg).all():
        raise ValueError("R1 pooled benchmark return series has a non-finite value in [lo_c..hi_c]")
    c_seg = c_pool[lo_c : hi_c + 1]
    lv = np.cumprod(1.0 + r_seg)
    eps = st.episodes(lv, float(cfg["episode"]["dd"]), int(cfg["episode"]["max_after_trough"]))
    loeo_vals = st.loeo(c_seg, eps)
    loeo_min = (
        float("nan")
        if not len(loeo_vals)
        else (float("nan") if not np.isfinite(loeo_vals).all() else float(loeo_vals.min()))
    )
    top2 = st.top2_block_share(c_seg, int(cfg["concentration"]["block"]))
    return {"n_episodes": len(eps), "loeo_min": loeo_min, "top2_share": top2}


def _compute_r1_pooled(
    key: str,
    design_rule: sim.Rule,
    confirm_bed: bd.Bed,
    design_bed: bd.Bed,
    c60_b1: np.ndarray,
    c60_b2: np.ndarray,
    res_design_b: sim.SimResult,
    cfg: dict,
) -> dict[str, Any]:
    """Compute spec §8 R1 on BOTH pooled 1932-2026 series (B1+QQQ proxy and B2+QQQ proxy)."""
    m0 = min(int(h) for h in cfg["horizons"])
    res_d_k = res_design_b if key == br.NULL_RULE.name else sim.simulate(design_rule, design_bed)
    c60_d = st.calendar_series(res_d_k, res_design_b, m0, len(design_bed.panel.month_ends))
    out: dict[str, Any] = {}
    for tag, c_conf, bcol in (("B1", c60_b1, "B1"), ("B2", c60_b2, "B")):
        c_pool, r_pool = _splice_pooled_series(c_conf, c60_d, confirm_bed, design_bed, bcol)
        r1 = _eval_r1_one_pool(c_pool, r_pool, cfg)
        out[f"R1_n_episodes_{tag}"] = int(r1["n_episodes"])
        out[f"R1_loeo_min_{tag}"] = float(r1["loeo_min"])
        out[f"R1_top2_share_{tag}"] = float(r1["top2_share"])
    return out


def _resolve_input_boot_blocks(blocks_cfg: Sequence[float | str], pw_val: float) -> list[float]:
    """Convert block grid (`['pw', 12, 24, 60]`) into ordered unique numeric block lengths."""
    out: list[float] = []
    for entry in blocks_cfg:
        val = max(float(pw_val), st.PW_FLOOR) if isinstance(entry, str) else float(entry)
        if not any(abs(val - prev) < 1e-9 for prev in out):
            out.append(val)
    return out


def _attach_confirm_boot_block(
    row: dict[str, Any], boot: st.OutputBoot, h: int, tag: str, blocks: Sequence[float | str]
) -> float:
    labels = [_blk_label(b) for b in blocks]
    mean_j = float(boot.mean[0])
    se_worst = float(boot.se[0].max())
    row[f"C{h}_mean_{tag}"] = mean_j
    row[f"p_C{h}_worst_{tag}"] = float(boot.p[0].max())
    row[f"se_C{h}_worst_{tag}"] = se_worst
    row[f"t_C{h}_{tag}"] = mean_j / se_worst if se_worst > 0.0 else 0.0
    pw_val = st.PW_FLOOR
    for g, lbl in enumerate(labels):
        row[f"p_C{h}_{lbl}_{tag}"] = float(boot.p[0, g])
        if lbl == "pw":
            pw_val = float(boot.block[0, g])
            row[f"pw_block_C{h}_{tag}"] = pw_val
    return pw_val


def _attach_input_boot_row(row: dict[str, Any], ib: Mapping[str, Any], m0: int, m1: int) -> None:
    for tag, bkey in (("B1", "B1"), ("B2", "B")):
        for m in (m0, m1):
            cell = ib["by_benchmark"][bkey][m]
            row[f"E1_lo_{m}_{tag}"] = float(cell["E1_lo"])
            row[f"E1_hi_{m}_{tag}"] = float(cell["E1_hi"])
            row[f"E2_lo_{m}_{tag}"] = float(cell["E2_lo"])
            row[f"E2_hi_{m}_{tag}"] = float(cell["E2_hi"])
            row[f"n_eff_{m}_{tag}"] = float(cell["n_eff"])


def _attach_placebo_row(row: dict[str, Any], plac: Mapping[str, Any], m0: int, m1: int) -> None:
    r4_ok = True
    for tag, bkey in (("B1", "B1"), ("B2", "B")):
        med = plac["by_benchmark"][bkey]["medians"]
        for m in (m0, m1):
            for ep in ("E1", "E2"):
                m_val = float(med[f"{ep}_{m}"])
                row[f"placebo_med_{ep}_{m}_{tag}"] = m_val
                actual = float(row[f"{ep}_{m}_{tag}"])
                if not (math.isfinite(actual) and math.isfinite(m_val) and actual > m_val):
                    r4_ok = False
    row["R4_pass"] = r4_ok
    row["placebo_turnover_med"] = float(plac.get("turnover_median", float("nan")))


def _null_confirm_extras(row: dict[str, Any], m0: int, m1: int) -> None:
    """Populate NaN/False placeholders for the A00 reference row in confirm_table."""
    row.update(
        {
            "R1_n_episodes_B1": 0,
            "R1_loeo_min_B1": np.nan,
            "R1_top2_share_B1": np.nan,
            "R1_n_episodes_B2": 0,
            "R1_loeo_min_B2": np.nan,
            "R1_top2_share_B2": np.nan,
            "R2_pbo": np.nan,
            "R2_dsr": np.nan,
            "R3_pass": False,
            "R4_pass": False,
            "placebo_turnover_med": np.nan,
        }
    )
    for tag in ("B1", "B2"):
        for m in (m0, m1):
            for pref in ("E1_lo", "E1_hi", "E2_lo", "E2_hi", "n_eff"):
                row[f"{pref}_{m}_{tag}"] = np.nan


def _eval_confirm_endpoints_boot(
    key: str,
    res_k: sim.SimResult,
    res_b1: sim.SimResult,
    res_b2: sim.SimResult,
    confirm_bed: bd.Bed,
    carried_payload: Mapping[str, Any],
    confirm_rule: sim.Rule,
    cfg: dict,
    boot_cfg: dict,
    seqs: Sequence[np.random.SeedSequence],
) -> tuple[dict[str, Any], dict[str, dict[int, float]], np.ndarray, np.ndarray, float]:
    """Compute confirm endpoints, scorecard, C(60)/C(84), and output bootstrap vs B1 and B2."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    T = len(confirm_bed.panel.month_ends)
    row: dict[str, Any] = {
        "config": key,
        "universe": confirm_rule.universe,
        "design_verdict": str(
            carried_payload.get("design_verdicts", {}).get(key, {}).get("verdict", "CARRY")
        ),
    }
    sample_p: dict[str, dict[int, float]] = {}
    for tag, bkey, res_b in (("B1", "B1", res_b1), ("B2", "B", res_b2)):
        sample_p[bkey] = {}
        for m in (m0, m1):
            ep = st.endpoints(res_k.wealth[:, m], res_b.wealth[:, m])
            row.update({f"{k}_{m}_{tag}": v for k, v in ep.items()})
            sample_p[bkey][m] = float(ep["E2"] + st.COIN)
            row.update({f"{k}_{m}_{tag}": v for k, v in st.scorecard(res_k, res_b, m=m).items()})

    c60_b1 = st.calendar_series(res_k, res_b1, m0, T)
    c84_b1 = st.calendar_series(res_k, res_b1, m1, T)
    c60_b2 = st.calendar_series(res_k, res_b2, m0, T)
    c84_b2 = st.calendar_series(res_k, res_b2, m1, T)

    blocks, out_B = list(boot_cfg["blocks"]), int(boot_cfg["output_B"])
    pw1 = _attach_confirm_boot_block(
        row,
        st.output_bootstrap(c60_b1, blocks, out_B, int(seqs[0].generate_state(1)[0])),
        m0,
        "B1",
        blocks,
    )
    pw2 = _attach_confirm_boot_block(
        row,
        st.output_bootstrap(c84_b1, blocks, out_B, int(seqs[1].generate_state(1)[0])),
        m1,
        "B1",
        blocks,
    )
    pw3 = _attach_confirm_boot_block(
        row,
        st.output_bootstrap(c60_b2, blocks, out_B, int(seqs[2].generate_state(1)[0])),
        m0,
        "B2",
        blocks,
    )
    pw4 = _attach_confirm_boot_block(
        row,
        st.output_bootstrap(c84_b2, blocks, out_B, int(seqs[3].generate_state(1)[0])),
        m1,
        "B2",
        blocks,
    )
    return row, sample_p, c60_b1, c60_b2, max(pw1, pw2, pw3, pw4)


def _eval_confirm_config(
    key: str,
    confirm_rule: sim.Rule,
    design_rule: sim.Rule,
    confirm_bed: bd.Bed,
    design_bed: bd.Bed,
    res_b1: sim.SimResult,
    res_b2: sim.SimResult,
    res_design_b: sim.SimResult,
    bed_builder: st.ConfirmBedBuilder,
    carried_payload: Mapping[str, Any],
    cfg: dict,
    boot_cfg: dict,
    placebo_n: int,
    seq: np.random.SeedSequence,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one carried config on the confirmation bed (endpoints, C1, input boot, R1-R4)."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    res_k = res_b2 if key == br.NULL_RULE.name else sim.simulate(confirm_rule, confirm_bed)
    seqs = seq.spawn(6)
    row, sample_p, c60_b1, c60_b2, pw_max = _eval_confirm_endpoints_boot(
        key,
        res_k,
        res_b1,
        res_b2,
        confirm_bed,
        carried_payload,
        confirm_rule,
        cfg,
        boot_cfg,
        seqs[:4],
    )
    if key == br.NULL_RULE.name:
        _null_confirm_extras(row, m0, m1)
        return row, _eval_flex(key, res_k, res_b2, res_b1, cfg)

    ib_blocks = _resolve_input_boot_blocks(list(boot_cfg["blocks"]), pw_max)
    ib = st.input_bootstrap(
        key,
        bed_builder,
        B=int(boot_cfg["input_B"]),
        seed=int(seqs[4].generate_state(1)[0]),
        cfg=cfg,
        blocks=ib_blocks,
        rule=confirm_rule,
        sample_p_beat=sample_p,
    )
    _attach_input_boot_row(row, ib, m0, m1)
    row.update(
        _compute_r1_pooled(
            key, design_rule, confirm_bed, design_bed, c60_b1, c60_b2, res_design_b, cfg
        )
    )
    fam = carried_payload.get("family", {})
    row["R2_pbo"] = _to_float(fam.get("pbo"))
    row["R2_dsr"] = _to_float(fam.get("dsr", {}).get("by_config", {}).get(key, {}).get("dsr"))
    row["R3_pass"] = _strict_bool(carried_payload.get("r3", {}).get(key, {}).get("pass", False))
    plac = st.placebo(
        key,
        confirm_bed,
        n=int(placebo_n),
        seed=int(seqs[5].generate_state(1)[0]),
        cfg=cfg,
        rule=confirm_rule,
        res_benchmarks={"B1": res_b1, "B": res_b2},
    )
    _attach_placebo_row(row, plac, m0, m1)
    return row, _eval_flex(key, res_k, res_b2, res_b1, cfg)


def _build_pooled_r5_bed(kf: kfrench.KFData, closes: Mapping[str, pd.Series], cfg: dict) -> bd.Bed:
    """Pooled 1926-2026 bed for exploratory R5 walk-forward (BIG LoBM -> QQQ proxy splice)."""
    days = pd.DatetimeIndex(kf.ff_d.index)
    inds, firms, size = bd._industries(kf, float(cfg["er_sleeve"]))
    b_design, b_start = bd._design_b(closes, days, cfg)
    b_early = bd.net_of_er(kf.p6_d["BIG LoBM"].to_frame("B"), float(cfg["er_bench"]))["B"]
    b_pool = b_early.where(days <= b_start, b_design).rename("B")
    m = bd.net_of_er(bd._kf_market(kf).to_frame("M"), float(cfg["er_bench"]))
    daily = pd.concat([inds, b_pool, m, kf.ff_d["RF"].rename("RF")], axis=1)
    stage = {
        "first_start": cfg["confirm"]["first_start"],
        "outcome_end": cfg["design"]["outcome_end"],
    }
    return bd._bed(
        daily,
        firms,
        size,
        cfg,
        stage=stage,
        end_is_last_fill=True,
        benchmarks=("B",),
        alias={},
        outcome_start={},
    )


def run_r5_walkforward(
    kf: kfrench.KFData,
    closes: Mapping[str, pd.Series],
    cfg: dict,
    *,
    configs: Mapping[str, sim.Rule] | None = None,
    eval_start: str = R5_DEFAULT_EVAL_START,
    step_months: int = R5_STEP_MONTHS,
) -> dict[str, Any]:
    """Spec §8 R5 walk-forward meta-selection (EXPLORATORY ONLY — never gating).

    Every `step_months` (60) from `eval_start` (1945-01), picks the config with the highest
    mean 60m log active wealth over cohorts strictly completed by that decision month, then
    records that pick's out-of-sample 60m outcome.
    """
    m0 = min(int(h) for h in cfg["horizons"])
    bed = _build_pooled_r5_bed(kf, closes, cfg)
    fills = bed.panel.fills
    if fills is None:
        raise ValueError("R5 bed has no fill dates")
    first_per = pd.Period(str(cfg["confirm"]["first_start"]), "M")
    s_all = np.arange(len(fills))
    ok = (
        np.asarray(fills.notna())
        & np.asarray(fills.to_period("M") >= first_per)
        & (s_all + m0 - 1 <= bed.last_outcome)
    )
    starts = np.flatnonzero(ok)

    raw_cfgs = br.CONFIGS if configs is None else configs
    cand_keys = [k for k in raw_cfgs if k != br.NULL_RULE.name]
    wb = _simulate_horizon(br.NULL_RULE, bed, starts, m0, cfg)
    log_act: dict[str, np.ndarray] = {}
    for k in cand_keys:
        wk = _simulate_horizon(_rule_for_confirm(k, raw_cfgs), bed, starts, m0, cfg)
        log_act[k] = np.log(wk) - np.log(wb)

    eval_p = pd.Period(eval_start, "M")
    start_periods = fills[starts].to_period("M")
    after_eval = np.flatnonzero(np.asarray(start_periods >= eval_p))
    blocks: list[dict[str, Any]] = []
    if len(after_eval):
        cur = int(after_eval[0])
        while cur < len(starts):
            s_dec = int(starts[cur])
            hist_mask = starts + m0 < s_dec
            if hist_mask.any():
                scores = {k: float(np.mean(log_act[k][hist_mask])) for k in cand_keys}
                best_k = min(cand_keys, key=lambda k: (-scores[k], k))
                oos_val = float(log_act[best_k][cur])
                blocks.append(
                    {
                        "block_start": str(start_periods[cur]),
                        "picked": best_k,
                        "is_mean_log_active": scores[best_k],
                        "oos_log_active": oos_val,
                        "oos_beat": bool(oos_val > math.log1p(st.TIE_TOL)),
                    }
                )
            nxt = np.flatnonzero(starts >= s_dec + int(step_months))
            if not len(nxt):
                break
            cur = int(nxt[0])

    oos_arr = np.array([b["oos_log_active"] for b in blocks], dtype=float)
    return {
        "exploratory": True,
        "eval_start": eval_start,
        "step_months": int(step_months),
        "n_configs": len(cand_keys),
        "n_blocks": len(blocks),
        "mean_oos_log_active": float(oos_arr.mean()) if len(oos_arr) else float("nan"),
        "share_blocks_beat": float(np.mean([b["oos_beat"] for b in blocks]))
        if blocks
        else float("nan"),
        "blocks": blocks,
    }


# ---- confirmation report formatting (spec section 10) ----------------------------------


def _rerun_banner(rerun: bool) -> list[str]:
    if not rerun:
        return []
    return [
        "> **[RE-RUN WARNING]** This is a **RE-RUN** of `--stage confirm` (`rerun=true` in "
        "`analysis/beat_qqq_trials.csv`). Per spec section 11, any second confirmation run "
        "counts as a new trial and must not be quoted as a clean first-look confirmation.",
        "",
    ]


def _format_zero_carried_report(
    final_table: pd.DataFrame, carried_payload: Mapping[str, Any], meta: dict[str, Any]
) -> str:
    vc = final_table[final_table["verdict"] != "REF"]["verdict"].value_counts().to_dict()
    n_fail, n_pass, n_unp = vc.get("FAIL", 0), vc.get("PASS", 0), vc.get("UNPROVEN", 0)
    fam = carried_payload.get("family", {})
    title = (
        "# [RE-RUN] Beat-QQQ Procedure Test — Confirmation Stage (`confirm`)"
        if meta["rerun"]
        else "# Beat-QQQ Procedure Test — Confirmation Stage (`confirm`)"
    )
    lines = [
        title,
        "",
        *_rerun_banner(bool(meta["rerun"])),
        "> **เพื่อการศึกษาเชิงทฤษฎีเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน** — "
        "ผลต่อไปนี้คือข้อเท็จจริงและคำตัดสินตามเกณฑ์ที่ล็อกไว้ล่วงหน้า ไม่ใช่การจัดอันดับหรือน้ำหนักเป้าหมายของวันนี้.",
        "",
        "## อ่านก่อนอ้าง (Read Before Quoting)",
        "",
        f"- **Outcome:** **ZERO CARRIED CONFIGS** — confirmation data (1932–1984) untouched; "
        f"design verdicts are final (**{n_fail} FAIL, {n_pass} PASS, {n_unp} UNPROVEN**).",
        f"- **Spec lock:** `SPEC_BLOB_SHA = {meta['spec_sha']}`.",
        f"- **Run UTC / git:** `{meta['generated_utc']}` | `git_sha = {meta['git_sha']}` | "
        f"`git_dirty = {_dirty_txt(meta.get('git_dirty'))}` | `rerun = {meta['rerun']}`.",
        f"- **Design provenance:** `seed = {carried_payload.get('seed')}`, `M = {carried_payload.get('M')}`, "
        f"`PBO = {_fmt_num(fam.get('pbo'), 4)}`, `SPA consistent p = {_fmt_num(fam.get('spa_consistent'), 4)}`.",
        "- **Confirmation data integrity:** `confirm_data_touched = False` (no 1932–1984 bed built, "
        "no 1932–1984 simulation, placebo, input bootstrap, or R5 walk-forward executed).",
        BOOT_SIZE_CAVEAT.replace("(read before quoting any p)", "(design p-values quoted above)"),
        "- **Next stage (`--stage etf`, Part B):** R6 has 0 provisional PASS configs to downgrade; "
        "Part B runs descriptive ETF facts and named hypotheses H1–H4 under locked DRAM/cash-flow stresses.",
        "",
        *_sec_provenance(
            {
                "kf_vintage": carried_payload.get("kf_vintage", "unknown"),
                "kf_shas": carried_payload.get("kf_shas", {}),
                "gate_warnings": ["KF vintage SHA-256 verified identical to design stage."],
            }
        ),
        "## Final Verdict Summary (Carried Over Unchanged from Design Stage)",
        "",
    ]
    tbl = final_table.set_index("config")
    disp = pd.DataFrame(
        {
            "verdict": tbl["verdict"],
            "source": tbl["source_stage"],
            "E1_60": tbl["E1_60"].map(lambda v: _fmt_num(v, 3)),
            "E2_60": tbl["E2_60"].map(lambda v: _fmt_num(v, 3)),
            "E1_84": tbl["E1_84"].map(lambda v: _fmt_num(v, 3)),
            "E2_84": tbl["E2_84"].map(lambda v: _fmt_num(v, 3)),
            "min_t": tbl["min_t"].map(lambda v: _fmt_num(v, 2)),
            "reason": tbl["reason"],
        },
        index=tbl.index,
    )
    lines += [frame_md(disp, digits=4), ""]
    return "\n".join(lines).rstrip() + "\n"


def _sec_confirm_gates(confirm_table: pd.DataFrame) -> list[str]:
    tbl = confirm_table.set_index("config")
    disp = pd.DataFrame(
        {
            "verdict": tbl["verdict"],
            "alpha_k": tbl["alpha_k"].map(lambda v: _fmt_num(v, 4)),
            "C1": tbl["C1_pass"],
            "C2": tbl["C2_pass"],
            "R1": tbl["R1_pass"],
            "R2": tbl["R2_pass"],
            "R2_str": tbl["R2_strong"],
            "R3": tbl["R3_pass"],
            "R4": tbl["R4_pass"],
            "R6_pend": tbl["r6_pending"],
            "reason": tbl["reason"],
        },
        index=tbl.index,
    )
    return [
        "## Confirmation Gate-by-Gate Verdicts (C1, C2, R1–R4; R6 Pending ETF Stage)",
        "",
        frame_md(disp, digits=4),
        "",
    ]


def _sec_confirm_bench_tables(confirm_table: pd.DataFrame) -> list[str]:
    tbl = confirm_table.set_index("config")
    lines = ["## Confirmation Endpoints, Input-Bootstrap 90% CIs & Output Bootstrap p-values", ""]
    for tag, label in (("B1", "B1 = KF VW Market"), ("B2", "B2 = KF BIG LoBM")):
        for m in (60, 84):
            disp = pd.DataFrame(
                {
                    "verdict": tbl["verdict"],
                    f"E1_{m}": tbl[f"E1_{m}_{tag}"].map(lambda v: _fmt_num(v, 3)),
                    "E1_ci(90%)": [
                        f"[{_fmt_num(lo, 3)}, {_fmt_num(hi, 3)}]"
                        for lo, hi in zip(
                            tbl[f"E1_lo_{m}_{tag}"], tbl[f"E1_hi_{m}_{tag}"], strict=True
                        )
                    ],
                    f"E2_{m}": tbl[f"E2_{m}_{tag}"].map(lambda v: _fmt_num(v, 3)),
                    "E2_ci(90%)": [
                        f"[{_fmt_num(lo, 3)}, {_fmt_num(hi, 3)}]"
                        for lo, hi in zip(
                            tbl[f"E2_lo_{m}_{tag}"], tbl[f"E2_hi_{m}_{tag}"], strict=True
                        )
                    ],
                    "n_eff": tbl[f"n_eff_{m}_{tag}"].map(lambda v: _fmt_num(v, 1)),
                    f"C{m}_mo": tbl[f"C{m}_mean_{tag}"].map(lambda v: _fmt_num(v, 4)),
                    f"p_C{m}_worst": tbl[f"p_C{m}_worst_{tag}"].map(lambda v: _fmt_num(v, 4)),
                },
                index=tbl.index,
            )
            lines += [f"### {label} — m = {m}", "", frame_md(disp, digits=4), ""]
    return lines


def _sec_confirm_r1_r4_r5(confirm_table: pd.DataFrame, r5: Mapping[str, Any] | None) -> list[str]:
    cand = confirm_table[confirm_table["verdict"] != "REF"].set_index("config")
    lines: list[str] = []
    if not cand.empty:
        r1_disp = pd.DataFrame(
            {
                "ep_B1": cand["R1_n_episodes_B1"].map(lambda v: _fmt_num(v, 0)),
                "loeo_min_B1": cand["R1_loeo_min_B1"].map(lambda v: _fmt_num(v, 4)),
                "top2_B1": cand["R1_top2_share_B1"].map(lambda v: _fmt_num(v, 3)),
                "ep_B2": cand["R1_n_episodes_B2"].map(lambda v: _fmt_num(v, 0)),
                "loeo_min_B2": cand["R1_loeo_min_B2"].map(lambda v: _fmt_num(v, 4)),
                "top2_B2": cand["R1_top2_share_B2"].map(lambda v: _fmt_num(v, 3)),
                "R1_pass": cand["R1_pass"],
            },
            index=cand.index,
        )
        lines += [
            "## R1 — Pooled 1932–2026 LOEO & Concentration (<= 50%)",
            "",
            frame_md(r1_disp, digits=4),
            "",
        ]

        r4_disp = pd.DataFrame(
            {
                "medE1_60_B1": cand["placebo_med_E1_60_B1"].map(lambda v: _fmt_num(v, 3)),
                "medE2_60_B1": cand["placebo_med_E2_60_B1"].map(lambda v: _fmt_num(v, 3)),
                "medE1_84_B1": cand["placebo_med_E1_84_B1"].map(lambda v: _fmt_num(v, 3)),
                "medE2_84_B1": cand["placebo_med_E2_84_B1"].map(lambda v: _fmt_num(v, 3)),
                "medE1_60_B2": cand["placebo_med_E1_60_B2"].map(lambda v: _fmt_num(v, 3)),
                "medE2_60_B2": cand["placebo_med_E2_60_B2"].map(lambda v: _fmt_num(v, 3)),
                "medE1_84_B2": cand["placebo_med_E1_84_B2"].map(lambda v: _fmt_num(v, 3)),
                "medE2_84_B2": cand["placebo_med_E2_84_B2"].map(lambda v: _fmt_num(v, 3)),
                "turn_real(84m)": cand["turnover_mean_84_B2"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
                "turn_plac_med": cand["placebo_turnover_med"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
                "R4_pass": cand["R4_pass"],
            },
            index=cand.index,
        )
        lines += [
            "## R4 — Placebo Medians (Matched Mechanics)",
            "",
            "(Ruling R27: a selection placebo holds as many names as the real rule and replaces "
            "as many each month; timing rules and the A04 / A07 / A18 flags use the real "
            "sequence circularly shifted (switch count and spell lengths kept). `turn_real` / "
            "`turn_plac_med`: the real rule's and the placebos' median annual one-sided turnover.)",
            "",
            frame_md(r4_disp, digits=4),
            "",
        ]

    if r5 is not None:
        lines += [
            "## R5 — Walk-Forward Meta-Selection (EXPLORATORY ONLY — NON-GATING)",
            "",
            f"- **Scope:** `eval_start = {r5['eval_start']}`, `step = {r5['step_months']}m`, "
            f"`n_configs = {r5['n_configs']}`, `n_blocks = {r5['n_blocks']}`, "
            f"`mean_oos_log_active = {_fmt_num(r5['mean_oos_log_active'], 4)}`, "
            f"`share_blocks_beat = {_fmt_num(r5['share_blocks_beat'], 1, pct=True, signed=False)}`.",
            "",
        ]
        if r5["blocks"]:
            b_df = pd.DataFrame(r5["blocks"]).set_index("block_start")
            lines += [frame_md(b_df, digits=4), ""]
    return lines


def _sec_confirm_pblocks(confirm_table: pd.DataFrame, blocks: Sequence[float | str]) -> list[str]:
    tbl = confirm_table.set_index("config")
    labels = [_blk_label(b) for b in blocks]
    lines = ["## Per-Block Output Bootstrap p-values (Confirm)", ""]
    for tag, label in (("B1", "B1 = KF VW Market"), ("B2", "B2 = KF BIG LoBM")):
        cols: dict[str, Any] = {}
        for h in (60, 84):
            cols[f"C{h}_mo"] = tbl[f"C{h}_mean_{tag}"].map(lambda v: _fmt_num(v, 4))
            if f"pw_block_C{h}_{tag}" in tbl.columns:
                cols[f"pw{h}"] = tbl[f"pw_block_C{h}_{tag}"].map(lambda v: _fmt_num(v, 1))
            for lbl in labels:
                cols[f"p{h}_{lbl}"] = tbl[f"p_C{h}_{lbl}_{tag}"].map(lambda v: _fmt_num(v, 4))
        lines += [
            f"### Per-Block p-values vs {label}",
            "",
            frame_md(pd.DataFrame(cols, index=tbl.index), digits=4),
            "",
        ]
    return lines


def _sec_confirm_scorecard_and_flex(
    confirm_table: pd.DataFrame, flex: pd.DataFrame, final_table: pd.DataFrame
) -> list[str]:
    tbl = confirm_table.set_index("config")
    lines = ["## Path Scorecard (Confirm — m = 60 and m = 84)", ""]
    for tag, label in (("B2", "B2 = KF BIG LoBM"), ("B1", "B1 = KF VW Market")):
        for m in (60, 84):
            disp = pd.DataFrame(
                {
                    "med_W": tbl[f"median_w_{m}_{tag}"].map(lambda v: _fmt_num(v, 3)),
                    "p10_W/B": tbl[f"p10_ratio_{m}_{tag}"].map(lambda v: _fmt_num(v, 3)),
                    "P>1.10": tbl[f"p_ratio_gt_110_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 1, pct=True, signed=False)
                    ),
                    "P<0.80": tbl[f"p_ratio_lt_080_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 1, pct=True, signed=False)
                    ),
                    "twrDD_min": tbl[f"twr_maxdd_worst_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 1, pct=True)
                    ),
                    "basis_min": tbl[f"basis_loss_worst_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 1, pct=True)
                    ),
                    "relDD_min": tbl[f"rel_maxdd_worst_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 1, pct=True)
                    ),
                    "trail_max": tbl[f"rel_trail_months_worst_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 0)
                    ),
                    "below1_max": tbl[f"rel_below_parity_months_worst_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 0)
                    ),
                    "P(rel<0.8)": tbl[f"p_trail_gt_20_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 1, pct=True, signed=False)
                    ),
                    "turn/yr(84m)": tbl[f"turnover_mean_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 1, pct=True, signed=False)
                    ),
                },
                index=tbl.index,
            )
            lines += [f"### Scorecard vs {label} — m = {m}", "", frame_md(disp, digits=3), ""]
    lines += [TURNOVER_NOTE, ""]
    if not flex.empty:
        f_disp = flex.set_index("config")[
            [
                "tau_s_E1",
                "tau_s_E2",
                "tau_s_mean_tau",
                "tau_B_E1",
                "tau_B_E2",
                "tau_B_mean_tau",
                "tau_mkt_E1",
                "tau_mkt_E2",
                "exit_dependent",
            ]
        ]
        lines += [
            "## Flexible Exit (Confirm — Descriptive Only, Same-Date Valuation vs B2)",
            "",
            frame_md(f_disp, digits=4),
            "",
        ]
    if not final_table.empty:
        ft = final_table.set_index("config")
        f_sum = pd.DataFrame(
            {
                "verdict": ft["verdict"],
                "source": ft["source_stage"],
                "r6_pending": ft["r6_pending"],
                "reason": ft["reason"],
            },
            index=ft.index,
        )
        lines += ["## Full Final Verdict Summary (All Configs)", "", frame_md(f_sum, digits=4), ""]
    return lines


def format_confirm_report(
    confirm_table: pd.DataFrame,
    final_table: pd.DataFrame,
    flex: pd.DataFrame,
    r5: Mapping[str, Any] | None,
    carried_payload: Mapping[str, Any],
    meta: dict[str, Any],
    cfg: dict,
) -> str:
    """Assemble spec section 10 confirmation-stage report."""
    if not meta["confirm_data_touched"]:
        return _format_zero_carried_report(final_table, carried_payload, meta)
    title = (
        "# [RE-RUN] Beat-QQQ Procedure Test — Confirmation Stage (`confirm`)"
        if meta["rerun"]
        else "# Beat-QQQ Procedure Test — Confirmation Stage (`confirm`)"
    )
    boot = meta["boot"]
    lines = [
        title,
        "",
        *_rerun_banner(bool(meta["rerun"])),
        "> **เพื่อการศึกษาเชิงทฤษฎีเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน** — "
        "ผลต่อไปนี้คือข้อเท็จจริงและคำตัดสินตามเกณฑ์ที่ล็อกไว้ล่วงหน้า ไม่ใช่การจัดอันดับหรือน้ำหนักเป้าหมายของวันนี้.",
        "",
        "## อ่านก่อนอ้าง (Read Before Quoting)",
        "",
        f"- **Stage:** `confirm` (sealed out-of-sample period `{cfg['confirm']['first_start']}`.."
        f"`{cfg['confirm']['last_start']}`, outcomes through `{cfg['confirm']['outcome_end']}`, "
        f"**{meta['n_cohorts_84']}** 84m-complete cohorts; `K_c = {meta['k_carried']}`, "
        f"`alpha_k = {meta['alpha_k']:.4f}` one-sided).",
        f"- **Spec lock:** `SPEC_BLOB_SHA = {meta['spec_sha']}`.",
        f"- **Run UTC / git:** `{meta['generated_utc']}` | `git_sha = {meta['git_sha']}` | "
        f"`git_dirty = {_dirty_txt(meta.get('git_dirty'))}` | `rerun = {meta['rerun']}`.",
        f"- **Universe & survivorship:** Ken French value-weighted industry portfolios (`KF49`, `KF10`; "
        f"CRSP survivorship-free; pre-1962 NYSE only, pre-1973 no NASDAQ; sleeve fee "
        f"`{float(cfg['er_sleeve']):.2%}/yr`, bench fee `{float(cfg['er_bench']):.2%}/yr`, "
        "per-side costs 50/25/15 bp).",
        "- **Benchmarks:** `B1 = KF VW market` (net of ER), `B2 = KF BIG LoBM` (large growth, net of ER). "
        "C1 and C2 must hold against **BOTH** B1 and B2 at **EVERY** block length.",
        f"- **Bootstrap, placebo & DSR `M`:** `seed = {boot['seed']}`, `M = {carried_payload.get('M')}`, "
        f"`output_B = {boot['output_B']}`, `input_B = {boot['input_B']}`, `placebo_n = {meta['placebo_n']}`, "
        f"block grid = `{boot['blocks']}`. 90% CIs are from whole-month input bootstrap (widest across "
        "blocks) and `n_eff` at longest block.",
        BOOT_SIZE_CAVEAT,
        "- **R6 note:** Any `PASS` here is provisional pending R6 on ETF universe U1 in `--stage etf` "
        "(which can only downgrade `PASS -> UNPROVEN`).",
        "",
        *_sec_provenance(
            {
                "kf_vintage": carried_payload.get("kf_vintage", "unknown"),
                "kf_shas": carried_payload.get("kf_shas", {}),
                "gate_warnings": ["KF vintage SHA-256 verified identical to design stage."],
            }
        ),
        *_sec_confirm_gates(confirm_table),
        *_sec_confirm_bench_tables(confirm_table),
        *_sec_confirm_pblocks(confirm_table, boot["blocks"]),
        *_sec_confirm_r1_r4_r5(confirm_table, r5),
        *_sec_confirm_scorecard_and_flex(confirm_table, flex, final_table),
    ]
    return "\n".join(lines).rstrip() + "\n"


# ---- confirmation stage entry point, persistence & orchestrator ------------------------


def _final_verdicts_from_design(carried_payload: Mapping[str, Any]) -> pd.DataFrame:
    dv = carried_payload.get("design_verdicts", {})
    rows = [
        {
            "config": str(k),
            "verdict": str(info.get("verdict", "UNPROVEN")),
            "source_stage": "design",
            "r6_pending": False,
            "E1_60": info.get("E1_60", np.nan),
            "E2_60": info.get("E2_60", np.nan),
            "E1_84": info.get("E1_84", np.nan),
            "E2_84": info.get("E2_84", np.nan),
            "min_t": info.get("min_t", np.nan),
            "reason": str(info.get("reason", "")),
        }
        for k, info in dv.items()
    ]
    return pd.DataFrame(rows)


def _merge_final_verdicts(
    carried_payload: Mapping[str, Any], confirm_table: pd.DataFrame
) -> pd.DataFrame:
    base = _final_verdicts_from_design(carried_payload)
    if base.empty or confirm_table.empty:
        return confirm_table.copy() if base.empty else base
    by_conf = confirm_table.set_index("config")
    out = base.copy()
    for i, r in out.iterrows():
        k = str(r["config"])
        if k in by_conf.index and k != br.NULL_RULE.name:
            out.loc[i, "verdict"] = str(by_conf.loc[k, "verdict"])
            out.loc[i, "source_stage"] = "confirm"
            out.loc[i, "r6_pending"] = bool(by_conf.loc[k, "r6_pending"])
            out.loc[i, "reason"] = str(by_conf.loc[k, "reason"])
    return out


def _build_confirm_payload(
    final_table: pd.DataFrame,
    confirm_table: pd.DataFrame,
    carried_payload: Mapping[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    verdicts_map = {
        str(r["config"]): {
            "verdict": str(r["verdict"]),
            "reason": str(r["reason"]),
            "r6_pending": bool(r["r6_pending"]),
            "source_stage": str(r["source_stage"]),
        }
        for _, r in final_table.iterrows()
    }
    prov_pass = [k for k, v in verdicts_map.items() if v["verdict"] == "PASS"]
    return _json_safe(
        {
            "spec_sha": meta["spec_sha"],
            "git_sha": meta["git_sha"],
            "generated_utc": meta["generated_utc"],
            "rerun": bool(meta["rerun"]),
            "kf_vintage": carried_payload.get("kf_vintage", "unknown"),
            "kf_shas": carried_payload.get("kf_shas", {}),
            "seed": carried_payload.get("seed"),
            "M": carried_payload.get("M"),
            "carried": list(carried_payload.get("carried", [])),
            "confirm_data_touched": bool(meta["confirm_data_touched"]),
            "provisional_pass": prov_pass,
            "verdicts": verdicts_map,
            "confirm_rows": (
                confirm_table.to_dict(orient="records") if not confirm_table.empty else []
            ),
        }
    )


def _run_confirm_zero_carried(
    cfg: dict,
    carried_payload: Mapping[str, Any],
    boot_cfg: dict,
    *,
    rerun: bool,
    spec_sha: str,
) -> dict[str, Any]:
    """Zero-carried fast path: finalize design verdicts without touching confirmation data."""
    final_table = _final_verdicts_from_design(carried_payload)
    meta: dict[str, Any] = {
        "stage": "confirm",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "spec_sha": spec_sha,
        "rerun": bool(rerun),
        "confirm_data_touched": False,
        "k_carried": 0,
        "alpha_k": float(cfg["alpha"]),
        "n_cohorts_84": 0,
        "boot": boot_cfg,
        "placebo_n": 0,
    }
    empty = pd.DataFrame()
    return {
        "confirm_data_touched": False,
        "carried": [],
        "confirm_table": empty,
        "table": final_table,
        "flex": empty,
        "r5": None,
        "report_md": format_confirm_report(
            empty, final_table, empty, None, carried_payload, meta, cfg
        ),
        "confirm_payload": _build_confirm_payload(final_table, empty, carried_payload, meta),
        "meta": meta,
    }


def run_confirm(
    cfg: dict,
    *,
    carried_payload: Mapping[str, Any],
    kf: kfrench.KFData | None = None,
    closes: Mapping[str, pd.Series] | None = None,
    configs: Mapping[str, sim.Rule] | None = None,
    boot_override: dict[str, Any] | None = None,
    placebo_override: int | None = None,
    run_r5: bool = True,
    r5_configs: Mapping[str, sim.Rule] | None = None,
    r5_eval_start: str = R5_DEFAULT_EVAL_START,
    rerun: bool = False,
    spec_sha: str = SPEC_BLOB_SHA,
) -> dict[str, Any]:
    """Run confirmation stage (pure, no disk writes).

    Zero-carried fast path: when `carried_payload["carried"] == []`, returns final design
    verdicts directly and touches NO confirmation data (`kf` and `closes` are never read).
    """
    carried = [str(k) for k in carried_payload.get("carried", [])]
    boot_cfg = {**cfg["boot"], **(boot_override or {})}
    placebo_n = int(cfg["placebo_n"] if placebo_override is None else placebo_override)
    if not carried:
        return _run_confirm_zero_carried(
            cfg, carried_payload, boot_cfg, rerun=rerun, spec_sha=spec_sha
        )
    if kf is None or closes is None:
        raise ValueError("run_confirm requires `kf` and `closes` when carried configs is non-empty")

    raw_cfgs = br.CONFIGS if configs is None else configs
    confirm_bed = bd.build_confirm_bed(kf, cfg)
    design_bed = bd.build_design_bed(kf, closes, cfg)
    bed_builder = st.make_confirm_bed_builder(kf, cfg)

    res_b2 = sim.simulate(br.NULL_RULE, confirm_bed)
    res_b1 = sim.simulate(_HoldCol("B1_HOLD", col_name="B1"), confirm_bed)
    res_design_b = sim.simulate(br.NULL_RULE, design_bed)

    eval_keys = [br.NULL_RULE.name, *carried]
    seq = np.random.SeedSequence(int(boot_cfg["seed"]))
    c_rows: list[dict[str, Any]] = []
    flex_rows: list[dict[str, Any]] = []
    for key, sub in zip(eval_keys, seq.spawn(len(eval_keys)), strict=True):
        c_rule = br.NULL_RULE if key == br.NULL_RULE.name else _rule_for_confirm(key, raw_cfgs)
        d_rule = br.NULL_RULE if key == br.NULL_RULE.name else raw_cfgs[key]
        row, flx = _eval_confirm_config(
            key,
            c_rule,
            d_rule,
            confirm_bed,
            design_bed,
            res_b1,
            res_b2,
            res_design_b,
            bed_builder,
            carried_payload,
            cfg,
            boot_cfg,
            placebo_n,
            sub,
        )
        c_rows.append(row)
        flex_rows.append(flx)

    confirm_table = confirm_verdicts(pd.DataFrame(c_rows), carried_count=len(carried), cfg=cfg)
    final_table = _merge_final_verdicts(carried_payload, confirm_table)
    flex_df = pd.DataFrame(flex_rows)
    r5 = (
        run_r5_walkforward(
            kf, closes, cfg, configs=r5_configs or raw_cfgs, eval_start=r5_eval_start
        )
        if run_r5
        else None
    )
    meta = {
        "stage": "confirm",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "spec_sha": spec_sha,
        "rerun": bool(rerun),
        "confirm_data_touched": True,
        "k_carried": len(carried),
        "alpha_k": float(cfg["alpha"]) / len(carried),
        "n_cohorts_84": len(confirm_bed.starts),
        "boot": boot_cfg,
        "placebo_n": placebo_n,
    }
    return {
        "confirm_data_touched": True,
        "carried": carried,
        "confirm_table": confirm_table,
        "table": final_table,
        "flex": flex_df,
        "r5": r5,
        "report_md": format_confirm_report(
            confirm_table, final_table, flex_df, r5, carried_payload, meta, cfg
        ),
        "confirm_payload": _build_confirm_payload(
            final_table, confirm_table, carried_payload, meta
        ),
        "meta": meta,
    }


def write_confirm_outputs(
    res: Mapping[str, Any],
    *,
    stem: Path,
    confirm_json_path: Path | None = CONFIRM_PATH,
    trials_path: Path | None = TRIALS_PATH,
    as_of: str | None = None,
    rerun: bool = False,
) -> None:
    """Persist confirmation `.md`, `.csv`, `.csv.meta.json`, `beat_qqq_confirm.json` & ledger row."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    csv_df = res["confirm_table"] if res["confirm_data_touched"] else res["table"]
    csv_df.to_csv(csv_path, index=False)
    stem.with_suffix(".md").write_text(str(res["report_md"]))

    meta = res["meta"]
    payload = res["confirm_payload"]
    sidecar = runmeta.run_meta(
        as_of=as_of,
        stage="confirm",
        spec_sha=meta["spec_sha"],
        rerun=bool(meta["rerun"]),
        kf_vintage=payload["kf_vintage"],
        kf_shas=payload["kf_shas"],
        seed=payload["seed"],
        M=payload["M"],
        carried=list(res["carried"]),
        confirm_data_touched=bool(res["confirm_data_touched"]),
        provisional_pass=list(payload["provisional_pass"]),
        n_cohorts_84=int(meta["n_cohorts_84"]),
    )
    runmeta.write_sidecar(csv_path, sidecar)

    if confirm_json_path is not None:
        cp = Path(confirm_json_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    if trials_path is not None:
        note = (
            "carried=" + ",".join(res["carried"])
            if res["carried"]
            else "carried=NONE; confirm_data_untouched"
        )
        if payload["provisional_pass"]:
            note += "; prov_pass=" + ",".join(payload["provisional_pass"])
        append_trial(
            Path(trials_path),
            stage="confirm",
            configs=int(meta["k_carried"]),
            spec_sha=str(meta["spec_sha"]),
            git_sha=str(meta["git_sha"]),
            git_dirty=meta.get("git_dirty"),
            rerun=bool(rerun or meta["rerun"]),
            notes=note,
        )


def _load_design_closes(as_of: str | None = None) -> dict[str, pd.Series]:
    import collect

    px = collect._download(["^NDX", "^IXIC", "QQQ"], "max")
    closes = collect.completed_closes(px, as_of)
    missing = [t for t in ("^NDX", "^IXIC", "QQQ") if t not in closes]
    if missing:
        raise bd.DataGateError(f"missing Yahoo close series for: {', '.join(missing)}")
    return closes


def _load_hashed_vintage(vdir: Path | None, carried_payload: Mapping[str, Any]) -> kfrench.KFData:
    """Load `vdir` (default `latest_vintage()`) after checking its sha256s equal the design's."""
    path = vdir if vdir is not None else kfrench.latest_vintage()
    if dict(kfrench.sha256s(path)) != dict(carried_payload.get("kf_shas") or {}):
        raise RuntimeError(
            f"Ken French vintage {path} sha256 differs from the design stage's kf_shas: "
            "refusing to load it for the confirmation"
        )
    return kfrench.load(path)


def execute_confirm(
    cfg: dict,
    *,
    spec_path: Path = SPEC_PATH,
    lock_globs: Sequence[str] = LOCK_GLOBS,
    repo_root: Path | None = None,
    expected_spec_sha: str = SPEC_BLOB_SHA,
    carried_path: Path = CARRIED_PATH,
    trials_path: Path = TRIALS_PATH,
    confirm_json_path: Path | None = CONFIRM_PATH,
    stem: Path | None = None,
    rerun: bool = False,
    download: bool = False,
    as_of: str | None = None,
    kf_shas_override: Mapping[str, str] | None = None,
    kf_override: kfrench.KFData | None = None,
    closes_override: Mapping[str, pd.Series] | None = None,
    boot_override: dict[str, Any] | None = None,
    placebo_override: int | None = None,
) -> dict[str, Any]:
    """Locked 7-step `--stage confirm` pipeline (spec lock -> carried/SHA -> rerun -> run -> write).

    `download` is refused (finding SEAL-3): the spec downloads the vintage once, at design, and
    a fresh directory would become `latest_vintage()` for every later run. The vintage that is
    loaded is always hashed against the carried JSON's `kf_shas`, even with `kf_shas_override`.
    """
    if download:
        raise RuntimeError(
            "--download is not allowed with --stage confirm: confirm must read the design "
            "stage's Ken French vintage, never download a new one"
        )
    check_spec_lock(
        spec_path, lock_globs=lock_globs, repo_root=repo_root, expected_sha=expected_spec_sha
    )
    vdir: Path | None = None
    if kf_shas_override is not None:
        current_shas = dict(kf_shas_override)
    else:
        vdir = kfrench.latest_vintage()
        current_shas = kfrench.sha256s(vdir)

    carried_payload = validate_carried_json(
        carried_path, expected_kf_shas=current_shas, expected_spec_sha=expected_spec_sha
    )
    is_rerun = check_confirm_rerun(trials_path, rerun=rerun)

    carried = carried_payload.get("carried", [])
    kf: kfrench.KFData | None = None
    closes: Mapping[str, pd.Series] | None = None
    if carried:
        kf = kf_override if kf_override is not None else _load_hashed_vintage(vdir, carried_payload)
        closes = closes_override if closes_override is not None else _load_design_closes(as_of)

    res = run_confirm(
        cfg,
        carried_payload=carried_payload,
        kf=kf,
        closes=closes,
        boot_override=boot_override,
        placebo_override=placebo_override,
        rerun=is_rerun,
        spec_sha=expected_spec_sha,
    )
    out_stem = Path(stem or _ROOT / "data" / "beat_qqq_test_confirm")
    write_confirm_outputs(
        res,
        stem=out_stem,
        confirm_json_path=confirm_json_path,
        trials_path=trials_path,
        as_of=as_of,
        rerun=is_rerun,
    )
    return res


# ---- Part B: ETF stage (spec §§8 R6, 9, 10) --------------------------------------------


@dataclass(frozen=True, eq=False)
class NamedPortfolioRule:
    """Fixed-sleeve named hypothesis (H1-H4) running through A17's RepoSleeves machinery."""

    name: str
    weights: Mapping[str, float]
    mode: str = "deep_dip"
    band: float = 0.05
    dip_dd: float = -0.25
    cap: float | None = None
    universe: str = "named"
    min_firms: int = field(default_factory=br._min_firms)
    _inner: br.RepoSleeves = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in NAMED_MODES:
            raise ValueError(f"{self.name}: mode {self.mode!r}, expected one of {NAMED_MODES}")
        w = {str(k): float(v) for k, v in self.weights.items()}
        if not w or any(not (math.isfinite(v) and v > 0.0) for v in w.values()):
            raise ValueError(f"{self.name}: weights must be non-empty positive numbers")
        object.__setattr__(self, "weights", MappingProxyType(w))
        inner_mode = "deep_dip" if self.mode == "drift" else self.mode
        object.__setattr__(
            self,
            "_inner",
            br.RepoSleeves(
                name=self.name,
                mode=inner_mode,
                band=self.band,
                dip_dd=self.dip_dd,
                cap=self.cap,
                fixed=self.weights,
                universe=self.universe,
                min_firms=self.min_firms,
            ),
        )

    @property
    def path_dependent(self) -> bool:
        return True

    @property
    def lookback(self) -> int:
        return 12

    def decide(
        self, t: int, bed: bd.Bed, held: np.ndarray, age: np.ndarray, t0: np.ndarray, memo: dict
    ) -> sim.Decision:
        if self.mode == "drift":
            base = self._inner.sleeve_weights(t, bed, t0, memo)
            w, _ = self._inner.targets(t, bed, base, None, None)
            return sim.Decision(contrib=w)
        return self._inner.decide(t, bed, held, age, t0, memo)


def _rule_for_etf(rule: sim.Rule) -> sim.Rule:
    """Adapt a locked procedure for Part B (spec appendix ก: A18 sends flagged sleeves to B)."""
    if isinstance(rule, br.RunupExit):
        return dataclasses.replace(rule, dest="B")
    return rule


def _named_rules_from_cfg(cfg: dict) -> dict[str, NamedPortfolioRule]:
    out: dict[str, NamedPortfolioRule] = {}
    for name, spec in cfg.get("named", {}).items():
        out[str(name)] = NamedPortfolioRule(
            name=str(name),
            weights=dict(spec["weights"]),
            mode=str(spec["mode"]),
        )
    return out


def apply_r6_downgrade(
    confirm_payload: Mapping[str, Any],
    u1_metrics: Mapping[str, Mapping[str, float]],
    not_translatable_cfgs: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Apply spec §8 R6: U1 at 15 bp can ONLY downgrade provisional PASS -> UNPROVEN.

    Never upgrades FAIL or UNPROVEN to PASS. Requires finite E1 >= 0 and E2 >= 0 at both
    m = 60 and m = 84 on U1 for a provisional PASS to stand. A config in
    `not_translatable_cfgs` (finding ETF-4) never ran on ETFs: its R6 status is N/A with
    that reason, and a provisional PASS becomes UNPROVEN because R6 cannot be met, never
    "failed on U1".
    """
    untranslatable = dict(not_translatable_cfgs or {})
    rows: list[dict[str, Any]] = []
    for key, info in confirm_payload.get("verdicts", {}).items():
        prior = str(info.get("verdict", "UNPROVEN"))
        prior_reason = str(info.get("reason", ""))
        src = str(info.get("source_stage", ""))
        m = u1_metrics.get(str(key))
        vals = {
            c: _to_float(m.get(c)) if m is not None else float("nan")
            for c in ("E1_60", "E2_60", "E1_84", "E2_84")
        }
        r6_ok = m is not None and all(math.isfinite(v) and v >= 0.0 for v in vals.values())
        if prior == "REF":
            r6_status, final_v, reason = "N/A", "REF", prior_reason
        elif str(key) in untranslatable:
            why = untranslatable[str(key)]
            r6_status = "N/A"
            if prior == "PASS":
                final_v = "UNPROVEN"
                reason = f"R6 N/A: not translatable to ETFs ({why}); PASS cannot be confirmed on U1"
            else:
                final_v = prior
                reason = f"{prior_reason}; R6 N/A: not translatable to ETFs ({why})"
        elif prior == "PASS":
            if r6_ok:
                r6_status, final_v = "PASS", "PASS"
                reason = f"{prior_reason}; R6 PASS on U1 (15 bp)"
            else:
                r6_status = "MISSING" if m is None else "FAIL"
                final_v = "UNPROVEN"
                detail = "missing U1 metrics" if m is None else "failed E1>=0 & E2>=0 on U1"
                reason = f"downgraded PASS -> UNPROVEN by R6 ({detail})"
        else:
            r6_status = "N/A"
            final_v = prior
            reason = prior_reason
        rows.append(
            {
                "config": str(key),
                "prior_verdict": prior,
                "source_stage": src,
                "U1_E1_60": vals["E1_60"],
                "U1_E2_60": vals["E2_60"],
                "U1_E1_84": vals["E1_84"],
                "U1_E2_84": vals["E2_84"],
                "r6_status": r6_status,
                "final_verdict": final_v,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def _apply_mem_level_drag(
    mem_level: pd.Series, drag_annual: float, swap_spread: float
) -> pd.Series:
    """Convert a MEM level series into a stressed level series with annual drag + swap spread."""
    lv = bd._strip_tz_series(mem_level)
    r = lv.pct_change()
    r_adj = bd.apply_mem_drag(r, drag_annual=drag_annual, swap_spread=swap_spread)
    r_adj.iloc[0] = 0.0
    return (1.0 + r_adj.fillna(0.0)).cumprod().rename("MEM")


def _deepest_dd_ages(bed: bd.Bed, starts: np.ndarray, dd_hz: int, asset_col: int) -> np.ndarray:
    """Age in 1..dd_hz-1 at which `asset_col` hits its deepest peak-to-trough DD per cohort."""
    if dd_hz < 2:
        raise ValueError(f"dd_horizon must be >= 2, got {dd_hz}")
    lv = bed.panel.me_level[:, asset_col]
    out = np.empty(len(starts), dtype=int)
    for i, s in enumerate(starts):
        seg = lv[int(s) : int(s) + dd_hz]
        peak = np.maximum.accumulate(np.where(np.isfinite(seg), seg, -np.inf))
        with np.errstate(invalid="ignore", divide="ignore"):
            dd = np.where((peak > 0.0) & np.isfinite(seg), seg / peak - 1.0, 0.0)
        out[i] = 1 + int(np.argmin(dd[1:dd_hz]))
    return out


def _closure_rules(
    rule: NamedPortfolioRule, to_ticker: str
) -> tuple[NamedPortfolioRule | None, NamedPortfolioRule]:
    """Build interim (non-MEM sleeves during cash month) and post-closure (MEM -> `to_ticker`)."""
    rem = {k: float(v) for k, v in rule.weights.items() if k != "MEM"}
    interim: NamedPortfolioRule | None = None
    if rem:
        tot = sum(rem.values())
        interim_w = {k: v / tot for k, v in rem.items()}
        interim_mode = "drift" if len(interim_w) == 1 else rule.mode
        interim = NamedPortfolioRule(
            f"{rule.name}_interim",
            weights=interim_w,
            mode=interim_mode,
            band=rule.band,
            dip_dd=rule.dip_dd,
            cap=rule.cap,
            min_firms=rule.min_firms,
        )
    merged = dict(rem)
    merged[to_ticker] = merged.get(to_ticker, 0.0) + float(rule.weights["MEM"])
    post_mode = "drift" if len(merged) == 1 else rule.mode
    post = NamedPortfolioRule(
        f"{rule.name}_post",
        weights=merged,
        mode=post_mode,
        band=rule.band,
        dip_dd=rule.dip_dd,
        cap=rule.cap,
        min_firms=rule.min_firms,
    )
    return interim, post


def _apply_subrule(
    sub_rule: NamedPortfolioRule,
    t: int,
    bed: bd.Bed,
    h: np.ndarray,
    c: np.ndarray,
    age: np.ndarray,
    t0: np.ndarray,
    k_t: float,
    memo: dict,
) -> tuple[np.ndarray, np.ndarray]:
    memo[sim.CASH_KEY] = c.copy()
    dec = sub_rule.decide(t, bed, h.copy(), age, t0.copy(), memo)
    return sim._apply(dec, h, c, k_t, f"{sub_rule.name} at row {t}")


def _finalize_sim_result(
    wealth: np.ndarray,
    base: np.ndarray,
    sold: np.ndarray,
    starts: np.ndarray,
    n_excluded: int,
    hz: int,
) -> sim.SimResult:
    nan = np.full_like(base, np.nan)
    cohort_ret = np.divide(wealth[:, 1:], base, out=nan, where=base > 0) - 1.0
    share = np.divide(sold, base, out=np.zeros_like(base), where=base > 0)
    turnover = share.sum(axis=1) * sim.MONTHS_PER_YEAR / hz
    return sim.SimResult(wealth, cohort_ret, turnover, starts.copy(), n_excluded)


def _closure_park_step(
    interim: NamedPortfolioRule | None,
    t: int,
    bed: bd.Bed,
    h_sub: np.ndarray,
    c_sub: np.ndarray,
    age_sub: np.ndarray,
    t0_sub: np.ndarray,
    p_cash: np.ndarray,
    k_t: float,
    rf: int,
    m_int: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run interim sleeves while keeping `p_cash` parked in RF (or park new cash if H1)."""
    if interim is not None:
        nb, s_int = _apply_subrule(interim, t, bed, h_sub, c_sub, age_sub, t0_sub, k_t, m_int)
        nb[:, rf] += p_cash
        return nb, s_int, p_cash
    nb = h_sub.copy()
    p_out = p_cash + c_sub
    nb[:, rf] += p_out
    return nb, np.zeros(len(age_sub)), p_out


def _closure_step_groups(
    t: int,
    bed: bd.Bed,
    h: np.ndarray,
    c: np.ndarray,
    age: np.ndarray,
    t0: np.ndarray,
    c_age: np.ndarray,
    parked: np.ndarray,
    k_t: float,
    *,
    rule: NamedPortfolioRule,
    interim: NamedPortfolioRule | None,
    post: NamedPortfolioRule,
    mem_col: int,
    to_col: int,
    rf: int,
    cash_months: int,
    memos: tuple[dict, dict, dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute one month of closure mechanics across pre / close / wait / reinvest / post rows."""
    new, sold, new_parked = np.zeros_like(h), np.zeros(len(age)), parked.copy()
    m_pre, m_int, m_post = memos

    pre = age < c_age
    if pre.any():
        new[pre], sold[pre] = _apply_subrule(
            rule, t, bed, h[pre], c[pre], age[pre], t0[pre], k_t, m_pre
        )

    closing = age == c_age
    if closing.any():
        h_c = h[closing].copy()
        h_mem = h_c[:, mem_col].copy()
        h_c[:, mem_col] = 0.0
        nb, s_int, p_out = _closure_park_step(
            interim,
            t,
            bed,
            h_c,
            c[closing],
            age[closing],
            t0[closing],
            h_mem * (1.0 - k_t),
            k_t,
            rf,
            m_int,
        )
        new[closing], sold[closing], new_parked[closing] = nb, h_mem + s_int, p_out

    waiting = (age > c_age) & (age < c_age + cash_months)
    if waiting.any():
        h_w = h[waiting].copy()
        h_w[:, rf] = np.clip(h_w[:, rf] - parked[waiting], 0.0, None)
        nb, s_w, p_out = _closure_park_step(
            interim,
            t,
            bed,
            h_w,
            c[waiting],
            age[waiting],
            t0[waiting],
            parked[waiting].copy(),
            k_t,
            rf,
            m_int,
        )
        new[waiting], sold[waiting], new_parked[waiting] = nb, s_w, p_out

    reinv = age == c_age + cash_months
    if reinv.any():
        h_r = h[reinv].copy()
        p_r = parked[reinv]
        h_r[:, rf] = np.clip(h_r[:, rf] - p_r, 0.0, None)
        h_r[:, to_col] += p_r * (1.0 - k_t)
        new[reinv], sold[reinv] = _apply_subrule(
            post, t, bed, h_r, c[reinv], age[reinv], t0[reinv], k_t, m_post
        )
        new_parked[reinv] = 0.0

    after = age > c_age + cash_months
    if after.any():
        new[after], sold[after] = _apply_subrule(
            post, t, bed, h[after], c[after], age[after], t0[after], k_t, m_post
        )
    return new, sold, new_parked


def simulate_closure(
    rule: NamedPortfolioRule,
    bed: bd.Bed,
    cfg: dict,
    *,
    starts: np.ndarray | None = None,
    cost_mult: float = 1.0,
    contrib: np.ndarray | None = None,
    dd_horizon: int | None = None,
) -> tuple[sim.SimResult, np.ndarray]:
    """Simulate DRAM fund closure: sell MEM at deepest DD month in 1..dd_horizon-1 (1-side k),
    park in RF for `cash_months`, then reinvest into `to` (SMH, 1-side k) and merge weights."""
    hz = sim.horizon(cfg)
    dd_hz = hz if dd_horizon is None else int(dd_horizon)
    if not 2 <= dd_hz <= hz:
        raise ValueError(f"dd_horizon must be in 2..{hz}, got {dd_hz}")
    s_in, keep = sim._kept_starts(bed, starts, hz)
    s = s_in[keep]
    if "MEM" not in rule.weights or "MEM" not in bed.panel.assets:
        res = sim.simulate(rule, bed, starts=starts, cost_mult=cost_mult, contrib=contrib)
        return res, np.full(len(res.starts), -1, dtype=int)

    close_cfg = cfg["dram_stress"]["closure"]
    to_ticker, cash_months = str(close_cfg["to"]), int(close_cfg["cash_months"])
    if cash_months < 1 or to_ticker not in bed.panel.assets:
        raise ValueError(f"invalid closure config: to={to_ticker!r}, cash_months={cash_months}")

    cash = sim._cash(contrib, keep, hz)
    ret = bed.panel.month_ret
    k = np.asarray(bed.costs, dtype=float) * float(cost_mult)
    sim._check_rows(bed, ret, k, int(s.min()), int(s.max()) + hz - 1)

    mem_col, to_col, rf = (
        bed.panel.assets.index("MEM"),
        bed.panel.assets.index(to_ticker),
        bed.col["RF"],
    )
    c_ages = _deepest_dd_ages(bed, s, dd_hz, mem_col)
    interim, post = _closure_rules(rule, to_ticker)

    n_c, n_a = len(s), ret.shape[1]
    hold, parked = np.zeros((n_c, n_a)), np.zeros(n_c)
    wealth, base, sold = np.zeros((n_c, hz + 1)), np.zeros((n_c, hz)), np.zeros((n_c, hz))
    memos: tuple[dict, dict, dict] = ({}, {}, {})
    for t in range(int(s.min()), int(s.max()) + hz):
        idx = np.flatnonzero((s <= t) & (t < s + hz))
        if not len(idx):
            continue
        age = t - s[idx]
        h = sim._to_rf(hold[idx], ret[t], rf)
        c = cash[idx, age]
        new, s_step, p_step = _closure_step_groups(
            t,
            bed,
            h,
            c,
            age,
            s[idx],
            c_ages[idx],
            parked[idx],
            float(k[t]),
            rule=rule,
            interim=interim,
            post=post,
            mem_col=mem_col,
            to_col=to_col,
            rf=rf,
            cash_months=cash_months,
            memos=memos,
        )
        new = sim._to_rf(new, ret[t], rf)
        pre_v = h.sum(axis=1)
        wealth[idx, age] = np.where(age == 0, new.sum(axis=1), pre_v)
        base[idx, age], sold[idx, age] = pre_v + c, s_step
        hold[idx] = new * (1.0 + np.nan_to_num(ret[t]))
        parked[idx] = p_step * (1.0 + float(ret[t, rf]))
    wealth[:, hz] = hold.sum(axis=1)
    return _finalize_sim_result(wealth, base, sold, s, int((~keep).sum()), hz), c_ages


def build_contribution_shock(
    bed: bd.Bed,
    starts: np.ndarray,
    cfg: dict,
    *,
    kind: str,
    months: int,
    cut_frac: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-cohort contribution shock schedules (sum to 1) & trigger ages (-1 if none).

    Triggers at the first month-end inside a cohort's contribution phase where the broad
    market `M` is <= `dd_trigger` (-30%) below its 365-day high (cohorts starting mid-crash
    trigger immediately at age 0); lump at age 0 stays intact, and missed DCA months are
    never caught up.
    """
    if kind not in ("pause", "cut"):
        raise ValueError(f"kind must be 'pause' or 'cut', got {kind!r}")
    hz, n_contrib, lump = sim.horizon(cfg), int(cfg["months_contrib"]), float(cfg["lump"])
    dca = (1.0 - lump) / n_contrib
    trigger = float(cfg.get("contrib_shock", {}).get("dd_trigger", -0.30))
    m_col = bed.col["M"]
    with np.errstate(invalid="ignore", divide="ignore"):
        dd = bed.panel.me_level[:, m_col] / bed.panel.hi365[:, m_col] - 1.0
    below = np.isfinite(dd) & (dd <= trigger)

    s_arr = np.asarray(starts, dtype=int)
    sched = np.zeros((len(s_arr), hz), dtype=float)
    hits = np.full(len(s_arr), -1, dtype=int)
    for i, s in enumerate(s_arr):
        found = np.flatnonzero(below[int(s) : min(int(s) + n_contrib, len(below))])
        dca_vec = np.zeros(hz, dtype=float)
        dca_vec[:n_contrib] = dca
        if len(found):
            hit = int(found[0])
            hits[i] = hit
            end_a = min(hit + int(months), n_contrib)
            dca_vec[hit:end_a] = (
                0.0 if kind == "pause" else dca_vec[hit:end_a] * (1.0 - float(cut_frac))
            )
        dca_vec[0] += lump
        sched[i] = dca_vec / float(dca_vec.sum())
    return sched, hits


def _abandon_trigger_ages(res_disc: sim.SimResult, res_b: sim.SimResult, cfg: dict) -> np.ndarray:
    """First age in 1..H-1 where W_k/W_B <= rel_wealth_max or TWR DD <= twr_dd_max (-1 else)."""
    ab_cfg = cfg.get("abandonment", {})
    rel_max = float(ab_cfg.get("rel_wealth_max", 0.75))
    dd_max = float(ab_cfg.get("twr_dd_max", -0.50))
    n_c, hz = res_disc.cohort_ret.shape
    ages = np.full(n_c, -1, dtype=int)
    for i in range(n_c):
        rel = res_disc.wealth[i, 1:hz] / res_b.wealth[i, 1:hz]
        twr = np.cumprod(np.r_[1.0, 1.0 + res_disc.cohort_ret[i, : hz - 1]])
        twr_dd = (twr / np.maximum.accumulate(twr) - 1.0)[1:]
        hit = np.flatnonzero((rel <= rel_max) | (twr_dd <= dd_max))
        if len(hit):
            ages[i] = int(hit[0]) + 1
    return ages


def simulate_abandonment(
    rule: sim.Rule,
    bed: bd.Bed,
    res_b: sim.SimResult,
    cfg: dict,
    *,
    starts: np.ndarray | None = None,
    cost_mult: float = 1.0,
    contrib: np.ndarray | None = None,
) -> tuple[sim.SimResult, np.ndarray]:
    """Switch 100% into QQQ (`B`) once at first age with W_k/W_B <= 0.75 or TWR DD <= -50%."""
    res_disc = sim.simulate(rule, bed, starts=starts, cost_mult=cost_mult, contrib=contrib)
    if not np.array_equal(res_disc.starts, res_b.starts):
        raise ValueError("simulate_abandonment: res_b starts do not match kept starts")
    ab_ages = _abandon_trigger_ages(res_disc, res_b, cfg)
    if (ab_ages < 0).all():
        return res_disc, ab_ages

    hz = sim.horizon(cfg)
    s_in, keep = sim._kept_starts(bed, starts, hz)
    s, cash = s_in[keep], sim._cash(contrib, keep, hz)
    ret = bed.panel.month_ret
    k = np.asarray(bed.costs, dtype=float) * float(cost_mult)
    sim._check_rows(bed, ret, k, int(s.min()), int(s.max()) + hz - 1)

    n_c, n_a = len(s), ret.shape[1]
    rf, b_col = bed.col["RF"], bed.col["B"]
    e_b = np.eye(1, n_a, b_col)[0]
    hold = np.zeros((n_c, n_a))
    wealth, base, sold = np.zeros((n_c, hz + 1)), np.zeros((n_c, hz)), np.zeros((n_c, hz))
    inner_decide = (
        sim._full_decide(rule, bed)
        if rule.path_dependent
        else sim._Unit(rule, bed, int(s.min()), k, ret).decide
    )
    for t in range(int(s.min()), int(s.max()) + hz):
        idx = np.flatnonzero((s <= t) & (t < s + hz))
        if not len(idx):
            continue
        age = t - s[idx]
        h, c, k_t = sim._to_rf(hold[idx], ret[t], rf), cash[idx, age], float(k[t])
        switched = (ab_ages[idx] >= 0) & (age >= ab_ages[idx])
        active = ~switched
        new, s_step = np.empty_like(h), np.zeros(len(idx))
        if active.any():
            dec_a = inner_decide(t, h[active], age[active], s[idx[active]], c[active])
            new[active], s_step[active] = sim._apply(
                dec_a, h[active], c[active], k_t, f"{rule.name} at row {t}"
            )
        if switched.any():
            tgt_b = np.tile(e_b, (int(switched.sum()), 1))
            new[switched], s_step[switched] = sim._rebalance(h[switched], c[switched], tgt_b, k_t)
        new = sim._to_rf(new, ret[t], rf)
        pre_v = h.sum(axis=1)
        wealth[idx, age] = np.where(age == 0, new.sum(axis=1), pre_v)
        base[idx, age], sold[idx, age] = pre_v + c, s_step
        hold[idx] = new * (1.0 + np.nan_to_num(ret[t]))
    wealth[:, hz] = hold.sum(axis=1)
    return _finalize_sim_result(wealth, base, sold, s, int((~keep).sum()), hz), ab_ages


def _align_fx_month_ends(dexthus: pd.Series, month_ends: pd.DatetimeIndex) -> np.ndarray:
    """Align FRED DEXTHUS (THB per USD) to `month_ends` via forward-fill (no look-ahead)."""
    fx = bd._strip_tz_series(dexthus)
    if fx.empty or bool((fx <= 0.0).any()):
        raise ValueError("dexthus must be non-empty and strictly positive")
    me = pd.DatetimeIndex(month_ends)
    aligned = fx.reindex(me.union(fx.index)).ffill().reindex(me)
    if aligned.isna().any():
        aligned = aligned.bfill()
    return aligned.to_numpy(dtype=float)


def thb_contrib_schedule(
    bed: bd.Bed, starts: np.ndarray, dexthus: pd.Series, cfg: dict
) -> np.ndarray:
    """Fixed-THB contribution schedule converted to USD at month-end FRED DEXTHUS (len(s) x H)."""
    fx_me = _align_fx_month_ends(dexthus, bed.panel.month_ends)
    base = sim.cash_schedule(cfg)
    s = np.asarray(starts, dtype=int)
    hz = len(base)
    out = np.zeros((len(s), hz), dtype=float)
    for i, s0 in enumerate(s):
        out[i] = base / fx_me[int(s0) : int(s0) + hz]
    return out


# ---- fast whole-month ETF input bootstrap builder & vectorized named sim ---------------


def _col_var_no_warn(block: np.ndarray) -> np.ndarray:
    """Per-column sample variance (ddof=1) returning NaN where < 2 finite rows (no warnings)."""
    valid = np.isfinite(block)
    n = valid.sum(axis=0)
    vals = np.where(valid, block, 0.0)
    mean = np.divide(vals.sum(axis=0), n, out=np.zeros(block.shape[1]), where=n > 0)
    ss = np.where(valid, (block - mean) ** 2, 0.0).sum(axis=0)
    return np.divide(ss, n - 1.0, out=np.full(block.shape[1], np.nan), where=n > 1)


def _rolling_vol182_from_rv(rv_month: np.ndarray) -> np.ndarray:
    """6-month trailing mean monthly variance -> annualized vol (no empty-slice warnings)."""
    m_n, k_n = rv_month.shape
    out = np.full((m_n, k_n), np.nan)
    for t in range(m_n):
        seg = rv_month[max(0, t - 5) : t + 1]
        ok = np.isfinite(seg)
        cnt = ok.sum(axis=0)
        tot = np.where(ok, seg, 0.0).sum(axis=0)
        mean_v = np.divide(tot, cnt, out=np.full(k_n, np.nan), where=cnt > 0)
        out[t] = np.sqrt(np.clip(mean_v, 0.0, None) * 252.0)
    return out


class EtfBedBuilder:
    """Fast whole-month numpy resampling builder for ETF-stage input bootstrap (spec §§5, 7)."""

    def __init__(
        self,
        bed: bd.Bed,
        cols: Sequence[str],
        starts: np.ndarray,
        cfg: dict,
        *,
        universe_map: str = "u1",
    ) -> None:
        p = bed.panel
        if p.daily_ret is None or p.me_day_pos is None or p.fills is None:
            raise ValueError("EtfBedBuilder requires a full SignalPanel with daily returns")
        self.cfg = cfg
        self.assets = tuple(cols)
        col_idx = np.array([p.assets.index(c) for c in cols], dtype=int)
        self.col = {n: self.assets.index(n) for n in ("B", "M", "RF")}
        u_names = {
            u: [p.assets[j] for j in idxs if p.assets[j] in self.assets]
            for u, idxs in bed.universes.items()
        }
        self.universes = {
            u: np.array([self.assets.index(n) for n in ns], dtype=int) for u, ns in u_names.items()
        }
        if universe_map == "u1":
            self.universes["kf49"] = self.universes["u1"].copy()
            self.universes["kf10"] = self.universes["u1"].copy()

        s0 = int(starts[0])
        lo_m, hi_m = max(1, s0 - 11), int(bed.last_outcome) + 1
        me_pos = p.me_day_pos
        self._donor_daily = [
            p.daily_ret[(int(me_pos[m - 1]) + 1 if m > 0 else 0) : int(me_pos[m]) + 1][
                :, col_idx
            ].copy()
            for m in range(lo_m, hi_m + 1)
        ]
        self._donor_rv_arr = np.vstack([_col_var_no_warn(b) for b in self._donor_daily])
        close_pos = int(me_pos[hi_m]) + 1
        self._close_fill = p.daily_ret[close_pos : close_pos + 1][:, col_idx].copy()
        self.n_donor = len(self._donor_daily)
        self.n_months = self.n_donor + 1
        self._periods = pd.period_range(
            p.month_ends[lo_m].to_period("M") - 1, periods=self.n_months, freq="M"
        )
        self._close_date = pd.DatetimeIndex([(self._periods[-1] + 1).to_timestamp("D")])
        self._date_cache: dict[tuple[pd.Period, int], pd.DatetimeIndex] = {}
        self._cost = float(bed.costs[s0])
        hz = sim.horizon(cfg)
        self._last_out = self.n_months - 2
        self._starts = np.arange(12, self._last_out - hz + 2, dtype=int)

    def _dates(self, period: pd.Period, n: int) -> pd.DatetimeIndex:
        key = (period, n)
        if key not in self._date_cache:
            self._date_cache[key] = st._month_dates(period, n)
        return self._date_cache[key]

    def _levels_and_returns(
        self, order: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute daily_r, lens, me_pos, me_level, fill_level, month_ret, hi365 in numpy."""
        parts = [self._donor_daily[int(d)] for d in order]
        lens = np.array([len(b) for b in parts], dtype=int)
        day_ends = np.cumsum(lens)
        day_starts = np.concatenate(([0], day_ends[:-1]))
        me_pos = day_ends - 1
        parts.append(self._close_fill)
        daily_r = np.vstack(parts)

        valid = np.isfinite(daily_r)
        lv = np.cumprod(1.0 + np.where(valid, daily_r, 0.0), axis=0)
        seen = np.maximum.accumulate(valid, axis=0)
        lv = np.where(seen, lv, np.nan)

        me_level = lv[me_pos]
        fill_level = lv[me_pos + 1]
        month_ret = np.full_like(me_level, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            month_ret[:-1] = fill_level[1:] / fill_level[:-1] - 1.0
        cum_v = valid.cumsum(axis=0)
        month_ret[:-1][(cum_v[me_pos[1:] + 1] - cum_v[me_pos[:-1] + 1]) == 0] = np.nan

        lv_safe = np.where(np.isfinite(lv[:-1]), lv[:-1], -np.inf)
        m_max = np.maximum.reduceat(lv_safe, day_starts, axis=0)
        hi365 = np.empty_like(me_level)
        for t in range(len(order)):
            mx = m_max[max(0, t - 11) : t + 1].max(axis=0)
            hi365[t] = np.where(np.isfinite(mx), mx, np.nan)
        return daily_r, lens, me_pos, me_level, fill_level, month_ret, hi365

    def draw_arrays(self, month_order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast numpy-only (month_ret, dd = me_level / hi365 - 1) for vectorized named boot."""
        order = np.asarray(month_order, dtype=int) % self.n_donor
        _, _, _, me_level, _, month_ret, hi365 = self._levels_and_returns(order)
        with np.errstate(invalid="ignore", divide="ignore"):
            dd = me_level / hi365 - 1.0
        return month_ret, dd

    def __call__(self, month_order: np.ndarray) -> bd.Bed:
        order = np.asarray(month_order, dtype=int) % self.n_donor
        m_n, k_n = len(order), len(self.assets)
        daily_r, lens, me_pos, me_level, fill_level, month_ret, hi365 = self._levels_and_returns(
            order
        )
        valid = np.isfinite(daily_r)
        seen = np.maximum.accumulate(valid, axis=0)
        alive = np.isfinite(me_level) & valid[me_pos]
        gap = (~valid & seen).cumsum(axis=0)[me_pos]
        month_ok = np.zeros_like(alive)
        month_ok[1:] = alive[1:] & np.isfinite(me_level[:-1]) & (gap[1:] == gap[:-1])

        rv_month = self._donor_rv_arr[order]
        vol182 = _rolling_vol182_from_rv(rv_month)
        date_parts = [self._dates(self._periods[k], int(lens[k])) for k in range(m_n)]
        date_parts.append(self._close_date)
        days = pd.DatetimeIndex(np.concatenate(date_parts))
        panel = bd.SignalPanel(
            assets=self.assets,
            month_ends=days[me_pos],
            fill_level=fill_level,
            month_ret=month_ret,
            me_level=me_level,
            hi365=hi365,
            rv_month=rv_month,
            vol182=vol182,
            firms=np.full((m_n, k_n), np.inf),
            alive=alive,
            month_ok=month_ok,
            fills=days[me_pos + 1],
            daily_ret=daily_r,
            days=days,
            me_day_pos=me_pos,
            size=np.full((m_n, k_n), np.nan),
        )
        return bd.Bed(
            panel=panel,
            universes=self.universes,
            col=self.col,
            benchmarks=("B",),
            costs=np.full(m_n, self._cost),
            starts=self._starts,
            last_outcome=self._last_out,
        )


def _sim_bench_fast(
    month_ret: np.ndarray,
    b_col: int,
    row_idx: np.ndarray,
    cash: np.ndarray,
    k: float,
    m0: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized age-0..H-1 terminal wealth for 100% B (A00) at m0 and H."""
    rb = month_ret[row_idx, b_col]
    w = np.zeros(row_idx.shape[0], dtype=float)
    w0 = w
    for a in range(len(cash)):
        if a == m0:
            w0 = w.copy()
        c = float(cash[a])
        if c > 0.0:
            w = w + c * (1.0 - k)
        w = w * (1.0 + rb[:, a])
    return w0, w


def _sim_named_fast(
    rule: NamedPortfolioRule,
    assets: tuple[str, ...],
    month_ret: np.ndarray,
    dd: np.ndarray,
    row_idx: np.ndarray,
    cash: np.ndarray,
    k: float,
    lump_share: float,
    m0: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact age-vectorized simulator for fixed-sleeve `NamedPortfolioRule` (zero dead assets)."""
    ordered = sorted(
        ((assets.index(t), float(w)) for t, w in rule.weights.items()), key=lambda x: x[0]
    )
    cols = [c for c, _ in ordered]
    wt = np.array([w for _, w in ordered], dtype=float)
    wt = wt / float(wt.sum())
    R = month_ret[row_idx][:, :, cols]
    D = dd[row_idx][:, :, cols]
    n_c, n_s = row_idx.shape[0], len(cols)
    c0 = float(cash[0])

    if rule.mode == "deep_dip":
        lump, rest = lump_share * c0, c0 - lump_share * c0
        cand = np.isfinite(D[:, 0]) & (D[:, 0] <= rule.dip_dd)
        has_dip = cand.any(axis=1)
        book = np.broadcast_to(c0 * wt, (n_c, n_s)).copy()
        if has_dip.any():
            pick = np.argmin(np.where(cand, D[:, 0], np.inf), axis=1)
            rows_d = np.flatnonzero(has_dip)
            book[rows_d] = lump * wt
            book[rows_d, pick[rows_d]] += rest
        h = book * (1.0 - k)
    else:
        h = np.broadcast_to(c0 * (1.0 - k) * wt, (n_c, n_s)).copy()
    h = h * (1.0 + R[:, 0])

    w0 = np.zeros(n_c, dtype=float)
    for a in range(1, len(cash)):
        if a == m0:
            w0 = h.sum(axis=1)
        c = float(cash[a])
        if rule.mode == "drift":
            if c > 0.0:
                h = h + (c * (1.0 - k)) * wt
        elif rule.mode == "band_5pp":
            val = h.sum(axis=1) + c
            if c > 0.0:
                defc = np.clip(val[:, None] * wt - h, 0.0, None)
                dsum = defc.sum(axis=1, keepdims=True)
                share = np.divide(
                    defc, dsum, out=np.broadcast_to(wt, h.shape).copy(), where=dsum > 0
                )
                cur = (h + share * c) / val[:, None]
            else:
                share = np.empty_like(h)
                cur = h / val[:, None]
            full = np.abs(cur - wt).max(axis=1) >= rule.band
            if full.any():
                fee = k * np.abs(val[full, None] * wt - h[full]).sum(axis=1)
                h[full] = (val[full] - fee)[:, None] * wt
            if c > 0.0 and (~full).any():
                h[~full] = h[~full] + share[~full] * (c * (1.0 - k))
        elif c > 0.0:
            cand = np.isfinite(D[:, a]) & (D[:, a] <= rule.dip_dd)
            if rule.cap is not None:
                tot = h.sum(axis=1, keepdims=True)
                cur_w = np.divide(h, tot, out=np.zeros_like(h), where=tot > 0)
                cand &= ~(cur_w > wt[None, :] + rule.cap)
            has_dip = cand.any(axis=1)
            if has_dip.any():
                pick = np.argmin(np.where(cand, D[:, a], np.inf), axis=1)
                rows_d = np.flatnonzero(has_dip)
                h[rows_d, pick[rows_d]] += c * (1.0 - k)
            no_dip = ~has_dip
            if no_dip.any():
                h_nd = h[no_dip]
                val_nd = h_nd.sum(axis=1) + c
                defc = np.clip(val_nd[:, None] * wt - h_nd, 0.0, None)
                dsum = defc.sum(axis=1, keepdims=True)
                share = np.divide(
                    defc, dsum, out=np.broadcast_to(wt, h_nd.shape).copy(), where=dsum > 0
                )
                h[no_dip] = h_nd + share * (c * (1.0 - k))
        h = h * (1.0 + R[:, a])
    return w0, h.sum(axis=1)


def _etf_input_bootstrap_multi(
    rules: Mapping[str, sim.Rule],
    builder: EtfBedBuilder,
    *,
    B: int,
    seed: int,
    blocks: Sequence[float],
    cfg: dict,
    sample_p_beats: Mapping[str, Mapping[int, float]],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Shared-draw whole-month input bootstrap across multiple rules on one `EtfBedBuilder`."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    horizons = (m0, m1)
    B_n, block_list = int(B), [float(b) for b in blocks]
    longest = float(max(block_list))
    all_named = all(isinstance(r, NamedPortfolioRule) for r in rules.values())
    cash = sim.cash_schedule(cfg)
    row_idx = builder._starts[:, None] + np.arange(len(cash))[None, :]
    b_col = builder.col["B"]

    per_rule: dict[str, dict[int, dict[float, dict[str, float]]]] = {
        k: {m0: {}, m1: {}} for k in rules
    }
    for blk, sub in zip(
        block_list, np.random.SeedSequence(int(seed)).spawn(len(block_list)), strict=True
    ):
        rng = np.random.default_rng(sub)
        e1_buf = {k: {m: np.empty(B_n) for m in horizons} for k in rules}
        e2_buf = {k: {m: np.empty(B_n) for m in horizons} for k in rules}
        for i in range(B_n):
            order = st.stationary_indices(builder.n_donor, blk, rng)
            if builder.n_months > builder.n_donor:
                order = np.concatenate(([order[0]], order))
            if all_named:
                mret, dd = builder.draw_arrays(order)
                if np.isfinite(mret[:-1]).all():
                    wb0, wb1 = _sim_bench_fast(mret, b_col, row_idx, cash, builder._cost, m0)
                    for k_name, rule in rules.items():
                        assert isinstance(rule, NamedPortfolioRule)
                        wk0, wk1 = _sim_named_fast(
                            rule,
                            builder.assets,
                            mret,
                            dd,
                            row_idx,
                            cash,
                            builder._cost,
                            rule._inner.lump_share,  # the full engine's own split (ETF-3)
                            m0,
                        )
                        ep0, ep1 = st.endpoints(wk0, wb0), st.endpoints(wk1, wb1)
                        e1_buf[k_name][m0][i], e2_buf[k_name][m0][i] = ep0["E1"], ep0["E2"]
                        e1_buf[k_name][m1][i], e2_buf[k_name][m1][i] = ep1["E1"], ep1["E2"]
                    continue
            bed_i = builder(order)
            res_b = sim.simulate(br.NULL_RULE, bed_i)
            for k_name, rule in rules.items():
                res_k = sim.simulate(rule, bed_i)
                for m in horizons:
                    ep = st.endpoints(res_k.wealth[:, m], res_b.wealth[:, m])
                    e1_buf[k_name][m][i], e2_buf[k_name][m][i] = ep["E1"], ep["E2"]
        for k_name in rules:
            for m in horizons:
                per_rule[k_name][m][blk] = st._summarize_input_block(
                    e1_buf[k_name][m], e2_buf[k_name][m], float(sample_p_beats[k_name][m])
                )
    return {
        k_name: {
            m: {
                "E1_lo": min(d["E1_lo"] for d in per_rule[k_name][m].values()),
                "E1_hi": max(d["E1_hi"] for d in per_rule[k_name][m].values()),
                "E2_lo": min(d["E2_lo"] for d in per_rule[k_name][m].values()),
                "E2_hi": max(d["E2_hi"] for d in per_rule[k_name][m].values()),
                "n_eff": per_rule[k_name][m][longest]["n_eff"],
            }
            for m in horizons
        }
        for k_name in rules
    }


# ---- ETF-stage evaluation blocks -------------------------------------------------------


_MONTHLY_NOTE = "re-selected monthly: none selectable = T-bills that month"
_CASH_NOTE = "cash buys each month's picks: none selectable = that month's cash to T-bills"


def _part_note(part: br.RuleBase) -> str:
    if isinstance(part, br.RepoSleeves):
        return "sleeves fixed at t0: none selectable = 100% T-bills for the whole window"
    if isinstance(part, br.Reversal):
        return _CASH_NOTE
    if isinstance(part, br.VolScaledMomentum):
        return "re-selected monthly: none selectable = 100% B that month"
    if isinstance(part, br.LowVol) and part.cap_weight:
        return "needs industry market caps (panel.size), which ETF beds lack"
    return _MONTHLY_NOTE


def _selection_parts(rule: sim.Rule) -> list[tuple[str, br.RuleBase, str]]:
    """The sector-selecting pieces of a rule (inner rules of A13 / A16 / A18), each with its
    own `selectable` and what "none selectable" means there; [] for the benchmark-timing
    rules (A05, A06, A09), which pick no sector."""
    if isinstance(rule, br.CoreSatellite):
        return [("satellite", r, n) for _, r, n in _selection_parts(rule.satellite)]
    if isinstance(rule, br.ValueMomentum):
        value_note = _CASH_NOTE if rule.split_books else _MONTHLY_NOTE
        return [("momentum", rule.momentum, _MONTHLY_NOTE), ("value", rule.value, value_note)]
    if isinstance(rule, br.RunupExit):
        return _selection_parts(rule.inner)
    if isinstance(rule, br.DualMomentum | br.TrendOnBenchmark | br.VolManaged):
        return []
    if isinstance(rule, br.RuleBase):
        return [("-", rule, _part_note(rule))]
    return []


def _a09_coverage_row(
    key: str, rule: br.VolManaged, bed: bd.Bed, starts: np.ndarray, horizons: tuple[int, int]
) -> dict[str, Any]:
    """A09: share of cohorts whose t0 has fewer than `min_months` of history, and the share
    holding 100% B for the whole window, which ties A00 exactly (a tie never beats)."""
    s = np.asarray(starts, dtype=int)
    hi = int(s.max()) + max(horizons) - 1 if len(s) else -1
    w = {t: rule.weight(t, bed) for t in range(int(s.min()), hi + 1)} if len(s) else {}
    ties = {
        m: float(np.mean([all(w[t] == 1.0 for t in range(s0, s0 + m)) for s0 in s]))
        if len(s)
        else float("nan")
        for m in horizons
    }
    short = [rule.history_months(int(s0), bed) < rule.min_months for s0 in s]
    return {
        "config": key,
        "part": f"timing (min_months={rule.min_months})",
        "lookback_m": int(rule.min_months),
        "n_cohorts": len(s),
        "zero_t0": np.nan,
        "zero_t0_share": np.nan,
        "elig_t0_min": np.nan,
        "elig_t0_med": np.nan,
        "elig_t0_max": np.nan,
        "a09_short_t0_share": float(np.mean(short)) if len(s) else float("nan"),
        f"tie_A00_{horizons[0]}": ties[horizons[0]],
        f"tie_A00_{horizons[1]}": ties[horizons[1]],
        "note": "below min_months of history A09 holds 100% B (= A00)",
    }


def etf_lookback_coverage(
    rules: Mapping[str, sim.Rule], bed: bd.Bed, starts: np.ndarray, cfg: dict
) -> pd.DataFrame:
    """Per config (and per selecting inner rule) of an ETF bed: how many cohorts have NO
    selectable asset at t0 at the rule's OWN lookback, and the eligible count at t0 (min /
    median / max) at that lookback (findings ETF-1 / ETF-2; spec section 9 asks for the
    eligible count). Timing rules A05 / A06 are N/A; A09 gets its full-B tie share."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    s = np.asarray(starts, dtype=int)
    rows: list[dict[str, Any]] = []
    for key, rule in rules.items():
        if isinstance(rule, br.VolManaged):
            rows.append(_a09_coverage_row(key, rule, bed, s, (m0, m1)))
            continue
        parts = _selection_parts(rule)
        if not parts:
            rows.append(
                {
                    "config": key,
                    "part": "timing (B / M / T-bills)",
                    "lookback_m": int(getattr(rule, "lookback", 0)),
                    "n_cohorts": len(s),
                    "note": "picks no sector: N/A",
                }
            )
            continue
        for label, part, note in parts:
            counts = np.array([int(part.selectable(int(t0), bed).sum()) for t0 in s], dtype=int)
            rows.append(
                {
                    "config": key,
                    "part": label,
                    "lookback_m": int(part.lookback),
                    "n_cohorts": len(s),
                    "zero_t0": int((counts == 0).sum()),
                    "zero_t0_share": float(np.mean(counts == 0)) if len(s) else float("nan"),
                    "elig_t0_min": int(counts.min()) if len(s) else np.nan,
                    "elig_t0_med": float(np.median(counts)) if len(s) else np.nan,
                    "elig_t0_max": int(counts.max()) if len(s) else np.nan,
                    "note": note,
                }
            )
    return pd.DataFrame(rows)


def not_translatable(coverage: pd.DataFrame) -> dict[str, str]:
    """Configs that select sectors but have no selectable asset at t0 in EVERY cohort for
    every selecting part (finding ETF-4: e.g. A11_v1 without industry market caps): they never
    ran on ETFs, so R6 is N/A for them, never a 'fail on U1'."""
    if coverage.empty or "zero_t0_share" not in coverage.columns:
        return {}
    out: dict[str, str] = {}
    sel = coverage[coverage["zero_t0_share"].notna()]
    for key, grp in sel.groupby("config", sort=False):
        if bool((grp["zero_t0_share"] >= 1.0).all()):
            out[str(key)] = "; ".join(sorted(set(grp["note"].astype(str))))
    return out


def _eligible_counts(bed: bd.Bed, univ_key: str, min_firms: int) -> dict[str, int]:
    idx = bed.universes[univ_key]
    if not len(idx) or not len(bed.starts):
        return {"min": 0, "med": 0, "max": 0}
    counts = [int(bed.panel.eligible(int(s), 0, min_firms)[idx].sum()) for s in bed.starts]
    return {"min": min(counts), "med": int(round(float(np.median(counts)))), "max": max(counts)}


def _decade_breakdown(
    sims: Mapping[str, sim.SimResult], res_b: sim.SimResult, bed: bd.Bed, cfg: dict
) -> pd.DataFrame:
    """Split cohort endpoints by decade of cohort first-fill date (`2000s`, `2010s`, ...)."""
    if bed.panel.fills is None or not len(res_b.starts):
        return pd.DataFrame()
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    decades = np.array([f"{(int(y) // 10) * 10}s" for y in bed.panel.fills[res_b.starts].year])
    rows: list[dict[str, Any]] = []
    for dec in sorted(set(decades)):
        mask = decades == dec
        n_c = int(mask.sum())
        for key, res_k in sims.items():
            e60 = st.endpoints(res_k.wealth[mask, m0], res_b.wealth[mask, m0])
            e84 = st.endpoints(res_k.wealth[mask, m1], res_b.wealth[mask, m1])
            rows.append(
                {
                    "decade": dec,
                    "config": key,
                    "n_cohorts": n_c,
                    "E1_60": e60["E1"],
                    "E2_60": e60["E2"],
                    "E1_84": e84["E1"],
                    "E2_84": e84["E2"],
                    "median_w_60": e60["median_w"],
                    "median_w_84": e84["median_w"],
                }
            )
    return pd.DataFrame(rows)


def _apply_etf_input_boot(
    rows: list[dict[str, Any]],
    rules: Mapping[str, sim.Rule],
    input_boot_keys: set[str],
    builder: EtfBedBuilder | None,
    sample_p: Mapping[str, Mapping[int, float]],
    boot_cfg: dict,
    cfg: dict,
    seed: int,
) -> None:
    """Replace cohort-block CIs with whole-month input-bootstrap CIs & `n_eff` for target keys."""
    ib_targets = {k: rules[k] for k in rules if k in input_boot_keys}
    if not ib_targets or builder is None:
        return
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    blocks = list(boot_cfg["blocks"])
    pw_max = max(
        [
            st.PW_FLOOR,
            *(
                float(r.get(f"pw_block_C{h}", st.PW_FLOOR))
                for r in rows
                if r["config"] in ib_targets
                for h in (m0, m1)
            ),
        ]
    )
    ib_res = _etf_input_bootstrap_multi(
        ib_targets,
        builder,
        B=int(boot_cfg["input_B"]),
        seed=seed,
        blocks=_resolve_input_boot_blocks(blocks, pw_max),
        cfg=cfg,
        sample_p_beats=sample_p,
    )
    for row in rows:
        k = str(row["config"])
        if k in ib_res:
            for m in (m0, m1):
                for field_name in ("E1_lo", "E1_hi", "E2_lo", "E2_hi", "n_eff"):
                    row[f"{field_name}_{m}"] = float(ib_res[k][m][field_name])


def _eval_etf_panel(
    rules: Mapping[str, sim.Rule],
    bed: bd.Bed,
    starts: np.ndarray,
    cfg: dict,
    boot_cfg: dict,
    seq: np.random.SeedSequence,
    *,
    default_verdict: str,
    input_boot_keys: set[str],
    builder: EtfBedBuilder | None = None,
) -> tuple[pd.DataFrame, dict[str, sim.SimResult], sim.SimResult, pd.DataFrame]:
    """Simulate A00 + `rules` on `bed`, attach output boot, CIs (input or approx), scorecard & decades."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    res_b = sim.simulate(br.NULL_RULE, bed, starts=starts)
    T = len(bed.panel.month_ends)
    all_items: list[tuple[str, sim.Rule]] = [(br.NULL_RULE.name, br.NULL_RULE), *rules.items()]
    s_b60, s_b84, s_ci, s_ib = seq.spawn(4)
    cblock, cB = int(boot_cfg["cohort_block"]), int(boot_cfg["cohort_B"])

    rows: list[dict[str, Any]] = []
    sims_map: dict[str, sim.SimResult] = {br.NULL_RULE.name: res_b}
    c60_cols: list[np.ndarray] = []
    c84_cols: list[np.ndarray] = []
    sample_p: dict[str, dict[int, float]] = {}

    for (key, rule), sub in zip(all_items, s_ci.spawn(len(all_items)), strict=True):
        res_k = res_b if key == br.NULL_RULE.name else sim.simulate(rule, bed, starts=starts)
        sims_map[key] = res_k
        c60_cols.append(st.calendar_series(res_k, res_b, m0, T))
        c84_cols.append(st.calendar_series(res_k, res_b, m1, T))
        ci_seeds = [int(x) for x in sub.generate_state(2)]
        row: dict[str, Any] = {
            "config": key,
            "verdict": "REF" if key == br.NULL_RULE.name else default_verdict,
            "ci_method": "input_boot" if key in input_boot_keys else "cohort_block_approx",
        }
        sample_p[key] = {}
        for m, cseed in ((m0, ci_seeds[0]), (m1, ci_seeds[1])):
            wk, wb = res_k.wealth[:, m], res_b.wealth[:, m]
            ep = st.endpoints(wk, wb)
            row.update({f"{k}_{m}": v for k, v in ep.items()})
            sample_p[key][m] = float(ep["E2"] + st.COIN)
            ci = st.cohort_block_ci(wk, wb, block=cblock, B=cB, seed=cseed)
            row.update({f"{k}_{m}": v for k, v in ci.items() if k != "p_beat"})
            row.update({f"{k}_{m}": v for k, v in st.scorecard(res_k, res_b, m=m).items()})
        rows.append(row)

    blocks, out_B = list(boot_cfg["blocks"]), int(boot_cfg["output_B"])
    _attach_output_boot(
        rows, np.column_stack(c60_cols), m0, blocks, out_B, int(s_b60.generate_state(1)[0])
    )
    _attach_output_boot(
        rows, np.column_stack(c84_cols), m1, blocks, out_B, int(s_b84.generate_state(1)[0])
    )
    _apply_etf_input_boot(
        rows,
        rules,
        input_boot_keys,
        builder,
        sample_p,
        boot_cfg,
        cfg,
        int(s_ib.generate_state(1)[0]),
    )
    return pd.DataFrame(rows), sims_map, res_b, _decade_breakdown(sims_map, res_b, bed, cfg)


def _shared_named_starts(
    bed: bd.Bed, named_rules: Mapping[str, NamedPortfolioRule], cfg: dict
) -> np.ndarray:
    """Starts where every sleeve used in H1-H4 + B/M/RF has >= 12 complete months & H returns."""
    p = bed.panel
    if p.fills is None:
        raise ValueError("named bed has no fill dates")
    hz = sim.horizon(cfg)
    sleeves = sorted({tk for r in named_rules.values() for tk in r.weights if tk in p.assets})
    req = [p.assets.index(t) for t in sleeves] + [bed.col["B"], bed.col["M"], bed.col["RF"]]
    keep = [
        s
        for s in range(len(p.month_ends))
        if s + hz - 1 <= bed.last_outcome
        and pd.notna(p.fills[s])
        and all(bool(p.eligible(s, 12, 0)[j]) for j in req)
    ]
    if not keep:
        raise ValueError("no valid cohort starts for named hypotheses H1-H4")
    return np.array(keep, dtype=int)


def _cohort_decades(bed: bd.Bed, starts: np.ndarray) -> np.ndarray:
    """Decade label (`2000s`, `2010s`, ...) for each cohort's first-fill year."""
    if bed.panel.fills is None or not len(starts):
        return np.array([], dtype=object)
    return np.array([f"{(int(y) // 10) * 10}s" for y in bed.panel.fills[starts].year], dtype=object)


def _dram_decade_rows(
    decs: np.ndarray,
    w_k60: np.ndarray,
    w_b60: np.ndarray,
    w_k84: np.ndarray,
    w_b84: np.ndarray,
    *,
    proxy: str,
    scenario: str,
    config: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for dec in sorted(set(decs)):
        mask = decs == dec
        d60 = st.endpoints(w_k60[mask], w_b60[mask])
        d84 = st.endpoints(w_k84[mask], w_b84[mask])
        out.append(
            {
                "decade": str(dec),
                "proxy": proxy,
                "scenario": scenario,
                "config": config,
                "n_cohorts": int(mask.sum()),
                "E1_60": d60["E1"],
                "E2_60": d60["E2"],
                "E1_84": d84["E1"],
                "E2_84": d84["E2"],
                "median_w_60": d60["median_w"],
                "median_w_84": d84["median_w"],
            }
        )
    return out


def _dram_closure_rows(
    proxy_name: str,
    base_bed: bd.Bed,
    base_res_b: sim.SimResult,
    named_rules: Mapping[str, NamedPortfolioRule],
    named_starts: np.ndarray,
    cfg: dict,
    m0: int,
    m1: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    close_cfg = cfg["dram_stress"]["closure"]
    c_lbl = f"closure_to_{close_cfg['to']}_{int(close_cfg['cash_months'])}m_cash"
    decs = _cohort_decades(base_bed, named_starts)
    rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    for h_key, rule in named_rules.items():
        res_cl60, ages60 = simulate_closure(rule, base_bed, cfg, starts=named_starts, dd_horizon=m0)
        res_cl84, ages84 = simulate_closure(rule, base_bed, cfg, starts=named_starts, dd_horizon=m1)
        e60 = st.endpoints(res_cl60.wealth[:, m0], base_res_b.wealth[:, m0])
        e84 = st.endpoints(res_cl84.wealth[:, m1], base_res_b.wealth[:, m1])
        v60, v84 = ages60[ages60 >= 0], ages84[ages84 >= 0]
        med60 = float(np.median(v60)) if len(v60) else float("nan")
        med84 = float(np.median(v84)) if len(v84) else float("nan")
        rows.append(
            {
                "proxy": proxy_name,
                "scenario": c_lbl,
                "config": h_key,
                "E1_60": e60["E1"],
                "E2_60": e60["E2"],
                "E1_84": e84["E1"],
                "E2_84": e84["E2"],
                "median_w_60": e60["median_w"],
                "median_w_84": e84["median_w"],
                "closure_age_med_60": med60,
                "closure_age_med_84": med84,
                "closure_age_med": med84,
            }
        )
        dec_rows += _dram_decade_rows(
            decs,
            res_cl60.wealth[:, m0],
            base_res_b.wealth[:, m0],
            res_cl84.wealth[:, m1],
            base_res_b.wealth[:, m1],
            proxy=proxy_name,
            scenario=c_lbl,
            config=h_key,
        )
    return rows, dec_rows


def _eval_dram_proxy_arms(
    proxy_name: str,
    raw_mem: pd.Series,
    named_rules: Mapping[str, NamedPortfolioRule],
    closes: Mapping[str, pd.Series],
    rf_daily: pd.Series | None,
    named_starts: np.ndarray,
    cfg: dict,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run drag_0pct, base_with_swap, all negative drags, and m=60/84 closures for one MEM proxy."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    ds_cfg = cfg["dram_stress"]
    swap = float(ds_cfg["swap_spread"])
    arms: list[tuple[str, float, float]] = [("drag_0pct", 0.0, 0.0), ("base_with_swap", 0.0, swap)]
    arms += [
        (f"drag_{int(round(float(d) * 100))}pct", float(d), swap)
        for d in ds_cfg["drag"]
        if float(d) < 0.0
    ]

    rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    base_bed: bd.Bed | None = None
    base_res_b: sim.SimResult | None = None
    for scen, d_ann, s_ann in arms:
        mem_s = _apply_mem_level_drag(raw_mem, drag_annual=d_ann, swap_spread=s_ann)
        bed_s = bd.build_etf_bed(closes, cfg, mem=mem_s, rf_daily=rf_daily, universe_map="u1")
        res_b = sim.simulate(br.NULL_RULE, bed_s, starts=named_starts)
        decs = _cohort_decades(bed_s, named_starts)
        if scen == "base_with_swap":
            base_bed, base_res_b = bed_s, res_b
        for h_key, rule in named_rules.items():
            res_k = sim.simulate(rule, bed_s, starts=named_starts)
            e60 = st.endpoints(res_k.wealth[:, m0], res_b.wealth[:, m0])
            e84 = st.endpoints(res_k.wealth[:, m1], res_b.wealth[:, m1])
            rows.append(
                {
                    "proxy": proxy_name,
                    "scenario": scen,
                    "config": h_key,
                    "E1_60": e60["E1"],
                    "E2_60": e60["E2"],
                    "E1_84": e84["E1"],
                    "E2_84": e84["E2"],
                    "median_w_60": e60["median_w"],
                    "median_w_84": e84["median_w"],
                    "closure_age_med_60": float("nan"),
                    "closure_age_med_84": float("nan"),
                    "closure_age_med": float("nan"),
                }
            )
            dec_rows += _dram_decade_rows(
                decs,
                res_k.wealth[:, m0],
                res_b.wealth[:, m0],
                res_k.wealth[:, m1],
                res_b.wealth[:, m1],
                proxy=proxy_name,
                scenario=scen,
                config=h_key,
            )
    if base_bed is not None and base_res_b is not None:
        c_rows, c_dec = _dram_closure_rows(
            proxy_name, base_bed, base_res_b, named_rules, named_starts, cfg, m0, m1
        )
        rows += c_rows
        dec_rows += c_dec
    return rows, dec_rows


def _run_dram_stress_matrix(
    named_rules: Mapping[str, NamedPortfolioRule],
    closes: Mapping[str, pd.Series],
    mem_variants: Mapping[str, pd.Series],
    rf_daily: pd.Series | None,
    named_starts: np.ndarray,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run DRAM stress grid: 2 proxies x {drag_0pct, base_with_swap, -3/-8/-15%, closure} + decades."""
    rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    for proxy_name in [str(p) for p in cfg["dram_stress"]["proxy"]]:
        if proxy_name in mem_variants:
            r_p, d_p = _eval_dram_proxy_arms(
                proxy_name,
                mem_variants[proxy_name],
                named_rules,
                closes,
                rf_daily,
                named_starts,
                cfg,
            )
            rows += r_p
            dec_rows += d_p
    return pd.DataFrame(rows), pd.DataFrame(dec_rows)


def _run_contrib_shocks(
    targets: Sequence[tuple[str, str, sim.Rule, bd.Bed, np.ndarray, Mapping[str, float]]],
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply locked contribution shocks (`pause_6m`, `pause_12m`, `cut_50_12m`) + decade split."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    cache_b: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, sim.SimResult]] = {}
    rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    for key, bed_tag, rule, bed, starts, base_ep in targets:
        decs = _cohort_decades(bed, starts)
        for sc in cfg["contrib_shock"]["scenarios"]:
            sname = str(sc["name"])
            ckey = (id(bed), sname)
            if ckey not in cache_b:
                c_mat, hits = build_contribution_shock(
                    bed,
                    starts,
                    cfg,
                    kind=str(sc["kind"]),
                    months=int(sc["months"]),
                    cut_frac=float(sc.get("cut_frac", 0.50)),
                )
                cache_b[ckey] = (
                    c_mat,
                    hits,
                    sim.simulate(br.NULL_RULE, bed, starts=starts, contrib=c_mat),
                )
            c_mat, hits, res_b = cache_b[ckey]
            res_k = sim.simulate(rule, bed, starts=starts, contrib=c_mat)
            e60 = st.endpoints(res_k.wealth[:, m0], res_b.wealth[:, m0])
            e84 = st.endpoints(res_k.wealth[:, m1], res_b.wealth[:, m1])
            n_hit = int((hits >= 0).sum())
            rows.append(
                {
                    "config": key,
                    "bed": bed_tag,
                    "scenario": sname,
                    "n_cohorts": len(starts),
                    "n_hit": n_hit,
                    "hit_share": n_hit / len(starts) if len(starts) else 0.0,
                    "E1_60": e60["E1"],
                    "E2_60": e60["E2"],
                    "E1_84": e84["E1"],
                    "E2_84": e84["E2"],
                    "dE1_60": e60["E1"] - base_ep["E1_60"],
                    "dE2_60": e60["E2"] - base_ep["E2_60"],
                    "dE1_84": e84["E1"] - base_ep["E1_84"],
                    "dE2_84": e84["E2"] - base_ep["E2_84"],
                }
            )
            for dec in sorted(set(decs)):
                mask = decs == dec
                d60 = st.endpoints(res_k.wealth[mask, m0], res_b.wealth[mask, m0])
                d84 = st.endpoints(res_k.wealth[mask, m1], res_b.wealth[mask, m1])
                dec_rows.append(
                    {
                        "decade": str(dec),
                        "config": key,
                        "bed": bed_tag,
                        "scenario": sname,
                        "n_cohorts": int(mask.sum()),
                        "n_hit": int((hits[mask] >= 0).sum()),
                        "E1_60": d60["E1"],
                        "E2_60": d60["E2"],
                        "E1_84": d84["E1"],
                        "E2_84": d84["E2"],
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(dec_rows)


def _run_leave_one_sleeve_out(
    named_rules: Mapping[str, NamedPortfolioRule],
    named_bed: bd.Bed,
    res_b_named: sim.SimResult,
    named_starts: np.ndarray,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop one sleeve at a time from multi-sleeve named portfolios; flag fragile + decade split."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    decs = _cohort_decades(named_bed, named_starts)
    rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    for h_key, rule in named_rules.items():
        if len(rule.weights) < 2:
            continue
        for dropped in rule.weights:
            rem = {k: float(v) for k, v in rule.weights.items() if k != dropped}
            tot = sum(rem.values())
            rem_w = {k: v / tot for k, v in rem.items()}
            sub_rule = NamedPortfolioRule(
                f"{h_key}_no_{dropped}",
                weights=rem_w,
                mode="drift" if len(rem_w) == 1 else rule.mode,
                band=rule.band,
                dip_dd=rule.dip_dd,
                cap=rule.cap,
                min_firms=rule.min_firms,
            )
            res_k = sim.simulate(sub_rule, named_bed, starts=named_starts)
            e60 = st.endpoints(res_k.wealth[:, m0], res_b_named.wealth[:, m0])
            e84 = st.endpoints(res_k.wealth[:, m1], res_b_named.wealth[:, m1])
            fragile = not (
                e60["E1"] >= 0.0 and e60["E2"] >= 0.0 and e84["E1"] >= 0.0 and e84["E2"] >= 0.0
            )
            rows.append(
                {
                    "config": h_key,
                    "dropped_sleeve": dropped,
                    "remaining": ",".join(rem_w.keys()),
                    "E1_60": e60["E1"],
                    "E2_60": e60["E2"],
                    "E1_84": e84["E1"],
                    "E2_84": e84["E2"],
                    "fragile": bool(fragile),
                }
            )
            for dec in sorted(set(decs)):
                mask = decs == dec
                d60 = st.endpoints(res_k.wealth[mask, m0], res_b_named.wealth[mask, m0])
                d84 = st.endpoints(res_k.wealth[mask, m1], res_b_named.wealth[mask, m1])
                d_frag = not (
                    d60["E1"] >= 0.0 and d60["E2"] >= 0.0 and d84["E1"] >= 0.0 and d84["E2"] >= 0.0
                )
                dec_rows.append(
                    {
                        "decade": str(dec),
                        "config": h_key,
                        "dropped_sleeve": dropped,
                        "n_cohorts": int(mask.sum()),
                        "E1_60": d60["E1"],
                        "E2_60": d60["E2"],
                        "E1_84": d84["E1"],
                        "E2_84": d84["E2"],
                        "fragile": bool(d_frag),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(dec_rows)


def _attach_thb_rank_flags(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    rank_changed = np.zeros(len(out), dtype=bool)
    r_usd_60, r_thb_60 = np.zeros(len(out), dtype=int), np.zeros(len(out), dtype=int)
    by: str | list[str] = group_cols[0] if len(group_cols) == 1 else group_cols
    for _, idx_arr in out.groupby(by, sort=False).groups.items():
        pos = out.index.get_indexer(idx_arr)
        sub = out.iloc[pos]
        ru60 = sub["E1_60_USD"].rank(ascending=False, method="min").to_numpy(dtype=int)
        rt60 = sub["E1_60_THB"].rank(ascending=False, method="min").to_numpy(dtype=int)
        ru84 = sub["E1_84_USD"].rank(ascending=False, method="min").to_numpy(dtype=int)
        rt84 = sub["E1_84_THB"].rank(ascending=False, method="min").to_numpy(dtype=int)
        r_usd_60[pos], r_thb_60[pos] = ru60, rt60
        rank_changed[pos] = (ru60 != rt60) | (ru84 != rt84)
    out["rank_usd_60"], out["rank_thb_60"], out["rank_changed"] = r_usd_60, r_thb_60, rank_changed
    return out


def _run_thb_sensitivity(
    targets: Sequence[tuple[str, str, sim.Rule, bd.Bed, np.ndarray, Mapping[str, float]]],
    sims_by_key: Mapping[tuple[int, str], sim.SimResult],
    res_b_by_bed: Mapping[int, sim.SimResult],
    dexthus: pd.Series,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed-THB cash flows converted via DEXTHUS on both arms, overall + decade split."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    cache_b: dict[int, tuple[np.ndarray, np.ndarray, sim.SimResult]] = {}
    rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    for key, bed_tag, rule, bed, starts, base_ep in targets:
        if id(bed) not in cache_b:
            fx_me = _align_fx_month_ends(dexthus, bed.panel.month_ends)
            thb_c = thb_contrib_schedule(bed, starts, dexthus, cfg)
            cache_b[id(bed)] = (
                fx_me,
                thb_c,
                sim.simulate(br.NULL_RULE, bed, starts=starts, contrib=thb_c),
            )
        fx_me, thb_c, res_b = cache_b[id(bed)]
        res_k = sim.simulate(rule, bed, starts=starts, contrib=thb_c)
        e60 = st.endpoints(
            res_k.wealth[:, m0] * fx_me[starts + m0], res_b.wealth[:, m0] * fx_me[starts + m0]
        )
        e84 = st.endpoints(
            res_k.wealth[:, m1] * fx_me[starts + m1], res_b.wealth[:, m1] * fx_me[starts + m1]
        )
        rows.append(
            {
                "config": key,
                "bed": bed_tag,
                "E1_60_USD": base_ep["E1_60"],
                "E1_60_THB": e60["E1"],
                "E2_60_USD": base_ep["E2_60"],
                "E2_60_THB": e60["E2"],
                "E1_84_USD": base_ep["E1_84"],
                "E1_84_THB": e84["E1"],
                "E2_84_USD": base_ep["E2_84"],
                "E2_84_THB": e84["E2"],
                "median_w_60_THB": e60["median_w"],
                "median_w_84_THB": e84["median_w"],
            }
        )
        decs = _cohort_decades(bed, starts)
        usd_k, usd_b = sims_by_key[(id(bed), key)], res_b_by_bed[id(bed)]
        for dec in sorted(set(decs)):
            mask = decs == dec
            u60 = st.endpoints(usd_k.wealth[mask, m0], usd_b.wealth[mask, m0])
            u84 = st.endpoints(usd_k.wealth[mask, m1], usd_b.wealth[mask, m1])
            s_m = starts[mask]
            t60 = st.endpoints(
                res_k.wealth[mask, m0] * fx_me[s_m + m0], res_b.wealth[mask, m0] * fx_me[s_m + m0]
            )
            t84 = st.endpoints(
                res_k.wealth[mask, m1] * fx_me[s_m + m1], res_b.wealth[mask, m1] * fx_me[s_m + m1]
            )
            dec_rows.append(
                {
                    "decade": str(dec),
                    "config": key,
                    "bed": bed_tag,
                    "n_cohorts": int(mask.sum()),
                    "E1_60_USD": u60["E1"],
                    "E1_60_THB": t60["E1"],
                    "E2_60_USD": u60["E2"],
                    "E2_60_THB": t60["E2"],
                    "E1_84_USD": u84["E1"],
                    "E1_84_THB": t84["E1"],
                    "E2_84_USD": u84["E2"],
                    "E2_84_THB": t84["E2"],
                }
            )
    return _attach_thb_rank_flags(pd.DataFrame(rows), ["bed"]), _attach_thb_rank_flags(
        pd.DataFrame(dec_rows), ["decade", "bed"]
    )


def _run_abandonment_table(
    targets: Sequence[tuple[str, str, sim.Rule, bd.Bed, np.ndarray, Mapping[str, float]]],
    sims_by_key: Mapping[tuple[int, str], sim.SimResult],
    res_b_by_bed: Mapping[int, sim.SimResult],
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Disciplined vs abandoned (switch to QQQ at W_k/W_B <= 0.75 or DD <= -50%) + decade split."""
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []
    for key, bed_tag, rule, bed, starts, base_ep in targets:
        res_b = res_b_by_bed[id(bed)]
        res_ab, ab_ages = simulate_abandonment(rule, bed, res_b, cfg, starts=starts)
        e60 = st.endpoints(res_ab.wealth[:, m0], res_b.wealth[:, m0])
        e84 = st.endpoints(res_ab.wealth[:, m1], res_b.wealth[:, m1])
        hit_60 = ab_ages[(ab_ages >= 0) & (ab_ages < m0)]
        hit_84 = ab_ages[ab_ages >= 0]
        rows.append(
            {
                "config": key,
                "bed": bed_tag,
                "n_cohorts": len(starts),
                "n_ab_60": len(hit_60),
                "n_ab_84": len(hit_84),
                "n_abandoned": len(hit_84),
                "abandon_share": len(hit_84) / len(starts) if len(starts) else 0.0,
                "abandon_age_med": float(np.median(hit_84)) if len(hit_84) else float("nan"),
                "disc_E1_60": base_ep["E1_60"],
                "aband_E1_60": e60["E1"],
                "disc_E2_60": base_ep["E2_60"],
                "aband_E2_60": e60["E2"],
                "disc_E1_84": base_ep["E1_84"],
                "aband_E1_84": e84["E1"],
                "disc_E2_84": base_ep["E2_84"],
                "aband_E2_84": e84["E2"],
            }
        )
        decs = _cohort_decades(bed, starts)
        disc_k = sims_by_key[(id(bed), key)]
        for dec in sorted(set(decs)):
            mask = decs == dec
            d_disc60 = st.endpoints(disc_k.wealth[mask, m0], res_b.wealth[mask, m0])
            d_disc84 = st.endpoints(disc_k.wealth[mask, m1], res_b.wealth[mask, m1])
            d_ab60 = st.endpoints(res_ab.wealth[mask, m0], res_b.wealth[mask, m0])
            d_ab84 = st.endpoints(res_ab.wealth[mask, m1], res_b.wealth[mask, m1])
            a_sub = ab_ages[mask]
            dec_rows.append(
                {
                    "decade": str(dec),
                    "config": key,
                    "bed": bed_tag,
                    "n_cohorts": int(mask.sum()),
                    "n_ab_60": int(((a_sub >= 0) & (a_sub < m0)).sum()),
                    "n_ab_84": int((a_sub >= 0).sum()),
                    "disc_E1_60": d_disc60["E1"],
                    "aband_E1_60": d_ab60["E1"],
                    "disc_E2_60": d_disc60["E2"],
                    "aband_E2_60": d_ab60["E2"],
                    "disc_E1_84": d_disc84["E1"],
                    "aband_E1_84": d_ab84["E1"],
                    "disc_E2_84": d_disc84["E2"],
                    "aband_E2_84": d_ab84["E2"],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(dec_rows)


# ---- ETF-stage report formatting (spec §10) --------------------------------------------


def _coverage_bullet(cov: Mapping[str, pd.DataFrame], cfg: dict) -> list[str]:
    """One read-first line on eligibility at each rule's own lookback (findings ETF-1/2)."""
    u1 = cov.get("u1", pd.DataFrame())
    if u1.empty or "zero_t0_share" not in u1.columns:
        return []
    m0, m1 = sorted(int(h) for h in cfg["horizons"])
    sel = u1[u1["zero_t0_share"].notna()]
    hit = sel[sel["zero_t0_share"] > 0].sort_values(
        ["zero_t0_share", "config"], ascending=[False, True]
    )
    top = ", ".join(
        f"`{r.config}`{'' if r.part == '-' else f' ({r.part})'} {r.zero_t0_share:.1%}"
        for r in hit.head(6).itertuples()
    )
    a09 = u1[u1["part"].astype(str).str.startswith("timing (min_months")]
    a09_txt = ""
    if not a09.empty:
        r = a09.iloc[0]
        a09_txt = (
            f" `{r['config']}` holds 100% B for the whole window — an exact tie with A00, which "
            f"never counts as beating — in {r[f'tie_A00_{m0}']:.1%} (m={m0}) / "
            f"{r[f'tie_A00_{m1}']:.1%} (m={m1}) of U1 cohorts."
        )
    return [
        f"- **Lookback coverage (read before quoting U1/U2 rows):** at each rule's OWN lookback, "
        f"{hit['config'].nunique()} U1 configs have cohorts with **no selectable asset at t0** "
        f"(largest shares: {top or 'none'}); a rule then holds T-bills (A17 / A18-on-A17: for "
        f"the whole window, its sleeves are fixed at t0), so those cohorts measure cash, not the "
        f"procedure.{a09_txt} Per-config table in the next section; the eligible counts above "
        "are at lookback 0 (listing only)."
    ]


def _sec_etf_coverage(cov: Mapping[str, pd.DataFrame]) -> list[str]:
    lines: list[str] = []
    for key, title in (("u1", "U1 (R6 universe)"), ("u2", "U2 (descriptive)")):
        df = cov.get(key, pd.DataFrame())
        if df.empty:
            continue
        lines += [
            f"## Lookback Coverage at t0 — {title}",
            "",
            "(Eligible = listed >= 12 complete months AND the rule's own lookback complete, at "
            "each cohort's first month-end. `zero_t0_share` = share of cohorts with no selectable "
            "asset; `tie_A00_*` = A09 cohorts holding 100% B all window, identical to A00.)",
            "",
            frame_md(_coverage_display(df).set_index("config"), digits=3),
            "",
        ]
    return lines


def _coverage_display(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ("lookback_m", "n_cohorts", "zero_t0", "elig_t0_min", "elig_t0_max"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    return out


def _sec_etf_read_first(
    meta: Mapping[str, Any],
    confirm_payload: Mapping[str, Any],
    cfg: dict,
    coverage: Mapping[str, pd.DataFrame] | None = None,
) -> list[str]:
    boot = meta["boot"]
    u1_c, u2_c = meta["u1_eligible"], meta["u2_eligible"]
    return [
        "# Beat-QQQ Procedure Test — ETF Stage / Part B (`etf`)",
        "",
        "> **เพื่อการศึกษาเชิงทฤษฎีเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน** — "
        "ผลต่อไปนี้คือข้อเท็จจริงและคำตัดสินตามเกณฑ์ที่ล็อกไว้ล่วงหน้า ไม่ใช่การจัดอันดับหรือน้ำหนักเป้าหมายของวันนี้ "
        "(`src/prior.py` คือที่เดียวที่โค้ดจัดอันดับกอง).",
        "",
        "## อ่านก่อนอ้าง (Read Before Quoting)",
        "",
        *_exploratory_banner(meta),
        "- **Stage:** `etf` (Part B — ETF translation, R6 gate, and descriptive named hypotheses H1–H4).",
        "- **Gating rules (locked):** **R6 on U1 can ONLY downgrade a provisional `PASS -> UNPROVEN`** "
        "(never upgrades `FAIL` or `UNPROVEN`). **Named hypotheses H1–H4 are descriptive only (`verdict = HYPOTHESIS`) "
        "and are NEVER eligible for `PASS`** (selected with 2026 hindsight).",
        f"- **Spec lock:** `SPEC_BLOB_SHA = {SPEC_BLOB_SHA}` (`docs/superpowers/specs/2026-12-05-beat-qqq-procedure-test-design.md`).",
        f"- **Run UTC / git:** `{meta['generated_utc']}` | `git_sha = {meta['git_sha']}` | "
        f"`git_dirty = {_dirty_txt(meta.get('git_dirty'))}` | "
        f"`exploratory = {str(bool(meta.get('exploratory'))).lower()}` | `rerun = {meta['rerun']}`"
        + (f" | `as_of = {meta['as_of']}`" if meta.get("as_of") else "")
        + " (`git_dirty = true`: `git_sha` does not fully describe the code that ran).",
        f"- **Prior confirmation context:** `carried = {meta['carried'] or 'NONE'}`, "
        f"`provisional_pass = {confirm_payload.get('provisional_pass', []) or 'NONE'}`, "
        f"`seed = {boot['seed']}`, `M = {confirm_payload.get('M')}`.",
        f"- **Universes & survivorship:** `U1` (11 Select Sector SPDRs, eligible >= {cfg['etf_universe']['min_listing_months']}m, "
        f"{meta['n_cohorts_u1']} cohorts `{meta['u1_span']}`, listing-only eligible count at t0 "
        f"(lookback 0) min/med/max = "
        f"{u1_c['min']}/{u1_c['med']}/{u1_c['max']}); `U2` (25 KF49 -> ETF proxies, descriptive only, "
        f"{meta['n_cohorts_u2']} cohorts `{meta['u2_span']}`, listing-only eligible count "
        f"min/med/max = "
        f"{u2_c['min']}/{u2_c['med']}/{u2_c['max']}). Yahoo ETF history has **survivorship bias** "
        "(delisted/merged ETFs disappear). **`MEM` NEVER enters `U1` or `U2`**. Each ETF keeps "
        "its price history from its own listing for signals (SPDRs 1998-12); outcomes and cohort "
        "starts begin once QQQ (B) has 12 complete months.",
        *_coverage_bullet(coverage or {}, cfg),
        f"- **Named hypotheses (`H1`–`H4`) & `MEM` proxy:** {meta['n_cohorts_named']} common cohorts "
        f"`{meta['named_span']}`. Base `MEM` = equal-weight USD basket of 3 surviving memory makers "
        f"(MU, SK hynix, Samsung; survivorship caveat) net of 0.65%/yr fee + "
        f"{float(cfg['dram_stress']['swap_spread']):.1%}/yr swap spread.",
        "- **Benchmark & costs:** `B = QQQ` total return (dividend-adjusted close); `M = SPY` total return; "
        "15 bp per side on both arms (1999+ schedule); ETF adjusted closes already reflect each fund's own ER.",
        f"- **Bootstrap & `n_eff`:** `output_B = {boot['output_B']}`, `input_B = {boot['input_B']}`, "
        f"`cohort_B = {boot['cohort_B']}`, block grid = `{boot['blocks']}`. 90% CIs for carried configs and H1–H4 "
        "come from whole-month input bootstrap (widest across blocks) and `n_eff` at longest block; "
        "all other U1/U2 rows use approximate (`โดยประมาณ`) circular cohort-block CIs.",
        BOOT_SIZE_CAVEAT,
        "- **ETF-bed rule note:** `A11_v1` (cap-weighted low-volatility) requires historical industry market-cap "
        "sizes (`panel.size`), which ETF beds lack, so it falls back to 100% `RF` (T-bills) on U1/U2: its "
        "U1/U2 rows are cash, not the procedure. It is reported **not translatable**, with R6 status `N/A` "
        "(a provisional PASS would become UNPROVEN for that reason, never 'failed on U1').",
        "",
    ]


def _sec_etf_final_verdicts(final_verdicts: pd.DataFrame) -> list[str]:
    if final_verdicts.empty:
        return []
    fv = final_verdicts.set_index("config")
    disp = pd.DataFrame(
        {
            "prior": fv["prior_verdict"],
            "source": fv["source_stage"],
            "U1_E1_60": fv["U1_E1_60"].map(lambda v: _fmt_num(v, 3)),
            "U1_E2_60": fv["U1_E2_60"].map(lambda v: _fmt_num(v, 3)),
            "U1_E1_84": fv["U1_E1_84"].map(lambda v: _fmt_num(v, 3)),
            "U1_E2_84": fv["U1_E2_84"].map(lambda v: _fmt_num(v, 3)),
            "R6": fv["r6_status"],
            "final": fv["final_verdict"],
            "reason": fv["reason"],
        },
        index=fv.index,
    )
    return [
        "## Final Verdicts & R6 Gate (U1 Select Sector SPDRs, 15 bp)",
        "",
        frame_md(disp, digits=4),
        "",
    ]


def _sec_etf_u2_tracking(u2_tracking: pd.DataFrame) -> list[str]:
    if u2_tracking.empty:
        return []
    ut = u2_tracking.set_index("kf49_industry")
    disp = pd.DataFrame(
        {
            "etf": ut["etf"],
            "start": ut["start"],
            "end": ut["end"],
            "n_mo": ut["n_months"].map(lambda v: _fmt_num(v, 0)),
            "corr": ut["monthly_corr"].map(lambda v: _fmt_num(v, 3)),
            "TE_ann": ut["tracking_error_ann"].map(
                lambda v: _fmt_num(v, 1, pct=True, signed=False)
            ),
            "ret_gap_ann": ut["ann_return_gap"].map(lambda v: _fmt_num(v, 1, pct=True)),
        },
        index=ut.index,
    )
    return [
        "## U2 Tracking Quality vs KF49 (Reported Before U2 Results)",
        "",
        frame_md(disp, digits=3),
        "",
    ]


def _sec_etf_perf_table(title: str, df: pd.DataFrame, blocks: Sequence[float | str]) -> list[str]:
    if df.empty:
        return []
    tbl = df.set_index("config")
    labels = [_blk_label(b) for b in blocks]
    lines = [f"## {title}", ""]
    for m in (60, 84):
        cols: dict[str, Any] = {
            "verdict": tbl["verdict"],
            "ci_src": tbl["ci_method"].map(
                lambda v: "input" if str(v) == "input_boot" else "approx"
            ),
            f"E1_{m}": tbl[f"E1_{m}"].map(lambda v: _fmt_num(v, 3)),
            f"E1_{m}_ci": [
                f"[{_fmt_num(lo, 3)}, {_fmt_num(hi, 3)}]"
                for lo, hi in zip(tbl[f"E1_lo_{m}"], tbl[f"E1_hi_{m}"], strict=True)
            ],
            f"E2_{m}": tbl[f"E2_{m}"].map(lambda v: _fmt_num(v, 3)),
            f"E2_{m}_ci": [
                f"[{_fmt_num(lo, 3)}, {_fmt_num(hi, 3)}]"
                for lo, hi in zip(tbl[f"E2_lo_{m}"], tbl[f"E2_hi_{m}"], strict=True)
            ],
            "n_eff": tbl[f"n_eff_{m}"].map(lambda v: _fmt_num(v, 1)),
            f"C{m}_mo": tbl[f"C{m}_mean"].map(lambda v: _fmt_num(v, 4)),
            f"p_C{m}_worst": tbl[f"p_C{m}_worst"].map(lambda v: _fmt_num(v, 4)),
        }
        for lbl in labels:
            if f"p_C{m}_{lbl}" in tbl.columns:
                cols[f"p_{lbl}"] = tbl[f"p_C{m}_{lbl}"].map(lambda v: _fmt_num(v, 4))
        lines += [
            f"### {title} — m = {m}",
            "",
            frame_md(pd.DataFrame(cols, index=tbl.index), digits=4),
            "",
        ]
    return lines


def _sec_etf_scorecard(title: str, df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    tbl = df.set_index("config")
    lines = [f"### {title} — Path Scorecard", ""]
    for m in (60, 84):
        disp = pd.DataFrame(
            {
                "med_W": tbl[f"median_w_{m}"].map(lambda v: _fmt_num(v, 3)),
                "p10_W/B": tbl[f"p10_ratio_{m}"].map(lambda v: _fmt_num(v, 3)),
                "P>1.10": tbl[f"p_ratio_gt_110_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
                "P<0.80": tbl[f"p_ratio_lt_080_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
                "twrDD_min": tbl[f"twr_maxdd_worst_{m}"].map(lambda v: _fmt_num(v, 1, pct=True)),
                "basis_min": tbl[f"basis_loss_worst_{m}"].map(lambda v: _fmt_num(v, 1, pct=True)),
                "relDD_min": tbl[f"rel_maxdd_worst_{m}"].map(lambda v: _fmt_num(v, 1, pct=True)),
                "trail_max": tbl[f"rel_trail_months_worst_{m}"].map(lambda v: _fmt_num(v, 0)),
                "below1_max": tbl[f"rel_below_parity_months_worst_{m}"].map(
                    lambda v: _fmt_num(v, 0)
                ),
                "P(rel<0.8)": tbl[f"p_trail_gt_20_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
                "turn/yr(84m)": tbl[f"turnover_mean_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
            },
            index=tbl.index,
        )
        lines += [f"#### m = {m}", "", frame_md(disp, digits=3), ""]
    lines += [TURNOVER_NOTE, ""]
    return lines


def _sec_etf_decades(title: str, df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    disp = pd.DataFrame(
        {
            "decade": df["decade"],
            "config": df["config"],
            "n": df["n_cohorts"].map(lambda v: _fmt_num(v, 0)),
            "E1_60": df["E1_60"].map(lambda v: _fmt_num(v, 3)),
            "E2_60": df["E2_60"].map(lambda v: _fmt_num(v, 3)),
            "E1_84": df["E1_84"].map(lambda v: _fmt_num(v, 3)),
            "E2_84": df["E2_84"].map(lambda v: _fmt_num(v, 3)),
            "med_W60": df["median_w_60"].map(lambda v: _fmt_num(v, 3)),
            "med_W84": df["median_w_84"].map(lambda v: _fmt_num(v, 3)),
        }
    ).set_index("decade")
    return [f"### {title} — By Decade of Cohort Start", "", frame_md(disp, digits=3), ""]


def _sec_etf_dram(dram_stress: pd.DataFrame, dram_dec: pd.DataFrame) -> list[str]:
    if dram_stress.empty:
        return []
    disp = pd.DataFrame(
        {
            "config": dram_stress["config"],
            "proxy": dram_stress["proxy"],
            "scenario": dram_stress["scenario"],
            "E1_60": dram_stress["E1_60"].map(lambda v: _fmt_num(v, 3)),
            "E2_60": dram_stress["E2_60"].map(lambda v: _fmt_num(v, 3)),
            "E1_84": dram_stress["E1_84"].map(lambda v: _fmt_num(v, 3)),
            "E2_84": dram_stress["E2_84"].map(lambda v: _fmt_num(v, 3)),
            "med_W60": dram_stress["median_w_60"].map(lambda v: _fmt_num(v, 3)),
            "med_W84": dram_stress["median_w_84"].map(lambda v: _fmt_num(v, 3)),
            "close_60": dram_stress["closure_age_med_60"].map(lambda v: _fmt_num(v, 1)),
            "close_84": dram_stress["closure_age_med_84"].map(lambda v: _fmt_num(v, 1)),
        }
    ).set_index("config")
    lines = [
        "## DRAM Stress Matrix (MEM Proxies, Swap Spread 0.7%/yr, Drag & Closure to SMH)",
        "",
        frame_md(disp, digits=3),
        "",
    ]
    if not dram_dec.empty:
        d_disp = pd.DataFrame(
            {
                "decade": dram_dec["decade"],
                "proxy": dram_dec["proxy"],
                "scenario": dram_dec["scenario"],
                "config": dram_dec["config"],
                "n": dram_dec["n_cohorts"].map(lambda v: _fmt_num(v, 0)),
                "E1_60": dram_dec["E1_60"].map(lambda v: _fmt_num(v, 3)),
                "E2_60": dram_dec["E2_60"].map(lambda v: _fmt_num(v, 3)),
                "E1_84": dram_dec["E1_84"].map(lambda v: _fmt_num(v, 3)),
                "E2_84": dram_dec["E2_84"].map(lambda v: _fmt_num(v, 3)),
            }
        ).set_index("decade")
        lines += [
            "### DRAM Stress Matrix — By Decade of Cohort Start",
            "",
            frame_md(d_disp, digits=3),
            "",
        ]
    return lines


def _sec_etf_contrib(contrib_shocks: pd.DataFrame, contrib_dec: pd.DataFrame) -> list[str]:
    if contrib_shocks.empty:
        return []
    disp = pd.DataFrame(
        {
            "config": contrib_shocks["config"],
            "bed": contrib_shocks["bed"],
            "scenario": contrib_shocks["scenario"],
            "n_hit": contrib_shocks["n_hit"].map(lambda v: _fmt_num(v, 0)),
            "hit%": contrib_shocks["hit_share"].map(
                lambda v: _fmt_num(v, 1, pct=True, signed=False)
            ),
            "E1_60": contrib_shocks["E1_60"].map(lambda v: _fmt_num(v, 3)),
            "dE1_60": contrib_shocks["dE1_60"].map(lambda v: _fmt_num(v, 3)),
            "E2_60": contrib_shocks["E2_60"].map(lambda v: _fmt_num(v, 3)),
            "E1_84": contrib_shocks["E1_84"].map(lambda v: _fmt_num(v, 3)),
            "dE1_84": contrib_shocks["dE1_84"].map(lambda v: _fmt_num(v, 3)),
            "E2_84": contrib_shocks["E2_84"].map(lambda v: _fmt_num(v, 3)),
        }
    ).set_index("config")
    lines = [
        "## Contribution Shocks (Broad-Market −30% Drawdown: Pause 6m / 12m, Cut 50% 12m)",
        "",
        frame_md(disp, digits=3),
        "",
    ]
    if not contrib_dec.empty:
        d_disp = pd.DataFrame(
            {
                "decade": contrib_dec["decade"],
                "config": contrib_dec["config"],
                "bed": contrib_dec["bed"],
                "scenario": contrib_dec["scenario"],
                "n": contrib_dec["n_cohorts"].map(lambda v: _fmt_num(v, 0)),
                "n_hit": contrib_dec["n_hit"].map(lambda v: _fmt_num(v, 0)),
                "E1_60": contrib_dec["E1_60"].map(lambda v: _fmt_num(v, 3)),
                "E2_60": contrib_dec["E2_60"].map(lambda v: _fmt_num(v, 3)),
                "E1_84": contrib_dec["E1_84"].map(lambda v: _fmt_num(v, 3)),
                "E2_84": contrib_dec["E2_84"].map(lambda v: _fmt_num(v, 3)),
            }
        ).set_index("decade")
        lines += [
            "### Contribution Shocks — By Decade of Cohort Start",
            "",
            frame_md(d_disp, digits=3),
            "",
        ]
    return lines


def _sec_etf_loo(loo: pd.DataFrame, loo_dec: pd.DataFrame) -> list[str]:
    if loo.empty:
        return []
    disp = pd.DataFrame(
        {
            "config": loo["config"],
            "dropped": loo["dropped_sleeve"],
            "remaining": loo["remaining"],
            "E1_60": loo["E1_60"].map(lambda v: _fmt_num(v, 3)),
            "E2_60": loo["E2_60"].map(lambda v: _fmt_num(v, 3)),
            "E1_84": loo["E1_84"].map(lambda v: _fmt_num(v, 3)),
            "E2_84": loo["E2_84"].map(lambda v: _fmt_num(v, 3)),
            "fragile": loo["fragile"],
        }
    ).set_index("config")
    lines = [
        "## Leave-One-Sleeve-Out Fragility (H2–H4)",
        "",
        "(`fragile = True` when removing that sleeve pushes any of E1_60, E2_60, E1_84, E2_84 < 0.)",
        "",
        frame_md(disp, digits=3),
        "",
    ]
    if not loo_dec.empty:
        d_disp = pd.DataFrame(
            {
                "decade": loo_dec["decade"],
                "config": loo_dec["config"],
                "dropped": loo_dec["dropped_sleeve"],
                "n": loo_dec["n_cohorts"].map(lambda v: _fmt_num(v, 0)),
                "E1_60": loo_dec["E1_60"].map(lambda v: _fmt_num(v, 3)),
                "E2_60": loo_dec["E2_60"].map(lambda v: _fmt_num(v, 3)),
                "E1_84": loo_dec["E1_84"].map(lambda v: _fmt_num(v, 3)),
                "E2_84": loo_dec["E2_84"].map(lambda v: _fmt_num(v, 3)),
                "fragile": loo_dec["fragile"],
            }
        ).set_index("decade")
        lines += [
            "### Leave-One-Sleeve-Out — By Decade of Cohort Start",
            "",
            frame_md(d_disp, digits=3),
            "",
        ]
    return lines


def _sec_etf_thb(thb: pd.DataFrame, thb_dec: pd.DataFrame) -> list[str]:
    if thb.empty:
        return []
    disp = pd.DataFrame(
        {
            "config": thb["config"],
            "bed": thb["bed"],
            "E1_60_USD": thb["E1_60_USD"].map(lambda v: _fmt_num(v, 3)),
            "E1_60_THB": thb["E1_60_THB"].map(lambda v: _fmt_num(v, 3)),
            "E2_60_USD": thb["E2_60_USD"].map(lambda v: _fmt_num(v, 3)),
            "E2_60_THB": thb["E2_60_THB"].map(lambda v: _fmt_num(v, 3)),
            "E1_84_USD": thb["E1_84_USD"].map(lambda v: _fmt_num(v, 3)),
            "E1_84_THB": thb["E1_84_THB"].map(lambda v: _fmt_num(v, 3)),
            "E2_84_USD": thb["E2_84_USD"].map(lambda v: _fmt_num(v, 3)),
            "E2_84_THB": thb["E2_84_THB"].map(lambda v: _fmt_num(v, 3)),
            "medW60_THB": thb["median_w_60_THB"].map(lambda v: _fmt_num(v, 3)),
            "rank_changed": thb["rank_changed"],
        }
    ).set_index("config")
    lines = [
        "## THB Cash-Flow Sensitivity (Fixed THB Converted at FRED DEXTHUS)",
        "",
        frame_md(disp, digits=3),
        "",
    ]
    if not thb_dec.empty:
        d_disp = pd.DataFrame(
            {
                "decade": thb_dec["decade"],
                "config": thb_dec["config"],
                "bed": thb_dec["bed"],
                "n": thb_dec["n_cohorts"].map(lambda v: _fmt_num(v, 0)),
                "E1_60_USD": thb_dec["E1_60_USD"].map(lambda v: _fmt_num(v, 3)),
                "E1_60_THB": thb_dec["E1_60_THB"].map(lambda v: _fmt_num(v, 3)),
                "E1_84_USD": thb_dec["E1_84_USD"].map(lambda v: _fmt_num(v, 3)),
                "E1_84_THB": thb_dec["E1_84_THB"].map(lambda v: _fmt_num(v, 3)),
                "rank_changed": thb_dec["rank_changed"],
            }
        ).set_index("decade")
        lines += [
            "### THB Cash-Flow Sensitivity — By Decade of Cohort Start",
            "",
            frame_md(d_disp, digits=3),
            "",
        ]
    return lines


def _sec_etf_abandon(abandonment: pd.DataFrame, ab_dec: pd.DataFrame) -> list[str]:
    if abandonment.empty:
        return []
    disp = pd.DataFrame(
        {
            "config": abandonment["config"],
            "bed": abandonment["bed"],
            "n_ab60": abandonment["n_ab_60"].map(lambda v: _fmt_num(v, 0)),
            "n_ab84": abandonment["n_ab_84"].map(lambda v: _fmt_num(v, 0)),
            "ab84%": abandonment["abandon_share"].map(
                lambda v: _fmt_num(v, 1, pct=True, signed=False)
            ),
            "age_med": abandonment["abandon_age_med"].map(lambda v: _fmt_num(v, 1)),
            "disc_E1_60": abandonment["disc_E1_60"].map(lambda v: _fmt_num(v, 3)),
            "ab_E1_60": abandonment["aband_E1_60"].map(lambda v: _fmt_num(v, 3)),
            "disc_E2_60": abandonment["disc_E2_60"].map(lambda v: _fmt_num(v, 3)),
            "ab_E2_60": abandonment["aband_E2_60"].map(lambda v: _fmt_num(v, 3)),
            "disc_E1_84": abandonment["disc_E1_84"].map(lambda v: _fmt_num(v, 3)),
            "ab_E1_84": abandonment["aband_E1_84"].map(lambda v: _fmt_num(v, 3)),
            "disc_E2_84": abandonment["disc_E2_84"].map(lambda v: _fmt_num(v, 3)),
            "ab_E2_84": abandonment["aband_E2_84"].map(lambda v: _fmt_num(v, 3)),
        }
    ).set_index("config")
    lines = [
        "## Behavioral Abandonment (Switch to QQQ at W_k/W_B <= 0.75 or TWR DD <= −50%)",
        "",
        frame_md(disp, digits=3),
        "",
    ]
    if not ab_dec.empty:
        d_disp = pd.DataFrame(
            {
                "decade": ab_dec["decade"],
                "config": ab_dec["config"],
                "bed": ab_dec["bed"],
                "n": ab_dec["n_cohorts"].map(lambda v: _fmt_num(v, 0)),
                "n_ab60": ab_dec["n_ab_60"].map(lambda v: _fmt_num(v, 0)),
                "n_ab84": ab_dec["n_ab_84"].map(lambda v: _fmt_num(v, 0)),
                "disc_E1_60": ab_dec["disc_E1_60"].map(lambda v: _fmt_num(v, 3)),
                "ab_E1_60": ab_dec["aband_E1_60"].map(lambda v: _fmt_num(v, 3)),
                "disc_E1_84": ab_dec["disc_E1_84"].map(lambda v: _fmt_num(v, 3)),
                "ab_E1_84": ab_dec["aband_E1_84"].map(lambda v: _fmt_num(v, 3)),
            }
        ).set_index("decade")
        lines += [
            "### Behavioral Abandonment — By Decade of Cohort Start",
            "",
            frame_md(d_disp, digits=3),
            "",
        ]
    return lines


def format_etf_report(
    *,
    final_verdicts: pd.DataFrame,
    u1_table: pd.DataFrame,
    u2_tracking: pd.DataFrame,
    u2_table: pd.DataFrame,
    named_table: pd.DataFrame,
    dram_stress: pd.DataFrame,
    contrib_shocks: pd.DataFrame,
    loo: pd.DataFrame,
    thb: pd.DataFrame,
    abandonment: pd.DataFrame,
    decades: Mapping[str, pd.DataFrame],
    confirm_payload: Mapping[str, Any],
    meta: Mapping[str, Any],
    cfg: dict,
    coverage: Mapping[str, pd.DataFrame] | None = None,
) -> str:
    """Assemble full spec §10 Part B (`etf`) Markdown report."""
    blocks = meta["boot"]["blocks"]
    cov = dict(coverage or {})
    lines = [
        *_sec_etf_read_first(meta, confirm_payload, cfg, cov),
        *_sec_etf_coverage(cov),
        *_sec_provenance(
            {
                "kf_vintage": confirm_payload.get("kf_vintage", "unknown"),
                "kf_shas": confirm_payload.get("kf_shas", {}),
                "gate_warnings": meta.get("loader_warnings", []),
            }
        ),
        *_sec_etf_final_verdicts(final_verdicts),
        *_sec_etf_perf_table(
            "U1 ETF Results (Select Sector SPDRs — R6 Universe)", u1_table, blocks
        ),
        *_sec_etf_scorecard("U1 ETF Results", u1_table),
        *_sec_etf_decades("U1 ETF Results", decades.get("u1", pd.DataFrame())),
        *_sec_etf_u2_tracking(u2_tracking),
        *_sec_etf_perf_table(
            "U2 ETF Results (Industry Proxies — Descriptive Only)", u2_table, blocks
        ),
        *_sec_etf_decades("U2 ETF Results", decades.get("u2", pd.DataFrame())),
        *_sec_etf_perf_table(
            "Named Hypotheses H1–H4 (Descriptive Only — NEVER PASS)", named_table, blocks
        ),
        *_sec_etf_scorecard("Named Hypotheses H1–H4", named_table),
        *_sec_etf_decades("Named Hypotheses H1–H4", decades.get("named", pd.DataFrame())),
        *_sec_etf_dram(dram_stress, decades.get("dram_stress", pd.DataFrame())),
        *_sec_etf_contrib(contrib_shocks, decades.get("contrib_shocks", pd.DataFrame())),
        *_sec_etf_loo(loo, decades.get("loo", pd.DataFrame())),
        *_sec_etf_thb(thb, decades.get("thb", pd.DataFrame())),
        *_sec_etf_abandon(abandonment, decades.get("abandonment", pd.DataFrame())),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _cohort_span(bed: bd.Bed, starts: np.ndarray) -> str:
    if bed.panel.fills is None or not len(starts):
        return "empty"
    a = bed.panel.fills[int(starts[0])].to_period("M")
    b = bed.panel.fills[int(starts[-1])].to_period("M")
    return f"{a}..{b}"


def _build_etf_payload(
    *,
    final_verdicts: pd.DataFrame,
    named_table: pd.DataFrame,
    dram_stress: pd.DataFrame,
    contrib_shocks: pd.DataFrame,
    loo: pd.DataFrame,
    thb: pd.DataFrame,
    abandonment: pd.DataFrame,
    u2_tracking: pd.DataFrame,
    confirm_payload: Mapping[str, Any],
    meta: Mapping[str, Any],
    coverage: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    fv_cols = (
        "prior_verdict",
        "r6_status",
        "final_verdict",
        "U1_E1_60",
        "U1_E2_60",
        "U1_E1_84",
        "U1_E2_84",
        "reason",
    )
    nm_cols = (
        "verdict",
        "E1_60",
        "E2_60",
        "E1_84",
        "E2_84",
        "E1_lo_60",
        "E1_hi_60",
        "E1_lo_84",
        "E1_hi_84",
        "n_eff_60",
        "n_eff_84",
        "p_C60_worst",
        "p_C84_worst",
    )
    return _json_safe(
        {
            "spec_sha": SPEC_BLOB_SHA,
            "git_sha": meta["git_sha"],
            "git_dirty": meta.get("git_dirty"),
            "exploratory": bool(meta.get("exploratory")),
            "generated_utc": meta["generated_utc"],
            "as_of": meta["as_of"],
            "rerun": bool(meta["rerun"]),
            "seed": int(meta["boot"]["seed"]),
            "M": confirm_payload.get("M"),
            "carried": list(meta["carried"]),
            "final_verdicts": {
                str(r["config"]): {c: r[c] for c in fv_cols} for _, r in final_verdicts.iterrows()
            },
            "named_summary": {
                str(r["config"]): {c: r[c] for c in nm_cols}
                for _, r in named_table.iterrows()
                if str(r["config"]) != br.NULL_RULE.name
            },
            "dram_stress": dram_stress.to_dict(orient="records") if not dram_stress.empty else [],
            "contrib_shocks": contrib_shocks.to_dict(orient="records")
            if not contrib_shocks.empty
            else [],
            "loo": loo.to_dict(orient="records") if not loo.empty else [],
            "thb": thb.to_dict(orient="records") if not thb.empty else [],
            "abandonment": abandonment.to_dict(orient="records") if not abandonment.empty else [],
            "u2_tracking": u2_tracking.to_dict(orient="records") if not u2_tracking.empty else [],
            "lookback_coverage": {
                k: v.to_dict(orient="records") for k, v in (coverage or {}).items() if not v.empty
            },
        }
    )


def _etf_stress_targets(
    carried: Sequence[str],
    u1_rules: Mapping[str, sim.Rule],
    u1_table: pd.DataFrame,
    u1_bed: bd.Bed,
    named_rules: Mapping[str, NamedPortfolioRule],
    named_table: pd.DataFrame,
    named_bed: bd.Bed,
    named_starts: np.ndarray,
) -> list[tuple[str, str, sim.Rule, bd.Bed, np.ndarray, Mapping[str, float]]]:
    ep_cols = ("E1_60", "E2_60", "E1_84", "E2_84")
    u1_by_cfg = u1_table.set_index("config")
    nm_by_cfg = named_table.set_index("config")
    targets: list[tuple[str, str, sim.Rule, bd.Bed, np.ndarray, Mapping[str, float]]] = []
    for k in carried:
        if k in u1_rules and k in u1_by_cfg.index:
            ep = {c: float(u1_by_cfg.loc[k, c]) for c in ep_cols}
            targets.append((k, "U1", u1_rules[k], u1_bed, u1_bed.starts, ep))
    for k, rule in named_rules.items():
        ep = {c: float(nm_by_cfg.loc[k, c]) for c in ep_cols}
        targets.append((k, "named", rule, named_bed, named_starts, ep))
    return targets


def _etf_run_panels(
    cfg: dict,
    boot_cfg: dict,
    closes: Mapping[str, pd.Series],
    mem_variants: Mapping[str, pd.Series],
    rf_daily: pd.Series | None,
    carried_set: set[str],
    u1_rules: Mapping[str, sim.Rule],
    u2_rules: Mapping[str, sim.Rule],
    named_rules: Mapping[str, NamedPortfolioRule],
) -> dict[str, Any]:
    u1_bed = bd.build_etf_bed(closes, cfg, rf_daily=rf_daily, universe_map="u1")
    u2_bed = bd.build_etf_bed(closes, cfg, rf_daily=rf_daily, universe_map="u2")
    mem_base = _apply_mem_level_drag(
        mem_variants["equal"], drag_annual=0.0, swap_spread=float(cfg["dram_stress"]["swap_spread"])
    )
    named_bed = bd.build_etf_bed(closes, cfg, mem=mem_base, rf_daily=rf_daily, universe_map="u1")
    named_starts = _shared_named_starts(named_bed, named_rules, cfg)

    u1_builder: EtfBedBuilder | None = None
    if carried_set & set(u1_rules):
        u1_cols = [u1_bed.panel.assets[j] for j in u1_bed.universes["u1"]] + ["B", "M", "RF"]
        u1_builder = EtfBedBuilder(u1_bed, u1_cols, u1_bed.starts, cfg, universe_map="u1")
    named_cols = sorted({tk for r in named_rules.values() for tk in r.weights}) + ["B", "M", "RF"]
    named_builder = EtfBedBuilder(named_bed, named_cols, named_starts, cfg, universe_map="u1")

    s_u1, s_u2, s_nm = np.random.SeedSequence(int(boot_cfg["seed"])).spawn(3)
    u1_table, sims_u1, res_b_u1, dec_u1 = _eval_etf_panel(
        u1_rules,
        u1_bed,
        u1_bed.starts,
        cfg,
        boot_cfg,
        s_u1,
        default_verdict="DESCRIPTIVE",
        input_boot_keys=carried_set,
        builder=u1_builder,
    )
    u2_table, _, _, dec_u2 = _eval_etf_panel(
        u2_rules,
        u2_bed,
        u2_bed.starts,
        cfg,
        boot_cfg,
        s_u2,
        default_verdict="DESCRIPTIVE",
        input_boot_keys=set(),
    )
    named_table, sims_named, res_b_named, dec_named = _eval_etf_panel(
        named_rules,
        named_bed,
        named_starts,
        cfg,
        boot_cfg,
        s_nm,
        default_verdict="HYPOTHESIS",
        input_boot_keys=set(named_rules),
        builder=named_builder,
    )
    sims_by_key: dict[tuple[int, str], sim.SimResult] = {
        **{(id(u1_bed), k): v for k, v in sims_u1.items()},
        **{(id(named_bed), k): v for k, v in sims_named.items()},
    }
    return {
        "u1_bed": u1_bed,
        "u2_bed": u2_bed,
        "named_bed": named_bed,
        "named_starts": named_starts,
        "u1_table": u1_table,
        "u2_table": u2_table,
        "named_table": named_table,
        "sims_by_key": sims_by_key,
        "res_b_u1": res_b_u1,
        "res_b_named": res_b_named,
        "decades": {"named": dec_named, "u1": dec_u1, "u2": dec_u2},
    }


def _etf_meta(
    cfg: dict,
    p: Mapping[str, Any],
    boot_cfg: dict,
    confirm_payload: Mapping[str, Any],
    *,
    carried: list[str],
    n_configs_eval: int,
    loader_warnings: Sequence[str],
    as_of: str | None,
    rerun: bool,
    exploratory: bool,
    lock_problems: Sequence[str],
) -> dict[str, Any]:
    min_firms = int(cfg["min_firms"])
    return {
        "stage": "etf",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "exploratory": bool(exploratory),
        "lock_problems": list(lock_problems),
        "as_of": as_of,
        "rerun": bool(rerun),
        "carried": carried,
        "boot": boot_cfg,
        "M": confirm_payload.get("M"),
        "n_cohorts_u1": len(p["u1_bed"].starts),
        "n_cohorts_u2": len(p["u2_bed"].starts),
        "n_cohorts_named": len(p["named_starts"]),
        "u1_span": _cohort_span(p["u1_bed"], p["u1_bed"].starts),
        "u2_span": _cohort_span(p["u2_bed"], p["u2_bed"].starts),
        "named_span": _cohort_span(p["named_bed"], p["named_starts"]),
        "u1_eligible": _eligible_counts(p["u1_bed"], "u1", min_firms),
        "u2_eligible": _eligible_counts(p["u2_bed"], "u2", min_firms),
        "n_configs_eval": int(n_configs_eval),
        "loader_warnings": list(loader_warnings),
    }


def run_etf(
    cfg: dict,
    *,
    closes: Mapping[str, pd.Series],
    mem_variants: Mapping[str, pd.Series],
    rf_daily: pd.Series | None,
    dexthus: pd.Series,
    kf: kfrench.KFData,
    confirm_payload: Mapping[str, Any],
    u1_configs: Mapping[str, sim.Rule] | None = None,
    u2_configs: Mapping[str, sim.Rule] | None = None,
    boot_override: dict[str, Any] | None = None,
    loader_warnings: Sequence[str] = (),
    as_of: str | None = None,
    rerun: bool = False,
    exploratory: bool = False,
    lock_problems: Sequence[str] = (),
) -> dict[str, Any]:
    """Run Part B ETF stage (pure, no disk writes): U1/R6, U2 tracking + panel, H1-H4 & stresses.

    `exploratory` / `lock_problems` come from `stage_guard` on the CLI path (labels only)."""
    got_spec = confirm_payload.get("spec_sha")
    if got_spec != SPEC_BLOB_SHA:
        raise RuntimeError(
            f"run_etf: confirm_payload spec_sha mismatch: got {got_spec!r}, expected {SPEC_BLOB_SHA!r}"
        )
    boot_cfg = {**cfg["boot"], **(boot_override or {})}
    carried = [str(k) for k in confirm_payload.get("carried", [])]
    raw_u1 = br.CONFIGS if u1_configs is None else u1_configs
    raw_u2 = raw_u1 if u2_configs is None else u2_configs
    u1_rules = {k: _rule_for_etf(v) for k, v in raw_u1.items() if k != br.NULL_RULE.name}
    u2_rules = {k: _rule_for_etf(v) for k, v in raw_u2.items() if k != br.NULL_RULE.name}
    named_rules = _named_rules_from_cfg(cfg)

    u2_tracking = bd.u2_tracking_table(kf, closes, cfg)
    p = _etf_run_panels(
        cfg, boot_cfg, closes, mem_variants, rf_daily, set(carried), u1_rules, u2_rules, named_rules
    )
    u1_by = p["u1_table"].set_index("config")
    u1_metrics = {
        str(k): {c: float(u1_by.loc[k, c]) for c in ("E1_60", "E2_60", "E1_84", "E2_84")}
        for k in u1_rules
        if k in u1_by.index
    }
    coverage = {
        "u1": etf_lookback_coverage(u1_rules, p["u1_bed"], p["u1_bed"].starts, cfg),
        "u2": etf_lookback_coverage(u2_rules, p["u2_bed"], p["u2_bed"].starts, cfg),
    }
    final_verdicts = apply_r6_downgrade(
        confirm_payload, u1_metrics, not_translatable(coverage["u1"])
    )
    targets = _etf_stress_targets(
        carried,
        u1_rules,
        p["u1_table"],
        p["u1_bed"],
        named_rules,
        p["named_table"],
        p["named_bed"],
        p["named_starts"],
    )
    res_b_by_bed = {id(p["u1_bed"]): p["res_b_u1"], id(p["named_bed"]): p["res_b_named"]}
    dram_stress, dec_dram = _run_dram_stress_matrix(
        named_rules, closes, mem_variants, rf_daily, p["named_starts"], cfg
    )
    contrib_shocks, dec_contrib = _run_contrib_shocks(targets, cfg)
    loo, dec_loo = _run_leave_one_sleeve_out(
        named_rules, p["named_bed"], p["res_b_named"], p["named_starts"], cfg
    )
    thb, dec_thb = _run_thb_sensitivity(targets, p["sims_by_key"], res_b_by_bed, dexthus, cfg)
    abandonment, dec_ab = _run_abandonment_table(targets, p["sims_by_key"], res_b_by_bed, cfg)
    decades = {
        **p["decades"],
        "dram_stress": dec_dram,
        "contrib_shocks": dec_contrib,
        "loo": dec_loo,
        "thb": dec_thb,
        "abandonment": dec_ab,
    }
    meta = _etf_meta(
        cfg,
        p,
        boot_cfg,
        confirm_payload,
        carried=carried,
        n_configs_eval=len(u1_rules) + len(named_rules),
        loader_warnings=loader_warnings,
        as_of=as_of,
        rerun=rerun,
        exploratory=exploratory,
        lock_problems=lock_problems,
    )
    report_md = format_etf_report(
        final_verdicts=final_verdicts,
        u1_table=p["u1_table"],
        u2_tracking=u2_tracking,
        u2_table=p["u2_table"],
        named_table=p["named_table"],
        dram_stress=dram_stress,
        contrib_shocks=contrib_shocks,
        loo=loo,
        thb=thb,
        abandonment=abandonment,
        decades=decades,
        coverage=coverage,
        confirm_payload=confirm_payload,
        meta=meta,
        cfg=cfg,
    )
    etf_payload = _build_etf_payload(
        final_verdicts=final_verdicts,
        named_table=p["named_table"],
        dram_stress=dram_stress,
        contrib_shocks=contrib_shocks,
        loo=loo,
        thb=thb,
        abandonment=abandonment,
        u2_tracking=u2_tracking,
        coverage=coverage,
        confirm_payload=confirm_payload,
        meta=meta,
    )
    return {
        "final_verdicts": final_verdicts,
        "u1_table": p["u1_table"],
        "u2_tracking": u2_tracking,
        "u2_table": p["u2_table"],
        "named_table": p["named_table"],
        "dram_stress": dram_stress,
        "contrib_shocks": contrib_shocks,
        "loo": loo,
        "thb": thb,
        "abandonment": abandonment,
        "decades": decades,
        "coverage": coverage,
        "report_md": report_md,
        "etf_payload": etf_payload,
        "meta": meta,
    }


def write_etf_outputs(
    res: Mapping[str, Any],
    *,
    stem: Path,
    etf_json_path: Path | None = ETF_JSON_PATH,
    trials_path: Path | None = TRIALS_PATH,
    as_of: str | None = None,
    rerun: bool = False,
) -> None:
    """Persist ETF-stage `.md`, `.csv`, `.csv.meta.json`, `beat_qqq_etf.json` & ledger row."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = stem.with_suffix(".csv")
    parts = [
        res[key].assign(section=tag)
        for tag, key in (("U1", "u1_table"), ("U2", "u2_table"), ("NAMED", "named_table"))
        if not res[key].empty
    ]
    (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()).to_csv(csv_path, index=False)
    stem.with_suffix(".md").write_text(str(res["report_md"]))

    meta, fv = res["meta"], res["final_verdicts"]
    final_pass = (
        [str(k) for k in fv[fv["final_verdict"] == "PASS"]["config"]] if not fv.empty else []
    )
    runmeta.write_sidecar(
        csv_path,
        runmeta.run_meta(
            as_of=as_of,
            stage="etf",
            spec_sha=SPEC_BLOB_SHA,
            rerun=bool(rerun or meta["rerun"]),
            seed=int(meta["boot"]["seed"]),
            M=meta["M"],
            carried=list(meta["carried"]),
            final_pass=final_pass,
            n_cohorts_u1=int(meta["n_cohorts_u1"]),
            n_cohorts_u2=int(meta["n_cohorts_u2"]),
            n_cohorts_named=int(meta["n_cohorts_named"]),
            loader_warnings=list(meta["loader_warnings"]),
            exploratory=bool(meta.get("exploratory")),
        ),
    )
    exploratory = bool(meta.get("exploratory"))
    if etf_json_path is not None and not exploratory:
        ep = Path(etf_json_path)
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(json.dumps(res["etf_payload"], indent=2, allow_nan=False) + "\n")
    if trials_path is not None:
        note = (
            f"u1_cohorts={meta['n_cohorts_u1']}; named_cohorts={meta['n_cohorts_named']}; "
            f"final_pass={','.join(final_pass) if final_pass else 'NONE'}"
            + (f"; as_of={as_of}" if as_of is not None else "")
        )
        if exploratory:
            note = "EXPLORATORY; " + note
        append_trial(
            Path(trials_path),
            stage="etf",
            configs=int(meta["n_configs_eval"]),
            spec_sha=SPEC_BLOB_SHA,
            git_sha=str(meta["git_sha"]),
            git_dirty=meta.get("git_dirty"),
            rerun=bool(rerun or meta["rerun"]),
            notes=note,
        )


def _extend_rf_with_dff(
    kf_rf: pd.Series, qqq_index: pd.DatetimeIndex, as_of: str | None
) -> tuple[pd.Series, str | None]:
    """Extend KF daily RF past KF's last month using FRED DFF / `_accrual_rows` when needed."""
    import fred

    rf = bd._strip_tz_series(kf_rf)
    last_rf = rf.index.max()
    if qqq_index.max() <= last_rf:
        return rf, None
    try:
        dff = fred.fetch_fred_series("DFF", as_of=as_of).dropna() / 100.0
    except Exception as exc:
        return rf, f"FRED DFF unavailable past {last_rf.date()} ({exc}); forward-filling KF RF"
    if dff.empty:
        return rf, f"FRED DFF empty past {last_rf.date()}; forward-filling KF RF"
    dff_clean = bd._strip_tz_series(dff)
    days = pd.DatetimeIndex(qqq_index).sort_values().unique()
    dff_daily = dff_clean.reindex(days.union(dff_clean.index)).ffill().reindex(
        days
    ) / bd._accrual_rows(days, days)
    tail = dff_daily[dff_daily.index > last_rf].dropna()
    if tail.empty:
        return rf, None
    combined = pd.concat([rf, tail]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.rename(
        "RF"
    ), f"RF extended past KF end ({last_rf.date()}) using FRED DFF ({len(tail)} trading days)"


def _read_confirm_payload(confirm_path: Path | None) -> dict[str, Any]:
    cpath = Path(confirm_path or CONFIRM_PATH)
    if not cpath.exists():
        raise RuntimeError(f"missing confirmation JSON {cpath}: run `--stage confirm` first")
    try:
        payload = json.loads(cpath.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"unreadable confirmation JSON {cpath}: {exc}") from exc
    if payload.get("spec_sha") != SPEC_BLOB_SHA:
        raise RuntimeError(
            f"confirmation JSON spec_sha mismatch: got {payload.get('spec_sha')!r}, "
            f"expected {SPEC_BLOB_SHA!r}"
        )
    return payload


def _load_etf_inputs(
    cfg: dict,
    full_cfg: dict,
    *,
    as_of: str | None,
    confirm_path: Path | None = None,
) -> tuple[
    dict[str, pd.Series],
    dict[str, pd.Series],
    pd.Series,
    pd.Series,
    kfrench.KFData,
    dict[str, Any],
    list[str],
]:
    """Load ETF closes, MEM variants, RF (KF+DFF), DEXTHUS, KFData, and confirm JSON."""
    import collect
    import fred

    confirm_payload = _read_confirm_payload(confirm_path)
    vdir = kfrench.latest_vintage()
    kf = kfrench.load(vdir)
    warnings: list[str] = []
    exp_shas = confirm_payload.get("kf_shas")
    if isinstance(exp_shas, dict) and exp_shas:
        cur_shas = kfrench.sha256s(vdir)
        if dict(cur_shas) != dict(exp_shas):
            warnings.append(
                f"KF vintage {vdir.name} SHA-256 differs from confirmation stage "
                "(U2 tracking and KF RF use current vintage)"
            )

    u1_tks = [str(t) for t in cfg["etf_universe"]["u1"]]
    u2_tks = list(dict.fromkeys(str(t) for t in cfg["etf_universe"]["u2"].values()))
    named_tks = sorted(
        {
            str(tk)
            for info in cfg.get("named", {}).values()
            for tk in info.get("weights", {})
            if str(tk) != "MEM"
        }
        | {str(cfg["dram_stress"]["closure"]["to"])}
    )
    basket_cfg = full_cfg["leverage_test"]["basket"]
    basket_tks = [*[str(m) for m in basket_cfg["members"]], str(basket_cfg["fx"])]
    all_tks = sorted({"QQQ", "SPY", *u1_tks, *u2_tks, *named_tks, *basket_tks})

    closes = collect.completed_closes(collect._download(all_tks, "max"), as_of)
    missing_req = [
        t
        for t in ("QQQ", "SPY", *u1_tks, *named_tks, *basket_tks)
        if t not in closes or closes[t].dropna().empty
    ]
    if missing_req:
        raise bd.DataGateError(f"missing required ETF/basket series: {', '.join(missing_req)}")

    miss_u2 = [t for t in u2_tks if t not in closes or closes[t].dropna().empty]
    if miss_u2:
        warnings.append(f"U2 ticker(s) unavailable on Yahoo (skipped): {', '.join(miss_u2)}")

    mem_variants = bd.build_mem_variants(closes, full_cfg["leverage_test"], cfg)
    qqq_idx = pd.DatetimeIndex(bd._strip_tz_series(closes["QQQ"]).index)
    rf_daily, rf_note = _extend_rf_with_dff(kf.ff_d["RF"], qqq_idx, as_of)
    if rf_note:
        warnings.append(rf_note)

    dexthus = fred.fetch_fred_series("DEXTHUS", as_of=as_of).dropna()
    if dexthus.empty:
        raise bd.DataGateError("missing or empty FRED DEXTHUS series")
    return closes, mem_variants, rf_daily, dexthus, kf, confirm_payload, warnings


# ---- CLI -------------------------------------------------------------------------------


def _default_stem(stage: str, args: argparse.Namespace) -> Path:
    """Output stem; an exploratory run never writes over the published stage outputs."""
    name = f"beat_qqq_test_{stage}"
    if args.as_of is not None:
        name += f"_asof_{args.as_of}"
    if args.exploratory:
        name += "_exploratory"
    stem = Path(args.stem or _ROOT / "data" / name)
    published = (_ROOT / "data" / f"beat_qqq_test_{stage}").resolve()
    if args.exploratory and stem.resolve() == published:
        raise RuntimeError(
            f"--exploratory would overwrite the published {published}.*: pass another --stem"
        )
    return stem


def exploratory_carried_path(stem: Path) -> Path:
    """Carried JSON beside an exploratory design run: data/beat_qqq_test_design_fmpB ->
    data/beat_qqq_carried_fmpB.json; never the default CARRIED_PATH."""
    stem = Path(stem)
    base = "beat_qqq_test_design"
    suffix = stem.name[len(base) :] if stem.name.startswith(base) else f"_{stem.name}"
    out = stem.parent / f"beat_qqq_carried{suffix or '_exploratory'}.json"
    if out.resolve() == Path(CARRIED_PATH).resolve():
        out = stem.parent / "beat_qqq_carried_exploratory.json"
    return out


def _run_etf_cli(args: argparse.Namespace, full_cfg: dict) -> None:
    cfg = full_cfg["beat_qqq_test"]
    problems = stage_guard("etf", exploratory=bool(args.exploratory))
    closes, mem_variants, rf_daily, dexthus, kf, confirm_payload, warnings = _load_etf_inputs(
        cfg, full_cfg, as_of=args.as_of
    )
    res = run_etf(
        cfg,
        closes=closes,
        mem_variants=mem_variants,
        rf_daily=rf_daily,
        dexthus=dexthus,
        kf=kf,
        confirm_payload=confirm_payload,
        loader_warnings=warnings,
        as_of=args.as_of,
        rerun=bool(args.rerun),
        exploratory=bool(args.exploratory),
        lock_problems=problems,
    )
    write_etf_outputs(
        res,
        stem=_default_stem("etf", args),
        etf_json_path=None if args.as_of is not None else ETF_JSON_PATH,
        trials_path=TRIALS_PATH,
        as_of=args.as_of,
        rerun=bool(args.rerun),
    )
    print(res["report_md"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pre-registered test of 43 portfolio procedures vs QQQ (spec v2 4cd45c6)."
    )
    p.add_argument(
        "--stage",
        required=True,
        choices=("design", "confirm", "etf"),
        help="Stage to run: design (1985-2026), confirm (sealed 1932-1984), or etf (Part B).",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Download fresh Ken French zips into data/.cache/kfrench/<today>/ before running.",
    )
    p.add_argument(
        "--rerun",
        action="store_true",
        help="Mark this run as a rerun in analysis/beat_qqq_trials.csv.",
    )
    p.add_argument(
        "--stem",
        default=None,
        help="Output path stem (default: data/beat_qqq_test_<stage>).",
    )
    p.add_argument(
        "--as-of",
        type=ta.iso_date,
        default=None,
        help="YYYY-MM-DD: ignore Yahoo/FRED/FMP bars after this date.",
    )
    p.add_argument(
        "--exploratory",
        action="store_true",
        help=(
            "design/etf only: run despite a spec-lock mismatch or uncommitted edits to "
            "src/beat_qqq*.py, src/kfrench.py or config/run.yaml; labels the report and ledger "
            "row EXPLORATORY, writes data/beat_qqq_test_<stage>_exploratory.* and no hand-off JSON."
        ),
    )
    p.add_argument(
        "--b-source",
        choices=B_SOURCES,
        default="yahoo",
        help=(
            "design + --exploratory only: QQQ vendor for B from the splice (fmp = FMP "
            "dividend-adjusted, Yahoo then the gate's second source; ruling R29)."
        ),
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "confirm" and args.exploratory:
        parser.error("--exploratory is not allowed with --stage confirm (the sealed stage)")
    if args.stage == "confirm" and args.download:
        parser.error("--download is not allowed with --stage confirm (finding SEAL-3)")
    if args.b_source != "yahoo" and (args.stage != "design" or not args.exploratory):
        parser.error("--b-source fmp needs --stage design and --exploratory (ruling R29)")
    full_cfg = load_run_config()
    cfg = full_cfg["beat_qqq_test"]
    if args.stage == "etf":
        _run_etf_cli(args, full_cfg)
        return

    if args.stage == "confirm":
        stem = Path(args.stem or _ROOT / "data" / "beat_qqq_test_confirm")
        res = execute_confirm(
            cfg,
            stem=stem,
            rerun=bool(args.rerun),
            download=bool(args.download),
            as_of=args.as_of,
        )
        print(res["report_md"])
        return

    problems = stage_guard("design", exploratory=bool(args.exploratory))
    stem = _default_stem("design", args)
    kf, vdir, closes, warnings, qqq_divs, gate_aborts = _load_design_inputs(
        cfg,
        download=bool(args.download),
        as_of=args.as_of,
        b_source=str(args.b_source),
        exploratory=bool(args.exploratory),
    )
    res = run_design(
        cfg,
        kf=kf,
        closes=closes,
        vdir=vdir,
        gate_warnings=warnings,
        qqq_divs=qqq_divs,
        as_of=args.as_of,
        exploratory=bool(args.exploratory),
        lock_problems=problems,
        b_source=str(args.b_source),
        gate_aborts=gate_aborts,
    )
    carried_out = exploratory_carried_path(stem) if args.exploratory else CARRIED_PATH
    write_design_outputs(
        res,
        stem=stem,
        carried_path=None if args.as_of is not None else carried_out,
        trials_path=TRIALS_PATH,
        as_of=args.as_of,
        rerun=bool(args.rerun),
    )
    print(res["report_md"])


if __name__ == "__main__":
    main()
