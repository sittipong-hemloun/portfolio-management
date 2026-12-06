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
- `etf`: Part B ETF stage & named hypotheses H1-H4 (Task 11).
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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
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
CONFIRM_A09_MIN_MONTHS = 60  # spec appendix ก & decision #11: A09 uses 60m min window in confirm
R5_DEFAULT_EVAL_START = "1945-01"
R5_STEP_MONTHS = 60
TRIALS_COLUMNS: tuple[str, ...] = (
    "run_utc",
    "stage",
    "configs",
    "spec_sha",
    "git_sha",
    "rerun",
    "notes",
)
HAC_FLAG_RATIO = 0.80  # flag HAC SE when more than 20% below bootstrap SE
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


def _count_ledger_trials(trials_path: Path | None) -> int:
    if trials_path is None or not trials_path.exists():
        return 0
    total = 0
    try:
        with trials_path.open(newline="") as f:
            for row in csv.DictReader(f):
                val = row.get("configs", "").strip()
                if val.isdigit():
                    total += int(val)
    except OSError:
        return 0
    return total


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
    repo_root: Path = _ROOT, trials_path: Path | None = TRIALS_PATH
) -> tuple[int, str]:
    """Count earlier portfolio/signal trials in this repo for DSR's M (spec section 7).

    Returns (count, method_description). Counts fixed arms from earlier repo test scripts
    plus prior ledger rows; falls back cleanly to 0 on an empty directory.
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
    ledger_n = _count_ledger_trials(trials_path)
    if ledger_n:
        total += ledger_n
        parts.append(f"prior_ledger={ledger_n}")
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
    notes: str = "",
) -> None:
    """Append one run record to the tracked trial ledger CSV (creates header if missing)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not p.exists()) or p.stat().st_size == 0
    row = [
        datetime.now(UTC).isoformat(timespec="seconds"),
        str(stage),
        str(int(configs)),
        str(spec_sha),
        str(git_sha),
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
    M = max(m_floor, k + int(prior_trials))
    sr0 = st.expected_max_sharpe(ir_var, M, rho_bar)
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
    s_stepm, s_spa60, s_spa84 = seq.spawn(3)
    stepm_res = _run_stepm(keys, C60, C84, float(cfg["stepm_alpha"]), blocks, B, s_stepm)
    spa_60 = _run_spa_grid(C60, blocks, B, s_spa60)
    spa_84 = _run_spa_grid(C84, blocks, B, s_spa84)
    pbo_res = _run_pbo(C60, cfg)
    dsr_res = _run_dsr(keys, C60, cfg, prior_trials, prior_method)
    spa_consistent = max(spa_60["worst"]["consistent"], spa_84["worst"]["consistent"])
    return {
        "stepm": stepm_res,
        "spa_C60": spa_60,
        "spa_C84": spa_84,
        "spa_consistent": float(spa_consistent),
        "spa_gate_rule": "max consistent p across C(60) & C(84) and all blocks",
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
        "- **Stage:** `design` (in-sample selection period — **cannot produce `PASS`**, "
        "only `CARRY` to sealed 1932–1984 confirmation, `UNPROVEN`, or `FAIL`).",
        f"- **Spec lock:** `SPEC_BLOB_SHA = {SPEC_BLOB_SHA}` (`docs/superpowers/specs/2026-12-05-beat-qqq-procedure-test-design.md`).",
        f"- **Run UTC / git:** `{meta['generated_utc']}` | `git_sha = {meta['git_sha']}`"
        + (f" | `as_of = {meta['as_of']}`" if meta.get("as_of") else ""),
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
        f"- `{float(cfg['qqq_er']):.2%}/yr` ER before `{cfg['qqq_splice']}`; `QQQ` dividend-adjusted close "
        "from the splice onward; `^IXIC` used only for pre-1985-10 signal history (never outcomes).",
        f"- **Bootstrap & seed:** `seed = {boot['seed']}`, `output_B = {boot['output_B']}`, "
        f"`cohort_B = {boot['cohort_B']}`, `cohort_block = {boot['cohort_block']}`, "
        f"block grid = `{boot['blocks']}`. Decisions use the **worst p-value and widest SE** across blocks "
        "(`t_C60` / `t_C84` = `mean(C) / max_block(se_boot)`).",
        f"- **Confidence intervals & `n_eff`:** All design-stage 90% CIs and `n_eff` come from "
        f"circular cohort-block bootstrap (`block={boot['cohort_block']}`) and are **โดยประมาณ (approximate)** "
        "(input bootstrap runs only on carried configs in confirm stage).",
        "- **HAC cross-check:** Newey-West & Hansen-Hodrick SEs on overlapping cohort log wealth "
        "differences (`lag = m - 1`) are cross-checks only; rows are flagged when either is `> 20%` below "
        "the matching cohort-block bootstrap SE.",
        f"- **DSR trial count `M`:** `M = {dsr['M']}` = `max(m_floor={dsr['m_floor']}, "
        f"K={dsr['k_configs']} + prior_trials={dsr['prior_trials']})`. "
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
        "| Block | StepM rej (h=60 / h=84 / both) | SPA C(60) [L / C / U] | SPA C(84) [L / C / U] |",
        "|---|---|---|---|",
    ]
    for lbl, sb in family["stepm"]["by_block"].items():
        s60 = family["spa_C60"]["by_block"][lbl]
        s84 = family["spa_C84"]["by_block"][lbl]
        lines.append(
            f"| `{lbl}` | {len(sb['rejected_60'])} / {len(sb['rejected_84'])} / {len(sb['rejected_both'])} | "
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
    if block_reason is not None:
        lines.append(f"  - Carry blocked by family gate: `{block_reason}`.")
    elif not carried:
        lines.append("  - No candidate config was right-signed at both m=60 and m=84.")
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
        f"| DSR parameters (C60 monthly IR) | `M={dsr['M']}`, `rho_bar={dsr['rho_bar']:.3f}`, "
        f"`ir_var={dsr['ir_var']:.5f}`, `SR0={dsr['sr0']:.4f}` | "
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
                "turn/yr": tbl[f"turnover_mean_{m}"].map(
                    lambda v: _fmt_num(v, 1, pct=True, signed=False)
                ),
            },
            index=tbl.index,
        )
        lines += [f"### Scorecard m = {m}", "", frame_md(disp, digits=3), ""]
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
) -> dict[str, Any]:
    shas = dict(kf_shas) if kf_shas is not None else (kfrench.sha256s(vdir) if vdir else {})
    fills = bed.panel.fills
    last_s = str(fills[int(bed.starts[-1])].to_period("M")) if fills is not None else ""
    return {
        "stage": "design",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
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
) -> dict[str, Any]:
    """Run the design stage (1985-11..2026-09) on `kf` and `closes`. Pure (no disk writes)."""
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
    sens_df, r3 = _run_sensitivities(sens_targets, cand_map, kf, closes, bed, table, cfg, qqq_divs)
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
    )
    flex_df, supp_df = pd.DataFrame(flex_rows), pd.DataFrame(supp_rows)
    return {
        "table": table,
        "family": family,
        "carried": carried,
        "flex": flex_df,
        "sensitivities": sens_df,
        "r3": r3,
        "supp_60": supp_df,
        "report_md": format_design_report(
            table, family, carried, supp_df, flex_df, sens_df, r3, meta, cfg
        ),
        "carried_payload": _build_carried_payload(table, carried, family, r3, sens_df, meta),
        "meta": meta,
    }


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
    res["table"].to_csv(csv_path, index=False)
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
    )
    runmeta.write_sidecar(csv_path, sidecar)

    if carried_path is not None:
        cp = Path(carried_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(res["carried_payload"], indent=2, allow_nan=False) + "\n")

    if trials_path is not None:
        note = "carried=" + (",".join(res["carried"]) if res["carried"] else "NONE")
        if as_of is not None:
            note += f"; as_of={as_of}"
        append_trial(
            Path(trials_path),
            stage="design",
            configs=int(meta["n_configs"]),
            spec_sha=SPEC_BLOB_SHA,
            git_sha=str(meta["git_sha"]),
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


def _load_design_inputs(
    cfg: dict, *, download: bool, as_of: str | None
) -> tuple[kfrench.KFData, Path, dict[str, pd.Series], list[str], pd.Series | None]:
    """Load KF vintage, Yahoo ^NDX/^IXIC/QQQ, FRED NASDAQ100, FMP QQQ, and run the data gate."""
    import collect
    import fred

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
    qqq_second = _fetch_fmp_qqq(as_of=as_of)
    warnings = bd.gate(
        kf,
        ndx=closes["^NDX"],
        ndx_second=ndx_second,
        qqq=closes["QQQ"],
        qqq_second=qqq_second,
        min_firms=int(cfg["min_firms"]),
        ndx_splice=str(cfg["qqq_splice"]),
    )
    qqq_divs = _fetch_qqq_div_yield(as_of=as_of)
    return kf, vdir, closes, warnings, qqq_divs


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


def check_spec_lock(
    spec_path: Path = SPEC_PATH,
    src_glob: str = "src/beat_qqq*.py",
    *,
    repo_root: Path | None = None,
    expected_sha: str = SPEC_BLOB_SHA,
) -> None:
    """Verify spec blob SHA matches `expected_sha` and `src_glob` has no uncommitted edits."""
    root = Path(repo_root) if repo_root is not None else _ROOT
    sp = Path(spec_path)
    if not sp.is_absolute():
        sp = root / sp
    if not sp.exists():
        raise RuntimeError(f"spec lock: spec file not found at {sp}")

    ho = subprocess.run(
        ["git", "hash-object", str(sp)], capture_output=True, text=True, timeout=5, cwd=root
    )
    if ho.returncode != 0:
        raise RuntimeError(f"spec lock: git hash-object failed for {sp}: {ho.stderr.strip()}")
    got_sha = ho.stdout.strip()
    if got_sha != expected_sha:
        raise RuntimeError(f"spec lock mismatch: {sp} has blob {got_sha}, expected {expected_sha}")

    st_proc = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        capture_output=True,
        text=True,
        timeout=5,
        cwd=root,
    )
    if st_proc.returncode != 0:
        raise RuntimeError(f"spec lock: git status failed in {root}: {st_proc.stderr.strip()}")
    dirty = sorted(
        {p for p in _parse_porcelain_paths(st_proc.stdout) if fnmatch.fnmatch(p, src_glob)}
    )
    if dirty:
        raise RuntimeError(
            f"spec lock: uncommitted changes matching {src_glob}: {', '.join(dirty)}"
        )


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
        f"- **Run UTC / git:** `{meta['generated_utc']}` | `git_sha = {meta['git_sha']}` | `rerun = {meta['rerun']}`.",
        f"- **Design provenance:** `seed = {carried_payload.get('seed')}`, `M = {carried_payload.get('M')}`, "
        f"`PBO = {_fmt_num(fam.get('pbo'), 4)}`, `SPA consistent p = {_fmt_num(fam.get('spa_consistent'), 4)}`.",
        "- **Confirmation data integrity:** `confirm_data_touched = False` (no 1932–1984 bed built, "
        "no 1932–1984 simulation, placebo, input bootstrap, or R5 walk-forward executed).",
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
                "R4_pass": cand["R4_pass"],
            },
            index=cand.index,
        )
        lines += [
            "## R4 — Placebo Medians (Matched Mechanics)",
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
                    "turn/yr": tbl[f"turnover_mean_{m}_{tag}"].map(
                        lambda v: _fmt_num(v, 1, pct=True, signed=False)
                    ),
                },
                index=tbl.index,
            )
            lines += [f"### Scorecard vs {label} — m = {m}", "", frame_md(disp, digits=3), ""]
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
        f"- **Run UTC / git:** `{meta['generated_utc']}` | `git_sha = {meta['git_sha']}` | `rerun = {meta['rerun']}`.",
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


def execute_confirm(
    cfg: dict,
    *,
    spec_path: Path = SPEC_PATH,
    src_glob: str = "src/beat_qqq*.py",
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
    """Locked 7-step `--stage confirm` pipeline (spec lock -> carried/SHA -> rerun -> run -> write)."""
    check_spec_lock(
        spec_path, src_glob=src_glob, repo_root=repo_root, expected_sha=expected_spec_sha
    )
    vdir: Path | None = None
    if kf_shas_override is not None:
        current_shas = dict(kf_shas_override)
    else:
        vdir = (
            kfrench.download(datetime.now(UTC).strftime("%Y-%m-%d"))
            if download
            else kfrench.latest_vintage()
        )
        current_shas = kfrench.sha256s(vdir)

    carried_payload = validate_carried_json(
        carried_path, expected_kf_shas=current_shas, expected_spec_sha=expected_spec_sha
    )
    is_rerun = check_confirm_rerun(trials_path, rerun=rerun)

    carried = carried_payload.get("carried", [])
    kf: kfrench.KFData | None = None
    closes: Mapping[str, pd.Series] | None = None
    if carried:
        kf = (
            kf_override
            if kf_override is not None
            else kfrench.load(vdir or kfrench.latest_vintage())
        )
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


# ---- CLI -------------------------------------------------------------------------------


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
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.stage == "etf":
        raise NotImplementedError("stage 'etf' (Part B) is implemented in Task 11")

    cfg = load_run_config()["beat_qqq_test"]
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

    kf, vdir, closes, warnings, qqq_divs = _load_design_inputs(
        cfg, download=bool(args.download), as_of=args.as_of
    )
    res = run_design(
        cfg,
        kf=kf,
        closes=closes,
        vdir=vdir,
        gate_warnings=warnings,
        qqq_divs=qqq_divs,
        as_of=args.as_of,
    )
    default_name = f"beat_qqq_test_{args.stage}"
    if args.as_of is not None:
        default_name += f"_asof_{args.as_of}"
    stem = Path(args.stem or _ROOT / "data" / default_name)
    write_design_outputs(
        res,
        stem=stem,
        carried_path=None if args.as_of is not None else CARRIED_PATH,
        trials_path=TRIALS_PATH,
        as_of=args.as_of,
        rerun=bool(args.rerun),
    )
    print(res["report_md"])


if __name__ == "__main__":
    main()
