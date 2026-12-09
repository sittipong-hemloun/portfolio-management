"""Dip-add stress: what "add MORE money after a big drop" does to the H1-H4 paths vs QQQ.

Owner's answer (2026-12-07) to "your path falls -60% within 18 months - what do you do?":
"เติมเพิ่มหนักขึ้น" (add more, harder). This module measures that behaviour as a locked rule
on top of each lab idea, against QQQ receiving the very same cash on the very same dates.

Pre-registered 2026-12-07 BEFORE the first run (never tuned to a result):
  - Base plan: the lab yardstick's 20:80 lump + 60 monthly contributions (60m horizon).
  - Rule grid (all shown, none selected): portfolio TWR drawdown known at month-end
    `<= trigger` (-30% or -50%) starts an episode of `months` (6 or 12) extra contributions of
    `k` (1x or 2x) the plan's monthly amount; one episode at a time, re-armed only after the
    drawdown recovers above the trigger. 8 rules -> `TRIALS = 8` in the ledger (row S001).
  - Kill-switch variant: no new money (base or extra) into a pillar whose trailing 24-month
    month-end return vs QQQ is <= -40% while it closes below its SMA200 (growth_replay's
    `killswitch_cap` rule); its share goes to the other pillars, or to cash (FRED DFF) if none.
  - Scenarios per idea (007-010 = H1-H4):
      base      the idea as pre-registered (2003/2004-2026)
      drag8     MEM with an extra 8%/yr drag (a badly tracking / costly memory wrapper)
      broken:X  MEM replaced by a fund whose theme broke for years: TAN, ARKK, KWEB, ICLN
                (H1 becomes 100% X) - the martingale trap of adding into a broken pillar
      ext       pre-inception proxies, cohorts starting before the idea's `oos_before`
  - Metrics per rule: terminal wealth vs QQQ on identical flows (E1 = log median ratio,
    E2 = beat share - 50%), wealth / money put in, money-weighted IRR (both), worst window,
    TWR max DD, and the extra cash the rule asked for, in months of the plan's DCA and in
    THB at the owner's 7,500 THB a month.

Facts only: never a target weight, a trade, or a recommended k / trigger / months.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "config"))

from digest import frame_md  # noqa: E402
from lab.engine import (  # noqa: E402
    DipAddRule,
    IdeaSpec,
    LabPanel,
    PreparedIdea,
    WeightsFn,
    _approx_neff,
    _rate_vec,
    _simulate_lab_window,
    build_lab_panel,
    prepare_idea,
)

RULES: tuple[DipAddRule, ...] = tuple(
    DipAddRule(trigger=tr, k=k, months=n)
    for tr in (-0.30, -0.50)
    for k in (1.0, 2.0)
    for n in (6, 12)
)
TRIALS = len(RULES)
BROKEN: tuple[str, ...] = ("TAN", "ARKK", "KWEB", "ICLN")
DRAG_STRESS = 0.08
KS_LOOKBACK = 24
KS_REL = -0.40
MONTHLY_THB = 7500.0
HORIZON = 60
INITIAL_SHARE = 0.20
OUT_STEM = _ROOT / "data" / "ideas" / "dip_add_stress"


def killswitch_matrix(
    prep: PreparedIdea,
    *,
    bench: str = "QQQ",
    lookback: int = KS_LOOKBACK,
    rel_threshold: float = KS_REL,
) -> np.ndarray:
    """(rows x assets) bool: pillar blocked at month-end t when its trailing `lookback`-month
    return vs `bench` is `<= rel_threshold` AND it closes below SMA200 (`sig_ext < 0`).
    Reads month-end closes up to t only."""
    sp = prep.sub.sig_px
    n = len(sp)
    out = np.zeros((n, len(prep.assets)), dtype=bool)
    if bench not in sp.columns:
        return out
    b = sp[bench].to_numpy(dtype=float)
    for j, tk in enumerate(prep.assets):
        p = sp[tk].to_numpy(dtype=float)
        ext = prep.sub.sig_ext[tk].to_numpy(dtype=float)
        for t in range(lookback, n):
            lo = t - lookback
            if not (p[lo] > 0 and b[lo] > 0 and np.isfinite(p[t]) and np.isfinite(b[t])):
                continue
            rel = (p[t] / p[lo]) / (b[t] / b[lo]) - 1.0
            if rel <= rel_threshold and np.isfinite(ext[t]) and ext[t] < 0.0:
                out[t, j] = True
    return out


def monthly_irr(flows: Sequence[float]) -> float:
    """Annualised money-weighted return of monthly `flows` (negative = money in), by bisection."""
    cf = np.asarray(flows, dtype=float)
    if not (np.any(cf < 0) and np.any(cf > 0)):
        return float("nan")
    t = np.arange(len(cf), dtype=float)

    def npv(r: float) -> float:
        return float(np.sum(cf / (1.0 + r) ** t))

    lo, hi = -0.99, 1.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return float("nan")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid)
        if abs(f_mid) < 1e-12:
            break
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (1.0 + 0.5 * (lo + hi)) ** 12 - 1.0


def _flows(initial_share: float, contribs: np.ndarray, terminal: float) -> list[float]:
    h = len(contribs)
    cf = [0.0] * (h + 1)
    cf[0] -= initial_share
    for m in range(h):
        cf[m] -= float(contribs[m])
    cf[h] += terminal
    return cf


def evaluate_dip_add(
    spec: IdeaSpec,
    prep: PreparedIdea,
    rules: Sequence[DipAddRule | None],
    *,
    killswitch: bool = False,
    horizon: int = HORIZON,
    initial_share: float = INITIAL_SHARE,
    start_window: tuple[pd.Timestamp | None, pd.Timestamp | None] = (None, None),
    monthly_thb: float = MONTHLY_THB,
) -> pd.DataFrame:
    """One row per rule (None = the plain plan): the idea vs QQQ on identical cash flows."""
    dates = prep.sub.sig_dates
    lo, hi = start_window
    starts = [
        i
        for i in range(max(len(dates) - horizon, 0))
        if (lo is None or dates[i] >= lo) and (hi is None or dates[i] < hi)
    ]
    if not starts:
        return pd.DataFrame()
    rates = _rate_vec(prep.sub.cash_rate, dates)
    ks = killswitch_matrix(prep) if killswitch else None
    monthly_rep = (1.0 - initial_share) / horizon
    rows: list[dict[str, object]] = []
    for rule in rules:
        term_p, term_q, mult_p, mult_q, irr_p, irr_q, dds, extra = ([] for _ in range(8))
        for i in range(len(starts)):
            s = starts[i]
            end = s + horizon + 1
            ones = np.ones(end - s)
            po = _simulate_lab_window(
                prep.px_all[s:end],
                prep.dd_all[s : s + horizon],
                prep.w_all[s : s + horizon],
                prep.c_all[s : s + horizon],
                rates[s:end],
                ones,
                horizon=horizon,
                initial_share=initial_share,
                cost_bps=spec.cost_bps,
                rebalance_mode=spec.rebalance_mode,
                band_pp=spec.band_pp,
                deep_dip_dd=spec.deep_dip_dd,
                deep_dip_cap=spec.deep_dip_cap,
                dip_rule=rule,
                blocked=None if ks is None else ks[s : s + horizon],
            )
            contribs = np.asarray(po["contribs"], dtype=float)
            qo = _simulate_lab_window(
                prep.qqq_px_all[s:end, None],
                np.zeros((horizon, 1)),
                np.ones((horizon, 1)),
                np.zeros(horizon),
                rates[s:end],
                ones,
                horizon=horizon,
                initial_share=initial_share,
                cost_bps=spec.cost_bps,
                rebalance_mode="cashflow",
                band_pp=0.0,
                deep_dip_dd=0.25,
                deep_dip_cap=0.15,
                contrib_path=contribs,
            )
            tp, tq = float(po["mult_end"]), float(qo["mult_end"])
            tot = float(po["total_contrib"])
            term_p.append(tp)
            term_q.append(tq)
            mult_p.append(tp / tot)
            mult_q.append(tq / tot)
            irr_p.append(monthly_irr(_flows(initial_share, contribs, tp)))
            irr_q.append(monthly_irr(_flows(initial_share, contribs, tq)))
            dds.append(float(po["twr_dd"]))
            extra.append((tot - 1.0) / monthly_rep)
        tp_a, tq_a = np.asarray(term_p), np.asarray(term_q)
        ex = np.asarray(extra)
        rows.append(
            {
                "rule": "plan only" if rule is None else rule.label,
                "killswitch": killswitch,
                "starts": len(starts),
                "first_start": dates[starts[0]].strftime("%Y-%m"),
                "last_start": dates[starts[-1]].strftime("%Y-%m"),
                "n_eff": _approx_neff(np.log(tp_a / tq_a), horizon=horizon),
                "E1": math.log(float(np.median(tp_a)) / float(np.median(tq_a))),
                "E2": float(np.mean(tp_a > tq_a + 1e-12)) - 0.5,
                "mult_med": float(np.median(mult_p)),
                "qqq_mult_med": float(np.median(mult_q)),
                "mult_worst": float(np.min(mult_p)),
                "qqq_mult_worst": float(np.min(mult_q)),
                "irr_med": float(np.nanmedian(irr_p)),
                "qqq_irr_med": float(np.nanmedian(irr_q)),
                "twr_dd_max": float(np.min(dds)),
                "episode_share": float(np.mean(ex > 1e-9)),
                "extra_m_med": float(np.median(ex)),
                "extra_m_p90": float(np.percentile(ex, 90)),
                "extra_m_max": float(np.max(ex)),
                "extra_thb_p90": float(np.percentile(ex, 90)) * monthly_thb,
                "extra_thb_max": float(np.max(ex)) * monthly_thb,
            }
        )
    return pd.DataFrame(rows)


def _swap_mem(spec: IdeaSpec, weights_fn: WeightsFn, to: str) -> tuple[IdeaSpec, WeightsFn]:
    """The same idea with `MEM` replaced by ticker `to` (same weight, same rule)."""
    tickers = tuple(to if t == "MEM" else t for t in spec.tickers)

    def fn(panel: LabPanel, t: int) -> Mapping[str, float]:
        w = dict(weights_fn(panel, t))
        if "MEM" in w:
            w[to] = w.pop("MEM")
        return w

    return replace(spec, tickers=tickers, proxy_legs=(), slug=f"{spec.slug}_broken_{to}"), fn


def _prepare(spec: IdeaSpec, weights_fn: WeightsFn, *, extend: bool = False) -> PreparedIdea:
    from lab.registry import _fetch_closes_for_idea

    closes, cash_rate, fx_rate = _fetch_closes_for_idea(spec, None, extend_proxy=extend)
    panel = build_lab_panel(
        closes, benchmark="QQQ" if extend else "SPY", cash_rate=cash_rate, fx_rate=fx_rate
    )
    return prepare_idea(spec, panel, weights_fn, bench="QQQ", verify_lookahead=True)


def run(idea_ids: Sequence[str]) -> pd.DataFrame:
    """Every pre-registered scenario x rule x kill-switch for the given lab ideas."""
    from lab.registry import _find_idea_path, load_idea_module

    rules: list[DipAddRule | None] = [None, *RULES]
    frames: list[pd.DataFrame] = []
    for iid in idea_ids:
        spec, wfn = load_idea_module(_find_idea_path(iid))
        scenarios: list[tuple[str, IdeaSpec, WeightsFn, bool, tuple]] = [
            ("base", spec, wfn, False, (None, None)),
            ("drag8", replace(spec, mem_extra_drag=DRAG_STRESS), wfn, False, (None, None)),
        ]
        if "MEM" in spec.tickers:
            for b in BROKEN:
                s2, f2 = _swap_mem(spec, wfn, b)
                scenarios.append((f"broken:{b}", s2, f2, False, (None, None)))
        if spec.proxy_legs and spec.oos_before:
            scenarios.append(("ext", spec, wfn, True, (None, pd.Timestamp(spec.oos_before))))
        for name, s, f, ext, window in scenarios:
            if name == "drag8" and "MEM" not in s.tickers:
                continue
            prep = _prepare(s, f, extend=ext)
            for ks in (False, True):
                df = evaluate_dip_add(s, prep, rules, killswitch=ks, start_window=window)
                if df.empty:
                    continue
                df.insert(0, "scenario", name)
                df.insert(0, "idea", f"{spec.id}_{spec.slug}")
                frames.append(df)
            print(f"done {spec.id} {name}", flush=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def format_md(df: pd.DataFrame) -> str:
    lines = [
        "# Dip-Add Stress: adding more after a drawdown, H1-H4 vs QQQ on identical cash flows",
        "",
        "> **เพื่อการศึกษาเชิงทฤษฎีเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน** — rules and scenarios "
        "pre-registered in `src/lab/dip_add.py` before the first run; every rule is shown, none "
        "is picked. H1-H4 are hindsight-selected (descriptive only).",
        "",
        "- `E1` = log(median terminal wealth / QQQ's on the same flows); `E2` = share of windows "
        "beating QQQ - 50%. `mult` = terminal wealth / all money put in. `irr` = money-weighted "
        "annual return. `extra_m_*` = extra contributions in months of the plan's DCA; "
        f"`extra_thb_*` at {MONTHLY_THB:,.0f} THB a month.",
        "- `killswitch=True`: no new money into a pillar 24m <= -40% vs QQQ and below SMA200.",
        "",
    ]
    cols = [
        "rule",
        "starts",
        "E1",
        "E2",
        "mult_med",
        "qqq_mult_med",
        "mult_worst",
        "qqq_mult_worst",
        "irr_med",
        "qqq_irr_med",
        "twr_dd_max",
        "episode_share",
        "extra_m_p90",
        "extra_m_max",
        "extra_thb_max",
    ]
    for (idea, scen, ks), g in df.groupby(["idea", "scenario", "killswitch"], sort=False):
        span = f"{g['first_start'].iloc[0]}..{g['last_start'].iloc[0]} starts"
        lines += [
            f"## {idea} — `{scen}` — kill-switch {'ON' if ks else 'off'} ({span})",
            "",
            frame_md(g.set_index("rule")[cols[1:]], digits=3),
            "",
        ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    import runmeta
    from lab.registry import upsert_ledger

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ids", default="007,008,009,010", help="comma-separated lab idea IDs")
    p.add_argument("--no-ledger", action="store_true", help="do not write ledger row S001")
    args = p.parse_args(argv)
    ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    df = run(ids)
    OUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_STEM.with_suffix(".csv"), index=False)
    OUT_STEM.with_suffix(".md").write_text(format_md(df))
    runmeta.write_sidecar(OUT_STEM.with_suffix(".csv"), runmeta.run_meta(ids=ids))
    if not args.no_ledger and not df.empty:
        upsert_ledger(_ledger_row(notes=ledger_note(df)))
    print(f"wrote {OUT_STEM.with_suffix('.md')}")


def ledger_note(df: pd.DataFrame) -> str:
    """One line for the ledger: how often a dip-add rule beat the plain plan (same scenario,
    same kill-switch setting) on E1 vs QQQ, and the largest p90 extra cash it asked for."""
    up_base = up_broken = n_base = n_broken = 0
    for (_, scen, _ks), g in df.groupby(["idea", "scenario", "killswitch"], sort=False):
        plan = g[g["rule"] == "plan only"]
        if plan.empty:
            continue
        e1_plan = float(plan["E1"].iloc[0])
        rules = g[g["rule"] != "plan only"]
        ups = int((rules["E1"] > e1_plan).sum())
        if scen == "base":
            up_base, n_base = up_base + ups, n_base + len(rules)
        elif str(scen).startswith("broken:"):
            up_broken, n_broken = up_broken + ups, n_broken + len(rules)
    p90 = float(df.loc[df["rule"] != "plan only", "extra_thb_p90"].max())
    return (
        f"dip-add vs plan-only (E1 vs QQQ on identical flows): higher in {up_base}/{n_base} "
        f"base rows, {up_broken}/{n_broken} broken-pillar rows; largest p90 extra cash "
        f"{p90:,.0f} THB (7,500/month plan). Facts only: data/ideas/dip_add_stress.md"
    )


def _ledger_row(*, notes: str) -> Mapping[str, object]:
    from datetime import UTC, datetime

    return {
        "id": "S001",
        "date_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slug": "dip_add_stress_h1_h4",
        "channel": "regime_sizing",
        "verdict": "HYPOTHESIS",
        "hindsight": True,
        "trials_added": TRIALS,
        "span": "",
        "notes": notes,
    }


if __name__ == "__main__":
    main()
