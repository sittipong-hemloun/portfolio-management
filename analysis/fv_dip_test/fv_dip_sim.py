"""Test A of PREREG.md: does a fundamental gate on MEM's dip-buying help deep_dip_cap?

EXPLORATORY (2026-12-08). Run from the repo root:
    .venv/bin/python analysis/fv_dip_test/fv_dip_sim.py
Writes analysis/fv_dip_test/fv_dip_sim.csv and prints the tables used in REPORT.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "config")]

import collect  # noqa: E402
import fmp  # noqa: E402
import growth_replay as gr  # noqa: E402
from etf_universe import RUN_CONFIG  # noqa: E402

OUT = Path(__file__).with_name("fv_dip_sim.csv")
PORTS = {
    "H3": {"SMH": 0.40, "MEM": 0.20, "VGT": 0.25, "IGV": 0.15},
    "H2": {"SMH": 0.35, "MEM": 0.30, "VGT": 0.20, "IGV": 0.15},
}
HORIZONS = (60, 84)
INITIAL_SHARE = 0.20
COST_BPS = 15.0
CAP = 0.15

# variant -> (mode, dd trigger, band floor or None, gate name or None)
VARIANTS = {
    "V0 cashflow": ("cashflow", 0.25, None, None),
    "V1 dd<=-25% cap": ("deep_dip_cap", 0.25, None, None),
    "V2 band -20..-40 cap": ("deep_dip_cap", 0.20, 0.40, None),
    "V3 V1+G1 rev>0": ("deep_dip_cap", 0.25, None, "G1"),
    "V4 V2+G1 rev>0": ("deep_dip_cap", 0.20, 0.40, "G1"),
    "V5 V1+G2 strong": ("deep_dip_cap", 0.25, None, "G2"),
}

_FLOOR: dict[str, float | None] = {"floor": None}
_CALLS = {"n": 0}  # proves the patched step really ran (review 2026-12-09)


def _fv_dip_step(
    vals: np.ndarray,
    add: float,
    w_tgt: np.ndarray,
    ext_row: np.ndarray,
    dd_row: np.ndarray,
    e2e_mask: np.ndarray,
    cost: float,
    *,
    deep_dip_dd: float,
    deep_dip_cap: float | None = None,
    blocked_extra: np.ndarray | None = None,
    e2e_ext: float | None,
    e2e_frac: float,
) -> tuple[np.ndarray, float]:
    """Copy of growth_replay._deep_dip_step (no e2e) with two changes: an optional band floor,
    and `blocked_extra` blocks DIP routing only (a gated sleeve still gets cash-flow money)."""
    _CALLS["n"] += 1
    if add <= 0:
        return vals, 0.0
    dip_blocked = (
        blocked_extra.astype(bool) if blocked_extra is not None else np.zeros(len(vals), bool)
    )
    uncapped = np.ones(len(vals), dtype=bool)
    tot_now = float(vals.sum())
    if deep_dip_cap is not None and tot_now > 0:
        uncapped = (vals / tot_now) < (w_tgt + deep_dip_cap - 1e-12)
    in_band = np.isfinite(dd_row) & (dd_row <= -deep_dip_dd)
    floor = _FLOOR["floor"]
    if floor is not None:
        in_band &= dd_row >= -floor
    dip_elig = (~dip_blocked) & uncapped & in_band
    if dip_elig.any():
        cand = np.flatnonzero(dip_elig)
        pick = int(cand[int(np.argmin(dd_row[cand]))])
        vals = vals.copy()
        vals[pick] += add * (1.0 - cost)
        return vals, 0.0
    active = uncapped if uncapped.any() else np.ones(len(vals), dtype=bool)
    sub_w = w_tgt[active] / float(w_tgt[active].sum())
    vals = vals.copy()
    vals[active] = gr._contribute_cashflow(vals[active], add, sub_w, cost, "cashflow")
    return vals, 0.0


def load_closes() -> dict[str, pd.Series]:
    basket_cfg = RUN_CONFIG["leverage_test"]["basket"]
    fee_core = float(RUN_CONFIG["leverage_test"]["pairs"]["BASKET"]["fee_core"])
    tks = sorted({"SPY", "QQQ", "SMH", "VGT", "IGV", *basket_cfg["members"], basket_cfg["fx"]})
    px = collect._download(tks, "max")
    closes = dict(collect.completed_closes(px, None))
    closes["MEM"] = gr.build_memory_proxy(closes, basket_cfg, fee_core)
    return closes


def mu_gates() -> pd.DataFrame:
    """Micron quarterly revenue / EPS with the date each became public (FMP filingDate)."""
    rows = fmp.income_statement("MU", period="quarter", limit=200) or []
    df = pd.DataFrame(rows)[["date", "filingDate", "period", "fiscalYear", "revenue", "epsDiluted"]]
    df["date"] = pd.to_datetime(df["date"])
    df["filingDate"] = pd.to_datetime(df["filingDate"])
    df["fiscalYear"] = df["fiscalYear"].astype(int)
    df = df.sort_values("date").drop_duplicates(["fiscalYear", "period"]).reset_index(drop=True)
    # FMP's `date` is wrong for a few quarters (2007-10-12 for FQ4-07), so match the year-ago
    # quarter by fiscal year and period, never by row offset.
    prev = df.set_index(["fiscalYear", "period"])[["revenue", "epsDiluted"]]
    keys = list(zip(df["fiscalYear"] - 1, df["period"], strict=True))
    prev_rev = np.array([prev["revenue"].get(k, np.nan) for k in keys], dtype=float)
    prev_eps = np.array([prev["epsDiluted"].get(k, np.nan) for k in keys], dtype=float)
    df["rev_yoy"] = df["revenue"] / prev_rev - 1.0
    df["eps_up"] = np.where(np.isfinite(prev_eps), df["epsDiluted"] > prev_eps, False)
    df["G1"] = df["rev_yoy"] > 0
    df["G2"] = (df["rev_yoy"] >= 0.15) & (df["epsDiluted"] > 0) & df["eps_up"].astype(bool)
    return df


def gate_matrix(sig_dates: pd.Index, tks: list[str], gates: pd.DataFrame, name: str) -> np.ndarray:
    """True = MEM's dip routing BLOCKED at that signal month-end (gate failed or unknown)."""
    mat = np.zeros((len(sig_dates), len(tks)), dtype=bool)
    if "MEM" not in tks:
        return mat
    j = tks.index("MEM")
    known = gates.sort_values("filingDate")
    for i, d in enumerate(sig_dates):
        seen = known[known["filingDate"] <= d]
        if seen.empty or pd.isna(seen.iloc[-1]["rev_yoy"]):
            mat[i, j] = True
            continue
        mat[i, j] = not bool(seen.iloc[-1][name])
    return mat


def run() -> pd.DataFrame:
    closes = load_closes()
    panel = gr.align_month_ends(closes, benchmark="SPY")
    gates = mu_gates()
    orig_step = gr._deep_dip_step
    rows = []
    for pname, w in PORTS.items():
        tks = list(w)
        sub = gr._valid_panel_slice(panel, sorted({"SPY", "QQQ", *tks}))
        sig_dates = sub.exec_px.index
        gm = {g: gate_matrix(sig_dates, tks, gates, g) for g in ("G1", "G2")}
        for h in HORIZONS:
            n = len(sub.exec_px) - h
            flex = max(gr.DEFAULT_FLEX_CEILING - h, 0)
            q = np.array(
                [
                    gr.simulate_window(
                        sub, i, {"QQQ": 1.0}, mode="drift", horizon=h,
                        initial_share=INITIAL_SHARE, cost_bps=COST_BPS, flex_extra_months=flex,
                    ).mult_end
                    for i in range(n)
                ]
            )
            # sanity: patched step without floor/gate must equal the repo's own deep_dip_cap
            ref = [
                gr.simulate_window(
                    sub, i, w, mode="deep_dip_cap", horizon=h, initial_share=INITIAL_SHARE,
                    cost_bps=COST_BPS, deep_dip_dd=0.25, deep_dip_cap=CAP, flex_extra_months=flex,
                ).mult_end
                for i in range(n)
            ]
            for vname, (mode, dd, floor, gate) in VARIANTS.items():
                gr._deep_dip_step = _fv_dip_step
                _FLOOR["floor"] = floor
                calls_before = _CALLS["n"]
                try:
                    outs = [
                        gr.simulate_window(
                            sub, i, w, mode=mode, horizon=h, initial_share=INITIAL_SHARE,
                            cost_bps=COST_BPS, deep_dip_dd=dd, deep_dip_cap=CAP,
                            blocked_mat=gm[gate][i : i + h] if gate else None,
                            flex_extra_months=flex,
                        )
                        for i in range(n)
                    ]
                finally:
                    gr._deep_dip_step = orig_step
                    _FLOOR["floor"] = None
                m = np.array([o.mult_end for o in outs])
                if mode == "deep_dip_cap":
                    assert _CALLS["n"] > calls_before, "patched dip step never ran"
                if vname.startswith("V1"):
                    assert np.allclose(m, ref, rtol=0, atol=1e-12), "patched step != repo step"
                ratio = m / q
                rows.append(
                    {
                        "port": pname,
                        "h": h,
                        "variant": vname,
                        "n": n,
                        "first": str(sig_dates[0].date()),
                        "last_start": str(sig_dates[n - 1].date()),
                        "bQQQ": float(np.mean(m > q)),
                        "med": float(np.median(m)),
                        "p10": float(np.quantile(m, 0.10)),
                        "med_ratio": float(np.median(ratio)),
                        "mean_log_ratio": float(np.mean(np.log(ratio))),
                        "twr_dd_worst": float(min(o.twr_dd for o in outs)),
                        "maxw_p95": float(np.quantile([o.max_sleeve_w for o in outs], 0.95)),
                        "qqq_med": float(np.median(q)),
                    }
                )
        # how often each gate blocked MEM while MEM was in a dip state
        dd_mem = sub.sig_dd["MEM"].to_numpy()
        for g in ("G1", "G2"):
            blk = gm[g][:, tks.index("MEM")]
            dip25 = dd_mem <= -0.25
            band = (dd_mem <= -0.20) & (dd_mem >= -0.40)
            print(
                f"{pname} {g}: months MEM dd<=-25% {int(dip25.sum())}, of which gate-blocked "
                f"{int((dip25 & blk).sum())}; band months {int(band.sum())}, blocked "
                f"{int((band & blk).sum())}"
            )
    return pd.DataFrame(rows)


def gate_episode_table(closes_mem: pd.Series, gates: pd.DataFrame) -> pd.DataFrame:
    """Per calendar month with MEM dd252 <= -25%: gate states and MEM's next-12m return."""
    s = closes_mem.dropna()
    me = s.resample("ME").last()
    dd = (s / s.rolling(252, min_periods=1).max() - 1.0).resample("ME").last()
    fwd = me.shift(-12) / me - 1.0
    out = []
    for d in me.index:
        if dd.loc[d] > -0.25:
            continue
        seen = gates[gates["filingDate"] <= d]
        last = seen.iloc[-1] if not seen.empty else None
        out.append(
            {
                "month": d.strftime("%Y-%m"),
                "mem_dd252": dd.loc[d],
                "mu_rev_yoy": None if last is None else last["rev_yoy"],
                "G1": None if last is None else bool(last["G1"]),
                "G2": None if last is None else bool(last["G2"]),
                "mem_fwd12m": fwd.loc[d],
            }
        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    res = run()
    res.to_csv(OUT, index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    closes = load_closes()
    ep = gate_episode_table(closes["MEM"], mu_gates())
    ep.to_csv(OUT.with_name("fv_dip_mem_dip_months.csv"), index=False)
    print(ep.round(3).to_string(index=False))
