"""Verification 2026-12-09, part 4: does the FV-dip verdict survive without the 2008-09 crash?

Re-runs fv_dip_sim's variants V1 (playbook dip rule) vs V3 (+ Micron revenue gate G1) vs V5 (strong gate G2)
on windows starting 2010-01 (no GFC) and 2004-01 (full), for H3 and H2, 60m. Uses fv_dip_sim's own
functions (same gate, same patched step); only the panel start changes.
    .venv/bin/python analysis/verify_2026-12-09/verify_fvdip_window.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "config"), str(ROOT / "analysis" / "fv_dip_test")]

import fv_dip_sim as fv  # noqa: E402
import growth_replay as gr  # noqa: E402

VARS = {"V1": ("deep_dip_cap", 0.25, None, None), "V3": ("deep_dip_cap", 0.25, None, "G1"),
        "V5": ("deep_dip_cap", 0.25, None, "G2"), "V0": ("cashflow", 0.25, None, None)}


def main() -> None:
    panel_all = gr.align_month_ends(fv.load_closes(), benchmark="SPY")
    gates = fv.mu_gates()
    rows = []
    orig = gr._deep_dip_step
    for start in ("2004-01-01", "2010-01-01", "2013-01-01"):
        panel = gr._slice_panel(panel_all, start)
        for pname, w in fv.PORTS.items():
            tks = list(w)
            sub = gr._valid_panel_slice(panel, sorted({"SPY", "QQQ", *tks}))
            gm = {g: fv.gate_matrix(sub.exec_px.index, tks, gates, g) for g in ("G1", "G2")}
            h = 60
            n = len(sub.exec_px) - h
            kw = dict(horizon=h, initial_share=0.20, cost_bps=15.0, flex_extra_months=max(84 - h, 0))
            q = np.array([gr.simulate_window(sub, i, {"QQQ": 1.0}, mode="drift", **kw).mult_end
                          for i in range(n)])
            for v, (mode, dd, floor, gate) in VARS.items():
                gr._deep_dip_step = fv._fv_dip_step
                try:
                    m = np.array([gr.simulate_window(sub, i, w, mode=mode, deep_dip_dd=dd, deep_dip_cap=0.15,
                                                     blocked_mat=gm[gate][i:i + h] if gate else None,
                                                     **kw).mult_end for i in range(n)])
                finally:
                    gr._deep_dip_step = orig
                rows.append({"start": start, "port": pname, "variant": v, "n": n,
                             "bQQQ": float(np.mean(m > q)), "med_ratio": float(np.median(m / q))})
    d = pd.DataFrame(rows)
    d.to_csv(Path(__file__).with_name("fvdip_windows.csv"), index=False)
    print(d.pivot_table(index=["start", "port"], columns="variant", values=["bQQQ", "med_ratio"]).round(3).to_string())


if __name__ == "__main__":
    main()
