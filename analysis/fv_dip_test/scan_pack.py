"""Clean-slate scan of one evidence pack: business demand, what is priced in, price state.

Facts only, no score. Run from the repo root:
    .venv/bin/python analysis/fv_dip_test/scan_pack.py analysis/runs/2026-12-08 [more pack dirs]
Writes <first pack>/scan_clean_slate.csv (all funds of all packs given, first pack wins on
duplicates) and prints it grouped by industry group.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLS_F = [
    "n_holdings", "weight_covered", "est_rev_growth_1y_lookthru", "est_rev_growth_1y_lookthru_cov",
    "est_rev_growth_0y_lookthru", "rev_growth_lookthru", "earnings_growth_lookthru",
    "est_eps_up90_1y_share", "est_eps_down90_1y_share", "est_eps_rev90_1y_med", "fwd_pe_wt",
    "fwd_pe_med", "fwd_over_trail_pe", "ps_wt", "profitable_weight", "roe_lookthru", "top1_weight",
]
COLS_P = [
    "group", "close", "dist_from_252d_high", "close_over_sma200", "ret_12m", "ret_3m",
    "ann_vol_1y", "max_dd_1y", "aum", "expense_ratio", "avg_dollar_vol_20d",
    "nearest_fund_1y", "nearest_fund_corr_1y",
]


def load(pack: Path) -> pd.DataFrame:
    f = pd.read_csv(pack / "fundamentals.csv").set_index("etf")
    p = pd.read_csv(pack / "facts.csv").set_index("ticker")
    df = p[[c for c in COLS_P if c in p.columns]].join(f[[c for c in COLS_F if c in f.columns]])
    df["pack"] = pack.name
    return df


def main(packs: list[str]) -> pd.DataFrame:
    frames = [load(Path(p)) for p in packs]
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="first")]
    g = df["est_rev_growth_1y_lookthru"]
    # forward P/E per point of next-year consensus sales growth (descriptive only; no rank)
    df["fpe_per_growth_pt"] = np.where(g > 0.01, df["fwd_pe_wt"] / (g * 100.0), np.nan)
    df["rev_breadth"] = df["est_eps_up90_1y_share"] - df["est_eps_down90_1y_share"]
    out = Path(packs[0]) / "scan_clean_slate.csv"
    df.to_csv(out)
    show = df[[
        "group", "est_rev_growth_1y_lookthru", "est_rev_growth_1y_lookthru_cov",
        "earnings_growth_lookthru", "rev_breadth", "fwd_pe_wt", "fwd_over_trail_pe",
        "fpe_per_growth_pt", "weight_covered", "n_holdings", "dist_from_252d_high",
        "close_over_sma200", "ret_12m", "ann_vol_1y", "aum", "expense_ratio",
    ]].copy()
    show["aum"] = show["aum"] / 1e9
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(show.sort_values(["group", "est_rev_growth_1y_lookthru"], ascending=[True, False])
          .round(3).to_string())
    return df


if __name__ == "__main__":
    main(sys.argv[1:])
