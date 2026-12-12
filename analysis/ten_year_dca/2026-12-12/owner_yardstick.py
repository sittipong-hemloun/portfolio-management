"""Owner yardstick and pre-mortem of PREREG.md (descriptive; options named in 2026 are hindsight).

Every option gets the owner's THB cash flow: 80,042 THB at the start, then 7,500 THB a month,
split by fixed weights every month, never sold or rebalanced. QQQ gets the same flows.
Writes owner_yardstick.md and owner_yardstick_*.csv next to this file.

Run: .venv/bin/python analysis/ten_year_dca/2026-12-12/owner_yardstick.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    MONTHLY_THB,
    RUN_CONFIG,
    START_THB,
    abandoned_terminal,
    download,
    kfrench,
    longest_run_below,
    max_dd,
    monthly_last,
    qqq_proxy_daily,
    simulate,
    summarize,
    thb_per_usd_monthly,
)

import growth_replay as gr  # noqa: E402  (path set by common)

HERE = Path(__file__).parent
ER = {
    "QQQ": 0.0020,
    "MEM": 0.0135,
    "MEMX": 0.0135,
    "SOXX": 0.0035,
    "MKT": 0.0003,
    "CHIPS": 0.0035,
    "MU": 0.0135,
}  # fee estimates for the THB-paid column only; levels are already net
OPTIONS: dict[str, dict[str, float]] = {
    "A QQQ 100": {"QQQ": 1.0},
    "B Memory 100 (DRAM-like)": {"MEM": 1.0},
    "C QQQ 70 + memory 30": {"QQQ": 0.7, "MEM": 0.3},
    "D QQQ 50 + memory 50": {"QQQ": 0.5, "MEM": 0.5},
    "E Semis broad (SOXX) 100": {"SOXX": 1.0},
    "F US market (KF VW) 100": {"MKT": 1.0},
}
STRESS: dict[str, dict[str, float]] = {
    "B' Memory 100, MU before 2003-12": {"MEMX": 1.0},
    "C' QQQ 70 + memory 30, MU before 2003-12": {"QQQ": 0.7, "MEMX": 0.3},
}


def build_levels() -> tuple[pd.DataFrame, pd.Series]:
    closes = download(["MU", "000660.KS", "005930.KS", "KRW=X", "^NDX", "QQQ", "SOXX"])
    basket = RUN_CONFIG["leverage_test"]["basket"]
    mem = monthly_last(gr.build_memory_proxy(closes, basket, 0.0065, extra_drag=0.007))
    mu = monthly_last(closes["MU"])
    mu_net = mu * np.exp(-0.0135 / 12 * np.arange(len(mu)))
    r = mu_net.pct_change()
    r.loc[mem.index[1:]] = mem.pct_change().loc[mem.index[1:]]
    memx = (1 + r.fillna(0)).cumprod()
    kf = kfrench.load(kfrench.latest_vintage())
    ind = kf.ind49_m.loc["1985-01-01":]  # sealed 1932-1984 never read
    ff = kf.ff_m.loc["1985-01-01":]
    per = pd.DatetimeIndex(ind.index).to_period("M")
    mkt = pd.Series((1 + (ff["Mkt-RF"] + ff["RF"]).to_numpy() - 0.0003 / 12).cumprod(), per)
    chips = pd.Series((1 + ind["Chips"].to_numpy() - 0.0035 / 12).cumprod(), per)
    lv = pd.DataFrame(
        {
            "QQQ": monthly_last(qqq_proxy_daily(closes)),
            "MEM": mem,
            "MEMX": memx,
            "SOXX": monthly_last(closes["SOXX"]),
            "MKT": mkt,
            "CHIPS": chips,
            "MU": mu_net,
        }
    )
    fx = thb_per_usd_monthly()
    lv = lv.loc[lv.index.intersection(fx.index)]
    lv = lv.loc[: pd.Period("2026-11", "M")]  # last completed month
    return lv, fx.loc[lv.index]


def run_option(lv: pd.DataFrame, fx: pd.Series, w: dict[str, float], h: int) -> list[dict]:
    cols = [*w, "QQQ"]
    ok = lv[cols].notna().all(axis=1).to_numpy()
    fx_a = fx.to_numpy()
    q_a = lv["QQQ"].to_numpy()
    rows = []
    for s in range(len(lv) - h):
        if not ok[s : s + h + 1].all():
            continue
        p = simulate(lv, w, fx, s, h, {k: ER[k] for k in w})
        q = simulate(lv, {"QQQ": 1.0}, fx, s, h)
        ab, fired = abandoned_terminal(p, q, q_a[s : s + h + 1], fx_a[s : s + h + 1])
        row = {
            "start": str(lv.index[s]),
            "terminal": p.terminal_thb,
            "qqq": q.terminal_thb,
            "dd": max_dd(p.twr),
            "trail": longest_run_below(p.values_thb, q.values_thb),
            "ab_terminal": ab,
            "ab_fired": float(fired),
            "fees": p.fees_thb,
            "paid": START_THB + MONTHLY_THB * h,
            "last36": float(p.twr[-1] / p.twr[-37]),
        }
        if h >= 84:  # share of the final value that rode the last 36 months in full
            row["exposed_last36"] = float(p.values_thb[h - 36] * p.twr[-1] / p.twr[h - 36]) / (
                p.terminal_thb
            )
        rows.append(row)
    return rows


def premortem(lv: pd.DataFrame, fx: pd.Series) -> list[str]:
    s = lv.index.get_loc(pd.Period("2000-03", "M"))
    h = 120
    out = [
        "| asset (start 2000-03, 120 months) | terminal THB | x money in | TWR max DD |",
        "|---|---|---|---|",
    ]
    paid = START_THB + MONTHLY_THB * h
    for name, w in (
        ("QQQ (Nasdaq-100 proxy)", {"QQQ": 1.0}),
        ("US market (KF VW)", {"MKT": 1.0}),
        ("Semis (KF49 Chips, 0.35%/yr)", {"CHIPS": 1.0}),
        ("Micron alone (memory proxy, survivor)", {"MU": 1.0}),
        ("QQQ 70 + MU 30", {"QQQ": 0.7, "MU": 0.3}),
    ):
        p = simulate(lv, w, fx, s, h)
        out.append(
            f"| {name} | {p.terminal_thb:,.0f} | {p.terminal_thb / paid:.2f} | {max_dd(p.twr):.0%} |"
        )
    out.append("")
    out.append(
        f"Money in: {paid:,.0f} THB. THB per USD {fx.iloc[s]:.2f} (2000-03) to "
        f"{fx.iloc[s + h]:.2f} (2010-03): the baht strengthened {fx.iloc[s + h] / fx.iloc[s] - 1:+.0%}, "
        "which cut every USD asset's THB value by that much on top of its own loss."
    )
    return out


def main() -> None:
    lv, fx = build_levels()
    lines = [
        "# Owner yardstick: 80,042 THB + 7,500 THB/month vs QQQ on the same flows",
        "",
        f"Monthly data {lv.index[0]}..{lv.index[-1]}; each option uses every start its own history "
        "allows (starts differ by option: read `starts` and `span`). MEM = DRAM-like basket net "
        "0.65% + 0.7%/yr; memory options are hindsight (named in 2026).",
        "",
    ]
    summ = []
    for h in (84, 120):
        for name, w in {**OPTIONS, **STRESS}.items():
            rows = run_option(lv, fx, w, h)
            if not rows:
                continue
            d = summarize(rows, name)
            d["h"] = h
            d["span"] = f"{rows[0]['start']}..{rows[-1]['start']}"
            if "exposed_last36" in rows[0]:
                d["exposed_last36_p50"] = float(np.median([r["exposed_last36"] for r in rows]))
            summ.append(d)
            tag = name.split()[0].replace("'", "x")
            pd.DataFrame(rows).to_csv(HERE / f"owner_yardstick_{tag}_{h}m.csv", index=False)
    sdf = pd.DataFrame(summ)
    sdf.to_csv(HERE / "owner_yardstick_summary.csv", index=False)
    for h in (84, 120):
        lines += [
            f"## {h} months",
            "",
            "| option | starts (span) | p10 | p50 | p90 | QQQ p50 | ratio p50 | P(beat QQQ) | TWR DD p50 / worst | P(trail > 60m) | abandon | P(beat) after abandon | fees p50 | corr with last 36m | value riding last 36m |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in sdf[sdf.h == h].iterrows():
            lines.append(
                f"| {r.rule} | {r.starts} ({r.span}) | {r.p10:,.0f} | {r.p50:,.0f} | {r.p90:,.0f} | "
                f"{r.qqq_p50:,.0f} | {r.ratio_p50:.2f} | {r.p_beat:.0%} | {r.twr_dd_p50:.0%} / "
                f"{r.twr_dd_worst:.0%} | {r.p_trail_gt60:.0%} | {r.abandon_rate:.0%} | "
                f"{r.ab_p_beat:.0%} | {r.fees_p50:,.0f} | {r.corr_last36:+.2f} | "
                f"{r.get('exposed_last36_p50', float('nan')):.0%} |"
            )
        lines.append("")
    lines += ["## Pre-mortem: a 2000-2010 decade", "", *premortem(lv, fx)]
    (HERE / "owner_yardstick.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
