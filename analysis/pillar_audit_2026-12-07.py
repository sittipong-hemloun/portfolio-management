"""Pillar audit 2026-12-07: sections 5-7 of analysis/pillar_audit_2026-12-07.md. Facts only.

Run: .venv/bin/python analysis/pillar_audit_2026-12-07.py [holdings.yaml]  (prints Markdown; reads the yfinance
OHLCV cache in data/.cache/ and SEC companyfacts in data/.cache/mu_companyfacts.json).

Definitions fixed BEFORE any result was looked at (pre-registered in this docstring):

5a. MEM memory-cycle table. Series: `growth_replay.build_memory_proxy` (equal-weight MU +
    SK hynix + Samsung in USD, net of DRAM's 0.65%/yr, from 2003-12-01). An episode starts at
    a running all-time high and counts when the drawdown from that high reaches
    <= -`leverage_test.cycle_drop` (0.40, run.yaml). Trough = lowest close before the high is
    regained. Recovery = first close >= the old high. Months are calendar days / 30.44.
5b. MU revenue "peak trap" episodes. MU fiscal-quarter revenue from SEC companyfacts via
    `xbrl.company_quarterly_revenue` (earliest filing per period), YoY growth via
    `xbrl.company_revenue_growth`. Trigger quarter Q: growth(Q-1) >= +50% AND
    growth(Q) < growth(Q-1) (the first deceleration after a print of +50% or more). Only the
    first trigger of a run counts: a new episode needs growth to have closed a quarter below
    +50% since the previous trigger. Event date = Q's filing date (`available`), entry =
    first close on/after it. Forward 12m / 24m = 252 / 504 trading days on MU and on MEM
    (and QQQ for reference). Overlapping windows are allowed and said so; n_eff is the
    count of episodes whose 24m windows do not overlap the previous counted one.
6.  DRAM risk vs QQQ / QLD over DRAM's whole life (170 daily returns, NOT one year): daily
    and weekly (Friday) beta and correlation; annualised vol (sqrt 252 / sqrt 52).
7.  deep_dip_cap routing on the completed 2026-11-30 month-end close, growth_replay's own
    `align_month_ends` + `_deep_dip_step` (trigger 252d drawdown <= -25%, cap target + 15pp),
    on the owner's held dollars (holdings.yaml as_of 2026-12-07, main checkout).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "config"))

import collect  # noqa: E402
import growth_replay as gr  # noqa: E402
import holdings as hl  # noqa: E402
import xbrl  # noqa: E402
from etf_universe import RUN_CONFIG  # noqa: E402

LEV = RUN_CONFIG["leverage_test"]
BASKET = LEV["basket"]
CYCLE_DROP = float(LEV["cycle_drop"])
FEE_CORE = float(LEV["pairs"]["BASKET"]["fee_core"])
HOLDINGS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "config" / "holdings.yaml"
PATHS = {
    "H1": {"DRAM": 1.00},
    "H2": {"SMH": 0.35, "DRAM": 0.30, "VGT": 0.20, "IGV": 0.15},
    "H3": {"SMH": 0.40, "DRAM": 0.20, "VGT": 0.25, "IGV": 0.15},
    "H4": {"SMH": 0.60, "DRAM": 0.40},
}
DIP_DD, DIP_CAP = 0.25, 0.15


def pct(x: float, d: int = 1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{d}%}"


def closes(tickers: list[str], period: str) -> dict[str, pd.Series]:
    return collect.completed_closes(collect._download(sorted(set(tickers)), period), None)


# ---------------------------------------------------------------- 5a MEM cycles
def drawdown_episodes(s: pd.Series, drop: float) -> list[dict]:
    s = s.dropna()
    out, peak_d, peak_v, i = [], s.index[0], float(s.iloc[0]), 0
    vals, idx = s.to_numpy(), s.index
    while i < len(vals):
        if vals[i] >= peak_v:
            peak_v, peak_d = float(vals[i]), idx[i]
            i += 1
            continue
        # underwater from peak_d: find the end of this underwater spell
        j = i
        while j < len(vals) and vals[j] < peak_v:
            j += 1
        seg = s.iloc[i:j]
        trough_d = seg.idxmin()
        depth = float(seg.min() / peak_v - 1.0)
        if depth <= -drop:
            rec_d = idx[j] if j < len(vals) else None
            out.append(
                {
                    "peak": peak_d.date(),
                    "trough": trough_d.date(),
                    "depth": depth,
                    "m_peak_to_trough": (trough_d - peak_d).days / 30.44,
                    "recovered": rec_d.date() if rec_d is not None else None,
                    "m_trough_to_recover": (rec_d - trough_d).days / 30.44 if rec_d else np.nan,
                    "m_underwater": ((rec_d or idx[-1]) - peak_d).days / 30.44,
                }
            )
        i = j
    return out


def fwd(s: pd.Series, d: pd.Timestamp, n: int) -> float:
    s = s.dropna()
    pos = s.index.searchsorted(d)
    if pos + n >= len(s):
        return np.nan
    return float(s.iloc[pos + n] / s.iloc[pos] - 1.0)


def section5(px: dict[str, pd.Series]) -> pd.Series:
    mem = gr.build_memory_proxy(px, BASKET, FEE_CORE)
    eps = drawdown_episodes(mem, CYCLE_DROP)
    print(
        f"### 5a. MEM proxy cycles (drawdown <= -{CYCLE_DROP:.0%}), {mem.index[0].date()}..{mem.index[-1].date()}\n"
    )
    print(
        "| peak | trough | depth | months peak→trough | recovered | months trough→recover | months underwater |"
    )
    print("|---|---|---|---|---|---|---|")
    for e in eps:
        print(
            f"| {e['peak']} | {e['trough']} | {pct(e['depth'])} | {e['m_peak_to_trough']:.1f} | "
            f"{e['recovered'] or 'not yet'} | {e['m_trough_to_recover']:.1f} | {e['m_underwater']:.1f} |"
        )
    last_hi = mem.cummax().iloc[-1]
    print(
        f"\nMEM now {mem.index[-1].date()}: {pct(mem.iloc[-1] / last_hi - 1)} from its all-time high "
        f"({mem.idxmax().date()}). n = {len(eps)} episodes (each its own cycle).\n"
    )

    # ---- 5b MU revenue episodes
    doc = __import__("json").loads((ROOT / "data/.cache/mu_companyfacts.json").read_text())
    q = xbrl.company_quarterly_revenue(doc)
    g = xbrl.company_revenue_growth(q).sort_values("end").reset_index(drop=True)
    g["prev"] = g["growth"].shift(1)
    g["decel"] = g["prev"].ge(0.50) & g["growth"].lt(g["prev"])
    trig, armed = [], True
    for _, r in g.iterrows():
        # trigger check first: a quarter below +50% re-arms only for LATER quarters
        if armed and bool(r["decel"]):
            trig.append(r)
            armed = False
        elif np.isfinite(r["growth"]) and r["growth"] < 0.50:
            armed = True
    mu, qqq = px["MU"], px["QQQ"]
    # MEM lives on a weekday index (US holidays included): put it on NYSE days so 252 / 504
    # rows mean the same trading days for MU, MEM and QQQ.
    mem_ny = mem.reindex(mem.index.union(qqq.index)).ffill().reindex(qqq.index).dropna()
    print("### 5b. MU revenue peak-trap episodes (growth(Q-1) >= +50%, then lower)\n")
    print(
        f"MU quarters with growth: {g['end'].iloc[0].date()}..{g['end'].iloc[-1].date()} ({len(g)} quarters)\n"
    )
    print(
        "| quarter end | filed | YoY Q-1 | YoY Q | MU 12m | MU 24m | MEM 12m | MEM 24m | QQQ 12m | QQQ 24m |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for r in trig:
        d = pd.Timestamp(r["available"])
        row = {
            "end": r["end"].date(),
            "filed": d.date(),
            "prev": r["prev"],
            "g": r["growth"],
            "mu12": fwd(mu, d, 252),
            "mu24": fwd(mu, d, 504),
            "mem12": fwd(mem_ny, d, 252),
            "mem24": fwd(mem_ny, d, 504),
            "q12": fwd(qqq, d, 252),
            "q24": fwd(qqq, d, 504),
        }
        rows.append(row)
        print(
            f"| {row['end']} | {row['filed']} | {pct(row['prev'], 0)} | {pct(row['g'], 0)} | "
            f"{pct(row['mu12'])} | {pct(row['mu24'])} | {pct(row['mem12'])} | {pct(row['mem24'])} | "
            f"{pct(row['q12'])} | {pct(row['q24'])} |"
        )
    done12 = [r for r in rows if np.isfinite(r["mu12"])]
    n_eff, last = 0, None
    for r in rows:
        if last is None or (pd.Timestamp(r["filed"]) - last).days > 730:
            n_eff, last = n_eff + 1, pd.Timestamp(r["filed"])
    print(
        f"\nn = {len(rows)} triggers, {len(done12)} with a full 12m window; n_eff (24m windows not "
        f"overlapping) = {n_eff}."
    )
    if done12:
        print(
            f"MU 12m after trigger: median {pct(float(np.median([r['mu12'] for r in done12])))}, "
            f"negative in {sum(r['mu12'] < 0 for r in done12)}/{len(done12)}."
        )
    print(
        "\nSensitivity (not the episode count): EVERY quarter with growth(Q-1) >= +50% and "
        "growth(Q) < growth(Q-1); consecutive rows are the same deceleration, windows overlap.\n"
    )
    print("| quarter end | filed | YoY Q-1 | YoY Q | MU 12m | MEM 12m | QQQ 12m |")
    print("|---|---|---|---|---|---|---|")
    for _, r in g[g["decel"]].iterrows():
        d = pd.Timestamp(r["available"])
        print(
            f"| {r['end'].date()} | {d.date()} | {pct(r['prev'], 0)} | {pct(r['growth'], 0)} | "
            f"{pct(fwd(mu, d, 252))} | {pct(fwd(mem_ny, d, 252))} | {pct(fwd(qqq, d, 252))} |"
        )
    print("\nAll MU quarters with YoY >= +40% (context):\n")
    print("| quarter end | filed | YoY |")
    print("|---|---|---|")
    for _, r in g[g["growth"] >= 0.40].iterrows():
        print(
            f"| {r['end'].date()} | {pd.Timestamp(r['available']).date()} | {pct(r['growth'], 0)} |"
        )
    print()
    return mem


# ---------------------------------------------------------------- 6 risk
def section6(px: dict[str, pd.Series], mem: pd.Series) -> None:
    df = pd.DataFrame({t: px[t] for t in ("DRAM", "QQQ", "QLD", "SMH")}).dropna()
    df["MEM"] = mem.reindex(df.index).ffill()
    print(
        f"### 6. DRAM risk, {df.index[0].date()}..{df.index[-1].date()} ({len(df) - 1} daily returns — not 1 year)\n"
    )
    print("| series | freq | ann vol | beta vs QQQ | corr vs QQQ | beta vs QLD | corr vs QLD |")
    print("|---|---|---|---|---|---|---|")
    for freq, rs, k in (("daily", df, 252), ("weekly (Fri)", df.resample("W-FRI").last(), 52)):
        r = rs.pct_change().dropna()
        for t in ("DRAM", "MEM", "SMH", "QLD", "QQQ"):
            vol = r[t].std() * np.sqrt(k)
            b_q = r[t].cov(r["QQQ"]) / r["QQQ"].var()
            b_l = r[t].cov(r["QLD"]) / r["QLD"].var()
            print(
                f"| {t} | {freq} ({len(r)}) | {vol:.1%} | {b_q:.2f} | {r[t].corr(r['QQQ']):.2f} | "
                f"{b_l:.2f} | {r[t].corr(r['QLD']):.2f} |"
            )
    for t in ("DRAM", "QLD", "QQQ"):
        s = df[t]
        print(
            f"- {t}: total {pct(s.iloc[-1] / s.iloc[0] - 1)}, max DD {pct(float((s / s.cummax() - 1).min()))}"
        )
    print()


def _route(
    tks: list[str], vals: np.ndarray, tgt: np.ndarray, dd: np.ndarray, blocked: np.ndarray | None
) -> str:
    """Share of one month's contribution each sleeve gets under growth_replay's own step."""
    add = 1000.0  # the split is proportional, so any amount gives the same shares
    v2, _ = gr._deep_dip_step(
        vals.copy(),
        add,
        tgt,
        np.full(len(tks), np.nan),
        dd,
        np.zeros(len(tks), bool),
        0.0,
        deep_dip_dd=DIP_DD,
        deep_dip_cap=DIP_CAP,
        blocked_extra=blocked,
        e2e_ext=None,
        e2e_frac=0.0,
    )
    got = (v2 - vals) / add
    return ", ".join(f"{t} {g:.0%}" for t, g in zip(tks, got, strict=True) if g > 1e-9)


# ---------------------------------------------------------------- 7 routing
def section7(px: dict[str, pd.Series]) -> None:
    doc = hl.load_holdings(HOLDINGS)
    pos = hl.positions_frame(doc)
    held = pd.to_numeric(pos["value_usd"], errors="coerce").dropna()
    print(
        f"### 7. deep_dip_cap routing (holdings {HOLDINGS.name} as_of {doc.get('as_of')}: "
        f"{', '.join(f'{k} ${v:,.2f}' for k, v in held.items())})\n"
    )
    tick = sorted({t for w in PATHS.values() for t in w} | {"SPY"})
    panel = gr.align_month_ends({t: px[t] for t in tick}, benchmark="SPY")
    sig_dates = panel.sig_px.index
    m = len(sig_dates) - 1
    print(
        f"Signal = completed month-end close {sig_dates[m].date()} (252d drawdown, high window "
        f"min_periods=1 so DRAM's high is since inception).\n"
    )
    dd_row_all = {t: float(panel.sig_dd.loc[sig_dates[m], t]) for t in tick if t != "SPY"}
    print("| sleeve | 252d drawdown at signal | eligible by depth (<= -25%) |")
    print("|---|---|---|")
    for t, v in dd_row_all.items():
        print(f"| {t} | {pct(v)} | {'yes' if v <= -DIP_DD else 'no'} |")
    print()
    hdr = (
        "| path | target | held now | drift (pp) | capped (held >= target+15pp) | "
        "(a) code: _deep_dip_step | (b) + YELLOW DRAM excluded (playbook) | "
        "(c) cashflow fallback if no sleeve dipped |"
    )
    print(hdr)
    print("|---|---|---|---|---|---|---|---|")
    for name, w in PATHS.items():
        tks = list(w)
        vals = np.array([float(held.get(t, 0.0)) for t in tks])
        tgt = np.array([w[t] for t in tks])
        dd = np.array([dd_row_all[t] for t in tks])
        cur = vals / vals.sum()
        capped = cur >= tgt + DIP_CAP - 1e-12
        blk = np.array([t == "DRAM" for t in tks])
        no_dip = np.zeros(len(tks))  # counterfactual: nobody at -25%, rule falls to cashflow
        b_txt = (
            _route(tks, vals, tgt, dd, blk)
            if len(tks) > 1
            else "DRAM blocked, no other sleeve: code falls back to DRAM 100%"
        )
        print(
            f"| {name} | {', '.join(f'{t} {x:.0%}' for t, x in w.items())} | "
            f"{', '.join(f'{t} {c:.0%}' for t, c in zip(tks, cur, strict=True))} | "
            f"{', '.join(f'{t} {c - x:+.0%}' for t, c, x in zip(tks, cur, tgt, strict=True))} | "
            f"{', '.join(t for t, c in zip(tks, capped, strict=True) if c) or 'none'} | "
            f"{_route(tks, vals, tgt, dd, None)} | {b_txt} | "
            f"{_route(tks, vals, tgt, no_dip, None)} |"
        )
    print()


def main() -> None:
    need = ["MU", "000660.KS", "005930.KS", BASKET["fx"], "QQQ", "SPY"]
    px = closes(need, "max")
    for t, v in closes(["DRAM", "QLD", "SMH", "VGT", "IGV"], "2y").items():
        px.setdefault(t, v)
    mem = section5(px)
    section6(px, mem)
    section7(px)


if __name__ == "__main__":
    main()
