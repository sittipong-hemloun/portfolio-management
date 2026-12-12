"""Test K of PREREG.md: does last decade's winning (or losing) industry win the next decade?

KF49 value-weighted monthly returns from 1985-01 only (sealed 1932-1984 untouched). Rules
R-W (top 5 by trailing 120 months) and R-L (bottom 5), REF-M (KF market) and the QQQ proxy,
all on the owner's THB cash flow (80,042 THB + 7,500 THB a month). Writes kf_decade.md and
kf_decade_*.csv next to this file.

Run: .venv/bin/python analysis/ten_year_dca/2026-12-12/kf_decade.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    MONTHLY_THB,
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

HERE = Path(__file__).parent
DESIGN_START = "1985-01-01"  # sealed 1932-1984 is never read
LOOKBACK = 120
TOP = 5
IND_FEE, MKT_FEE = 0.0040, 0.0003
HORIZONS = (60, 84, 120)


def load() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    kf = kfrench.load(kfrench.latest_vintage())
    ind = kf.ind49_m.loc[DESIGN_START:].copy()
    ff = kf.ff_m.loc[DESIGN_START:]
    ind.index = pd.DatetimeIndex(ind.index).to_period("M")
    mkt_r = (ff["Mkt-RF"] + ff["RF"]).copy()
    mkt_r.index = pd.DatetimeIndex(mkt_r.index).to_period("M")
    closes = download(["^NDX", "QQQ"])
    qqq = monthly_last(qqq_proxy_daily(closes))
    fx = thb_per_usd_monthly()
    # KF months from DESIGN_START, as PREREG locks them. The ranking reads KF only; QQQ and FX
    # are needed only inside the cash-flow windows (formation month on), so they are put on
    # the KF months instead of cutting KF to their span (the QQQ proxy starts 1985-10).
    months = ind.index.intersection(mkt_r.index)
    if (np.diff(months.asi8) != 1).any():
        raise SystemExit("KF months are not contiguous: positional windows would be wrong")
    return ind.loc[months], mkt_r.loc[months], qqq.reindex(months), fx.reindex(months)


def levels_from_returns(r: pd.DataFrame | pd.Series, fee: float) -> pd.DataFrame | pd.Series:
    """Level at the end of each month, 1.0 one month before the first return."""
    return (1.0 + r - fee / 12.0).cumprod()


def main() -> None:
    ind_r, mkt_r, qqq_lv, fx = load()
    n = len(ind_r)
    ind_lv = levels_from_returns(ind_r, IND_FEE)
    gross_lv = levels_from_returns(ind_r, 0.0)
    mkt_lv = levels_from_returns(mkt_r, MKT_FEE)
    levels = ind_lv.copy()
    levels["MKT"] = mkt_lv
    levels["QQQ"] = qqq_lv / qqq_lv.dropna().iloc[0]  # NaN before the proxy starts (1985-10)
    fx_a = fx.to_numpy()
    qqq_a = levels["QQQ"].to_numpy()
    cash_ok = levels["QQQ"].notna().to_numpy() & fx.notna().to_numpy()
    dates = ind_r.index
    mkt_gross = levels_from_returns(mkt_r, 0.0)

    def trailing(i: int) -> pd.Series:
        """Cumulative return over months i-119..i (levels start at 1.0 before month 0)."""
        prior = gross_lv.iloc[i - LOOKBACK] if i >= LOOKBACK else 1.0
        return gross_lv.iloc[i] / prior - 1

    # --- descriptive base rate: next-decade rank of last decade's top / bottom 5 ---
    base = []
    for i in range(LOOKBACK - 1, n - LOOKBACK):
        trail = trailing(i)
        fwd = gross_lv.iloc[i + LOOKBACK] / gross_lv.iloc[i] - 1
        mkt_fwd = float(mkt_gross.iloc[i + LOOKBACK] / mkt_gross.iloc[i] - 1)
        order = trail.sort_values(ascending=False).index
        fwd_rank = fwd.rank(ascending=False)
        for grp, names in (("top5", order[:TOP]), ("bottom5", order[-TOP:])):
            for nm in names:
                base.append(
                    {
                        "formed": str(dates[i]),
                        "group": grp,
                        "industry": nm,
                        "trail": float(trail[nm]),
                        "fwd": float(fwd[nm]),
                        "fwd_rank": float(fwd_rank[nm]),
                        "beat_mkt": float(fwd[nm] > mkt_fwd),
                    }
                )
        base.append(
            {
                "formed": str(dates[i]),
                "group": "all",
                "industry": "*",
                "trail": np.nan,
                "fwd": float(fwd.mean()),
                "fwd_rank": np.nan,
                "beat_mkt": float((fwd > mkt_fwd).mean()),
            }
        )
        base.append(
            {
                "formed": str(dates[i]),
                "group": "spearman",
                "industry": "*",
                "trail": np.nan,
                "fwd": float(trail.rank().corr(fwd.rank())),
                "fwd_rank": np.nan,
                "beat_mkt": np.nan,
            }
        )
    bdf = pd.DataFrame(base)
    bdf.to_csv(HERE / "kf_decade_base_rate.csv", index=False)

    # --- rules on the owner's THB cash flow ---
    rows: dict[tuple[str, int], list[dict[str, float]]] = {}
    for h in HORIZONS:
        for i in range(LOOKBACK - 1, n - h):
            if not cash_ok[i : i + h + 1].all():
                raise SystemExit(f"QQQ proxy or FX missing in the {h}m window from {dates[i]}")
            order = trailing(i).sort_values(ascending=False).index
            rules = {
                "R-W top5": {nm: 1 / TOP for nm in order[:TOP]},
                "R-L bottom5": {nm: 1 / TOP for nm in order[-TOP:]},
                "REF-M market": {"MKT": 1.0},
            }
            q = simulate(levels, {"QQQ": 1.0}, fx, i, h)
            paid = START_THB + MONTHLY_THB * h
            for name, w in rules.items():
                fees = dict.fromkeys(w, MKT_FEE if name.startswith("REF") else IND_FEE)
                p = simulate(levels, w, fx, i, h, fees)
                ab, fired = abandoned_terminal(p, q, qqq_a[i : i + h + 1], fx_a[i : i + h + 1])
                rows.setdefault((name, h), []).append(
                    {
                        "start": str(dates[i]),
                        "terminal": p.terminal_thb,
                        "qqq": q.terminal_thb,
                        "dd": max_dd(p.twr),
                        "trail": longest_run_below(p.values_thb, q.values_thb),
                        "ab_terminal": ab,
                        "ab_fired": float(fired),
                        "fees": p.fees_thb,
                        "paid": paid,
                        "last36": float(p.twr[-1] / p.twr[-37]),
                    }
                )
    summ = []
    for (name, h), rr in rows.items():
        d = summarize(rr, name)
        d["h"] = h
        summ.append(d)
        pd.DataFrame(rr).to_csv(HERE / f"kf_decade_{name.split()[0]}_{h}m.csv", index=False)
    sdf = pd.DataFrame(summ)

    # --- verdicts (locked in PREREG) ---
    verdict = {}
    for name in ("R-W top5", "R-L bottom5"):
        ok = all(
            float(sdf[(sdf.rule == name) & (sdf.h == h)].ratio_p50.iloc[0]) > 1
            and float(sdf[(sdf.rule == name) & (sdf.h == h)].p_beat.iloc[0]) > 0.5
            for h in (84, 120)
        )
        verdict[name] = "BEATS QQQ (exploratory)" if ok else "FAIL"

    # --- write md ---
    top = bdf[bdf.group == "top5"]
    bot = bdf[bdf.group == "bottom5"]
    allg = bdf[bdf.group == "all"]
    sp = bdf[bdf.group == "spearman"]
    nform = bdf.formed.nunique()
    lines = [
        "# KF49: does last decade's winner win the next decade? (1985+ only)",
        "",
        f"Formations {bdf.formed.min()}..{bdf.formed.max()} ({nform} months, about "
        f"{nform / 120 + 1:.1f} independent decades). Sealed 1932-1984 not read. "
        "Industries are not investable as such; 0.40%/yr fee applied in the cash-flow test.",
        "",
        "## Base rate (next 120 months, raw VW returns)",
        "",
        "| group | median next-decade rank of 49 | in next top 5 | in next top half | beat KF market |",
        "|---|---|---|---|---|",
        f"| past top 5 | {top.fwd_rank.median():.0f} | {(top.fwd_rank <= 5).mean():.0%} | "
        f"{(top.fwd_rank <= 24.5).mean():.0%} | {top.beat_mkt.mean():.0%} |",
        f"| past bottom 5 | {bot.fwd_rank.median():.0f} | {(bot.fwd_rank <= 5).mean():.0%} | "
        f"{(bot.fwd_rank <= 24.5).mean():.0%} | {bot.beat_mkt.mean():.0%} |",
        f"| any industry | 25 | 10% | 50% | {allg.beat_mkt.mean():.0%} |",
        "",
        f"Rank correlation, trailing vs next decade, averaged over formations: "
        f"{sp.fwd.mean():+.2f} (10th-90th pct of formations {sp.fwd.quantile(0.1):+.2f} to "
        f"{sp.fwd.quantile(0.9):+.2f}).",
        "",
        "## Owner's THB cash flow (80,042 + 7,500/month) vs QQQ proxy",
        "",
        "| rule | h | starts | p10 | p50 | p90 | QQQ p50 | ratio p50 | P(beat QQQ) | TWR DD p50 | worst | P(trail>60m) | abandon | P(beat) after abandon | fees p50 | P(< money in) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in sdf.sort_values(["h", "rule"]).iterrows():
        lines.append(
            f"| {r.rule} | {r.h} | {r.starts} | {r.p10:,.0f} | {r.p50:,.0f} | {r.p90:,.0f} | "
            f"{r.qqq_p50:,.0f} | {r.ratio_p50:.2f} | {r.p_beat:.0%} | {r.twr_dd_p50:.0%} | "
            f"{r.twr_dd_worst:.0%} | {r.p_trail_gt60:.0%} | {r.abandon_rate:.0%} | "
            f"{r.ab_p_beat:.0%} | {r.fees_p50:,.0f} | {r.loss_rate:.0%} |"
        )
    lines += ["", "## Locked verdicts", ""]
    lines += [f"- {k}: **{v}**" for k, v in verdict.items()]
    (HERE / "kf_decade.md").write_text("\n".join(lines) + "\n")
    sdf.to_csv(HERE / "kf_decade_summary.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
