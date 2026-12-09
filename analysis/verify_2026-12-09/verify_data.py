"""Verification 2026-12-09, part 2: data integrity and the claims behind the picks.

F. SMH history (Semiconductor HOLDRS until 2011-12): one-day jumps, behaviour vs SOXX before/after.
G. MEM proxy: one-day moves above 25%.
H. Micron quarterly revenue and filing dates: FMP (used by the FV-dip gate) vs SEC companyfacts.
I. "Only chips and memory beat QQQ": 10/15/20-year CAGR vs QQQ for every fund in the cache.
J. SMH dip base rate: how many separate episodes the 19 months come from.
K. First-passage odds for the picks' levels: from every past day, how often did the fund reach
   +upside_low before closing below the stop distance, within 36 months.
Local files only (price cache to 2026-12-04, FMP disk cache, SEC companyfacts cache).
    .venv/bin/python analysis/verify_2026-12-09/verify_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "config")]

import fmp  # noqa: E402
import growth_replay as gr  # noqa: E402
from etf_universe import RUN_CONFIG, ranking_universe  # noqa: E402

CACHE = ROOT / "data" / ".cache" / "ohlcv_max_ac5aef9f7583ee3d.parquet"
OUT = Path(__file__).parent


def load() -> dict[str, pd.Series]:
    raw = pd.read_parquet(CACHE)
    raw.columns = pd.MultiIndex.from_tuples([tuple(c.split("\x1f")) for c in raw.columns])
    out = {t: raw[t]["Close"].dropna() for t in raw.columns.get_level_values(0).unique()}
    bc = RUN_CONFIG["leverage_test"]["basket"]
    fee = float(RUN_CONFIG["leverage_test"]["pairs"]["BASKET"]["fee_core"])
    out["MEM"] = gr.build_memory_proxy(out, bc, fee)
    return out


def part_f(cl: dict[str, pd.Series]) -> None:
    s = cl["SMH"]
    r = s.pct_change().dropna()
    big = r[r.abs() > 0.15]
    print(f"F. SMH one-day moves > 15%: {len(big)}")
    print(big.round(3).to_string())
    around = r.loc["2011-11-15":"2012-01-15"]
    print(f"   SMH around the 2011-12 conversion: max |1-day| {around.abs().max():.3f}")
    j = pd.DataFrame({"SMH": r, "SOXX": cl["SOXX"].pct_change()}).dropna()
    for lo, hi in (("2001-08", "2011-11"), ("2012-01", "2026-12")):
        x = j.loc[lo:hi]
        te = (x.SMH - x.SOXX).std() * np.sqrt(252)
        print(f"   {lo}..{hi}: daily corr SMH-SOXX {x.SMH.corr(x.SOXX):.3f}, tracking diff vol {te:.3f}")


def part_g(cl: dict[str, pd.Series]) -> None:
    r = cl["MEM"].pct_change().dropna()
    big = r[r.abs() > 0.25]
    print(f"G. MEM proxy one-day moves > 25%: {len(big)}  (start {cl['MEM'].index[0].date()})")
    if len(big):
        print(big.round(3).to_string())
    print(f"   largest one-day moves: {r.nsmallest(3).round(3).to_dict()} / {r.nlargest(3).round(3).to_dict()}")


def part_h() -> None:
    sec = json.load(open(ROOT / "data" / ".cache" / "mu_companyfacts.json"))["facts"]["us-gaap"]
    rows = []
    for tag in ("SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"):
        for x in sec.get(tag, {}).get("units", {}).get("USD", []):
            if x.get("form") in ("10-Q", "10-K") and x.get("start") and x.get("end"):
                days = (pd.Timestamp(x["end"]) - pd.Timestamp(x["start"])).days
                if 80 <= days <= 100:  # one quarter
                    rows.append({"end": pd.Timestamp(x["end"]), "sec_rev": x["val"],
                                 "sec_filed": pd.Timestamp(x["filed"])})
    sec_q = pd.DataFrame(rows).sort_values("sec_filed").drop_duplicates("end", keep="first")
    f = pd.DataFrame(fmp.income_statement("MU", period="quarter", limit=200) or [])
    f["date"] = pd.to_datetime(f["date"])
    f["filingDate"] = pd.to_datetime(f["filingDate"])
    out = []
    for _, q in sec_q.iterrows():
        m = f[(f["date"] - q["end"]).abs() <= pd.Timedelta(days=45)]
        if m.empty:
            continue
        m = m.iloc[0]
        out.append({"quarter_end": q["end"].date(), "sec_rev_bn": q["sec_rev"] / 1e9,
                    "fmp_rev_bn": m["revenue"] / 1e9, "sec_first_filed": q["sec_filed"].date(),
                    "fmp_filing": m["filingDate"].date(),
                    "filing_gap_days": (m["filingDate"] - q["sec_filed"]).days})
    o = pd.DataFrame(out)
    o["rev_diff_pct"] = o["fmp_rev_bn"] / o["sec_rev_bn"] - 1
    o.to_csv(OUT / "H_mu_fmp_vs_sec.csv", index=False)
    print(f"H. MU quarters matched FMP vs SEC: {len(o)} ({o.quarter_end.min()}..{o.quarter_end.max()})")
    print(f"   revenue |diff| > 1%: {(o.rev_diff_pct.abs() > 0.01).sum()};  "
          f"FMP filing date later than SEC first filing: {(o.filing_gap_days > 0).sum()}, "
          f"earlier: {(o.filing_gap_days < 0).sum()} (max early {o.filing_gap_days.min()} days)")
    bad = o[(o.rev_diff_pct.abs() > 0.01) | (o.filing_gap_days < 0)]
    if len(bad):
        print(bad.round(3).to_string(index=False))


def part_i(cl: dict[str, pd.Series]) -> None:
    funds = sorted(set(ranking_universe()) | {"VGT", "QQQ", "SMH", "MEM", "PPA", "CIBR", "IGV"})
    me = pd.DataFrame({t: cl[t] for t in funds if t in cl}).resample("ME").last()
    me = me[me.index < "2026-12-01"]
    rows = []
    for yrs in (10, 15, 20):
        start = me.index[-1] - pd.DateOffset(years=yrs)
        w = me[me.index >= start - pd.offsets.MonthEnd(1)]
        q = (w["QQQ"].iloc[-1] / w["QQQ"].iloc[0]) ** (1 / yrs) - 1
        for t in w.columns:
            s = w[t]
            if s.iloc[0] != s.iloc[0]:  # no price at the window start
                continue
            c = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
            rows.append({"years": yrs, "fund": t, "cagr": c, "vs_qqq": c - q})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "I_cagr_vs_qqq_all.csv", index=False)
    for yrs in (10, 15, 20):
        x = d[(d.years == yrs) & (d.fund != "QQQ")]
        win = x[x.vs_qqq > 0].sort_values("vs_qqq", ascending=False)
        print(f"I. {yrs}y: {len(x)} funds with full history; beat QQQ: "
              + ", ".join(f"{r.fund} {r.vs_qqq:+.1%}" for r in win.itertuples()))


def part_j(cl: dict[str, pd.Series]) -> None:
    s = cl["SMH"]
    dd = s / s.rolling(252, min_periods=126).max() - 1
    me = s.resample("ME").last()
    ddm = dd.resample("ME").last()
    m = (ddm <= -0.30) & (ddm >= -0.45)
    months = ddm[m].index
    ep, prev = [], None
    for d in months:
        if prev is None or (d.to_period("M") - prev.to_period("M")).n > 3:
            ep.append([d])
        else:
            ep[-1].append(d)
        prev = d
    print(f"J. SMH months at -30..-45% from 252d high: {len(months)} in {len(ep)} episodes "
          "(gap > 3 months = new episode)")
    for e in ep:
        fwd = me.shift(-12) / me - 1
        spy = cl["SPY"].resample("ME").last()
        sfwd = (spy.shift(-12) / spy - 1).reindex(me.index)
        f = fwd.reindex(e)
        x = (fwd - sfwd).reindex(e)
        print(f"   {e[0].date()}..{e[-1].date()} ({len(e)} m): 12m fwd median {f.median():+.2f}, "
              f"beat SPY {(x > 0).mean():.0%} of months with data ({x.notna().sum()})")


def first_passage(s: pd.Series, up: float, down: float, horizon: int = 756) -> tuple[float, float, int]:
    """Share of days from which the close reached +up before closing at or below -down."""
    p = s.to_numpy(dtype=float)
    hit_up = hit_dn = n = 0
    for i in range(0, len(p) - 1):
        seg = p[i + 1 : i + 1 + horizon] / p[i] - 1.0
        if len(seg) < horizon:
            break
        iu = np.argmax(seg >= up) if (seg >= up).any() else None
        idn = np.argmax(seg <= -down) if (seg <= -down).any() else None
        n += 1
        if iu is not None and (idn is None or iu < idn):
            hit_up += 1
        elif idn is not None:
            hit_dn += 1
    return hit_up / n, hit_dn / n, n


def part_k(cl: dict[str, pd.Series]) -> None:
    cases = [("SMH", 0.25, 340.00 / 423.32), ("IGV", 0.20, 84.72 / 98.76), ("IGV", 0.20, 91.98 / 98.76)]
    for t, up, stop_ratio in cases:
        down = 1 - stop_ratio
        u, d, n = first_passage(cl[t], up, down)
        dd = cl[t] / cl[t].rolling(252, min_periods=126).max() - 1
        sub = cl[t][(dd <= -0.30) & (dd >= -0.45)] if t == "SMH" else cl[t][(dd <= -0.08) & (dd >= -0.20)]
        # conditional: only start days in the pick's current state
        p = cl[t]
        cu = cd = cn = 0
        idx = {d: i for i, d in enumerate(p.index)}
        arr = p.to_numpy(dtype=float)
        for day in sub.index:
            i = idx[day]
            seg = arr[i + 1 : i + 757] / arr[i] - 1.0
            if len(seg) < 756:
                continue
            iu = np.argmax(seg >= up) if (seg >= up).any() else None
            idn = np.argmax(seg <= -down) if (seg <= -down).any() else None
            cn += 1
            if iu is not None and (idn is None or iu < idn):
                cu += 1
            elif idn is not None:
                cd += 1
        print(f"K. {t}: +{up:.0%} before -{down:.1%} within 36m — all days {u:.2f} (stop first {d:.2f}, n={n}); "
              f"days in current state {cu / cn if cn else float('nan'):.2f} (n={cn})")


def main() -> None:
    pd.set_option("display.width", 220)
    cl = load()
    part_f(cl)
    part_g(cl)
    part_h()
    part_i(cl)
    part_j(cl)
    part_k(cl)


if __name__ == "__main__" and "--extra" not in sys.argv:
    main()


def part_l(cl: dict[str, pd.Series]) -> None:
    """Month-end base rates quoted in REPORT / picks.json (SMH at -30..-45%, IGV at -8..-20%)."""
    spy = cl["SPY"].resample("ME").last()
    for t, lo, hi in (("SMH", -0.45, -0.30), ("IGV", -0.20, -0.08)):
        s = cl[t]
        dd = (s / s.rolling(252, min_periods=126).max() - 1).resample("ME").last()
        me = s.resample("ME").last()
        sp = spy.reindex(me.index)
        f12 = me.shift(-12) / me - 1
        x12 = f12 - (sp.shift(-12) / sp - 1)
        m = (dd <= hi) & (dd >= lo)
        e = pd.DataFrame({"f12": f12, "x12": x12})[m].dropna()
        allx = x12.dropna()
        print(f"L. {t} at [{lo:.0%},{hi:.0%}]: {int(m.sum())} months, {len(e)} with 12m outcome: "
              f"median {e.f12.median():+.3f}, positive {(e.f12 > 0).mean():.2f}, beat SPY {(e.x12 > 0).mean():.2f} "
              f"(all months beat SPY {(allx > 0).mean():.2f}, n={len(allx)})")


def part_m(cl: dict[str, pd.Series]) -> None:
    """Drawdowns and time underwater quoted in the grill (monthly closes)."""
    me = pd.DataFrame({t: cl[t] for t in ("QQQ", "SMH", "MEM", "MU")}).resample("ME").last()
    me = me[me.index < "2026-12-01"]
    for t in me.columns:
        s = me[t].dropna()
        dd = s / s.cummax() - 1
        tr = dd.idxmin()
        pk = s.loc[:tr].idxmax()
        rec = s.loc[tr:][s.loc[tr:] >= s.loc[pk]]
        rec_d = rec.index[0].date() if len(rec) else "not yet"
        months = (rec.index[0].to_period("M") - pk.to_period("M")).n if len(rec) else None
        print(f"M. {t}: max DD {dd.min():.1%} (peak {pk.date()}, trough {tr.date()}, back {rec_d}, "
              f"{months} months peak-to-recovery)")


if __name__ == "__main__" and "--extra" in sys.argv:
    _cl = load()
    part_l(_cl)
    part_m(_cl)
