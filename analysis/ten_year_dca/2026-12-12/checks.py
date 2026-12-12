import sys

sys.path.insert(
    0,
    "/Users/sittiponghemloun/Developer/my_project/portfolio-management/analysis/ten_year_dca/2026-12-12",
)
import numpy as np
import pandas as pd
from common import MONTHLY_THB, START_THB
from owner_yardstick import build_levels

b = pd.read_csv("kf_decade_base_rate.csv")
b["era"] = pd.cut(
    b.formed.str[:4].astype(int), [1993, 1999, 2009, 2016], labels=["1994-99", "2000-09", "2010-16"]
)
assert b.era.notna().all(), "a formation year falls outside the era bins"
for era, g in b.groupby("era", observed=True):
    top = g[g.group == "top5"]
    sp = g[g.group == "spearman"]
    print(
        f"{era}: formations {g.formed.nunique()}, top5 beat mkt {top.beat_mkt.mean():.0%}, median next rank {top.fwd_rank.median():.0f}, rank corr {sp.fwd.mean():+.2f}"
    )

lv, fx = build_levels()
f = fx.to_numpy()
L = lv[["QQQ", "MEM"]].to_numpy()
ok = ~np.isnan(L).any(1)
tgt = np.array([0.7, 0.3])
h = 120


def run(s, mode):
    u = np.zeros(2)
    uq = 0.0
    for t in range(h):
        c = (START_THB if t == 0 else 0) + MONTHLY_THB
        usd = c / f[s + t]
        if mode == "fixed":
            add = usd * tgt
        else:  # top-up underweight first (lab cashflow idea)
            val = u * L[s + t]
            tot = val.sum() + usd
            need = np.maximum(tgt * tot - val, 0)
            add = need / need.sum() * usd if need.sum() > 0 else usd * tgt
        u += add / L[s + t]
        uq += usd / L[s + t, 0]
    return (u * L[s + h]).sum() * f[s + h], uq * L[s + h, 0] * f[s + h]


for mode in ("fixed", "topup"):
    r = [run(s, mode) for s in range(len(lv) - h) if ok[s : s + h + 1].all()]
    a = np.array(r)
    print(
        mode,
        len(a),
        f"P(beat) {np.mean(a[:, 0] > a[:, 1]):.0%}",
        f"median ratio {np.median(a[:, 0] / a[:, 1]):.3f}",
    )
