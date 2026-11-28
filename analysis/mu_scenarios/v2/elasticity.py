"""How much MU's price moved over the next four quarters when its EPS changed (hindsight EPS).

y = ln(price 4 quarters after the filing / price at the filing)
R = EPS of the next 4 quarters / EPS of the last 4 quarters (both positive)
y = alpha + beta ln(R) + eps, quarters since 2013-08 (earlier filing dates are unreliable).

Two fits, shown side by side as equals (no one of them is a bound on the other):
  capped    R in [0.1, 4]  (the range the scenarios live in; n = 29)
  uncapped  every positive-EPS quarter (n = 36; adds the 2016-17 and 2024-25 EPS surges)
Observations overlap (four-quarter windows): about eight are independent, so the block-bootstrap
intervals below are the honest ones. Also stores the realized R of the 11 quarters when gross
margin was >= 45% and within 3 points of its 8-quarter high ("late cycle").
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(7)


def fit(o: pd.DataFrame) -> dict:
    x, y = np.log(o.R.to_numpy()), o.y.to_numpy()
    b = np.polyfit(x, y, 1)
    r = y - np.polyval(b, x)
    boots = []
    for _ in range(5000):
        st = RNG.integers(0, len(o), size=len(o) // 4 + 1)
        ii = np.concatenate([(s + np.arange(4)) % len(o) for s in st])[: len(o)]
        boots.append(np.polyfit(x[ii], y[ii], 1))
    boots = np.array(boots)
    return {
        "n": len(o), "beta": float(b[0]), "alpha": float(b[1]), "sigma": float(r.std(ddof=2)),
        "r2": float(1 - r.var() / y.var()),
        "beta_ci90": np.percentile(boots[:, 0], [5, 95]).tolist(),
        "alpha_ci90": np.percentile(boots[:, 1], [5, 95]).tolist(),
    }  # fmt: skip


def main() -> None:
    d = pd.read_csv(HERE / "data" / "mu_regression_table.csv", index_col=0, parse_dates=True)
    d = d[d.index >= "2013-08-01"]
    ok = d[(d.eps_ttm2 > 0) & (d.eps_next4 > 0) & d.y.notna()]
    late = d[(d.gm >= 0.45) & (d.gm >= d.gm_max8 - 0.03) & d.R.notna() & (d.eps_ttm2 > 0)]
    out = {
        "capped": fit(ok[(ok.R >= 0.1) & (ok.R <= 4.0)]),
        "uncapped": fit(ok),
        "late_cycle_R": [float(v) for v in late.R],
        "late_cycle_quarters": [str(i.date()) for i in late.index],
        "late_cycle_share_R_below_0.7": float((late.R < 0.7).mean()),
    }
    (HERE / "data" / "elasticity.json").write_text(json.dumps(out, indent=1))
    for k in ("capped", "uncapped"):
        f = out[k]
        print(
            f"{k:9s} n={f['n']} alpha={f['alpha']:.3f} beta={f['beta']:.3f} sigma={f['sigma']:.3f} R2={f['r2']:.2f} beta90={np.round(f['beta_ci90'], 2).tolist()} alpha90={np.round(f['alpha_ci90'], 2).tolist()}"
        )
    print(
        "late-cycle R:",
        np.round(out["late_cycle_R"], 2).tolist(),
        "share<0.7:",
        round(out["late_cycle_share_R_below_0.7"], 2),
    )


if __name__ == "__main__":
    main()
