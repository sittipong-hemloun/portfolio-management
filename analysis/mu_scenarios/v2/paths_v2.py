"""v2 paths: MU's own daily moves, re-weighted so the 12-month end point follows the pooled distribution.

1. Block-bootstrap 80,000 paths from MU's last 10 years of daily log returns (standardised, scaled to the
   option ATM vol 0.605, median end point shifted to the pooled median so weights stay moderate).
2. Importance weights = pooled density / bootstrap density of the end point (60 bins in ln return).
   Effective sample size is reported. The paths drawn are illustrations of how a year of MU can unfold
   given an end point, not forecasts of the path.
3. Resample paths by weight; bucket by end point (Bull >= +40%, Bear <= 1/1.4 - 1); per bucket draw one
   typical path (end at the bucket median, inside its own 10-90% band every month, typical roughness).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yfinance as yf

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
S0 = 778.31
T0 = "2026-11-13"
N_PATHS = 80_000
HORIZON, MONTH, MONTHS = 252, 21, 12
BLOCK = 10
SIGMA = 0.605
BULL_RET, BEAR_RET = 0.40, 1 / 1.4 - 1
SEED = 20261118


def bootstrap(rng: np.random.Generator, shift_total: float) -> np.ndarray:
    h = yf.Ticker("MU").history(period="max", auto_adjust=True)["Close"].dropna()
    h.index = h.index.tz_localize(None)
    r = np.log(h.loc[:T0]).diff().dropna().tail(2520).to_numpy()
    z = (r - r.mean()) / r.std()
    n_blocks = -(-HORIZON // BLOCK)
    starts = rng.integers(0, len(z), size=(N_PATHS, n_blocks))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % len(z)
    zz = z[idx.reshape(N_PATHS, -1)[:, :HORIZON]]
    logp = np.cumsum(zz * SIGMA / np.sqrt(252), axis=1)
    t = np.arange(1, HORIZON + 1) / HORIZON
    c = shift_total - np.median(logp[:, -1])
    return (logp + c * t[None, :]).astype(np.float32)


def weights(boot_end: np.ndarray, target: np.ndarray) -> np.ndarray:
    edges = np.linspace(-2.0, 2.0, 61)
    th, _ = np.histogram(np.clip(target, -2, 2), edges, density=True)
    bh, _ = np.histogram(np.clip(boot_end, -2, 2), edges, density=True)
    b = np.clip(np.digitize(np.clip(boot_end, -2, 2), edges) - 1, 0, 59)
    return th[b] / np.maximum(bh[b], 1e-9)


def pick(sub: np.ndarray) -> int:
    term = sub[:, -1]
    med = np.median(term)
    steps = np.diff(np.concatenate([np.zeros((len(sub), 1)), sub], axis=1), axis=1)
    rough = steps.std(axis=1)
    for lo_q, hi_q in ((10, 90), (5, 95), (1, 99)):
        lo, hi = np.percentile(sub, lo_q, axis=0), np.percentile(sub, hi_q, axis=0)
        ok = (np.abs(term - med) < 0.03) & np.all((sub >= lo) & (sub <= hi), axis=1)
        if ok.sum() >= 5:
            break
    cand = np.flatnonzero(ok)
    return int(cand[np.argmin(np.abs(rough[cand] - np.median(rough[cand])))])


def main() -> None:
    rng = np.random.default_rng(SEED)
    fm = json.loads((OUT / "final_model.json").read_text())
    target = np.load(OUT / "final_logret.npy").astype(float)
    logp = bootstrap(rng, float(np.median(target)))
    w = weights(logp[:, -1], target)
    ess = float(w.sum() ** 2 / (w**2).sum())
    pick_idx = rng.choice(N_PATHS, size=60_000, p=w / w.sum())
    lp = logp[pick_idx]
    months = lp[:, np.arange(1, MONTHS + 1) * MONTH - 1]
    end_ret = np.expm1(lp[:, -1])
    bucket = {"bull": end_ret >= BULL_RET, "bear": end_ret <= BEAR_RET}
    bucket["moderate"] = ~(bucket["bull"] | bucket["bear"])
    runmin = np.minimum.accumulate(lp, axis=1)[:, -1]
    runmax = np.maximum.accumulate(lp, axis=1)[:, -1]
    out: dict = {
        "ess": ess, "ess_share": ess / N_PATHS, "n_paths": N_PATHS, "sigma": SIGMA,
        "resample_share": {k: float(v.mean()) for k, v in bucket.items()},
        "final_probs": {k: fm["final"][k] for k in ("bull", "moderate", "bear")},
        "p_touch_minus30_any": float((runmin <= np.log(0.7)).mean()),
        "p_touch_plus50_any": float((runmax >= np.log(1.5)).mean()),
        "scenarios": {},
    }  # fmt: skip
    for k, m in bucket.items():
        sub = months[m]
        i = pick(sub)
        band = np.percentile(sub, [10, 25, 50, 75, 90], axis=0)
        term = lp[m, -1]
        out["scenarios"][k] = {
            "path": [S0] + (S0 * np.exp(sub[i])).round(1).tolist(),
            "p25": [S0] + (S0 * np.exp(band[1])).round(1).tolist(),
            "p75": [S0] + (S0 * np.exp(band[3])).round(1).tolist(),
            "p10": [S0] + (S0 * np.exp(band[0])).round(1).tolist(),
            "p90": [S0] + (S0 * np.exp(band[4])).round(1).tolist(),
            "median_end": float(S0 * np.exp(np.median(term))),
            "mean_end": float((S0 * np.exp(term)).mean()),
            "end_p10": float(S0 * np.exp(np.percentile(term, 10))),
            "end_p90": float(S0 * np.exp(np.percentile(term, 90))),
            "touch_dn30": float((runmin[m] <= np.log(0.7)).mean()),
            "touch_up50": float((runmax[m] >= np.log(1.5)).mean()),
            "median_low": float(S0 * np.exp(np.median(runmin[m]))),
            "median_high": float(S0 * np.exp(np.median(runmax[m]))),
        }
    all_band = np.percentile(months, [5, 25, 50, 75, 95], axis=0)
    out["all_band_p5_p25_p50_p75_p95"] = (S0 * np.exp(all_band)).round(1).tolist()
    (OUT / "paths_v2.json").write_text(json.dumps(out, indent=1))
    print(f"ESS {ess:,.0f} of {N_PATHS:,} ({ess / N_PATHS:.0%})")
    print(
        "final probs",
        {k: round(v, 3) for k, v in out["final_probs"].items()},
        "resample",
        {k: round(v, 3) for k, v in out["resample_share"].items()},
    )
    for k, v in out["scenarios"].items():
        print(
            k,
            "median end",
            round(v["median_end"]),
            "mean",
            round(v["mean_end"]),
            "p10-90",
            round(v["end_p10"]),
            round(v["end_p90"]),
            "touch-30",
            round(v["touch_dn30"], 2),
            "touch+50",
            round(v["touch_up50"], 2),
        )
        print("   path", [round(x) for x in v["path"]])
    print(
        "any-path touch -30%:",
        round(out["p_touch_minus30_any"], 2),
        "+50%:",
        round(out["p_touch_plus50_any"], 2),
    )


if __name__ == "__main__":
    main()
