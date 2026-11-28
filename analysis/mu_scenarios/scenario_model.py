"""Engine C: turn the headline probabilities into 12 monthly price paths per scenario.

1. Headline bucket probabilities = 70% option-implied (real-world mu_mid) + 30% analog
   (mean of the four strict-state weightings). Weights are my judgment, fixed here
   before the paths were drawn; see REPORT.md for the sensitivity.
2. Monte Carlo: stationary block bootstrap of MU's own last-10-year daily log returns,
   standardised then scaled to the option ATM vol, drift pinned so E[S_T] = S0 e^(mu).
   It supplies SHAPE (wiggle, drawdown inside the year), not the probabilities.
3. Each simulated path is put in the bear / base / bull bucket by its terminal price.
   The path shown for a bucket is a real simulated path whose end point sits at the
   bucket's median and whose month-to-month roughness is typical for the bucket
   (the nearest-to-median path is too smooth to be believable).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yfinance as yf
from params import BEAR_MAX_RET, BULL_MIN_RET, HORIZON_DAYS, MONTH_DAYS, N_MONTHS, OUT, T0, TICKER

N_PATHS = 60_000
BLOCK = 10
W_OPTIONS, W_ANALOG = 0.70, 0.30
SEED = 20261116


def headline() -> dict:
    opt = json.loads((OUT / "options_engine.json").read_text())
    rob = json.loads((OUT / "analog_robustness.json").read_text())["strict"]
    ana = {k: float(np.mean([rob[v][k] for v in rob])) for k in ("bear", "bull")}
    ana["base"] = 1.0 - ana["bear"] - ana["bull"]
    o = opt["cases"]["mu_mid"]
    out = {k: W_OPTIONS * o[k] + W_ANALOG * ana[k] for k in ("bear", "base", "bull")}
    return {
        "headline": out,
        "options_mu_mid": {k: o[k] for k in ("bear", "base", "bull")},
        "analog_mean_strict": ana,
        "options_atm_iv": float(np.mean(opt["atm_iv"])),
        "s0": opt["s0"],
        "mu": opt["mu_mid"],
        "options_cases": {
            n: {k: c[k] for k in ("bear", "base", "bull")} for n, c in opt["cases"].items()
        },
    }


def bootstrap_paths(sigma: float, mu: float, rng: np.random.Generator) -> np.ndarray:
    h = yf.Ticker(TICKER).history(period="max", auto_adjust=True)["Close"].dropna()
    h.index = h.index.tz_localize(None)
    r = np.log(h.loc[:T0]).diff().dropna().tail(2520).to_numpy()
    z = (r - r.mean()) / r.std()
    n = len(z)
    # stationary block bootstrap: contiguous blocks of BLOCK days from random starts
    n_blocks = -(-HORIZON_DAYS // BLOCK)
    starts = rng.integers(0, n, size=(N_PATHS, n_blocks))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % n
    zz = z[idx.reshape(N_PATHS, -1)[:, :HORIZON_DAYS]]
    logp = np.cumsum(zz * sigma / np.sqrt(252), axis=1)
    t = np.arange(1, HORIZON_DAYS + 1) / HORIZON_DAYS
    c = mu - np.log(np.mean(np.exp(logp[:, -1])))  # pin E[S_T/S0] = e^mu
    return (logp + c * t[None, :]).astype(np.float32)


def pick_path(logp_m: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
    """A believable member of the bucket.

    Terminal at the bucket median, inside the bucket's own 10-90% band every month
    (so it is not an outlier on the way), and month-to-month roughness typical for the
    bucket (the nearest-to-median path is too smooth to be believable).
    """
    idx = np.flatnonzero(mask)
    sub = logp_m[idx]
    term = sub[:, -1]
    med = np.median(term)
    steps = np.diff(np.concatenate([np.zeros((len(idx), 1)), sub], axis=1), axis=1)
    rough = steps.std(axis=1)
    for lo_q, hi_q in ((10, 90), (5, 95), (1, 99)):
        lo, hi = np.percentile(sub, lo_q, axis=0), np.percentile(sub, hi_q, axis=0)
        ok = (np.abs(term - med) < 0.03) & np.all((sub >= lo) & (sub <= hi), axis=1)
        if ok.sum() >= 5:
            break
    cand = np.flatnonzero(ok)
    target = np.median(rough[cand])
    return int(idx[cand[np.argmin(np.abs(rough[cand] - target))]])


def main() -> None:
    hd = headline()
    s0, sigma, mu = hd["s0"], hd["options_atm_iv"], hd["mu"]
    rng = np.random.default_rng(SEED)
    logp = bootstrap_paths(sigma, mu, rng)
    ret_t = np.expm1(logp[:, -1])
    bucket = {
        "bear": ret_t <= BEAR_MAX_RET,
        "bull": ret_t >= BULL_MIN_RET,
    }
    bucket["base"] = ~(bucket["bear"] | bucket["bull"])
    mc_share = {k: float(v.mean()) for k, v in bucket.items()}
    month_idx = np.arange(1, N_MONTHS + 1) * MONTH_DAYS - 1
    logp_m = logp[:, month_idx]
    runmin = np.minimum.accumulate(logp, axis=1)[:, -1]
    runmax = np.maximum.accumulate(logp, axis=1)[:, -1]

    sc: dict = {}
    for name, m in bucket.items():
        i = pick_path(logp_m, m, rng)
        band = np.percentile(logp_m[m], [10, 25, 50, 75, 90], axis=0)
        sc[name] = {
            "probability": hd["headline"][name],
            "mc_share": mc_share[name],
            "path": [s0] + (s0 * np.exp(logp_m[i])).tolist(),
            "band_p10_p25_p50_p75_p90": (s0 * np.exp(band)).round(1).tolist(),
            "terminal_median": float(s0 * np.exp(np.median(logp[m, -1]))),
            "terminal_p10_p90": [
                float(s0 * np.exp(np.percentile(logp[m, -1], q))) for q in (10, 90)
            ],
            "p_touch_minus30pct": float((runmin[m] <= np.log(0.7)).mean()),
            "p_touch_plus50pct": float((runmax[m] >= np.log(1.5)).mean()),
            "median_lowest_point": float(s0 * np.exp(np.median(runmin[m]))),
            "median_highest_point": float(s0 * np.exp(np.median(runmax[m]))),
        }
    allband = np.percentile(logp_m, [5, 25, 50, 75, 95], axis=0)
    out = {
        "s0": s0,
        "t0": T0,
        "sigma_used": sigma,
        "mu_used": mu,
        "n_paths": N_PATHS,
        "headline": hd,
        "mc_bucket_share": mc_share,
        "all_paths_band_p5_p25_p50_p75_p95": (s0 * np.exp(allband)).round(1).tolist(),
        "scenarios": sc,
        "p_touch_minus30_any": float((runmin <= np.log(0.7)).mean()),
        "p_touch_plus50_any": float((runmax >= np.log(1.5)).mean()),
    }
    (OUT / "scenario_model.json").write_text(json.dumps(out, indent=2))
    print("headline:", {k: round(v, 3) for k, v in hd["headline"].items()})
    print("options :", {k: round(v, 3) for k, v in hd["options_mu_mid"].items()})
    print("analog  :", {k: round(v, 3) for k, v in hd["analog_mean_strict"].items()})
    print(
        "MC share:",
        {k: round(v, 3) for k, v in mc_share.items()},
        "sigma",
        round(sigma, 3),
        "mu",
        round(mu, 3),
    )
    for k, v in sc.items():
        print(
            k,
            "terminal med",
            round(v["terminal_median"]),
            "p10-90",
            [round(x) for x in v["terminal_p10_p90"]],
        )
        print("   path", [round(x) for x in v["path"]])
        print(
            "   touch -30%:",
            round(v["p_touch_minus30pct"], 2),
            "touch +50%:",
            round(v["p_touch_plus50pct"], 2),
        )
    print(
        "all-paths p5..p95 terminal:",
        [
            round(x)
            for x in out["all_paths_band_p5_p25_p50_p75_p95"]
            and [b[-1] for b in out["all_paths_band_p5_p25_p50_p75_p95"]]
        ],
    )
    print(
        "any-path touch -30%:",
        round(out["p_touch_minus30_any"], 2),
        "touch +50%:",
        round(out["p_touch_plus50_any"], 2),
    )
    pd.DataFrame(
        {k: v["path"] for k, v in sc.items()}, index=[f"M{i}" for i in range(N_MONTHS + 1)]
    ).round(2).to_csv(OUT / "scenario_paths.csv")


if __name__ == "__main__":
    main()
