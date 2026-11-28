"""v2 model: pool the market-implied and a history-based distribution, then draw paths.

What is fixed in advance and what is not (see PLAN_v2.md, 'Deviations log'):
  M  option-implied real-world distribution of the 12-month price (v1 option engine, mu = 14.3%).
  F  ln(P_T/P_0) = alpha + beta ln(R) + eps, fitted on MU's own quarters (elasticity.py): two fits side
     by side, 'capped' (R in [0.1, 4]) and 'uncapped'; the headline draws each with probability 1/2.
     R = EPS of the next 4 quarters / EPS of the last 4 quarters, the same definition as the fit.
     R is a mixture: with weight W_CONSENSUS the analyst consensus (FY27E 176.50 / FY26 actual 75.52 = 2.34),
     otherwise one of the 11 late-cycle quarters MU actually had, each with ln noise 0.15.
  Pool: W_M x M + W_F x F (50 / 50). Tilt from base rates: only if the three state medians agree in sign
     against the unconditional median (they do not) -> headline tilt 0; the other values stay in the grid.
  Buckets: Bull >= +40%, Bear <= 1/1.4 - 1, Moderate in between. Two groups within 5 points are called a tie.
Chosen while implementing, after the plan: R range cap, 2013-08 start, 50/50 weights, W_CONSENSUS = 0.5,
the late-cycle rule, the tilt rule above. Their neighbours are in the sensitivity grid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "out"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

S0 = 778.31
N = 400_000
SEED = 20261117
W_M, W_F = 0.5, 0.5
W_CONSENSUS = 0.5
R_CONS = (
    176.50 / 75.52
)  # FY27E consensus EPS / FY26 actual (non-GAAP): same definition as the fit's R
SD_LNR_CONS = 0.12  # FY27 largely committed; analyst range 161-215 is about +-0.15 in ln
LATE_NOISE = 0.15
BULL_RET = 0.40
BEAR_RET = 1 / 1.4 - 1
TAU_CAP = 0.10
TIE_POINTS = 0.05


def state_medians() -> tuple[dict, float]:
    rob = json.loads((V1 / "analog_robustness.json").read_text())["strict"]
    ana = json.loads((V1 / "analog_engine.json").read_text())
    return {k: rob[k]["median"] for k in ("episode_weighted", "ex_2000", "since_2010")}, ana[
        "unconditional_cohort_days"
    ]["median"]


def tilts() -> dict:
    meds, base = state_medians()
    gaps = {k: v - base for k, v in meds.items()}
    same_sign = all(g < 0 for g in gaps.values()) or all(g > 0 for g in gaps.values())
    mean_tilt = float(np.clip(0.5 * np.mean(list(gaps.values())), -TAU_CAP, TAU_CAP))
    episode_tilt = float(np.clip(0.5 * gaps["episode_weighted"], -TAU_CAP, TAU_CAP))
    return {
        "headline": mean_tilt if same_sign else 0.0,
        "mean": mean_tilt,
        "episode_only": episode_tilt,
        "same_sign": bool(same_sign),
        "state_medians": meds,
        "unconditional_median": base,
    }


def sample_m(rng: np.random.Generator, n: int) -> np.ndarray:
    opt = json.loads((V1 / "options_engine.json").read_text())
    grid, surv = (np.array(a) for a in opt["surv_grid"])
    price = np.interp(1 - rng.random(n), surv[::-1], grid[::-1])
    return np.log(price / S0)


def sample_f(
    rng: np.random.Generator, n: int, fit: str = "both", w_cons: float = W_CONSENSUS
) -> np.ndarray:
    el = json.loads((HERE / "data" / "elasticity.json").read_text())
    late = np.clip(np.array(el["late_cycle_R"]), 0.15, 3.0)
    from_cons = rng.random(n) < w_cons
    ln_r = np.where(
        from_cons,
        np.log(R_CONS) + SD_LNR_CONS * rng.standard_normal(n),
        np.log(rng.choice(late, n)) + LATE_NOISE * rng.standard_normal(n),
    )
    names = ["capped", "uncapped"] if fit == "both" else [fit]
    pick = rng.integers(0, len(names), n)
    alpha = np.array([el[names[i]]["alpha"] for i in range(len(names))])[pick]
    beta = np.array([el[names[i]]["beta"] for i in range(len(names))])[pick]
    sigma = np.array([el[names[i]]["sigma"] for i in range(len(names))])[pick]
    t5 = rng.standard_t(5, n) / np.sqrt(5 / 3)  # unit variance, fat tails
    return alpha + beta * ln_r + sigma * t5


def pool(rng, n, w_f, w_cons, fit, tau) -> np.ndarray:
    use_f = rng.random(n) < w_f
    return np.where(use_f, sample_f(rng, n, fit, w_cons), sample_m(rng, n)) + tau


def summarise(lr: np.ndarray) -> dict:
    r = np.expm1(lr)
    price = S0 * np.exp(lr)
    q = np.percentile(price, [5, 10, 25, 50, 75, 90, 95])
    return {
        "bull": float((r >= BULL_RET).mean()), "bear": float((r <= BEAR_RET).mean()),
        "moderate": float(((r > BEAR_RET) & (r < BULL_RET)).mean()), "p_up": float((r > 0).mean()),
        "p_ge_50": float((r >= 0.5).mean()), "p_ge_100": float((r >= 1.0).mean()), "p_le_m50": float((r <= -0.5).mean()),
        "mean_price": float(price.mean()), "median_price": float(q[3]),
        "q05_q10_q25_q50_q75_q90_q95": [float(x) for x in q],
    }  # fmt: skip


def main() -> None:
    rng = np.random.default_rng(SEED)
    el = json.loads((HERE / "data" / "elasticity.json").read_text())
    tl = tilts()
    tau = tl["headline"]
    res: dict = {"params": {"w_m": W_M, "w_f": W_F, "w_consensus": W_CONSENSUS, "r_cons": R_CONS, "sd_lnr_cons": SD_LNR_CONS, "tau_headline": tau, "bull_ret": BULL_RET, "bear_ret": BEAR_RET, "tie_points": TIE_POINTS, "capped": {k: el["capped"][k] for k in ("alpha", "beta", "sigma", "n")}, "uncapped": {k: el["uncapped"][k] for k in ("alpha", "beta", "sigma", "n")}}, "tilt": tl}  # fmt: skip
    res["M"] = summarise(sample_m(rng, N))
    for fit in ("capped", "uncapped", "both"):
        res[f"F_{fit}"] = summarise(sample_f(rng, N, fit))
    res["F"] = res["F_both"]
    final = pool(rng, N, W_F, W_CONSENSUS, "both", tau)
    res["final"] = summarise(final)
    res["final_tilt_mean"] = summarise(pool(rng, N, W_F, W_CONSENSUS, "both", tl["mean"]))
    res["final_tilt_episode"] = summarise(
        pool(rng, N, W_F, W_CONSENSUS, "both", tl["episode_only"])
    )
    grid = []
    for w_f in (0.2, 0.5, 0.8):
        for w_c in (0.2, 0.5, 0.8):
            for fit in ("capped", "uncapped", "both"):
                for t_label, t in {
                    "none": 0.0,
                    "mean(-4.5pt)": tl["mean"],
                    "episode(-10pt)": tl["episode_only"],
                }.items():
                    s = summarise(pool(rng, 120_000, w_f, w_c, fit, t))
                    grid.append(
                        {
                            "w_f": w_f,
                            "w_cons": w_c,
                            "fit": fit,
                            "tilt": t_label,
                            **{
                                k: s[k]
                                for k in (
                                    "bull",
                                    "bear",
                                    "moderate",
                                    "p_up",
                                    "p_ge_100",
                                    "median_price",
                                )
                            },
                        }
                    )
    res["sensitivity"] = grid
    df = pd.DataFrame(grid)
    tie = (df.bull - df.bear).abs() < TIE_POINTS
    res["sens_summary"] = {
        "bull_range": [float(df.bull.min()), float(df.bull.max())], "bear_range": [float(df.bear.min()), float(df.bear.max())],
        "moderate_range": [float(df.moderate.min()), float(df.moderate.max())], "p_up_range": [float(df.p_up.min()), float(df.p_up.max())],
        "p_ge_100_range": [float(df.p_ge_100.min()), float(df.p_ge_100.max())],
        "bull_gt_bear_share": float((df.bull > df.bear).mean()), "tie_share": float(tie.mean()), "n": len(df),
    }  # fmt: skip
    f = res["final"]
    res["bear_vs_bull"] = (
        "tie"
        if abs(f["bull"] - f["bear"]) < TIE_POINTS
        else ("bear" if f["bear"] > f["bull"] else "bull")
    )
    (OUT / "final_model.json").write_text(json.dumps(res, indent=2))
    np.save(OUT / "final_logret.npy", final[:100_000].astype(np.float32))
    for k in (
        "M",
        "F_capped",
        "F_uncapped",
        "F_both",
        "final",
        "final_tilt_mean",
        "final_tilt_episode",
    ):
        s = res[k]
        print(
            f"{k:18s} bull {s['bull']:.3f} mod {s['moderate']:.3f} bear {s['bear']:.3f} up {s['p_up']:.3f} >=+50% {s['p_ge_50']:.3f} >=+100% {s['p_ge_100']:.3f} <=-50% {s['p_le_m50']:.3f} mean ${s['mean_price']:.0f} med ${s['median_price']:.0f}"
        )
    print(
        "tilt:",
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in tl.items()
            if k != "state_medians"
        },
        tl["state_medians"],
    )
    print(
        "bear vs bull:",
        res["bear_vs_bull"],
        "| sensitivity:",
        {
            k: ([round(x, 3) for x in v] if isinstance(v, list) else round(v, 3))
            for k, v in res["sens_summary"].items()
        },
    )
    sys.stdout.flush()


if __name__ == "__main__":
    main()
