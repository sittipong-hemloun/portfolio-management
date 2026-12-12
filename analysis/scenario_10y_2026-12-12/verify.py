"""Independent numpy re-implementation of engine.js, to check the page's numbers.

Same model (demeaned joint monthly log returns, circular 24-month blocks, scenario drift
ln(1 + CAGR) / 12, contributions at the start of each month), separate code and RNG.
Prints per-scenario figures at the page's defaults; compare with engine.js (node):
medians and probabilities should agree within Monte Carlo error.

Run: .venv/bin/python analysis/scenario_10y_2026-12-12/verify.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
N, BLOCK, HMAX = 20_000, 24, 120


def paths(n: int, rng: np.random.Generator) -> np.ndarray:
    nblk = -(-HMAX // BLOCK)
    starts = rng.integers(0, n, size=(N, nblk))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % n
    return idx.reshape(N, -1)[:, :HMAX]


def simulate(
    data: dict, idx: np.ndarray, h: int, cagr: float, vol: float, g: dict
) -> dict[str, np.ndarray]:
    mem = np.asarray(data["mem"])
    qqq = np.asarray(data["qqq"])
    fx = np.asarray(data["fx"])
    mem, qqq, fx = mem - mem.mean(), qqq - qqq.mean(), fx - fx.mean()
    j = idx[:, :h]
    rf = fx[j] + g["fxDrift"] / 12
    rm = vol * mem[j] + np.log1p(cagr) / 12 - g["drag"] / 12
    rq = qqq[j] + np.log1p(g["qqqCagr"]) / 12
    vm = np.full(N, g["start"], float)
    vq = np.zeros(N)
    y = np.full(N, g["start"], float)
    plan = np.empty((N, h))
    yard = np.empty((N, h))
    for t in range(h):
        vm = (vm + g["monthly"] * g["mix"]) * np.exp(rm[:, t] + rf[:, t])
        vq = (vq + g["monthly"] * (1 - g["mix"])) * np.exp(rq[:, t] + rf[:, t])
        y = (y + g["monthly"]) * np.exp(rq[:, t] + rf[:, t])
        plan[:, t], yard[:, t] = vm + vq, y
    behind = plan < yard
    trail = np.zeros(N, int)
    cur = np.zeros(N, int)
    for t in range(h):
        cur = np.where(behind[:, t], cur + 1, 0)
        trail = np.maximum(trail, cur)
    cum = np.cumsum(rm, axis=1)
    dd = (np.exp(cum - np.maximum.accumulate(np.maximum(cum, 0), axis=1)) - 1).min(axis=1)
    return {"T": plan[:, -1], "Y": yard[:, -1], "trail": trail, "dd": np.minimum(dd, 0)}


def main() -> None:
    data = json.loads((HERE / "data.json").read_text())
    ref = data["ref"]
    g = {
        "qqqCagr": ref["qqq_cagr_1985"],
        "drag": 0.007,
        "fxDrift": 0.0,
        "mix": 1.0,
        "start": 80042.0,
        "monthly": 7500.0,
        "goal": 1_890_000.0,
    }
    scen = [
        ("s1", ref["mem_roll10"]["p90"], 0.7, ref["qqq_cagr_last10"]),
        ("s2", ref["mem_roll10"]["p50"], 1.0, ref["qqq_roll10"]["p50"]),
        ("s3", ref["mem_roll10"]["p10"], 1.0, ref["qqq_roll10"]["p50"]),
        ("s4", ref["mu_roll10_9302_p50"], 1.0, ref["qqq_roll10_9302_p50"]),
    ]
    idx = paths(len(data["mem"]), np.random.default_rng(7))
    for h in (84, 120):
        print(f"--- H={h}")
        for name, cagr, vol, qcagr in scen:
            r = simulate(data, idx, h, cagr, vol, {**g, "qqqCagr": qcagr})
            print(
                f"{name} p50 {np.median(r['T']):>12,.0f} p10 {np.quantile(r['T'], 0.1):>12,.0f}"
                f" beat {np.mean(r['T'] > r['Y']):.3f} goal {np.mean(r['T'] >= g['goal']):.3f}"
                f" trail60 {np.mean(r['trail'] > 60):.3f} dd50 {np.median(r['dd']):.3f}"
                f" | QQQ p50 {np.median(r['Y']):>12,.0f}"
            )


if __name__ == "__main__":
    main()
