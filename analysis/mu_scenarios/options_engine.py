"""Engine A: what MU's own option chain says about the three buckets 12 months out.

Method: for each of the two listed expiries around T0 + 1 year,
  1. read the forward the options themselves imply (put-call parity regression),
     not S0 x e^(rT): MU puts trade rich to calls (borrow cost), so the parity forward
     sits BELOW spot and using spot-carry would tilt every probability;
  2. back out Black-76 implied vol from out-of-the-money mids, fit a quadratic smile;
  3. read the risk-neutral P(S_T > K) as the negative strike-derivative of the
     undiscounted call price (Breeden-Litzenberger);
  4. risk-neutral -> real world: shift log-price so E[S_T] = S0 x e^(mu T), with
     mu = rf + BETA_ADJ x ERP for the headline (a range of mu is reported);
  5. interpolate the bucket probabilities of the two expiries to exactly one year.

Facts and a market-implied view, not a forecast. scipy is not installed: math.erf.
"""

from __future__ import annotations

import json
import math
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf
from params import BEAR_MAX_RET, BETA_ADJ, BULL_MIN_RET, ERP, OUT, RF, T0, TICKER

EXPIRIES = ("2027-09-17", "2027-12-17")
CHECK_EXPIRY = "2028-01-21"
_erf = np.vectorize(math.erf)


def norm_cdf(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def black_call(f, k, t, sig):
    """Undiscounted Black-76 call."""
    sig = np.maximum(np.asarray(sig, dtype=float), 1e-6)
    d1 = (np.log(f / k) + 0.5 * sig**2 * t) / (sig * math.sqrt(t))
    d2 = d1 - sig * math.sqrt(t)
    return f * norm_cdf(d1) - k * norm_cdf(d2)


def implied_vol(price_undisc, f, k, t, is_call):
    """Bisection on the undiscounted Black call (puts converted by parity)."""
    call = price_undisc if is_call else price_undisc + f - k
    if call <= max(f - k, 0) + 1e-9 or call >= f:
        return float("nan")
    lo, hi = 0.05, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(black_call(f, k, t, mid)) > call:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def parity_forward(exp: str, s0: float) -> tuple[float, float, int]:
    """Forward F from C - P = e^(-rT) (F - K) over liquid strikes near the money."""
    t = (date.fromisoformat(exp) - date.fromisoformat(T0)).days / 365.0
    oc = yf.Ticker(TICKER).option_chain(exp)
    j = oc.calls.set_index("strike")[["bid", "ask"]].join(
        oc.puts.set_index("strike")[["bid", "ask"]], lsuffix="_c", rsuffix="_p", how="inner"
    )
    j = j[(j.bid_c > 0) & (j.bid_p > 0) & (j.index > 0.75 * s0) & (j.index < 1.3 * s0)]
    mid_c, mid_p = (j.bid_c + j.ask_c) / 2, (j.bid_p + j.ask_p) / 2
    ok = ((j.ask_c - j.bid_c) / mid_c < 0.2) & ((j.ask_p - j.bid_p) / mid_p < 0.2)
    j, mid_c, mid_p = j[ok], mid_c[ok], mid_p[ok]
    slope, icpt = np.polyfit(j.index.to_numpy(), (mid_c - mid_p).to_numpy(), 1)
    return float(icpt / -slope), t, len(j)


def load_chain(exp: str, f: float, t: float) -> pd.DataFrame:
    oc = yf.Ticker(TICKER).option_chain(exp)
    rows = []
    disc = math.exp(RF * t)
    for is_call, df in ((True, oc.calls), (False, oc.puts)):
        for rec in df.itertuples():
            bid, ask = float(rec.bid), float(rec.ask)
            if not (bid > 0 and ask > bid):
                continue
            mid = 0.5 * (bid + ask)
            otm = (is_call and rec.strike >= f) or ((not is_call) and rec.strike < f)
            if not otm or (ask - bid) / mid > 0.30 or rec.openInterest < 10:
                continue
            iv = implied_vol(mid * disc, f, float(rec.strike), t, is_call)
            if math.isfinite(iv):
                rows.append(
                    (
                        exp,
                        float(rec.strike),
                        "C" if is_call else "P",
                        bid,
                        ask,
                        int(rec.openInterest),
                        iv,
                    )
                )
    cols = ["expiry", "strike", "side", "bid", "ask", "open_interest", "iv"]
    return pd.DataFrame(rows, columns=cols)


def fit_smile(chain: pd.DataFrame, f: float):
    k = np.log(chain.strike.to_numpy() / f)
    w = 1.0 / (0.10 + np.abs(k))  # more weight near the money
    coef = np.polyfit(k, chain.iv.to_numpy(), 2, w=w)
    return (lambda strike: np.polyval(coef, np.log(np.asarray(strike, dtype=float) / f))), coef


def prob_above(strikes, f: float, t: float, smile) -> np.ndarray:
    """Risk-neutral P(S_T > K) = -d/dK of the undiscounted call built from the smile."""
    strikes = np.asarray(strikes, dtype=float)
    h = np.maximum(strikes * 0.002, 0.5)
    c_hi = black_call(f, strikes + h, t, smile(strikes + h))
    c_lo = black_call(f, strikes - h, t, smile(strikes - h))
    return np.clip(-(c_hi - c_lo) / (2 * h), 0.0, 1.0)


GRID = np.arange(150.0, 4000.0, 5.0)


def bucket_probs(s0: float, mu: float, exp_curve: tuple[float, object, float]) -> dict:
    """Real-world bucket probabilities for one expiry: E[S_T] pinned to s0 x e^(mu T)."""
    t, smile, f = exp_curve
    shift = math.log(s0 * math.exp(mu * t) / f)
    surv = prob_above(GRID * math.exp(-shift), f, t, smile)
    surv = np.minimum.accumulate(surv)
    bear_k, bull_k = s0 * (1 + BEAR_MAX_RET), s0 * (1 + BULL_MIN_RET)
    return {
        "bear": 1.0 - float(np.interp(bear_k, GRID, surv)),
        "bull": float(np.interp(bull_k, GRID, surv)),
        "up": float(np.interp(s0, GRID, surv)),
        "surv": surv,
    }


def terminal_probs(s0: float, mu: float, curves: list[tuple[float, object, float]]) -> dict:
    """Interpolate the two expiries to T = 1 year."""
    a, b = (bucket_probs(s0, mu, c) for c in curves)
    w2 = (1.0 - curves[0][0]) / (curves[1][0] - curves[0][0])
    out = {k: (1 - w2) * a[k] + w2 * b[k] for k in ("bear", "bull", "up")}
    out["base"] = 1.0 - out["bear"] - out["bull"]
    surv = (1 - w2) * a["surv"] + w2 * b["surv"]
    out["quantiles"] = {
        q: float(np.interp(1 - q, surv[::-1], GRID[::-1])) for q in (0.05, 0.25, 0.5, 0.75, 0.95)
    }
    out["surv_grid"] = [GRID.tolist(), surv.tolist()]
    return out


def main() -> None:
    h = yf.Ticker(TICKER).history(period="10d", auto_adjust=False)["Close"].dropna()
    h.index = h.index.tz_localize(None)
    s0 = float(h.loc[:T0].iloc[-1])
    print(f"S0 {s0} on {h.loc[:T0].index[-1].date()}")

    def curve(exp: str):
        f, t, n = parity_forward(exp, s0)
        ch = load_chain(exp, f, t)
        smile, coef = fit_smile(ch, f)
        atm = float(smile(f))
        print(
            f"{exp}: T={t:.3f} parity strikes={n} F={f:.1f} (spot carry {s0 * math.exp(RF * t):.1f}) "
            f"options kept={len(ch)} ATM IV={atm:.3f} smile={np.round(coef, 3)}"
        )
        return (t, smile, f), ch, atm

    curves, chains, atms = [], [], []
    for exp in EXPIRIES:
        c, ch, atm = curve(exp)
        curves.append(c)
        chains.append(ch)
        atms.append(atm)
    pd.concat(chains).to_csv(OUT / "option_chain_used.csv", index=False)

    mu_mid = RF + BETA_ADJ * ERP
    res = {
        "s0": s0,
        "t0": T0,
        "rf": RF,
        "beta_adj": BETA_ADJ,
        "mu_mid": mu_mid,
        "atm_iv": atms,
        "cases": {},
    }
    cases = (
        ("mu_rf", RF),
        ("mu_rf+2.5", RF + 0.025),
        ("mu_mid", mu_mid),
        ("mu_20", 0.20),
        ("mu_30", 0.30),
    )
    for name, mu in cases:
        r = terminal_probs(s0, mu, curves)
        res["cases"][name] = {k: v for k, v in r.items() if k != "surv_grid"}
        res["cases"][name]["mu"] = mu
        if name == "mu_mid":
            res["surv_grid"] = r["surv_grid"]
        print(
            f"{name:10s} mu={mu:.3f} bull={r['bull']:.3f} base={r['base']:.3f} bear={r['bear']:.3f} "
            f"P(S>S0)={r['up']:.3f} q05/50/95={r['quantiles'][0.05]:.0f}/{r['quantiles'][0.5]:.0f}/{r['quantiles'][0.95]:.0f}"
        )

    # Cross-check: the farther Jan-2028 expiry on its own (T ~ 1.19 y, not interpolated).
    c3, _, atm3 = curve(CHECK_EXPIRY)
    b = bucket_probs(s0, mu_mid, c3)
    res["check_jan2028"] = {"bear": b["bear"], "bull": b["bull"], "T": c3[0], "atm_iv": atm3}
    print("check Jan-2028 (mu_mid):", {k: round(v, 3) for k, v in res["check_jan2028"].items()})
    (OUT / "options_engine.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
