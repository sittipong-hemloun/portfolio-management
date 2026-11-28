"""Engine B: what followed in the past when a chip stock looked like MU looks now.

State today (T0 close): drawdown from the 252-day high about -36%, trailing 252-day
return about +218%. Scan a cohort of long-history semiconductor / hardware stocks for
days in that state, count each contiguous episode ONCE (weight 1, forward 252-day
return averaged over its days) and read the share that ended in each bucket.

Honest limits, printed with the result:
  - today's tickers only (companies that died are missing): survivors flatter results;
  - episodes cluster in a few years (2000, 2009, 2020-21, 2023): the number of
    independent years matters more than the number of episodes;
  - a state with a handful of episodes is an anecdote, not a distribution.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yfinance as yf
from params import BEAR_MAX_RET, BULL_MIN_RET, HORIZON_DAYS, OUT, T0

COHORT = [
    "MU", "WDC", "STX", "NVDA", "AMD", "AMAT", "LRCX", "KLAC", "TXN", "INTC", "QCOM", "ADI",
    "MCHP", "MRVL", "AVGO", "TSM", "ASML", "ON", "SWKS", "NXPI", "MPWR", "TER", "AMKR",
    "LSCC", "SMCI", "CSCO", "QRVO", "000660.KS", "005930.KS", "2408.TW",
]  # fmt: skip
STATES = {
    "strict": dict(dd_lo=-0.50, dd_hi=-0.25, ret_min=1.00),  # MU-like
    "relaxed": dict(dd_lo=-0.55, dd_hi=-0.20, ret_min=0.60),
}
MERGE_GAP = 21  # bars: two qualifying days closer than this belong to one episode


def features(px: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame({"close": px})
    f["dd252"] = px / px.rolling(252).max() - 1
    f["ret252"] = px / px.shift(252) - 1
    f["fwd"] = px.shift(-HORIZON_DAYS) / px - 1
    return f


def episodes(f: pd.DataFrame, dd_lo: float, dd_hi: float, ret_min: float) -> list[dict]:
    hit = f[(f.dd252 >= dd_lo) & (f.dd252 <= dd_hi) & (f.ret252 >= ret_min)]
    out, cur = [], None
    pos = {d: i for i, d in enumerate(f.index)}
    for d in hit.index:
        if cur is not None and pos[d] - pos[cur["days"][-1]] <= MERGE_GAP:
            cur["days"].append(d)
        else:
            cur = {"days": [d]}
            out.append(cur)
    res = []
    for e in out:
        fw = f.loc[e["days"], "fwd"].dropna()
        if fw.empty:  # forward window not complete yet (episode too recent)
            continue
        res.append(
            {
                "start": e["days"][0],
                "n_days": len(e["days"]),
                "fwd_mean": float(fw.mean()),
                "fwd_first": float(f.loc[e["days"][0], "fwd"])
                if not np.isnan(f.loc[e["days"][0], "fwd"])
                else float("nan"),
            }
        )
    return res


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, x))


def summarise(rows: pd.DataFrame) -> dict:
    x = rows.fwd_mean.to_numpy()
    w = np.ones(len(x))
    n = len(x)
    return {
        "n_episodes": n,
        "n_tickers": int(rows.ticker.nunique()),
        "n_start_years": int(rows.start.dt.year.nunique()),
        "bear": float((x <= BEAR_MAX_RET).mean()),
        "bull": float((x >= BULL_MIN_RET).mean()),
        "base": float(((x > BEAR_MAX_RET) & (x < BULL_MIN_RET)).mean()),
        "up": float((x > 0).mean()),
        "q25": wquantile(x, w, 0.25),
        "median": wquantile(x, w, 0.5),
        "q75": wquantile(x, w, 0.75),
    }


def robustness(rows: list[dict]) -> dict:
    """Four weightings of the same episodes: per episode, per start-year, without 2000, since 2010."""
    df = pd.DataFrame(rows)
    df["yr"] = df.start.dt.year

    def shares(d: pd.DataFrame) -> dict:
        x = d.fwd_mean.to_numpy()
        bear, bull = float((x <= BEAR_MAX_RET).mean()), float((x >= BULL_MIN_RET).mean())
        return {
            "bear": bear,
            "bull": bull,
            "base": 1 - bear - bull,
            "n": len(x),
            "median": float(np.median(x)),
        }

    per_year = pd.DataFrame([shares(d) for _, d in df.groupby("yr")])
    year_w = {
        "bear": float(per_year.bear.mean()),
        "bull": float(per_year.bull.mean()),
        "years": len(per_year),
    }
    year_w["base"] = 1 - year_w["bear"] - year_w["bull"]
    return {
        "episode_weighted": shares(df),
        "year_weighted": year_w,
        "ex_2000": shares(df[df.yr != 2000]),
        "since_2010": shares(df[df.yr >= 2010]),
    }


def main() -> None:
    raw = yf.download(COHORT, period="max", auto_adjust=True, progress=False, group_by="ticker")
    res: dict = {"states": {}}
    all_rows = {k: [] for k in STATES}
    base_days, mu_state = [], None
    for tk in COHORT:
        try:
            px = raw[tk]["Close"].dropna()
        except KeyError:
            continue
        px = px[px.index <= T0]
        if len(px) < 600:
            continue
        f = features(px)
        base_days.append(f.fwd.dropna())
        if tk == "MU":
            mu_state = {"dd252": float(f.dd252.iloc[-1]), "ret252": float(f.ret252.iloc[-1])}
        for name, st in STATES.items():
            for e in episodes(f, **st):
                all_rows[name].append({"ticker": tk, **e})

    res["mu_state_t0"] = mu_state
    print("MU state at T0:", mu_state)
    allfwd = pd.concat(base_days)
    res["unconditional_cohort_days"] = {
        "n_days": int(len(allfwd)),
        "bear": float((allfwd <= BEAR_MAX_RET).mean()),
        "bull": float((allfwd >= BULL_MIN_RET).mean()),
        "up": float((allfwd > 0).mean()),
        "median": float(allfwd.median()),
    }
    print(
        "unconditional cohort:",
        {k: round(v, 3) for k, v in res["unconditional_cohort_days"].items()},
    )
    for name, rows in all_rows.items():
        df = pd.DataFrame(rows).sort_values("start")
        s = summarise(df)
        res["states"][name] = s
        df.assign(start=df.start.dt.date.astype(str)).to_csv(
            OUT / f"analog_episodes_{name}.csv", index=False
        )
        print(
            f"\n[{name}] {STATES[name]}\n",
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()},
        )
        print(df.assign(start=df.start.dt.date).round(3).to_string(index=False))
        if name == "strict":
            mu = df[df.ticker == "MU"]
            res["mu_own_strict"] = mu.assign(start=mu.start.dt.date.astype(str)).to_dict("records")
    (OUT / "analog_engine.json").write_text(json.dumps(res, indent=2, default=str))
    rob = {name: robustness(rows) for name, rows in all_rows.items()}
    (OUT / "analog_robustness.json").write_text(json.dumps(rob, indent=2))
    for name, r in rob.items():
        print(name, {k: {a: round(b, 3) for a, b in v.items()} for k, v in r.items()})


if __name__ == "__main__":
    main()
