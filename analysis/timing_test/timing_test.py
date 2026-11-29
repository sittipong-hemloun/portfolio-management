"""Does waiting for a better entry lower average returns? Tests on real prices.

Owner's question (2026-11-29): how true is "waiting for timing lowers the average return"?
This script runs the tests behind analysis/timing_test/REPORT.md. Facts only; every
result is written to analysis/timing_test/out/.

T1  lump sum now vs a limit order x% below today's price (wait for a dip)
    - pure wait: the order stays open for the whole horizon; never filled -> cash
    - deadline: wait up to D months, then buy at that day's close anyway
    trigger = daily Low <= level, fill = min(Open, level) (a real limit order);
    cash earns the 3-month T-bill (FRED DTB3); starts = first trading day of each month.
T2  monthly saving of 1 unit: DCA vs buy-the-dip (hoard cash, invest when the price is
    >= x% below its all-time high) vs trend-gated (invest only above SMA200) vs
    perfect-foresight dip buying (invest every hoard at the exact lowest close between
    two all-time highs, known with hindsight; Maggiulli 2019 design).
T3  the same T1 rule on simulated paths: iid shuffles of each asset's own daily returns
    and block bootstraps (63-day blocks) - shows whether real history rewards waiting
    more than a memoryless market would.

Run: .venv/bin/python analysis/timing_test/timing_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "config"))
import fred  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

ASSETS = {
    "^GSPC": ("S&P 500 (price only)", "1954-01-04"),
    "SPY": ("S&P 500 ETF (total return)", None),
    "^IXIC": ("Nasdaq Composite (price only)", None),
    "QQQ": ("Nasdaq-100 ETF (total return)", None),
    "SMH": ("Semiconductor ETF (total return)", None),
    "SOXX": ("Semiconductor ETF (total return)", None),
    "MU": ("Micron, memory proxy for DRAM (total return)", None),
}
DIPS = [0.05, 0.10, 0.20, 0.30]
HORIZONS = {"1y": 252, "3y": 756, "5y": 1260}
DEADLINES = {"3m": 63, "6m": 126}
SEED = 20261129


# ---------- data ----------
def load_prices(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period="max", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna(subset=["Close"])
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    bad = (df["Low"] <= 0) | df["Low"].isna() | (df["Low"] > df["Close"])
    df.loc[bad, "Low"] = df.loc[bad, "Close"]
    badopen = (df["Open"] <= 0) | df["Open"].isna()
    df.loc[badopen, "Open"] = df.loc[badopen, "Close"]
    return df


def cash_index(dates: pd.DatetimeIndex) -> np.ndarray:
    """Cumulative value of 1 unit in 3-month T-bills on each trading day (DTB3, %)."""
    r = fred.fetch_fred_series("DTB3").astype(float)
    r = r.reindex(r.index.union(dates)).ffill().reindex(dates).bfill()
    daily = (1 + r.to_numpy() / 100) ** (1 / 252)
    daily[0] = 1.0
    return np.cumprod(daily)


def month_starts(dates: pd.DatetimeIndex) -> np.ndarray:
    s = pd.Series(np.arange(len(dates)), index=dates)
    return s.groupby([dates.year, dates.month]).first().to_numpy()


# ---------- T1 ----------
def t1_paths(o, lo, c, cash, starts, H, dip, deadline=None):
    """Terminal wealth of lump vs wait for each start; returns arrays."""
    n = len(c)
    lump, wait, filled, tcash = [], [], [], []
    for t in starts:
        if t + H >= n:
            break
        level = c[t] * (1 - dip)
        D = H if deadline is None else min(deadline, H)
        seg = lo[t + 1 : t + 1 + D]
        hit = np.flatnonzero(seg <= level)
        end = t + H
        L = c[end] / c[t]
        if hit.size:
            f = t + 1 + hit[0]
            px = min(o[f], level)
            W = (cash[f] / cash[t]) * c[end] / px
            filled.append(1)
            tcash.append((f - t) / 252)
        elif deadline is None:
            W = cash[end] / cash[t]
            filled.append(0)
            tcash.append(H / 252)
        else:
            f = t + D
            W = (cash[f] / cash[t]) * c[end] / c[f]
            filled.append(0)
            tcash.append(D / 252)
        lump.append(L)
        wait.append(W)
    return np.array(lump), np.array(wait), np.array(filled), np.array(tcash)


def summarize(lump, wait, filled, years):
    d = wait - lump
    ann = lambda x: np.mean(x) ** (1 / years) - 1  # noqa: E731
    unf = filled == 0
    return {
        "n_starts": int(len(lump)),
        "fill_rate": float(filled.mean()),
        "lump_mean": float(lump.mean() - 1),
        "wait_mean": float(wait.mean() - 1),
        "lump_median": float(np.median(lump) - 1),
        "wait_median": float(np.median(wait) - 1),
        "mean_diff_pp": float(d.mean() * 100),
        "median_diff_pp": float(np.median(d) * 100),
        "wait_win_share": float((d > 0).mean()),
        "ann_mean_lump": float(ann(lump)),
        "ann_mean_wait": float(ann(wait)),
        "avg_gain_when_wait_wins_pp": float(d[d > 0].mean() * 100) if (d > 0).any() else 0.0,
        "avg_loss_when_wait_loses_pp": float(d[d <= 0].mean() * 100) if (d <= 0).any() else 0.0,
        "lump_mean_when_unfilled": float(lump[unf].mean() - 1) if unf.any() else None,
        "lump_mean_when_filled": float(lump[~unf].mean() - 1) if (~unf).any() else None,
    }


def run_t1(data):
    rows = []
    for tk, (df, cash) in data.items():
        o, lo, c = (df[k].to_numpy() for k in ("Open", "Low", "Close"))
        ms = month_starts(df.index)
        dd = (df["Close"] / df["Close"].rolling(252, min_periods=126).max() - 1).to_numpy()
        sma = (df["Close"] / df["Close"].rolling(200).mean() - 1).to_numpy()
        states = {
            "all": ms,
            "dd>=25%&<SMA200": ms[(dd[ms] <= -0.25) & (sma[ms] < 0)],
            "dd>=10%": ms[dd[ms] <= -0.10],
            "at/near high (dd>-3%)": ms[dd[ms] > -0.03],
        }
        for hname, H in HORIZONS.items():
            for dip in DIPS:
                for dname, D in [("pure", None), *DEADLINES.items()]:
                    for sname, st in states.items():
                        if len(st) < 12:
                            continue
                        L, W, F, _ = t1_paths(o, lo, c, cash, st, H, dip, D)
                        if len(L) < 12:
                            continue
                        r = summarize(L, W, F, H / 252)
                        r.update(asset=tk, horizon=hname, dip=dip, wait=dname, state=sname)
                        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t1_lump_vs_wait.csv", index=False)
    return out


def run_t1_by_decade(data):
    rows = []
    for tk in ("^GSPC", "^IXIC", "SMH"):
        df, cash = data[tk]
        o, lo, c = (df[k].to_numpy() for k in ("Open", "Low", "Close"))
        ms = month_starts(df.index)
        dec = (df.index[ms].year // 10) * 10
        for d in sorted(set(dec)):
            st = ms[dec == d]
            L, W, F, _ = t1_paths(o, lo, c, cash, st, 252, 0.10, None)
            if len(L) < 12:
                continue
            r = summarize(L, W, F, 1.0)
            r.update(asset=tk, decade=int(d))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t1_by_decade.csv", index=False)
    return out


def run_t1_daily_robustness(data):
    """Same rule from EVERY trading day (overlapping) for the 1y / 10% / pure case."""
    rows = []
    for tk, (df, cash) in data.items():
        o, lo, c = (df[k].to_numpy() for k in ("Open", "Low", "Close"))
        st = np.arange(len(c))
        L, W, F, _ = t1_paths(o, lo, c, cash, st, 252, 0.10, None)
        r = summarize(L, W, F, 1.0)
        r.update(asset=tk)
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t1_daily_starts.csv", index=False)
    return out


# ---------- T1 on the watchlist ----------
def run_t1_watchlist():
    from etf_universe import ranking_universe  # type: ignore

    uni = ranking_universe()
    tickers = list(uni["ticker"]) if hasattr(uni, "columns") else list(uni)
    rows = []
    for tk in tickers:
        try:
            df = load_prices(tk)
        except Exception:
            continue
        if len(df) < 252 * 5:
            continue
        cash = cash_index(df.index)
        o, lo, c = (df[k].to_numpy() for k in ("Open", "Low", "Close"))
        ms = month_starts(df.index)
        for dname, D in [("pure", None), ("6m", 126)]:
            L, W, F, _ = t1_paths(o, lo, c, cash, ms, 252, 0.10, D)
            r = summarize(L, W, F, 1.0)
            r.update(asset=tk, wait=dname, first=str(df.index[0].date()))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t1_watchlist.csv", index=False)
    return out


# ---------- T2 ----------
def bottoms_between_highs(c: np.ndarray) -> np.ndarray:
    """Index of the lowest close between each pair of consecutive all-time highs
    (and after the last high, up to today): perfect hindsight dip days."""
    cm = np.maximum.accumulate(c)
    new_high = np.flatnonzero(np.r_[True, cm[1:] > cm[:-1]])
    bots = []
    for a, b in zip(new_high, np.r_[new_high[1:], len(c)]):
        if b - a > 1:
            seg = c[a + 1 : b]
            bots.append(a + 1 + int(np.argmin(seg)))
    return np.array(bots, dtype=int)


def run_t2(data, years_list=(10, 20)):
    rows = []
    for tk, (df, cash) in data.items():
        c = df["Close"].to_numpy()
        ath = np.maximum.accumulate(c)
        dd = c / ath - 1
        sma = df["Close"].rolling(200).mean().to_numpy()
        ms = month_starts(df.index)
        bots = bottoms_between_highs(c)
        for Y in years_list:
            M = 12 * Y
            if len(ms) <= M + 1:
                continue
            for w0 in range(0, len(ms) - M):
                mth = ms[w0 : w0 + M]
                end = ms[w0 + M] if w0 + M < len(ms) else len(c) - 1
                res = {}
                # DCA
                sh = np.sum(1.0 / c[mth])
                res["DCA"] = sh * c[end]
                # threshold dip buying and trend gate (monthly decisions)
                for name, cond in [
                    ("BTD dd>=10%", dd <= -0.10),
                    ("BTD dd>=20%", dd <= -0.20),
                    ("BTD dd>=30%", dd <= -0.30),
                    ("Trend: above SMA200", ~np.isnan(sma) & (c > sma)),
                ]:
                    shares, cs, last = 0.0, 0.0, mth[0]
                    for m in mth:
                        cs = cs * cash[m] / cash[last] + 1.0
                        last = m
                        if cond[m]:
                            shares += cs / c[m]
                            cs = 0.0
                    res[name] = shares * c[end] + cs * cash[end] / cash[last]
                # perfect foresight
                b_in = bots[(bots >= mth[0]) & (bots <= end)]
                shares, cs, last, bi = 0.0, 0.0, mth[0], 0
                for k, m in enumerate(mth):
                    nxt = mth[k + 1] if k + 1 < len(mth) else end + 1
                    cs = cs * cash[m] / cash[last] + 1.0
                    last = m
                    while bi < len(b_in) and b_in[bi] < nxt:
                        b = b_in[bi]
                        if b >= m:
                            cs = cs * cash[b] / cash[last]
                            last = b
                            shares += cs / c[b]
                            cs = 0.0
                        bi += 1
                res["Perfect dip (hindsight)"] = shares * c[end] + cs * cash[end] / cash[last]
                for k, v in res.items():
                    rows.append(
                        dict(asset=tk, years=Y, start=str(df.index[mth[0]].date()), strategy=k,
                             wealth=v, invested=M)
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t2_windows.csv", index=False)
    piv = out.pivot_table(index=["asset", "years", "start"], columns="strategy", values="wealth")
    summ = []
    for (a, y), g in piv.groupby(level=[0, 1]):
        for s in g.columns:
            if s == "DCA":
                continue
            ratio = g[s] / g["DCA"]
            summ.append(
                dict(asset=a, years=y, strategy=s, n_windows=len(g),
                     first_start=g.index.get_level_values(2)[0],
                     last_start=g.index.get_level_values(2)[-1],
                     dca_win_share=float((ratio < 1).mean()),
                     median_ratio=float(ratio.median()), mean_ratio=float(ratio.mean()),
                     worst_ratio=float(ratio.min()), best_ratio=float(ratio.max()))
            )
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "t2_summary.csv", index=False)
    return s


def run_t2_perfect_monthly(data, years_list=(10, 20)):
    """Perfect-hindsight dip buying on MONTHLY closes (Maggiulli's resolution): all-time
    highs and the bottoms between them are read from month-end closes."""
    rows = []
    for tk, (df, cash_d) in data.items():
        grp = [df.index.year, df.index.month]
        c = df["Close"].groupby(grp).last().to_numpy()
        cash = pd.Series(cash_d, index=df.index).groupby(grp).last().to_numpy()
        bots = bottoms_between_highs(c)
        for Y in years_list:
            M = 12 * Y
            res = []
            for w0 in range(0, len(c) - M):
                end = w0 + M
                dca = np.sum(1 / c[w0:end]) * c[end]
                b = set(bots[(bots >= w0) & (bots < end)].tolist())
                sh, cs, last = 0.0, 0.0, w0
                for k in range(w0, end):
                    cs = cs * cash[k] / cash[last] + 1
                    last = k
                    if k in b:
                        sh += cs / c[k]
                        cs = 0.0
                res.append((sh * c[end] + cs * cash[end] / cash[last]) / dca)
            r = np.array(res)
            rows.append(dict(asset=tk, years=Y, windows=len(r), dca_win_share=float((r < 1).mean()),
                             median_ratio=float(np.median(r)), mean_ratio=float(r.mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t2_perfect_dip_monthly.csv", index=False)
    return out


# ---------- T3 ----------
def run_t3(data, n_paths=400, years=30):
    rng = np.random.default_rng(SEED)
    rows = []
    for tk in ("^GSPC", "QQQ", "SMH", "MU"):
        df, _ = data[tk]
        c = df["Close"].to_numpy()
        lo = df["Low"].to_numpy()
        o = df["Open"].to_numpy()
        r = np.diff(np.log(c))
        lr = np.log(lo[1:] / c[:-1])  # low relative to previous close
        orr = np.log(o[1:] / c[:-1])
        n = min(len(r), 252 * years)
        ms = np.arange(0, n - 252, 21)
        cash = np.cumprod(np.full(n + 1, 1.04 ** (1 / 252)))
        for mode in ("history", "iid", "block63"):
            agg = []
            reps = 1 if mode == "history" else n_paths
            for _ in range(reps):
                if mode == "history":
                    idx = np.arange(len(r) - n, len(r))
                elif mode == "iid":
                    idx = rng.integers(0, len(r), n)
                else:
                    nb = n // 63 + 1
                    st = rng.integers(0, len(r) - 63, nb)
                    idx = (st[:, None] + np.arange(63)).ravel()[:n]
                cc = np.exp(np.r_[0, np.cumsum(r[idx])])
                ll = np.r_[cc[0], cc[:-1] * np.exp(lr[idx])]
                oo = np.r_[cc[0], cc[:-1] * np.exp(orr[idx])]
                ll = np.minimum(ll, cc)
                L, W, F, _ = t1_paths(oo, ll, cc, cash, ms, 252, 0.10, None)
                agg.append(((W - L).mean() * 100, (W > L).mean(), F.mean()))
            a = np.array(agg)
            rows.append(dict(asset=tk, mode=mode, paths=reps, years=n / 252,
                             mean_diff_pp=float(a[:, 0].mean()),
                             mean_diff_pp_p05=float(np.percentile(a[:, 0], 5)),
                             mean_diff_pp_p95=float(np.percentile(a[:, 0], 95)),
                             wait_win_share=float(a[:, 1].mean()), fill_rate=float(a[:, 2].mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t3_simulation.csv", index=False)
    return out


def run_t3_theory():
    """Closed-form check under a random walk: E[wait]/E[lump] = E[exp((r - mu) * tau)]."""
    rng = np.random.default_rng(SEED)
    rows = []
    for name, mu, sig in [("S&P-like", 0.10, 0.16), ("Nasdaq-like", 0.13, 0.24),
                          ("Semis-like", 0.17, 0.35), ("Memory-like", 0.20, 0.55)]:
        for prem in ("with premium", "no premium (mu = cash)"):
            m = mu if prem == "with premium" else 0.04
            n, H, P = 252, 252, 20000
            dt = 1 / 252
            z = rng.standard_normal((P, H))
            lr = (m - 0.5 * sig**2) * dt + sig * np.sqrt(dt) * z
            path = np.exp(np.cumsum(lr, axis=1))
            hit = path <= 0.90
            f = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
            L = path[:, -1]
            cashg = np.exp(0.04 * (np.where(f >= 0, f + 1, H)) / 252)
            W = np.where(f >= 0, cashg * L / path[np.arange(P), np.maximum(f, 0)], cashg)
            rows.append(dict(model=name, mu=m, sigma=sig, case=prem,
                             lump_mean=float(L.mean() - 1), wait_mean=float(W.mean() - 1),
                             mean_diff_pp=float((W - L).mean() * 100),
                             wait_win_share=float((W > L).mean()),
                             fill_rate=float((f >= 0).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t3_theory.csv", index=False)
    return out


def main() -> None:
    data = {}
    meta = {}
    for tk, (_, start) in ASSETS.items():
        df = load_prices(tk)
        if start:
            df = df[df.index >= start]
        data[tk] = (df, cash_index(df.index))
        meta[tk] = {"first": str(df.index[0].date()), "last": str(df.index[-1].date()), "bars": len(df)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("data", json.dumps(meta))
    t1 = run_t1(data)
    print("T1 rows", len(t1))
    run_t1_by_decade(data)
    run_t1_daily_robustness(data)
    run_t3_theory()
    run_t3(data)
    print("T3 done")
    run_t2(data)
    run_t2_perfect_monthly(data)
    print("T2 done")
    run_t1_watchlist()
    print("watchlist done")


if __name__ == "__main__":
    main()
