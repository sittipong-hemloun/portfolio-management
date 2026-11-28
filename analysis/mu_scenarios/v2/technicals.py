"""Technical state of MU at the 2026-11-13 close, from daily OHLCV (yfinance), plus peers.

Facts for the veto / timing role (AGENTS.md: technicals do not drive the view). Every
indicator is the textbook definition so it can be cross-checked on TradingView.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
T0 = "2026-11-13"


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(
        axis=1
    )
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14) -> float:
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(mdm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return float(dx.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])


def swings(df: pd.DataFrame, k: int = 5) -> tuple[list, list]:
    hi, lo = [], []
    for i in range(k, len(df) - k):
        w = df.iloc[i - k : i + k + 1]
        if df.High.iloc[i] == w.High.max():
            hi.append((str(df.index[i].date()), float(df.High.iloc[i])))
        if df.Low.iloc[i] == w.Low.min():
            lo.append((str(df.index[i].date()), float(df.Low.iloc[i])))
    return hi, lo


def main() -> None:
    raw = yf.download("MU", period="3y", auto_adjust=False, progress=False)
    raw.columns = raw.columns.get_level_values(0)
    df = raw.loc[:T0].dropna(subset=["Close"]).copy()
    c = df.Close
    out: dict = {"as_of": str(df.index[-1].date()), "close": float(c.iloc[-1])}
    for n in (20, 50, 100, 200):
        out[f"sma{n}"] = float(c.tail(n).mean())
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    out.update(
        macd=float(macd.iloc[-1]), macd_signal=float(sig.iloc[-1]), macd_hist=float((macd - sig).iloc[-1]),
        rsi14=float(rsi(c).iloc[-1]), adx14=adx(df), atr14=float(atr(df).iloc[-1]),
        atr14_pct=float(atr(df).iloc[-1] / c.iloc[-1]),
    )  # fmt: skip
    m20, s20 = c.tail(20).mean(), c.tail(20).std()
    out["bb_pctb"] = float((c.iloc[-1] - (m20 - 2 * s20)) / (4 * s20))
    r = np.log(c).diff().dropna()
    out["vol21"], out["vol63"], out["vol252"] = (
        float(r.tail(n).std() * np.sqrt(252)) for n in (21, 63, 252)
    )
    vol = df.Volume
    out["vol_ratio_20_vs_100"] = float(vol.tail(20).mean() / vol.tail(100).mean())
    obv = (np.sign(c.diff()).fillna(0) * vol).cumsum()
    out["obv_change_63d_pct_of_avg_vol"] = float(
        (obv.iloc[-1] - obv.iloc[-64]) / vol.tail(63).mean()
    )
    hi252, lo252 = float(df.High.tail(252).max()), float(df.Low.tail(252).min())
    out.update(
        high_252_intraday=hi252, low_252_intraday=lo252, close_high_252=float(c.tail(252).max()),
        drawdown_from_close_high=float(c.iloc[-1] / c.tail(252).max() - 1),
        drawdown_from_intraday_high=float(c.iloc[-1] / hi252 - 1),
        ret_21=float(c.iloc[-1] / c.iloc[-22] - 1), ret_63=float(c.iloc[-1] / c.iloc[-64] - 1),
        ret_126=float(c.iloc[-1] / c.iloc[-127] - 1), ret_252=float(c.iloc[-1] / c.iloc[-253] - 1),
    )  # fmt: skip
    # Fibonacci retracement of the 2026 leg: lowest low of the last 252 days to its high
    lo_date, hi_date = df.Low.tail(252).idxmin(), df.High.tail(252).idxmax()
    leg = hi252 - lo252
    out["fib"] = {
        "low": [str(lo_date.date()), lo252], "high": [str(hi_date.date()), hi252],
        **{f"{p:.3f}": hi252 - p * leg for p in (0.236, 0.382, 0.5, 0.618, 0.786)},
    }  # fmt: skip
    hs, ls = swings(df.tail(300))
    out["recent_swing_highs"], out["recent_swing_lows"] = hs[-6:], ls[-6:]
    out["last_10_closes"] = [[str(i.date()), round(float(v), 2)] for i, v in c.tail(10).items()]
    ev = df.loc["2026-11-03":"2026-11-13", ["Open", "High", "Low", "Close", "Volume"]].round(2)
    out["nov_bars"] = [[str(i.date()), *map(float, row)] for i, row in ev.iterrows()]

    # relative strength and co-movement vs the AI / semi complex
    peers = ["SMH", "SOXX", "QQQ", "SPY", "NVDA", "WDC", "STX", "SNDK", "000660.KS", "005930.KS"]
    px = yf.download(peers, period="1y", auto_adjust=True, progress=False)["Close"].dropna(
        how="all"
    )
    px = px.loc[:T0]
    rets = np.log(px).diff()
    mu_r = np.log(c).diff().reindex(px.index)
    rows = {}
    for p in peers:
        s = px[p].dropna()
        if len(s) < 130:
            continue
        j = rets[[p]].join(mu_r.rename("MU")).dropna().tail(63)
        rows[p] = {
            "ret_63": float(s.iloc[-1] / s.iloc[-64] - 1), "ret_126": float(s.iloc[-1] / s.iloc[-127] - 1),
            "dd_from_252_high": float(s.iloc[-1] / s.tail(252).max() - 1),
            "corr63_with_MU": float(j[p].corr(j["MU"])), "beta_MU_on_peer_63": float(np.cov(j.MU, j[p])[0, 1] / j[p].var()),
        }  # fmt: skip
    out["peers"] = rows
    out["mu_vs_smh_ratio_change_63d"] = float(
        (c.iloc[-1] / c.iloc[-64]) / (px["SMH"].iloc[-1] / px["SMH"].iloc[-64]) - 1
    )
    (OUT / "technicals.json").write_text(json.dumps(out, indent=1))
    keys = [
        "close",
        "sma20",
        "sma50",
        "sma100",
        "sma200",
        "rsi14",
        "macd",
        "macd_signal",
        "macd_hist",
        "adx14",
        "atr14",
        "atr14_pct",
        "bb_pctb",
        "vol21",
        "vol63",
        "vol252",
        "vol_ratio_20_vs_100",
        "drawdown_from_close_high",
        "drawdown_from_intraday_high",
        "ret_21",
        "ret_63",
        "ret_126",
        "ret_252",
        "high_252_intraday",
        "close_high_252",
        "low_252_intraday",
        "mu_vs_smh_ratio_change_63d",
    ]
    print({k: round(out[k], 3) for k in keys})
    print("fib", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in out["fib"].items()})
    print("swing highs", out["recent_swing_highs"])
    print("swing lows", out["recent_swing_lows"])
    print(pd.DataFrame(rows).T.round(2).to_string())


if __name__ == "__main__":
    main()
