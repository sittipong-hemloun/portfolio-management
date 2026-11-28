"""Point-in-time MU quarterly table: EPS, margin, price at the filing date, realized next-4-quarter EPS.

Used only to estimate how MU's price has responded to a change in its earnings
(an elasticity) and how often the next four quarters of EPS were below the last
four after margins were at or near a cycle high. Hindsight EPS by construction
(no consensus history exists in free tools); the relation is what is wanted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

PATH = "data/mu_quarterly_sec.csv"


def load() -> pd.DataFrame:
    df = pd.read_csv(PATH, index_col=0, parse_dates=True)
    df = df[~df.index.duplicated()]
    df = df[df.revenue.notna()].copy()
    filed_cols = [c for c in df.columns if c.endswith("_filed")]
    df["filed"] = (
        df[filed_cols].apply(pd.to_datetime).min(axis=1)
    )  # earliest date any figure was public
    df["eps_f"] = df.eps.where(df.eps.notna(), df.net_income / df.shares)
    df["eps_ttm2"] = df.eps_f.rolling(4).sum()
    df["eps_next4"] = df.eps_f[::-1].rolling(4).sum()[::-1].shift(-1)
    h = yf.Ticker("MU").history(period="max", auto_adjust=False)["Close"].dropna()
    h.index = h.index.tz_localize(None)
    df["px"] = [float(h.loc[d:].iloc[0]) if (h.index >= d).any() else np.nan for d in df.filed]
    df["px_n4"] = df.px.shift(-4)
    df["y"] = np.log(df.px_n4 / df.px)
    df["R"] = df.eps_next4 / df.eps_ttm2
    df["gm_max8"] = df.gm.rolling(8, min_periods=4).max()
    df["peakish"] = (df.gm >= 0.45) | ((df.gm >= df.gm_max8 - 0.05) & (df.gm >= 0.30))
    return df[df.index >= "2009-06-01"]


if __name__ == "__main__":
    d = load()
    d.to_csv("data/mu_regression_table.csv")
    pd.set_option("display.width", 220)
    print(
        d[["filed", "gm", "eps_ttm2", "eps_next4", "R", "px", "y", "peakish"]].round(2).to_string()
    )
