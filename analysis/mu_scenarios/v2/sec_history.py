"""MU fundamentals history from SEC XBRL companyfacts: quarterly revenue, gross profit, EPS.

Fills the gap `yfinance` leaves (only ~5 quarters): P/E and gross margin through three
memory cycles (2010, 2017-18, 2021-23) and today, each figure dated by the day it was
FILED, so a price / EPS pairing never uses a number the market could not yet see.

Fourth quarters are derived (fiscal year minus the three quarters inside it); an EPS
quarter derived that way is approximate (share counts differ across periods).
Raw SEC json is cached in data/.cache (git-ignored).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "config"), str(ROOT / "src")]
import etf_universe  # noqa: E402,F401  (loads .env)

CIK = "0000723125"
CACHE = ROOT / "data" / ".cache" / "mu_companyfacts.json"
OUT = Path(__file__).resolve().parent / "data"
CONCEPTS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ],
    "gross_profit": ["GrossProfit"],
    "net_income": ["NetIncomeLoss"],
    "eps": ["EarningsPerShareDiluted"],
    "op_income": ["OperatingIncomeLoss"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
    "shares": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
}
INSTANT = {"equity": ["StockholdersEquity"], "inventory": ["InventoryNet"]}


def fetch() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    contact = os.environ["SEC_EDGAR_CONTACT"]
    from curl_cffi import requests as http

    resp = http.get(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{CIK}.json",
        headers={"User-Agent": f"portfolio-research {contact}"},
        timeout=90,
    )
    if resp.status_code != 200:
        raise ConnectionError(f"SEC answered {resp.status_code}")
    raw = resp.content
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(raw)
    return json.loads(raw)


def facts_for(doc: dict, names: list[str], unit: str) -> pd.DataFrame:
    rows = []
    for n in names:
        for f in doc["facts"].get("us-gaap", {}).get(n, {}).get("units", {}).get(unit, []):
            if "start" not in f:
                continue
            rows.append(
                {
                    "concept": n,
                    **{k: f.get(k) for k in ("start", "end", "val", "filed", "form", "fy", "fp")},
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["start"], df["end"], df["filed"] = (pd.to_datetime(df[c]) for c in ("start", "end", "filed"))
    df["days"] = (df.end - df.start).dt.days
    return df


def quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """One value per fiscal quarter (end date), Q4 = year - 9 months where needed."""
    if df.empty:
        return df
    df = df.sort_values("filed").drop_duplicates(["start", "end"], keep="first")
    q = df[(df.days >= 80) & (df.days <= 100)].set_index("end")[["val", "filed"]]
    y = df[(df.days >= 350) & (df.days <= 380)]
    nine = df[(df.days >= 260) & (df.days <= 290)].set_index("start")
    out = {d: (r.val, r.filed) for d, r in q.iterrows()}
    for _, r in y.iterrows():
        if r.end in out:
            continue
        n = nine[nine.index == r.start]
        if n.empty:
            continue
        out[r.end] = (r.val - n.val.iloc[0], r.filed)
    s = pd.DataFrame(out, index=["val", "filed"]).T.sort_index()
    s["val"] = s["val"].astype(float)
    return s


def build() -> pd.DataFrame:
    doc = fetch()
    cols = {}
    for key, names in CONCEPTS.items():
        unit = "USD/shares" if key == "eps" else "shares" if key == "shares" else "USD"
        qs = []
        for n in names:
            q = quarterly(facts_for(doc, [n], unit))
            if not q.empty:
                qs.append(q)
        if not qs:
            continue
        q = pd.concat(qs)
        q = q[~q.index.duplicated(keep="first")].sort_index()
        cols[key] = q["val"]
        cols[key + "_filed"] = q["filed"]
    for key, names in INSTANT.items():
        rows = []
        for n in names:
            for f in doc["facts"].get("us-gaap", {}).get(n, {}).get("units", {}).get("USD", []):
                rows.append((pd.to_datetime(f["end"]), f["val"], pd.to_datetime(f["filed"])))
        if rows:
            d = (
                pd.DataFrame(rows, columns=["end", "val", "filed"])
                .sort_values("filed")
                .drop_duplicates("end", keep="first")
            )
            cols[key] = d.set_index("end")["val"].sort_index()
    df = pd.DataFrame(cols)
    df["gm"] = df.gross_profit / df.revenue
    df["eps_ttm"] = df.eps.rolling(4).sum()
    df["inv_days"] = df.inventory / df.cogs * 91
    df["rev_yoy"] = df.revenue / df.revenue.shift(4) - 1
    return df


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df = build()
    df.to_csv(OUT / "mu_quarterly_sec.csv")
    pd.set_option("display.width", 200)
    print(df[["revenue", "gm", "eps", "eps_ttm", "rev_yoy"]].tail(24).round(3).to_string())
    print(len(df), df.index.min(), df.index.max())
