"""A second source for the last close: Nasdaq's public quote API against yfinance. Facts.

Every level in a review (an entry zone, a stop, the SMA200) is compared with one
close from one vendor. yfinance bars have lagged a session, carried a live price
as a close, and been served from a stale cache. This module fetches the same days
from api.nasdaq.com (no key) and says, per ticker, whether the two agree:

  match                  same day, closes within `tolerance`
  mismatch               same day, closes differ by more: do not act on that price
  second_source_behind   Nasdaq has no bar for that day yet (`second_date` = its latest)
  unavailable            no answer: the close stands on one source

It checks, it never corrects: the report keeps the primary close and carries the
warning. ETFs only (`assetclass=etf`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

import pandas as pd

API_URL = "https://api.nasdaq.com/api/quote/{ticker}/historical"
DEFAULT_TOLERANCE = 0.002  # 0.2%: closes from two vendors differ by rounding, not by this
DEFAULT_PAUSE = 0.3  # seconds between requests
COLS = ["date", "close", "second_date", "second_close", "diff", "status"]
Fetch = Callable[[str, str, str], dict]


def parse_nasdaq(doc: dict) -> pd.Series:
    """Daily closes from a Nasdaq `historical` answer, oldest first. Bad rows are dropped."""
    table = ((doc or {}).get("data") or {}).get("tradesTable") or {}
    closes = {}
    for row in table.get("rows") or []:
        try:
            day = pd.to_datetime(row["date"], format="%m/%d/%Y")
            closes[day] = float(str(row["close"]).replace("$", "").replace(",", ""))
        except (KeyError, TypeError, ValueError):
            continue
    return pd.Series(closes, dtype=float).sort_index()


def compare(
    primary: Mapping[str, pd.Series],
    second: Mapping[str, pd.Series | None],
    tolerance: float = DEFAULT_TOLERANCE,
) -> pd.DataFrame:
    """One row per ticker of `primary`: its last close against the second source's."""
    rows = []
    for ticker, closes in primary.items():
        c = closes.dropna()
        row = {
            "ticker": ticker,
            "date": c.index[-1].strftime("%Y-%m-%d"),
            "close": float(c.iloc[-1]),
            "second_date": None,
            "second_close": float("nan"),
            "diff": float("nan"),
            "status": "unavailable",
        }
        other = second.get(ticker)
        if other is not None and len(other):
            row["second_date"] = other.index[-1].strftime("%Y-%m-%d")
            if c.index[-1] in other.index:
                row["second_close"] = float(other.loc[c.index[-1]])
                row["diff"] = row["close"] / row["second_close"] - 1
                row["status"] = "match" if abs(row["diff"]) <= tolerance else "mismatch"
            else:
                row["status"] = "second_source_behind"
        rows.append(row)
    return pd.DataFrame(rows, columns=["ticker", *COLS]).set_index("ticker")


def _fetch_nasdaq(ticker: str, start: str, end: str) -> dict:
    """One ticker's daily bars from `start` to `end`. Network; no key."""
    from curl_cffi import requests as http

    resp = http.get(
        API_URL.format(ticker=ticker),
        params={"assetclass": "etf", "fromdate": start, "todate": end, "limit": 20},
        headers={"Accept": "application/json"},
        impersonate="chrome",
        timeout=20,
    )
    return resp.json()


def check(
    primary: Mapping[str, pd.Series],
    tolerance: float = DEFAULT_TOLERANCE,
    fetch: Fetch | None = None,
    pause: float | None = None,
) -> pd.DataFrame:
    """`compare` after fetching the second source for every ticker of `primary`.

    A failed request leaves that ticker `unavailable`; nothing here raises for the network.
    """
    second: dict[str, pd.Series | None] = {}
    pause = DEFAULT_PAUSE if pause is None else pause
    for ticker, closes in primary.items():
        last = closes.dropna().index[-1]
        start = (last - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        end = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            if pause:
                time.sleep(pause)
            second[ticker] = parse_nasdaq((fetch or _fetch_nasdaq)(ticker, start, end))
        except Exception:
            second[ticker] = None
    return compare(primary, second, tolerance)


def summary(table: pd.DataFrame) -> dict:
    """Counts and names for a one-line report of a `compare` table."""
    status = table["status"]
    return {
        "checked": len(table),
        "matched": int((status == "match").sum()),
        "mismatch": [str(t) for t in table.index[status == "mismatch"]],
        "behind": [str(t) for t in table.index[status == "second_source_behind"]],
        "unchecked": [str(t) for t in table.index[status == "unavailable"]],
    }
