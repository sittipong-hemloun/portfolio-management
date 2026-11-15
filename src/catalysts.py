"""Dated catalysts: which of a fund's holdings report earnings in the next days. Facts.

A fund's price moves on its holdings' results. Finnhub's free earnings calendar
returns every company reporting in a date window in one request; joined to the
pack's constituents it says, per fund, how much of its weight reports within 7, 14
and 30 days and which names come first. It answers "is there a dated catalyst?"
with dates instead of "strong secular demand".

Limits: only holdings the pack saw (`weight_seen`, the top of the fund) and only
symbols Finnhub lists under the same root (US listings; a foreign line is missed).
Dates are the calendar's and can move; a confirmed date beats an estimated one and
the file does not say which is which. No history: a point-in-time pack has none.
Needs FINNHUB_API_KEY (see `.env.example`); without it there is no table.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

from fund_holdings import root  # noqa: E402

API_URL = "https://finnhub.io/api/v1/calendar/earnings"
KEY_ENV = "FINNHUB_API_KEY"
WINDOWS = (7, 14, 30)  # days; the longest is one request (the API caps a longer one)
CALENDAR_COLS = ["symbol", "date", "hour", "eps_estimate"]
Fetch = Callable[[str, str, str], dict]


def parse_calendar(doc: dict) -> pd.DataFrame:
    """Finnhub's earningsCalendar as rows (symbol, date, hour, eps_estimate), by date."""
    rows = [
        {
            "symbol": str(x["symbol"]).strip().upper(),
            "date": str(x["date"]),
            "hour": str(x.get("hour") or ""),
            "eps_estimate": x.get("epsEstimate"),
        }
        for x in doc.get("earningsCalendar") or []
        if x.get("symbol") and x.get("date")
    ]
    out = pd.DataFrame(rows, columns=CALENDAR_COLS)
    return out.sort_values("date", kind="stable").reset_index(drop=True)


def fund_catalysts(
    constituents: pd.DataFrame, calendar: pd.DataFrame, today: str, top: int = 5
) -> pd.DataFrame:
    """Per fund: the weight reporting within each window, and the first `top` names.

    earn_weight_<n>d  share of the fund (decimal) whose holdings report from today
                      through today + n days
    n_reporting_30d   holdings reporting within the longest window
    weight_seen       weight of the holdings the pack listed: the most that could report
    next_earnings     "SYM MM-DD hour (weight)" by date, then "+k more"
    """
    start = date.fromisoformat(today)
    when: dict[str, tuple[date, str]] = {}
    for r in calendar.itertuples():  # by date: a symbol listed twice keeps its earliest date ahead
        day = date.fromisoformat(r.date)
        if day >= start and r.symbol not in when:
            when[r.symbol] = (day, r.hour)
    rows = []
    for etf, part in constituents.groupby("etf", sort=False):
        due = []
        for h in part.itertuples():
            hit = when.get(root(h.symbol))
            if hit is not None and (hit[0] - start).days <= max(WINDOWS):
                due.append((hit[0], -float(h.weight), root(h.symbol), hit[1]))
        due.sort()
        row = {"etf": etf, "weight_seen": float(part["weight"].sum())}
        for n in WINDOWS:
            row[f"earn_weight_{n}d"] = sum(-w for d, w, _, _ in due if (d - start).days <= n)
        row["n_reporting_30d"] = len(due)
        names = [
            f"{sym} {d:%m-%d}{' ' + hour if hour else ''} ({-w:.1%})" for d, w, sym, hour in due
        ]
        if len(names) > top:
            names = [*names[:top], f"+{len(names) - top} more"]
        row["next_earnings"] = "; ".join(names)
        rows.append(row)
    return pd.DataFrame(rows).set_index("etf")


def _fetch_finnhub(start: str, end: str, key: str) -> dict:
    """Every company reporting from `start` to `end`. Network. The key goes in a header."""
    from curl_cffi import requests as http

    resp = http.get(
        API_URL, params={"from": start, "to": end}, headers={"X-Finnhub-Token": key}, timeout=40
    )
    return resp.json()


def pack_catalysts(
    constituents: pd.DataFrame | None, today: str | None = None, fetch: Fetch | None = None
) -> pd.DataFrame | None:
    """The catalysts table for a pack's constituents, or None without a key, without
    holdings, or when the request fails (the pack is written without the file)."""
    key = os.environ.get(KEY_ENV)
    if not key or constituents is None or constituents.empty:
        return None
    today = today or date.today().isoformat()
    end = (date.fromisoformat(today) + timedelta(days=max(WINDOWS))).isoformat()
    try:
        doc = (fetch or _fetch_finnhub)(today, end, key)
    except Exception:
        return None
    # an error body ({"error": ...}) must not become a table that says nothing reports
    if not isinstance(doc, dict) or not isinstance(doc.get("earningsCalendar"), list):
        return None
    return fund_catalysts(constituents, parse_calendar(doc), today)
