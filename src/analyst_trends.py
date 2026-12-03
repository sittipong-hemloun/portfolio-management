"""Analyst recommendation trends rolled up to funds: the direction of opinion on what a fund owns. Facts.

Finnhub's free `stock/recommendation` gives, per company and month, how many
analysts rate it strong buy / buy / hold / sell / strong sell, with several months
of history. A rating is scored 5 (strong buy) to 1 (strong sell); a company's score
is the mean over its analysts.

The LEVEL of that score says little: analysts rate most stocks a buy, and the
research finds the level does not predict returns. The CHANGE does (Womack 1996;
Jegadeesh, Kim, Krische & Lee 2004), so the columns to read are:

  rec_chg_3m_wt   weighted change in score over about three months (positive = upgrades)
  rec_up_share / rec_down_share   share of the covered weight upgraded / downgraded by
                  more than `MIN_MOVE`
  rec_score_wt    the weighted level, for context only
  rec_cov         weight of the fund the figures describe (decimal)

Limits: US listings Finnhub covers under the same symbol root; only the holdings in
the pack's constituents; one request per company (60 a minute on the free tier), so
a run fetches at most `max_calls` new companies, heaviest first, and the cache
(`data/.cache/finnhub_rec/`, a week) fills over several runs: read `rec_cov`.
Needs FINNHUB_API_KEY (`.env.example`).
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

from fund_holdings import root  # noqa: E402

CACHE_DIR = _ROOT / "data" / ".cache" / "finnhub_rec"
API_URL = "https://finnhub.io/api/v1/stock/recommendation"
KEY_ENV = "FINNHUB_API_KEY"
WEIGHTS = {"strongBuy": 5, "buy": 4, "hold": 3, "sell": 2, "strongSell": 1}
LOOKBACK_DAYS = 75  # the comparison snapshot is the newest one at least this old
MIN_MOVE = 0.05  # score points; smaller changes are noise from one analyst
DEFAULT_MAX_AGE_DAYS = 7
DEFAULT_MAX_CALLS = 300  # new companies fetched per run (five minutes at the free rate)
DEFAULT_PAUSE = 1.05  # seconds: the free tier allows 60 requests a minute
TREND_COLS = ["rec_cov", "rec_score_wt", "rec_chg_3m_wt", "rec_up_share", "rec_down_share", "rec_n"]
Fetch = Callable[[str, str], object]


def score(row: Mapping) -> float | None:
    """Mean rating of one monthly snapshot, 5 = strong buy ... 1 = strong sell."""
    counts = {k: float(row.get(k) or 0) for k in WEIGHTS}
    total = sum(counts.values())
    return sum(WEIGHTS[k] * n for k, n in counts.items()) / total if total > 0 else None


def symbol_trend(history: list[dict], max_days: int | None = None) -> dict | None:
    """Latest score, its change against the snapshot about three months back, analysts counted.

    The comparison snapshot is the newest at least `LOOKBACK_DAYS` older than the latest.
    With `max_days`, one older than that is no comparison and the change is None (a gap
    in the history must not stretch "three months" to five); the pack passes none.
    """
    rows = sorted(
        (r for r in history or [] if isinstance(r, dict) and r.get("period") and score(r)),
        key=lambda r: r["period"],
    )
    if not rows:
        return None
    last = rows[-1]
    newest = pd.Timestamp(last["period"])
    older = [
        r for r in rows if pd.Timestamp(r["period"]) <= newest - pd.Timedelta(days=LOOKBACK_DAYS)
    ]
    gap = newest - pd.Timestamp(older[-1]["period"]) if older else None
    if gap is not None and max_days is not None and gap > pd.Timedelta(days=max_days):
        older = []
    now = score(last)
    return {
        "period": last["period"],
        "score": now,
        "chg_3m": now - score(older[-1]) if older else None,
        "n_analysts": int(sum(float(last.get(k) or 0) for k in WEIGHTS)),
    }


def fund_trends(constituents: pd.DataFrame, trends: Mapping[str, dict | None]) -> pd.DataFrame:
    """Per fund: weighted score and change over the holdings that have one. See the module doc."""
    rows = []
    for etf, part in constituents.groupby("etf", sort=False):
        seen = [(float(h.weight), trends.get(root(h.symbol))) for h in part.itertuples()]
        scored = [(w, t) for w, t in seen if t and t.get("score") is not None]
        moved = [(w, t["chg_3m"]) for w, t in scored if t.get("chg_3m") is not None]
        cov, cov_moved = sum(w for w, _ in scored), sum(w for w, _ in moved)
        row = {"etf": etf, "rec_cov": cov, "rec_n": len(scored)}
        row["rec_score_wt"] = sum(w * t["score"] for w, t in scored) / cov if cov else float("nan")
        if cov_moved:
            row["rec_chg_3m_wt"] = sum(w * c for w, c in moved) / cov_moved
            row["rec_up_share"] = sum(w for w, c in moved if c > MIN_MOVE) / cov_moved
            row["rec_down_share"] = sum(w for w, c in moved if c < -MIN_MOVE) / cov_moved
        else:
            row.update(
                rec_chg_3m_wt=float("nan"), rec_up_share=float("nan"), rec_down_share=float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("etf")[TREND_COLS]


def _fetch_finnhub(symbol: str, key: str) -> object:
    """One company's monthly recommendation counts. Network. The key goes in a header."""
    from curl_cffi import requests as http

    resp = http.get(
        API_URL, params={"symbol": symbol}, headers={"X-Finnhub-Token": key}, timeout=20
    )
    return resp.json()


def _cached(path: Path, max_age_days: int, today: str):
    try:
        doc = json.loads(path.read_text())
        age = (date.fromisoformat(today) - date.fromisoformat(doc["fetched"])).days
        return doc if age <= max_age_days else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def pack_trends(
    constituents: pd.DataFrame | None,
    *,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
    today: str | None = None,
    max_calls: int = DEFAULT_MAX_CALLS,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    pause: float = DEFAULT_PAUSE,
) -> pd.DataFrame | None:
    """The trend table for a pack's constituents, or None without a key or holdings.

    Companies are fetched heaviest first (by their largest weight in any fund) until
    `max_calls` new requests are spent; cached answers cost nothing. A failed or
    malformed answer is skipped and not cached.
    """
    key = os.environ.get(KEY_ENV)
    if not key or constituents is None or constituents.empty:
        return None
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    weight = (
        constituents.assign(sym=constituents["symbol"].map(root)).groupby("sym")["weight"].max()
    )
    trends: dict[str, dict | None] = {}
    calls = 0
    for sym in weight.sort_values(ascending=False, kind="stable").index:
        path = cache_dir / f"{sym}.json"
        doc = _cached(path, max_age_days, today)
        if doc is None and calls < max_calls:
            calls += 1
            try:
                if pause:
                    time.sleep(pause)
                history = (fetch or _fetch_finnhub)(sym, key)
            except Exception:
                continue
            if not isinstance(history, list):
                continue  # an error body: not cached, not counted as "no coverage"
            doc = {"fetched": today, "trend": symbol_trend(history)}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc))
        if doc is not None:
            trends[sym] = doc.get("trend")
    return fund_trends(constituents, trends)
