"""Full fund holdings beyond yfinance's top ten. Alpha Vantage ETF_PROFILE, cached on disk.

yfinance gives a fund's ten largest holdings; for a broad fund that is a third of
it (SKYY 34%), so the business-demand roll-up describes a third of the fund. Alpha
Vantage's free ETF_PROFILE lists every holding with its weight. This module fetches
that list once per fund, keeps it in `data/.cache/holdings/<TICKER>.json` for
`max_age_days`, and counts calls against the free tier's daily limit.

`fundamentals.constituents` asks `full_holdings` and merges with `extend`: the
yfinance top list stays as it is (its symbols carry the exchange suffix, and its
weights are the ones already reported), then the heaviest names not already there
are added up to `lookthru_max_holdings` of run.yaml.

Nothing is fetched without `ALPHAVANTAGE_API_KEY` (see `.env.example`); then the
roll-up is the top ten as before. A cached list is used even without the key.
`python src/fund_holdings.py IBB SKYY ...` fills the cache for chosen funds first.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

CACHE_DIR = _ROOT / "data" / ".cache" / "holdings"
API_URL = "https://www.alphavantage.co/query"
KEY_ENV = "ALPHAVANTAGE_API_KEY"
DEFAULT_MAX_AGE_DAYS = 30
DEFAULT_DAILY_CALLS = 25  # Alpha Vantage's free tier
DEFAULT_PAUSE = 1.5  # seconds before each request: the free tier also allows one a second
_LOCK = threading.Lock()
Fetch = Callable[[str, str], dict]


def root(symbol: str) -> str:
    """A symbol without its exchange suffix or share class, for matching one source's
    spelling with another's: KAP.IL and KAP, BRK-B and BRK.B are the same holding."""
    return str(symbol).strip().upper().replace("-", ".").split(".")[0]


def parse_profile(doc: dict) -> list[dict]:
    """ETF_PROFILE holdings as [{"symbol", "name", "weight"}], heaviest first.

    Rows without a usable symbol or a positive weight (cash, "n/a", swaps) are dropped.
    Weights are decimals of the fund (0.0462 = 4.62%).
    """
    rows = []
    for h in doc.get("holdings") or []:
        symbol = str(h.get("symbol") or "").strip()
        try:
            weight = float(h.get("weight"))
        except (TypeError, ValueError):
            continue
        if not symbol or symbol.lower() == "n/a" or not weight > 0:
            continue
        rows.append({"symbol": symbol, "name": h.get("description"), "weight": weight})
    return sorted(rows, key=lambda r: -r["weight"])


def extend(
    top: list[dict], full: list[dict], max_holdings: int, max_weight: float | None = None
) -> list[dict]:
    """`top` unchanged, then the heaviest holdings of `full` not already in it, up to
    `max_holdings` rows. A holding is "already in" when its symbol root matches.

    `max_weight` is for a `full` list from another date or another spelling (an SEC
    filing): a row heavier than it is skipped, because a name that large belongs to
    the top list already (under a symbol that does not match) or has shrunk since.
    """
    out = list(top)
    seen = {root(h["symbol"]) for h in top}
    for h in full:
        if len(out) >= max_holdings:
            break
        if max_weight is not None and h["weight"] > max_weight:
            continue
        if root(h["symbol"]) not in seen:
            seen.add(root(h["symbol"]))
            out.append(h)
    return out


def _age_days(earlier: str, later: str) -> int:
    return (date.fromisoformat(later) - date.fromisoformat(earlier)).days


def read_cache(ticker: str, cache_dir: Path | str, max_age_days: int, today: str):
    """The cached entry {"fetched", "holdings"} when fresh enough, else None."""
    path = Path(cache_dir) / f"{ticker.upper()}.json"
    try:
        doc = json.loads(path.read_text())
        if _age_days(doc["fetched"], today) > max_age_days:
            return None
        return list(doc["holdings"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_cache(ticker: str, holdings: list[dict], cache_dir: Path | str, today: str) -> Path:
    path = Path(cache_dir) / f"{ticker.upper()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched": today, "holdings": holdings}, indent=1))
    return path


def _calls_used(cache_dir: Path, today: str) -> int:
    try:
        doc = json.loads((cache_dir / "_calls.json").read_text())
        return int(doc["used"]) if doc.get("date") == today else 0
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def _record_calls(cache_dir: Path, today: str, used: int) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "_calls.json").write_text(json.dumps({"date": today, "used": used}))


def _fetch_alpha_vantage(ticker: str, key: str) -> dict:
    """One ETF_PROFILE request. Network. The key travels as the API requires, in the query."""
    from curl_cffi import requests as http

    resp = http.get(
        API_URL, params={"function": "ETF_PROFILE", "symbol": ticker, "apikey": key}, timeout=30
    )
    return resp.json()


def full_holdings(
    ticker: str,
    *,
    fetch: Fetch | None = None,
    cache_dir: Path | str | None = None,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    daily_calls: int = DEFAULT_DAILY_CALLS,
    today: str | None = None,
    pause: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict] | None:
    """Every holding of `ticker`, heaviest first, or None when there is nothing to use.

    Order of work: a fresh cache entry; else, with a key and calls left today, one
    request after `pause` seconds (cached on success, an empty list cached too so the
    fund is not asked again). A "slow down" answer is retried once after a longer
    wait; a "per day" answer spends the rest of the day's budget. A failed request
    returns None and caches nothing. Never raises for a network or API problem.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    pause = DEFAULT_PAUSE if pause is None else pause
    with _LOCK:
        cached = read_cache(ticker, cache_dir, max_age_days, today)
        if cached is not None:
            return cached or None
        key = os.environ.get(KEY_ENV)
        used = _calls_used(cache_dir, today)
        if not key or used >= daily_calls:
            return None
        doc = None
        for wait in (pause, pause * 2):  # the second pass only after a "slow down" answer
            if used >= daily_calls:
                return None
            used += 1
            _record_calls(cache_dir, today, used)
            sleep(wait)
            try:
                doc = (fetch or _fetch_alpha_vantage)(ticker, key)
            except Exception:  # network or decoding: the roll-up falls back to the top ten
                return None
            message = ""
            if isinstance(doc, dict) and "holdings" not in doc:
                message = str(doc.get("Information") or doc.get("Note") or "")
            if "per day" in message:
                _record_calls(cache_dir, today, daily_calls)  # the daily limit: stop for today
                return None
            if not message:
                break
        if not isinstance(doc, dict) or "holdings" not in doc:
            return None
        holdings = parse_profile(doc)
        write_cache(ticker, holdings, cache_dir, today)
        return holdings or None


if __name__ == "__main__":
    import argparse

    import etf_universe  # noqa: F401  (loads .env)

    p = argparse.ArgumentParser(description="Fill the full-holdings cache for chosen funds.")
    p.add_argument("tickers", nargs="+", help="funds to cache, most important first")
    args = p.parse_args()
    for t in args.tickers:
        rows = full_holdings(t.upper())
        if rows is None:
            print(f"{t.upper():6} no list (no key, the day's calls are spent, or no holdings)")
            continue
        weights = [h["weight"] for h in rows]
        print(
            f"{t.upper():6} {len(rows):4d} holdings  top10 {sum(weights[:10]):.0%}  "
            f"top25 {sum(weights[:25]):.0%}  top40 {sum(weights[:40]):.0%}"
        )
    print(f"calls used today: {_calls_used(CACHE_DIR, date.today().isoformat())}")
