"""Financial Modeling Prep (FMP) REST client — the only one in this repo. Network, cached.

The owner pays for FMP Starter (since 2026-12-03): US listings only, about 300 calls a
minute. What works and what returns HTTP 402 on that plan: `docs/DATA_SOURCES.md`
("FMP — Starter plan"); endpoint reference: `docs/FMP_API_DOCUMENT.md` (grep it).

    import fmp
    fmp.ratios_ttm("NVDA")          # {"fmp_trail_pe": ..., "fmp_ps": ..., ...}
    fmp.grades_historical("NVDA")   # monthly analyst counts since 2019, Finnhub's shape
    fmp.income_statement("NVDA")    # quarterly rows with filingDate (not in the pack)

Rules every call follows:
  - `https://financialmodelingprep.com/stable/<endpoint>`, the key from FMP_API_KEY in an
    `apikey` header, never in the URL. Without a key nothing is asked and None returned.
  - Answers are kept in `data/.cache/fmp/<endpoint>/<SYMBOL>.json` for `TTL_HOURS`.
    An HTTP 402 (not on this plan) is kept for `PLAN_GATED_DAYS` and not asked again.
    An error body, a network error or a 429 is not kept.
  - Only US listings are asked for (`fmp_symbol`): a foreign listing is skipped without
    a call, never looked up by its root (AIR.PA is Airbus; AIR on a US exchange is AAR).
  - Calls are paced `DEFAULT_PAUSE` apart; a 429 waits `RETRY_WAIT` and is asked once
    more. A 401 (bad or expired key) stops every further call in this process.

`pack_ratings` (below) is the pack's use of `grades-historical`; the TTM fill of
yfinance blanks lives in `fundamentals.add_fmp_ttm`.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "config"))

from etf_universe import RUN_CONFIG  # noqa: E402  (also loads .env)
from fundamentals import _num  # noqa: E402

BASE_URL = "https://financialmodelingprep.com/stable/"
KEY_ENV = "FMP_API_KEY"
CACHE_DIR = _ROOT / "data" / ".cache" / "fmp"
_TTM_HOURS = float(RUN_CONFIG.get("holding_info_ttl_hours", 20))  # as Yahoo's holding answers
TTL_HOURS = {
    "ratios-ttm": _TTM_HOURS,
    "key-metrics-ttm": _TTM_HOURS,
    "grades-historical": 7 * 24.0,  # one new row a month
    "income-statement": 30 * 24.0,
}
DEFAULT_TTL_HOURS = 24.0
PLAN_GATED_DAYS = 30
DEFAULT_PAUSE = 0.25  # seconds between calls: 240 a minute against Starter's ~300
RETRY_WAIT = 60.0  # seconds after a 429 before the one retry
MAX_NETWORK_ERRORS = 5  # in a row: FMP is down, stop asking rather than wait out every call
TIMEOUT = 25

# (endpoint, params with the symbol, key) -> (HTTP status, parsed body or text)
Fetch = Callable[[str, dict, str], tuple[int, object]]

_now = time.time  # wall clock for cache ages; tests replace it
_clock = time.monotonic  # pacing
_sleep = time.sleep
_STATE: dict[str, float | bool] = {"disabled": False, "last_call": float("-inf"), "errors": 0}

_SHARE_CLASSES = {"A", "B", "C"}
_US_TICKER = re.compile(r"[A-Z][A-Z0-9]*(-[A-Z])?")
_MONTH = re.compile(r"\d{4}-\d{2}-\d{2}")


def fmp_symbol(symbol: object) -> str | None:
    """The symbol FMP knows a US listing by, or None for anything else.

    BRK.B and BRK-B are sent as BRK-B. An exchange suffix (0700.HK, ASML.AS, KAP.L,
    7203.T), a numeric code or a space means a listing outside the US: Starter
    answers those with 402, and the root alone may be another company. So does any
    other spelling (6273:XTKS, BRK/B).
    """
    if not isinstance(symbol, str):
        return None
    s = symbol.strip().upper()
    if "." in s:
        base, suffix = s.rsplit(".", 1)
        if suffix not in _SHARE_CLASSES or not base.isalpha():
            return None
        s = f"{base}-{suffix}"
    return s if _US_TICKER.fullmatch(s) else None


def _stop(reason: str) -> None:
    """No more calls in this process; answers already on disk are still served."""
    if not _STATE["disabled"]:
        print(f"warning: FMP calls stopped for this run: {reason}", file=sys.stderr)
    _STATE["disabled"] = True


def _cache_path(cache_dir: Path, endpoint: str, symbol: str, params: dict | None) -> Path:
    name = symbol
    if params:
        name += "__" + "_".join(f"{k}={params[k]}" for k in sorted(params))
    safe = re.sub(r"[^A-Za-z0-9._=-]", "_", name)
    return cache_dir / re.sub(r"[^A-Za-z0-9._-]", "_", endpoint) / f"{safe}.json"


def _read(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text())
        float(doc["saved"])
        int(doc["status"])
        return doc
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write(path: Path, status: int, data: object) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"saved": _now(), "status": status, "data": data}))
    except (OSError, TypeError, ValueError):
        pass  # a cache that cannot be written costs a call next time, nothing else


def _fetch_http(endpoint: str, params: dict, key: str) -> tuple[int, object]:
    """One GET. Network. The key goes in a header so it stays out of URLs and logs."""
    from curl_cffi import requests as http

    resp = http.get(BASE_URL + endpoint, params=params, headers={"apikey": key}, timeout=TIMEOUT)
    try:
        body = resp.json()
    except ValueError:
        body = resp.text
    return resp.status_code, body


def _pace() -> None:
    wait = DEFAULT_PAUSE - (_clock() - float(_STATE["last_call"]))
    if wait > 0:
        _sleep(wait)
    _STATE["last_call"] = _clock()


def _call(endpoint: str, query: dict, key: str, fetch: Fetch | None) -> tuple[int, object]:
    """Ask once; after a 429 wait and ask once more. (0, None) on a network error."""
    status, body = 0, None
    for attempt in range(2):
        _pace()
        try:
            status, body = (fetch or _fetch_http)(endpoint, query, key)
        except Exception:  # noqa: BLE001 - a network error: not cached, asked next run
            return 0, None
        if status != 429:
            return status, body
        if attempt == 0:
            _sleep(RETRY_WAIT)
    return status, body


def get(
    endpoint: str,
    symbol: str,
    *,
    params: dict | None = None,
    max_age_hours: float | None = None,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
) -> list | None:
    """FMP's JSON list for one US symbol, from the cache when fresh. None when there is
    no key, the symbol is not a US listing, the plan does not cover it (402), or the
    call failed. An empty list is an answer (FMP knows nothing for that symbol)."""
    key = os.environ.get(KEY_ENV)
    sym = fmp_symbol(symbol)
    if not key or sym is None:
        return None
    path = _cache_path(Path(cache_dir or CACHE_DIR), endpoint, sym, params)
    ttl = max_age_hours if max_age_hours is not None else TTL_HOURS.get(endpoint, DEFAULT_TTL_HOURS)
    doc = _read(path)
    if doc is not None:
        age_h = (_now() - float(doc["saved"])) / 3600
        if doc["status"] == 402 and age_h <= PLAN_GATED_DAYS * 24:
            return None
        if doc["status"] == 200 and age_h <= ttl and isinstance(doc.get("data"), list):
            return doc["data"]
    if _STATE["disabled"]:
        return None

    status, body = _call(endpoint, {"symbol": sym, **(params or {})}, key, fetch)
    _STATE["errors"] = int(_STATE["errors"]) + 1 if status == 0 else 0
    if status == 402:
        _write(path, 402, None)
    elif status == 401:
        _stop(f"the key was refused (HTTP 401): check {KEY_ENV} in .env")
    elif status == 429:
        _stop("still rate-limited (HTTP 429) after a wait: the plan's cap, or another client")
    elif status == 0 and int(_STATE["errors"]) >= MAX_NETWORK_ERRORS:
        _stop(f"{MAX_NETWORK_ERRORS} network errors in a row")
    elif status == 200 and isinstance(body, list):
        _write(path, 200, body)
        return body
    return None


def _first(rows: list | None) -> dict | None:
    return rows[0] if rows and isinstance(rows[0], dict) else None


# ratios-ttm field -> constituents.csv column, beside yfinance's own (fundamentals._FIELDS)
RATIOS_TTM_FIELDS = {
    "priceToEarningsRatioTTM": "fmp_trail_pe",
    "priceToSalesRatioTTM": "fmp_ps",
    "priceToBookRatioTTM": "fmp_pb",
    "enterpriseValueMultipleTTM": "fmp_ev_ebitda",
    "netProfitMarginTTM": "fmp_net_margin",
    "grossProfitMarginTTM": "fmp_gross_margin",
}
KEY_METRICS_TTM_FIELDS = {"returnOnEquityTTM": "fmp_roe"}


def _fields(row: dict | None, fields: dict[str, str]) -> dict[str, float | None] | None:
    return None if row is None else {col: _num(row.get(k)) for k, col in fields.items()}


def ratios_ttm(symbol: str, **kw) -> dict[str, float | None] | None:
    """Trailing-twelve-month multiples and margins (decimals), today. FMP converts a
    foreign filer's statements to the quote currency (TSM P/S 12.1, where yfinance
    mixes TWD and USD: 0.37 in the 2026-11-28 pack)."""
    return _fields(_first(get("ratios-ttm", symbol, **kw)), RATIOS_TTM_FIELDS)


def key_metrics_ttm(symbol: str, **kw) -> dict[str, float | None] | None:
    """Trailing-twelve-month return on equity (decimal), today."""
    return _fields(_first(get("key-metrics-ttm", symbol, **kw)), KEY_METRICS_TTM_FIELDS)


_GRADE_FIELDS = {
    "analystRatingsStrongBuy": "strongBuy",
    "analystRatingsBuy": "buy",
    "analystRatingsHold": "hold",
    "analystRatingsSell": "sell",
    "analystRatingsStrongSell": "strongSell",
}


def grades_historical(symbol: str, *, limit: int = 1000, **kw) -> list[dict] | None:
    """Monthly analyst rating counts (since 2019-01 for NVDA), newest first, in the shape
    `analyst_trends` reads from Finnhub: {"period", "strongBuy", ... "strongSell"}."""
    rows = get("grades-historical", symbol, params={"limit": limit}, **kw)
    if rows is None:
        return None
    out = []
    for r in rows:
        if isinstance(r, dict) and isinstance(r.get("date"), str) and _MONTH.fullmatch(r["date"]):
            out.append(
                {"period": r["date"], **{v: _num(r.get(k)) for k, v in _GRADE_FIELDS.items()}}
            )
    return out


def income_statement(
    symbol: str, *, period: str = "quarter", limit: int = 40, **kw
) -> list[dict] | None:
    """Income statements as FMP returns them, newest first; each row carries `filingDate`
    and `acceptedDate`. Values are FMP's latest, not the vintage known on the filing
    date. For point-in-time tests; nothing in the pack reads it."""
    return get("income-statement", symbol, params={"period": period, "limit": limit}, **kw)


# ---- the pack's use of grades-historical: fmp_ratings.csv

RATING_COLS = [
    "fmp_rec_cov",
    "fmp_rec_score_wt",
    "fmp_rec_chg_3m_wt",
    "fmp_rec_up_share",
    "fmp_rec_down_share",
    "fmp_rec_n",
    "fmp_rec_month",
]


def pack_ratings(
    constituents: pd.DataFrame | None,
    *,
    as_of: str | None = None,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
) -> pd.DataFrame | None:
    """Per fund, the direction of analyst opinion on its US holdings, from FMP's monthly
    rating counts: the same figures as `analyst_trends` (Finnhub), prefixed `fmp_`, plus
    `fmp_rec_month`, the newest month used. None without a key or holdings.

    With `as_of`, only months that ended before it are read: a row dated 2026-11-01
    may be revised until November ends, so a cutoff of 2026-11-15 reads up to October
    (late, never early, as `fred.release_gate`). The counts are FMP's history as it
    stands today, not a vintage, and the holdings are whatever `constituents` says (an
    --as-of pack passes its snapshot's). One call per US company, cached a week. None
    also when no company was answered (an outage, a lapsed plan).
    """
    import analyst_trends as at

    if not os.environ.get(KEY_ENV) or constituents is None or constituents.empty:
        return None
    us = constituents.assign(symbol=constituents["symbol"].map(lambda s: fmp_symbol(s) or ""))
    trends: dict[str, dict | None] = {}
    for sym in dict.fromkeys(s for s in us["symbol"] if s):
        rows = grades_historical(sym, cache_dir=cache_dir, fetch=fetch)
        if rows is None:
            continue
        if as_of is not None:
            rows = [r for r in rows if r["period"] < as_of[:7] + "-01"]
        trends[at.root(sym)] = at.symbol_trend(rows)
    if not trends:
        return None
    table = at.fund_trends(us, trends).add_prefix("fmp_")
    months = {
        etf: max(
            (t["period"] for s in part["symbol"] if (t := trends.get(at.root(s))) and s),
            default=None,
        )
        for etf, part in us.groupby("etf", sort=False)
    }
    table["fmp_rec_month"] = pd.Series(months)
    return table[RATING_COLS]
