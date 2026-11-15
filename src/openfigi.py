"""CUSIP / ISIN -> US ticker through OpenFIGI's free mapping API. A lookup table, nothing else.

An SEC filing names a holding by CUSIP; every other source here names it by ticker.
OpenFIGI maps one to the other without a key: 25 requests a minute, ten identifiers
a request. With `OPENFIGI_API_KEY` (free, optional) a request carries a hundred.

Only the US composite is asked (`exchCode: US`), so the answer is the symbol the
same company trades under in New York: what yfinance and the other sources use.
A holding with no US listing has no answer here and stays unmapped.

Answers are kept in `data/.cache/openfigi/map.json`: a found ticker for good (a CUSIP
names one security), a miss for `MISS_MAX_AGE_DAYS`, a failed request not at all.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

CACHE_DIR = _ROOT / "data" / ".cache" / "openfigi"
API_URL = "https://api.openfigi.com/v3/mapping"
KEY_ENV = "OPENFIGI_API_KEY"
ID_TYPES = {"cusip": "ID_CUSIP", "isin": "ID_ISIN"}
JOBS_PER_REQUEST = 10  # without a key
JOBS_PER_REQUEST_KEYED = 100
DEFAULT_PAUSE = 2.6  # seconds before each request: 25 a minute without a key
RETRY_WAIT = 30.0  # seconds before a failed batch is asked once more (a rate limit clears)
MISS_MAX_AGE_DAYS = 30
Fetch = Callable[[list[dict], str | None], object]
_LOCK = threading.Lock()


def yf_symbol(ticker: str) -> str:
    """A share class the way yfinance spells it: BRK/B -> BRK-B."""
    return str(ticker).strip().upper().replace("/", "-")


def parse_answer(doc: list) -> list[str | None]:
    """One ticker (or None) per job of a mapping answer, in the order asked.

    The first row filed under Equity is taken; a warning ("No identifier found") or
    an error is None.
    """
    out: list[str | None] = []
    for job in doc:
        rows = job.get("data") if isinstance(job, dict) else None
        hit = next(
            (
                r
                for r in rows or []
                if isinstance(r, dict) and r.get("ticker") and r.get("marketSector") == "Equity"
            ),
            None,
        )
        out.append(yf_symbol(hit["ticker"]) if hit else None)
    return out


def _fetch_openfigi(jobs: list[dict], key: str | None) -> object:
    """One mapping request. Network. The optional key goes in a header."""
    from curl_cffi import requests as http

    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-OPENFIGI-APIKEY"] = key
    resp = http.post(API_URL, json=jobs, headers=headers, timeout=30)
    if resp.status_code != 200:
        raise ConnectionError(f"OpenFIGI answered {resp.status_code}")
    return resp.json()


def _read(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text())
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _known(entry: object, today: str) -> bool:
    """A cached answer still good: a ticker always, a miss while it is recent."""
    if not isinstance(entry, dict):
        return False
    if entry.get("ticker"):
        return True
    try:
        age = (date.fromisoformat(today) - date.fromisoformat(entry["fetched"])).days
    except (KeyError, TypeError, ValueError):
        return False
    return age <= MISS_MAX_AGE_DAYS


def lookup(
    ids: Iterable[tuple[str, str]],
    *,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
    today: str | None = None,
    pause: float | None = None,
    jobs_per_request: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, str | None]:
    """{identifier: ticker or None} for `ids`, each a ("cusip" | "isin", value) pair.

    Cached answers cost nothing. The rest are asked in batches; a failed request is
    tried once more after `RETRY_WAIT`, and the first batch that still fails (network,
    rate limit, an answer that does not line up with the question) ends the run, and its identifiers and the ones after it are simply absent from
    the result: unknown, not "no ticker". Never raises for the network.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    pause = DEFAULT_PAUSE if pause is None else pause
    key = os.environ.get(KEY_ENV)
    size = jobs_per_request or (JOBS_PER_REQUEST_KEYED if key else JOBS_PER_REQUEST)
    path = cache_dir / "map.json"
    wanted = list(dict.fromkeys((kind, str(value).strip().upper()) for kind, value in ids))
    with _LOCK:
        cache = _read(path)
        todo = [(k, v) for k, v in wanted if k in ID_TYPES and not _known(cache.get(v), today)]
        for start in range(0, len(todo), size):
            batch = todo[start : start + size]
            jobs = [{"idType": ID_TYPES[k], "idValue": v, "exchCode": "US"} for k, v in batch]
            answer = None
            for wait in (pause, RETRY_WAIT):  # the second pass only after a failed request
                try:
                    if wait:
                        sleep(wait)
                    answer = (fetch or _fetch_openfigi)(jobs, key)
                    break
                except Exception:
                    answer = None
            if not isinstance(answer, list) or len(answer) != len(batch):
                break
            for (_, value), ticker in zip(batch, parse_answer(answer), strict=True):
                cache[value] = {"ticker": ticker, "fetched": today}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache))
        return {v: cache[v].get("ticker") for _, v in wanted if _known(cache.get(v), today)}
