"""Weekly analyst-consensus snapshots from DoltHub's `post-no-preference/earnings`.

The database holds one snapshot of analyst estimates per week and symbol
(`sales_estimate`, `eps_estimate`): the consensus for each forward period and the
same figure a year before. It is read through DoltHub's hosted SQL API, no key.

Limits to quote with any number taken from here:
- Rows before 2021-05 were bulk-loaded afterwards, so they are NOT point-in-time.
- Licence is CC BY-SA and the upstream source is undisclosed: personal research only.
- The API returns at most 1,000 rows (status "RowLimit") and kills slow queries.
  The primary key is `(date, act_symbol, period)`, so every query goes by one date
  and a list of symbols; chunks stay under `ROW_BUDGET` rows and a chunk that still
  overflows is split in half.

Answers are kept under `data/.cache/dolthub/`: per `(table, day)` a rows file and a
file naming the symbols (and periods) asked successfully, so a rerun asks only what
is missing and a failed chunk is asked again. Network goes through the injectable
`fetch`; the default reads the API with the standard library.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent

API_URL = "https://www.dolthub.com/api/v1alpha1/post-no-preference/earnings/master"
CACHE_DIR = _ROOT / "data" / ".cache" / "dolthub"
ROW_BUDGET = 900  # rows a chunk may ask for, under the API's 1,000
MAX_RETRIES = 3
TIMEOUT = 90  # seconds per request
DEFAULT_PAUSE = 1.0  # seconds before each request
USER_AGENT = "portfolio-research/1.0"
COLS = ["date", "act_symbol", "period", "period_end_date", "consensus", "year_ago"]
TABLES = ("sales_estimate", "eps_estimate")
FALSE_KEEP_DAYS = 14  # a "no snapshot" is final only this long after the day
_SYMBOL_RE = re.compile(r"^[A-Z0-9.\-]+$")
Fetch = Callable[[str], dict]


class DoltError(RuntimeError):
    """The API answered with a status other than Success."""

    def __init__(self, message: str, row_limit: bool = False) -> None:
        super().__init__(message)
        self.row_limit = row_limit


def _fetch_api(sql: str) -> dict:
    """One query against the hosted API. Network."""
    url = f"{API_URL}?{urllib.parse.urlencode({'q': sql})}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:  # noqa: S310 - fixed https URL
        return json.loads(resp.read().decode("utf-8"))


def _check(doc: dict) -> None:
    status = doc.get("query_execution_status")
    if status == "Success":
        return
    message = f"DoltHub answered {status}: {doc.get('query_execution_message', '')}"
    raise DoltError(message, row_limit=status == "RowLimit")


def parse_rows(doc: dict) -> pd.DataFrame:
    """The rows of an answer as a typed frame with `COLS`; raises `DoltError` on a bad status."""
    _check(doc)
    df = pd.DataFrame(doc.get("rows") or [], columns=COLS)
    for col in ("date", "period_end_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("consensus", "year_ago"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def chunks(symbols: list[str], n_periods: int, budget: int = ROW_BUDGET) -> list[list[str]]:
    """Symbols in groups where `len(group) * n_periods <= budget` (at least one symbol each)."""
    size = max(1, budget // max(1, n_periods))
    return [symbols[i : i + size] for i in range(0, len(symbols), size)]


def _quote(values: Iterable[str]) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def _sql(table: str, day: str, symbols: list[str], periods: Sequence[str]) -> str:
    return (
        f"SELECT {', '.join(COLS)} FROM {table} "
        f"WHERE date = '{day}' AND act_symbol IN ({_quote(symbols)}) "
        f"AND period IN ({_quote(periods)})"
    )


def _ask(sql: str, fetch: Fetch, pause: float, sleep: Callable[[float], None]) -> pd.DataFrame:
    """One query with up to `MAX_RETRIES` tries; a RowLimit is raised at once (to split)."""
    last: Exception | None = None
    for _ in range(MAX_RETRIES):
        if pause:
            sleep(pause)
        try:
            return parse_rows(fetch(sql))
        except DoltError as exc:
            if exc.row_limit:
                raise
            last = exc
        except Exception as exc:  # network, timeout, bad JSON: ask again
            last = exc
    raise DoltError(f"gave up after {MAX_RETRIES} tries: {last}")


def _ask_chunk(
    table: str,
    day: str,
    chunk: list[str],
    periods: Sequence[str],
    fetch: Fetch,
    pause: float,
    sleep: Callable[[float], None],
) -> tuple[list[pd.DataFrame], list[str]]:
    """(frames, failed symbols) for one chunk, splitting it in half on a RowLimit."""
    try:
        return [_ask(_sql(table, day, chunk, periods), fetch, pause, sleep)], []
    except DoltError as exc:
        if exc.row_limit and len(chunk) > 1:
            mid = len(chunk) // 2
            frames: list[pd.DataFrame] = []
            failed: list[str] = []
            for half in (chunk[:mid], chunk[mid:]):
                f, bad = _ask_chunk(table, day, half, periods, fetch, pause, sleep)
                frames += f
                failed += bad
            return frames, failed
        return [], list(chunk)


def _read_json(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text())
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, sort_keys=True))


def _read_rows(path: Path) -> pd.DataFrame:
    """Cached rows; strings stay strings ("NA" is a ticker), blanks become NaN in numbers."""
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for col in ("date", "period_end_date"):
            df[col] = pd.to_datetime(df[col].replace("", None), errors="coerce")
        for col in ("consensus", "year_ago"):
            df[col] = pd.to_numeric(df[col].replace("", None), errors="coerce").astype(float)
        return df[COLS]
    except (OSError, ValueError, KeyError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=COLS)


def _clean_symbols(symbols: Iterable[str]) -> list[str]:
    """Upper-cased, de-duplicated, and only those that are safe to put in SQL."""
    seen = dict.fromkeys(str(s).strip().upper() for s in symbols)
    return [s for s in seen if _SYMBOL_RE.match(s)]


def fetch_snapshot(
    table: str,
    day: pd.Timestamp,
    symbols: Iterable[str],
    periods: Sequence[str],
    *,
    fetch: Fetch | None = None,
    cache_dir: Path | str | None = None,
    pause: float = DEFAULT_PAUSE,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[pd.DataFrame, list[str]]:
    """(rows for the asked symbols on `day`, symbols whose chunk failed).

    Symbols already asked (for these periods) come from disk; the rest are asked in
    chunks. A failed chunk is reported and not marked asked, so the next call asks it
    again. A symbol with no row on that day is simply absent from the rows, and that
    "no rows" is cached for good: for a recent day check `has_snapshot` first. Symbols
    that are not plain tickers are dropped before any SQL and are not reported.
    """
    if table not in TABLES:
        raise ValueError(f"table must be one of {TABLES}, got {table!r}")
    fetch = fetch or _fetch_api
    day_s = pd.Timestamp(day).strftime("%Y-%m-%d")
    wanted = _clean_symbols(symbols)
    periods = list(periods)
    folder = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    rows_path = folder / f"{table}_{day_s}.csv"
    asked_path = folder / f"{table}_{day_s}.asked.json"
    asked: dict[str, list[str]] = _read_json(asked_path)
    cached = _read_rows(rows_path)

    todo = [s for s in wanted if not set(periods) <= set(asked.get(s, []))]
    frames = [cached] if len(cached) else []
    failed: list[str] = []
    for chunk in chunks(todo, len(periods), ROW_BUDGET):
        got, bad = _ask_chunk(table, day_s, chunk, periods, fetch, pause, sleep)
        frames += got
        failed += bad
        for s in chunk:
            if s not in bad:
                asked[s] = sorted(set(asked.get(s, [])) | set(periods))
    if todo:
        frames = [f for f in frames if len(f)]
        rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)
        rows = rows.drop_duplicates(["date", "act_symbol", "period"], keep="last")
        folder.mkdir(parents=True, exist_ok=True)
        rows.to_csv(rows_path, index=False)
        _write_json(asked_path, asked)
    else:
        rows = cached
    out = rows[rows["act_symbol"].isin(wanted) & rows["period"].isin(periods)]
    return out.reset_index(drop=True), failed


def _probe(sql: str, fetch: Fetch, pause: float, sleep: Callable[[float], None]) -> bool:
    """Whether the probe query returns a row, with the retry behaviour of `_ask`."""
    last: Exception | None = None
    for attempt in range(MAX_RETRIES):
        if pause and attempt:
            sleep(pause)
        try:
            doc = fetch(sql)
            _check(doc)
            return bool(doc.get("rows"))
        except Exception as exc:
            last = exc
    raise DoltError(f"gave up after {MAX_RETRIES} tries: {last}")


def has_snapshot(
    day: pd.Timestamp,
    *,
    probe: str = "MSFT",
    fetch: Fetch | None = None,
    cache_dir: Path | str | None = None,
    today: pd.Timestamp | None = None,
    pause: float = DEFAULT_PAUSE,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Whether the database holds a snapshot for `day`, judged by one probe symbol.

    A True is kept for good; a False only when `day` is more than `FALSE_KEEP_DAYS`
    before `today` (a recent Sunday may not be committed yet). The request is tried up
    to `MAX_RETRIES` times; if all fail a `DoltError` is raised and nothing is cached.
    """
    fetch = fetch or _fetch_api
    day = pd.Timestamp(day)
    day_s = day.strftime("%Y-%m-%d")
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    path = (Path(cache_dir) if cache_dir is not None else CACHE_DIR) / "has_snapshot.json"
    known = _read_json(path)
    if day_s in known:
        return bool(known[day_s])
    sql = (
        f"SELECT date, act_symbol FROM sales_estimate WHERE date = '{day_s}' "
        f"AND act_symbol IN ({_quote(_clean_symbols([probe]))}) LIMIT 1"
    )
    found = _probe(sql, fetch, pause, sleep)
    if found or (today - day).days > FALSE_KEEP_DAYS:
        known[day_s] = found
        _write_json(path, known)
    return found
