"""Official fund flows and net assets from SEC EDGAR (form N-PORT). Facts, free, no key.

Every US fund files N-PORT each quarter. The public filing carries, for the three
months of that quarter, the dollars of shares sold and redeemed (creations and
redemptions for an ETF) and the fund's net assets. That is the fund-flow figure no
other source reachable from code gives.

  net_flow_3m_usd / _pct        sales - redemptions over the quarter, in USD and as a
                                share of net assets at the quarter's end
  net_flow_last_month_pct       the same for the quarter's last month
  flow_months_positive          months of the three with a net inflow
  flow_report_date / flow_filed the quarter end the figures are FOR, and when filed

It is slow data: a filing appears about 60 days after its quarter ends, so the
numbers describe demand one to five months ago. Read `flow_report_date` before
quoting, and never set these beside a price move from this week as if they were
the same moment.

The same filing lists every position with its CUSIP and its share of net assets.
`filed_holdings` turns the long equity positions into the [{"symbol", "name",
"weight"}] rows the look-through reads, taking the ticker from the filing when it
gives one and from OpenFIGI (`openfigi.py`) by CUSIP otherwise. A position without a
CUSIP (a foreign listing) is left out: its US symbol cannot be matched safely with
the one another source uses. These holdings are as old as the filing.

SEC asks automated clients to identify themselves: requests carry
`SEC_EDGAR_CONTACT` (a name and an e-mail, see `.env.example`) in the User-Agent and
none are made without it. Lookups go ticker -> series id (company_tickers_mf.json)
-> that series' latest NPORT-P -> primary_doc.xml; each fund is cached under
`data/.cache/edgar/` for `max_age_days` (its holdings under `holdings/`).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import openfigi  # noqa: E402

CACHE_DIR = _ROOT / "data" / ".cache" / "edgar"
CONTACT_ENV = "SEC_EDGAR_CONTACT"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers_mf.json"
FILINGS_URL = (
    "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={series}"
    "&type=NPORT-P&dateb=&owner=include&count=5&output=atom"
)
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
HISTORY_URL = FILINGS_URL.replace("count=5", "count=100")
HISTORY_KEPT = 30  # positions kept per past filing, heaviest first
DEFAULT_MAX_AGE_DAYS = 14
DEFAULT_PAUSE = 0.2  # seconds between requests: SEC allows ten a second
HOLDINGS_KEPT = 60  # filed positions cached per fund, heaviest first
HOLDINGS_MAX_AGE_DAYS = 120  # funds file quarterly: an older cache entry missed a filing
EQUITY = "EC"  # N-PORT asset category: common equity
_NO_ID = {"", "N/A", "NA", "NONE", "000000000"}
Lookup = Callable[[list[tuple[str, str]]], dict]
FLOW_COLS = [
    "flow_report_date",
    "flow_filed",
    "net_assets_usd",
    "net_flow_3m_usd",
    "net_flow_3m_pct",
    "net_flow_last_month_pct",
    "flow_months_positive",
    "n_holdings_filed",
]
Fetch = Callable[[str, str], bytes]


def _local(tag: str) -> str:
    return tag.split("}")[-1]


def _first(el: ET.Element, name: str) -> ET.Element | None:
    return next((x for x in el.iter() if _local(x.tag) == name), None)


def _text(el: ET.Element | None, name: str) -> str | None:
    hit = _first(el, name) if el is not None else None
    return hit.text.strip() if hit is not None and hit.text else None


def _number(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _identifier(value: str | None) -> str | None:
    cleaned = (value or "").strip().upper()
    return None if cleaned in _NO_ID else cleaned


def _attribute(el: ET.Element, name: str) -> str | None:
    hit = _first(el, name)
    return _identifier(hit.get("value")) if hit is not None else None


def _positions(root: ET.Element) -> list[dict]:
    """Long common-equity positions with a positive share of net assets, heaviest first."""
    rows = []
    for el in root.iter():
        if _local(el.tag) != "invstOrSec":
            continue
        weight = _number(_text(el, "pctVal"))
        if weight is None or not weight > 0:
            continue
        if _text(el, "assetCat") != EQUITY or _text(el, "payoffProfile") != "Long":
            continue
        rows.append(
            {
                "name": _text(el, "name"),
                "cusip": _identifier(_text(el, "cusip")),
                "isin": _attribute(el, "isin"),
                "ticker": _attribute(el, "ticker"),
                "weight": weight / 100,
            }
        )
    return sorted(rows, key=lambda r: -r["weight"])


def parse_nport(xml: bytes) -> dict:
    """One N-PORT primary document: series, report date, net assets, monthly flows, holdings.

    `flows` lists the quarter's three months oldest first, each {"month", "sales",
    "redemptions", "net"} in USD (mon3Flow is the report month). Months the filing
    leaves out are skipped. `holdings` are the long equity positions, heaviest first,
    each {"name", "cusip", "isin", "ticker", "weight"} with weight a decimal of net
    assets and a missing identifier None. Raises ValueError when the document is not
    an N-PORT.
    """
    # N-PORT has no DTD. Refusing one closes entity expansion and external entities
    # (XXE, "billion laughs") without a parser dependency: nothing is parsed if present.
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        raise ValueError("not an N-PORT document: it declares a DTD or an entity")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError(f"not an N-PORT document: {exc}") from exc
    gen = _first(root, "genInfo")
    report = _text(gen, "repPdDate")
    if gen is None or not report:
        raise ValueError("not an N-PORT document: no genInfo / repPdDate")
    fund = _first(root, "fundInfo")
    end = pd.Period(report, "M")
    flows = []
    for back, name in ((2, "mon1Flow"), (1, "mon2Flow"), (0, "mon3Flow")):
        el = _first(fund, name) if fund is not None else None
        sales = _number(el.get("sales")) if el is not None else None
        redemptions = _number(el.get("redemption")) if el is not None else None
        if sales is None or redemptions is None:
            continue
        flows.append(
            {
                "month": str(end - back),
                "sales": sales,
                "redemptions": redemptions,
                "net": sales - redemptions,
            }
        )
    return {
        "series_id": _text(gen, "seriesId"),
        "series_name": _text(gen, "seriesName"),
        "report_date": report,
        "net_assets": _number(_text(fund, "netAssets")),
        "flows": flows,
        "n_holdings": sum(1 for x in root.iter() if _local(x.tag) == "invstOrSec"),
        "holdings": _positions(root),
    }


def filing_list(atom: str) -> list[tuple[str, str]]:
    """(filing date, primary_doc.xml url) of every filing in an EDGAR atom feed, newest first."""
    dates = re.findall(r"<filing-date>([^<]+)</filing-date>", atom)
    hrefs = re.findall(r"<filing-href>([^<]+)</filing-href>", atom)
    return [
        (d.strip(), h.strip().rsplit("/", 1)[0] + "/primary_doc.xml")
        for d, h in zip(dates, hrefs, strict=False)
    ]


def latest_filing(atom: str) -> tuple[str, str] | None:
    """(filing date, primary_doc.xml url) of the newest filing in an EDGAR atom feed."""
    got = filing_list(atom)
    return got[0] if got else None


def series_of(ticker: str, ticker_map: dict) -> tuple[int, str] | None:
    """(CIK, series id) of a fund ticker in SEC's company_tickers_mf.json, or None."""
    fields = ticker_map.get("fields") or []
    try:
        cik, series, symbol = (fields.index(k) for k in ("cik", "seriesId", "symbol"))
    except ValueError:
        return None
    want = ticker.strip().upper()
    for row in ticker_map.get("data") or []:
        if str(row[symbol]).upper() == want:
            return int(row[cik]), str(row[series])
    return None


def flow_row(filing: dict, filed: str) -> dict:
    """The pack's row for one fund from a parsed filing. Shares are decimals of net assets."""
    flows, assets = filing["flows"], filing["net_assets"]
    net = sum(f["net"] for f in flows) if flows else None
    scale = assets if assets and assets > 0 else None
    return {
        "flow_report_date": filing["report_date"],
        "flow_filed": filed,
        "net_assets_usd": assets,
        "net_flow_3m_usd": net,
        "net_flow_3m_pct": net / scale if net is not None and scale else None,
        "net_flow_last_month_pct": flows[-1]["net"] / scale if flows and scale else None,
        "flow_months_positive": sum(1 for f in flows if f["net"] > 0) if flows else None,
        "n_holdings_filed": filing["n_holdings"],
    }


def _fetch_sec(url: str, contact: str) -> bytes:
    """One GET to sec.gov with the contact in the User-Agent, as SEC asks. Network."""
    from curl_cffi import requests as http

    resp = http.get(url, headers={"User-Agent": f"portfolio-research {contact}"}, timeout=60)
    if resp.status_code != 200:
        raise ConnectionError(f"SEC answered {resp.status_code} for {url}")
    return resp.content


def _cached(path: Path, max_age_days: int, today: str):
    try:
        doc = json.loads(path.read_text())
        age = (date.fromisoformat(today) - date.fromisoformat(doc["fetched"])).days
        return doc["value"] if age <= max_age_days else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _store(path: Path, value, today: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched": today, "value": value}))


def pack_flows(
    tickers: list[str],
    *,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
    today: str | None = None,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    pause: float = DEFAULT_PAUSE,
) -> pd.DataFrame | None:
    """Flow rows for the funds SEC knows, indexed by ticker; None without a contact,
    or when nothing could be read. A fund that fails is skipped, never guessed."""
    contact = os.environ.get(CONTACT_ENV)
    if not contact:
        return None
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    get = fetch or _fetch_sec

    def polite(url: str) -> bytes:
        if pause:
            time.sleep(pause)
        return get(url, contact)

    ticker_map = _ticker_map(cache_dir, today, polite)
    if ticker_map is None:
        return None
    rows = {}
    for t in tickers:
        flow_path = cache_dir / f"{t.upper()}.json"
        row = _cached(flow_path, max_age_days, today)
        if row is None or filed_positions(t, cache_dir=cache_dir, today=today) is None:
            found = series_of(t, ticker_map)
            try:
                latest = (
                    latest_filing(polite(FILINGS_URL.format(series=found[1])).decode())
                    if found
                    else None
                )
                filing = parse_nport(polite(latest[1])) if latest else None
            except Exception:
                filing = None
            if filing is not None and latest is not None:
                row = flow_row(filing, latest[0])
                _store(flow_path, row, today)
                _store(_holdings_path(cache_dir, t), filing["holdings"][:HOLDINGS_KEPT], today)
        if row is not None:  # a failed re-read keeps the row it already had
            rows[t] = row
    if not rows:
        return None
    return pd.DataFrame.from_dict(rows, orient="index")[FLOW_COLS].rename_axis("etf")


def _ticker_map(cache_dir: Path, today: str, polite: Callable[[str], bytes]) -> dict | None:
    """SEC's fund ticker -> series table, cached a month. None when it cannot be read."""
    try:
        ticker_map = _cached(cache_dir / "_tickers.json", 30, today)
        if ticker_map is None:
            ticker_map = json.loads(polite(TICKER_MAP_URL))
            _store(cache_dir / "_tickers.json", ticker_map, today)
        return ticker_map
    except Exception:
        return None


def holdings_history(
    ticker: str,
    *,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
    today: str | None = None,
    pause: float = DEFAULT_PAUSE,
) -> list[dict] | None:
    """Every N-PORT the fund has filed, oldest first: [{"report_date", "filed", "holdings"}].

    `holdings` are the `HISTORY_KEPT` heaviest long equity positions as `parse_nport`
    gives them. One row per report date: the filing made first, because that is what
    could be known then; a later amendment is ignored. A filing is fetched once and
    kept (`history/<TICKER>.json`); later runs read only the list of filings. None
    without a contact or for a fund SEC does not list.
    """
    contact = os.environ.get(CONTACT_ENV)
    if not contact:
        return None
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    get = fetch or _fetch_sec

    def polite(url: str) -> bytes:
        if pause:
            time.sleep(pause)
        return get(url, contact)

    found = series_of(ticker, _ticker_map(cache_dir, today, polite) or {})
    if found is None:
        return None
    path = cache_dir / "history" / f"{ticker.upper()}.json"
    try:
        kept = json.loads(path.read_text())
    except (OSError, ValueError):
        kept = {}
    try:
        listing = filing_list(polite(HISTORY_URL.format(series=found[1])).decode())
    except Exception:
        listing = []  # offline: what is already kept still serves
    changed = False
    for filed, url in listing:
        if url in kept:
            continue
        try:
            filing = parse_nport(polite(url))
        except Exception:
            continue
        kept[url] = {
            "report_date": filing["report_date"],
            "filed": filed,
            "holdings": filing["holdings"][:HISTORY_KEPT],
        }
        changed = True
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(kept))
    first: dict[str, dict] = {}
    for entry in sorted(kept.values(), key=lambda e: e["filed"]):
        first.setdefault(entry["report_date"], entry)
    return sorted(first.values(), key=lambda e: e["report_date"]) or None


def company_tickers(
    *,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
    today: str | None = None,
) -> dict | None:
    """SEC's company_tickers.json ({n: {"cik_str", "ticker", "title"}}), cached a month.
    None without a contact or when it cannot be read."""
    contact = os.environ.get(CONTACT_ENV)
    if not contact:
        return None
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    path = cache_dir / "_company_tickers.json"
    doc = _cached(path, 30, today)
    if doc is None:
        try:
            doc = json.loads((fetch or _fetch_sec)(COMPANY_TICKERS_URL, contact))
        except Exception:
            return None
        _store(path, doc, today)
    return doc


def _holdings_path(cache_dir: Path, ticker: str) -> Path:
    return cache_dir / "holdings" / f"{ticker.upper()}.json"


def filed_positions(
    ticker: str,
    *,
    cache_dir: Path | str | None = None,
    today: str | None = None,
    max_age_days: int = HOLDINGS_MAX_AGE_DAYS,
) -> list[dict] | None:
    """The positions `pack_flows` cached from the fund's latest filing, or None. No network."""
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    return _cached(_holdings_path(cache_dir, ticker), max_age_days, today)


def filed_holdings(
    ticker: str,
    *,
    limit: int | None = None,
    cache_dir: Path | str | None = None,
    today: str | None = None,
    max_age_days: int = HOLDINGS_MAX_AGE_DAYS,
    lookup: Lookup | None = None,
) -> list[dict] | None:
    """The fund's filed equity holdings as [{"symbol", "name", "weight"}], heaviest first.

    Reads the first `limit` filed positions from the cache `pack_flows` fills (no SEC
    request here). The symbol is the filing's own ticker when it names one, else
    OpenFIGI's answer for the CUSIP; a position with neither is left out, so the list
    can be shorter than `limit`. None without a usable cache or any symbol.
    """
    rows = filed_positions(ticker, cache_dir=cache_dir, today=today, max_age_days=max_age_days)
    if not rows:
        return None
    rows = rows[:limit] if limit else rows
    ask = [("cusip", r["cusip"]) for r in rows if not r.get("ticker") and r.get("cusip")]
    found: dict = {}
    if ask:
        try:
            found = (lookup or openfigi.lookup)(ask) or {}
        except Exception:  # the lookup is a convenience: rows with their own ticker still serve
            found = {}
    out = []
    for r in rows:
        symbol = r.get("ticker") or found.get(r.get("cusip"))
        if symbol:
            out.append(
                {"symbol": openfigi.yf_symbol(symbol), "name": r.get("name"), "weight": r["weight"]}
            )
    return out or None
