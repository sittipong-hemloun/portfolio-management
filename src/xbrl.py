"""Reported revenue by company and quarter from SEC XBRL "frames". Facts, free, no key.

One request to data.sec.gov/api/xbrl/frames/us-gaap/<concept>/USD/<period>.json returns
one concept for every US filer for one calendar quarter (CY2024Q1) or year (CY2024):
{cik, start, end, val}. From those this module builds, per company, revenue by fiscal
quarter and its year-on-year growth, with the date each figure could have been known.
It is the only history of company fundamentals reachable for free, and what lets the
business layer be tested point-in-time (`business_test.py`).

How the pieces are read:
  - a fact of 80-100 days is a quarter, one of 350-380 days a fiscal year;
  - companies report three quarters and a year, so the fourth quarter is the year
    minus the three quarters inside it (the fact's own dates decide, not the calendar:
    a fiscal year ending in January works);
  - one revenue concept per company, the one it reported most often: a bank's
    contract revenue is a slice of its revenue, and mixing the two invents growth;
  - growth compares a quarter with the one ending a year earlier (+/- 10 days).

Limits to say when quoting:
  - a frame carries no filing date: a quarter is treated as known `QUARTER_LAG_DAYS`
    after it ended (the 10-Q is due in 40-45 days) and a derived fourth quarter
    `ANNUAL_LAG_DAYS` after (the 10-K is due in 60-90 days). Conservative, not exact;
  - the value is the latest one filed, so a restatement replaces what was first reported;
  - US GAAP filers only: a foreign issuer filing 20-F (TSM, ASML) is absent.

One company can also be read from SEC "companyfacts" (`load_company_facts`): every fact of
the company with the day it was filed. `company_quarterly_revenue` joins the revenue
concepts it used over time (Micron: SalesRevenueNet to 2018, then revenue from contracts),
keeps for each period the earliest filing (the figure first known, not a restatement),
and `company_revenue_growth` dates each growth figure by that filing, not by a lag.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent

CACHE_DIR = _ROOT / "data" / ".cache" / "xbrl"
CONTACT_ENV = "SEC_EDGAR_CONTACT"
FRAME_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/USD/{frame}.json"
REVENUE_CONCEPTS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "RevenuesNetOfInterestExpense",  # banks and brokers
)
QUARTER_DAYS = (80, 100)
YEAR_DAYS = (350, 380)
QUARTER_LAG_DAYS = 50
ANNUAL_LAG_DAYS = 95
YOY_TOLERANCE_DAYS = 10
EDGE_DAYS = 5  # how far a quarter may overhang the fiscal year it belongs to
DEFAULT_PAUSE = 0.2  # seconds between requests: SEC allows ten a second
DEFAULT_MAX_AGE_DAYS = 30
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
COMPANY_REVENUE_CONCEPTS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
)
FACT_COLS = ["cik", "start", "end", "val", "concept"]
Fetch = Callable[[str, str], bytes]


def frame_names(first_year: int, last_year: int) -> list[str]:
    """CY<y>Q1..Q4 and CY<y> for each year, oldest first."""
    names = []
    for year in range(first_year, last_year + 1):
        names += [f"CY{year}Q{q}" for q in (1, 2, 3, 4)] + [f"CY{year}"]
    return names


def parse_frame(doc: dict, concept: str) -> pd.DataFrame:
    """The duration facts of one frame as rows of `FACT_COLS`. Rows without dates or a value are dropped."""
    rows = []
    for d in (doc or {}).get("data") or []:
        if d.get("start") and d.get("end") and d.get("val") is not None and d.get("cik"):
            rows.append(
                {
                    "cik": int(d["cik"]),
                    "start": pd.Timestamp(d["start"]),
                    "end": pd.Timestamp(d["end"]),
                    "val": float(d["val"]),
                    "concept": concept,
                }
            )
    return pd.DataFrame(rows, columns=FACT_COLS)


def _fetch_sec(url: str, contact: str) -> bytes:
    """One GET to data.sec.gov with the contact in the User-Agent, as SEC asks. Network."""
    from curl_cffi import requests as http

    resp = http.get(url, headers={"User-Agent": f"portfolio-research {contact}"}, timeout=60)
    if resp.status_code != 200:
        raise ConnectionError(f"SEC answered {resp.status_code} for {url}")
    return resp.content


def _settled(frame: str, today: str) -> bool:
    """A frame two calendar years back no longer changes enough to read again."""
    return int(frame[2:6]) < date.fromisoformat(today).year - 1


def load_frames(
    concepts: tuple[str, ...] = REVENUE_CONCEPTS,
    first_year: int = 2018,
    last_year: int | None = None,
    *,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
    contact: str | None = "env",
    today: str | None = None,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    pause: float = DEFAULT_PAUSE,
) -> pd.DataFrame | None:
    """Every fact of `concepts` for the frames of `first_year`..`last_year`, or None without a contact.

    Each frame that answers is cached (`data/.cache/xbrl/`); a recent one is read again
    after `max_age_days`. A frame that does not answer (not published yet, network) is
    skipped and not cached.
    """
    contact = os.environ.get(CONTACT_ENV) if contact == "env" else contact
    if not contact:
        return None
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    last_year = last_year or date.fromisoformat(today).year
    parts = []
    for concept in concepts:
        for frame in frame_names(first_year, last_year):
            path = cache_dir / f"{concept}_{frame}.json"
            doc = None
            try:
                kept = json.loads(path.read_text())
                age = (date.fromisoformat(today) - date.fromisoformat(kept["fetched"])).days
                if age <= max_age_days or _settled(frame, today):
                    doc = kept["doc"]
            except (OSError, ValueError, KeyError, TypeError):
                doc = None
            if doc is None:
                try:
                    if pause:
                        time.sleep(pause)
                    raw = json.loads(
                        (fetch or _fetch_sec)(
                            FRAME_URL.format(concept=concept, frame=frame), contact
                        )
                    )
                except Exception:
                    continue
                keep = ("cik", "start", "end", "val")
                doc = {"data": [{k: d.get(k) for k in keep} for d in raw.get("data") or []]}
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"fetched": today, "doc": doc}))
            parts.append(parse_frame(doc, concept))
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FACT_COLS)


def _one_concept(facts: pd.DataFrame, quarters: pd.Series) -> pd.DataFrame:
    """Keep, per company, the facts of the concept it reported most quarters under."""
    counts = facts[quarters].groupby(["cik", "concept"]).size().rename("n").reset_index()
    # ties: the concept listed first in REVENUE_CONCEPTS order of appearance is kept stable
    best = counts.sort_values(["cik", "n"], ascending=[True, False], kind="stable").drop_duplicates(
        "cik"
    )
    return facts.merge(best[["cik", "concept"]], on=["cik", "concept"])


def quarterly_revenue(facts: pd.DataFrame, ciks: set[int] | None = None) -> pd.DataFrame:
    """Revenue per company and fiscal quarter: rows of cik, end, revenue, derived.

    `derived` marks a fourth quarter computed as the fiscal year minus its three
    reported quarters. `ciks` limits the work to those companies.
    """
    cols = ["cik", "end", "revenue", "derived"]
    if facts is None or facts.empty:
        return pd.DataFrame(columns=cols)
    f = facts if ciks is None else facts[facts["cik"].isin(ciks)]
    f = f.drop_duplicates(["cik", "concept", "start", "end"])
    days = (f["end"] - f["start"]).dt.days + 1
    is_q = days.between(*QUARTER_DAYS)
    f = _one_concept(f.assign(_q=is_q), is_q) if is_q.any() else f.iloc[0:0].assign(_q=False)
    days = (f["end"] - f["start"]).dt.days + 1
    quarters = f[days.between(*QUARTER_DAYS)].drop_duplicates(["cik", "end"])
    years = f[days.between(*YEAR_DAYS)].drop_duplicates(["cik", "end"])
    edge = pd.Timedelta(days=EDGE_DAYS)
    rows = [
        (c, e, v, False)
        for c, e, v in zip(quarters["cik"], quarters["end"], quarters["val"], strict=True)
    ]
    by_cik = {c: g for c, g in quarters.groupby("cik")}
    for cik, start, end, val in zip(
        years["cik"], years["start"], years["end"], years["val"], strict=True
    ):
        q = by_cik.get(cik)
        if q is None:
            continue
        inside = q[(q["start"] >= start - edge) & (q["end"] <= end + edge)]
        if ((inside["end"] - end).abs() <= edge).any():
            continue  # the fourth quarter was reported on its own
        if len(inside) == 3:
            rows.append((cik, end, val - float(inside["val"].sum()), True))
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["cik", "end"], kind="stable").reset_index(drop=True)


def yoy_growth(quarters: pd.DataFrame) -> pd.DataFrame:
    """Year-on-year revenue growth per company and quarter: cik, end, growth, available.

    `available` is the day the figure is treated as known (see the module doc). A
    quarter with no quarter a year earlier, or a base that is not positive, has no row.
    """
    cols = ["cik", "end", "growth", "available"]
    if quarters is None or quarters.empty:
        return pd.DataFrame(columns=cols)
    return _yoy_pairs(quarters)[cols].reset_index(drop=True)


def _yoy_pairs(quarters: pd.DataFrame) -> pd.DataFrame:
    """Each quarter matched with the one ending a year earlier: the rows behind `yoy_growth`,
    with `prior_end` kept."""
    q = quarters.copy()
    q["want"] = q["end"] - pd.Timedelta(days=365)
    prior = q[["cik", "end", "revenue"]].rename(columns={"end": "prior_end", "revenue": "prior"})
    m = pd.merge_asof(
        q.sort_values("want"),
        prior.sort_values("prior_end"),
        left_on="want",
        right_on="prior_end",
        by="cik",
        direction="nearest",
        tolerance=pd.Timedelta(days=YOY_TOLERANCE_DAYS),
    )
    m = m[(m["prior"] > 0) & (m["revenue"] >= 0)].copy()
    m["growth"] = m["revenue"] / m["prior"] - 1
    lag = m["derived"].map({True: ANNUAL_LAG_DAYS, False: QUARTER_LAG_DAYS}).astype(int)
    m["available"] = m["end"] + pd.to_timedelta(lag, unit="D")
    return m.sort_values(["cik", "end"], kind="stable")


def load_company_facts(
    cik: int,
    *,
    cache_dir: Path | str | None = None,
    fetch: Fetch | None = None,
    contact: str | None = "env",
    today: str | None = None,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
) -> dict | None:
    """The revenue facts of one company from SEC companyfacts, or None without a contact or an answer.

    Returns `{"facts": {"us-gaap": {concept: {"units": {"USD": [...]}}}}}` holding only the
    `COMPANY_REVENUE_CONCEPTS` the company reported, each fact reduced to start, end, val,
    filed and form. Cached in `data/.cache/xbrl/` and read again after `max_age_days`.
    """
    contact = os.environ.get(CONTACT_ENV) if contact == "env" else contact
    if not contact:
        return None
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    today = today or date.today().isoformat()
    path = cache_dir / f"companyfacts_{cik}.json"
    try:
        kept = json.loads(path.read_text())
        age = (date.fromisoformat(today) - date.fromisoformat(kept["fetched"])).days
        if age <= max_age_days:
            return kept["doc"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        raw = json.loads((fetch or _fetch_sec)(COMPANY_FACTS_URL.format(cik=cik), contact))
    except Exception:
        return None
    keep = ("start", "end", "val", "filed", "form")
    gaap = ((raw or {}).get("facts") or {}).get("us-gaap") or {}
    facts = {}
    for concept in COMPANY_REVENUE_CONCEPTS:
        usd = ((gaap.get(concept) or {}).get("units") or {}).get("USD")
        if usd:
            facts[concept] = {"units": {"USD": [{k: d.get(k) for k in keep} for d in usd]}}
    doc = {"facts": {"us-gaap": facts}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fetched": today, "doc": doc}))
    return doc


def _company_facts_frame(doc: dict, concepts: tuple[str, ...]) -> pd.DataFrame:
    """Duration USD facts of `concepts` as FACT_COLS + filed, one row per (start, end).

    The row with the earliest `filed` wins; on a tie the concept listed first does.
    """
    gaap = ((doc or {}).get("facts") or {}).get("us-gaap") or {}
    rows = []
    for rank, concept in enumerate(concepts):
        for d in ((gaap.get(concept) or {}).get("units") or {}).get("USD") or []:
            if d.get("start") and d.get("end") and d.get("val") is not None and d.get("filed"):
                rows.append(
                    {
                        "cik": 0,
                        "start": pd.Timestamp(d["start"]),
                        "end": pd.Timestamp(d["end"]),
                        "val": float(d["val"]),
                        "concept": "merged",
                        "filed": pd.Timestamp(d["filed"]),
                        "_rank": rank,
                    }
                )
    cols = [*FACT_COLS, "filed", "_rank"]
    f = pd.DataFrame(rows, columns=cols)
    f = f.sort_values(["filed", "_rank"], kind="stable")
    return f.drop_duplicates(["start", "end"]).drop(columns="_rank").reset_index(drop=True)


def company_quarterly_revenue(
    doc: dict, concepts: tuple[str, ...] = COMPANY_REVENUE_CONCEPTS
) -> pd.DataFrame:
    """One company's revenue by fiscal quarter: end, revenue, filed, derived, days.

    Concepts are merged (see `_company_facts_frame`) and the quarters read by
    `quarterly_revenue`. `filed` is the day the figure was first public: a reported
    quarter's own filing, a derived fourth quarter's fiscal-year filing (the 10-K).
    `days` is the quarter's length, first and last day counted: a reported quarter's own
    dates; a derived fourth quarter's fiscal year minus its three quarters (a 53-week year
    gives a 98-day fourth quarter beside 91-day ones, so its growth is not like-for-like).
    """
    cols = ["end", "revenue", "filed", "derived", "days"]
    f = _company_facts_frame(doc, concepts)
    q = quarterly_revenue(f)
    if q.empty:
        return pd.DataFrame(columns=cols)
    days = (f["end"] - f["start"]).dt.days + 1
    quarter_filed = f[days.between(*QUARTER_DAYS)].groupby("end")["filed"].min()
    year_filed = f[days.between(*YEAR_DAYS)].groupby("end")["filed"].min()
    q["filed"] = [
        (year_filed if derived else quarter_filed).get(end)
        for end, derived in zip(q["end"], q["derived"], strict=True)
    ]
    q["days"] = _quarter_days(f, q)
    return q[cols].reset_index(drop=True)


def _quarter_days(f: pd.DataFrame, q: pd.DataFrame) -> list[int]:
    """Length in days of each `q` row, from the facts `f` that `quarterly_revenue` read.

    The facts are picked as `quarterly_revenue` picks them (first per end, the same
    `EDGE_DAYS` overhang), so a derived quarter's days match the revenue it was given.
    """
    span = (f["end"] - f["start"]).dt.days + 1
    quarters = f[span.between(*QUARTER_DAYS)].drop_duplicates("end")
    years = f[span.between(*YEAR_DAYS)].drop_duplicates("end").set_index("end")
    q_days = ((quarters["end"] - quarters["start"]).dt.days + 1).set_axis(quarters["end"])
    edge = pd.Timedelta(days=EDGE_DAYS)
    out = []
    for end, derived in zip(q["end"], q["derived"], strict=True):
        if not derived:
            out.append(int(q_days[end]))
            continue
        start = years.loc[end, "start"]
        inside = quarters[(quarters["start"] >= start - edge) & (quarters["end"] <= end + edge)]
        out.append(int((end - start).days + 1 - q_days[inside["end"]].sum()))
    return out


def company_revenue_growth(quarters: pd.DataFrame) -> pd.DataFrame:
    """Year-on-year growth of `company_quarterly_revenue` rows: end, growth, available,
    days, prior_days.

    `available` is the quarter's filing date, the first day the figure was public. `days`
    and `prior_days` are the lengths of the quarter and of the one a year earlier that it
    is compared with (NaN when `quarters` carries no `days`): unequal lengths mean the
    growth figure is not like-for-like.
    """
    cols = ["end", "growth", "available", "days", "prior_days"]
    if quarters is None or quarters.empty:
        return pd.DataFrame(columns=cols)
    g = _yoy_pairs(quarters.assign(cik=0))
    by_end = quarters.set_index("end")
    g["available"] = g["end"].map(by_end["filed"])
    length = by_end["days"] if "days" in by_end else pd.Series(dtype=float)
    g["days"] = g["end"].map(length)
    g["prior_days"] = g["prior_end"].map(length)
    return g[cols].reset_index(drop=True)
