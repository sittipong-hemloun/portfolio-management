"""SEC EDGAR N-PORT: official fund flows and net assets. Offline (fixtures only)."""

from __future__ import annotations

import pandas as pd
import pytest

import edgar

NPORT = b"""<?xml version="1.0"?>
<edgarSubmission xmlns="http://www.sec.gov/edgar/nport">
 <formData>
  <genInfo><seriesName>iShares Biotechnology ETF</seriesName><seriesId>S000004350</seriesId>
   <repPdEnd>2027-03-31</repPdEnd><repPdDate>2026-06-30</repPdDate></genInfo>
  <fundInfo><totAssets>10151979588.82</totAssets><netAssets>9087528994.96</netAssets>
   <mon1Flow redemption="908234146.55" reinvestment="0.0" sales="741504480.15"/>
   <mon2Flow redemption="966159165.60" reinvestment="0.0" sales="790992530.85"/>
   <mon3Flow redemption="684846060.75" reinvestment="0.0" sales="984079783.65"/>
  </fundInfo>
  <invstOrSecs><invstOrSec><name>A</name></invstOrSec><invstOrSec><name>B</name></invstOrSec></invstOrSecs>
 </formData>
</edgarSubmission>"""

ATOM = """<feed><entry><content><accession-number>0002071691-26-019768</accession-number>
<filing-date>2026-08-25</filing-date>
<filing-href>https://www.sec.gov/Archives/edgar/data/1100663/000207169126019768/0002071691-26-019768-index.htm</filing-href>
</content></entry><entry><content><accession-number>0002071691-26-015779</accession-number>
<filing-date>2026-07-13</filing-date>
<filing-href>https://www.sec.gov/Archives/edgar/data/1100663/000207169126015779/x-index.htm</filing-href>
</content></entry></feed>"""

TICKERS = {
    "fields": ["cik", "seriesId", "classId", "symbol"],
    "data": [[1100663, "S000004350", "C1", "IBB"]],
}


def test_parse_nport_reads_net_assets_and_three_months_of_flows():
    d = edgar.parse_nport(NPORT)
    assert d["series_id"] == "S000004350" and d["report_date"] == "2026-06-30"
    assert d["net_assets"] == pytest.approx(9087528994.96) and d["n_holdings"] == 2
    assert [f["month"] for f in d["flows"]] == ["2026-04", "2026-05", "2026-06"]
    assert d["flows"][0]["net"] == pytest.approx(741504480.15 - 908234146.55)  # sales - redemptions
    assert d["flows"][2]["net"] == pytest.approx(984079783.65 - 684846060.75)


def test_parse_nport_without_flows_or_net_assets_says_so():
    bare = (
        b'<edgarSubmission xmlns="http://www.sec.gov/edgar/nport"><formData><genInfo>'
        b"<seriesId>S1</seriesId><repPdDate>2026-06-30</repPdDate></genInfo></formData></edgarSubmission>"
    )
    d = edgar.parse_nport(bare)
    assert d["flows"] == [] and d["net_assets"] is None
    with pytest.raises(ValueError):
        edgar.parse_nport(b"<html>not a filing</html>")


def test_latest_filing_is_the_first_entry_and_points_at_the_primary_document():
    filed, url = edgar.latest_filing(ATOM)
    assert filed == "2026-08-25"
    assert (
        url == "https://www.sec.gov/Archives/edgar/data/1100663/000207169126019768/primary_doc.xml"
    )
    assert edgar.latest_filing("<feed></feed>") is None


def test_series_lookup_by_ticker():
    assert edgar.series_of("ibb", TICKERS) == (1100663, "S000004350")
    assert edgar.series_of("ZZZ", TICKERS) is None


def test_flow_row_sums_the_quarter_and_scales_by_net_assets():
    row = edgar.flow_row(edgar.parse_nport(NPORT), filed="2026-08-25")
    net = (
        (741504480.15 - 908234146.55)
        + (790992530.85 - 966159165.60)
        + (984079783.65 - 684846060.75)
    )
    assert row["flow_report_date"] == "2026-06-30" and row["flow_filed"] == "2026-08-25"
    assert row["net_flow_3m_usd"] == pytest.approx(net)
    assert row["net_flow_3m_pct"] == pytest.approx(net / 9087528994.96)
    assert row["net_flow_last_month_pct"] == pytest.approx(
        (984079783.65 - 684846060.75) / 9087528994.96
    )
    assert row["flow_months_positive"] == 1


def _fetch(url, contact):
    if url.endswith("company_tickers_mf.json"):
        import json

        return json.dumps(TICKERS).encode()
    if "browse-edgar" in url:
        return ATOM.encode()
    assert url.endswith("primary_doc.xml")
    return NPORT


def test_pack_flows_needs_a_contact_and_caches_each_fund(tmp_path, monkeypatch):
    assert (
        edgar.pack_flows(["IBB"], cache_dir=tmp_path, fetch=_fetch) is None
    )  # no SEC_EDGAR_CONTACT
    monkeypatch.setenv("SEC_EDGAR_CONTACT", "Test User test@example.com")
    calls = []

    def counting(url, contact):
        calls.append(url)
        return _fetch(url, contact)

    kw = dict(cache_dir=tmp_path, fetch=counting, today="2026-11-14", pause=0)
    out = edgar.pack_flows(["IBB", "ZZZ"], **kw)
    assert list(out.index) == ["IBB"] and out.loc["IBB", "net_flow_3m_pct"] < 0.01
    assert len(calls) == 3  # ticker map, filing list, the filing
    again = edgar.pack_flows(["IBB"], **kw)
    assert len(calls) == 3 and again.loc["IBB", "flow_filed"] == "2026-08-25"  # all from cache


def test_a_fund_that_fails_is_skipped_and_the_rest_still_come(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_CONTACT", "Test User test@example.com")
    two = {"fields": TICKERS["fields"], "data": [*TICKERS["data"], [1, "S999", "C9", "BAD"]]}

    def flaky(url, contact):
        import json

        if url.endswith("company_tickers_mf.json"):
            return json.dumps(two).encode()
        if "S999" in url:
            raise ConnectionError("down")
        return _fetch(url, contact)

    out = edgar.pack_flows(
        ["BAD", "IBB"], cache_dir=tmp_path, fetch=flaky, today="2026-11-14", pause=0
    )
    assert list(out.index) == ["IBB"]
    assert (
        edgar.pack_flows(["BAD"], cache_dir=tmp_path, fetch=flaky, today="2026-11-14", pause=0)
        is None
    )


def test_flow_table_columns_are_stable():
    assert isinstance(edgar.FLOW_COLS, list) and "net_flow_3m_pct" in edgar.FLOW_COLS
    assert pd.DataFrame(columns=edgar.FLOW_COLS).empty


def test_a_document_that_declares_entities_is_refused_before_parsing():
    bomb = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><edgarSubmission>&a;</edgarSubmission>'
    with pytest.raises(ValueError, match="DTD"):
        edgar.parse_nport(bomb)


# ------------------------------------------------------------------ the holdings a filing lists
NPORT_HOLDINGS = b"""<?xml version="1.0"?>
<edgarSubmission xmlns="http://www.sec.gov/edgar/nport">
 <formData>
  <genInfo><seriesName>Fund</seriesName><seriesId>S000004350</seriesId>
   <repPdDate>2026-06-30</repPdDate></genInfo>
  <fundInfo><netAssets>1000.0</netAssets></fundInfo>
  <invstOrSecs>
   <invstOrSec><name>Small Co</name><cusip>111111111</cusip>
    <identifiers><isin value="US1111111111"/></identifiers>
    <pctVal>2.5</pctVal><payoffProfile>Long</payoffProfile><assetCat>EC</assetCat></invstOrSec>
   <invstOrSec><name>Big Co</name><cusip>222222222</cusip>
    <identifiers><isin value="US2222222222"/><ticker value="BIG/A"/></identifiers>
    <pctVal>21.5</pctVal><payoffProfile>Long</payoffProfile><assetCat>EC</assetCat></invstOrSec>
   <invstOrSec><name>Foreign Co</name><cusip>N/A</cusip>
    <identifiers><isin value="KR7000720003"/></identifiers>
    <pctVal>4.0</pctVal><payoffProfile>Long</payoffProfile><assetCat>EC</assetCat></invstOrSec>
   <invstOrSec><name>Money fund</name><cusip>333333333</cusip>
    <pctVal>1.0</pctVal><payoffProfile>Long</payoffProfile><assetCat>STIV</assetCat></invstOrSec>
   <invstOrSec><name>Short leg</name><cusip>444444444</cusip>
    <pctVal>-3.0</pctVal><payoffProfile>Short</payoffProfile><assetCat>EC</assetCat></invstOrSec>
  </invstOrSecs>
 </formData>
</edgarSubmission>"""


def _fetch_holdings(calls):
    import json

    def fetch(url, contact):
        calls.append(url)
        if url == edgar.TICKER_MAP_URL:
            return json.dumps(TICKERS).encode()
        return ATOM.encode() if "browse-edgar" in url else NPORT_HOLDINGS

    return fetch


def test_parse_nport_lists_long_equity_positions_heaviest_first():
    held = edgar.parse_nport(NPORT_HOLDINGS)["holdings"]
    assert [h["name"] for h in held] == ["Big Co", "Foreign Co", "Small Co"]  # no cash, no short
    assert held[0] == {
        "name": "Big Co",
        "cusip": "222222222",
        "isin": "US2222222222",
        "ticker": "BIG/A",
        "weight": pytest.approx(0.215),
    }
    assert held[1]["cusip"] is None and held[1]["isin"] == "KR7000720003"
    assert held[1]["ticker"] is None
    assert edgar.parse_nport(NPORT)["holdings"] == []  # positions without a weight are not holdings


def test_pack_flows_keeps_the_filed_holdings_and_rereads_a_cache_without_them(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(edgar.CONTACT_ENV, "Test tester@example.com")
    calls: list[str] = []
    fetch = _fetch_holdings(calls)
    edgar.pack_flows(["IBB"], cache_dir=tmp_path, fetch=fetch, today="2026-11-14", pause=0)
    first = len(calls)
    assert (
        edgar.filed_positions("IBB", cache_dir=tmp_path, today="2026-11-14")[0]["name"] == "Big Co"
    )

    edgar.pack_flows(["IBB"], cache_dir=tmp_path, fetch=fetch, today="2026-11-15", pause=0)
    assert len(calls) == first  # both parts cached: nothing asked

    (tmp_path / "holdings" / "IBB.json").unlink()  # a cache written before holdings were kept
    table = edgar.pack_flows(["IBB"], cache_dir=tmp_path, fetch=fetch, today="2026-11-15", pause=0)
    assert len(calls) == first + 2 and "IBB" in table.index
    assert edgar.filed_positions("IBB", cache_dir=tmp_path, today="2026-11-15") is not None


def test_a_failed_reread_for_holdings_keeps_the_cached_flow_row(tmp_path, monkeypatch):
    monkeypatch.setenv(edgar.CONTACT_ENV, "Test tester@example.com")
    edgar.pack_flows(
        ["IBB"], cache_dir=tmp_path, fetch=_fetch_holdings([]), today="2026-11-14", pause=0
    )
    (tmp_path / "holdings" / "IBB.json").unlink()

    def down(url, contact):
        raise ConnectionError("offline")

    table = edgar.pack_flows(["IBB"], cache_dir=tmp_path, fetch=down, today="2026-11-15", pause=0)
    assert table is not None and "IBB" in table.index


def _cache_holdings(tmp_path, today="2026-11-14"):
    edgar._store(
        tmp_path / "holdings" / "IBB.json", edgar.parse_nport(NPORT_HOLDINGS)["holdings"], today
    )


def test_filed_holdings_use_the_filing_ticker_then_the_cusip_lookup(tmp_path):
    _cache_holdings(tmp_path)
    asked = []

    def lookup(ids):
        asked.append(ids)
        return {"111111111": "SML"}

    out = edgar.filed_holdings("IBB", cache_dir=tmp_path, today="2026-11-20", lookup=lookup)
    # the row that names its ticker and the row without a CUSIP are not sent
    assert asked == [[("cusip", "111111111")]]
    assert out == [
        {"symbol": "BIG-A", "name": "Big Co", "weight": pytest.approx(0.215)},
        {"symbol": "SML", "name": "Small Co", "weight": pytest.approx(0.025)},
    ]


def test_filed_holdings_limit_counts_filed_rows_and_a_failed_lookup_costs_only_its_rows(tmp_path):
    _cache_holdings(tmp_path)

    def down(ids):
        raise ConnectionError("offline")

    out = edgar.filed_holdings("IBB", cache_dir=tmp_path, today="2026-11-20", lookup=down)
    assert [h["symbol"] for h in out or []] == ["BIG-A"]
    one = edgar.filed_holdings(
        "IBB", limit=1, cache_dir=tmp_path, today="2026-11-20", lookup=lambda ids: pytest.fail("x")
    )
    assert [h["symbol"] for h in one or []] == ["BIG-A"]


def test_filed_holdings_are_none_without_a_cache_or_with_one_too_old(tmp_path):
    assert edgar.filed_holdings("IBB", cache_dir=tmp_path, today="2026-11-20") is None
    _cache_holdings(tmp_path, today="2026-01-02")
    assert edgar.filed_holdings("IBB", cache_dir=tmp_path, today="2026-11-20") is None


# ------------------------------------------------------------------ every filing of a fund
def _nport(report: str, big: float) -> bytes:
    return NPORT_HOLDINGS.replace(b"2026-06-30", report.encode()).replace(
        b"<pctVal>21.5</pctVal>", f"<pctVal>{big}</pctVal>".encode()
    )


_HISTORY_ATOM = """<feed>
<entry><content><filing-date>2026-08-25</filing-date><filing-type>NPORT-P</filing-type>
<filing-href>https://www.sec.gov/Archives/edgar/data/1/0003/x-index.htm</filing-href></content></entry>
<entry><content><filing-date>2026-06-20</filing-date><filing-type>NPORT-P/A</filing-type>
<filing-href>https://www.sec.gov/Archives/edgar/data/1/0002/x-index.htm</filing-href></content></entry>
<entry><content><filing-date>2026-05-28</filing-date><filing-type>NPORT-P</filing-type>
<filing-href>https://www.sec.gov/Archives/edgar/data/1/0001/x-index.htm</filing-href></content></entry>
</feed>"""
_DOCS = {
    "0003": _nport("2026-06-30", 21.5),
    "0002": _nport("2026-03-31", 30.0),
    "0001": _nport("2026-03-31", 20.0),
}


def _history_fetch(calls):
    import json

    def fetch(url, contact):
        calls.append(url)
        if url == edgar.TICKER_MAP_URL:
            return json.dumps(TICKERS).encode()
        if "browse-edgar" in url:
            return _HISTORY_ATOM.encode()
        return _DOCS[url.split("/")[-2]]

    return fetch


def test_filing_list_returns_every_entry_newest_first():
    got = edgar.filing_list(_HISTORY_ATOM)
    assert [f for f, _ in got] == ["2026-08-25", "2026-06-20", "2026-05-28"]
    assert got[0][1].endswith("/0003/primary_doc.xml")
    assert edgar.latest_filing(_HISTORY_ATOM) == got[0]


def test_holdings_history_is_oldest_first_with_the_first_filing_of_each_quarter(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(edgar.CONTACT_ENV, "Test tester@example.com")
    calls: list[str] = []
    kw = dict(cache_dir=tmp_path, fetch=_history_fetch(calls), pause=0)
    hist = edgar.holdings_history("IBB", today="2026-11-14", **kw)
    assert hist is not None
    assert [(h["report_date"], h["filed"]) for h in hist] == [
        ("2026-03-31", "2026-05-28"),  # the amendment of 06-20 came later: not what was known first
        ("2026-06-30", "2026-08-25"),
    ]
    assert hist[0]["holdings"][0]["weight"] == pytest.approx(0.20)
    first = len(calls)
    assert first == 5  # ticker map, the feed, three documents

    edgar.holdings_history("IBB", today="2026-11-20", **kw)
    assert len(calls) == first + 1  # only the feed is read again: no filing is fetched twice


def test_holdings_history_needs_a_contact_and_a_known_fund(tmp_path, monkeypatch):
    assert edgar.holdings_history("IBB", cache_dir=tmp_path, fetch=_history_fetch([])) is None
    monkeypatch.setenv(edgar.CONTACT_ENV, "Test tester@example.com")
    assert (
        edgar.holdings_history("ZZZZ", cache_dir=tmp_path, fetch=_history_fetch([]), pause=0)
        is None
    )


def test_company_tickers_are_cached_and_need_a_contact(tmp_path, monkeypatch):
    import json

    calls = []

    def fetch(url, contact):
        calls.append(url)
        return json.dumps({"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}}).encode()

    assert edgar.company_tickers(cache_dir=tmp_path, fetch=fetch) is None
    monkeypatch.setenv(edgar.CONTACT_ENV, "Test tester@example.com")
    doc = edgar.company_tickers(cache_dir=tmp_path, fetch=fetch, today="2026-11-14")
    again = edgar.company_tickers(cache_dir=tmp_path, fetch=fetch, today="2026-11-20")
    assert doc == again and doc["0"]["ticker"] == "AAPL"
    assert calls == [edgar.COMPANY_TICKERS_URL]
