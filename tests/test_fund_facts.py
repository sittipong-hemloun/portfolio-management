"""yfinance `.info` numeric fields must pass through fundamentals._num().

yfinance can return strings in numeric fields ("1.2B", "0.35%"); those must
become None, not flow into the fact table. Offline — yf.Ticker is faked.
"""

from __future__ import annotations

import collect
import fund_profile

_INFO = {
    "longName": "Fake Fund",
    "category": "Equity",
    "totalAssets": "1.2B",
    "netExpenseRatio": "0.35%",
    "annualReportExpenseRatio": 0.0035,
    "yield": "",
    "navPrice": 9.9,
    "beta3Year": "n/a",
}


class _FakeTicker:
    fast_info = {"lastPrice": 10.0, "yearHigh": "n/a", "yearLow": 8.0}
    info = _INFO


def test_collect_fund_facts_drops_string_numbers(monkeypatch):
    monkeypatch.setattr(collect.yf, "Ticker", lambda _t: _FakeTicker())
    f = collect._fund_facts("FAKE")
    assert "facts_error" not in f
    assert f["aum"] is None
    # netExpenseRatio is PERCENT points; the decimal annualReportExpenseRatio must
    # never be substituted for it (a 100x unit mix)
    assert f["expense_ratio"] is None
    assert f["yield"] is None
    assert f["nav_price"] == 9.9
    assert f["yr_high"] is None
    assert f["yr_low"] == 8.0
    assert f["category"] == "Equity"


def test_fund_profile_info_drops_string_numbers():
    f = fund_profile._fund_info(_INFO)
    assert f["name"] == "Fake Fund"
    assert f["aum"] is None
    assert f["expense_ratio"] is None
    assert f["yield"] is None
    assert f["nav_price"] == 9.9
    assert f["beta_3y"] is None
    assert fund_profile._fund_info({"netExpenseRatio": 0.75})["expense_ratio"] == 0.75
