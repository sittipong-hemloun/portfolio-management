"""Dashboard smoke tests via Streamlit's headless AppTest. Offline: the network button is
never clicked. Reads the real analysis/runs and config/holdings.yaml, so it skips on a
checkout without an evidence pack."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import holdings as hd
import runs

_APP = Path(__file__).resolve().parent.parent / "src" / "dashboard.py"
_TABS = [
    "Portfolio",
    "Review",
    "Watch",
    "EDCA",
    "Outcomes",
    "ETF facts",
    "Fundamentals",
    "Macro",
    "History",
]

pytestmark = pytest.mark.skipif(not runs.list_runs(), reason="no evidence pack in analysis/runs")


def _boot() -> AppTest:
    return AppTest.from_file(str(_APP), default_timeout=60).run()


@pytest.fixture(scope="module")
def app():
    return _boot()


def test_renders_without_exception(app):
    assert not app.exception, [e.value for e in app.exception]


def test_has_the_tabs(app):
    assert [t.label for t in app.tabs] == _TABS


def test_review_edca_outcomes_subheaders(app):
    subheaders = [s.value for s in app.subheader]
    assert "Portfolio review (target.yaml rules)" in subheaders
    assert "Watch conditions & alerts (config/watch.yaml)" in subheaders
    assert "Enhanced Dollar-Cost Averaging (EDCA)" in subheaders
    assert "Outcomes of recorded picks" in subheaders


def test_portfolio_metrics_come_from_holdings_yaml(app):
    acct = hd.load_holdings()["account_totals"]
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Cost (USD)"] == f"{acct['cost_usd']:,.2f}"
    assert metrics["Value (USD)"] == f"{acct['value_usd']:,.2f}"


@pytest.mark.parametrize("run_date", runs.list_runs())
def test_every_pack_renders(run_date):
    """Packs differ in schema (no rollup_method before v2, some lack fundamentals)."""
    at = _boot()
    at.sidebar.selectbox[0].select(run_date).run()
    assert not at.exception, (run_date, [e.value for e in at.exception])


@pytest.mark.parametrize(
    "col",
    [
        "rev_growth_lookthru",
        "roe_lookthru",
        "est_rev_growth_1y_lookthru",
        "est_rev_growth_1y_med",
        "est_eps_up90_1y_share",
        "est_eps_rev90_1y_med",
    ],
)
def test_lookthru_and_estimate_decimals_render_as_percent(col):
    """These are decimal fractions like rev_growth_wt; shown raw, 0.43 reads as 0.43%."""
    import dashboard

    assert dashboard._is_pct(col)


@pytest.mark.parametrize("col", ["est_eps_1y", "est_eps_up30_1y_n", "fwd_pe_med"])
def test_estimate_levels_and_counts_are_not_percent(col):
    import dashboard

    assert not dashboard._is_pct(col)


# ------------------------------------------------------------------ EDCA tab (take-profit cycle)
def _ledger():
    import edca

    rows = [
        {"buy_month": "2026-10", "ticker": "AIS", "kind": "buy", "status": "ok",
         "reserve_flow_usd": 0.0, "actual_usd": 290.0},
        {"buy_month": "2026-11", "ticker": "AIS", "kind": "to_reserve",
         "status": "to reserve: take-profit month", "reserve_flow_usd": 150.0},
        {"buy_month": "2026-11", "ticker": "AIS", "kind": "take_profit",
         "status": "take profit: close/SMA200 − 1 = 52.0% > 40%", "reserve_flow_usd": 400.0},
    ]  # fmt: skip
    return pd.DataFrame(rows).reindex(columns=edca.LEDGER_COLS)


def test_edca_summary_reads_the_reserve_and_the_latest_month():
    import dashboard
    import edca

    plan = edca.EdcaPlan(base=7500, step=2500, reserve_start_usd=100.0, on_blocked="buy")
    s = dashboard.edca_summary(plan, _ledger())
    assert s["month"] == "2026-11" and list(s["this_month"]["kind"]) == [
        "to_reserve",
        "take_profit",
    ]
    assert s["reserve_usd"] == 650.0 and s["unconfirmed"] == 2
    assert {"kind", "reserve_flow_usd", "reserve_usd"} <= set(s["this_month"].columns)


def test_edca_summary_names_funds_bought_against_the_review():
    import dashboard
    import edca

    led = _ledger()
    led.loc[0, "status"] = "review ignored (WAIT: cluster_cap)"
    led.loc[0, "buy_month"] = "2026-11"
    s = dashboard.edca_summary(edca.EdcaPlan(base=7500, step=2500, on_blocked="buy"), led)
    assert s["against_review"] == ["AIS"]


def test_edca_cycle_rules_say_not_set_or_the_levels():
    import dashboard
    import edca

    bare = edca.EdcaPlan(base=7500, step=2500)
    assert dashboard.edca_cycle_rules(bare) == {"Take profit": "not set", "Deploy": "not set"}
    plan = edca.EdcaPlan(
        base=7500, step=2500, take_profit=edca.TakeProfit(0.5, 0.25), deploy=edca.Deploy(0.35, 0.5)
    )
    assert dashboard.edca_cycle_rules(plan) == {
        "Take profit": "> 50% above SMA200 → sell 25%",
        "Deploy": "≥ 35% below 252-day high → spend 50% of reserve",
    }


def test_edca_policy_follows_on_blocked():
    import dashboard
    import edca

    buy = dashboard.edca_policy_text(edca.EdcaPlan(base=1, step=0, on_blocked="buy"))
    hold = dashboard.edca_policy_text(edca.EdcaPlan(base=1, step=0, on_blocked="hold"))
    assert "even when make review says WAIT / SELL / FROZEN" in buy
    assert "only funds make review rates HOLD or ADD" in hold


def test_edca_cycle_section_is_lifted_from_the_report():
    import dashboard

    md = (
        "# EDCA เดือน 2026-11\n\n| table |\n\n"
        "### รอบขายทำกำไร / เงินสำรอง\n\n- take_profit: ยังไม่ได้ตั้ง\n- เงินสำรอง: 0.00 → 0.00 USD\n\n"
        "`signal_return` = ...\n"
    )
    assert dashboard.edca_cycle_section(md) == (
        "- take_profit: ยังไม่ได้ตั้ง\n- เงินสำรอง: 0.00 → 0.00 USD"
    )
    assert dashboard.edca_cycle_section("# EDCA\n\nno cycle here\n") == ""


def test_edca_tab_shows_the_reserve_and_cycle_rules(app):
    labels = {m.label for m in app.metric}
    assert {"Reserve (USD)", "Take profit", "Deploy"} <= labels
