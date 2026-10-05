"""Dashboard smoke tests via Streamlit's headless AppTest. Offline: the network button is
never clicked. Reads the real analysis/runs and config/holdings.yaml, so it skips on a
checkout without an evidence pack."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import holdings as hd
import runs

_APP = Path(__file__).resolve().parent.parent / "src" / "dashboard.py"
_TABS = ["Portfolio", "ETF facts", "Fundamentals", "Macro", "History"]

pytestmark = pytest.mark.skipif(not runs.list_runs(), reason="no evidence pack in analysis/runs")


def _boot() -> AppTest:
    return AppTest.from_file(str(_APP), default_timeout=60).run()


@pytest.fixture(scope="module")
def app():
    return _boot()


def test_renders_without_exception(app):
    assert not app.exception, [e.value for e in app.exception]


def test_has_the_five_tabs(app):
    assert [t.label for t in app.tabs] == _TABS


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


def test_dashboard_defines_no_scoring_or_ranking_names():
    # the page is a script (main() runs on import), so inspect identifiers, not dir()
    tree = ast.parse(_APP.read_text())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    banned = ("score", "rank", "composite", "recommend", "signal", "rating")
    hits = {n for n in names if any(b in n.lower() for b in banned)}
    assert not hits, hits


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
