"""Dashboard smoke tests via Streamlit's headless AppTest. Offline: network buttons are
never clicked. Reads the real analysis/runs and config/holdings.yaml, so it skips on a
checkout without an evidence pack."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import holdings as hd
import runs

_APP = Path(__file__).resolve().parent.parent / "src" / "dashboard.py"
_WORKSPACES = {
    "Daily Ops": ["Portfolio", "Pillar Health", "Review", "Watch", "EDCA"],
    "Evidence Pack": ["Fundamentals", "ETF Facts", "Macro", "History", "Pack Reports"],
    "Research & Track": ["Beat-QQQ Lab", "Outcomes", "Glossary"],
}

pytestmark = pytest.mark.skipif(not runs.list_runs(), reason="no evidence pack in analysis/runs")


def _boot() -> AppTest:
    return AppTest.from_file(str(_APP), default_timeout=60).run()


def _nav(at: AppTest, workspace: str, page: str) -> AppTest:
    at.sidebar.radio[1].set_value(workspace).run()
    at.sidebar.radio[2].set_value(page).run()
    return at


@pytest.fixture(scope="module")
def app():
    return _boot()


def test_renders_without_exception(app):
    assert not app.exception, [e.value for e in app.exception]


def test_sidebar_workspaces_and_all_pages_render():
    at = _boot()
    assert list(at.sidebar.radio[0].options) == ["ไทย (เข้าใจง่าย)", "English (Tech)"]
    assert list(at.sidebar.radio[1].options) == ["ดูแลพอร์ต", "ข้อมูลตลาด", "วิจัย & ศัพท์"]
    for ws, pages in _WORKSPACES.items():
        at.sidebar.radio[1].set_value(ws).run()
        assert len(at.sidebar.radio[2].options) == len(pages)
        for page in pages:
            at.sidebar.radio[2].set_value(page).run()
            assert not at.exception, (ws, page, [e.value for e in at.exception])
    at.sidebar.radio[0].set_value("English (Tech)").run()
    assert list(at.sidebar.radio[1].options) == list(_WORKSPACES.keys())


def test_ops_and_research_page_headers_thai_and_english():
    at = _boot()
    thai_expected = [
        ("Daily Ops", "Portfolio", "ภาพรวมพอร์ตและความเสี่ยง"),
        ("Daily Ops", "Pillar Health", "ตรวจสุขภาพกองทุน (Kill-Switch)"),
        ("Daily Ops", "Review", "เช็กกฎพอร์ตประจำรอบ"),
        ("Daily Ops", "Watch", "แจ้งเตือนระดับราคา"),
        ("Daily Ops", "EDCA", "แผนออมรายเดือน (EDCA)"),
        ("Research & Track", "Beat-QQQ Lab", "ห้องทดลองกลยุทธ์เทียบ QQQ"),
        ("Research & Track", "Outcomes", "ตรวจผลลัพธ์ที่ผ่านมา"),
        ("Research & Track", "Glossary", "พจนานุกรมคำศัพท์ฉบับเข้าใจง่าย"),
    ]
    for ws, page, heading in thai_expected:
        _nav(at, ws, page)
        md_blob = "\n".join(m.value for m in at.markdown)
        assert heading in md_blob, (page, heading)

    # Switch to English (Tech) mode and verify header updates cleanly
    at.sidebar.radio[0].set_value("English (Tech)").run()
    _nav(at, "Daily Ops", "Portfolio")
    assert "Portfolio &amp; Risk" in "\n".join(m.value for m in at.markdown)


def test_design_system_and_plain_thai_helpers():
    import dashboard_common as dc
    import dashboard_guide as dg

    assert dc.column_label("est_rev_growth_1y_lookthru", thai=False) == "1Y Est Rev (LT)"
    assert dc.column_label("est_rev_growth_1y_lookthru", thai=True) == "คาดการณ์รายได้โต 1 ปี"
    assert dc.column_label("unknown_col", thai=False) == "unknown_col"
    assert dc.status_tone("RED") == "danger"
    assert dc.status_tone("YELLOW") == "warn"
    assert dc.status_tone("OK") == "ok"
    assert dc.status_tone("FROZEN") == "info"
    assert "&lt;script&gt;" in dc.pill_html("<script>", "danger")
    assert "ขนาดกองทุนเล็กมาก" in dg.explain_pillar_flags_th("tiny_aum ($4M < $100M)")
    assert "เส้นค่าเฉลี่ย 200 วัน" in dg.explain_review_why_th("frozen, gate_fail_trend")
    assert len(dg.GLOSSARY_ITEMS) >= 20


def test_portfolio_metrics_come_from_holdings_yaml(app):
    acct = hd.load_holdings()["account_totals"]
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Cost (USD)"] == f"{acct['cost_usd']:,.2f}"
    assert metrics["Value (USD)"] == f"{acct['value_usd']:,.2f}"


@pytest.mark.parametrize("run_date", runs.list_runs())
def test_every_pack_renders_across_pack_views(run_date):
    """Packs differ in schema (no rollup_method before v2, some lack fundamentals/ratings)."""
    at = _boot()
    at.sidebar.selectbox[0].select(run_date).run()
    assert not at.exception, (run_date, [e.value for e in at.exception])
    for page in ("Fundamentals", "ETF Facts", "Macro", "Pack Reports"):
        _nav(at, "Evidence Pack", page)
        assert not at.exception, (run_date, page, [e.value for e in at.exception])


@pytest.mark.parametrize(
    "col",
    [
        "rev_growth_lookthru",
        "roe_lookthru",
        "est_rev_growth_1y_lookthru",
        "est_rev_growth_1y_med",
        "est_eps_up90_1y_share",
        "est_eps_rev90_1y_med",
        "eff_cov",
        "drift_pp",
        "nav_prem_pct",
        "earn_weight_7d",
        "E1_60m",
        "twr_dd_max_60m",
    ],
)
def test_lookthru_pillar_and_lab_decimals_render_as_percent(col):
    """These are decimal fractions; shown raw, 0.43 reads as 0.43%."""
    import dashboard

    assert dashboard._is_pct(col)


@pytest.mark.parametrize(
    "col",
    [
        "est_eps_1y",
        "est_eps_up30_1y_n",
        "fwd_pe_med",
        "expense_ratio",
        "fwd_over_trail",
        "fmp_rec_chg_3m_wt",
    ],
)
def test_levels_counts_ratios_and_preformatted_percents_are_not_scaled(col):
    import dashboard

    assert not dashboard._is_pct(col)


# ------------------------------------------------------------------ Pillar & Lab helpers
def test_pillar_status_summary_counts_and_flags():
    import dashboard_research as dr

    df = pd.DataFrame(
        [
            {
                "ticker": "DRAM",
                "status": "YELLOW",
                "red_flags": "none",
                "yellow_flags": "peak_trap",
            },
            {"ticker": "TTXU", "status": "RED", "red_flags": "tiny_aum", "yellow_flags": "low_liq"},
            {"ticker": "AIS", "status": "OK", "red_flags": "none", "yellow_flags": "none"},
        ]
    ).set_index("ticker")
    s = dr.pillar_status_summary(df)
    assert s["counts"] == {"OK": 1, "YELLOW": 1, "RED": 1, "UNKNOWN": 0}
    assert s["reds"] == [{"ticker": "TTXU", "flags": "tiny_aum"}]
    assert s["yellows"] == [{"ticker": "DRAM", "flags": "peak_trap"}]


def test_lab_summary_counts_trials_and_verdicts():
    import dashboard_research as dr

    df = pd.DataFrame(
        [
            {"id": "B001", "verdict": "FAIL", "hindsight": False, "trials_added": 43},
            {"id": "H001", "verdict": "HYPOTHESIS", "hindsight": True, "trials_added": 1},
            {"id": "000", "verdict": "REF", "hindsight": False, "trials_added": 0},
        ]
    )
    s = dr.lab_summary(df)
    assert s["n_entries"] == 3
    assert s["total_trials"] == 44
    assert s["hindsight_count"] == 1
    assert s["verdicts"] == {"FAIL": 1, "HYPOTHESIS": 1, "REF": 1}


def test_collect_freshness_reports_missing_and_known_dates(tmp_path):
    import dashboard_common as dc

    items = dc.collect_freshness(
        "2026-12-04",
        holdings_doc={"as_of": "2026-12-03 10:00"},
        review_decisions={"price_date": "2026-12-03"},
        root=tmp_path,
    )
    by_src = {x["source"]: x["date"] for x in items}
    assert by_src["Evidence pack"] == "2026-12-04"
    assert by_src["Holdings"] == "2026-12-03"
    assert by_src["Review"] == "2026-12-03"
    assert by_src["Pillar check"] == "missing"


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


def test_edca_tab_shows_the_reserve_and_cycle_rules():
    at = _nav(_boot(), "Daily Ops", "EDCA")
    labels = {m.label for m in at.metric}
    assert {"Reserve (USD)", "Take profit", "Deploy"} <= labels


def test_pwa_static_manifest_icons_and_server_config():
    root = Path(__file__).resolve().parent.parent
    static_dir = root / "src" / "static"
    manifest_path = static_dir / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "/"
    assert manifest["name"]
    assert manifest["short_name"]
    assert (static_dir / "apple-touch-icon.png").exists()
    for icon in manifest["icons"]:
        rel = icon["src"].lstrip("./")
        assert (static_dir / rel).exists(), icon["src"]

    cfg = (root / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "enableStaticServing = true" in cfg
