"""EDCA rule, monthly plumbing and the DCA-vs-EDCA replay. Offline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import edca
import edca_rules


def _daily(month_ends: list[float], start="2024-01-01"):
    """Daily closes that end each month at the given level (flat within a month)."""
    idx = pd.bdate_range(start, periods=len(month_ends) * 21)
    vals = np.repeat(month_ends, 21)
    return pd.Series(vals, index=idx)


def test_edca_amount_step_rule():
    assert edca.edca_amount(-0.05, 100, 50) == 150
    assert edca.edca_amount(0.03, 100, 50) == 50
    assert edca.edca_amount(0.0, 100, 50) == 100
    assert edca.edca_amount(0.03, 100, 150) == 0  # floor at 0
    assert edca.edca_amount(-0.03, 100, 150, cap=200) == 200
    with pytest.raises(ValueError):
        edca.edca_amount(0.1, -1, 5)


def test_monthly_returns_use_month_end_closes():
    s = pd.Series([100, 101, 110, 99], index=pd.to_datetime(
        ["2024-01-30", "2024-01-31", "2024-02-29", "2024-03-29"]))  # fmt: skip
    r = edca.monthly_returns(s)
    assert list(np.round(r.to_numpy(), 4)) == [round(110 / 101 - 1, 4), round(99 / 110 - 1, 4)]


def test_plan_amounts_ignore_the_month_in_progress():
    idx = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-28", "2024-04-03"])
    down = pd.Series([100, 90, 80, 85], index=idx)  # March (completed) fell
    up = pd.Series([100, 110, 120, 100], index=idx)  # March rose; April unfinished
    out = edca.plan_amounts({"DOWN": down, "UP": up}, {"DOWN": 1, "UP": 1}, 200, 100)
    assert out.loc["DOWN", "month"] == "2024-03" and out.loc["DOWN", "amount"] == 150
    assert out.loc["UP", "amount"] == 50
    assert out["base"].sum() == pytest.approx(200)


def test_irr_of_known_flows():
    # put in 100, get 112.68 back 12 months later: ~12.68% a year
    flows = np.zeros(13)
    flows[0], flows[-1] = -100, 112.68
    assert edca._irr_annual(flows) == pytest.approx(0.1268, abs=1e-3)


def test_replay_edca_buys_more_after_down_months():
    s = _daily([100, 80, 100, 80, 100, 80, 100])
    rp = edca.replay(s, base=100, step=50)
    assert rp.loc["dca", "months"] == rp.loc["edca", "months"] == 6
    assert rp.loc["dca", "invested"] == 600
    # after each down month EDCA put 150 in at 80; after each up month 50 at 100
    assert rp.loc["edca", "value_per_dollar"] > rp.loc["dca", "value_per_dollar"]


def test_replay_needs_history():
    with pytest.raises(ValueError):
        edca.replay(_daily([100, 101]), 100, 50)


# ------------------------------------------------------------------ the monthly system
PLAN_YAML = """\
confirmed: true
base_usd: 300
step_usd: 150
cap_multiple: 2
on_blocked: hold
funds:
- {ticker: aaa, weight: 50}
- {ticker: bbb, weight: 50}
"""


def _plan(tmp_path, body=PLAN_YAML):
    f = tmp_path / "edca.yaml"
    f.write_text(body)
    return edca.load_plan(f)


def test_load_plan_reads_the_owner_numbers(tmp_path):
    p = _plan(tmp_path)
    assert (p.base, p.step, p.floor, p.cap_multiple) == (300.0, 150.0, 0.0, 2.0)
    assert p.currency == "USD"  # base_usd / step_usd are the older spelling of base / step
    assert p.on_blocked == "hold" and p.confirmed is True
    assert p.funds == {"AAA": 50.0, "BBB": 50.0}


def test_a_plan_is_unconfirmed_until_the_owner_says_so(tmp_path):
    assert _plan(tmp_path, "base_usd: 300\nstep_usd: 150\n").confirmed is False


@pytest.mark.parametrize(
    "body",
    [
        "step_usd: 150\n",  # no base
        "base_usd: -1\nstep_usd: 150\n",
        "base_usd: 300\nstep_usd: abc\n",
        "base_usd: 300\nstep_usd: 150\non_blocked: maybe\n",
        "base_usd: 300\nstep_usd: 150\ncap_multiple: 0\n",
        "base_usd: 300\nstep_usd: 150\nfunds:\n- {ticker: AAA, weight: 0}\n",
        "base_usd: 300\nstep_usd: 150\nfunds:\n- {ticker: AAA, weight: 1}\n- {ticker: aaa, weight: 1}\n",
        "base_usd: 300\nstep_usd: 150\nfunds:\n- {ticker: CASH, weight: 1}\n",
        "base_usd: 300\nstep_usd: 150\nsurprise: 1\n",
    ],
)
def test_load_plan_rejects_malformed_files(tmp_path, body):
    with pytest.raises(ValueError):
        _plan(tmp_path, body)


CYCLE_YAML = (
    PLAN_YAML
    + """\
reserve_start_usd: 1500
take_profit: {when: close_above_sma200_pct, level: 0.5, sell_fraction: 0.25}
deploy: {when: drawdown_from_high_pct, level: 0.35, fraction: 0.5}
replay_proxy: soxx
"""
)


def test_load_plan_reads_the_cycle_blocks(tmp_path):
    p = _plan(tmp_path, CYCLE_YAML)
    assert p.reserve_start_usd == 1500.0 and p.replay_proxy == "SOXX"
    assert p.take_profit == edca.TakeProfit(level=0.5, sell_fraction=0.25)
    assert p.deploy == edca.Deploy(level=0.35, fraction=0.5)


def test_cycle_blocks_left_out_or_blank_are_not_set(tmp_path):
    p = _plan(tmp_path)
    assert (p.take_profit, p.deploy, p.reserve_start_usd, p.replay_proxy) == (
        None,
        None,
        None,
        None,
    )
    blank = (
        PLAN_YAML
        + "take_profit: {when: close_above_sma200_pct, level: null, sell_fraction: null}\n"
    )
    assert _plan(tmp_path, blank).take_profit is None


@pytest.mark.parametrize(
    "extra",
    [
        "take_profit: {level: 0.5}\n",
        "take_profit: {level: 0.5, sell_fraction: 1.5}\n",
        "take_profit: {level: 0, sell_fraction: 0.2}\n",
        "take_profit: {when: close_above_sma50, level: 0.5, sell_fraction: 0.2}\n",
        "deploy: {level: 0.35, fraction: 0}\n",
        "deploy: {level: 35, fraction: 0.5}\n",
        "reserve_start_usd: -1\n",
    ],
)
def test_load_plan_rejects_a_half_set_or_out_of_range_cycle(tmp_path, extra):
    with pytest.raises(ValueError):
        _plan(tmp_path, PLAN_YAML + extra)


def test_a_plan_without_funds_follows_the_target_weights(tmp_path):
    follows = _plan(tmp_path, "base_usd: 300\nstep_usd: 150\n")
    assert follows.funds is None
    assert edca.plan_weights(follows, {"IBB": 35.0, "SKYY": 35.0}) == {"IBB": 35.0, "SKYY": 35.0}
    assert edca.plan_weights(_plan(tmp_path), {"IBB": 35.0}) == {"AAA": 50.0, "BBB": 50.0}
    with pytest.raises(ValueError, match="no funds"):
        edca.plan_weights(follows, {})


def test_buy_status_follows_the_review_action():
    rows = {
        "AAA": {"action": "HOLD", "why": ""},
        "BBB": {"action": "WAIT", "why": "waiting: close_above 155.76 (now -1.0%)"},
        "CCC": {"action": "SELL", "why": "gate_fail_trend"},
        "DDD": {"action": "ADD", "why": ""},
        "EEE": {"action": "FROZEN", "why": "frozen"},
        "FFF": {"action": "TRIM", "why": ""},
    }
    assert edca.buy_status(rows, "AAA") == (True, "ok")
    assert edca.buy_status(rows, "DDD") == (True, "ok")
    assert edca.buy_status(rows, "BBB") == (False, "WAIT: waiting: close_above 155.76 (now -1.0%)")
    assert edca.buy_status(rows, "CCC") == (False, "SELL: gate_fail_trend")
    assert edca.buy_status(rows, "EEE") == (False, "FROZEN: frozen")
    assert edca.buy_status(rows, "FFF") == (False, "TRIM: above its target")
    assert edca.buy_status(rows, "ZZZ") == (False, "not in the review: neither held nor targeted")
    assert edca.buy_status(None, "AAA") == (False, "no review to follow")


def _two_funds():
    """October is the last completed month: AAA fell 10%, BBB rose 10%; November has begun."""
    idx = pd.to_datetime(["2026-08-31", "2026-09-30", "2026-10-30", "2026-11-03"])
    return {
        "AAA": pd.Series([100.0, 100.0, 90.0, 92.0], index=idx),
        "BBB": pd.Series([50.0, 50.0, 55.0, 54.0], index=idx),
    }


_REVIEW = {"AAA": {"action": "HOLD", "why": ""}, "BBB": {"action": "WAIT", "why": "waiting"}}


def test_monthly_plan_applies_the_rule_then_the_review(tmp_path):
    plan = _plan(tmp_path)
    out = edca.monthly_plan(plan, plan.funds, _two_funds(), _REVIEW)
    a, b = out.loc["AAA"], out.loc["BBB"]
    assert a["buy_month"] == "2026-11" and a["signal_month"] == "2026-10"
    assert a["signal_return"] == pytest.approx(-0.10) and a["rule_amount"] == 225.0  # 150 + 75
    assert (a["status"], a["invest_now"], a["held_back"]) == ("ok", 225.0, 0.0)
    assert a["price"] == 92.0 and a["est_shares"] == pytest.approx(225 / 92)
    assert b["rule_amount"] == 75.0  # 150 - 75 after an up month
    assert (b["status"], b["invest_now"], b["held_back"]) == ("WAIT: waiting", 0.0, 75.0)
    assert b["est_shares"] == 0.0


def test_on_blocked_buy_invests_whatever_the_review_says(tmp_path):
    plan = _plan(tmp_path, PLAN_YAML.replace("on_blocked: hold", "on_blocked: buy"))
    b = edca.monthly_plan(plan, plan.funds, _two_funds(), _REVIEW).loc["BBB"]
    assert b["invest_now"] == 75.0 and b["held_back"] == 0.0
    assert b["status"] == "review ignored (WAIT: waiting)"


def test_a_fund_without_two_completed_months_gets_no_amount(tmp_path):
    plan = _plan(tmp_path)
    closes = _two_funds()
    closes["BBB"] = closes["BBB"].iloc[-2:]  # listed last month
    b = edca.monthly_plan(plan, plan.funds, closes, {"BBB": {"action": "HOLD", "why": ""}}).loc[
        "BBB"
    ]
    assert b["status"] == "no signal: fewer_than_two_completed_months" and b["invest_now"] == 0.0


def test_ledger_keeps_one_block_per_month_and_a_rerun_keeps_what_the_owner_wrote(tmp_path):
    plan = _plan(tmp_path)
    rows = edca.monthly_plan(plan, plan.funds, _two_funds(), _REVIEW)
    path = tmp_path / "ledger.csv"
    edca.upsert_ledger(path, rows, computed_on="2026-11-03")
    led = pd.read_csv(path)
    assert list(led.columns) == edca.LEDGER_COLS and list(led["buy_month"]) == ["2026-11"] * 2

    # the owner types what was actually bought into the csv
    led["note"] = led["note"].astype(object)
    led.loc[led["ticker"] == "AAA", "actual_usd"] = 200.0
    led.loc[led["ticker"] == "AAA", "note"] = "filled 11-04"
    led.to_csv(path, index=False)
    again = rows.copy()
    again.loc["AAA", "rule_amount"] = 999.0
    edca.upsert_ledger(path, again, computed_on="2026-11-10")
    led = pd.read_csv(path)
    a = led[led["ticker"] == "AAA"].iloc[0]
    assert len(led) == 2 and a["rule_amount"] == 999.0 and a["computed_on"] == "2026-11-10"
    assert a["actual_usd"] == 200.0 and a["note"] == "filled 11-04"


def test_a_new_month_is_appended_and_earlier_months_are_untouched(tmp_path):
    plan = _plan(tmp_path)
    rows = edca.monthly_plan(plan, plan.funds, _two_funds(), _REVIEW)
    path = tmp_path / "ledger.csv"
    edca.upsert_ledger(path, rows, computed_on="2026-11-03")
    december = rows.assign(buy_month="2026-12", rule_amount=1.0)
    edca.upsert_ledger(path, december, computed_on="2026-12-01")
    led = pd.read_csv(path)
    assert list(led["buy_month"]) == ["2026-11", "2026-11", "2026-12", "2026-12"]
    assert list(led.loc[led["buy_month"] == "2026-11", "rule_amount"]) == [225.0, 75.0]


def test_reserve_adds_up_what_the_rule_held_back(tmp_path):
    plan = _plan(tmp_path)
    rows = edca.monthly_plan(plan, plan.funds, _two_funds(), _REVIEW)
    path = tmp_path / "ledger.csv"
    edca.upsert_ledger(path, rows, computed_on="2026-11-03")
    edca.upsert_ledger(path, rows.assign(buy_month="2026-12"), computed_on="2026-12-01")
    assert edca.reserve(pd.read_csv(path)) == {"BBB": 150.0}
    assert edca.reserve(pd.DataFrame(columns=edca.LEDGER_COLS)) == {}


def _rows(*specs, buy_month="2026-11"):
    """Ledger-shaped rows from (ticker, kind, reserve_flow_usd); everything else zero / blank."""
    cols = [c for c in edca.LEDGER_COLS if c not in ("computed_on", "ticker", *edca.OWNER_COLS)]
    out = []
    for ticker, kind, flow in specs:
        row = dict.fromkeys(cols, 0.0)
        row.update(buy_month=buy_month, kind=kind, reserve_flow_usd=flow, status="ok")
        row.update(signal_month="2026-10", currency="USD", ticker=ticker)
        out.append(row)
    return pd.DataFrame(out).set_index("ticker")


def test_ledger_key_is_month_ticker_kind(tmp_path):
    path = tmp_path / "ledger.csv"
    rows = _rows(("AAA", "buy", 150.0), ("AAA", "take_profit", 399.4))
    edca.upsert_ledger(path, rows, "2026-11-03")
    led = pd.read_csv(path)
    assert list(led.columns) == edca.LEDGER_COLS
    assert list(zip(led["ticker"], led["kind"], strict=True)) == [
        ("AAA", "buy"),
        ("AAA", "take_profit"),
    ]


def test_a_rerun_drops_rows_that_no_longer_happen_unless_the_owner_filled_them(tmp_path):
    path = tmp_path / "ledger.csv"
    first = _rows(("AAA", "buy", 0.0), ("AAA", "take_profit", 400.0), ("OLD", "buy", 0.0))
    edca.upsert_ledger(path, first, "2026-11-03")
    led = pd.read_csv(path)
    led.loc[led["kind"] == "take_profit", "actual_usd"] = 390.0
    led.to_csv(path, index=False)
    edca.upsert_ledger(path, _rows(("AAA", "buy", 0.0)), "2026-11-10")
    led = pd.read_csv(path)
    assert list(zip(led["ticker"], led["kind"], strict=True)) == [
        ("AAA", "buy"),
        ("AAA", "take_profit"),
    ]
    assert edca.reserve_balance(led, 100.0) == (490.0, 0)


def test_a_ledger_from_before_kinds_reads_as_buy_rows(tmp_path):
    path = tmp_path / "ledger.csv"
    path.write_text(
        "buy_month,computed_on,ticker,weight,signal_month,signal_return,currency,base,rule_amount,"
        "status,invest_now,held_back,fx_per_usd,price,est_shares,actual_usd,note\n"
        "2026-11,2026-11-14,IBB,0.35,2026-10,0.033629,THB,2625.0,1750.0,WAIT: waiting,0.0,1750.0,"
        "33.85,212.5,0.0,,\n"
        "2026-10,2026-10-02,IBB,0.35,2026-09,0.01,THB,2625.0,1750.0,ok,1750.0,0.0,33.9,200.0,0.25,51.6,\n"
    )
    edca.upsert_ledger(path, _rows(("AIS", "buy", 0.0)), "2026-11-15")
    led = pd.read_csv(path)
    assert list(led.columns) == edca.LEDGER_COLS
    assert list(zip(led["buy_month"], led["ticker"], led["kind"], strict=True)) == [
        ("2026-10", "IBB", "buy"),
        ("2026-11", "AIS", "buy"),
    ]
    assert led.loc[0, "actual_usd"] == 51.6


def test_reserve_balance_counts_what_the_owner_typed_first():
    led = pd.DataFrame(
        {
            "buy_month": ["2026-11", "2026-12", "2026-12"],
            "ticker": ["AIS"] * 3,
            "kind": ["take_profit", "deploy", "buy"],
            "reserve_flow_usd": [400.0, -300.0, 0.0],
            "actual_usd": [390.0, np.nan, 250.0],
        }
    )
    assert edca.reserve_balance(led, 1000.0) == (1090.0, 1)
    assert edca.reserve_balance(led, 1000.0, before_month="2026-12") == (1390.0, 0)
    assert edca.reserve_balance(led.iloc[0:0], None) == (0.0, 0)


def test_report_totals_the_month_and_flags_an_unconfirmed_plan(tmp_path):
    plan = _plan(tmp_path)
    rows = edca.monthly_plan(plan, plan.funds, _two_funds(), _REVIEW)
    md = edca.edca_md(rows, plan, {"BBB": 75.0}, review_date="2026-11-03")
    assert "ลงทุนเดือนนี้ตามกฎ: 225.00" in md and "พักไว้เดือนนี้: 75.00" in md
    assert "| AAA |" in md and "ยังไม่ได้ยืนยัน" not in md
    draft = _plan(tmp_path, PLAN_YAML.replace("confirmed: true", "confirmed: false"))
    assert "ยังไม่ได้ยืนยัน" in edca.edca_md(rows, draft, {}, review_date=None)


def _system_files(tmp_path):
    import json

    plan = tmp_path / "edca.yaml"
    plan.write_text(PLAN_YAML)
    decisions = tmp_path / "review_decisions.json"
    decisions.write_text(json.dumps({"price_date": "2026-11-03", "rows": _REVIEW}))
    return plan, decisions


def test_main_writes_this_months_report_and_ledger(tmp_path, monkeypatch):
    plan, decisions = _system_files(tmp_path)
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: _two_funds())
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    ledger, stem = tmp_path / "ledger.csv", tmp_path / "out" / "edca"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(ledger)]
    assert edca.main([*args, "--stem", str(stem)]) == 0
    md = stem.with_suffix(".md").read_text()
    assert "2026-11" in md and "| BBB |" in md and "review ณ ราคา 2026-11-03" in md
    led = pd.read_csv(ledger)
    assert list(led["ticker"]) == ["AAA", "BBB"] and led["invest_now"].sum() == 225.0


def test_main_without_a_review_file_holds_everything_back_and_says_so(tmp_path, monkeypatch):
    plan, decisions = _system_files(tmp_path)
    decisions.unlink()
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: _two_funds())
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    stem = tmp_path / "out" / "edca"
    args = [
        "--config",
        str(plan),
        "--decisions",
        str(decisions),
        "--ledger",
        str(tmp_path / "l.csv"),
    ]
    assert edca.main([*args, "--stem", str(stem)]) == 0
    md = stem.with_suffix(".md").read_text()
    assert "no review to follow" in md and "ลงทุนเดือนนี้ตามกฎ: 0.00" in md


def test_main_keeps_the_one_off_calculator(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: _two_funds())
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    assert edca.main(["--plan", "AAA=1,BBB=1", "--base", "300", "--step", "150"]) == 0
    out = capsys.readouterr().out
    assert "EDCA amounts" in out and "Total this month: 300.00" in out


def test_real_edca_plan_loads_and_names_its_funds():
    import review

    plan = edca.load_plan()  # structure only: the owner edits the values
    targets = {r.ticker: r.weight for r in review.load_target().rows if r.weight is not None}
    weights = edca.plan_weights(plan, targets)
    assert weights and all(w > 0 for w in weights.values())
    assert plan.on_blocked in edca.BLOCKED_POLICIES and plan.base >= plan.step >= 0
    assert len(plan.currency) == 3


def test_todays_unfinished_bar_is_not_a_close():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    closes = _two_funds()  # last bar 2026-11-03
    ny = ZoneInfo("America/New_York")
    during = edca.completed(closes, datetime(2026, 11, 3, 11, 0, tzinfo=ny))
    assert during["AAA"].index[-1] == pd.Timestamp("2026-10-30") and len(during["BBB"]) == 3
    after = edca.completed(closes, datetime(2026, 11, 3, 17, 0, tzinfo=ny))
    assert after["AAA"].index[-1] == pd.Timestamp("2026-11-03")


def test_report_says_which_close_the_prices_are(tmp_path):
    plan = _plan(tmp_path)
    rows = edca.monthly_plan(plan, plan.funds, _two_funds(), _REVIEW)
    md = edca.edca_md(rows, plan, {}, review_date="2026-11-03", price_date="2026-11-03")
    assert "ราคาปิด ณ 2026-11-03" in md


def test_ledger_rounds_money_to_cents_and_keeps_prices_readable(tmp_path):
    plan = _plan(tmp_path)
    closes = _two_funds()
    closes["AAA"] = closes["AAA"] * 1.000000123  # float noise like a float32 cache
    rows = edca.monthly_plan(plan, plan.funds, closes, _REVIEW)
    path = tmp_path / "ledger.csv"
    edca.upsert_ledger(path, rows, computed_on="2026-11-03")
    text = path.read_text()
    assert "92.0000113" not in text and ",92.0," in text
    assert pd.read_csv(path).loc[0, "est_shares"] == round(225 / (92 * 1.000000123), 4)


def test_an_unconfirmed_plan_writes_the_report_but_never_the_ledger(tmp_path, monkeypatch):
    plan, decisions = _system_files(tmp_path)
    plan.write_text(PLAN_YAML.replace("confirmed: true", "confirmed: false"))
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: _two_funds())
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    ledger, stem = tmp_path / "ledger.csv", tmp_path / "out" / "edca"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(ledger)]
    assert edca.main([*args, "--stem", str(stem)]) == 0
    md = stem.with_suffix(".md").read_text()
    assert not ledger.exists()  # example numbers are not a record
    assert "ยังไม่ได้ยืนยัน" in md and "ไม่บันทึกลง ledger" in md


def test_a_month_that_has_ended_counts_even_before_the_next_month_has_a_bar(tmp_path):
    """Run on the 1st at a weekend: October is over although no November bar exists yet."""
    plan = _plan(tmp_path)
    closes = {t: c.iloc[:-1] for t, c in _two_funds().items()}  # data ends 2026-10-30
    out = edca.monthly_plan(plan, plan.funds, closes, _REVIEW, today="2026-11-01")
    assert out.loc["AAA", "signal_month"] == "2026-10" and out.loc["AAA", "buy_month"] == "2026-11"
    assert out.loc["AAA", "rule_amount"] == 225.0
    # without a date the bars decide, as before: October looks unfinished
    bars_only = edca.monthly_plan(plan, plan.funds, closes, _REVIEW)
    assert bars_only.loc["AAA", "signal_month"] == "2026-09"


def test_today_inside_the_month_of_the_last_bar_changes_nothing(tmp_path):
    plan = _plan(tmp_path)
    out = edca.monthly_plan(plan, plan.funds, _two_funds(), _REVIEW, today="2026-11-20")
    assert out.loc["AAA", "signal_month"] == "2026-10" and out.loc["AAA", "buy_month"] == "2026-11"


# ------------------------------------------------------------------ a range, a currency, a budget
RANGE_YAML = """\
confirmed: true
currency: thb
monthly_range: [5000, 10000]
funds:
- {ticker: AAA, weight: 50}
- {ticker: BBB, weight: 50}
"""


def test_a_monthly_range_is_the_rule_spelled_as_least_and_most(tmp_path):
    p = _plan(tmp_path, RANGE_YAML)
    assert (p.base, p.step, p.currency) == (7500.0, 2500.0, "THB")


@pytest.mark.parametrize(
    "body",
    [
        "monthly_range: [5000, 10000]\nbase: 7500\n",  # two ways of saying it at once
        "monthly_range: [10000, 5000]\n",
        "monthly_range: [5000]\n",
        "monthly_range: [-1, 5]\n",
        "base: 300\nstep: 400\n",  # an up month would ask for a negative amount
        "base: 300\nstep: 150\ncurrency: baht\n",
        "base: 300\nbase_usd: 300\nstep: 150\n",
    ],
)
def test_load_plan_rejects_a_muddled_amount(tmp_path, body):
    with pytest.raises(ValueError):
        _plan(tmp_path, body)


def _all(direction: float):
    idx = pd.to_datetime(["2026-08-31", "2026-09-30", "2026-10-30", "2026-11-03"])
    last = 100.0 * (1 + direction)
    return {t: pd.Series([100.0, 100.0, last, last], index=idx) for t in ("AAA", "BBB")}


def test_the_months_total_stays_inside_the_range(tmp_path):
    plan = _plan(tmp_path, RANGE_YAML)
    ok = {t: {"action": "HOLD", "why": ""} for t in ("AAA", "BBB")}
    after_falls = edca.monthly_plan(plan, plan.funds, _all(-0.1), ok)
    after_rises = edca.monthly_plan(plan, plan.funds, _all(+0.1), ok)
    assert after_falls["invest_now"].sum() == 10000.0 and after_rises["invest_now"].sum() == 5000.0


def test_shares_are_estimated_through_the_exchange_rate(tmp_path):
    plan = _plan(tmp_path, RANGE_YAML)
    ok = {t: {"action": "HOLD", "why": ""} for t in ("AAA", "BBB")}
    row = edca.monthly_plan(plan, plan.funds, _all(-0.1), ok, fx_per_usd=33.0).loc["AAA"]
    assert (row["currency"], row["fx_per_usd"]) == ("THB", 33.0)
    assert row["invest_now"] == 5000.0 and row["est_shares"] == pytest.approx(5000 / 33 / 90)


def test_a_budget_below_the_rules_total_scales_every_fund_alike(tmp_path):
    plan = _plan(tmp_path)  # rule: AAA 225, BBB 75
    ok = {t: {"action": "HOLD", "why": ""} for t in ("AAA", "BBB")}
    tight = edca.monthly_plan(plan, plan.funds, _two_funds(), ok, budget=150.0)
    assert list(tight["rule_amount"]) == [112.5, 37.5] and tight["invest_now"].sum() == 150.0
    roomy = edca.monthly_plan(plan, plan.funds, _two_funds(), ok, budget=1000.0)
    assert list(roomy["rule_amount"]) == [225.0, 75.0]  # a budget never adds money


def test_report_names_the_currency_the_rate_and_a_budget_cut(tmp_path):
    plan = _plan(tmp_path, RANGE_YAML)
    ok = {t: {"action": "HOLD", "why": ""} for t in ("AAA", "BBB")}
    rows = edca.monthly_plan(plan, plan.funds, _all(-0.1), ok, fx_per_usd=33.0, budget=8000.0)
    md = edca.edca_md(rows, plan, {}, review_date="2026-11-03", budget=8000.0)
    assert "THB" in md and "33.00 THB ต่อ 1 USD" in md
    assert "งบเดือนนี้ 8,000.00" in md and "ลงทุนเดือนนี้ตามกฎ: 8,000.00 THB" in md


def test_main_takes_this_months_budget(tmp_path, monkeypatch):
    plan, decisions = _system_files(tmp_path)
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: _two_funds())
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    stem = tmp_path / "out" / "edca"
    args = [
        "--config",
        str(plan),
        "--decisions",
        str(decisions),
        "--ledger",
        str(tmp_path / "l.csv"),
    ]
    args += ["--stem", str(stem), "--budget", "150"]
    assert edca.main(args) == 0
    led = pd.read_csv(tmp_path / "l.csv")
    assert led["rule_amount"].sum() == 150.0 and list(led["currency"]) == ["USD", "USD"]


# ------------------------------------------------------------------ found by an independent review
def test_a_budget_of_zero_invests_nothing(tmp_path):
    plan = _plan(tmp_path)
    ok = {t: {"action": "HOLD", "why": ""} for t in ("AAA", "BBB")}
    out = edca.monthly_plan(plan, plan.funds, _two_funds(), ok, budget=0.0)
    assert out["rule_amount"].sum() == 0.0 and out["invest_now"].sum() == 0.0


def test_main_refuses_a_negative_budget(tmp_path, monkeypatch, capsys):
    plan, decisions = _system_files(tmp_path)
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: _two_funds())
    args = [
        "--config",
        str(plan),
        "--decisions",
        str(decisions),
        "--ledger",
        str(tmp_path / "l.csv"),
    ]
    assert edca.main([*args, "--stem", str(tmp_path / "o"), "--budget", "-5"]) == 1
    assert "budget" in capsys.readouterr().err and not (tmp_path / "l.csv").exists()


def test_without_an_exchange_rate_shares_are_left_blank_not_guessed(tmp_path):
    plan = _plan(tmp_path, RANGE_YAML)  # THB
    ok = {t: {"action": "HOLD", "why": ""} for t in ("AAA", "BBB")}
    rows = edca.monthly_plan(plan, plan.funds, _all(-0.1), ok, fx_per_usd=None)
    assert rows["invest_now"].sum() == 10000.0  # the amounts do not need the rate
    assert rows["est_shares"].isna().all() and rows["fx_per_usd"].isna().all()
    md = edca.edca_md(rows, plan, {}, review_date="2026-11-03")
    assert "ไม่มีอัตราแลกเปลี่ยน" in md and "1.00 THB" not in md


def test_a_point_in_time_run_never_writes_the_ledger_and_ignores_a_later_review(
    tmp_path, monkeypatch
):
    plan, decisions = _system_files(tmp_path)  # the review there is dated 2026-11-03
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: _two_funds())
    ledger, stem = tmp_path / "ledger.csv", tmp_path / "out" / "edca"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(ledger)]
    assert edca.main([*args, "--stem", str(stem), "--as-of", "2026-10-31"]) == 0
    md = stem.with_suffix(".md").read_text()
    assert not ledger.exists()  # a replayed month is not a record of what was planned then
    assert "no review to follow" in md  # a review made after that date is not evidence for it
    assert "point-in-time" in md

    assert edca.main([*args, "--stem", str(stem), "--as-of", "2026-11-03"]) == 0
    assert "review ณ ราคา 2026-11-03" in stem.with_suffix(".md").read_text() and not ledger.exists()


def test_the_one_off_calculator_counts_a_finished_month_like_the_monthly_run(monkeypatch, capsys):
    ended = {t: c.iloc[:-1] for t, c in _two_funds().items()}  # data ends 2026-10-30
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: ended)
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-01")
    assert edca.main(["--plan", "AAA=1,BBB=1", "--base", "300", "--step", "150"]) == 0
    out = capsys.readouterr().out
    assert "2026-10" in out and "2026-09" not in out


def test_main_budgets_the_targets_the_review_it_runs_leaves_behind(tmp_path, monkeypatch):
    """review's auto_select may rewrite target.yaml: EDCA must read the targets after it."""
    import json

    import review

    plan = tmp_path / "edca.yaml"
    plan.write_text("confirmed: false\nbase_usd: 300\nstep_usd: 150\n")  # follows target.yaml
    targets = {"OLD": 100.0}

    def fake_review(argv):
        targets.clear()
        targets.update({"AAA": 50.0, "BBB": 50.0})  # the swap the review just wrote
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "review_decisions.json").write_text(
            json.dumps({"price_date": "2026-11-03", "rows": _REVIEW})
        )
        return 0

    monkeypatch.setattr(edca, "_ROOT", tmp_path)
    monkeypatch.setattr(edca, "_target_weights", lambda: dict(targets))
    monkeypatch.setattr(review, "main", fake_review)
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: _two_funds())
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    stem = tmp_path / "out" / "edca"
    args = ["--config", str(plan), "--ledger", str(tmp_path / "l.csv"), "--stem", str(stem)]
    assert edca.main(args) == 0
    md = stem.with_suffix(".md").read_text()
    assert "| AAA |" in md and "| BBB |" in md and "| OLD |" not in md


# ------------------------------------------------------------------ the take-profit cycle
ONE_FUND_YAML = """\
confirmed: true
base: 300
step: 150
on_blocked: buy
funds:
- {ticker: AAA, weight: 100}
"""
TP = "take_profit: {level: 0.4, sell_fraction: 0.25}\n"
DEP = "deploy: {level: 0.35, fraction: 0.5}\n"
_HOLD = {"AAA": {"action": "HOLD", "why": ""}}


def _tp_closes():
    """Flat 100, then October at 160: an up month ~50% above SMA200; Nov 3 at 160."""
    s = pd.Series(100.0, index=pd.bdate_range("2025-09-01", "2026-11-03"))
    s[s.index >= "2026-10-01"] = 160.0
    return s


def _dip_closes():
    """High 200 in August, September 150, October 120: a down month, -40% from the high."""
    s = pd.Series(100.0, index=pd.bdate_range("2025-09-01", "2026-11-03"))
    s[s.index >= "2026-08-01"] = 200.0
    s[s.index >= "2026-09-01"] = 150.0
    s[s.index >= "2026-10-01"] = 120.0
    return s


def _kind(out, kind):
    return out[out["kind"] == kind].iloc[0]


def test_take_profit_month_sells_and_sends_the_buy_to_the_reserve(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0,
        shares={"AAA": 10.0}, reserve_before_usd=100.0,
    )  # fmt: skip
    buy, tp = _kind(out, "to_reserve"), _kind(out, "take_profit")
    proceeds = 2.5 * 160.0 * (1 - edca.FEE_PER_SIDE)
    assert (buy["invest_now"], buy["reserve_flow_usd"]) == (0.0, 150.0)
    assert buy["status"] == "to reserve: take-profit month"
    assert tp["est_shares"] == -2.5 and tp["reserve_flow_usd"] == pytest.approx(proceeds)
    assert tp["reserve_usd"] == pytest.approx(100.0 + 150.0 + proceeds)


def test_take_profit_without_shares_sells_nothing_and_still_buys(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0, shares={}
    )
    assert _kind(out, "buy")["invest_now"] == 150.0
    assert _kind(out, "take_profit")["status"] == "take-profit signal, 0 shares held: nothing sold"


def test_take_profit_month_without_a_rate_holds_the_buy_back(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML.replace("base: 300", "currency: THB\nbase: 300") + TP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", None, shares={"AAA": 10.0}
    )
    buy = _kind(out, "to_reserve")
    assert (buy["held_back"], buy["reserve_flow_usd"]) == (150.0, 0.0)
    assert buy["status"] == "take-profit month; no exchange rate: held back"


def test_deploy_spends_a_fraction_of_the_reserve_and_a_budget_does_not_cut_it(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + DEP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _dip_closes()}, _HOLD, "2026-11-03", 1.0,
        budget=0, shares={"AAA": 10.0}, reserve_before_usd=1000.0,
    )  # fmt: skip
    buy, dep = _kind(out, "buy"), _kind(out, "deploy")
    assert buy["invest_now"] == 0.0
    assert dep["reserve_flow_usd"] == -500.0 and dep["est_shares"] == pytest.approx(500 / 120)
    assert dep["reserve_usd"] == 500.0


def test_deploy_with_an_empty_or_negative_reserve_spends_nothing(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + DEP)
    for before in (0.0, -20.0):
        out = edca.monthly_plan(
            plan, plan.funds, {"AAA": _dip_closes()}, _HOLD, "2026-11-03", 1.0,
            reserve_before_usd=before,
        )  # fmt: skip
        dep = _kind(out, "deploy")
        assert dep["reserve_flow_usd"] == 0.0 and dep["status"] == "deploy signal, reserve empty"


def test_deploy_follows_on_blocked_hold(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML.replace("on_blocked: buy", "on_blocked: hold") + DEP)
    wait = {"AAA": {"action": "WAIT", "why": "waiting"}}
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _dip_closes()}, wait, "2026-11-03", 1.0,
        reserve_before_usd=1000.0,
    )  # fmt: skip
    dep = _kind(out, "deploy")
    assert dep["reserve_flow_usd"] == 0.0
    assert dep["status"] == "deploy signal; review blocks: WAIT: waiting"


def test_take_profit_wins_when_both_fire(tmp_path, monkeypatch):
    sig = edca_rules.MonthEndSignal(
        pd.Timestamp("2026-10-30"), 160.0, 100.0, 300.0, 0.6, -0.47, None
    )
    monkeypatch.setattr(edca_rules, "month_end_signal", lambda *a, **k: sig)
    plan = _plan(tmp_path, ONE_FUND_YAML + TP + DEP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0,
        shares={"AAA": 10.0}, reserve_before_usd=1000.0,
    )  # fmt: skip
    assert list(out["kind"]) == ["to_reserve", "take_profit"]


def test_short_history_skips_the_cycle_but_still_buys(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP + DEP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes().loc["2026-03-01":]}, _HOLD, "2026-11-03", 1.0,
        shares={"AAA": 10.0},
    )  # fmt: skip
    assert list(out["kind"]) == ["buy"] and out.iloc[0]["invest_now"] == 150.0
    assert out.iloc[0]["status"].endswith("(cycle skipped: fewer_than_200_bars)")


def test_without_cycle_blocks_the_reserve_just_carries_through(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0, reserve_before_usd=42.0
    )
    assert list(out["kind"]) == ["buy"] and out.iloc[0]["status"] == "ok"
    assert (out.iloc[0]["reserve_flow_usd"], out.iloc[0]["reserve_usd"]) == (0.0, 42.0)


def test_holdings_warnings_name_a_stale_or_overtaken_file():
    led = pd.DataFrame(
        {"buy_month": ["2026-12"], "computed_on": ["2026-12-02"], "actual_usd": [300.0]}
    )
    doc = {"as_of": "2026-11-02", "holdings": [{"ticker": "AAA", "shares": 10.0}]}
    w = edca.holdings_warnings(doc, "2026-12-03", led, 7)
    rerun = pd.DataFrame(
        {"buy_month": ["2026-11"], "computed_on": ["2026-11-20"], "actual_usd": [300.0]}
    )
    fresh = {**doc, "as_of": "2026-11-18"}
    assert edca.holdings_warnings(fresh, "2026-11-20", rerun, 7) == []  # a rerun is not a fill
    assert any("เก่ากว่า" in x for x in w) and any("อัปเดต shares" in x for x in w)
    assert edca.holdings_warnings({}, "2026-11-28", led.iloc[0:0], 7) == [
        "ไม่มี config/holdings.yaml: ถือว่าไม่มีหุ้น ขายทำกำไรไม่ได้"
    ]
    assert edca.held_shares(doc, "AAA") == 10.0 and edca.held_shares(doc, "ZZZ") == 0.0


def test_main_reads_shares_and_the_reserve_and_writes_cycle_rows(tmp_path, monkeypatch):
    import json

    plan = tmp_path / "edca.yaml"
    plan.write_text(ONE_FUND_YAML + "reserve_start_usd: 100\n" + TP)
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps({"price_date": "2026-11-03", "rows": _HOLD}))
    seen = {}

    def fake_closes(tickers, period, as_of):
        seen["period"] = period
        return {"AAA": _tp_closes()}

    holdings = {"as_of": "2026-11-02", "holdings": [{"ticker": "AAA", "shares": 10.0}]}
    monkeypatch.setattr(edca, "_closes", fake_closes)
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    monkeypatch.setattr(edca, "_holdings", lambda: holdings)
    monkeypatch.setattr(edca, "_max_holdings_age_days", lambda: 7)
    ledger = tmp_path / "ledger.csv"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(ledger)]
    assert edca.main([*args, "--stem", str(tmp_path / "e")]) == 0
    led = pd.read_csv(ledger)
    assert seen["period"] == "2y" and list(led["kind"]) == ["to_reserve", "take_profit"]
    expected = 100 + 150 + 2.5 * 160 * (1 - edca.FEE_PER_SIDE)
    assert led["reserve_usd"].iloc[-1] == pytest.approx(expected, abs=0.01)


def test_report_shows_the_cycle_levels_and_the_reserve(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP + DEP)
    wait = {"AAA": {"action": "WAIT", "why": "cluster_cap"}}
    rows = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes()}, wait, "2026-11-03", 1.0,
        shares={"AAA": 10.0}, reserve_before_usd=100.0,
    )  # fmt: skip
    sig = edca_rules.month_end_signal(_tp_closes(), pd.Period("2026-11", "M"))
    md = edca.edca_md(
        rows, plan, {}, "2026-11-03", signals={"AAA": sig}, reserve_before_usd=100.0,
        unconfirmed=2, warnings=["holdings.yaml เก่า"],
    )  # fmt: skip
    assert "ซื้อสวนผลของ review" not in md  # a take-profit month buys nothing
    assert f"ขายทำกำไรเมื่อปิดสิ้นเดือนเหนือ {sig.sma200 * 1.4:,.2f}" in md
    assert f"ใช้เงินสำรองเมื่อปิดสิ้นเดือนต่ำกว่า {sig.high252 * 0.65:,.2f}" in md
    assert f"เงินสำรอง: 100.00 → {rows['reserve_usd'].iloc[-1]:,.2f} USD" in md
    assert "ยังไม่ยืนยัน 2 แถว" in md and "- เตือน: holdings.yaml เก่า" in md
    assert "ไม่ใช่ตัวเพิ่มผลตอบแทน" in md


def test_report_flags_buying_against_the_review(tmp_path):
    wait = {"AAA": {"action": "WAIT", "why": "cluster_cap"}}
    plan = _plan(tmp_path, ONE_FUND_YAML)
    rows = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, wait, "2026-11-03", 1.0)
    md = edca.edca_md(rows, plan, {}, "2026-11-03")
    assert "**แผนนี้ซื้อสวนผลของ review**: review ไม่ให้ซื้อ AAA" in md
    dip = _plan(tmp_path, ONE_FUND_YAML + DEP)
    out = edca.monthly_plan(
        dip, dip.funds, {"AAA": _dip_closes()}, wait, "2026-11-03", 1.0, reserve_before_usd=1000.0
    )
    assert _kind(out, "deploy")["status"].endswith("review ignored (WAIT: cluster_cap)")
    assert "ซื้อสวนผลของ review" in edca.edca_md(out, dip, {}, "2026-11-03")


def test_report_says_which_cycle_blocks_are_not_set(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML)
    rows = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0)
    md = edca.edca_md(rows, plan, {}, "2026-11-03")
    assert "- take_profit: ยังไม่ได้ตั้ง" in md and "- deploy: ยังไม่ได้ตั้ง" in md
    assert "ซื้อสวนผลของ review" not in md


def test_report_flags_a_level_typed_as_percent(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + "take_profit: {level: 50, sell_fraction: 0.25}\n")
    rows = edca.monthly_plan(plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0)
    assert "ถ้าตั้งใจ 50% ให้ใส่ 0.5" in edca.edca_md(rows, plan, {}, "2026-11-03")


def test_main_report_carries_the_cycle_section(tmp_path, monkeypatch):
    import json

    plan = tmp_path / "edca.yaml"
    plan.write_text(ONE_FUND_YAML + "reserve_start_usd: 100\n" + TP)
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps({"price_date": "2026-11-03", "rows": _HOLD}))
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: {"AAA": _tp_closes()})
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    monkeypatch.setattr(edca, "_holdings", lambda: {})
    monkeypatch.setattr(edca, "_max_holdings_age_days", lambda: 7)
    stem = tmp_path / "e"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(tmp_path / "l")]
    assert edca.main([*args, "--stem", str(stem)]) == 0
    md = stem.with_suffix(".md").read_text()
    assert "ขายทำกำไรเมื่อปิดสิ้นเดือนเหนือ" in md and "เงินสำรอง: 100.00 →" in md
    assert "- เตือน: ไม่มี config/holdings.yaml" in md and "- deploy: ยังไม่ได้ตั้ง" in md


def test_main_replay_renders_the_fund_and_its_proxy(tmp_path, monkeypatch):
    import json

    plan = tmp_path / "edca.yaml"
    plan.write_text(ONE_FUND_YAML + TP + "replay_proxy: PPP\n")
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps({"price_date": "2026-11-03", "rows": _HOLD}))
    asked = {}

    def fake_closes(tickers, period, as_of):
        asked["tickers"] = sorted(tickers)
        return {t: _tp_closes() for t in tickers}

    monkeypatch.setattr(edca, "_closes", fake_closes)
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    monkeypatch.setattr(edca, "_holdings", lambda: {})
    monkeypatch.setattr(edca, "_max_holdings_age_days", lambda: 7)
    monkeypatch.setattr(edca, "_cash_rate", lambda: None)
    stem = tmp_path / "e"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(tmp_path / "l")]
    assert edca.main([*args, "--stem", str(stem), "--replay", "--cost", "0.001"]) == 0
    md = stem.with_suffix(".md").read_text()
    assert asked["tickers"] == ["AAA", "PPP"]
    assert "## Replay รอบซื้อ-ขาย AAA" in md and "## Replay รอบซื้อ-ขาย PPP" in md


# ------------------------------------------------------------------ fixes after the final review
def test_reserve_takes_its_direction_from_the_kind_and_counts_every_filled_row():
    led = pd.DataFrame(
        {
            "buy_month": ["2026-11"] * 4,
            "ticker": ["AIS"] * 4,
            "kind": ["take_profit", "to_reserve", "deploy", "buy"],
            "reserve_flow_usd": [0.0, 0.0, 0.0, 0.0],  # a rerun recomputed every flow to 0
            "actual_usd": [1590.0, 150.0, 200.0, 250.0],
        }
    )
    assert edca.reserve_balance(led, 100.0) == (100.0 + 1590.0 + 150.0 - 200.0, 0)


def test_typed_money_text_is_read_not_crashed_on():
    led = pd.DataFrame(
        {
            "buy_month": ["2026-11"] * 4,
            "ticker": ["AIS"] * 4,
            "kind": ["take_profit", "take_profit", "deploy", "buy"],
            "reserve_flow_usd": [400.0, 400.0, -100.0, 0.0],
            "actual_usd": ["$295.40", "1,500", "abc", "250.00 USD"],
        }
    )
    assert edca.reserve_balance(led, 0.0) == pytest.approx((295.40 + 1500.0 - 100.0, 1))
    assert edca.actual_usd_warnings(led) == [
        "actual_usd อ่านไม่ได้ 1 แถว (2026-11 AIS deploy: 'abc'): นับตามค่าที่คำนวณแทน"
    ]


def test_main_survives_money_text_in_the_real_ledger(tmp_path, monkeypatch):
    import json

    plan = tmp_path / "edca.yaml"
    plan.write_text(ONE_FUND_YAML)
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps({"price_date": "2026-11-03", "rows": _HOLD}))
    ledger = tmp_path / "ledger.csv"
    ledger.write_text(
        ",".join(edca.LEDGER_COLS) + "\n"
        "2026-10,2026-10-02,AAA,buy,1.0,2026-09,0.01,USD,300.0,300.0,ok,300.0,0.0,1.0,100.0,3.0,"
        '0.0,0.0,"$295.40",filled\n'
    )
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: {"AAA": _tp_closes()})
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(ledger)]
    assert edca.main([*args, "--stem", str(tmp_path / "e")]) == 0
    assert "$295.40" in ledger.read_text()  # what the owner typed is kept verbatim


def _recorded(*specs):
    """This month's owner-filled rows: (kind, actual_usd)."""
    return pd.DataFrame(
        [{"ticker": "AAA", "kind": k, "actual_usd": a, "buy_month": "2026-11"} for k, a in specs]
    )


def test_a_rerun_after_a_recorded_sale_does_not_sell_again(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0,
        shares={"AAA": 7.5}, reserve_before_usd=100.0,
        recorded=_recorded(("take_profit", 395.0), ("to_reserve", 150.0)),
    )  # fmt: skip
    assert list(out["kind"]) == ["buy"] and out.iloc[0]["invest_now"] == 0.0
    assert out.iloc[0]["status"] == "recorded: take-profit month, buy already sent to the reserve"
    assert out.iloc[0]["reserve_usd"] == pytest.approx(100.0 + 395.0 + 150.0)


def test_a_recorded_sale_without_its_paused_buy_still_pauses_the_buy(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + TP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _tp_closes()}, _HOLD, "2026-11-03", 1.0,
        shares={"AAA": 7.5}, reserve_before_usd=100.0, recorded=_recorded(("take_profit", 395.0)),
    )  # fmt: skip
    assert list(out["kind"]) == ["to_reserve"]
    assert out.iloc[0]["reserve_usd"] == pytest.approx(100.0 + 395.0 + 150.0)


def test_a_recorded_deploy_is_not_repeated_and_counts_in_the_reserve(tmp_path):
    plan = _plan(tmp_path, ONE_FUND_YAML + DEP)
    out = edca.monthly_plan(
        plan, plan.funds, {"AAA": _dip_closes()}, _HOLD, "2026-11-03", 1.0,
        reserve_before_usd=1000.0, recorded=_recorded(("deploy", 480.0)),
    )  # fmt: skip
    assert list(out["kind"]) == ["buy"] and out.iloc[0]["invest_now"] == 450.0
    assert out.iloc[0]["reserve_usd"] == pytest.approx(520.0)


def test_main_rerun_after_the_owner_sold_keeps_the_reserve(tmp_path, monkeypatch):
    import json

    plan = tmp_path / "edca.yaml"
    plan.write_text(ONE_FUND_YAML + "reserve_start_usd: 100\n" + TP.replace("0.25", "1"))
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps({"price_date": "2026-11-03", "rows": _HOLD}))
    holdings = {"as_of": "2026-11-02", "holdings": [{"ticker": "AAA", "shares": 10.0}]}
    monkeypatch.setattr(edca, "_closes", lambda tickers, period, as_of: {"AAA": _tp_closes()})
    monkeypatch.setattr(edca, "_today", lambda: "2026-11-03")
    monkeypatch.setattr(edca, "_holdings", lambda: holdings)
    monkeypatch.setattr(edca, "_max_holdings_age_days", lambda: 7)
    ledger = tmp_path / "ledger.csv"
    args = ["--config", str(plan), "--decisions", str(decisions), "--ledger", str(ledger)]
    assert edca.main([*args, "--stem", str(tmp_path / "e")]) == 0
    led = pd.read_csv(ledger)
    led.loc[led["kind"] == "take_profit", "actual_usd"] = 1590.0
    led.loc[led["kind"] == "to_reserve", "actual_usd"] = 150.0
    led.to_csv(ledger, index=False)
    holdings.update(as_of="2026-11-04", holdings=[])  # sold everything
    assert edca.main([*args, "--stem", str(tmp_path / "e")]) == 0
    led = pd.read_csv(ledger)
    assert sorted(led["kind"]) == ["buy", "take_profit", "to_reserve"]  # no new sale
    assert led.loc[led["kind"] == "buy", "invest_now"].iloc[0] == 0.0  # and nothing to buy
    assert edca.reserve_balance(led, 100.0) == (1840.0, 0)
