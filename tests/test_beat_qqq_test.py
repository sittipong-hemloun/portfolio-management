"""Design stage, verdict logic, sensitivities, report and CLI (`src/beat_qqq_test.py`).

Synthetic data only — zero network, never touches sealed 1932-1984 Ken French outcomes.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import beat_qqq_data as bd  # noqa: E402
import beat_qqq_rules as br  # noqa: E402
import beat_qqq_test as bt  # noqa: E402
import kfrench  # noqa: E402
from etf_universe import load_run_config  # noqa: E402

CFG = load_run_config()["beat_qqq_test"]


# ---- synthetic fixtures ----------------------------------------------------------------


def _verdict_rows(spec: list[tuple[str, float, float, float, float, float, float]]) -> pd.DataFrame:
    cols = ["config", "E1_60", "E2_60", "E1_84", "E2_84", "t_C60", "t_C84"]
    return pd.DataFrame(spec, columns=cols)


def _synthetic_design_inputs(
    seed: int = 42,
    start: str = "1980-01-02",
    end: str = "2008-12-31",
    div_annual: float = 0.03,
) -> tuple[kfrench.KFData, dict[str, pd.Series], pd.Series]:
    """Synthetic daily KF + ^IXIC / ^NDX / QQQ spanning 1980..2008 (covers 1999-03-10 splice
    and gives ~190 common 84m starts plus 24 extra 60m starts). Never real data."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n_days = len(idx)

    # 8 KF49 industries (first two have mild positive drift so rules can differentiate)
    ind49_cols = [f"I{i}" for i in range(8)]
    drift49 = np.array([0.00055, 0.00050, 0.00035, 0.00030, 0.00025, 0.00020, 0.00015, 0.00010])
    ind49_d = pd.DataFrame(
        rng.normal(drift49, 0.011, (n_days, len(ind49_cols))), index=idx, columns=ind49_cols
    )
    ind10_cols = [f"J{i}" for i in range(5)]
    drift10 = np.array([0.00050, 0.00040, 0.00030, 0.00020, 0.00015])
    ind10_d = pd.DataFrame(
        rng.normal(drift10, 0.010, (n_days, len(ind10_cols))), index=idx, columns=ind10_cols
    )
    p6_d = pd.DataFrame(
        rng.normal(0.0003, 0.010, (n_days, 2)), index=idx, columns=["BIG LoBM", "SMALL LoBM"]
    )
    ff_d = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.0003, 0.009, n_days),
            "SMB": rng.normal(0.0, 0.004, n_days),
            "HML": rng.normal(0.0, 0.004, n_days),
            "RF": np.full(n_days, 0.00015),
        },
        index=idx,
    )

    ind49_m = bd.compound_monthly(ind49_d)
    ind10_m = bd.compound_monthly(ind10_d)
    p6_m = bd.compound_monthly(p6_d)
    ff_m = bd.compound_monthly(ff_d)

    # Monthly ex-dividend returns (total return minus div_annual/12)
    div_m = div_annual / 12.0
    ind49_m_xd = ind49_m - div_m
    ind10_m_xd = ind10_m - div_m
    p6_m_xd = p6_m - div_m

    firms49 = pd.DataFrame(40.0, index=ind49_m.index, columns=ind49_m.columns)
    size49 = pd.DataFrame(1000.0, index=ind49_m.index, columns=ind49_m.columns)
    firms10 = pd.DataFrame(50.0, index=ind10_m.index, columns=ind10_m.columns)

    kf = kfrench.KFData(
        ind49_d=ind49_d,
        ind49_m=ind49_m,
        ind49_m_xd=ind49_m_xd,
        firms49_m=firms49,
        size49_m=size49,
        ind10_d=ind10_d,
        ind10_m=ind10_m,
        ind10_m_xd=ind10_m_xd,
        firms10_m=firms10,
        p6_d=p6_d,
        p6_m=p6_m,
        p6_m_xd=p6_m_xd,
        ff_d=ff_d,
        ff_m=ff_m,
    )

    base_r = rng.normal(0.00025, 0.011, n_days)
    ixic = pd.Series(100.0 * np.cumprod(1.0 + base_r), index=idx, name="^IXIC")
    ndx_idx = idx[idx >= pd.Timestamp("1985-10-01")]
    ndx = pd.Series(
        100.0 * np.cumprod(1.0 + base_r[idx >= pd.Timestamp("1985-10-01")]),
        index=ndx_idx,
        name="^NDX",
    )
    qqq_idx = idx[idx >= pd.Timestamp("1999-03-10")]
    qqq = pd.Series(
        50.0 * np.cumprod(1.0 + base_r[idx >= pd.Timestamp("1999-03-10")] + 0.00002),
        index=qqq_idx,
        name="QQQ",
    )
    # Quarterly QQQ dividend yields on month-ends in Mar/Jun/Sep/Dec
    ex_mask = qqq_idx.month.isin([3, 6, 9, 12]) & (qqq_idx.day >= 15) & (qqq_idx.day <= 21)
    ex_days = pd.DatetimeIndex(
        pd.Series(qqq_idx[ex_mask]).groupby(qqq_idx[ex_mask].to_period("M")).first()
    )
    qqq_divs = pd.Series(0.002, index=ex_days, name="qqq_div_yield")

    closes = {"^IXIC": ixic, "^NDX": ndx, "QQQ": qqq}
    return kf, closes, qqq_divs


# ---- design_verdicts unit tests --------------------------------------------------------


def test_design_fail_when_wrong_sign_at_either_horizon() -> None:
    rows = _verdict_rows(
        [
            ("A00", 0.0, -0.5, 0.0, -0.5, 0.0, 0.0),
            ("A01", -0.01, 0.10, 0.05, 0.10, 2.5, 2.5),  # E1_60 <= 0 -> FAIL
            ("A02", 0.05, 0.0, 0.05, 0.10, 2.5, 2.5),  # E2_60 == 0 -> FAIL
            ("A03", 0.05, 0.10, -0.02, 0.10, 2.5, 2.5),  # E1_84 <= 0 -> FAIL
            ("A04", 0.05, 0.10, 0.05, -0.01, 2.5, 2.5),  # E2_84 <= 0 -> FAIL
            ("A05", np.nan, 0.10, 0.05, 0.10, 2.5, 2.5),  # NaN -> FAIL
            ("A06", 0.04, 0.08, 0.06, 0.12, 1.8, 1.9),  # right-signed -> CARRY
        ]
    )
    family = {"pbo": 0.25, "spa_consistent": 0.08}
    out, carried = bt.design_verdicts(rows, family, CFG)
    by_cfg = out.set_index("config")

    assert by_cfg.loc["A00", "verdict"] == "REF"
    for k in ("A01", "A02", "A03", "A04", "A05"):
        assert by_cfg.loc[k, "verdict"] == "FAIL"
        assert not bool(by_cfg.loc[k, "carried"])
    assert by_cfg.loc["A06", "verdict"] == "CARRY"
    assert bool(by_cfg.loc["A06", "carried"])
    assert carried == ["A06"]


def test_design_carry_picks_top_two_by_min_t() -> None:
    rows = _verdict_rows(
        [
            # min_t = 1.2 (high t_C60 cannot rescue low t_C84)
            ("A01", 0.05, 0.10, 0.06, 0.10, 4.0, 1.2),
            # min_t = 2.1 -> rank 2
            ("A02", 0.04, 0.08, 0.05, 0.09, 2.1, 2.8),
            # min_t = 2.4 -> rank 1
            ("A03", 0.06, 0.12, 0.07, 0.11, 2.6, 2.4),
            # min_t = 1.9 -> rank 3 (not carried)
            ("A04", 0.03, 0.05, 0.04, 0.06, 2.0, 1.9),
        ]
    )
    family = {"pbo": 0.20, "spa_consistent": 0.05}
    out, carried = bt.design_verdicts(rows, family, CFG)
    by_cfg = out.set_index("config")

    assert carried == ["A03", "A02"]
    assert by_cfg.loc["A03", "verdict"] == "CARRY"
    assert by_cfg.loc["A02", "verdict"] == "CARRY"
    assert by_cfg.loc["A04", "verdict"] == "UNPROVEN"
    assert by_cfg.loc["A01", "verdict"] == "UNPROVEN"
    assert by_cfg.loc["A03", "min_t"] == pytest.approx(2.4)
    assert by_cfg.loc["A01", "min_t"] == pytest.approx(1.2)


def test_family_section_names_sign_test_when_nothing_is_right_signed() -> None:
    """VL-1 / D3: with every config FAIL on the sign test the report says so, and gives the
    family gate (which also trips) only as context, never as the reason."""
    table = pd.DataFrame(
        {
            "config": ["A00", "A02", "A03"],
            "verdict": ["REF", "FAIL", "FAIL"],
            "reason": ["reference (no verdict)", "wrong sign: E1_60<=0", "wrong sign: E2_84<=0"],
            "min_t": [0.0, -1.0, -2.0],
        }
    )
    family = {
        "pbo": 0.30,
        "spa_consistent": 1.0,
        "spa_gate_rule": "stacked",
        "pbo_detail": {
            "pbo": 0.30,
            "pbo_s16": 0.4,
            "S": 8,
            "S_sens": 16,
            "embargo": 3,
            "pbo_strong": False,
            "s16_note": "",
        },
        "stepm": {"alpha": 0.10, "rejected_both_all_blocks": [], "by_block": {}},
        "spa_C60": {"by_block": {}},
        "spa_C84": {"by_block": {}},
        "dsr": {
            "M": 188,
            "m_floor": 100,
            "k_configs": 2,
            "n_hat": 38.0,
            "rho_bar": 0.802,
            "ir_var": 0.00055,
            "sr0": 0.051,
            "by_config": {
                k: {
                    "ir_C60": -0.1,
                    "skew_C60": 0.0,
                    "kurt_C60": 3.0,
                    "dsr": 0.1,
                    "dsr_pass": False,
                    "dsr_strong": False,
                }
                for k in ("A02", "A03")
            },
        },
    }
    lines = "\n".join(bt._sec_family(table, family, [], CFG))
    assert "No candidate config was right-signed" in lines
    assert "would also have blocked: `SPA_p=1.000>0.20`" in lines
    assert "Carry blocked by family gate" not in lines
    assert "N̂=38.0" in lines and "floor 100 on M" in lines
    table.loc[1, "verdict"] = "UNPROVEN"
    lines2 = "\n".join(bt._sec_family(table, family, [], CFG))
    assert "Carry blocked by family gate: `SPA_p=1.000>0.20` (1 right-signed" in lines2


def test_design_carries_none_when_pbo_or_spa_fails() -> None:
    rows = _verdict_rows(
        [
            ("A01", 0.05, 0.10, 0.06, 0.10, 2.5, 2.4),
            ("A02", 0.04, 0.08, 0.05, 0.09, 2.1, 2.2),
            ("A03", -0.02, -0.05, -0.01, -0.03, -1.0, -0.8),
        ]
    )
    # PBO == 0.50 (boundary: >= 0.5 blocks carry)
    out_pbo, carried_pbo = bt.design_verdicts(rows, {"pbo": 0.50, "spa_consistent": 0.05}, CFG)
    assert carried_pbo == []
    by_pbo = out_pbo.set_index("config")
    assert by_pbo.loc["A01", "verdict"] == "UNPROVEN"
    assert by_pbo.loc["A02", "verdict"] == "UNPROVEN"
    assert by_pbo.loc["A03", "verdict"] == "FAIL"
    assert "PBO" in str(by_pbo.loc["A01", "reason"])

    # SPA consistent > 0.20 blocks carry
    out_spa, carried_spa = bt.design_verdicts(rows, {"pbo": 0.20, "spa_consistent": 0.201}, CFG)
    assert carried_spa == []
    by_spa = out_spa.set_index("config")
    assert by_spa.loc["A01", "verdict"] == "UNPROVEN"
    assert "SPA" in str(by_spa.loc["A01", "reason"])

    # Exact SPA == 0.20 with PBO < 0.50 still passes
    _, carried_edge = bt.design_verdicts(rows, {"pbo": 0.49, "spa_consistent": 0.20}, CFG)
    assert carried_edge == ["A01", "A02"]

    # Non-finite PBO or SPA blocks carry
    _, carried_nan = bt.design_verdicts(rows, {"pbo": np.nan, "spa_consistent": 0.05}, CFG)
    assert carried_nan == []


def test_not_carried_right_signed_is_unproven() -> None:
    rows = _verdict_rows(
        [
            ("A01", 0.06, 0.12, 0.07, 0.14, 3.0, 2.9),
            ("A02", 0.05, 0.10, 0.06, 0.11, 2.5, 2.4),
            ("A03", 0.04, 0.08, 0.05, 0.09, 2.0, 1.9),
        ]
    )
    out, carried = bt.design_verdicts(rows, {"pbo": 0.15, "spa_consistent": 0.04}, CFG)
    by_cfg = out.set_index("config")
    assert carried == ["A01", "A02"]
    assert by_cfg.loc["A03", "verdict"] == "UNPROVEN"
    assert not bool(by_cfg.loc["A03", "carried"])
    assert "not carried" in str(by_cfg.loc["A03", "reason"]).lower()


# ---- trial ledger unit test ------------------------------------------------------------


def test_append_trial_writes_row(tmp_path: Path) -> None:
    ledger = tmp_path / "beat_qqq_trials.csv"
    bt.append_trial(
        ledger,
        stage="design",
        configs=43,
        spec_sha=bt.SPEC_BLOB_SHA,
        git_sha="abc1234",
        rerun=False,
        notes="carried=A02,A08",
    )
    bt.append_trial(
        ledger,
        stage="confirm",
        configs=2,
        spec_sha=bt.SPEC_BLOB_SHA,
        git_sha="def5678",
        rerun=True,
        git_dirty=True,
    )
    with ledger.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["git_dirty"] == "" and rows[1]["git_dirty"] == "true"
    assert len(rows) == 2
    assert list(rows[0].keys()) == list(bt.TRIALS_COLUMNS)
    assert rows[0]["stage"] == "design"
    assert rows[0]["configs"] == "43"
    assert rows[0]["spec_sha"] == bt.SPEC_BLOB_SHA
    assert rows[0]["git_sha"] == "abc1234"
    assert rows[0]["rerun"] == "false"
    assert rows[0]["notes"] == "carried=A02,A08"
    assert "T" in rows[0]["run_utc"]
    assert rows[1]["stage"] == "confirm"
    assert rows[1]["rerun"] == "true"
    assert rows[1]["notes"] == ""

    # A ledger in the old 7-column layout is refused, never appended out of line.
    old = tmp_path / "old.csv"
    old.write_text("run_utc,stage,configs,spec_sha,git_sha,rerun,notes\n")
    with pytest.raises(RuntimeError, match="migrate"):
        bt.append_trial(
            old, stage="etf", configs=1, spec_sha="s", git_sha="g", rerun=False, git_dirty=False
        )


def test_real_trial_ledger_has_current_header_and_backfilled_dirty_flags() -> None:
    """The tracked ledger was migrated to TRIALS_COLUMNS; the three 2026-12-06 rows carry
    their sidecars' git_dirty (design true, confirm false, etf true)."""
    with bt.TRIALS_PATH.open(newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == bt.TRIALS_COLUMNS
        rows = list(reader)
    first = {(r["stage"], r["run_utc"]): r["git_dirty"] for r in rows[:3]}
    assert first == {
        ("design", "2026-12-06T05:10:50+00:00"): "true",
        ("confirm", "2026-12-06T05:43:59+00:00"): "false",
        ("etf", "2026-12-06T09:57:30+00:00"): "true",
    }


# ---- end-to-end synthetic design stage, report, flex, sensitivities & JSON -------------


def test_report_md_has_read_first_and_sha_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kf, closes, qqq_divs = _synthetic_design_inputs(seed=7)
    sub_configs = {"A02": br.CONFIGS["A02"], "A03": br.CONFIGS["A03"]}
    fake_shas = {
        "49_Industry_Portfolios_CSV.zip": "a" * 64,
        "F-F_Research_Data_Factors_CSV.zip": "b" * 64,
    }
    res = bt.run_design(
        CFG,
        kf=kf,
        closes=closes,
        configs=sub_configs,
        gate_warnings=["daily-vs-monthly diff distribution over 100 months: median 0.0bp"],
        qqq_divs=qqq_divs,
        boot_override={"output_B": 49, "cohort_B": 49},
        kf_shas=fake_shas,
        prior_trials=60,
    )
    md = res["report_md"]
    assert "อ่านก่อนอ้าง" in md
    assert "Read Before Quoting" in md
    assert bt.SPEC_BLOB_SHA in md
    assert "a" * 64 in md
    assert "b" * 64 in md
    assert str(CFG["boot"]["seed"]) in md
    assert "daily-vs-monthly diff distribution" in md
    assert "โดยประมาณ" in md or "approximate" in md.lower()
    assert "A00" in md and "A02" in md and "A03" in md
    assert "StepM" in md and "SPA" in md and "PBO" in md and "DSR" in md
    assert "E1_84_ci(approx)" in md and "E2_84_ci(approx)" in md
    assert "below1_med" in md and "below1_max" in md
    assert "Point estimates only" in md
    # Ensure rendered markdown numeric cells are populated (never blanked by index misalignment).
    a02_main_rows = [ln for ln in md.splitlines() if ln.startswith("| A02 | ")]
    assert len(a02_main_rows) >= 2 and "|  |" not in a02_main_rows[0]
    assert res["family"]["M"] == max(int(CFG["dsr"]["m_floor"]), 2 + 60)

    # Verify writing all outputs (.md, .csv, .csv.meta.json, carried.json, trials.csv)
    stem = tmp_path / "beat_qqq_test_design"
    carried_path = tmp_path / "beat_qqq_carried.json"
    trials_path = tmp_path / "beat_qqq_trials.csv"
    bt.write_design_outputs(
        res, stem=stem, carried_path=carried_path, trials_path=trials_path, rerun=False
    )
    assert stem.with_suffix(".md").exists()
    assert stem.with_suffix(".csv").exists()
    assert stem.with_suffix(".csv.meta.json").exists()
    assert carried_path.exists()
    assert trials_path.exists()
    out_csv = pd.read_csv(stem.with_suffix(".csv")).set_index("config")
    sens_all = res["sensitivities_all"]
    assert set(sens_all["config"]) == {"A02", "A03"}
    for scen in ("cost_2x", "y_0pct", "y_2pct_cost_2x", "whd_tax_15"):
        for ep in ("E1_60", "E2_84"):
            col = f"{ep}_{scen}"
            want = sens_all[(sens_all.config == "A02") & (sens_all.scenario == scen)][ep]
            assert out_csv.loc["A02", col] == pytest.approx(float(want.iloc[0]))
    assert "flex_tau_s_E1" in out_csv.columns

    assert "git_dirty = " in md and "[EXPLORATORY RUN]" not in md
    # D1 / F2 caveat, D6 turnover label, D7 effective trials
    assert "basic, recentred" in md and "~6.5–9% per single block" in md and "~5.5%" in md
    assert "turn/yr(84m)" in md and "cover all **84** months" in md
    assert "N̂ = ρ̄ + (1 − ρ̄)·M" in md
    # D4: the gating SPA is the stacked one (R23); per-horizon SPA is labelled supplementary
    fam = res["family"]
    assert fam["spa_consistent"] == pytest.approx(fam["spa_stacked"]["worst"]["consistent"])
    assert "per-horizon, not gating" in md and "SPA stacked" in md
    # D5: every candidate's sensitivity endpoints are columns of the design CSV

    # An exploratory run is labelled in the report, the sidecar and the ledger row, and
    # never writes the default carried JSON (that path feeds the sealed confirmation).
    ex_meta = {**res["meta"], "exploratory": True, "lock_problems": ["uncommitted changes: x"]}
    ex_md = bt.format_design_report(
        res["table"],
        res["family"],
        res["carried"],
        res["supp_60"],
        res["flex"],
        res["sensitivities"],
        res["r3"],
        ex_meta,
        CFG,
    )
    assert "[EXPLORATORY RUN]" in ex_md and "uncommitted changes: x" in ex_md
    ex_trials = tmp_path / "ex_trials.csv"
    default_carried = tmp_path / "default_carried.json"
    monkeypatch.setattr(bt, "CARRIED_PATH", default_carried)
    bt.write_design_outputs(
        {**res, "meta": ex_meta, "report_md": ex_md},
        stem=tmp_path / "ex_design",
        carried_path=default_carried,
        trials_path=ex_trials,
    )
    assert not default_carried.exists()
    with ex_trials.open(newline="") as f:
        ex_row = next(csv.DictReader(f))
    assert ex_row["notes"].startswith("EXPLORATORY; ")
    want_dirty = res["meta"]["git_dirty"]
    assert ex_row["git_dirty"] == ("" if want_dirty is None else bt._dirty_txt(want_dirty))

    payload = json.loads(carried_path.read_text())
    assert payload["spec_sha"] == bt.SPEC_BLOB_SHA
    assert payload["kf_shas"] == fake_shas
    assert payload["seed"] == int(CFG["boot"]["seed"])
    assert payload["M"] == int(CFG["dsr"]["m_floor"])
    assert isinstance(payload["carried"], list)
    assert "family" in payload and "r3" in payload and "design_verdicts" in payload

    # Supplementary m=60 has strictly more starts than common 84m sample
    assert res["meta"]["n_cohorts_60"] > res["meta"]["n_cohorts_84"]
    assert res["meta"]["n_excluded_84"] > 0


def test_sensitivity_cost_yield_and_dividend_tax() -> None:
    kf, closes, qqq_divs = _synthetic_design_inputs(seed=11, div_annual=0.04)
    sub_configs = {"A02": br.CONFIGS["A02"], "A03": br.CONFIGS["A03"]}
    res = bt.run_design(
        CFG,
        kf=kf,
        closes=closes,
        configs=sub_configs,
        qqq_divs=qqq_divs,
        boot_override={"output_B": 49, "cohort_B": 49},
        prior_trials=0,
    )
    sens = res["sensitivities"]
    assert not sens.empty
    scenarios = set(sens["scenario"].unique())
    assert {
        "base_y1",
        "cost_2x",
        "y_0pct",
        "y_0pct_cost_2x",
        "y_2pct",
        "y_2pct_cost_2x",
        "whd_tax_15",
    }.issubset(scenarios)

    # Higher pre-splice NDX yield makes benchmark stronger -> E1 decreases monotonically
    a02_s = sens[sens["config"] == "A02"].set_index("scenario")
    assert (
        a02_s.loc["y_0pct", "E1_60"] > a02_s.loc["base_y1", "E1_60"] > a02_s.loc["y_2pct", "E1_60"]
    )
    # 2x trading cost reduces high-turnover strategy median wealth relative to buy-and-hold B
    assert a02_s.loc["cost_2x", "E1_60"] < a02_s.loc["base_y1", "E1_60"]
    # With 4% KF dividend yield vs ~0.8-1% QQQ proxy yield, 15% WHT hurts KF arm more than B
    assert a02_s.loc["whd_tax_15", "E1_60"] < a02_s.loc["base_y1", "E1_60"]

    # Zero dividend tax leaves KF daily returns identical
    kf_zero = bt._after_tax_kf(kf, 0.0)
    pd.testing.assert_frame_equal(kf_zero.ind49_d, kf.ind49_d)
    pd.testing.assert_frame_equal(kf_zero.ind10_d, kf.ind10_d)

    # R3 payload tracks every sensitivity config
    assert "A02" in res["r3"]
    assert isinstance(res["r3"]["A02"]["pass"], bool)


def test_flex_exit_flags_exit_dependent() -> None:
    assert bt._is_exit_dependent(0.05, 0.02, -0.01, 0.02) is True
    assert bt._is_exit_dependent(0.05, 0.03, 0.02, -0.01) is True
    assert bt._is_exit_dependent(0.05, 0.03, 0.02, 0.01) is False
    assert bt._is_exit_dependent(-0.02, -0.05, -0.03, -0.04) is False


def test_hac_crosscheck_flags_understated_se() -> None:
    # Strongly positively correlated overlapping series with long lag:
    # check helper returns finite SEs and flags when HAC < 0.80 * boot_d_se
    rng = np.random.default_rng(123)
    steps = rng.normal(0.002, 0.02, 260)
    # 60-month rolling sum of steps simulates overlapping 60m log wealth differences
    d = np.convolve(steps, np.ones(60), mode="valid")
    w_b = np.ones(len(d))
    w_k = np.exp(d)
    chk = bt._hac_crosscheck(w_k, w_b, m=60, block=60, B=200, seed=99)
    assert np.isfinite(chk["boot_d_se"]) and chk["boot_d_se"] > 0
    assert np.isfinite(chk["hac_nw"]) and chk["hac_nw"] > 0
    assert isinstance(chk["hac_flag"], bool)
    expected_flag = (chk["hac_nw"] < bt.HAC_FLAG_RATIO * chk["boot_d_se"]) or (
        np.isfinite(chk["hac_hh"]) and chk["hac_hh"] < bt.HAC_FLAG_RATIO * chk["boot_d_se"]
    )
    assert chk["hac_flag"] == expected_flag


def test_fmp_qqq_paging_combines_chunks_and_handles_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fmp

    calls: list[tuple[str, str, dict | None]] = []

    def fake_get(endpoint: str, symbol: str, *, params: dict | None = None, **kw):
        calls.append((endpoint, symbol, params))
        if params and params["from"].startswith("1999"):
            return [
                {"date": "1999-03-10", "adjClose": 50.0},
                {"date": "2012-12-31", "adjClose": 65.0},
            ]
        return [
            {"date": "2013-01-02", "adjClose": 66.0},
            {"date": "2026-09-30", "adjClose": 500.0},
        ]

    monkeypatch.setattr(fmp, "get", fake_get)
    s = bt._fetch_fmp_qqq(as_of="2026-09-30")
    assert s is not None
    assert len(s) == 4
    assert s.index.is_monotonic_increasing
    assert s.iloc[0] == 50.0 and s.iloc[-1] == 500.0
    assert all(c[0] == "historical-price-eod/dividend-adjusted" and c[1] == "QQQ" for c in calls)

    monkeypatch.setattr(fmp, "get", lambda *a, **kw: None)
    assert bt._fetch_fmp_qqq() is None


def test_cli_etf_end_to_end_with_mocked_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--stage etf` CLI loads inputs, runs Part B, writes .md/.csv/.json/sidecar/ledger."""
    syn = _synthetic_etf_stage_inputs(seed=202)
    confirm_json = tmp_path / "beat_qqq_confirm.json"
    confirm_payload = {
        "spec_sha": bt.SPEC_BLOB_SHA,
        "git_sha": "abc1234",
        "generated_utc": "2026-12-06T00:00:00+00:00",
        "rerun": False,
        "kf_vintage": "synthetic",
        "kf_shas": {"49_Industry_Portfolios_CSV.zip": "a" * 64},
        "seed": int(CFG["boot"]["seed"]),
        "M": 188,
        "carried": [],
        "confirm_data_touched": False,
        "provisional_pass": [],
        "verdicts": {
            "A00": {
                "verdict": "REF",
                "reason": "reference",
                "r6_pending": False,
                "source_stage": "design",
            },
            "A02": {
                "verdict": "FAIL",
                "reason": "wrong sign",
                "r6_pending": False,
                "source_stage": "design",
            },
        },
        "confirm_rows": [],
    }
    confirm_json.write_text(json.dumps(confirm_payload))

    monkeypatch.setattr(
        bt,
        "_load_etf_inputs",
        lambda cfg, full_cfg, *, as_of, confirm_path=None: (
            syn["closes"],
            syn["mem_variants"],
            syn["rf_daily"],
            syn["dexthus"],
            syn["kf"],
            confirm_payload,
            ["synthetic loader"],
        ),
    )
    orig_run_etf = bt.run_etf

    def _fast_etf(*args, **kwargs):
        kwargs["boot_override"] = {
            "output_B": 19,
            "input_B": 6,
            "cohort_B": 19,
            "blocks": ["pw", 12, 24],
        }
        kwargs["u1_configs"] = {"A02": br.CONFIGS["A02"]}
        return orig_run_etf(*args, **kwargs)

    monkeypatch.setattr(bt, "run_etf", _fast_etf)
    monkeypatch.setattr(bt, "TRIALS_PATH", tmp_path / "trials.csv")
    monkeypatch.setattr(bt, "ETF_JSON_PATH", tmp_path / "beat_qqq_etf.json")
    guard_calls: list[tuple[str, bool]] = []

    def _guard(stage: str, *, exploratory: bool, **kw: object) -> list[str]:
        guard_calls.append((stage, exploratory))
        return ["uncommitted changes: config/run.yaml"] if exploratory else []

    monkeypatch.setattr(bt, "stage_guard", _guard)
    stem = tmp_path / "beat_qqq_test_etf"
    bt.main(["--stage", "etf", "--stem", str(stem)])
    assert guard_calls == [("etf", False)]
    assert stem.with_suffix(".md").exists()
    assert stem.with_suffix(".csv").exists()
    assert stem.with_suffix(".csv.meta.json").exists()
    assert (tmp_path / "beat_qqq_etf.json").exists()
    md = stem.with_suffix(".md").read_text()
    assert "git_dirty = " in md and "EXPLORATORY RUN" not in md
    with (tmp_path / "trials.csv").open(newline="") as f:
        t_rows = list(csv.DictReader(f))
    assert len(t_rows) == 1 and t_rows[0]["stage"] == "etf"
    assert t_rows[0]["git_dirty"] in ("true", "false")

    # --exploratory: labelled report, sidecar and ledger row; no hand-off JSON written.
    (tmp_path / "beat_qqq_etf.json").unlink()
    ex_stem = tmp_path / "beat_qqq_test_etf_exploratory"
    bt.main(["--stage", "etf", "--stem", str(ex_stem), "--exploratory"])
    assert guard_calls[-1] == ("etf", True)
    ex_md = ex_stem.with_suffix(".md").read_text()
    assert "[EXPLORATORY RUN]" in ex_md and "config/run.yaml" in ex_md
    assert "exploratory = true" in ex_md
    assert not (tmp_path / "beat_qqq_etf.json").exists()
    assert json.loads(ex_stem.with_suffix(".csv.meta.json").read_text())["exploratory"] is True
    with (tmp_path / "trials.csv").open(newline="") as f:
        t_rows = list(csv.DictReader(f))
    assert len(t_rows) == 2 and t_rows[1]["notes"].startswith("EXPLORATORY; ")


def test_supplementary_m60_matches_full_horizon_60_sim() -> None:
    kf, closes, _ = _synthetic_design_inputs(seed=19)
    bed = bd.build_design_bed(kf, closes, CFG)
    starts_60, _ = bt._design_starts_info(bed, CFG)
    extra_60 = starts_60[~np.isin(starts_60, bed.starts)]
    assert len(extra_60) > 0

    for key in ("A02", "A01", "A16_v1", "A17_ii"):
        rule = br.CONFIGS[key]
        full_60 = bt._simulate_horizon(rule, bed, starts_60, 60, CFG)
        res_84 = bt.sim.simulate(rule, bed)
        ex_60 = bt._simulate_horizon(rule, bed, extra_60, 60, CFG)
        order = np.argsort(np.concatenate([bed.starts, extra_60]))
        stitched = np.concatenate([res_84.wealth[:, 60], ex_60])[order]
        np.testing.assert_allclose(stitched, full_60, rtol=1e-12, atol=1e-12)


def test_count_prior_trials_repo_and_empty(tmp_path: Path) -> None:
    n_repo, method = bt.count_prior_trials()
    assert n_repo >= 100
    assert "growth_replay" in method and "leverage_test" in method

    n_empty, method_empty = bt.count_prior_trials(
        repo_root=tmp_path, trials_path=tmp_path / "none.csv"
    )
    assert n_empty == 0
    assert "no prior" in method_empty

    # D2: distinct configs per (stage, spec); a re-run adds nothing, and the design stage's
    # own rows for this spec are K's, never prior trials.
    ledger = tmp_path / "trials.csv"
    for stage, n, spec, rerun in (
        ("design", 43, bt.SPEC_BLOB_SHA, False),
        ("confirm", 0, bt.SPEC_BLOB_SHA, False),
        ("etf", 47, bt.SPEC_BLOB_SHA, False),
        ("design", 43, bt.SPEC_BLOB_SHA, True),
        ("etf", 47, bt.SPEC_BLOB_SHA, True),
        ("design", 10, "0" * 40, False),
    ):
        bt.append_trial(ledger, stage=stage, configs=n, spec_sha=spec, git_sha="111", rerun=rerun)
    n_with_ledger, method_l = bt.count_prior_trials(repo_root=tmp_path, trials_path=ledger)
    assert n_with_ledger == 47 + 10
    assert "prior_ledger=57" in method_l and "etf 47" in method_l
    n_etf_view, _ = bt.count_prior_trials(repo_root=tmp_path, trials_path=ledger, stage="etf")
    assert n_etf_view == 43 + 10


def test_run_design_all_43_configs_on_synthetic_bed() -> None:
    kf, closes, qqq_divs = _synthetic_design_inputs(seed=31)
    res = bt.run_design(
        CFG,
        kf=kf,
        closes=closes,
        qqq_divs=qqq_divs,
        boot_override={"output_B": 19, "cohort_B": 19},
        prior_trials=60,
    )
    tbl = res["table"]
    assert len(tbl) == 44  # A00 + 43 locked configs
    assert set(tbl["verdict"]).issubset({"REF", "CARRY", "UNPROVEN", "FAIL"})
    assert int((tbl["verdict"] == "REF").sum()) == 1
    assert len(res["carried"]) <= int(CFG["carry_max"])
    assert res["family"]["M"] == max(int(CFG["dsr"]["m_floor"]), 43 + 60)
    assert math.isfinite(res["family"]["pbo"])
    assert res["family"]["pbo_detail"]["pbo_s16"] is not None
    assert not res["flex"].empty and len(res["flex"]) == 44
    assert not res["sensitivities"].empty
    # Strict JSON check (no NaN/Inf or numpy scalar leaks)
    raw = json.dumps(res["carried_payload"], allow_nan=False)
    assert json.loads(raw)["spec_sha"] == bt.SPEC_BLOB_SHA


def test_r3_joint_stress_grid_and_non_vacuous() -> None:
    def row(cfg: str, scen: str, e1_60: float, e2_60: float, e1_84: float, e2_84: float) -> dict:
        return {
            "config": cfg,
            "scenario": scen,
            "E1_60": e1_60,
            "E2_60": e2_60,
            "E1_84": e1_84,
            "E2_84": e2_84,
        }

    # A01 passes marginal stresses (cost_2x at y=1%, 1x at y=2%) but fails joint (2x at y=2%)
    rows = [
        row("A01", "base_y1", 0.05, 0.10, 0.05, 0.10),
        row("A01", "cost_2x", 0.02, 0.04, 0.02, 0.04),
        row("A01", "y_0pct", 0.08, 0.14, 0.08, 0.14),
        row("A01", "y_0pct_cost_2x", 0.04, 0.08, 0.04, 0.08),
        row("A01", "y_2pct", 0.02, 0.03, 0.02, 0.03),
        row("A01", "y_2pct_cost_2x", 0.01, 0.01, -0.001, 0.01),
        # A02 passes all 6 R3 cells even though whd_tax_15 (outside R3) is negative
        row("A02", "base_y1", 0.05, 0.10, 0.05, 0.10),
        row("A02", "cost_2x", 0.03, 0.06, 0.03, 0.06),
        row("A02", "y_0pct", 0.08, 0.14, 0.08, 0.14),
        row("A02", "y_0pct_cost_2x", 0.05, 0.09, 0.05, 0.09),
        row("A02", "y_2pct", 0.03, 0.05, 0.03, 0.05),
        row("A02", "y_2pct_cost_2x", 0.01, 0.02, 0.01, 0.02),
        row("A02", "whd_tax_15", -0.02, -0.05, -0.02, -0.05),
        # A03 is missing y_2pct_cost_2x -> must FAIL (never vacuous True)
        row("A03", "base_y1", 0.05, 0.10, 0.05, 0.10),
        row("A03", "cost_2x", 0.03, 0.06, 0.03, 0.06),
        row("A03", "y_0pct", 0.08, 0.14, 0.08, 0.14),
        row("A03", "y_0pct_cost_2x", 0.05, 0.09, 0.05, 0.09),
        row("A03", "y_2pct", 0.03, 0.05, 0.03, 0.05),
    ]
    r3 = bt._build_r3_summary(["A01", "A02", "A03", "A04"], pd.DataFrame(rows), CFG)
    assert r3["A01"]["pass"] is False
    assert r3["A02"]["pass"] is True
    assert r3["A03"]["pass"] is False
    assert r3["A04"]["pass"] is False  # completely absent -> never vacuous True

    r3_empty = bt._build_r3_summary(["A01"], pd.DataFrame(), CFG)
    assert r3_empty["A01"]["pass"] is False


def test_fetch_qqq_div_yield_writes_and_reloads_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yfinance as yf

    calls = {"n": 0}
    idx = pd.DatetimeIndex(
        [
            "2024-03-15",
            "2024-03-18",
            "2024-06-21",
            "2024-06-24",
            "2024-06-25",
        ],
        tz="America/New_York",
    )
    hist = pd.DataFrame(
        {
            "Close": [100.0, 101.0, 200.0, 202.0, np.nan],  # trailing NaN Close must be dropped
            "Dividends": [0.0, 0.50, 0.0, 0.80, 0.0],
        },
        index=idx,
    )

    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

        def history(self, *, period: str, auto_adjust: bool) -> pd.DataFrame:
            assert self.symbol == "QQQ" and period == "max" and auto_adjust is False
            calls["n"] += 1
            return hist

    monkeypatch.setattr(yf, "Ticker", _FakeTicker)
    cache_file = tmp_path / "qqq_div_yield.parquet"

    s1 = bt._fetch_qqq_div_yield(cache_path=cache_file)
    assert s1 is not None
    assert calls["n"] == 1
    assert cache_file.exists()
    assert s1.index.tz is None
    assert list(s1.index) == [pd.Timestamp("2024-03-18"), pd.Timestamp("2024-06-24")]
    assert s1.iloc[0] == pytest.approx(0.50 / 100.0)
    assert s1.iloc[1] == pytest.approx(0.80 / 200.0)

    # Second call reloads from parquet without calling yfinance again
    s2 = bt._fetch_qqq_div_yield(cache_path=cache_file)
    assert s2 is not None
    assert calls["n"] == 1
    pd.testing.assert_series_equal(s1, s2)

    # as_of filters cached series cleanly
    s_cut = bt._fetch_qqq_div_yield(as_of="2024-05-01", cache_path=cache_file)
    assert s_cut is not None and len(s_cut) == 1
    assert s_cut.index[0] == pd.Timestamp("2024-03-18")


def test_sec_boot_hac_without_pw_block_and_fmt_unsigned() -> None:
    assert bt._fmt_num(0.452, 1, pct=True, signed=False) == "45.2%"
    assert bt._fmt_num(-0.321, 1, pct=True, signed=True) == "-32.1%"
    assert bt._fmt_num(0.123, 1, pct=True, signed=True) == "+12.3%"

    kf, closes, qqq_divs = _synthetic_design_inputs(seed=13)
    res = bt.run_design(
        CFG,
        kf=kf,
        closes=closes,
        configs={"A02": br.CONFIGS["A02"], "A03": br.CONFIGS["A03"]},
        qqq_divs=qqq_divs,
        boot_override={"output_B": 19, "cohort_B": 19, "blocks": [12, 24]},
        prior_trials=0,
    )
    assert "pw60" not in res["report_md"] and "p60_12m" in res["report_md"]


# ---- Task 10: confirmation stage, spec lock, rerun guard, verdicts & zero-carried ------


def _init_tmp_git_repo(tmp_path: Path, *, spec_text: str = "locked spec v2\n") -> tuple[Path, str]:
    """Create a clean temporary git repo with a spec file and `src/beat_qqq_rules.py`."""
    import subprocess

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    spec = repo / "spec.md"
    spec.write_text(spec_text)
    (repo / "src" / "beat_qqq_rules.py").write_text("# clean\n")
    (repo / "src" / "kfrench.py").write_text("# parser\n")
    (repo / "config").mkdir()
    (repo / "config" / "run.yaml").write_text("beat_qqq_test: {}\n")
    (repo / "README.md").write_text("# readme\n")
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, env=env, check=True)
    sha = subprocess.run(
        ["git", "hash-object", str(spec)], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    return repo, sha


def _make_carried_json(
    path: Path,
    *,
    carried: list[str],
    kf_shas: dict[str, str],
    spec_sha: str = bt.SPEC_BLOB_SHA,
    pbo: float = 0.20,
    dsr_map: dict[str, float] | None = None,
    r3_map: dict[str, bool] | None = None,
) -> dict:
    dsr_by_cfg = {
        k: {
            "ir_C60": 0.15,
            "skew_C60": 0.0,
            "kurt_C60": 3.0,
            "dsr": v,
            "dsr_pass": v >= 0.5,
            "dsr_strong": v >= 0.95,
        }
        for k, v in (dsr_map or {"A02": 0.96}).items()
    }
    r3 = {k: {"pass": ok, "scenarios": {}} for k, ok in (r3_map or {"A02": True}).items()}
    design_verdicts = {
        "A00": {
            "verdict": "REF",
            "reason": "reference (no verdict)",
            "carried": False,
            "min_t": 0.0,
            "E1_60": 0.0,
            "E2_60": -0.5,
            "E1_84": 0.0,
            "E2_84": -0.5,
        },
        "A02": {
            "verdict": "CARRY" if "A02" in carried else "FAIL",
            "reason": "carried to confirm" if "A02" in carried else "wrong sign: E1_60<=0",
            "carried": "A02" in carried,
            "min_t": 2.4 if "A02" in carried else -1.1,
            "E1_60": 0.05 if "A02" in carried else -0.05,
            "E2_60": 0.08 if "A02" in carried else -0.10,
            "E1_84": 0.06 if "A02" in carried else -0.04,
            "E2_84": 0.09 if "A02" in carried else -0.12,
        },
        "A03": {
            "verdict": "FAIL",
            "reason": "wrong sign: E2_84<=0",
            "carried": False,
            "min_t": -0.5,
            "E1_60": -0.02,
            "E2_60": -0.05,
            "E1_84": -0.03,
            "E2_84": -0.08,
        },
    }
    payload = {
        "spec_sha": spec_sha,
        "git_sha": "abc1234",
        "generated_utc": "2026-12-06T00:00:00+00:00",
        "kf_vintage": "synthetic-2026-12-05",
        "kf_shas": kf_shas,
        "seed": int(CFG["boot"]["seed"]),
        "M": 188,
        "carried": list(carried),
        "family": {
            "pbo": pbo,
            "spa_consistent": 0.05 if carried else 1.0,
            "stepm": {"alpha": 0.10, "rejected_both_all_blocks": list(carried)},
            "dsr": {"M": 188, "by_config": dsr_by_cfg},
        },
        "r3": r3,
        "sensitivities": [],
        "design_verdicts": design_verdicts,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def test_confirm_refuses_on_spec_hash_mismatch(tmp_path: Path) -> None:
    repo, sha = _init_tmp_git_repo(tmp_path)
    spec = repo / "spec.md"
    # Clean match passes
    bt.check_spec_lock(spec, repo_root=repo, expected_sha=sha)
    # Editing spec breaks hash lock
    spec.write_text("tampered spec!\n")
    with pytest.raises(RuntimeError, match="spec lock"):
        bt.check_spec_lock(spec, repo_root=repo, expected_sha=sha)


def test_confirm_refuses_on_dirty_src(tmp_path: Path) -> None:
    repo, sha = _init_tmp_git_repo(tmp_path)
    spec = repo / "spec.md"
    # Unrelated dirty file outside src/beat_qqq*.py is allowed
    (repo / "README.md").write_text("# unrelated edit\n")
    bt.check_spec_lock(spec, repo_root=repo, expected_sha=sha)

    # Modifying a matching file must refuse
    (repo / "src" / "beat_qqq_rules.py").write_text("# dirty edit\n")
    with pytest.raises(RuntimeError, match="uncommitted"):
        bt.check_spec_lock(spec, repo_root=repo, expected_sha=sha)

    # Restore tracked file, add untracked matching file -> must also refuse
    (repo / "src" / "beat_qqq_rules.py").write_text("# clean\n")
    (repo / "src" / "beat_qqq_extra.py").write_text("# untracked\n")
    with pytest.raises(RuntimeError, match="uncommitted"):
        bt.check_spec_lock(spec, repo_root=repo, expected_sha=sha)


def test_confirm_lock_covers_run_yaml_and_kfrench(tmp_path: Path) -> None:
    """LOCK-1: the locked confirm criteria live in config/run.yaml and the parser in
    src/kfrench.py, so uncommitted edits to either refuse the confirm lock too."""
    repo, sha = _init_tmp_git_repo(tmp_path)
    spec = repo / "spec.md"
    for rel in ("config/run.yaml", "src/kfrench.py"):
        f = repo / rel
        clean = f.read_text()
        f.write_text(clean + "# edit\n")
        with pytest.raises(RuntimeError, match="uncommitted"):
            bt.check_spec_lock(spec, repo_root=repo, expected_sha=sha)
        f.write_text(clean)
    bt.check_spec_lock(spec, repo_root=repo, expected_sha=sha)


def test_stage_guard_refuses_dirty_or_unlocked_tree_unless_exploratory(tmp_path: Path) -> None:
    """SEAL-1: design and ETF refuse on uncommitted stage code / parser / run.yaml or a spec
    that does not hash to the lock, unless --exploratory, which returns the problems so the
    run is labelled."""
    repo, sha = _init_tmp_git_repo(tmp_path)
    spec = repo / "spec.md"
    kw = {"spec_path": spec, "repo_root": repo, "expected_sha": sha}
    assert bt.stage_guard("design", exploratory=False, **kw) == []
    (repo / "README.md").write_text("# unrelated edit\n")
    assert bt.stage_guard("etf", exploratory=False, **kw) == []
    (repo / "config" / "run.yaml").write_text("beat_qqq_test: {alpha: 0.10}\n")
    with pytest.raises(RuntimeError, match="--stage design refuses.*config/run.yaml"):
        bt.stage_guard("design", exploratory=False, **kw)
    probs = bt.stage_guard("etf", exploratory=True, **kw)
    assert probs == ["uncommitted changes: config/run.yaml"]
    spec.write_text("edited spec\n")
    with pytest.raises(RuntimeError, match="spec lock mismatch"):
        bt.stage_guard("etf", exploratory=False, **kw)
    assert len(bt.stage_guard("design", exploratory=True, **kw)) == 2


def test_confirm_refuses_download_and_exploratory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEAL-3: --download with confirm refuses before anything is downloaded; --exploratory
    never applies to the sealed stage."""

    def _no_download(*a: object, **k: object) -> Path:
        raise AssertionError("confirm must never download a vintage")

    monkeypatch.setattr(kfrench, "download", _no_download)
    with pytest.raises(RuntimeError, match="--download is not allowed"):
        bt.execute_confirm(CFG, download=True, carried_path=tmp_path / "none.json")
    for flag in ("--download", "--exploratory"):
        with pytest.raises(SystemExit):
            bt.main(["--stage", "confirm", flag])


def test_confirm_hashes_loaded_vintage_even_with_sha_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEAL-3: with `kf_shas_override` and carried configs but no `kf_override`, the vintage
    actually loaded is hashed against the design's kf_shas and refused on a mismatch."""
    repo, sha = _init_tmp_git_repo(tmp_path)
    fake_shas = {"49_Industry_Portfolios_CSV.zip": "a" * 64}
    carried_path = tmp_path / "beat_qqq_carried.json"
    _make_carried_json(carried_path, carried=["A02"], kf_shas=fake_shas, spec_sha=sha)
    vdir = tmp_path / "kf" / "2026-12-07"
    vdir.mkdir(parents=True)
    monkeypatch.setattr(kfrench, "latest_vintage", lambda *a, **k: vdir)
    monkeypatch.setattr(kfrench, "sha256s", lambda d: {"49_Industry_Portfolios_CSV.zip": "f" * 64})

    def _no_load(*a: object, **k: object) -> None:
        raise AssertionError("a vintage with other hashes must not be loaded")

    monkeypatch.setattr(kfrench, "load", _no_load)
    with pytest.raises(RuntimeError, match="sha256 differs"):
        bt.execute_confirm(
            CFG,
            spec_path=repo / "spec.md",
            repo_root=repo,
            expected_spec_sha=sha,
            carried_path=carried_path,
            trials_path=tmp_path / "trials.csv",
            confirm_json_path=None,
            stem=tmp_path / "beat_qqq_test_confirm",
            kf_shas_override=fake_shas,
        )


def test_confirm_refuses_missing_or_mismatched_carried_json(tmp_path: Path) -> None:
    fake_shas = {"49_Industry_Portfolios_CSV.zip": "a" * 64}
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(RuntimeError, match="carried"):
        bt.validate_carried_json(missing, expected_kf_shas=fake_shas)

    bad_spec = tmp_path / "bad_spec.json"
    _make_carried_json(bad_spec, carried=[], kf_shas=fake_shas, spec_sha="0" * 40)
    with pytest.raises(RuntimeError, match="spec_sha"):
        bt.validate_carried_json(bad_spec, expected_kf_shas=fake_shas)

    bad_kf = tmp_path / "bad_kf.json"
    _make_carried_json(bad_kf, carried=[], kf_shas={"49_Industry_Portfolios_CSV.zip": "f" * 64})
    with pytest.raises(RuntimeError, match="kf_shas"):
        bt.validate_carried_json(bad_kf, expected_kf_shas=fake_shas)

    empty_kf = tmp_path / "empty_kf.json"
    _make_carried_json(empty_kf, carried=[], kf_shas={})
    with pytest.raises(RuntimeError, match="kf_shas"):
        bt.validate_carried_json(empty_kf, expected_kf_shas={})

    good = tmp_path / "good.json"
    _make_carried_json(good, carried=[], kf_shas=fake_shas)
    loaded = bt.validate_carried_json(good, expected_kf_shas=fake_shas)
    assert loaded["kf_shas"] == fake_shas

    exploratory = tmp_path / "exploratory.json"
    payload = _make_carried_json(exploratory, carried=[], kf_shas=fake_shas)
    exploratory.write_text(json.dumps({**payload, "exploratory": True}))
    with pytest.raises(RuntimeError, match="EXPLORATORY"):
        bt.validate_carried_json(exploratory, expected_kf_shas=fake_shas)


def test_confirm_refuses_second_run_without_rerun_flag(tmp_path: Path) -> None:
    """Review Focus 5: second confirm run refuses without --rerun; with --rerun marks report & ledger."""
    repo, sha = _init_tmp_git_repo(tmp_path)
    spec = repo / "spec.md"
    fake_shas = {"49_Industry_Portfolios_CSV.zip": "a" * 64}
    carried_path = tmp_path / "beat_qqq_carried.json"
    _make_carried_json(carried_path, carried=[], kf_shas=fake_shas, spec_sha=sha)
    trials = tmp_path / "beat_qqq_trials.csv"
    # A prior design row in the ledger must NOT block the first confirm run
    bt.append_trial(
        trials, stage="design", configs=43, spec_sha=sha, git_sha="abc1234", rerun=False
    )
    stem = tmp_path / "beat_qqq_test_confirm"
    confirm_json = tmp_path / "beat_qqq_confirm.json"

    # First run succeeds (zero-carried fast path, touches no real KF data)
    res1 = bt.execute_confirm(
        CFG,
        spec_path=spec,
        repo_root=repo,
        expected_spec_sha=sha,
        carried_path=carried_path,
        trials_path=trials,
        confirm_json_path=confirm_json,
        stem=stem,
        rerun=False,
        kf_shas_override=fake_shas,
    )
    assert "RE-RUN" not in res1["report_md"]

    # Second run WITHOUT rerun=True must refuse
    with pytest.raises(RuntimeError, match="--rerun"):
        bt.execute_confirm(
            CFG,
            spec_path=spec,
            repo_root=repo,
            expected_spec_sha=sha,
            carried_path=carried_path,
            trials_path=trials,
            confirm_json_path=confirm_json,
            stem=stem,
            rerun=False,
            kf_shas_override=fake_shas,
        )

    # Second run WITH rerun=True succeeds, writes RE-RUN banner & ledger row rerun=true
    res2 = bt.execute_confirm(
        CFG,
        spec_path=spec,
        repo_root=repo,
        expected_spec_sha=sha,
        carried_path=carried_path,
        trials_path=trials,
        confirm_json_path=confirm_json,
        stem=stem,
        rerun=True,
        kf_shas_override=fake_shas,
    )
    assert "RE-RUN" in res2["report_md"]
    assert "RE-RUN" in stem.with_suffix(".md").read_text()
    with trials.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert rows[0]["stage"] == "design"
    assert rows[1]["stage"] == "confirm" and rows[1]["rerun"] == "false"
    assert rows[2]["stage"] == "confirm" and rows[2]["rerun"] == "true"


def test_confirm_verdict_truth_table() -> None:
    """Spec section 8 truth table for C1, C2, R1-R4, PASS (provisional R6), FAIL, UNPROVEN."""

    def base_row(config: str, **overrides: object) -> dict:
        row: dict[str, object] = {
            "config": config,
            "design_verdict": "CARRY",
            "E1_60_B1": 0.08,
            "E2_60_B1": 0.12,
            "E1_84_B1": 0.10,
            "E2_84_B1": 0.15,
            "E1_60_B2": 0.06,
            "E2_60_B2": 0.10,
            "E1_84_B2": 0.07,
            "E2_84_B2": 0.11,
            "C60_mean_B1": 0.002,
            "C84_mean_B1": 0.002,
            "C60_mean_B2": 0.0015,
            "C84_mean_B2": 0.0015,
            "p_C60_worst_B1": 0.01,
            "p_C84_worst_B1": 0.01,
            "p_C60_worst_B2": 0.02,
            "p_C84_worst_B2": 0.02,
            "R1_n_episodes_B1": 5,
            "R1_loeo_min_B1": 0.001,
            "R1_top2_share_B1": 0.40,
            "R1_n_episodes_B2": 5,
            "R1_loeo_min_B2": 0.0008,
            "R1_top2_share_B2": 0.42,
            "R2_pbo": 0.20,
            "R2_dsr": 0.96,
            "R3_pass": True,
            "R4_pass": True,
        }
        row.update(overrides)
        return row

    df = pd.DataFrame(
        [
            base_row("A00", design_verdict="REF"),
            base_row("PASS_STRONG"),
            # Wrong sign at m=84 against B1 only -> FAIL (even though B2 and m=60 are positive)
            base_row("FAIL_B1_84", E1_84_B1=-0.001),
            # Tie E2 == 0 against B2 -> FAIL
            base_row("FAIL_TIE_B2", E2_60_B2=0.0),
            # C_k(60) <= 0 against B1 -> FAIL (even with positive E1/E2)
            base_row("FAIL_C60_NEG", C60_mean_B1=-0.0001),
            # FAIL from design -> FAIL
            base_row("FAIL_DESIGN", design_verdict="FAIL"),
            # With K_c=2, alpha_k = 0.025: p=0.03 at one block -> UNPROVEN (not FAIL)
            base_row("UNP_C1_P", p_C84_worst_B2=0.03),
            # R1 failures: LOEO <= 0 on B1 or top2_share > 0.50 on B2 -> UNPROVEN
            base_row("UNP_R1_LOEO", R1_loeo_min_B1=0.0),
            base_row("UNP_R1_CONC", R1_top2_share_B2=0.51),
            # R2 failure: DSR < 0.50 -> UNPROVEN
            base_row("UNP_R2_DSR", R2_dsr=0.49),
            # R3 failure -> UNPROVEN
            base_row("UNP_R3", R3_pass=False),
            # R4 placebo failure -> UNPROVEN
            base_row("UNP_R4", R4_pass=False),
            # Missing/NaN/None boolean or float gates must NEVER pass or raise TypeError
            base_row("UNP_R3_NAN", R3_pass=np.nan),
            base_row("UNP_R4_NONE", R4_pass=None),
            base_row("UNP_R2_NONE", R2_pbo=None, R2_dsr=None),
            base_row("FAIL_E1_NONE", E1_60_B1=None),
        ]
    )
    out = bt.confirm_verdicts(df, carried_count=2, cfg=CFG).set_index("config")

    assert out.loc["A00", "verdict"] == "REF"
    assert out.loc["PASS_STRONG", "verdict"] == "PASS"
    assert bool(out.loc["PASS_STRONG", "r6_pending"]) is True
    assert bool(out.loc["PASS_STRONG", "R2_strong"]) is True
    assert out.loc["PASS_STRONG", "alpha_k"] == pytest.approx(0.025)

    for k in ("FAIL_B1_84", "FAIL_TIE_B2", "FAIL_C60_NEG", "FAIL_DESIGN", "FAIL_E1_NONE"):
        assert out.loc[k, "verdict"] == "FAIL"
        assert bool(out.loc[k, "r6_pending"]) is False

    for k in (
        "UNP_C1_P",
        "UNP_R1_LOEO",
        "UNP_R1_CONC",
        "UNP_R2_DSR",
        "UNP_R3",
        "UNP_R4",
        "UNP_R3_NAN",
        "UNP_R4_NONE",
        "UNP_R2_NONE",
    ):
        assert out.loc[k, "verdict"] == "UNPROVEN"
        assert bool(out.loc[k, "r6_pending"]) is False

    # Same p=0.03 passes C1 when K_c=1 (alpha_k = 0.05)!
    out_k1 = bt.confirm_verdicts(
        pd.DataFrame([base_row("UNP_C1_P", p_C84_worst_B2=0.03)]), carried_count=1, cfg=CFG
    ).set_index("config")
    assert out_k1.loc["UNP_C1_P", "verdict"] == "PASS"


def test_r1_splice_and_loeo_slices_from_sample_start() -> None:
    """R1 splices confirm+design without double-counting and starts episodes at lo_c (never 1929)."""
    # 1) Pre-sample 1929-style giant peak + 80% crash before lo_c must NOT swallow a later crash
    # Rows 0..19: pre-sample (C is NaN); benchmark rises to 10.0 at row 5 then drops to 2.0 at row 19
    # Rows 20..99: in-sample (C is finite); benchmark rises 2.0 -> 3.0 (row 40), crashes -40% to 1.8
    # (row 45), recovers to 3.0 (row 50), then flat (never exceeds the pre-sample 10.0 peak!).
    T = 100
    lv_target = np.ones(T)
    lv_target[:6] = np.linspace(1.0, 10.0, 6)
    lv_target[6:20] = np.linspace(9.0, 2.0, 14)
    lv_target[20:41] = np.linspace(2.0, 3.0, 21)
    lv_target[41:46] = np.linspace(2.7, 1.8, 5)  # -40% crash inside [20..99]
    lv_target[46:51] = np.linspace(2.1, 3.0, 5)
    lv_target[51:] = 3.0
    r_pool = np.empty(T)
    r_pool[0] = 0.0
    r_pool[1:] = lv_target[1:] / lv_target[:-1] - 1.0

    # Make C positive only during the row 40..50 crash and negative elsewhere -> LOEO MUST catch it!
    c_pool = np.full(T, np.nan)
    c_pool[20:] = -0.01
    c_pool[40:51] = 0.15  # all gain comes from the single in-sample crash episode

    r1 = bt._eval_r1_one_pool(c_pool, r_pool, CFG)
    assert r1["n_episodes"] == 1
    assert r1["loeo_min"] == pytest.approx(-0.01)

    # 2) _splice_pooled_series: confirm bench pre-design, QQQ proxy from design start, no overlap
    me = pd.date_range("1984-01-31", periods=36, freq="ME")
    n_a = 4
    r_conf = np.zeros((36, n_a))
    r_conf[:, 0] = 0.01  # B1
    r_conf[:, 1] = 0.02  # B (B2)
    r_des = np.full((36, n_a), np.nan)
    r_des[21:, 1] = 0.05  # QQQ proxy starts at month 21 (1985-10)

    def _dummy_bed(mret: np.ndarray, col: dict[str, int]) -> bd.Bed:
        z = np.ones((36, n_a))
        panel = bd.SignalPanel(
            assets=("B1", "B", "M", "RF"),
            month_ends=me,
            fill_level=z,
            month_ret=mret,
            me_level=z,
            hi365=z,
            rv_month=z * 0.001,
            vol182=z * 0.15,
            firms=np.full((36, n_a), np.inf),
            alive=np.ones((36, n_a), dtype=bool),
        )
        return bd.Bed(panel, {}, col, ("B",), np.zeros(36), np.array([0]), 35)

    c_bed = _dummy_bed(r_conf, {"B1": 0, "B": 1, "M": 0, "RF": 3})
    d_bed = _dummy_bed(r_des, {"B": 1, "M": 2, "RF": 3})
    c_confirm = np.full(36, np.nan)
    c_confirm[:12] = 0.003  # confirm active months 0..11
    c_design = np.full(36, np.nan)
    c_design[22:] = 0.007  # design active months 22..35 (gap 12..21 stays NaN)

    c_p, r_p = bt._splice_pooled_series(c_confirm, c_design, c_bed, d_bed, "B1")
    np.testing.assert_allclose(c_p[:12], 0.003)
    assert np.isnan(c_p[12:22]).all()
    np.testing.assert_allclose(c_p[22:], 0.007)
    # Continuous benchmark return series: B1 (0.01) before month 21, QQQ proxy (0.05) from 21 onward
    np.testing.assert_allclose(r_p[:21], 0.01)
    np.testing.assert_allclose(r_p[21:], 0.05)


def test_confirm_zero_carried_touches_no_confirm_data_and_writes_final_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With zero carried configs, confirm writes design verdicts as final and touches NO confirm data."""
    repo, sha = _init_tmp_git_repo(tmp_path)
    spec = repo / "spec.md"
    fake_shas = {
        "49_Industry_Portfolios_CSV.zip": "a" * 64,
        "F-F_Research_Data_Factors_CSV.zip": "b" * 64,
    }
    carried_path = tmp_path / "beat_qqq_carried.json"
    _make_carried_json(carried_path, carried=[], kf_shas=fake_shas, spec_sha=sha)

    def _forbidden(*args, **kwargs):
        raise AssertionError("confirm data must NEVER be loaded/simulated when carried == []")

    monkeypatch.setattr(bd, "build_confirm_bed", _forbidden)
    monkeypatch.setattr(kfrench, "load", _forbidden)

    stem = tmp_path / "beat_qqq_test_confirm"
    confirm_json = tmp_path / "beat_qqq_confirm.json"
    trials = tmp_path / "beat_qqq_trials.csv"
    res = bt.execute_confirm(
        CFG,
        spec_path=spec,
        repo_root=repo,
        expected_spec_sha=sha,
        carried_path=carried_path,
        trials_path=trials,
        confirm_json_path=confirm_json,
        stem=stem,
        rerun=False,
        kf_shas_override=fake_shas,
    )

    assert res["confirm_data_touched"] is False
    md = res["report_md"]
    assert "อ่านก่อนอ้าง" in md and "Read Before Quoting" in md
    assert "ZERO CARRIED CONFIGS" in md
    assert "untouched" in md.lower()
    assert sha in md
    assert "a" * 64 in md and "b" * 64 in md
    assert "2 FAIL, 0 PASS, 0 UNPROVEN" in md
    # Check rendered markdown has no blank cells
    a02_rows = [ln for ln in md.splitlines() if ln.startswith("| A02 | ")]
    assert len(a02_rows) == 1 and "|  |" not in a02_rows[0]

    assert stem.with_suffix(".md").exists()
    assert stem.with_suffix(".csv").exists()
    assert stem.with_suffix(".csv.meta.json").exists()
    assert confirm_json.exists()
    c_payload = json.loads(confirm_json.read_text())
    assert c_payload["confirm_data_touched"] is False
    assert c_payload["provisional_pass"] == []
    assert c_payload["verdicts"]["A02"]["verdict"] == "FAIL"
    assert c_payload["verdicts"]["A03"]["verdict"] == "FAIL"

    with trials.open(newline="") as f:
        t_rows = list(csv.DictReader(f))
    assert len(t_rows) == 1
    assert t_rows[0]["stage"] == "confirm" and t_rows[0]["configs"] == "0"


def test_confirm_end_to_end_synthetic_non_empty(tmp_path: Path) -> None:
    """Synthetic end-to-end confirm run with 1 carried config exercises C1, C2, R1-R5 & outputs."""
    kf, closes, _ = _synthetic_design_inputs(seed=77, start="1962-01-02", end="1997-01-31")
    # Adjust closes to span 1962..1997 with splice at 1992-03-10
    idx = kf.ff_d.index
    rng = np.random.default_rng(770)
    base_r = rng.normal(0.00025, 0.011, len(idx))
    ixic = pd.Series(100.0 * np.cumprod(1.0 + base_r), index=idx, name="^IXIC")
    ndx_m = idx >= pd.Timestamp("1985-10-01")
    ndx = pd.Series(100.0 * np.cumprod(1.0 + base_r[ndx_m]), index=idx[ndx_m], name="^NDX")
    qqq_m = idx >= pd.Timestamp("1992-03-10")
    qqq = pd.Series(50.0 * np.cumprod(1.0 + base_r[qqq_m] + 0.00002), index=idx[qqq_m], name="QQQ")
    syn_closes = {"^IXIC": ixic, "^NDX": ndx, "QQQ": qqq}

    syn_cfg = {
        **CFG,
        "qqq_splice": "1992-03-10",
        "confirm": {"first_start": "1968-01", "last_start": "1972-01", "outcome_end": "1978-12"},
        "design": {"first_start": "1985-11", "outcome_end": "1996-12"},
    }
    fake_shas = {"49_Industry_Portfolios_CSV.zip": "c" * 64}
    carried_payload = _make_carried_json(
        tmp_path / "carried.json",
        carried=["A02"],
        kf_shas=fake_shas,
        pbo=0.20,
        dsr_map={"A02": 0.96},
        r3_map={"A02": True},
    )

    res = bt.run_confirm(
        syn_cfg,
        carried_payload=carried_payload,
        kf=kf,
        closes=syn_closes,
        boot_override={"output_B": 29, "input_B": 6, "blocks": ["pw", 12, 24]},
        placebo_override=6,
        r5_configs={"A02": br.CONFIGS["A02"], "A03": br.CONFIGS["A03"]},
        r5_eval_start="1974-01",
    )
    assert res["confirm_data_touched"] is True
    tbl = res["confirm_table"].set_index("config")
    assert "A02" in tbl.index
    assert tbl.loc["A02", "verdict"] in {"PASS", "FAIL", "UNPROVEN"}
    for col in (
        "E1_60_B1",
        "E2_60_B1",
        "E1_84_B1",
        "E2_84_B1",
        "E1_60_B2",
        "E2_60_B2",
        "E1_84_B2",
        "E2_84_B2",
        "p_C60_worst_B1",
        "p_C84_worst_B1",
        "p_C60_worst_B2",
        "p_C84_worst_B2",
        "R1_top2_share_B1",
        "R1_top2_share_B2",
    ):
        assert math.isfinite(float(tbl.loc["A02", col]))

    # R5 exploratory output present and marked exploratory
    assert res["r5"]["exploratory"] is True
    assert res["r5"]["n_blocks"] >= 1

    # Report checks (no blank cells, all spec §10 sections)
    md = res["report_md"]
    assert "อ่านก่อนอ้าง" in md and "Read Before Quoting" in md
    assert bt.SPEC_BLOB_SHA in md
    assert "Per-Block Output Bootstrap" in md
    assert "Path Scorecard" in md
    assert "Flexible Exit" in md
    assert "Full Final Verdict Summary" in md
    assert "R5" in md and "EXPLORATORY" in md
    assert "A02" in md
    a02_rows = [ln for ln in md.splitlines() if ln.startswith("| A02 | ")]
    assert len(a02_rows) >= 6 and all("|  |" not in r for r in a02_rows)

    # Confirm outputs & strict JSON for Task 11 R6
    stem = tmp_path / "confirm_out"
    confirm_json = tmp_path / "beat_qqq_confirm.json"
    trials = tmp_path / "trials.csv"
    bt.write_confirm_outputs(
        res, stem=stem, confirm_json_path=confirm_json, trials_path=trials, rerun=False
    )
    raw = json.dumps(res["confirm_payload"], allow_nan=False)
    parsed = json.loads(raw)
    assert parsed["confirm_data_touched"] is True
    assert "A02" in parsed["verdicts"] and "A03" in parsed["verdicts"]
    assert stem.with_suffix(".csv.meta.json").exists()

    # Spec appendix ก: A09 uses min_months=60 in confirm stage
    a09_confirm = bt._rule_for_confirm("A09")
    assert isinstance(a09_confirm, br.VolManaged) and a09_confirm.min_months == 60


# ---- Task 11: ETF stage (Part B), DRAM stresses, shocks, abandonment, THB & R6 ---------


def _synthetic_etf_stage_inputs(
    seed: int = 303, start: str = "2000-01-03", end: str = "2022-12-30"
) -> dict:
    """Offline synthetic ETF universe + MEM variants + RF + DEXTHUS + KF spanning 2000s-2020s."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)

    def walk(mu: float, sig: float, p0: float = 100.0, s_idx: pd.DatetimeIndex = idx) -> pd.Series:
        r = rng.normal(mu, sig, len(s_idx))
        return pd.Series(p0 * np.cumprod(1.0 + r), index=s_idx)

    # Inject a deterministic >35% market drawdown in 2008 so contribution shocks fire
    spy_r = rng.normal(0.0003, 0.009, n)
    crash_mask = (idx >= pd.Timestamp("2008-03-01")) & (idx <= pd.Timestamp("2008-11-30"))
    spy_r[crash_mask] = -0.004
    spy = pd.Series(100.0 * np.cumprod(1.0 + spy_r), index=idx, name="SPY")

    qqq_r = spy_r * 1.1 + rng.normal(0.00005, 0.005, n)
    qqq = pd.Series(50.0 * np.cumprod(1.0 + qqq_r), index=idx, name="QQQ")

    etf_cfg = load_run_config()["beat_qqq_test"]
    u1_tks = list(etf_cfg["etf_universe"]["u1"])
    u2_tks = list(dict.fromkeys(etf_cfg["etf_universe"]["u2"].values()))
    named_tks = ["SMH", "VGT", "IGV", "CIBR"]
    closes: dict[str, pd.Series] = {"QQQ": qqq, "SPY": spy}
    for j, tk in enumerate(dict.fromkeys([*u1_tks, *u2_tks, *named_tks])):
        if tk in closes:
            continue
        mu = 0.00035 if tk in ("SMH", "VGT", "XLK", "IGV") else 0.00022
        if tk == "XLRE":
            s_idx = idx[idx >= pd.Timestamp("2015-10-01")]
        elif tk == "XLC":
            s_idx = idx[idx >= pd.Timestamp("2018-06-01")]
        elif tk == "CIBR":
            s_idx = idx[idx >= pd.Timestamp("2015-07-01")]
        else:
            s_idx = idx
        closes[tk] = walk(mu + 0.00001 * (j % 5), 0.013, 40.0 + j, s_idx=s_idx)

    # Memory makers (starting 2003-12)
    m_idx = idx[idx >= pd.Timestamp("2003-12-01")]
    mu_s = walk(0.00055, 0.022, 15.0, s_idx=m_idx)
    sk_s = walk(0.00050, 0.020, 25000.0, s_idx=m_idx)
    ss_s = walk(0.00045, 0.016, 35000.0, s_idx=m_idx)
    krw_fx = pd.Series(1150.0 + 100.0 * np.sin(np.linspace(0, 6, len(m_idx))), index=m_idx)
    closes.update({"MU": mu_s, "000660.KS": sk_s, "005930.KS": ss_s, "KRW=X": krw_fx})

    full_cfg = load_run_config()
    mem_variants = bd.build_mem_variants(closes, full_cfg["leverage_test"], etf_cfg)
    rf_daily = pd.Series(0.0001, index=idx, name="RF")
    dexthus = pd.Series(32.0 + 6.0 * np.sin(np.linspace(0, 8, n)), index=idx, name="DEXTHUS")

    # Tiny synthetic KFData covering U2 industry names for tracking table
    u2_inds = list(etf_cfg["etf_universe"]["u2"].keys())
    ind49_d = pd.DataFrame(
        {
            ind: closes[etf_cfg["etf_universe"]["u2"][ind]].pct_change().reindex(idx).fillna(0.0)
            + rng.normal(0.0, 0.002, n)
            for ind in u2_inds
        },
        index=idx,
    )
    ind49_m = bd.compound_monthly(ind49_d)
    empty_m = pd.DataFrame(index=ind49_m.index)
    kf = kfrench.KFData(
        ind49_d=ind49_d,
        ind49_m=ind49_m,
        ind49_m_xd=ind49_m,
        firms49_m=pd.DataFrame(30.0, index=ind49_m.index, columns=ind49_m.columns),
        size49_m=pd.DataFrame(500.0, index=ind49_m.index, columns=ind49_m.columns),
        ind10_d=ind49_d.iloc[:, :2],
        ind10_m=ind49_m.iloc[:, :2],
        ind10_m_xd=ind49_m.iloc[:, :2],
        firms10_m=pd.DataFrame(30.0, index=ind49_m.index, columns=ind49_m.columns[:2]),
        p6_d=ind49_d.iloc[:, :2],
        p6_m=empty_m,
        p6_m_xd=empty_m,
        ff_d=pd.DataFrame({"Mkt-RF": spy_r, "SMB": 0.0, "HML": 0.0, "RF": 0.0001}, index=idx),
        ff_m=empty_m,
    )
    return {
        "closes": closes,
        "mem_variants": mem_variants,
        "rf_daily": rf_daily,
        "dexthus": dexthus,
        "kf": kf,
    }


def _flat_bed_for_stress(
    n_months: int = 100,
    *,
    mem_rets: np.ndarray | None = None,
    smh_rets: np.ndarray | None = None,
    qqq_rets: np.ndarray | None = None,
    spy_rets: np.ndarray | None = None,
    rf_rets: np.ndarray | None = None,
    cost: float = 0.0015,
) -> bd.Bed:
    """Deterministic synthetic ETF bed on monthly rows (exact fill-to-fill returns & levels)."""
    me = pd.date_range("2004-01-31", periods=n_months, freq="ME")
    fills = pd.DatetimeIndex([*(d + pd.offsets.BDay(1) for d in me[:-1]), pd.NaT])
    assets = ("SMH", "VGT", "IGV", "MEM", "B", "M", "RF")
    n_a = len(assets)
    mret = np.zeros((n_months, n_a))
    mret[:, 0] = 0.01 if smh_rets is None else smh_rets
    mret[:, 1] = 0.008
    mret[:, 2] = 0.006
    mret[:, 3] = 0.01 if mem_rets is None else mem_rets
    mret[:, 4] = 0.01 if qqq_rets is None else qqq_rets
    mret[:, 5] = 0.008 if spy_rets is None else spy_rets
    mret[:, 6] = 0.001 if rf_rets is None else rf_rets
    mret[-2:, :] = np.nan

    # Levels consistent with monthly returns (month-end level[t] = prod_{0..t-1}(1+r))
    lv = np.ones((n_months, n_a))
    for t in range(1, n_months):
        r_prev = np.nan_to_num(mret[t - 1], nan=0.0)
        lv[t] = lv[t - 1] * (1.0 + r_prev)
    hi365 = np.empty_like(lv)
    for t in range(n_months):
        hi365[t] = lv[max(0, t - 12) : t + 1].max(axis=0)

    panel = bd.SignalPanel(
        assets=assets,
        month_ends=me,
        fill_level=lv.copy(),
        month_ret=mret,
        me_level=lv,
        hi365=hi365,
        rv_month=np.full((n_months, n_a), 0.0002),
        vol182=np.full((n_months, n_a), 0.15),
        firms=np.full((n_months, n_a), np.inf),
        alive=np.ones((n_months, n_a), dtype=bool),
        month_ok=np.ones((n_months, n_a), dtype=bool),
        fills=fills,
    )
    costs = np.full(n_months, cost)
    costs[-1] = np.nan
    last_out = n_months - 3
    starts = np.array([0], dtype=int)
    return bd.Bed(
        panel=panel,
        universes={
            "u1": np.array([], dtype=int),
            "u2": np.array([0, 2]),
            "kf49": np.array([]),
            "kf10": np.array([]),
        },
        col={"B": 4, "M": 5, "RF": 6},
        benchmarks=("B",),
        costs=costs,
        starts=starts,
        last_outcome=last_out,
    )


def test_closure_moves_to_smh_after_one_cash_month() -> None:
    n_m = 95
    mem_r = np.full(n_m, 0.01)
    # MEM crashes in months 8 & 9 -> hits deepest drawdown at month-end 10 (age 10)
    mem_r[8] = -0.25
    mem_r[9] = -0.30
    # After closure, MEM surges wildly (must NOT be earned after age 10!)
    mem_r[10:] = 0.20

    smh_r = np.full(n_m, 0.01)
    smh_r[10] = 0.05  # month 10 (cash month): cohort must earn RF, NOT SMH!
    smh_r[11] = 0.12  # month 11 (moved into SMH): cohort MUST earn SMH!
    smh_r[12:] = 0.02

    rf_r = np.full(n_m, 0.001)
    rf_r[10] = 0.005  # distinct RF return during the 1-month cash parking

    bed = _flat_bed_for_stress(n_m, mem_rets=mem_r, smh_rets=smh_r, rf_rets=rf_r, cost=0.0015)
    etf_cfg = load_run_config()["beat_qqq_test"]
    h1 = bt.NamedPortfolioRule("H1", weights={"MEM": 1.0}, mode="drift")

    # Use lump-only schedule (1.0 at age 0, 0 after) to verify exact month-by-month returns
    lump_only = np.zeros(84)
    lump_only[0] = 1.0
    res, closure_ages = bt.simulate_closure(
        h1, bed, etf_cfg, starts=np.array([0]), contrib=lump_only
    )
    assert int(closure_ages[0]) == 10
    k = 0.0015
    # Before closure: earns MEM identically
    np.testing.assert_allclose(res.cohort_ret[0, 1:10], mem_r[1:10], rtol=1e-12)
    # Month 10 (closure fill -> fill 11): pays 1-side sell cost k on MEM, earns RF (0.005)
    assert res.cohort_ret[0, 10] == pytest.approx((1.0 - k) * (1.0 + rf_r[10]) - 1.0, rel=1e-12)
    # Month 11 (reinvest cash -> SMH): pays 1-side buy cost k on SMH, earns SMH (0.12)
    assert res.cohort_ret[0, 11] == pytest.approx((1.0 - k) * (1.0 + smh_r[11]) - 1.0, rel=1e-12)
    # Month 12+ (held in SMH): earns SMH (0.02), never MEM (0.20)
    np.testing.assert_allclose(res.cohort_ret[0, 12:20], smh_r[12:20], rtol=1e-12)

    # Multi-sleeve H2: after closure + 1m cash, MEM weight merges into SMH
    h2 = bt.NamedPortfolioRule(
        "H2", weights={"SMH": 0.35, "MEM": 0.30, "VGT": 0.20, "IGV": 0.15}, mode="deep_dip"
    )
    res_h2, c_ages_h2 = bt.simulate_closure(h2, bed, etf_cfg, starts=np.array([0]))
    assert int(c_ages_h2[0]) == 10
    assert np.isfinite(res_h2.wealth).all()
    # Without MEM surge after month 10, closed H2 must have much lower wealth than disciplined H2
    res_h2_disc = bt.sim.simulate(h2, bed, starts=np.array([0]))
    assert res_h2.wealth[0, 60] < res_h2_disc.wealth[0, 60]


def test_closure_separate_dd_horizon_60_vs_84_and_monotone_floor() -> None:
    n_m = 95
    mem_r = np.full(n_m, 0.01)
    # Moderate -35% crash at age 30 (inside m=60), followed by recovery to new peak,
    # then deeper -60% crash at age 70 (only inside m=84).
    mem_r[29] = -0.35
    mem_r[30:40] = 0.08
    mem_r[69] = -0.60
    mem_r[70:] = 0.10
    smh_r = np.full(n_m, 0.01)
    bed = _flat_bed_for_stress(n_m, mem_rets=mem_r, smh_rets=smh_r, cost=0.0015)
    etf_cfg = load_run_config()["beat_qqq_test"]
    h1 = bt.NamedPortfolioRule("H1", weights={"MEM": 1.0}, mode="drift")
    lump_only = np.zeros(84)
    lump_only[0] = 1.0

    res_disc = bt.sim.simulate(h1, bed, starts=np.array([0]), contrib=lump_only)
    res_60, ages_60 = bt.simulate_closure(
        h1, bed, etf_cfg, starts=np.array([0]), contrib=lump_only, dd_horizon=60
    )
    res_84, ages_84 = bt.simulate_closure(
        h1, bed, etf_cfg, starts=np.array([0]), contrib=lump_only, dd_horizon=84
    )
    # 5Y horizon closes at age 30 (does not leak year 6-7 crash or escape closure)
    assert int(ages_60[0]) == 30
    assert res_60.wealth[0, 60] < res_disc.wealth[0, 60]
    # 7Y horizon closes at age 70 (leaves m=60 untouched, alters m=84)
    assert int(ages_84[0]) == 70
    assert res_84.wealth[0, 60] == pytest.approx(res_disc.wealth[0, 60], rel=1e-12)
    assert res_84.wealth[0, 84] < res_disc.wealth[0, 84]

    # Monotone non-decreasing MEM still closes at age >= 1 (never 0)
    bed_mono = _flat_bed_for_stress(n_m, mem_rets=np.full(n_m, 0.01), cost=0.0015)
    _, ages_mono = bt.simulate_closure(
        h1, bed_mono, etf_cfg, starts=np.array([0]), contrib=lump_only, dd_horizon=60
    )
    assert int(ages_mono[0]) >= 1


def test_contribution_pause_starts_at_first_30pct_drawdown_month() -> None:
    n_m = 115
    spy_r = np.full(n_m, 0.005)
    # Months 10, 11 drop SPY sharply so at month-end 12 (age 12 for start 0) DD <= -30%.
    # With +0.5%/mo afterwards, the 12-month peak rolls off after row 22 so rows 12..22 stay <= -30%
    # and row 23+ recovers above -30%.
    spy_r[10] = -0.20
    spy_r[11] = -0.20  # (0.8)*(0.8) = 0.64 -> DD = -36% at row 12
    bed = _flat_bed_for_stress(n_m, spy_rets=spy_r)
    etf_cfg = load_run_config()["beat_qqq_test"]

    # Confirm start 15 truly begins mid-crash (both row 14 and row 15 have DD <= -30%)
    m_col = bed.col["M"]
    dd_spy = bed.panel.me_level[:, m_col] / bed.panel.hi365[:, m_col] - 1.0
    assert dd_spy[14] <= -0.30 and dd_spy[15] <= -0.30
    assert (dd_spy[24:] > -0.30).all()

    # Start 0 hits at age 12; start 12 hits at age 0 (entry); start 15 hits at age 0 (mid-crash);
    # start 24 starts post-recovery and never hits -30%.
    starts = np.array([0, 12, 15, 24], dtype=int)
    c_p6, hit_p6 = bt.build_contribution_shock(bed, starts, etf_cfg, kind="pause", months=6)
    assert list(hit_p6) == [12, 0, 0, -1]
    assert c_p6.shape == (4, 84)
    np.testing.assert_allclose(c_p6.sum(axis=1), 1.0, rtol=1e-12)
    # Cohort 0: ages 12..17 paused (0.0), age 18 resumes with same rate as age 11, ages 60+ still 0
    np.testing.assert_allclose(c_p6[0, 12:18], 0.0)
    assert c_p6[0, 18] == pytest.approx(c_p6[0, 11], rel=1e-12)
    np.testing.assert_allclose(c_p6[0, 60:], 0.0)
    # Cohort 1 (entry at age 0) & Cohort 2 (mid-crash at age 0): lump preserved, ages 1..5 paused
    for ci in (1, 2):
        assert c_p6[ci, 0] > 0.0
        np.testing.assert_allclose(c_p6[ci, 1:6], 0.0)
        assert c_p6[ci, 6] > 0.0
    # Cohort 3 (post-recovery, never hits -30%): identical to default cash_schedule
    np.testing.assert_allclose(c_p6[3], bt.sim.cash_schedule(etf_cfg), rtol=1e-12)

    # Pause 12m
    c_p12, _ = bt.build_contribution_shock(bed, starts, etf_cfg, kind="pause", months=12)
    np.testing.assert_allclose(c_p12[0, 12:24], 0.0)
    assert c_p12[0, 24] == pytest.approx(c_p12[0, 11], rel=1e-12)

    # Cut 50% for 12m
    c_cut, _ = bt.build_contribution_shock(
        bed, starts, etf_cfg, kind="cut", months=12, cut_frac=0.50
    )
    np.testing.assert_allclose(c_cut[0, 12:24], 0.50 * c_cut[0, 11], rtol=1e-12)
    assert c_cut[0, 24] == pytest.approx(c_cut[0, 11], rel=1e-12)


def test_abandonment_switches_once_and_stays_in_qqq() -> None:
    etf_cfg = load_run_config()["beat_qqq_test"]
    n_m = 95
    # Case A: W_k / W_B <= 0.75 trigger (QQQ flat 0%, MEM falls so W_k/W_B <= 0.75 at age 5, then MEM moons)
    qqq_r = np.full(n_m, 0.005)
    mem_r = np.full(n_m, 0.005)
    mem_r[0:5] = -0.06  # after 5 months, rel wealth drops below 0.75
    mem_r[5:] = 0.15  # massive rally AFTER abandonment -> abandoned investor MUST miss it!

    bed = _flat_bed_for_stress(n_m, mem_rets=mem_r, qqq_rets=qqq_r, cost=0.0015)
    h1 = bt.NamedPortfolioRule("H1", weights={"MEM": 1.0}, mode="drift")
    lump_only = np.zeros(84)
    lump_only[0] = 1.0
    res_b = bt.sim.simulate(br.NULL_RULE, bed, starts=np.array([0]), contrib=lump_only)
    res_disc = bt.sim.simulate(h1, bed, starts=np.array([0]), contrib=lump_only)
    res_ab, ab_age = bt.simulate_abandonment(
        h1, bed, res_b, etf_cfg, starts=np.array([0]), contrib=lump_only
    )
    trig = int(ab_age[0])
    assert 1 <= trig <= 6
    # Before trigger: identical to disciplined run
    np.testing.assert_allclose(
        res_ab.cohort_ret[0, :trig], res_disc.cohort_ret[0, :trig], rtol=1e-12
    )
    # At trigger: liquidated 100% into QQQ paying two-way cost (2*k)
    k = 0.0015
    assert res_ab.cohort_ret[0, trig] == pytest.approx(
        (1.0 - 2.0 * k) * (1.0 + qqq_r[trig]) - 1.0, rel=1e-12
    )
    # After trigger: stays 100% in QQQ forever, never switches back even as MEM returns +15%/mo
    np.testing.assert_allclose(res_ab.cohort_ret[0, trig + 1 :], qqq_r[trig + 1 : 84], rtol=1e-12)
    assert res_ab.wealth[0, 60] < res_disc.wealth[0, 60] * 0.1

    # Case B: TWR DD <= -0.50 trigger when W_k / W_B == 1.0 (both crash together)
    crash_r = np.full(n_m, 0.005)
    crash_r[2:5] = -0.25  # (0.75)^3 = 0.421875 -> TWR DD = -57.8% <= -50%
    bed_dd = _flat_bed_for_stress(n_m, mem_rets=crash_r, qqq_rets=crash_r, cost=0.0015)
    res_b_dd = bt.sim.simulate(br.NULL_RULE, bed_dd, starts=np.array([0]), contrib=lump_only)
    _, ab_age_dd = bt.simulate_abandonment(
        h1, bed_dd, res_b_dd, etf_cfg, starts=np.array([0]), contrib=lump_only
    )
    assert int(ab_age_dd[0]) == 5

    # Case C: Never triggers -> identical to disciplined run
    calm_r = np.full(n_m, 0.01)
    bed_calm = _flat_bed_for_stress(n_m, mem_rets=calm_r, qqq_rets=calm_r, cost=0.0015)
    res_b_c = bt.sim.simulate(br.NULL_RULE, bed_calm, starts=np.array([0]), contrib=lump_only)
    res_d_c = bt.sim.simulate(h1, bed_calm, starts=np.array([0]), contrib=lump_only)
    res_a_c, ab_age_c = bt.simulate_abandonment(
        h1, bed_calm, res_b_c, etf_cfg, starts=np.array([0]), contrib=lump_only
    )
    assert int(ab_age_c[0]) == -1
    np.testing.assert_allclose(res_a_c.wealth, res_d_c.wealth, rtol=1e-12)


def test_r6_can_only_downgrade() -> None:
    confirm_payload = {
        "verdicts": {
            "A00": {
                "verdict": "REF",
                "reason": "reference",
                "r6_pending": False,
                "source_stage": "design",
            },
            "PASS_OK": {
                "verdict": "PASS",
                "reason": "provisional PASS",
                "r6_pending": True,
                "source_stage": "confirm",
            },
            "PASS_ZERO": {
                "verdict": "PASS",
                "reason": "provisional PASS",
                "r6_pending": True,
                "source_stage": "confirm",
            },
            "PASS_NEG_E1": {
                "verdict": "PASS",
                "reason": "provisional PASS",
                "r6_pending": True,
                "source_stage": "confirm",
            },
            "PASS_NEG_E2": {
                "verdict": "PASS",
                "reason": "provisional PASS",
                "r6_pending": True,
                "source_stage": "confirm",
            },
            "PASS_MISSING": {
                "verdict": "PASS",
                "reason": "provisional PASS",
                "r6_pending": True,
                "source_stage": "confirm",
            },
            "UNP_GOOD_ETF": {
                "verdict": "UNPROVEN",
                "reason": "failed C1",
                "r6_pending": False,
                "source_stage": "confirm",
            },
            "FAIL_GOOD_ETF": {
                "verdict": "FAIL",
                "reason": "wrong sign",
                "r6_pending": False,
                "source_stage": "design",
            },
        }
    }
    u1_metrics = {
        "PASS_OK": {"E1_60": 0.04, "E2_60": 0.08, "E1_84": 0.05, "E2_84": 0.10},
        "PASS_ZERO": {"E1_60": 0.0, "E2_60": 0.0, "E1_84": 0.0, "E2_84": 0.0},
        "PASS_NEG_E1": {"E1_60": 0.04, "E2_60": 0.08, "E1_84": -0.001, "E2_84": 0.10},
        "PASS_NEG_E2": {"E1_60": 0.04, "E2_60": -0.01, "E1_84": 0.05, "E2_84": 0.10},
        "UNP_GOOD_ETF": {"E1_60": 0.25, "E2_60": 0.40, "E1_84": 0.30, "E2_84": 0.45},
        "FAIL_GOOD_ETF": {"E1_60": 0.25, "E2_60": 0.40, "E1_84": 0.30, "E2_84": 0.45},
    }
    df = bt.apply_r6_downgrade(confirm_payload, u1_metrics).set_index("config")

    assert df.loc["A00", "final_verdict"] == "REF"
    assert df.loc["PASS_OK", "final_verdict"] == "PASS"
    assert df.loc["PASS_OK", "r6_status"] == "PASS"
    # Boundary >= 0 passes R6
    assert df.loc["PASS_ZERO", "final_verdict"] == "PASS"
    # Failures & missing downgrade PASS -> UNPROVEN
    assert df.loc["PASS_NEG_E1", "final_verdict"] == "UNPROVEN"
    assert df.loc["PASS_NEG_E2", "final_verdict"] == "UNPROVEN"
    assert df.loc["PASS_MISSING", "final_verdict"] == "UNPROVEN"
    # NEVER upgrades UNPROVEN or FAIL even with giant positive ETF outcomes
    assert df.loc["UNP_GOOD_ETF", "final_verdict"] == "UNPROVEN"
    assert df.loc["FAIL_GOOD_ETF", "final_verdict"] == "FAIL"


def test_run_etf_end_to_end_synthetic(tmp_path: Path) -> None:
    """Synthetic end-to-end ETF stage verifying H1-H4, stresses, shocks, LOO, THB, abandon, decades & outputs."""
    syn = _synthetic_etf_stage_inputs(seed=404)
    etf_cfg = load_run_config()["beat_qqq_test"]
    confirm_payload = {
        "spec_sha": bt.SPEC_BLOB_SHA,
        "git_sha": "abc1234",
        "generated_utc": "2026-12-06T00:00:00+00:00",
        "rerun": False,
        "kf_vintage": "synthetic",
        "kf_shas": {"49_Industry_Portfolios_CSV.zip": "a" * 64},
        "seed": int(etf_cfg["boot"]["seed"]),
        "M": 188,
        "carried": ["A02"],
        "confirm_data_touched": True,
        "provisional_pass": ["A02"],
        "verdicts": {
            "A00": {
                "verdict": "REF",
                "reason": "reference",
                "r6_pending": False,
                "source_stage": "design",
            },
            "A02": {
                "verdict": "PASS",
                "reason": "provisional PASS",
                "r6_pending": True,
                "source_stage": "confirm",
            },
            "A03": {
                "verdict": "FAIL",
                "reason": "wrong sign",
                "r6_pending": False,
                "source_stage": "design",
            },
        },
        "confirm_rows": [],
    }
    res = bt.run_etf(
        etf_cfg,
        closes=syn["closes"],
        mem_variants=syn["mem_variants"],
        rf_daily=syn["rf_daily"],
        dexthus=syn["dexthus"],
        kf=syn["kf"],
        confirm_payload=confirm_payload,
        u1_configs={"A02": br.CONFIGS["A02"], "A03": br.CONFIGS["A03"]},
        boot_override={"output_B": 19, "input_B": 6, "cohort_B": 19, "blocks": ["pw", 12, 24]},
    )

    # H1-H4 are descriptive hypotheses only — NEVER PASS
    named = res["named_table"].set_index("config")
    for h in ("H1", "H2", "H3", "H4"):
        assert h in named.index
        assert named.loc[h, "verdict"] == "HYPOTHESIS"
        assert math.isfinite(float(named.loc[h, "E1_lo_60"]))
        assert math.isfinite(float(named.loc[h, "E1_hi_60"]))
        assert math.isfinite(float(named.loc[h, "E1_lo_84"]))
        assert math.isfinite(float(named.loc[h, "E1_hi_84"]))

    # DRAM stress matrix covers both proxies, swap spread, all drag levels and closure
    ds = res["dram_stress"]
    assert set(ds["proxy"].unique()) == {"equal", "kr_45_45_10"}
    assert {
        "drag_0pct",
        "base_with_swap",
        "drag_-3pct",
        "drag_-8pct",
        "drag_-15pct",
        "closure_to_SMH_1m_cash",
    }.issubset(set(ds["scenario"].unique()))

    # Contribution shocks cover pause_6m, pause_12m, cut_50_12m and actually triggered on 2008 crash
    cs = res["contrib_shocks"]
    assert {"pause_6m", "pause_12m", "cut_50_12m"}.issubset(set(cs["scenario"].unique()))
    assert (cs["n_hit"] > 0).any()

    # Leave-one-sleeve-out covers H2, H3, H4 with fragile boolean flag
    loo = res["loo"]
    assert {"H2", "H3", "H4"}.issubset(set(loo["config"].unique()))
    assert "fragile" in loo.columns

    # THB row present with rank comparison
    thb = res["thb"]
    assert not thb.empty and "rank_changed" in thb.columns

    # Abandonment row present side-by-side (with separate 60m & 84m abandonment counts)
    ab = res["abandonment"]
    assert not ab.empty and {"H1", "H2", "H3", "H4"}.issubset(set(ab["config"].unique()))
    assert {"n_ab_60", "n_ab_84"}.issubset(ab.columns)
    assert {"closure_age_med_60", "closure_age_med_84"}.issubset(ds.columns)

    # U2 tracking table present before U2 usage
    assert not res["u2_tracking"].empty
    assert {"monthly_corr", "tracking_error_ann", "ann_return_gap"}.issubset(
        res["u2_tracking"].columns
    )

    # Decade breakdowns present for main tables AND all 5 stress tables (2000s, 2010s)
    for dk in ("named", "u1", "u2", "dram_stress", "contrib_shocks", "loo", "thb", "abandonment"):
        dec_df = res["decades"][dk]
        assert not dec_df.empty, f"missing decade breakdown for {dk}"
        assert {"2000s", "2010s"}.issubset(set(dec_df["decade"].unique())), dk

    # Report markdown checks: all required sections, ZERO blank cells, ZERO raw tuple rows
    md = res["report_md"]
    assert "อ่านก่อนอ้าง" in md and "Read Before Quoting" in md
    assert bt.SPEC_BLOB_SHA in md
    assert "R6" in md and "H1" in md and "H4" in md
    assert "A11_v1" in md and "ci_src" in md
    assert "Leave-One-Sleeve-Out" in md
    assert "DEXTHUS" in md and "Abandonment" in md
    assert "DRAM Stress Matrix — By Decade of Cohort Start" in md
    assert "Contribution Shocks — By Decade of Cohort Start" in md
    assert "Leave-One-Sleeve-Out — By Decade of Cohort Start" in md
    assert "THB Cash-Flow Sensitivity — By Decade of Cohort Start" in md
    assert "Behavioral Abandonment — By Decade of Cohort Start" in md
    assert "|  |" not in md
    assert "| ('" not in md
    h1_rows = [ln for ln in md.splitlines() if ln.startswith("| H1 | ")]
    assert len(h1_rows) >= 2 and all("|  |" not in r for r in h1_rows)

    # Write outputs and verify strict JSON (no NaN/Inf)
    stem = tmp_path / "etf_out"
    etf_json = tmp_path / "beat_qqq_etf.json"
    trials = tmp_path / "trials.csv"
    bt.write_etf_outputs(res, stem=stem, etf_json_path=etf_json, trials_path=trials, rerun=False)
    assert stem.with_suffix(".md").exists()
    assert stem.with_suffix(".csv").exists()
    assert stem.with_suffix(".csv.meta.json").exists()
    parsed = json.loads(etf_json.read_text())
    assert parsed["spec_sha"] == bt.SPEC_BLOB_SHA
    assert "final_verdicts" in parsed and "named_summary" in parsed


def test_read_confirm_payload_and_run_etf_reject_bad_spec_sha(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(RuntimeError, match="missing confirmation JSON"):
        bt._read_confirm_payload(missing)

    bad_path = tmp_path / "bad_confirm.json"
    bad_path.write_text(json.dumps({"spec_sha": "0" * 40, "verdicts": {}}))
    with pytest.raises(RuntimeError, match="spec_sha mismatch"):
        bt._read_confirm_payload(bad_path)

    syn = _synthetic_etf_stage_inputs(seed=405)
    etf_cfg = load_run_config()["beat_qqq_test"]
    with pytest.raises(RuntimeError, match="spec_sha mismatch"):
        bt.run_etf(
            etf_cfg,
            closes=syn["closes"],
            mem_variants=syn["mem_variants"],
            rf_daily=syn["rf_daily"],
            dexthus=syn["dexthus"],
            kf=syn["kf"],
            confirm_payload={"spec_sha": "0" * 40, "carried": [], "verdicts": {}},
        )


def test_load_etf_inputs_aborts_on_missing_u1_spdr_and_warns_on_u2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import collect
    import fred

    syn = _synthetic_etf_stage_inputs(seed=406)
    full_cfg = load_run_config()
    etf_cfg = full_cfg["beat_qqq_test"]
    vdir = tmp_path / "2026-12-06"
    vdir.mkdir()
    cpath = tmp_path / "confirm.json"
    cpath.write_text(
        json.dumps(
            {
                "spec_sha": bt.SPEC_BLOB_SHA,
                "kf_shas": {"49_Industry_Portfolios_CSV.zip": "old" + "0" * 61},
                "verdicts": {},
            }
        )
    )
    monkeypatch.setattr(bt.kfrench, "latest_vintage", lambda: vdir)
    monkeypatch.setattr(bt.kfrench, "load", lambda _: syn["kf"])
    monkeypatch.setattr(
        bt.kfrench, "sha256s", lambda _: {"49_Industry_Portfolios_CSV.zip": "new" + "1" * 61}
    )
    monkeypatch.setattr(collect, "_download", lambda tks, period: {"raw": tks})
    monkeypatch.setattr(fred, "fetch_fred_series", lambda sid, as_of=None: syn["dexthus"])

    # Missing ANY U1 SPDR (e.g. XLK) must abort with DataGateError
    no_xlk = {k: v for k, v in syn["closes"].items() if k != "XLK"}
    monkeypatch.setattr(collect, "completed_closes", lambda raw, as_of: no_xlk)
    with pytest.raises(bd.DataGateError, match="XLK"):
        bt._load_etf_inputs(etf_cfg, full_cfg, as_of=None, confirm_path=cpath)

    # Missing a U2-only ticker (e.g. WOOD) warns instead of crashing, and KF SHA diff warns too
    no_wood = {k: v for k, v in syn["closes"].items() if k != "WOOD"}
    monkeypatch.setattr(collect, "completed_closes", lambda raw, as_of: no_wood)
    _, _, _, _, _, _, warnings = bt._load_etf_inputs(
        etf_cfg, full_cfg, as_of=None, confirm_path=cpath
    )
    assert any("WOOD" in w for w in warnings)
    assert any("SHA-256" in w for w in warnings)


# ---- ETF lookback (ETF-1 / ETF-2), R6 not translatable (ETF-4), ETF-3 test gaps ---------


def _pre_qqq_closes(seed: int = 9) -> dict[str, pd.Series]:
    """SPDRs list 1998-12-22, QQQ 1999-03-10 and SPY 1998-01-02, as in the real data."""
    rng = np.random.default_rng(seed)
    end = "2012-12-31"

    def walk(start: str, p0: float) -> pd.Series:
        idx = pd.bdate_range(start, end)
        return pd.Series(p0 * np.cumprod(1.0 + rng.normal(0.0003, 0.012, len(idx))), index=idx)

    closes = {"QQQ": walk("1999-03-10", 50.0), "SPY": walk("1998-01-02", 90.0)}
    for j, tk in enumerate(("XLB", "XLE", "XLK", "XLV")):
        closes[tk] = walk("1998-12-22", 20.0 + j)
    return closes


def test_etf_bed_keeps_each_etfs_own_history_for_signals_only() -> None:
    """ETF-2: the SPDRs' 1998-12..1999-03 history stays in the bed for signals and the
    listing gate, while B (QQQ) has no outcome before 1999-03-10 and the first cohort still
    starts once QQQ has 12 complete months (label 2000-04)."""
    bed = bd.build_etf_bed(_pre_qqq_closes(), CFG, universe_map="u1")
    p = bed.panel
    assert p.month_ends[0] == pd.Timestamp("1998-12-31")
    b, xlb = bed.col["B"], p.assets.index("XLB")
    pre = p.month_ends < pd.Timestamp("1999-03-01")
    assert np.isnan(p.month_ret[pre, b]).all() and np.isfinite(p.me_level[pre, xlb]).all()
    assert p.fills is not None
    assert str(p.fills[int(bed.starts[0])].to_period("M")) == "2000-04"
    # Listing gate: 12 complete months from 1999-01 -> listed at the 1999-12 month-end.
    listed = p.month_ends[np.isposinf(p.firms[:, xlb])][0]  # firms 0 = unlisted
    assert listed == pd.Timestamp("1999-12-31")
    # 60-month lookback is met at the 2003-12 month-end (it was 2004-03 on QQQ's calendar).
    first60 = p.month_ends[[bool(p.eligible(t, 60, 0)[xlb]) for t in range(len(p.month_ends))]]
    assert first60[0] == pd.Timestamp("2003-12-31")
    # From QQQ's first day on, the calendar is QQQ's own.
    days = p.days
    assert days is not None
    post = days[days >= pd.Timestamp("1999-03-10")]
    q_days = pd.DatetimeIndex(_pre_qqq_closes()["QQQ"].index)
    assert post.equals(q_days)


def test_etf_lookback_coverage_and_not_translatable() -> None:
    """ETF-1: eligibility at each rule's OWN lookback at every cohort's t0; A17 cohorts with
    no 60-month SPDR hold T-bills; composites report their inner rules; A05/A06 are N/A; A09
    reports its full-B tie with A00; A11_v1 (needs panel.size) is not translatable (ETF-4)."""
    bed = bd.build_etf_bed(_pre_qqq_closes(), CFG, universe_map="u1")
    keys = ("A02", "A06", "A09", "A11_v1", "A13", "A16", "A17_ii", "A18_on_A17_ii")
    cov = bt.etf_lookback_coverage({k: br.CONFIGS[k] for k in keys}, bed, bed.starts, CFG)
    by = {(r.config, r.part): r for r in cov.itertuples()}
    me = bed.panel.month_ends[bed.starts]
    want_a17 = int((me < pd.Timestamp("2003-12-31")).sum())
    assert want_a17 > 0
    assert by[("A17_ii", "-")].zero_t0 == want_a17
    assert by[("A18_on_A17_ii", "-")].zero_t0 == want_a17
    assert by[("A02", "-")].zero_t0 == 0 and by[("A02", "-")].elig_t0_max == 4
    assert ("A13", "satellite") in by and ("A16", "momentum") in by and ("A16", "value") in by
    assert by[("A16", "value")].lookback_m == 60 and by[("A16", "momentum")].lookback_m == 12
    assert str(by[("A06", "timing (B / M / T-bills)")].note) == "picks no sector: N/A"
    a09 = cov[cov["config"] == "A09"].iloc[0]
    assert a09["a09_short_t0_share"] == pytest.approx(1.0)  # QQQ has < 120 months at every t0
    assert 0.0 < a09["tie_A00_60"] <= 1.0 and a09["tie_A00_84"] <= a09["tie_A00_60"]
    nt = bt.not_translatable(cov)
    assert set(nt) == {"A11_v1"} and "panel.size" in nt["A11_v1"]
    assert by[("A11_v1", "-")].zero_t0_share == pytest.approx(1.0)


def test_r6_is_na_for_untranslatable_configs() -> None:
    payload = {
        "verdicts": {
            "A11_v1": {"verdict": "PASS", "reason": "provisional PASS", "source_stage": "c"},
            "A11_vF": {"verdict": "FAIL", "reason": "wrong sign", "source_stage": "design"},
        }
    }
    cash_rows = {"E1_60": -0.7, "E2_60": -0.5, "E1_84": -0.8, "E2_84": -0.5}
    df = bt.apply_r6_downgrade(
        payload,
        {"A11_v1": cash_rows, "A11_vF": cash_rows},
        {"A11_v1": "needs panel.size", "A11_vF": "needs panel.size"},
    ).set_index("config")
    assert (df["r6_status"] == "N/A").all()
    assert df.loc["A11_v1", "final_verdict"] == "UNPROVEN"
    assert "not translatable" in df.loc["A11_v1", "reason"]
    assert "failed" not in df.loc["A11_v1", "reason"]
    assert df.loc["A11_vF", "final_verdict"] == "FAIL"
    assert "R6 N/A: not translatable" in df.loc["A11_vF", "reason"]


_NAMED_CACHE: dict[str, object] = {}


def _named_setup() -> dict:
    """Synthetic named bed (H1-H4 + mode variants), its shared starts and benchmark run."""
    if "v" not in _NAMED_CACHE:
        import beat_qqq_sim as sim

        syn = _synthetic_etf_stage_inputs(seed=404)
        mem = bt._apply_mem_level_drag(
            syn["mem_variants"]["equal"],
            drag_annual=0.0,
            swap_spread=float(CFG["dram_stress"]["swap_spread"]),
        )
        bed = bd.build_etf_bed(syn["closes"], CFG, mem=mem, rf_daily=syn["rf_daily"])
        rules = bt._named_rules_from_cfg(CFG)
        w = {"SMH": 0.5, "MEM": 0.3, "VGT": 0.2}
        variants = {
            "V_drift": bt.NamedPortfolioRule("V_drift", weights=w, mode="drift"),
            "V_band": bt.NamedPortfolioRule("V_band", weights=w, mode="band_5pp"),
            "V_dip_cap": bt.NamedPortfolioRule("V_dip_cap", weights=w, cap=0.15),
        }
        starts = bt._shared_named_starts(bed, rules, CFG)
        res_b = sim.simulate(br.NULL_RULE, bed, starts=starts)
        _NAMED_CACHE["v"] = {
            "syn": syn,
            "bed": bed,
            "rules": rules,
            "variants": variants,
            "starts": starts,
            "res_b": res_b,
        }
    return _NAMED_CACHE["v"]  # type: ignore[return-value]


def test_fast_named_simulator_matches_full_engine_on_a_bootstrap_draw() -> None:
    """ETF-3: `_sim_named_fast` / `_sim_bench_fast`, behind the H1-H4 input-bootstrap CIs,
    equal `sim.simulate` on the same resampled bed for every mode (drift, band_5pp,
    deep_dip, deep_dip with cap)."""
    import beat_qqq_sim as sim
    import beat_qqq_stats as st

    s = _named_setup()
    rules = {**s["rules"], **s["variants"]}
    cols = sorted({tk for r in rules.values() for tk in r.weights}) + ["B", "M", "RF"]
    builder = bt.EtfBedBuilder(s["bed"], cols, s["starts"], CFG, universe_map="u1")
    m0, m1 = sorted(int(h) for h in CFG["horizons"])
    cash = sim.cash_schedule(CFG)
    row_idx = builder._starts[:, None] + np.arange(len(cash))[None, :]
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(6):
        order = st.stationary_indices(builder.n_donor, 12.0, rng)
        if builder.n_months > builder.n_donor:
            order = np.concatenate(([order[0]], order))
        mret, dd = builder.draw_arrays(order)
        if not np.isfinite(mret[:-1]).all():
            continue
        bed_i = builder(order)
        b0, b1 = bt._sim_bench_fast(mret, builder.col["B"], row_idx, cash, builder._cost, m0)
        res_b = sim.simulate(br.NULL_RULE, bed_i)
        np.testing.assert_allclose(b0, res_b.wealth[:, m0], rtol=1e-10)
        np.testing.assert_allclose(b1, res_b.wealth[:, m1], rtol=1e-10)
        for rule in rules.values():
            k0, k1 = bt._sim_named_fast(
                rule,
                builder.assets,
                mret,
                dd,
                row_idx,
                cash,
                builder._cost,
                rule._inner.lump_share,
                m0,
            )
            res_k = sim.simulate(rule, bed_i)
            np.testing.assert_allclose(k0, res_k.wealth[:, m0], rtol=1e-10, err_msg=rule.name)
            np.testing.assert_allclose(k1, res_k.wealth[:, m1], rtol=1e-10, err_msg=rule.name)
        checked += 1
    assert checked >= 2


def test_thb_schedule_loso_and_decade_split() -> None:
    """ETF-3: the THB arm pays a fixed THB schedule on BOTH arms (A00 vs A00 gives E1 = 0);
    leave-one-sleeve-out of H4 without SMH is H1 (100% MEM); the decade split partitions
    the cohorts and each decade's endpoints are the masked full-sample ones."""
    import beat_qqq_sim as sim
    import beat_qqq_stats as st

    s = _named_setup()
    bed, starts, res_b, rules = s["bed"], s["starts"], s["res_b"], s["rules"]
    m0, m1 = sorted(int(h) for h in CFG["horizons"])
    dex = s["syn"]["dexthus"]
    thb = bt.thb_contrib_schedule(bed, starts, dex, CFG)
    fx = bt._align_fx_month_ends(dex, bed.panel.month_ends)
    hz = thb.shape[1]
    paid_thb = thb * fx[starts[:, None] + np.arange(hz)[None, :]]
    np.testing.assert_allclose(paid_thb, np.broadcast_to(sim.cash_schedule(CFG), paid_thb.shape))
    base = {"E1_60": 0.0, "E2_60": -0.5, "E1_84": 0.0, "E2_84": -0.5}
    thb_df, thb_dec = bt._run_thb_sensitivity(
        [("A00", "named", br.NULL_RULE, bed, starts, base)],
        {(id(bed), "A00"): res_b},
        {id(bed): res_b},
        dex,
        CFG,
    )
    assert thb_df.loc[0, "E1_60_THB"] == pytest.approx(0.0, abs=1e-12)
    assert thb_df.loc[0, "E2_84_THB"] == pytest.approx(-0.5)
    assert int(thb_dec["n_cohorts"].sum()) == len(starts)

    loo, loo_dec = bt._run_leave_one_sleeve_out(rules, bed, res_b, starts, CFG)
    h4_no_smh = loo[(loo["config"] == "H4") & (loo["dropped_sleeve"] == "SMH")].iloc[0]
    res_h1 = sim.simulate(rules["H1"], bed, starts=starts)
    e60 = st.endpoints(res_h1.wealth[:, m0], res_b.wealth[:, m0])
    e84 = st.endpoints(res_h1.wealth[:, m1], res_b.wealth[:, m1])
    assert h4_no_smh["remaining"] == "MEM"
    assert h4_no_smh["E1_60"] == pytest.approx(e60["E1"], abs=1e-12)
    assert h4_no_smh["E2_84"] == pytest.approx(e84["E2"], abs=1e-12)
    assert "H1" not in set(loo["config"])  # a one-sleeve mix has nothing to leave out

    dec = bt._decade_breakdown({"H1": res_h1}, res_b, bed, CFG)
    assert int(dec["n_cohorts"].sum()) == len(starts)
    assert bed.panel.fills is not None
    years = bed.panel.fills[res_b.starts].year
    for _, r in dec.iterrows():
        mask = np.array([f"{(y // 10) * 10}s" == r["decade"] for y in years])
        want = st.endpoints(res_h1.wealth[mask, m0], res_b.wealth[mask, m0])
        assert r["E1_60"] == pytest.approx(want["E1"]) and r["n_cohorts"] == int(mask.sum())


# ---- exploratory vendor swap: --b-source fmp (ruling R29) ------------------------------


def test_b_source_fmp_flag_guards_and_no_overwrite_paths() -> None:
    """--b-source fmp needs --stage design and --exploratory; an exploratory run never writes
    over the published design outputs or the default carried JSON."""
    for argv in (
        ["--stage", "design", "--b-source", "fmp"],
        ["--stage", "etf", "--exploratory", "--b-source", "fmp"],
        ["--stage", "confirm", "--b-source", "fmp"],
    ):
        with pytest.raises(SystemExit):
            bt.main(argv)
    args = bt.build_parser().parse_args(["--stage", "design", "--exploratory"])
    assert bt._default_stem("design", args).name == "beat_qqq_test_design_exploratory"
    published = str(bt._ROOT / "data" / "beat_qqq_test_design")
    bad = bt.build_parser().parse_args(["--stage", "design", "--exploratory", "--stem", published])
    with pytest.raises(RuntimeError, match="overwrite the published"):
        bt._default_stem("design", bad)
    ok = bt.build_parser().parse_args(
        ["--stage", "design", "--exploratory", "--b-source", "fmp", "--stem", "x/y_fmpB"]
    )
    assert bt._default_stem("design", ok) == Path("x/y_fmpB")
    assert bt.exploratory_carried_path(Path("data/beat_qqq_test_design_fmpB")) == Path(
        "data/beat_qqq_carried_fmpB.json"
    )
    same = bt.exploratory_carried_path(bt.CARRIED_PATH.parent / "beat_qqq_test_design")
    assert same.name == "beat_qqq_carried_exploratory.json" and same != bt.CARRIED_PATH
    with pytest.raises(RuntimeError, match="--exploratory only"):
        bt._load_design_inputs(CFG, download=False, as_of=None, b_source="fmp")


def test_gate_collect_matches_gate_and_records_aborts() -> None:
    """R29: the non-raising gate runs bd.gate's steps in order: same lines on inputs that
    pass, and an abort is recorded (not raised) while later steps still report."""
    kf, closes, _ = _synthetic_design_inputs(seed=3)
    kw = {"min_firms": 10, "ndx_splice": "1999-03-10"}
    ndx, qqq = closes["^NDX"], closes["QQQ"]
    try:
        want: list[str] | str = bd.gate(
            kf, ndx=ndx, ndx_second=ndx.copy(), qqq=qqq, qqq_second=qqq.copy(), **kw
        )
    except bd.DataGateError as exc:
        want = str(exc)
    got, aborts = bt._gate_collect(
        kf,
        ndx=ndx,
        ndx_second=ndx.copy(),
        qqq=qqq,
        qqq_second=qqq.copy(),
        qqq_name="QQQ adjusted",
        **kw,
    )
    if isinstance(want, str):
        assert aborts and aborts[0] == want
    else:
        assert got == want and aborts == []
    shifted = qqq.copy()
    shifted.loc["2003-06-30":] *= 1.008  # permanent 0.8%: one breach that never nets
    got2, aborts2 = bt._gate_collect(
        kf,
        ndx=ndx,
        ndx_second=ndx.copy(),
        qqq=qqq,
        qqq_second=shifted,
        qqq_name="QQQ FMP (B) vs Yahoo adjusted",
        **kw,
    )
    assert any("QQQ FMP (B) vs Yahoo adjusted" in a and "2-month" in a for a in aborts2)
    assert any(ln.startswith("^NDX vs second source") for ln in got2)


def test_cli_design_fmp_b_exploratory_writes_labelled_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--stage design --exploratory --b-source fmp: the gate abort is in the header and does
    not stop the run; outputs go to --stem and a flagged carried JSON beside it; the default
    carried JSON is untouched; one ledger row says EXPLORATORY and b_source=fmp."""
    kf, closes, qqq_divs = _synthetic_design_inputs(seed=7)
    abort = "QQQ FMP (B) vs Yahoo adjusted: 2-month cumulative return differs (synthetic)"
    calls: list[dict] = []

    def _fake_load(cfg: dict, **kw: object) -> tuple:
        calls.append(dict(kw))
        return kf, None, closes, ["synthetic gate line"], qqq_divs, [abort]

    orig_run_design = bt.run_design

    def _fast_design(*a: object, **kw: object) -> dict:
        kw["configs"] = {"A02": br.CONFIGS["A02"], "A03": br.CONFIGS["A03"]}
        kw["boot_override"] = {"output_B": 19, "cohort_B": 19}
        kw["prior_trials"] = 60
        return orig_run_design(*a, **kw)  # type: ignore[arg-type]

    default_carried = tmp_path / "beat_qqq_carried.json"
    default_carried.write_text("{}\n")
    monkeypatch.setattr(bt, "_load_design_inputs", _fake_load)
    monkeypatch.setattr(bt, "run_design", _fast_design)
    monkeypatch.setattr(bt, "stage_guard", lambda stage, *, exploratory, **k: [])
    monkeypatch.setattr(bt, "CARRIED_PATH", default_carried)
    monkeypatch.setattr(bt, "TRIALS_PATH", tmp_path / "trials.csv")
    stem = tmp_path / "beat_qqq_test_design_fmpB"
    bt.main(["--stage", "design", "--exploratory", "--b-source", "fmp", "--stem", str(stem)])
    assert calls == [{"download": False, "as_of": None, "b_source": "fmp", "exploratory": True}]
    md = stem.with_suffix(".md").read_text()
    assert "[EXPLORATORY RUN]" in md and "--b-source fmp" in md
    assert "Data gate (ruling R29" in md and "does NOT stop this exploratory run" in md
    assert abort in md and "synthetic gate line" in md and "**FMP**" in md
    carried = json.loads((tmp_path / "beat_qqq_carried_fmpB.json").read_text())
    assert carried["exploratory"] is True and carried["b_source"] == "fmp"
    assert default_carried.read_text() == "{}\n"
    meta = json.loads(stem.with_suffix(".csv.meta.json").read_text())
    assert meta["b_source"] == "fmp" and meta["gate_aborts"] == [abort]
    with (tmp_path / "trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["stage"] == "design"
    assert rows[0]["notes"].startswith("EXPLORATORY; ") and "b_source=fmp" in rows[0]["notes"]
    assert "data gate ABORT" in rows[0]["notes"]
