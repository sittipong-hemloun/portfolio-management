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
    )
    with ledger.open(newline="") as f:
        rows = list(csv.DictReader(f))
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


# ---- end-to-end synthetic design stage, report, flex, sensitivities & JSON -------------


def test_report_md_has_read_first_and_sha_sections(tmp_path: Path) -> None:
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


def test_cli_confirm_and_etf_raise_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="confirm"):
        bt.main(["--stage", "confirm"])
    with pytest.raises(NotImplementedError, match="etf"):
        bt.main(["--stage", "etf"])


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

    ledger = tmp_path / "trials.csv"
    bt.append_trial(
        ledger, stage="design", configs=43, spec_sha=bt.SPEC_BLOB_SHA, git_sha="111", rerun=False
    )
    n_with_ledger, _ = bt.count_prior_trials(repo_root=tmp_path, trials_path=ledger)
    assert n_with_ledger == 43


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
