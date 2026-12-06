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


def test_cli_etf_raises_not_implemented() -> None:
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


# ---- Task 10: confirmation stage, spec lock, rerun guard, verdicts & zero-carried ------


def _init_tmp_git_repo(tmp_path: Path, *, spec_text: str = "locked spec v2\n") -> tuple[Path, str]:
    """Create a clean temporary git repo with a spec file and `src/beat_qqq_rules.py`."""
    import subprocess

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    spec = repo / "spec.md"
    spec.write_text(spec_text)
    (repo / "src" / "beat_qqq_rules.py").write_text("# clean\n")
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
