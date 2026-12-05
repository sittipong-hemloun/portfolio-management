"""5-year growth replay: 1x ETF portfolios, 6-month rebalancing/rotation & flexible exit. Measurement.

Replays candidate 1x ETF structures and operating cadences on historical daily closes
(yfinance, auto-adjusted) under mixed initial lump-sum + monthly DCA cash flows:

  - Fixed portfolios across 8 operating modes:
      drift       proportional monthly contributions, never sell
      cashflow    direct monthly contributions into underweight sleeves (zero selling)
      reb_6m      cash-flow DCA + full rebalance every 6 months
      reb_12m     cash-flow DCA + full rebalance every 12 months
      band_5pp    cash-flow DCA + rebalance only when max |w - target| >= 5pp
      cycle_tp    cash-flow DCA + Take-Profit / Deploy reserve on high-vol sleeves
                  (same month-end SMA200 extension & 252d drawdown signals as edca_rules)
      deep_dip    zero-sell DCA: when any sleeve's 252d drawdown <= -deep_dip_dd,
                  direct 100% of that month's contribution to the deepest-dipped sleeve;
                  otherwise fall back to cash-flow rebalancing
      e2e_harvest deep_dip + equity-to-equity blow-off harvest: when an e2e_tickers
                  sleeve exceeds SMA200 by > e2e_ext, trim e2e_frac of it and rotate
                  immediately into the remaining sleeves (100% equities, zero cash)
                  while pausing new DCA into the harvested sleeve that month
  - Point-in-time `prior` rotation across all calendar starting phases (`0..freq-1`),
    comparing the full ranking universe against secular-growth groups and core+satellite
    hybrids, reusing `signal_test.fund_signals` and `prior.composite`.
  - Flexible Year 5-7 exit check: reports exact Month-60 wealth beside a conditional
    extension (up to +24 months, no new contributions) triggered only when Month 60
    lands inside a trailing drawdown <= `flex_dd_trigger`.

How the replay stays honest:
  - every signal uses bars up to the completed month-end close `t` only;
  - every contribution, rebalance, take-profit and rotation trade fills at the NEXT
    US trading day's close (`t+1`), paying `cost_bps` per side on every traded dollar;
  - foreign-market and FX rows are aligned to US trading days (`SPY`) without backfill;
  - the 23-year memory proxy (`MEM`) uses `leverage_sim.memory_basket` net of DRAM's
    0.65%/yr expense ratio (survivorship caveat: surviving 3 makers only);
  - `cycle_tp` reports both 0% cash and FRED DFF cash where available.

Facts only — never a composite grade, target weight or buy/sell order. The past under
fixed rules, not a forecast.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import edca_rules  # noqa: E402
import prior  # noqa: E402
import signal_test  # noqa: E402
from digest import frame_md  # noqa: E402

MODES = (
    "drift",
    "cashflow",
    "reb_6m",
    "reb_12m",
    "band_5pp",
    "cycle_tp",
    "deep_dip",
    "e2e_harvest",
)
DEFAULT_HORIZON = 60
DEFAULT_COST_BPS = 15.0
DEFAULT_RATIOS: tuple[tuple[float, str], ...] = (
    (0.20, "20:80"),
    (0.50, "50:50"),
    (0.80, "80:20"),
)
DEFAULT_TP_TICKERS = ("MEM", "SMH")
DEFAULT_TP_EXT = 0.50
DEFAULT_TP_FRAC = 0.25
DEFAULT_DEPLOY_DD = 0.35
DEFAULT_DEPLOY_FRAC = 0.50
DEFAULT_DEEP_DIP_DD = 0.25
DEFAULT_E2E_TICKERS = ("MEM",)
DEFAULT_E2E_EXT = 0.50
DEFAULT_E2E_FRAC = 0.25
DEFAULT_BAND_PP = 0.05
DEFAULT_FLEX_EXTRA = 24
DEFAULT_FLEX_TRIGGER = -0.25
DEFAULT_FLEX_RECOVER = -0.10

# Secular growth / technology / defense / healthcare / infrastructure groups from watchlist.yaml
# (excludes raw commodity, energy, miners, cannabis, regional-bank and hedge groups).
SECULAR_GROWTH_GROUPS: frozenset[str] = frozenset(
    {
        "semis",
        "software",
        "ai_automation",
        "internet",
        "defense_aero",
        "healthcare_niche",
        "infrastructure",
        "electrification",
    }
)

# Candidate 1x ETF portfolios spanning benchmarks, ultra-concentrated, AI chain & barbells.
# Uses IGV (since 2001) on 20+Y history; modern_portfolios swaps IGV -> CIBR (since 2015).
LONG_HISTORY_PORTFOLIOS: dict[str, dict[str, float]] = {
    "SPY_100": {"SPY": 1.0},
    "QQQ_100": {"QQQ": 1.0},
    "VGT_100": {"VGT": 1.0},
    "SMH_100": {"SMH": 1.0},
    "MEM_100": {"MEM": 1.0},
    "SMH60_MEM40": {"SMH": 0.60, "MEM": 0.40},
    "AI_SILICON_40_30_30": {"SMH": 0.40, "MEM": 0.30, "VGT": 0.30},
    "AI_CHAIN_40_30_20_10": {"SMH": 0.40, "MEM": 0.30, "VGT": 0.20, "IGV": 0.10},
    "AI_CHAIN_35_30_20_15": {"SMH": 0.35, "MEM": 0.30, "VGT": 0.20, "IGV": 0.15},
    "VGT50_SMH25_MEM25": {"VGT": 0.50, "SMH": 0.25, "MEM": 0.25},
    "AI_CHAIN_40_20_20_20": {"VGT": 0.40, "IGV": 0.20, "SMH": 0.20, "MEM": 0.20},
    "AI_BARBELL_35_20_15_15_15": {
        "VGT": 0.35,
        "IGV": 0.20,
        "PPA": 0.15,
        "SMH": 0.15,
        "MEM": 0.15,
    },
    "CORE_BARBELL_50_20_15_15": {"VGT": 0.50, "IGV": 0.20, "PPA": 0.15, "MEM": 0.15},
}

MODERN_PORTFOLIOS: dict[str, dict[str, float]] = {
    name: {("CIBR" if k == "IGV" else k): v for k, v in weights.items()}
    for name, weights in LONG_HISTORY_PORTFOLIOS.items()
}


@dataclass(frozen=True)
class MonthPanel:
    """Aligned month-end signal and next-trading-day execution tables (zero look-ahead)."""

    exec_date: pd.Series
    exec_px: pd.DataFrame
    sig_ext: pd.DataFrame
    sig_dd: pd.DataFrame


@dataclass(frozen=True)
class WindowOutcome:
    """Single rolling window result."""

    mult_end: float
    mult_flex: float
    flex_triggered: bool
    mid_dd: float
    turnover_py: float
    cash_share_end: float


def parse_ratio(spec: str) -> tuple[float, str]:
    """Parse '50:50' -> (0.5, '50:50'). Raises ValueError on malformed or negative specs."""
    parts = spec.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"ratio must look like '50:50', got {spec!r}")
    a, b = float(parts[0]), float(parts[1])
    if a < 0 or b < 0 or (a + b) <= 0:
        raise ValueError(f"ratio parts must be non-negative with positive sum, got {spec!r}")
    return a / (a + b), f"{int(round(a))}:{int(round(b))}"


def align_month_ends(
    closes: Mapping[str, pd.Series],
    benchmark: str = "SPY",
    sma_window: int = 200,
    high_window: int = 252,
) -> MonthPanel:
    """Align closes to US trading days (`benchmark`), returning completed month-end signals
    and next-bar execution prices. Never backfills before a series' first valid date."""
    if benchmark not in closes or closes[benchmark].dropna().empty:
        raise ValueError(f"benchmark {benchmark!r} missing or empty")
    us_days = closes[benchmark].dropna().sort_index().index
    daily: dict[str, pd.Series] = {}
    ext_map: dict[str, pd.Series] = {}
    dd_map: dict[str, pd.Series] = {}

    for ticker, raw in closes.items():
        s = raw.dropna().sort_index()
        if s.empty:
            continue
        first, last = s.index[0], s.index[-1]
        in_span = us_days[(us_days >= first) & (us_days <= last)]
        if len(in_span) == 0:
            continue
        aligned = s.reindex(s.index.union(in_span)).ffill().reindex(in_span).reindex(us_days)
        daily[ticker] = aligned
        sma = aligned.rolling(sma_window, min_periods=sma_window).mean()
        hi = aligned.rolling(high_window, min_periods=1).max()
        ext_map[ticker] = aligned / sma - 1.0
        dd_map[ticker] = aligned / hi - 1.0

    bench_series = daily[benchmark].dropna()
    me = edca_rules.month_end_closes(bench_series)
    me = me[me.index.to_period("M") < bench_series.index[-1].to_period("M")]
    pos = us_days.get_indexer(me.index)
    valid = (pos >= 0) & (pos + 1 < len(us_days))
    sig_idx = me.index[valid]
    nxt_idx = us_days[pos[valid] + 1]

    sig_px = pd.DataFrame({t: s.loc[sig_idx].to_numpy() for t, s in daily.items()}, index=sig_idx)
    exec_px = pd.DataFrame(
        {t: s.loc[nxt_idx].to_numpy() for t, s in daily.items()}, index=sig_idx
    ).where(sig_px.notna())
    sig_ext = pd.DataFrame(
        {t: s.loc[sig_idx].to_numpy() for t, s in ext_map.items()}, index=sig_idx
    )
    sig_dd = pd.DataFrame({t: s.loc[sig_idx].to_numpy() for t, s in dd_map.items()}, index=sig_idx)
    exec_date = pd.Series(nxt_idx, index=sig_idx, name="exec_date")
    return MonthPanel(exec_date=exec_date, exec_px=exec_px, sig_ext=sig_ext, sig_dd=sig_dd)


def _apply_rebalance(vals: np.ndarray, w_tgt: np.ndarray, cost: float) -> tuple[np.ndarray, float]:
    """Rebalance asset dollar values to `w_tgt`, charging `cost` on both sells and buys."""
    tot = float(vals.sum())
    if tot <= 0:
        return vals, 0.0
    tgt = w_tgt * tot
    moved = 0.5 * float(np.sum(np.abs(vals - tgt)))
    turn = moved / tot
    # Selling `moved` loses `cost * moved` and rebuying loses `cost * moved`.
    fee = 2.0 * cost * moved
    return w_tgt * max(tot - fee, 0.0), turn


def _contribute_cashflow(
    vals: np.ndarray, add: float, w_tgt: np.ndarray, cost: float, mode: str
) -> np.ndarray:
    """Allocate `add` dollars either proportionally (`drift`) or to underweight sleeves."""
    if add <= 0:
        return vals
    if mode == "drift" or vals.sum() <= 0:
        alloc = w_tgt * add
    else:
        deficit = np.maximum(w_tgt * (float(vals.sum()) + add) - vals, 0.0)
        dsum = float(deficit.sum())
        alloc = (deficit / dsum) * add if dsum > 0 else w_tgt * add
    return vals + alloc * (1.0 - cost)


def _cycle_tp_step(
    vals: np.ndarray,
    reserve: float,
    add: float,
    w_tgt: np.ndarray,
    ext_row: np.ndarray,
    dd_row: np.ndarray,
    tp_mask: np.ndarray,
    cost: float,
    tp_ext: float,
    tp_frac: float,
    deploy_dd: float,
    deploy_frac: float,
) -> tuple[np.ndarray, float, float]:
    """Apply `edca_rules`-style Take-Profit / Deploy on `tp_mask` sleeves, cashflow elsewhere."""
    turn = 0.0
    tp_fired = tp_mask & np.isfinite(ext_row) & (ext_row > tp_ext) & (vals > 0)
    dd_fired = tp_mask & np.isfinite(dd_row) & (dd_row <= -deploy_dd)

    # New monthly contribution: share belonging to TP-firing sleeves joins reserve; rest buys.
    paused_w = float(w_tgt[tp_fired].sum())
    active_mask = ~tp_fired
    if paused_w > 0:
        reserve += add * paused_w
    active_add = add * (1.0 - paused_w)
    if active_add > 0 and active_mask.any():
        sub_w = w_tgt[active_mask]
        sub_w = sub_w / float(sub_w.sum())
        vals = vals.copy()
        vals[active_mask] = _contribute_cashflow(
            vals[active_mask], active_add, sub_w, cost, "cashflow"
        )

    tot_before = float(vals.sum()) + reserve
    if tp_fired.any():
        vals = vals.copy()
        sold = vals[tp_fired] * tp_frac
        vals[tp_fired] -= sold
        proceeds = float(sold.sum())
        reserve += proceeds * (1.0 - cost)
        if tot_before > 0:
            turn += proceeds / tot_before
    elif dd_fired.any() and reserve > 0:
        vals = vals.copy()
        spend = reserve * deploy_frac
        reserve -= spend
        sub_w = w_tgt[dd_fired]
        sub_w = sub_w / float(sub_w.sum())
        vals[dd_fired] += sub_w * spend * (1.0 - cost)
        if tot_before > 0:
            turn += spend / tot_before
    return vals, reserve, turn


def _deep_dip_step(
    vals: np.ndarray,
    add: float,
    w_tgt: np.ndarray,
    ext_row: np.ndarray,
    dd_row: np.ndarray,
    e2e_mask: np.ndarray,
    cost: float,
    *,
    deep_dip_dd: float,
    e2e_ext: float | None,
    e2e_frac: float,
) -> tuple[np.ndarray, float]:
    """Concentrate monthly DCA into the deepest-dipped sleeve (<= -deep_dip_dd), with
    optional equity-to-equity blow-off harvest when `e2e_ext` is set (zero idle cash)."""
    turn = 0.0
    blocked = np.zeros(len(vals), dtype=bool)

    if e2e_ext is not None:
        harvest = e2e_mask & np.isfinite(ext_row) & (ext_row > e2e_ext) & (vals > 0)
        receivers = ~harvest
        if harvest.any() and receivers.any():
            vals = vals.copy()
            tot_before = float(vals.sum())
            sold = vals[harvest] * e2e_frac
            vals[harvest] -= sold
            proceeds = float(sold.sum())
            recv_w = w_tgt[receivers]
            recv_w = recv_w / float(recv_w.sum())
            vals[receivers] += proceeds * (1.0 - cost) * (1.0 - cost) * recv_w
            if tot_before > 0:
                turn = proceeds / tot_before
            blocked = harvest

    if add <= 0:
        return vals, turn

    dip_elig = (~blocked) & np.isfinite(dd_row) & (dd_row <= -deep_dip_dd)
    if dip_elig.any():
        cand = np.flatnonzero(dip_elig)
        pick = int(cand[int(np.argmin(dd_row[cand]))])
        vals = vals.copy()
        vals[pick] += add * (1.0 - cost)
        return vals, turn

    active = ~blocked
    if active.any():
        sub_w = w_tgt[active]
        sub_w = sub_w / float(sub_w.sum())
        vals = vals.copy()
        vals[active] = _contribute_cashflow(vals[active], add, sub_w, cost, "cashflow")
    return vals, turn


def _flex_exit_mult(
    vals: np.ndarray,
    reserve: float,
    px_extra: np.ndarray,
    rates_extra: np.ndarray,
    trail_peak: float,
    flex_trigger: float,
    flex_recover: float,
) -> tuple[float, bool]:
    """Hold without new contributions up to `len(px_extra) - 1` extra months if Month 60
    sits in a trailing drawdown <= `flex_trigger`, exiting on recovery or window end."""
    w60 = float(vals.sum()) + reserve
    if trail_peak <= 0 or (w60 / trail_peak - 1.0) > flex_trigger or len(px_extra) < 2:
        return w60, False
    v = vals.copy()
    res = reserve
    for k in range(len(px_extra) - 1):
        v = v * (px_extra[k + 1] / px_extra[k])
        res = res * (1.0 + rates_extra[k] / 12.0)
        tot = float(v.sum()) + res
        if tot >= trail_peak * (1.0 + flex_recover):
            return tot, True
    return float(v.sum()) + res, True


def simulate_window(
    panel: MonthPanel,
    start: int,
    weights: Mapping[str, float],
    *,
    mode: str = "cashflow",
    horizon: int = DEFAULT_HORIZON,
    initial_share: float = 0.50,
    cost_bps: float = DEFAULT_COST_BPS,
    cash_rate: pd.Series | None = None,
    band_pp: float = DEFAULT_BAND_PP,
    tp_tickers: Sequence[str] = DEFAULT_TP_TICKERS,
    tp_ext: float = DEFAULT_TP_EXT,
    tp_frac: float = DEFAULT_TP_FRAC,
    deploy_dd: float = DEFAULT_DEPLOY_DD,
    deploy_frac: float = DEFAULT_DEPLOY_FRAC,
    deep_dip_dd: float = DEFAULT_DEEP_DIP_DD,
    e2e_tickers: Sequence[str] = DEFAULT_E2E_TICKERS,
    e2e_ext: float = DEFAULT_E2E_EXT,
    e2e_frac: float = DEFAULT_E2E_FRAC,
    flex_extra_months: int = DEFAULT_FLEX_EXTRA,
    flex_dd_trigger: float = DEFAULT_FLEX_TRIGGER,
    flex_recover_dd: float = DEFAULT_FLEX_RECOVER,
) -> WindowOutcome:
    """Simulate one `horizon`-month window starting at row `start` of `panel` (needs `horizon+1`
    rows). Total contributed capital over the window equals 1.0 so terminal wealth is a multiple."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    tks = list(weights)
    w_tgt = np.array([weights[t] for t in tks], dtype=float)
    w_tgt = w_tgt / float(w_tgt.sum())
    cost = cost_bps / 10_000.0
    monthly_add = (1.0 - initial_share) / horizon

    end_ext = min(start + horizon + flex_extra_months + 1, len(panel.exec_px))
    px = panel.exec_px[tks].iloc[start:end_ext].to_numpy(dtype=float)
    ext_mat = panel.sig_ext[tks].iloc[start : start + horizon].to_numpy(dtype=float)
    dd_mat = panel.sig_dd[tks].iloc[start : start + horizon].to_numpy(dtype=float)
    sig_dates = panel.exec_px.index[start:end_ext]

    if cash_rate is not None and not cash_rate.empty:
        rates = np.array([float(np.nan_to_num(cash_rate.asof(d))) for d in sig_dates])
    else:
        rates = np.zeros(len(sig_dates), dtype=float)

    tp_set = set(tp_tickers)
    tp_mask = np.array([t in tp_set for t in tks], dtype=bool)
    e2e_set = set(e2e_tickers)
    e2e_mask = np.array([t in e2e_set for t in tks], dtype=bool)

    vals = w_tgt * initial_share * (1.0 - cost)
    reserve = 0.0
    turn_sum = 0.0
    wealth_path = np.empty(horizon + 1, dtype=float)
    wealth_path[0] = float(vals.sum()) + reserve

    for m in range(horizon):
        if reserve > 0:
            reserve *= 1.0 + rates[m] / 12.0
        if mode == "cycle_tp" and tp_mask.any():
            vals, reserve, t_step = _cycle_tp_step(
                vals,
                reserve,
                monthly_add,
                w_tgt,
                ext_mat[m],
                dd_mat[m],
                tp_mask,
                cost,
                tp_ext,
                tp_frac,
                deploy_dd,
                deploy_frac,
            )
            turn_sum += t_step
        elif mode in ("deep_dip", "e2e_harvest"):
            vals, t_step = _deep_dip_step(
                vals,
                monthly_add,
                w_tgt,
                ext_mat[m],
                dd_mat[m],
                e2e_mask,
                cost,
                deep_dip_dd=deep_dip_dd,
                e2e_ext=e2e_ext if mode == "e2e_harvest" else None,
                e2e_frac=e2e_frac,
            )
            turn_sum += t_step
        else:
            vals = _contribute_cashflow(vals, monthly_add, w_tgt, cost, mode)
            if m < horizon - 1 and vals.sum() > 0:
                cur_w = vals / float(vals.sum())
                do_reb = (
                    (mode == "reb_6m" and (m + 1) % 6 == 0)
                    or (mode == "reb_12m" and (m + 1) % 12 == 0)
                    or (mode == "band_5pp" and float(np.max(np.abs(cur_w - w_tgt))) >= band_pp)
                )
                if do_reb:
                    vals, t_step = _apply_rebalance(vals, w_tgt, cost)
                    turn_sum += t_step
        vals = vals * (px[m + 1] / px[m])
        wealth_path[m + 1] = float(vals.sum()) + reserve

    # Mid-journey drawdown on accumulated wealth from Month 12 through Month `horizon`.
    mid = wealth_path[min(12, horizon) :]
    mid_peaks = np.maximum.accumulate(mid)
    mid_dd = float(np.min(mid / np.where(mid_peaks > 0, mid_peaks, 1.0) - 1.0))

    trail_peak = float(np.max(wealth_path[max(0, horizon - 12) : horizon + 1]))
    mult_end = float(wealth_path[horizon])
    mult_flex, flex_triggered = _flex_exit_mult(
        vals,
        reserve,
        px[horizon:],
        rates[horizon:],
        trail_peak,
        flex_dd_trigger,
        flex_recover_dd,
    )
    cash_share = reserve / mult_end if mult_end > 0 else 0.0
    return WindowOutcome(
        mult_end=mult_end,
        mult_flex=mult_flex,
        flex_triggered=flex_triggered,
        mid_dd=mid_dd,
        turnover_py=turn_sum / (horizon / 12.0),
        cash_share_end=cash_share,
    )


def _valid_panel_slice(panel: MonthPanel, tickers: Sequence[str]) -> MonthPanel:
    """Restrict `panel` to rows where every requested ticker has a valid execution price."""
    ok = panel.exec_px[list(tickers)].notna().all(axis=1)
    idx = panel.exec_px.index[ok]
    return MonthPanel(
        exec_date=panel.exec_date.loc[idx],
        exec_px=panel.exec_px.loc[idx],
        sig_ext=panel.sig_ext.loc[idx],
        sig_dd=panel.sig_dd.loc[idx],
    )


def shared_window_notes(
    panel: MonthPanel,
    portfolios: Mapping[str, Mapping[str, float]],
    *,
    horizon: int = DEFAULT_HORIZON,
    benchmark: str = "SPY",
    growth_bench: str = "QQQ",
) -> list[str]:
    """Name the youngest tickers behind the shared window `rolling_portfolio_replay` uses, once
    per portfolio that would have more rolling starts on its own span (silent shrink guard)."""
    base = {benchmark, growth_bench}
    all_tks = sorted(base | {t for w in portfolios.values() for t in w})
    shared = _valid_panel_slice(panel, all_tks)
    if shared.exec_px.empty:
        return []
    n_shared = max(len(shared.exec_px) - horizon, 0)
    first = {t: panel.exec_px[t].first_valid_index() for t in all_tks}
    latest = max(d for d in first.values() if d is not None)
    limiters = ", ".join(t for t in all_tks if first[t] == latest)
    notes = []
    for pname, weights in portfolios.items():
        own = _valid_panel_slice(panel, sorted(base | set(weights)))
        lost = max(len(own.exec_px) - horizon, 0) - n_shared
        if lost > 0:
            notes.append(
                f"{pname}: shared window starts {shared.exec_px.index[0]:%Y-%m} (set by "
                f"{limiters}); on its own span it would have {lost} more {horizon}-month starts"
            )
    return notes


def rolling_portfolio_replay(
    panel: MonthPanel,
    portfolios: Mapping[str, Mapping[str, float]],
    modes: Sequence[str] = MODES,
    *,
    horizon: int = DEFAULT_HORIZON,
    initial_share: float = 0.50,
    cost_bps: float = DEFAULT_COST_BPS,
    cash_rate: pd.Series | None = None,
    benchmark: str = "SPY",
    growth_bench: str = "QQQ",
    **sim_kwargs,
) -> pd.DataFrame:
    """Evaluate every `(portfolio, mode)` over every rolling `horizon`-month window on their
    shared valid history. Benchmarks are simulated with the same `initial_share` and `cost_bps`."""
    all_tks = sorted({benchmark, growth_bench, *(t for w in portfolios.values() for t in w)})
    sub = _valid_panel_slice(panel, all_tks)
    n_starts = len(sub.exec_px) - horizon
    if n_starts <= 0:
        return pd.DataFrame()

    spy_m = np.array(
        [
            simulate_window(
                sub,
                i,
                {benchmark: 1.0},
                mode="drift",
                horizon=horizon,
                initial_share=initial_share,
                cost_bps=cost_bps,
            ).mult_end
            for i in range(n_starts)
        ]
    )
    qqq_m = np.array(
        [
            simulate_window(
                sub,
                i,
                {growth_bench: 1.0},
                mode="drift",
                horizon=horizon,
                initial_share=initial_share,
                cost_bps=cost_bps,
            ).mult_end
            for i in range(n_starts)
        ]
    )

    tp_set = set(sim_kwargs.get("tp_tickers", DEFAULT_TP_TICKERS))
    e2e_set = set(sim_kwargs.get("e2e_tickers", DEFAULT_E2E_TICKERS))
    rows = []
    for pname, weights in portfolios.items():
        # Single-asset portfolios have identical drift/cashflow/reb/band/deep_dip; only test drift + cycle_tp.
        run_modes = (
            [m for m in modes if m in ("drift", "cycle_tp")] if len(weights) == 1 else list(modes)
        )
        for mode in run_modes:
            if mode == "cycle_tp" and not (set(weights) & tp_set):
                continue
            if mode == "e2e_harvest" and not (set(weights) & e2e_set):
                continue
            outs = [
                simulate_window(
                    sub,
                    i,
                    weights,
                    mode=mode,
                    horizon=horizon,
                    initial_share=initial_share,
                    cost_bps=cost_bps,
                    cash_rate=cash_rate,
                    **sim_kwargs,
                )
                for i in range(n_starts)
            ]
            m_end = np.array([o.mult_end for o in outs])
            m_flx = np.array([o.mult_flex for o in outs])
            dds = np.array([o.mid_dd for o in outs])
            rows.append(
                {
                    "portfolio": pname,
                    "mode": mode,
                    "starts": n_starts,
                    "start_date": sub.exec_px.index[0].strftime("%Y-%m-%d"),
                    "end_date": sub.exec_px.index[-1].strftime("%Y-%m-%d"),
                    "pos_rate": float(np.mean(m_end > 1.0)),
                    "beat_spy": float(np.mean(m_end > spy_m + 1e-9)),
                    "beat_qqq": float(np.mean(m_end > qqq_m + 1e-9)),
                    "worst": float(np.min(m_end)),
                    "p10": float(np.percentile(m_end, 10)),
                    "p25": float(np.percentile(m_end, 25)),
                    "med": float(np.median(m_end)),
                    "p75": float(np.percentile(m_end, 75)),
                    "p90": float(np.percentile(m_end, 90)),
                    "flex_worst": float(np.min(m_flx)),
                    "flex_p10": float(np.percentile(m_flx, 10)),
                    "flex_med": float(np.median(m_flx)),
                    "flex_pos": float(np.mean(m_flx > 1.0)),
                    "flex_fired": float(np.mean([o.flex_triggered for o in outs])),
                    "mid_dd_med": float(np.median(dds)),
                    "mid_dd_max": float(np.min(dds)),
                    "turnover_py": float(np.mean([o.turnover_py for o in outs])),
                    "cash_end_med": float(np.median([o.cash_share_end for o in outs])),
                }
            )
    return pd.DataFrame(rows)


def _prior_frame(
    closes: Mapping[str, pd.Series], signs: Mapping[str, int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point-in-time daily `prior` composite and `close_over_sma200` frames across `closes`."""
    _, frames = signal_test.signal_frames(closes)
    score = prior.composite(frames, signs)
    return score, frames["close_over_sma200"]


def _pick_top_k(
    scores: pd.Series,
    above_200: pd.Series,
    group_of: Mapping[str, str],
    *,
    top_k: int,
    above_sma200: bool,
    incumbents: Sequence[str],
    min_edge: float,
) -> list[str]:
    """Select up to `top_k` funds (at most one per group) using only point-in-time `scores`."""
    s = scores.dropna().copy()
    if above_sma200:
        ok = above_200.reindex(s.index) > 0
        s = s[ok.fillna(False)]
    if incumbents and min_edge > 0:
        for inc in incumbents:
            if inc in s.index:
                s.loc[inc] = float(s.loc[inc]) + min_edge
    s = s.sort_values(ascending=False)
    picked: list[str] = []
    seen_groups: set[str] = set()
    for ticker in s.index:
        g = group_of.get(str(ticker), str(ticker))
        if g in seen_groups:
            continue
        picked.append(str(ticker))
        seen_groups.add(g)
        if len(picked) == top_k:
            break
    return picked


def simulate_rotation_phase(
    panel: MonthPanel,
    prior_m: pd.DataFrame,
    sma_m: pd.DataFrame,
    group_of: Mapping[str, str],
    *,
    freq_months: int = 6,
    phase: int = 0,
    top_k: int = 3,
    core_ticker: str | None = None,
    core_w: float = 0.0,
    above_sma200: bool = True,
    min_edge: float = 0.04,
    cost_bps: float = DEFAULT_COST_BPS,
    cash_rate: pd.Series | None = None,
) -> tuple[pd.Series, float]:
    """Run one calendar-phase point-in-time rotation across `panel`, returning monthly return
    series (next-bar fill to next-bar fill) and average annual one-way turnover."""
    cost = cost_bps / 10_000.0
    dates = panel.exec_px.index
    n_months = len(dates) - 1
    if n_months <= 0:
        return pd.Series(dtype=float), 0.0

    held: list[str] = []
    rets: list[float] = []
    turn_sum = 0.0

    for i in range(n_months):
        sig_dt = dates[i]
        step_cost = 0.0
        if i % freq_months == phase or not held:
            new_held = _pick_top_k(
                prior_m.loc[sig_dt],
                sma_m.loc[sig_dt],
                group_of,
                top_k=top_k,
                above_sma200=above_sma200,
                incumbents=held,
                min_edge=min_edge,
            )
            if held:
                old_set, new_set = set(held), set(new_held)
                denom = max(len(old_set), len(new_set), 1)
                changed = len(new_set.symmetric_difference(old_set)) / (2.0 * denom)
                turn = changed * (1.0 - core_w)
                step_cost = 2.0 * cost * turn
                turn_sum += turn
            held = new_held

        p0 = panel.exec_px.iloc[i]
        p1 = panel.exec_px.iloc[i + 1]
        if held:
            sat_ratios = (p1[held] / p0[held]).dropna()
            sat_r = float(sat_ratios.mean() - 1.0) if len(sat_ratios) else 0.0
        else:
            r_cash = 0.0 if cash_rate is None else float(np.nan_to_num(cash_rate.asof(sig_dt)))
            sat_r = r_cash / 12.0

        if core_ticker and core_w > 0:
            core_r = float(p1[core_ticker] / p0[core_ticker] - 1.0)
            gross_r = core_w * core_r + (1.0 - core_w) * sat_r
        else:
            gross_r = sat_r
        rets.append((1.0 + gross_r) * (1.0 - step_cost) - 1.0)

    out = pd.Series(rets, index=dates[1:], name="ret")
    return out, turn_sum / (n_months / 12.0)


def _rolling_mixed_from_returns(
    ret_series: pd.Series, horizon: int, initial_share: float, cost_bps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a monthly return series into rolling `horizon`-month wealth multiples and mid-DDs."""
    r = ret_series.to_numpy(dtype=float)
    cost = cost_bps / 10_000.0
    monthly_add = (1.0 - initial_share) / horizon
    n_starts = len(r) - horizon + 1
    if n_starts <= 0:
        return np.array([]), np.array([])
    mults = np.empty(n_starts, dtype=float)
    dds = np.empty(n_starts, dtype=float)
    for i in range(n_starts):
        w = initial_share * (1.0 - cost)
        path = np.empty(horizon + 1, dtype=float)
        path[0] = w
        for m in range(horizon):
            w = (w + monthly_add * (1.0 - cost)) * (1.0 + r[i + m])
            path[m + 1] = w
        mults[i] = w
        mid = path[min(12, horizon) :]
        pks = np.maximum.accumulate(mid)
        dds[i] = float(np.min(mid / np.where(pks > 0, pks, 1.0) - 1.0))
    return mults, dds


def rotation_tournament(
    daily_closes: Mapping[str, pd.Series],
    panel: MonthPanel,
    group_of: Mapping[str, str],
    signs: Mapping[str, int],
    *,
    secular_tickers: Sequence[str],
    all_tickers: Sequence[str],
    horizon: int = DEFAULT_HORIZON,
    initial_share: float = 0.50,
    cost_bps: float = DEFAULT_COST_BPS,
    cash_rate: pd.Series | None = None,
    min_edge: float = 0.04,
    benchmark: str = "SPY",
    growth_bench: str = "QQQ",
) -> pd.DataFrame:
    """Test point-in-time `prior` rotation across all calendar starting phases for both the
    full watchlist and secular-growth sub-universe, plus 60/40 Core+Satellite hybrids."""
    configs = [
        ("ROT_ALL_3M", all_tickers, 3, None, 0.0),
        ("ROT_ALL_6M", all_tickers, 6, None, 0.0),
        ("ROT_ALL_12M", all_tickers, 12, None, 0.0),
        ("ROT_SECULAR_3M", secular_tickers, 3, None, 0.0),
        ("ROT_SECULAR_6M", secular_tickers, 6, None, 0.0),
        ("ROT_SECULAR_12M", secular_tickers, 12, None, 0.0),
        ("HYBRID_VGT60_ALL40_6M", all_tickers, 6, "VGT", 0.60),
        ("HYBRID_VGT60_SEC40_6M", secular_tickers, 6, "VGT", 0.60),
        ("HYBRID_VGT60_SEC40_12M", secular_tickers, 12, "VGT", 0.60),
    ]
    prior_cache: dict[tuple[str, ...], tuple[pd.DataFrame, pd.DataFrame]] = {}
    spy_ret = panel.exec_px[benchmark].pct_change().dropna()
    qqq_ret = panel.exec_px[growth_bench].pct_change().dropna()
    spy_m, _ = _rolling_mixed_from_returns(spy_ret, horizon, initial_share, cost_bps)
    qqq_m, _ = _rolling_mixed_from_returns(qqq_ret, horizon, initial_share, cost_bps)
    if len(spy_m) == 0:
        return pd.DataFrame()

    rows = []
    for name, pool, freq, core_t, core_w in configs:
        key = tuple(sorted(t for t in pool if t in daily_closes))
        if len(key) < 3:
            continue
        if key not in prior_cache:
            pr_d, sm_d = _prior_frame({t: daily_closes[t] for t in key}, signs)
            prior_cache[key] = (
                pr_d.reindex(panel.exec_px.index),
                sm_d.reindex(panel.exec_px.index),
            )
        pr_m, sm_m = prior_cache[key]
        if core_t and core_t not in panel.exec_px.columns:
            continue

        phase_meds, phase_p10s, phase_p90s = [], [], []
        phase_pos, phase_bspy, phase_bqqq, phase_dd, phase_turn = [], [], [], [], []
        for ph in range(freq):
            rets, trn = simulate_rotation_phase(
                panel,
                pr_m,
                sm_m,
                group_of,
                freq_months=freq,
                phase=ph,
                core_ticker=core_t,
                core_w=core_w,
                min_edge=min_edge,
                cost_bps=cost_bps,
                cash_rate=cash_rate,
            )
            m, dds = _rolling_mixed_from_returns(rets, horizon, initial_share, cost_bps)
            if len(m) != len(spy_m):
                continue
            phase_meds.append(float(np.median(m)))
            phase_p10s.append(float(np.percentile(m, 10)))
            phase_p90s.append(float(np.percentile(m, 90)))
            phase_pos.append(float(np.mean(m > 1.0)))
            phase_bspy.append(float(np.mean(m > spy_m + 1e-9)))
            phase_bqqq.append(float(np.mean(m > qqq_m + 1e-9)))
            phase_dd.append(float(np.median(dds)))
            phase_turn.append(trn)
        if not phase_meds:
            continue
        rows.append(
            {
                "strategy": name,
                "phases": len(phase_meds),
                "starts": len(spy_m),
                "med_across_phases": float(np.median(phase_meds)),
                "phase_min_med": float(np.min(phase_meds)),
                "phase_max_med": float(np.max(phase_meds)),
                "p10_med": float(np.median(phase_p10s)),
                "p90_med": float(np.median(phase_p90s)),
                "pos_rate": float(np.median(phase_pos)),
                "beat_spy": float(np.median(phase_bspy)),
                "beat_qqq": float(np.median(phase_bqqq)),
                "mid_dd_med": float(np.median(phase_dd)),
                "turnover_py": float(np.median(phase_turn)),
            }
        )
    return pd.DataFrame(rows)


def build_memory_proxy(
    closes: Mapping[str, pd.Series],
    basket_cfg: Mapping,
    fee_core: float,
) -> pd.Series:
    """Build the net-of-fee USD equal-weight memory proxy (`MEM`) via `leverage_sim`."""
    import leverage_sim as ls

    members = [str(m) for m in basket_cfg["members"]]
    fx_sym = str(basket_cfg["fx"])
    if fx_sym not in closes or any(m not in closes for m in members):
        return pd.Series(dtype=float)
    raw_basket = ls.memory_basket(
        {m: closes[m] for m in members},
        closes[fx_sym],
        tuple(str(k) for k in basket_cfg["krw"]),
        str(basket_cfg["start"]),
    )
    if raw_basket.empty:
        return raw_basket
    r = raw_basket.pct_change().fillna(0.0)
    rows_py = ls.rows_per_year(raw_basket.index)
    net_r = r - fee_core / rows_py
    net_r.iloc[0] = 0.0
    return (1.0 + net_r).cumprod().rename("MEM")


def format_report_md(
    fixed_tables: Mapping[str, pd.DataFrame],
    rot_table: pd.DataFrame,
    *,
    as_of: str | None,
    window_start: str | None,
    cost_bps: float,
    horizon: int,
    cash_label: str,
    deep_dip_dd: float = DEFAULT_DEEP_DIP_DD,
    e2e_ext: float = DEFAULT_E2E_EXT,
    e2e_frac: float = DEFAULT_E2E_FRAC,
    notes: Sequence[str] = (),
) -> str:
    """Render the full tournament report as Markdown (facts only, no grades). `notes` are the
    `shared_window_notes` lines, listed under the header."""
    lines = [
        "# 5-Year Max-Growth Replay: 1x ETFs, 6-Month Rebalancing & Rotation",
        "",
        f"- Horizon: {horizon} months (flexible exit check: up to +{DEFAULT_FLEX_EXTRA}m if "
        f"Month {horizon} trailing drawdown <= {DEFAULT_FLEX_TRIGGER:.0%})",
        f"- Trading friction: {cost_bps:g} bp per side on every buy/sell dollar",
        f"- Cutoff (`--as-of`): {as_of or 'latest completed US close'}"
        + (f" | window start: {window_start}" if window_start else ""),
        f"- Idle cash rate in `cycle_tp` / empty rotation: {cash_label}",
        f"- `deep_dip` trigger: 252d drawdown <= -{deep_dip_dd:.0%} (0% selling); "
        f"`e2e_harvest` trigger: SMA200 extension > +{e2e_ext:.0%}, rotate {e2e_frac:.0%} "
        "into remaining sleeves (100% equities)",
        "- Multiples are terminal wealth divided by total contributed capital (= 1.0).",
        *(f"- Window: {n}" for n in notes),
        "",
    ]
    for label, df in fixed_tables.items():
        if df.empty:
            continue
        show = df.sort_values(["med", "beat_qqq"], ascending=False).set_index(["portfolio", "mode"])
        cols = [
            "starts",
            "pos_rate",
            "beat_spy",
            "beat_qqq",
            "worst",
            "p10",
            "med",
            "p75",
            "p90",
            "flex_worst",
            "flex_med",
            "flex_fired",
            "mid_dd_med",
            "mid_dd_max",
            "turnover_py",
        ]
        lines += [f"## Fixed Portfolios — {label}", "", frame_md(show[cols], digits=3), ""]

    if not rot_table.empty:
        rshow = rot_table.sort_values("med_across_phases", ascending=False).set_index("strategy")
        lines += [
            "## Point-in-Time `prior` Rotation (All Calendar Starting Phases, 50:50 Ratio)",
            "",
            frame_md(rshow, digits=3),
            "",
        ]

    lines += [
        "## Caveats",
        "",
        "- Past under fixed rules, not a forecast; no taxes or broker FX spreads beyond `cost_bps`.",
        "- Survivorship: `MEM` uses the three surviving memory makers (MU, SK hynix, Samsung) net "
        "of DRAM's 0.65%/yr fee; the watchlist holds funds that exist today.",
        "- Every trade fills on the next US trading day's close (`t+1`) after the month-end signal.",
        "- `mid_dd_*` measures peak-to-trough drawdown of accumulated portfolio wealth during "
        "Months 12..60.",
        "",
    ]
    return "\n".join(lines)


def _fetch_universe_closes(
    as_of: str | None, period: str
) -> tuple[dict[str, pd.Series], dict[str, str], list[str], list[str]]:
    """Download completed closes for core ETFs, ranking universe and the memory basket."""
    import collect
    from etf_universe import RUN_CONFIG, ranking_universe, universe_frame

    wl = ranking_universe()
    meta = universe_frame()
    group_of = {str(t): str(meta.loc[t, "group"]) for t in wl if t in meta.index}
    secular = [t for t in wl if group_of.get(t) in SECULAR_GROWTH_GROUPS]

    lev_cfg = RUN_CONFIG["leverage_test"]
    basket_cfg = lev_cfg["basket"]
    core_tks = ["SPY", "QQQ", "VGT", "CIBR", "IGV", "PPA", "SMH"]
    extra_basket = [*basket_cfg["members"], basket_cfg["fx"]]
    all_needed = sorted(set(wl) | set(core_tks) | set(extra_basket))

    px = collect._download(all_needed, period)
    done = collect.completed_closes(px, as_of)
    closes = {t: done[t] for t in all_needed if t in done}
    fee_core = float(lev_cfg["pairs"]["BASKET"]["fee_core"])
    mem = build_memory_proxy(closes, basket_cfg, fee_core)
    if not mem.empty:
        closes["MEM"] = mem
    return closes, group_of, wl, secular


def _load_cash_rate(series_id: str, as_of: str | None) -> tuple[pd.Series | None, str]:
    if not series_id:
        return None, "0%"
    import fred

    try:
        s = fred.fetch_fred_series(series_id, as_of=as_of).dropna() / 100.0
    except Exception as exc:
        print(f"cash rate {series_id} unavailable ({exc}); using 0%")
        return None, "0%"
    if s.empty:
        return None, "0%"
    return s, f"FRED {series_id}"


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    import runmeta
    from etf_universe import RUN_CONFIG

    p = argparse.ArgumentParser(description="5-year max-growth tournament on 1x ETFs.")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    p.add_argument("--window-start", type=ta.iso_date, default=None, help="YYYY-MM-DD lower bound")
    p.add_argument("--period", default="max", help="yfinance history period (default max)")
    p.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="months (default 60)")
    p.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS, help="bp per side")
    p.add_argument(
        "--ratios",
        nargs="+",
        default=["20:80", "50:50", "80:20"],
        help="LumpSum:DCA ratios, e.g. 20:80 50:50 80:20",
    )
    p.add_argument("--modern", action="store_true", help="use CIBR instead of IGV (2015+)")
    p.add_argument("--cash-series", default="DFF", help="FRED cash series ('' = 0%)")
    p.add_argument(
        "--deep-dip-dd",
        type=float,
        default=DEFAULT_DEEP_DIP_DD,
        help="252d drawdown trigger for deep_dip / e2e_harvest (default 0.25)",
    )
    p.add_argument(
        "--e2e-ext",
        type=float,
        default=DEFAULT_E2E_EXT,
        help="SMA200 extension trigger for e2e_harvest (default 0.50)",
    )
    p.add_argument(
        "--e2e-frac",
        type=float,
        default=DEFAULT_E2E_FRAC,
        help="trim fraction rotated into remaining sleeves in e2e_harvest (default 0.25)",
    )
    p.add_argument("--stem", default=None, help="output path stem (default data/growth_replay)")
    args = p.parse_args(argv)

    ratios = [parse_ratio(r) for r in args.ratios]
    closes, group_of, wl, secular = _fetch_universe_closes(args.as_of, args.period)
    panel = align_month_ends(closes, benchmark="SPY")
    if args.window_start:
        cut = pd.Timestamp(args.window_start)
        keep = panel.exec_px.index >= cut
        panel = MonthPanel(
            exec_date=panel.exec_date.loc[keep],
            exec_px=panel.exec_px.loc[keep],
            sig_ext=panel.sig_ext.loc[keep],
            sig_dd=panel.sig_dd.loc[keep],
        )
    cash_rate, cash_label = _load_cash_rate(args.cash_series, args.as_of)
    portfolios = MODERN_PORTFOLIOS if args.modern else LONG_HISTORY_PORTFOLIOS
    window_notes = shared_window_notes(panel, portfolios, horizon=args.horizon)

    fixed_tables: dict[str, pd.DataFrame] = {}
    csv_parts: list[pd.DataFrame] = []
    for share, lbl in ratios:
        key = f"Ratio {lbl} ({cash_label})"
        tbl = rolling_portfolio_replay(
            panel,
            portfolios,
            horizon=args.horizon,
            initial_share=share,
            cost_bps=args.cost_bps,
            cash_rate=cash_rate,
            deep_dip_dd=args.deep_dip_dd,
            e2e_ext=args.e2e_ext,
            e2e_frac=args.e2e_frac,
        )
        fixed_tables[key] = tbl
        if not tbl.empty:
            csv_parts.append(tbl.assign(ratio=lbl, cash=cash_label))

    # Also evaluate cycle_tp at 0% cash on 50:50 so both cash bounds are visible.
    if cash_rate is not None:
        zero_tbl = rolling_portfolio_replay(
            panel,
            portfolios,
            modes=("cycle_tp",),
            horizon=args.horizon,
            initial_share=0.50,
            cost_bps=args.cost_bps,
            cash_rate=None,
        )
        if not zero_tbl.empty:
            fixed_tables["Cycle TP Cash Bound — Ratio 50:50 (0% cash)"] = zero_tbl
            csv_parts.append(zero_tbl.assign(ratio="50:50", cash="0%"))

    signs = prior.configured_signals(RUN_CONFIG)
    rot_start = panel.exec_px.index[panel.exec_px.index >= pd.Timestamp("2007-05-31")]
    rot_panel = MonthPanel(
        exec_date=panel.exec_date.loc[rot_start],
        exec_px=panel.exec_px.loc[rot_start],
        sig_ext=panel.sig_ext.loc[rot_start],
        sig_dd=panel.sig_dd.loc[rot_start],
    )
    rot_tbl = rotation_tournament(
        closes,
        rot_panel,
        group_of,
        signs,
        secular_tickers=secular,
        all_tickers=wl,
        horizon=args.horizon,
        initial_share=0.50,
        cost_bps=args.cost_bps,
        cash_rate=cash_rate,
    )

    default_name = "growth_replay" if args.as_of is None else f"growth_replay_asof_{args.as_of}"
    stem = Path(args.stem or _ROOT / "data" / default_name)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if csv_parts:
        pd.concat(csv_parts, ignore_index=True).to_csv(stem.with_suffix(".csv"), index=False)
    if not rot_tbl.empty:
        rot_tbl.to_csv(stem.with_name(stem.name + "_rotation.csv"), index=False)
    md = format_report_md(
        fixed_tables,
        rot_tbl,
        as_of=args.as_of,
        window_start=args.window_start,
        cost_bps=args.cost_bps,
        horizon=args.horizon,
        cash_label=cash_label,
        deep_dip_dd=args.deep_dip_dd,
        e2e_ext=args.e2e_ext,
        e2e_frac=args.e2e_frac,
        notes=window_notes,
    )
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(
        stem.with_suffix(".csv"),
        runmeta.run_meta(
            as_of=args.as_of,
            window_start=args.window_start,
            horizon=args.horizon,
            cost_bps=args.cost_bps,
            modern=args.modern,
            deep_dip_dd=args.deep_dip_dd,
            e2e_ext=args.e2e_ext,
            e2e_frac=args.e2e_frac,
        ),
    )
    print(md)


if __name__ == "__main__":
    main()
