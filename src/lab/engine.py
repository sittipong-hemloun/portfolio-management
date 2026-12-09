"""Core Beat-QQQ Research Lab simulation engine and mandatory zero-look-ahead verifier.

Pure computation (no network or disk I/O). Every pluggable idea defines an `IdeaSpec` and a
`weights_fn(panel_t, t) -> Mapping[str, float]` that receives a strictly truncated `LabPanel`
up to completed month-end `t`. Every trade fills at the next US trading day's close (`t+1`),
paying `cost_bps` per side on every traded dollar; unallocated weight sits in `CASH` earning
`FRED DFF` (and reports a 0%-cash bound whenever cash is meaningfully held).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "config"))

import edca_rules  # noqa: E402
import leverage_sim as ls  # noqa: E402
from digest import frame_md  # noqa: E402

CHANNELS: tuple[str, ...] = (
    "stocks",
    "leverage",
    "return_stacking",
    "thematic_1x",
    "regime_sizing",
    "other",
)
VERDICTS: tuple[str, ...] = (
    "PASS",
    "CANDIDATE",
    "HYPOTHESIS",
    "WATCH",
    "FAIL",
    "NO_EVIDENCE",
    "REF",
)
DEFAULT_HORIZONS: tuple[int, ...] = (36, 60, 84)
DEFAULT_RATIOS: tuple[tuple[float, str], ...] = ((0.20, "20:80"), (1.00, "100:0"))
DEFAULT_COST_BPS = 15.0
DEFAULT_FLEX_CEILING = 84
DEFAULT_FLEX_TRIGGER = -0.25
DEFAULT_FLEX_RECOVER = -0.10
DEFAULT_ABANDON_REL = 0.75
DEFAULT_ABANDON_DD = -0.50
CASH = "CASH"
NAN = float("nan")


class LookAheadError(RuntimeError):
    """Raised when an idea's `weights_fn` changes past decisions after future prices are shocked."""


@dataclass(frozen=True)
class SyntheticLeg:
    """Daily-reset leveraged synthetic series built from an underlying close + FRED DFF."""

    name: str
    underlying: str
    leverage: float
    fee_annual: float = 0.0095
    extra_spread: float = 0.005


@dataclass(frozen=True)
class ProxyLeg:
    """Pre-inception history for one traded ticker, used only by `--extend-proxy` runs.

    `source` is `KF49:<Ind>` (Ken French 49-industry VW daily returns), `KF49:<A>+<B>+...`
    (equal daily mix of those industries) or `YF:<TICKER>` (a yfinance adjusted close). The
    proxy's daily returns, net of `fee_annual`, are chained into the real series from `splice`
    (default: the real series' first close), so the level never jumps at the join."""

    ticker: str
    source: str
    fee_annual: float = 0.0
    splice: str | None = None


@dataclass(frozen=True)
class DipAddRule:
    """Extra contributions after a drawdown: when the portfolio's own TWR drawdown known at
    month-end `m` is `<= trigger`, add `k` x the plan's monthly amount for `months` months.
    One episode at a time; the rule re-arms only after the drawdown recovers above `trigger`."""

    trigger: float
    k: float
    months: int

    @property
    def label(self) -> str:
        return f"dd<={self.trigger:.0%} +{self.k:g}x {self.months}m"


@dataclass(frozen=True)
class IdeaSpec:
    """Pre-registration metadata and execution rules for one pluggable Beat-QQQ idea."""

    id: str
    slug: str
    title: str
    channel: str
    hypothesis: str
    tickers: tuple[str, ...]
    signal_tickers: tuple[str, ...] = ()
    synthetic_legs: tuple[SyntheticLeg, ...] = ()
    hindsight: bool = False
    rebalance_mode: str = "dynamic"  # dynamic | cashflow | deep_dip_cap
    band_pp: float = 0.0
    deep_dip_dd: float = 0.25
    deep_dip_cap: float = 0.15
    cost_bps: float = DEFAULT_COST_BPS
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    ratios: tuple[tuple[float, str], ...] = DEFAULT_RATIOS
    invalidation: str = ""
    trials_count: int = 1
    params: Mapping[str, object] = field(default_factory=dict)
    # Extra annual drag on the `MEM` memory proxy beyond its 0.65% fee (e.g. DRAM's ~0.7%
    # swap spread on ~43% of NAV, the basis of RESEARCH_2026-12-06 section 1.2).
    mem_extra_drag: float = 0.0
    # `--extend-proxy` only: pre-inception history per ticker, and the pre-registered
    # out-of-sample cohort cut (starts strictly before this date are the OOS test).
    proxy_legs: tuple[ProxyLeg, ...] = ()
    oos_before: str | None = None

    def __post_init__(self) -> None:
        if self.channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, got {self.channel!r}")
        if self.rebalance_mode not in ("dynamic", "cashflow", "deep_dip_cap"):
            raise ValueError(f"invalid rebalance_mode {self.rebalance_mode!r}")
        if not self.tickers:
            raise ValueError("IdeaSpec.tickers cannot be empty")


@dataclass(frozen=True)
class LabPanel:
    """Point-in-time daily and completed month-end market tables aligned to US trading days."""

    daily_closes: pd.DataFrame
    sig_dates: pd.DatetimeIndex
    exec_dates: pd.Series
    sig_px: pd.DataFrame
    exec_px: pd.DataFrame
    sig_ext: pd.DataFrame
    sig_dd: pd.DataFrame
    cash_rate: pd.Series | None = None
    fx_rate: pd.Series | None = None

    def upto(self, t: int) -> LabPanel:
        """Strictly truncate every table to rows <= completed month-end `t` (zero look-ahead)."""
        cutoff = self.sig_dates[t]
        d_cut = self.daily_closes.loc[self.daily_closes.index <= cutoff]
        s_slice = slice(0, t + 1)
        cr = (
            self.cash_rate.loc[self.cash_rate.index <= cutoff]
            if self.cash_rate is not None
            else None
        )
        fx = self.fx_rate.loc[self.fx_rate.index <= cutoff] if self.fx_rate is not None else None
        ep_cut = self.exec_px.iloc[s_slice].copy()
        if len(ep_cut) > 0:
            ep_cut.iloc[-1] = np.nan
        return LabPanel(
            daily_closes=d_cut,
            sig_dates=self.sig_dates[s_slice],
            exec_dates=self.exec_dates.iloc[s_slice],
            sig_px=self.sig_px.iloc[s_slice],
            exec_px=ep_cut,
            sig_ext=self.sig_ext.iloc[s_slice],
            sig_dd=self.sig_dd.iloc[s_slice],
            cash_rate=cr,
            fx_rate=fx,
        )


WeightsFn = Callable[[LabPanel, int], Mapping[str, float]]


@dataclass(frozen=True)
class EvaluationResult:
    """Complete standardized Beat-QQQ evaluation output for one idea."""

    spec: IdeaSpec
    verdict: str
    reason: str
    lookahead_ok: bool
    summary: pd.DataFrame
    primary_row: Mapping[str, object]
    thb_row: Mapping[str, object] | None
    zero_cash_row: Mapping[str, object] | None
    span_start: str
    span_end: str
    cohorts: pd.DataFrame | None = None


def build_synthetic_leveraged(
    underlying: pd.Series,
    leg: SyntheticLeg,
    cash_rate: pd.Series | None = None,
) -> pd.Series:
    """Model a daily-reset `L`-x leveraged ETF from underlying daily closes + `FRED DFF`."""
    u = underlying.dropna().sort_index()
    if u.empty:
        return pd.Series(dtype=float, name=leg.name)
    r_u = u.pct_change().fillna(0.0)
    rows_py = ls.rows_per_year(u.index)
    if cash_rate is not None and not cash_rate.empty:
        cr = cash_rate.dropna().sort_index()
        dff = cr.reindex(cr.index.union(u.index)).ffill().reindex(u.index).fillna(0.0)
    else:
        dff = pd.Series(0.0, index=u.index)
    borrow = max(leg.leverage - 1.0, 0.0) * (dff + leg.extra_spread) / rows_py
    r_lev = (leg.leverage * r_u - borrow - leg.fee_annual / rows_py).clip(lower=-0.99)
    r_lev.iloc[0] = 0.0
    return (1.0 + r_lev).cumprod().rename(leg.name)


def splice_proxy(
    real: pd.Series | None,
    proxy_level: pd.Series,
    *,
    fee_annual: float = 0.0,
    splice: str | None = None,
    name: str | None = None,
) -> pd.Series:
    """Chain a proxy's daily returns (net of `fee_annual`) into a real series at `splice`.

    Returns are joined, never levels: proxy returns up to and including the splice day, the
    real series' own returns after it. `splice` defaults to the real series' first close; with
    no real series the result is the proxy alone. The level is 1.0 on the proxy's first day."""
    p = proxy_level.dropna().astype(float).sort_index()
    if p.empty:
        raise ValueError("splice_proxy: empty proxy series")
    rows_py = ls.rows_per_year(p.index)
    r_p = (p / p.shift(1) - 1.0) - fee_annual / rows_py
    r_p.iloc[0] = 0.0
    r_real = pd.Series(dtype=float)
    if real is not None and not real.dropna().empty:
        rr = real.dropna().astype(float).sort_index()
        s = pd.Timestamp(splice) if splice is not None else pd.Timestamp(rr.index[0])
        r_real = (rr / rr.shift(1) - 1.0).loc[rr.index > s].dropna()
        r_p = r_p.loc[r_p.index <= s]
        if r_p.empty:
            raise ValueError(f"splice_proxy: proxy has no history on/before {s.date()}")
    ret = pd.concat([r_p, r_real])
    ret = ret[~ret.index.duplicated(keep="first")].sort_index()
    out = (1.0 + ret).cumprod()
    return out.rename(name or (real.name if real is not None else proxy_level.name))


def build_lab_panel(
    closes: Mapping[str, pd.Series],
    *,
    benchmark: str = "SPY",
    sma_window: int = 200,
    high_window: int = 252,
    cash_rate: pd.Series | None = None,
    fx_rate: pd.Series | None = None,
) -> LabPanel:
    """Align closes to US trading days (`benchmark`), building completed month-end signals
    and next-bar execution prices without ever backfilling before a series' inception."""
    if benchmark not in closes or closes[benchmark].dropna().empty:
        raise ValueError(f"benchmark {benchmark!r} missing or empty")
    us_days = closes[benchmark].dropna().sort_index().index
    daily: dict[str, pd.Series] = {}
    ext_map: dict[str, pd.Series] = {}
    dd_map: dict[str, pd.Series] = {}
    for tk, raw in closes.items():
        s = raw.dropna().sort_index()
        if s.empty:
            continue
        first, last = s.index[0], s.index[-1]
        in_span = us_days[(us_days >= first) & (us_days <= last)]
        if len(in_span) == 0:
            continue
        aligned = s.reindex(s.index.union(in_span)).ffill().reindex(in_span).reindex(us_days)
        daily[tk] = aligned
        sma = aligned.rolling(sma_window, min_periods=sma_window).mean()
        hi = aligned.rolling(high_window, min_periods=1).max()
        ext_map[tk] = aligned / sma - 1.0
        dd_map[tk] = aligned / hi - 1.0

    bench_s = daily[benchmark].dropna()
    me = edca_rules.month_end_closes(bench_s)
    me = me[me.index.to_period("M") < bench_s.index[-1].to_period("M")]
    pos = us_days.get_indexer(me.index)
    valid = (pos >= 0) & (pos + 1 < len(us_days))
    sig_idx = me.index[valid]
    nxt_idx = us_days[pos[valid] + 1]

    daily_df = pd.DataFrame(daily, index=us_days)
    sig_px = pd.DataFrame({t: s.loc[sig_idx].to_numpy() for t, s in daily.items()}, index=sig_idx)
    exec_px = pd.DataFrame(
        {t: s.loc[nxt_idx].to_numpy() for t, s in daily.items()}, index=sig_idx
    ).where(sig_px.notna())
    sig_ext = pd.DataFrame(
        {t: s.loc[sig_idx].to_numpy() for t, s in ext_map.items()}, index=sig_idx
    )
    sig_dd = pd.DataFrame({t: s.loc[sig_idx].to_numpy() for t, s in dd_map.items()}, index=sig_idx)
    exec_dates = pd.Series(nxt_idx, index=sig_idx, name="exec_date")
    return LabPanel(
        daily_closes=daily_df,
        sig_dates=sig_idx,
        exec_dates=exec_dates,
        sig_px=sig_px,
        exec_px=exec_px,
        sig_ext=sig_ext,
        sig_dd=sig_dd,
        cash_rate=cash_rate,
        fx_rate=fx_rate,
    )


def _normalize_weights(
    raw: Mapping[str, float], allowed_assets: Sequence[str]
) -> tuple[np.ndarray, float]:
    """Validate long-only target weights; unallocated remainder goes into `CASH`."""
    allowed = set(allowed_assets) | {CASH}
    extra = set(raw) - allowed
    if extra:
        raise ValueError(f"weights_fn returned undeclared tickers {sorted(extra)}")
    vec = np.zeros(len(allowed_assets), dtype=float)
    for i, tk in enumerate(allowed_assets):
        w = float(raw.get(tk, 0.0))
        if not math.isfinite(w) or w < -1e-9:
            raise ValueError(f"invalid negative/non-finite weight {w} for {tk}")
        vec[i] = max(w, 0.0)
    explicit_cash = float(raw.get(CASH, 0.0))
    if not math.isfinite(explicit_cash) or explicit_cash < -1e-9:
        raise ValueError(f"invalid negative/non-finite CASH weight {explicit_cash}")
    asset_sum = float(vec.sum())
    if asset_sum + max(explicit_cash, 0.0) > 1.0 + 1e-6:
        raise ValueError(
            f"target weights exceed 1.0: assets={asset_sum:.4f}, cash={explicit_cash:.4f}"
        )
    if asset_sum > 1.0:
        vec = vec / asset_sum
        asset_sum = 1.0
    return vec, max(1.0 - asset_sum, 0.0)


def _shock_future_panel(panel: LabPanel, cut_t: int, factor: float) -> LabPanel:
    """Multiply every price strictly AFTER `sig_dates[cut_t]` by `factor` and scramble future signals."""
    cutoff = panel.sig_dates[cut_t]
    d2 = panel.daily_closes.copy()
    d2.loc[d2.index > cutoff] = d2.loc[d2.index > cutoff] * factor
    sp2 = panel.sig_px.copy()
    ep2 = panel.exec_px.copy()
    se2 = panel.sig_ext.copy()
    sd2 = panel.sig_dd.copy()
    ep2.iloc[cut_t:] = ep2.iloc[cut_t:] * factor
    if cut_t + 1 < len(sp2):
        sp2.iloc[cut_t + 1 :] = sp2.iloc[cut_t + 1 :] * factor
        se2.iloc[cut_t + 1 :] = se2.iloc[cut_t + 1 :] * -2.0 + 0.5
        sd2.iloc[cut_t + 1 :] = -0.80
    return LabPanel(
        daily_closes=d2,
        sig_dates=panel.sig_dates,
        exec_dates=panel.exec_dates,
        sig_px=sp2,
        exec_px=ep2,
        sig_ext=se2,
        sig_dd=sd2,
        cash_rate=panel.cash_rate,
        fx_rate=panel.fx_rate,
    )


def verify_zero_lookahead(spec: IdeaSpec, panel: LabPanel, weights_fn: WeightsFn) -> bool:
    """Automatic anti-look-ahead guard: shocks future prices after interior cut points and
    aborts with `LookAheadError` if any weight at or before the cut changes."""
    assets = [t for t in spec.tickers if t != CASH]
    n = len(panel.sig_dates)
    if n < 6:
        return True
    probes = sorted({max(1, int(n * f)) for f in (0.30, 0.55, 0.80) if int(n * f) < n - 1})
    for cut_t in probes:
        base_w, base_c = _normalize_weights(weights_fn(panel.upto(cut_t), cut_t), assets)
        # Also call with the full shocked panel passed directly to catch functions that ignore upto().
        for factor in (0.15, 4.0):
            shocked = _shock_future_panel(panel, cut_t, factor)
            sh_w, sh_c = _normalize_weights(weights_fn(shocked, cut_t), assets)
            if not np.allclose(base_w, sh_w, atol=1e-10) or abs(base_c - sh_c) > 1e-10:
                raise LookAheadError(
                    f"Idea {spec.id}_{spec.slug} leaked future data at t={cut_t} "
                    f"({panel.sig_dates[cut_t].date()}): weights changed when future bars "
                    f"were shocked by {factor}x"
                )
    return True


def _fx_vec(fx_rate: pd.Series | None, dates: pd.Index) -> np.ndarray:
    if fx_rate is None or fx_rate.empty:
        return np.ones(len(dates), dtype=float)
    vals = np.array([float(fx_rate.asof(d)) for d in dates], dtype=float)
    if not np.all(np.isfinite(vals) & (vals > 0)):
        raise ValueError("fx_rate has missing or non-positive values inside evaluation span")
    return vals


def _rate_vec(cash_rate: pd.Series | None, dates: pd.Index) -> np.ndarray:
    if cash_rate is None or cash_rate.empty:
        return np.zeros(len(dates), dtype=float)
    return np.array([float(np.nan_to_num(cash_rate.asof(d))) for d in dates], dtype=float)


def _contrib_cashflow(vals: np.ndarray, add: float, w_tgt: np.ndarray, cost: float) -> np.ndarray:
    if add <= 0:
        return vals
    tot = float(vals.sum())
    if tot <= 0:
        return vals + w_tgt * add * (1.0 - cost)
    deficit = np.maximum(w_tgt * (tot + add) - vals, 0.0)
    dsum = float(deficit.sum())
    alloc = (deficit / dsum) * add if dsum > 0 else w_tgt * add
    return vals + alloc * (1.0 - cost)


def _simulate_lab_window(
    px: np.ndarray,
    dd_mat: np.ndarray,
    w_mat: np.ndarray,
    c_vec: np.ndarray,
    rates: np.ndarray,
    fx_vals: np.ndarray,
    *,
    horizon: int,
    initial_share: float,
    cost_bps: float,
    rebalance_mode: str,
    band_pp: float,
    deep_dip_dd: float,
    deep_dip_cap: float,
    dip_rule: DipAddRule | None = None,
    contrib_path: np.ndarray | None = None,
    blocked: np.ndarray | None = None,
) -> dict[str, object]:
    """Simulate one `horizon`-month window (plus flexible extension to Month 84).

    `dip_rule` adds extra contributions from the window's own known TWR drawdown;
    `contrib_path` replaces the monthly amounts outright (how a benchmark receives the very
    same cash flows); `blocked` (horizon x assets, bool) keeps new money out of an asset that
    month (kill-switch: its share goes to the unblocked assets, or to cash if none)."""
    cost = cost_bps / 10_000.0
    monthly_rep = (1.0 - initial_share) / horizon
    n_assets = px.shape[1]
    contribs = np.zeros(horizon, dtype=float)
    dip_left = 0
    dip_armed = True

    init_usd = initial_share / float(fx_vals[0])
    vals = w_mat[0] * init_usd * (1.0 - cost)
    cash = float(c_vec[0]) * init_usd

    turn_sum = 0.0
    cash_shares: list[float] = []
    wealth_path = np.empty(horizon + 1, dtype=float)
    twr_dd_path = np.empty(horizon + 1, dtype=float)
    wealth_path[0] = (float(vals.sum()) + cash) * float(fx_vals[0])
    twr_dd_path[0] = 0.0
    twr_nav = 1.0
    twr_peak = 1.0
    twr_dd_min = 0.0
    cb_min = 0.0
    cum_contrib = initial_share

    for m in range(horizon):
        v_before_rep = (float(vals.sum()) + cash) * float(fx_vals[m])
        if contrib_path is not None:
            add_rep = float(contrib_path[m])
        else:
            add_rep = monthly_rep
            if dip_rule is not None:
                dd_known = float(twr_dd_path[m]) if m > 0 else 0.0
                if dip_left == 0 and not dip_armed and dd_known > dip_rule.trigger:
                    dip_armed = True
                if dip_left == 0 and dip_armed and dd_known <= dip_rule.trigger:
                    dip_left = int(dip_rule.months)
                    dip_armed = False
                if dip_left > 0:
                    add_rep += float(dip_rule.k) * monthly_rep
                    dip_left -= 1
        contribs[m] = add_rep
        add_usd = add_rep / float(fx_vals[m])
        cum_contrib += add_rep

        w_tgt = w_mat[m]
        c_tgt = float(c_vec[m])
        if blocked is not None and bool(np.any(blocked[m] & (w_tgt > 0))):
            free = (~blocked[m]) & (w_tgt > 0)
            moved = float(w_tgt[~free].sum())
            w_tgt = np.where(free, w_tgt, 0.0)
            if free.any():
                w_tgt = w_tgt * (1.0 + moved / float(w_tgt.sum()))
            else:
                c_tgt += moved
        w_sum = float(w_tgt.sum())

        if rebalance_mode == "dynamic" and blocked is not None and bool(np.any(blocked[m])):
            # Kill-switch: stop adding, never sell - new money only, by the unblocked weights.
            if w_sum > 0:
                vals = _contrib_cashflow(vals, add_usd * w_sum, w_tgt / w_sum, cost)
            cash += add_usd * c_tgt
        elif rebalance_mode == "dynamic":
            tot_before = float(vals.sum()) + cash + add_usd
            tgt_vals = w_tgt * tot_before
            tgt_cash = c_tgt * tot_before
            cur_w = vals / tot_before if tot_before > 0 else np.zeros(n_assets)
            do_reb = (
                band_pp <= 0.0
                or float(np.max(np.abs(cur_w - w_tgt))) >= band_pp
                or abs((cash + add_usd) / max(tot_before, 1e-12) - c_tgt) >= band_pp
            )
            if do_reb and tot_before > 0:
                delta = tgt_vals - vals
                buys = float(np.sum(np.maximum(delta, 0.0)))
                sells = float(np.sum(np.maximum(-delta, 0.0)))
                fee = cost * (buys + sells)
                # Scale total post-trade wealth smoothly by fee friction.
                scale = max(tot_before - fee, 0.0) / tot_before
                vals = tgt_vals * scale
                cash = tgt_cash * scale
                turn_sum += min(buys, sells) / tot_before
            else:
                if w_sum > 0:
                    vals = _contrib_cashflow(vals, add_usd * w_sum, w_tgt / w_sum, cost)
                cash += add_usd * c_tgt
        elif rebalance_mode == "cashflow":
            if w_sum > 0:
                vals = _contrib_cashflow(vals, add_usd * w_sum, w_tgt / w_sum, cost)
            cash += add_usd * c_tgt
        else:  # deep_dip_cap (0% sell)
            eq_add = add_usd * w_sum
            cash += add_usd * c_tgt
            if eq_add > 0 and w_sum > 0:
                w_eq = w_tgt / w_sum
                tot_eq = float(vals.sum())
                uncapped = (
                    (vals / tot_eq) < (w_eq + deep_dip_cap - 1e-12)
                    if tot_eq > 0
                    else np.ones(n_assets, dtype=bool)
                )
                dip_elig = (
                    uncapped & (w_eq > 0) & np.isfinite(dd_mat[m]) & (dd_mat[m] <= -deep_dip_dd)
                )
                if dip_elig.any():
                    cand = np.flatnonzero(dip_elig)
                    pick = int(cand[int(np.argmin(dd_mat[m, cand]))])
                    vals = vals.copy()
                    vals[pick] += eq_add * (1.0 - cost)
                else:
                    act = uncapped & (w_eq > 0)
                    if not act.any():
                        act = w_eq > 0
                    sub_w = w_eq[act] / float(w_eq[act].sum())
                    vals = vals.copy()
                    vals[act] = _contrib_cashflow(vals[act], eq_add, sub_w, cost)

        vals = vals * (px[m + 1] / px[m])
        if cash > 0:
            cash *= 1.0 + float(rates[m]) / 12.0
        tot_post_usd = float(vals.sum()) + cash
        cash_shares.append(cash / tot_post_usd if tot_post_usd > 0 else 0.0)
        w_post_rep = tot_post_usd * float(fx_vals[m + 1])
        wealth_path[m + 1] = w_post_rep

        denom = v_before_rep + add_rep
        if denom > 0:
            twr_nav *= w_post_rep / denom
            twr_peak = max(twr_peak, twr_nav)
            cur_dd = twr_nav / twr_peak - 1.0
            twr_dd_min = min(twr_dd_min, cur_dd)
            twr_dd_path[m + 1] = cur_dd
        else:
            twr_dd_path[m + 1] = twr_dd_path[m]
        if cum_contrib > 0:
            cb_min = min(cb_min, w_post_rep / cum_contrib - 1.0)

    mult_end = float(wealth_path[horizon])
    trail_peak = float(np.max(wealth_path[max(0, horizon - 12) : horizon + 1]))
    # Flexible exit up to remaining rows in `px` (capped at Month 84 by caller).
    mult_flex = mult_end
    flex_fired = False
    if (
        trail_peak > 0
        and (mult_end / trail_peak - 1.0) <= DEFAULT_FLEX_TRIGGER
        and len(px) > horizon + 1
    ):
        flex_fired = True
        v_ext = vals.copy()
        c_ext = cash
        for k in range(horizon, len(px) - 1):
            v_ext = v_ext * (px[k + 1] / px[k])
            c_ext = c_ext * (1.0 + float(rates[k]) / 12.0)
            tot_k = (float(v_ext.sum()) + c_ext) * float(fx_vals[k + 1])
            mult_flex = tot_k
            if tot_k >= trail_peak * (1.0 + DEFAULT_FLEX_RECOVER):
                break

    return {
        "mult_end": mult_end,
        "mult_flex": mult_flex,
        "flex_fired": flex_fired,
        "twr_dd": twr_dd_min,
        "cb_min": cb_min,
        "turn_py": turn_sum / (horizon / 12.0),
        "cash_med": float(np.median(cash_shares)) if cash_shares else 0.0,
        "wealth_path": wealth_path,
        "twr_dd_path": twr_dd_path,
        "contribs": contribs,
        "total_contrib": float(initial_share + contribs.sum()),
    }


def _approx_neff(log_diffs: np.ndarray, *, horizon: int = 60) -> float:
    """Bartlett/Newey-West effective sample size for overlapping `horizon`-month windows,
    capped strictly by the number of non-overlapping `horizon`-month periods `(n + h) / h`."""
    n = len(log_diffs)
    if n < 6:
        return NAN
    x = np.asarray(log_diffs, dtype=float)
    x = x - float(np.mean(x))
    denom = float(np.dot(x, x))
    if denom <= 1e-16:
        return NAN
    max_lag = min(max(horizon - 1, 1), n - 1)
    lrv_mult = 1.0
    for k in range(1, max_lag + 1):
        rho_k = float(np.dot(x[:-k], x[k:]) / denom)
        lrv_mult += 2.0 * (1.0 - k / (max_lag + 1.0)) * rho_k
    n_nonoverlap = float(n + horizon) / float(max(horizon, 1))
    if lrv_mult <= 1e-9:
        return max(1.0, n_nonoverlap)
    return float(min(n_nonoverlap, max(1.0, n / lrv_mult)))


def _eval_slice(
    px_all: np.ndarray,
    dd_all: np.ndarray,
    qqq_px_all: np.ndarray,
    w_all: np.ndarray,
    c_all: np.ndarray,
    dates: pd.DatetimeIndex,
    cash_rate: pd.Series | None,
    fx_rate: pd.Series | None,
    *,
    spec: IdeaSpec,
    horizon: int,
    initial_share: float,
    ratio_label: str,
    currency_label: str,
    cash_label: str,
    start_window: tuple[pd.Timestamp | None, pd.Timestamp | None] = (None, None),
) -> dict[str, object] | None:
    lo, hi = start_window
    starts = [
        i
        for i in range(max(len(dates) - horizon, 0))
        if (lo is None or dates[i] >= lo) and (hi is None or dates[i] < hi)
    ]
    n_starts = len(starts)
    if n_starts <= 0:
        return None
    flex_extra = max(DEFAULT_FLEX_CEILING - horizon, 0)
    rates_all = _rate_vec(cash_rate, dates)
    fx_all = _fx_vec(fx_rate, dates)

    p_outs = []
    q_outs = []
    for i in starts:
        end_i = min(i + horizon + flex_extra + 1, len(dates))
        p_outs.append(
            _simulate_lab_window(
                px_all[i:end_i],
                dd_all[i : i + horizon],
                w_all[i : i + horizon],
                c_all[i : i + horizon],
                rates_all[i:end_i],
                fx_all[i:end_i],
                horizon=horizon,
                initial_share=initial_share,
                cost_bps=spec.cost_bps,
                rebalance_mode=spec.rebalance_mode,
                band_pp=spec.band_pp,
                deep_dip_dd=spec.deep_dip_dd,
                deep_dip_cap=spec.deep_dip_cap,
            )
        )
        q_outs.append(
            _simulate_lab_window(
                qqq_px_all[i:end_i, None],
                np.zeros((horizon, 1)),
                np.ones((horizon, 1)),
                np.zeros(horizon),
                rates_all[i:end_i],
                fx_all[i:end_i],
                horizon=horizon,
                initial_share=initial_share,
                cost_bps=spec.cost_bps,
                rebalance_mode="cashflow",
                band_pp=0.0,
                deep_dip_dd=0.25,
                deep_dip_cap=0.15,
            )
        )

    m_p = np.array([float(o["mult_end"]) for o in p_outs])
    m_q = np.array([float(o["mult_end"]) for o in q_outs])
    m_flex = np.array([float(o["mult_flex"]) for o in p_outs])
    twrs = np.array([float(o["twr_dd"]) for o in p_outs])
    cbs = np.array([float(o["cb_min"]) for o in p_outs])
    turns = np.array([float(o["turn_py"]) for o in p_outs])
    cash_m = np.array([float(o["cash_med"]) for o in p_outs])

    cost = spec.cost_bps / 10_000.0
    monthly_rep = (1.0 - initial_share) / horizon
    rel_dds = []
    ab_mults = []
    ab_flags = []
    for i, po, qo in zip(starts, p_outs, q_outs, strict=True):
        wp = np.asarray(po["wealth_path"], dtype=float)
        wb = np.asarray(qo["wealth_path"], dtype=float)
        ddp = np.asarray(po["twr_dd_path"], dtype=float)
        rel_dds.append(float(np.min(wp[1:] / np.where(wb[1:] > 0, wb[1:], 1.0) - 1.0)))
        trig_k: int | None = None
        for k in range(1, horizon):
            if (wp[k] / max(wb[k], 1e-12)) <= DEFAULT_ABANDON_REL or ddp[k] <= DEFAULT_ABANDON_DD:
                trig_k = k
                break
        if trig_k is None:
            ab_mults.append(float(po["mult_end"]))
            ab_flags.append(False)
        else:
            fx_s = fx_all[i : i + horizon + 1]
            q_s = qqq_px_all[i : i + horizon + 1]
            v_usd = (wp[trig_k] / float(fx_s[trig_k])) * (1.0 - cost) * (1.0 - cost)
            for m in range(trig_k, horizon):
                v_usd += (monthly_rep / float(fx_s[m])) * (1.0 - cost)
                v_usd *= float(q_s[m + 1] / q_s[m])
            ab_mults.append(v_usd * float(fx_s[horizon]))
            ab_flags.append(True)

    ab_arr = np.asarray(ab_mults, dtype=float)
    med_p = float(np.median(m_p))
    med_q = float(np.median(m_q))
    beat_q = float(np.mean(m_p > m_q + 1e-9))
    e1 = float(math.log(med_p / med_q)) if med_p > 0 and med_q > 0 else NAN
    e2 = beat_q - 0.50
    log_diffs = np.log(np.maximum(m_p, 1e-12) / np.maximum(m_q, 1e-12))

    return {
        "horizon": horizon,
        "ratio": ratio_label,
        "currency": currency_label,
        "cash_rate": cash_label,
        "starts": n_starts,
        "start_date": dates[starts[0]].strftime("%Y-%m-%d"),
        "end_date": dates[-1].strftime("%Y-%m-%d"),
        "last_start": dates[starts[-1]].strftime("%Y-%m-%d"),
        "n_eff": _approx_neff(log_diffs, horizon=horizon),
        "E1": e1,
        "E2": e2,
        "beat_qqq": beat_q,
        "pos_rate": float(np.mean(m_p > 1.0)),
        "p10": float(np.percentile(m_p, 10)),
        "med": med_p,
        "qqq_med": med_q,
        "p90": float(np.percentile(m_p, 90)),
        "flex_worst": float(np.min(m_flex)),
        "flex_med": float(np.median(m_flex)),
        "flex_fired": float(np.mean([bool(o["flex_fired"]) for o in p_outs])),
        "twr_dd_med": float(np.median(twrs)),
        "twr_dd_max": float(np.min(twrs)),
        "cb_min_worst": float(np.min(cbs)),
        "rel_dd_min": float(np.min(rel_dds)),
        "abandon_rate": float(np.mean(ab_flags)),
        "ab_beat_qqq": float(np.mean(ab_arr > m_q + 1e-9)),
        "turnover_py": float(np.mean(turns)),
        "cash_med": float(np.median(cash_m)),
    }


@dataclass(frozen=True)
class PreparedIdea:
    """An idea's point-in-time weights and aligned price arrays on its shared history."""

    sub: LabPanel
    assets: list[str]
    w_all: np.ndarray
    c_all: np.ndarray
    px_all: np.ndarray
    dd_all: np.ndarray
    qqq_px_all: np.ndarray
    lookahead_ok: bool
    cash_label: str


def prepare_idea(
    spec: IdeaSpec,
    panel: LabPanel,
    weights_fn: WeightsFn,
    *,
    bench: str = "QQQ",
    verify_lookahead: bool = True,
) -> PreparedIdea:
    """Restrict `panel` to the idea's shared history, run the look-ahead audit, and compute
    every month's point-in-time target weights."""
    assets = [t for t in spec.tickers if t != CASH]
    if not assets:
        raise ValueError("IdeaSpec must contain at least one non-CASH ticker")
    need = sorted({bench, *assets})
    missing = [t for t in need if t not in panel.exec_px.columns]
    if missing:
        raise ValueError(f"missing required tickers in panel: {missing}")

    ok = panel.exec_px[need].notna().all(axis=1)
    idx = panel.exec_px.index[ok]
    if len(idx) < 40:
        raise ValueError(f"insufficient shared history ({len(idx)} months) for {need}")

    sub = LabPanel(
        daily_closes=panel.daily_closes,
        sig_dates=idx,
        exec_dates=panel.exec_dates.loc[idx],
        sig_px=panel.sig_px.loc[idx],
        exec_px=panel.exec_px.loc[idx],
        sig_ext=panel.sig_ext.loc[idx],
        sig_dd=panel.sig_dd.loc[idx],
        cash_rate=panel.cash_rate,
        fx_rate=panel.fx_rate,
    )

    la_ok = verify_zero_lookahead(spec, sub, weights_fn) if verify_lookahead else False

    n_rows = len(sub.sig_dates)
    w_all = np.zeros((n_rows, len(assets)), dtype=float)
    c_all = np.zeros(n_rows, dtype=float)
    for t in range(n_rows):
        w_vec, c_w = _normalize_weights(weights_fn(sub.upto(t), t), assets)
        w_all[t] = w_vec
        c_all[t] = c_w

    px_all = sub.exec_px[assets].to_numpy(dtype=float)
    dd_all = sub.sig_dd[assets].to_numpy(dtype=float)
    qqq_px_all = sub.exec_px[bench].to_numpy(dtype=float)
    cash_lbl = "FRED DFF" if sub.cash_rate is not None and not sub.cash_rate.empty else "0%"
    return PreparedIdea(
        sub=sub,
        assets=assets,
        w_all=w_all,
        c_all=c_all,
        px_all=px_all,
        dd_all=dd_all,
        qqq_px_all=qqq_px_all,
        lookahead_ok=la_ok,
        cash_label=cash_lbl,
    )


DEFAULT_COHORT_ERAS: tuple[tuple[str, str], ...] = (
    ("1985-01-01", "1990-01-01"),
    ("1990-01-01", "1995-01-01"),
    ("1995-01-01", "2000-01-01"),
    ("2000-01-01", "2005-01-01"),
    ("2005-01-01", "2010-01-01"),
    ("2010-01-01", "2015-01-01"),
    ("2015-01-01", "2022-01-01"),
)


def cohort_table(
    spec: IdeaSpec,
    prep: PreparedIdea,
    *,
    eras: Sequence[tuple[str, str]] = DEFAULT_COHORT_ERAS,
    horizon: int = 60,
    initial_share: float = 0.20,
) -> pd.DataFrame:
    """Descriptive yardstick rows (`horizon`m, 20:80, USD) for cohorts starting in each era.
    Each era holds about one independent `horizon`-month observation: read, never test."""
    rows: list[dict[str, object]] = []
    for lo, hi in eras:
        res = _eval_slice(
            prep.px_all,
            prep.dd_all,
            prep.qqq_px_all,
            prep.w_all,
            prep.c_all,
            prep.sub.sig_dates,
            prep.sub.cash_rate,
            None,
            spec=spec,
            horizon=horizon,
            initial_share=initial_share,
            ratio_label="20:80",
            currency_label="USD",
            cash_label=prep.cash_label,
            start_window=(pd.Timestamp(lo), pd.Timestamp(hi)),
        )
        if res is not None:
            rows.append({"era": f"{lo[:4]}-{int(hi[:4]) - 1}", **res})
    return pd.DataFrame(rows)


def evaluate_idea(
    spec: IdeaSpec,
    panel: LabPanel,
    weights_fn: WeightsFn,
    *,
    bench: str = "QQQ",
    verify_lookahead: bool = True,
    start_window: tuple[pd.Timestamp | None, pd.Timestamp | None] = (None, None),
) -> EvaluationResult:
    """Run the full canonical Beat-QQQ evaluation on one pluggable idea.

    `start_window` restricts the cohorts (by start month) that are scored; every window still
    runs on all later data. The verdict reads the scored cohorts only."""
    prep = prepare_idea(spec, panel, weights_fn, bench=bench, verify_lookahead=verify_lookahead)
    sub, la_ok, cash_lbl = prep.sub, prep.lookahead_ok, prep.cash_label
    assets = prep.assets
    w_all, c_all = prep.w_all, prep.c_all
    px_all, dd_all, qqq_px_all = prep.px_all, prep.dd_all, prep.qqq_px_all

    rows: list[dict[str, object]] = []
    for h in spec.horizons:
        for share, rlbl in spec.ratios:
            res = _eval_slice(
                px_all,
                dd_all,
                qqq_px_all,
                w_all,
                c_all,
                sub.sig_dates,
                sub.cash_rate,
                None,
                spec=spec,
                horizon=h,
                initial_share=share,
                ratio_label=rlbl,
                currency_label="USD",
                cash_label=cash_lbl,
                start_window=start_window,
            )
            if res is not None:
                rows.append(res)

    summary_df = pd.DataFrame(rows)
    if summary_df.empty:
        raise ValueError("no horizons fit inside the shared history")

    # Primary yardstick row: 60m 20:80 USD (falling back to first row if history < 60m).
    prim_sub = summary_df[(summary_df["horizon"] == 60) & (summary_df["ratio"] == "20:80")]
    primary_row = (prim_sub.iloc[0] if not prim_sub.empty else summary_df.iloc[0]).to_dict()

    # THB cash-flow check on primary 60m 20:80 when fx_rate is supplied.
    thb_row = None
    if sub.fx_rate is not None and not sub.fx_rate.empty:
        prim_h = int(primary_row["horizon"])
        thb_row = _eval_slice(
            px_all,
            dd_all,
            qqq_px_all,
            w_all,
            c_all,
            sub.sig_dates,
            sub.cash_rate,
            sub.fx_rate,
            spec=spec,
            horizon=prim_h,
            initial_share=0.20,
            ratio_label="20:80",
            currency_label="THB",
            cash_label=cash_lbl,
            start_window=start_window,
        )

    # Zero-cash bound whenever the strategy holds > 1% median cash and DFF was used.
    zero_cash_row = None
    if float(primary_row["cash_med"]) > 0.01 and sub.cash_rate is not None:
        zero_cash_row = _eval_slice(
            px_all,
            dd_all,
            qqq_px_all,
            w_all,
            c_all,
            sub.sig_dates,
            None,
            None,
            spec=spec,
            horizon=int(primary_row["horizon"]),
            initial_share=0.20,
            ratio_label="20:80",
            currency_label="USD",
            cash_label="0%",
            start_window=start_window,
        )

    # Honest stage verdict assignment (never promotes hindsight or unconfirmed ideas to PASS).
    e1_60 = float(primary_row["E1"])
    e2_60 = float(primary_row["E2"])
    ab_60 = float(primary_row["ab_beat_qqq"])
    r84 = summary_df[(summary_df["horizon"] == 84) & (summary_df["ratio"] == "20:80")]
    ok_84 = True if r84.empty else (float(r84.iloc[0]["E1"]) > 0 and float(r84.iloc[0]["E2"]) > 0)

    if spec.id == "000" or (assets == [bench] and float(c_all.max()) == 0.0):
        verdict, reason = "REF", "canonical QQQ benchmark reference"
    elif spec.hindsight:
        verdict = "HYPOTHESIS"
        reason = (
            f"hindsight-selected tickers (descriptive only): 60m E1={e1_60:+.3f}, E2={e2_60:+.3f}"
        )
    elif e1_60 > 0 and e2_60 > 0 and ok_84 and ab_60 > 0.50:
        verdict = "CANDIDATE"
        reason = (
            f"positive E1 & E2 at 60m/84m + survives abandonment (ab_bQQQ={ab_60:.1%}); "
            "requires locked out-of-sample / 1932-1984 confirmation before PASS"
        )
    elif e1_60 > 0 or e2_60 > 0:
        verdict = "WATCH"
        reason = f"mixed signal at 60m (E1={e1_60:+.3f}, E2={e2_60:+.3f}, ab_bQQQ={ab_60:.1%})"
    else:
        verdict = "FAIL"
        reason = f"wrong sign vs QQQ at 60m (E1={e1_60:+.3f}<=0, E2={e2_60:+.3f}<=0)"

    return EvaluationResult(
        spec=spec,
        verdict=verdict,
        reason=reason,
        lookahead_ok=la_ok,
        summary=summary_df,
        primary_row=primary_row,
        thb_row=thb_row,
        zero_cash_row=zero_cash_row,
        span_start=sub.sig_dates[0].strftime("%Y-%m-%d"),
        span_end=sub.sig_dates[-1].strftime("%Y-%m-%d"),
        cohorts=cohort_table(spec, prep),
    )


def format_idea_report_md(res: EvaluationResult, *, as_of: str | None = None) -> str:
    """Render standardized Markdown report for one Research Lab idea run."""
    s = res.spec
    lines = [
        f"# Beat-QQQ Lab Idea `{s.id}_{s.slug}` — {s.title}",
        "",
        "> **เพื่อการศึกษาเชิงทฤษฎีเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน** — "
        "ผลทดสอบเชิงประจักษ์ภายใต้มาตรวัดกลางของ Beat-QQQ Research Lab "
        "(`CANDIDATE` ยังไม่ใช่ `PASS` จนกว่าจะผ่านการยืนยันนอกตัวอย่าง / ข้อมูลปิดผนึก `1932–1984`).",
        "",
        f"- **Stage Verdict:** **`{res.verdict}`** — {res.reason}",
        f"- **Channel:** `{s.channel}` | **Hindsight flag:** `{s.hindsight}` | "
        f"**Zero-Look-Ahead Audit:** `{'PASSED' if res.lookahead_ok else 'SKIPPED'}`",
        f"- **Hypothesis:** {s.hypothesis}",
        f"- **Tickers:** `{', '.join(s.tickers)}` | **Rebalance:** `{s.rebalance_mode}` "
        f"(band `{s.band_pp:.0%}`, cost `{s.cost_bps:g} bp/side`)",
        f"- **Shared Span:** `{res.span_start}`..`{res.span_end}` | "
        f"**Cutoff (`--as-of`):** `{as_of or 'latest completed US close'}`",
        f"- **Invalidation criteria:** {s.invalidation or 'not stated'}",
        "",
        "## 1. Standard Yardstick Results vs QQQ (USD)",
        "",
    ]
    show = res.summary.copy()
    show["case"] = (
        show["horizon"].astype(str)
        + "m "
        + show["ratio"].astype(str)
        + " ("
        + show["cash_rate"].astype(str)
        + ")"
    )
    show = show.set_index("case")
    cols = [
        "starts",
        "n_eff",
        "E1",
        "E2",
        "beat_qqq",
        "pos_rate",
        "p10",
        "med",
        "qqq_med",
        "flex_worst",
        "twr_dd_med",
        "twr_dd_max",
        "cb_min_worst",
        "abandon_rate",
        "ab_beat_qqq",
        "turnover_py",
        "cash_med",
    ]
    lines += [frame_md(show[cols], digits=3), ""]

    extra_rows = []
    if res.thb_row is not None:
        extra_rows.append({"check": "THB Fixed-Cashflow (DEXTHUS)", **res.thb_row})
    if res.zero_cash_row is not None:
        extra_rows.append({"check": "USD 0% Cash Bound", **res.zero_cash_row})
    if extra_rows:
        edf = pd.DataFrame(extra_rows).set_index("check")
        ecols = [
            "horizon",
            "starts",
            "E1",
            "E2",
            "beat_qqq",
            "med",
            "qqq_med",
            "twr_dd_max",
            "abandon_rate",
            "ab_beat_qqq",
        ]
        lines += ["## 2. Currency (THB) & Cash-Rate Bounds", "", frame_md(edf[ecols], digits=3), ""]

    if res.cohorts is not None and not res.cohorts.empty:
        cdf = res.cohorts.set_index("era")
        ccols = [
            "starts",
            "n_eff",
            "E1",
            "E2",
            "beat_qqq",
            "med",
            "qqq_med",
            "twr_dd_max",
            "abandon_rate",
        ]
        lines += [
            "## 3. Start-Era Cohorts (60m 20:80 USD) — descriptive only",
            "",
            "Each era holds about one independent 60-month observation: read it, never test on it.",
            "",
            frame_md(cdf[ccols], digits=3),
            "",
        ]

    lines += [
        "## Caveats",
        "",
        "- Overlapping rolling windows have low effective sample size (`n_eff`); read `n_eff` beside `E1`/`E2`.",
        "- Yahoo ETF/stock histories have survivorship bias; check `hindsight` flag before trusting an edge.",
        "- Every trade fills at next US trading day's close (`t+1`) with `cost_bps` charged on both buys and sells.",
        "",
    ]
    return "\n".join(lines)
