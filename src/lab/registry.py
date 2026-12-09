"""Experiment Registry, Central Ledger (`experiments/ledger.csv`), and CLI (`make idea-*`).

Usage:
  make idea-new  NAME=vol-managed-qld CHANNEL=leverage
  make idea-run  ID=001 [ARGS="--as-of 2026-12-04 --cost-bps 15"]
  make idea-board
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
from digest import frame_md  # noqa: E402
from lab.engine import (  # noqa: E402
    CASH,
    CHANNELS,
    EvaluationResult,
    IdeaSpec,
    WeightsFn,
    build_lab_panel,
    build_synthetic_leveraged,
    evaluate_idea,
    format_idea_report_md,
    splice_proxy,
)

EXPERIMENTS_DIR = _ROOT / "experiments"
IDEAS_DIR = EXPERIMENTS_DIR / "ideas"
LEDGER_PATH = EXPERIMENTS_DIR / "ledger.csv"
IDEAS_OUT_DIR = _ROOT / "data" / "ideas"

LEDGER_COLS: tuple[str, ...] = (
    "id",
    "date_utc",
    "slug",
    "channel",
    "verdict",
    "hindsight",
    "trials_added",
    "span",
    "starts_60m",
    "n_eff_60m",
    "E1_36m",
    "E2_36m",
    "E1_60m",
    "E2_60m",
    "E1_84m",
    "E2_84m",
    "twr_dd_max_60m",
    "abandon_60m",
    "ab_bqqq_60m",
    "E1_60m_thb",
    "turnover_py",
    "notes",
)

_IDEA_FILE_RE = re.compile(r"^(\d{3})_([a-z0-9_]+)\.py$")


def discover_ideas(ideas_dir: Path | str | None = None) -> list[Path]:
    """Return sorted pluggable idea files (`NNN_slug.py`) under `experiments/ideas/`."""
    root = Path(ideas_dir or IDEAS_DIR)
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and _IDEA_FILE_RE.match(p.name))


def load_idea_module(path: Path) -> tuple[IdeaSpec, WeightsFn]:
    """Dynamically load an idea plugin exposing `IDEA: IdeaSpec` and `target_weights(panel, t)`."""
    mod_name = f"_lab_idea_{path.stem}"
    spec_obj = importlib.util.spec_from_file_location(mod_name, path)
    if spec_obj is None or spec_obj.loader is None:
        raise ImportError(f"cannot load idea module from {path}")
    mod = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(mod)
    if not hasattr(mod, "IDEA") or not isinstance(mod.IDEA, IdeaSpec):
        raise ValueError(f"{path.name} must define `IDEA = IdeaSpec(...)`")
    if not hasattr(mod, "target_weights") or not callable(mod.target_weights):
        raise ValueError(f"{path.name} must define `target_weights(panel, t)`")
    return mod.IDEA, mod.target_weights


def next_idea_id(ideas_dir: Path | str | None = None) -> str:
    """Return the next zero-padded 3-digit idea ID (`001`, `002`, ...)."""
    nums = [
        int(m.group(1)) for p in discover_ideas(ideas_dir) if (m := _IDEA_FILE_RE.match(p.name))
    ]
    return f"{(max(nums) + 1) if nums else 1:03d}"


def scaffold_idea(
    name: str,
    channel: str,
    *,
    title: str | None = None,
    ideas_dir: Path | str | None = None,
) -> Path:
    """Create a pre-registered pluggable idea template under `experiments/ideas/`."""
    if channel not in CHANNELS:
        raise ValueError(f"channel must be one of {CHANNELS}, got {channel!r}")
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"invalid idea name {name!r}")
    root = Path(ideas_dir or IDEAS_DIR)
    root.mkdir(parents=True, exist_ok=True)
    idea_id = next_idea_id(root)
    out = root / f"{idea_id}_{slug}.py"
    human_title = title or slug.replace("_", " ").title()
    template = f'''"""Idea {idea_id}: {human_title} (channel: {channel}).

Pre-registration checklist (fill BEFORE running `make idea-run ID={idea_id}`):
  - Hypothesis: why should this beat QQQ over 3-7 years on a risk-adjusted & wealth basis?
  - Universe: declare ALL investable & signal tickers below (set `hindsight=True` if names were
    chosen with 2026 knowledge!).
  - Invalidation: what result proves this idea does NOT work?
"""

from __future__ import annotations

from collections.abc import Mapping

from lab.engine import IdeaSpec, LabPanel

IDEA = IdeaSpec(
    id="{idea_id}",
    slug="{slug}",
    title="{human_title}",
    channel="{channel}",
    hypothesis="TODO: state economic mechanism for beating QQQ over 3-7 years.",
    tickers=("QQQ",),
    signal_tickers=("SPY",),
    hindsight=False,
    rebalance_mode="dynamic",
    band_pp=0.0,
    cost_bps=15.0,
    invalidation="Fails if 60m 20:80 E1 <= 0 or E2 <= 0 vs QQQ, or fails under abandonment/THB.",
)


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Return target weights at completed month-end `t` using ONLY `panel.upto(t)` data.

    Unallocated weight (1.0 - sum(weights)) stays in CASH earning FRED DFF.
    Never read bars after `panel.sig_dates[t]`: the lab harness runs an automatic future-shock
    anti-look-ahead test before accepting any result.
    """
    _ = panel, t
    return {{"QQQ": 1.0}}
'''
    out.write_text(template)
    return out


def load_ledger(path: Path | str | None = None) -> pd.DataFrame:
    """Load the central Beat-QQQ experiment ledger (empty DataFrame if missing)."""
    p = Path(path or LEDGER_PATH)
    if not p.exists():
        return pd.DataFrame(columns=list(LEDGER_COLS))
    df = pd.read_csv(p, dtype={"id": str})
    for col in LEDGER_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[list(LEDGER_COLS)]


def result_to_ledger_row(
    res: EvaluationResult, *, date_utc: str | None = None
) -> dict[str, object]:
    """Convert an `EvaluationResult` into one canonical `experiments/ledger.csv` row."""
    ts = date_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    df = res.summary
    prim = res.primary_row

    def _pick(h: int, col: str) -> object:
        sub = df[(df["horizon"] == h) & (df["ratio"] == "20:80")]
        if sub.empty:
            return ""
        v = sub.iloc[0][col]
        return round(float(v), 4) if pd.notna(v) else ""

    thb_e1 = ""
    if res.thb_row is not None and pd.notna(res.thb_row.get("E1")):
        thb_e1 = round(float(res.thb_row["E1"]), 4)

    return {
        "id": res.spec.id,
        "date_utc": ts,
        "slug": res.spec.slug,
        "channel": res.spec.channel,
        "verdict": res.verdict,
        "hindsight": str(res.spec.hindsight).lower(),
        "trials_added": int(res.spec.trials_count),
        "span": f"{res.span_start[:7]}..{res.span_end[:7]}",
        "starts_60m": int(prim["starts"]),
        "n_eff_60m": round(float(prim["n_eff"]), 1) if pd.notna(prim["n_eff"]) else "",
        "E1_36m": _pick(36, "E1"),
        "E2_36m": _pick(36, "E2"),
        "E1_60m": round(float(prim["E1"]), 4),
        "E2_60m": round(float(prim["E2"]), 4),
        "E1_84m": _pick(84, "E1"),
        "E2_84m": _pick(84, "E2"),
        "twr_dd_max_60m": round(float(prim["twr_dd_max"]), 4),
        "abandon_60m": round(float(prim["abandon_rate"]), 4),
        "ab_bqqq_60m": round(float(prim["ab_beat_qqq"]), 4),
        "E1_60m_thb": thb_e1,
        "turnover_py": round(float(prim["turnover_py"]), 4),
        "notes": res.reason,
    }


def upsert_ledger(row: Mapping[str, object], path: Path | str | None = None) -> pd.DataFrame:
    """Insert or replace one row by `id` in `experiments/ledger.csv`."""
    p = Path(path or LEDGER_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = load_ledger(p)
    row_id = str(row["id"])
    df = df[df["id"].astype(str) != row_id]
    add = pd.DataFrame([dict(row)], columns=list(LEDGER_COLS))
    out = pd.concat([df, add], ignore_index=True) if not df.empty else add
    out.to_csv(p, index=False)
    return out


def format_leaderboard_md(df: pd.DataFrame) -> str:
    """Render the Beat-QQQ Research Lab Leaderboard & Graveyard as Markdown."""
    total_m = (
        int(pd.to_numeric(df["trials_added"], errors="coerce").fillna(0).sum())
        if not df.empty
        else 0
    )
    verdict_counts = df["verdict"].value_counts().to_dict() if not df.empty else {}
    vc_txt = ", ".join(f"{k}={v}" for k, v in sorted(verdict_counts.items())) or "empty"
    lines = [
        "# Beat-QQQ Research Lab — Experiment Leaderboard & Graveyard",
        "",
        "> **เพื่อการศึกษาเชิงทฤษฎีเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน** — "
        "สมุดบันทึกการทดลองรวมทุกช่องทางเพื่อคุมอคติ Multiple Testing (`M`).",
        "",
        f"- **Cumulative recorded trials (`M`):** `{total_m}` across `{len(df)}` ledger entries (`{vc_txt}`)",
        "- **Sealed `1932–1984` Ken French confirmation set:** `UNTOUCHED (confirm_data_touched = False)`",
        "- **Canonical Yardstick:** `QQQ` benchmark | `20:80` lump+DCA (`100:0` secondary) | `36/60/84m` + Flex Yr 7 | `15 bp/side` + `FRED DFF` | Auto Zero-Look-Ahead + `THB (DEXTHUS)` + `Abandonment`",
        "",
    ]
    if df.empty:
        lines.append("*(No experiments recorded yet — run `make idea-new NAME=... CHANNEL=...`.)*")
        return "\n".join(lines)

    order = {
        "PASS": 0,
        "CANDIDATE": 1,
        "WATCH": 2,
        "HYPOTHESIS": 3,
        "REF": 4,
        "NO_EVIDENCE": 5,
        "FAIL": 6,
    }
    show = df.copy()
    show["_ord"] = show["verdict"].map(lambda v: order.get(str(v), 9))
    show["_e1"] = pd.to_numeric(show["E1_60m"], errors="coerce").fillna(-9.0)
    show = show.sort_values(["_ord", "_e1"], ascending=[True, False]).set_index("id")
    cols = [
        "slug",
        "channel",
        "verdict",
        "hindsight",
        "trials_added",
        "span",
        "n_eff_60m",
        "E1_36m",
        "E1_60m",
        "E2_60m",
        "E1_84m",
        "twr_dd_max_60m",
        "abandon_60m",
        "E1_60m_thb",
    ]
    lines += [frame_md(show[cols], digits=3), ""]
    return "\n".join(lines)


FRED_PREFIX = "FRED:"
FRED_LAB_DEFAULT_LAGS: dict[str, int] = {
    "DFF": 2,
    "BAA10Y": 2,
    "BAMLH0A0HYM2": 2,
    "T10Y2Y": 2,
    "T10YIE": 1,
    "T5YIE": 1,
    "STLFSI4": 5,
    "INDPRO": 40,
    "TCU": 40,
    "M2SL": 42,
    "NEWORDER": 45,
    "ISRATIO": 55,
}
FRED_LAB_FALLBACK_LAG = 55


def lag_fred_series(s: pd.Series, lag_bdays: int) -> pd.Series:
    """Shift a FRED series forward by `lag_bdays` US federal business days so each print is
    visible only on/after its conservative publication date (never before)."""
    s = s.dropna().sort_index()
    if s.empty or lag_bdays <= 0:
        return s
    from pandas.tseries.holiday import USFederalHolidayCalendar

    days = s.index.values.astype("datetime64[D]")
    hol = USFederalHolidayCalendar().holidays(
        start=s.index.min(),
        end=s.index.max() + pd.Timedelta(days=lag_bdays * 2 + 21),
    )
    avail = np.busday_offset(
        days, lag_bdays, roll="forward", holidays=hol.values.astype("datetime64[D]")
    )
    out = pd.Series(s.to_numpy(dtype=float), index=pd.DatetimeIndex(avail), name=s.name)
    return out[~out.index.duplicated(keep="last")].sort_index()


def _parse_fred_signal(token: str) -> tuple[str, int]:
    """Parse `FRED:<SERIES_ID>` or `FRED:<SERIES_ID>:<LAG_BDAYS>` into (series_id, lag_bdays)."""
    from etf_universe import FRED_RELEASE_LAG

    body = token[len(FRED_PREFIX) :]
    parts = body.split(":")
    sid = parts[0].strip().upper()
    if len(parts) > 1 and parts[1].strip():
        return sid, int(parts[1].strip())
    lag = FRED_LAB_DEFAULT_LAGS.get(sid, FRED_RELEASE_LAG.get(sid, FRED_LAB_FALLBACK_LAG))
    return sid, int(lag)


def _proxy_source_level(
    source: str, closes: Mapping[str, pd.Series], kf_ind49: pd.DataFrame | None
) -> pd.Series:
    """Daily level of a `ProxyLeg.source`: `KF49:<Ind>[+<Ind>...]` or `YF:<TICKER>`."""
    if source.startswith("YF:"):
        tk = source[3:]
        if tk not in closes or closes[tk].dropna().empty:
            raise ValueError(f"proxy source {source!r}: no yfinance history")
        return closes[tk].dropna().astype(float)
    if source.startswith("KF49:"):
        if kf_ind49 is None:
            raise ValueError("KF49 proxy requested but no Ken French data loaded")
        inds = [x.strip() for x in source[5:].split("+") if x.strip()]
        missing = [i for i in inds if i not in kf_ind49.columns]
        if missing:
            raise ValueError(f"proxy source {source!r}: unknown KF49 industries {missing}")
        r = kf_ind49[inds].astype(float)
        r = r.where(r > -0.99)  # KF missing codes (-99.99) never enter a return
        mix = r.mean(axis=1, skipna=False).dropna()
        return (1.0 + mix).cumprod().rename(source)
    raise ValueError(f"unknown proxy source {source!r} (use KF49:<Ind> or YF:<TICKER>)")


def _fetch_closes_for_idea(
    spec: IdeaSpec,
    as_of: str | None,
    period: str = "max",
    *,
    extend_proxy: bool = False,
    mem_extra_drag: float | None = None,
) -> tuple[dict[str, pd.Series], pd.Series | None, pd.Series | None]:
    """Completed closes for an idea's tickers (+ SPY / QQQ), FRED DFF and DEXTHUS.

    `extend_proxy` chains each `spec.proxy_legs` history before its ticker's inception and
    replaces QQQ with the ^NDX-based QQQ proxy of `beat_qqq_test` (yield 1%, fee 0.20%,
    spliced 1999-03-10). Ken French 1926-1984 rows are never read: proxies start 1985."""
    import collect
    import fred
    import growth_replay as gr
    from etf_universe import RUN_CONFIG

    need = {"SPY", "QQQ"}
    fred_signals: list[str] = []
    syn_names = {leg.name for leg in spec.synthetic_legs}
    for tk in (*spec.tickers, *spec.signal_tickers):
        if tk.startswith(FRED_PREFIX):
            if tk in spec.tickers:
                raise ValueError(
                    f"FRED series {tk!r} must be in signal_tickers, not tradeable tickers"
                )
            fred_signals.append(tk)
        elif tk != CASH and tk not in syn_names and tk != "MEM":
            need.add(tk)
    for leg in spec.synthetic_legs:
        if leg.underlying != "MEM" and leg.underlying not in syn_names:
            need.add(leg.underlying)
    if extend_proxy:
        if not spec.proxy_legs:
            raise ValueError(f"idea {spec.id} declares no proxy_legs for --extend-proxy")
        need.add("^NDX")
        for pl in spec.proxy_legs:
            if pl.source.startswith("YF:"):
                need.add(pl.source[3:])

    lev_cfg = RUN_CONFIG["leverage_test"]
    basket_cfg = lev_cfg["basket"]
    if "MEM" in (*spec.tickers, *spec.signal_tickers):
        need.update([*basket_cfg["members"], basket_cfg["fx"]])

    px = collect._download(sorted(need), period)
    done = collect.completed_closes(px, as_of)
    closes = {t: done[t] for t in need if t in done}

    try:
        cash_rate = fred.fetch_fred_series("DFF", as_of=as_of).dropna() / 100.0
    except Exception:
        cash_rate = None
    try:
        fx_rate = fred.fetch_fred_series("DEXTHUS", as_of=as_of).dropna()
    except Exception:
        fx_rate = None

    last_us_day = closes["SPY"].index[-1] if "SPY" in closes and not closes["SPY"].empty else None
    for token in fred_signals:
        sid, lag_bdays = _parse_fred_signal(token)
        raw = fred.fetch_fred_series(sid, as_of=as_of).dropna()
        shifted = lag_fred_series(raw, lag_bdays)
        if as_of is not None:
            shifted = ta.as_of(shifted, as_of)
        if last_us_day is not None and not shifted.empty:
            shifted = shifted.loc[shifted.index <= last_us_day]
            if not shifted.empty and shifted.index[-1] < last_us_day:
                # Latest published macro print remains the known value through the final US bar.
                shifted = pd.concat(
                    [shifted, pd.Series([float(shifted.iloc[-1])], index=[last_us_day], name=token)]
                )
        if not shifted.empty:
            closes[token] = shifted.rename(token)

    if "MEM" in (*spec.tickers, *spec.signal_tickers):
        fee_core = float(lev_cfg["pairs"]["BASKET"]["fee_core"])
        drag = spec.mem_extra_drag if mem_extra_drag is None else float(mem_extra_drag)
        mem = gr.build_memory_proxy(closes, basket_cfg, fee_core, extra_drag=drag)
        if not mem.empty:
            closes["MEM"] = mem

    if extend_proxy:
        import beat_qqq_data as bqd
        import kfrench

        kf_ind49 = None
        if any(pl.source.startswith("KF49:") for pl in spec.proxy_legs):
            kf_ind49 = kfrench.load(kfrench.latest_vintage()).ind49_d
            kf_ind49 = kf_ind49.loc[kf_ind49.index >= pd.Timestamp("1985-01-01")]
        for pl in spec.proxy_legs:
            level = _proxy_source_level(pl.source, closes, kf_ind49)
            fee = float(pl.fee_annual)
            if pl.ticker == "MEM" and mem_extra_drag is not None:
                fee += float(mem_extra_drag) - spec.mem_extra_drag
            closes[pl.ticker] = splice_proxy(
                closes.get(pl.ticker), level, fee_annual=fee, splice=pl.splice, name=pl.ticker
            )
        bq_cfg = RUN_CONFIG["beat_qqq_test"]
        closes["QQQ"] = bqd.qqq_proxy(
            closes["^NDX"],
            closes["QQQ"],
            y=float(bq_cfg["ndx_yield"]),
            er=float(bq_cfg["qqq_er"]),
            splice=str(bq_cfg["qqq_splice"]),
        ).rename("QQQ")

    for leg in spec.synthetic_legs:
        if leg.underlying in closes:
            closes[leg.name] = build_synthetic_leveraged(closes[leg.underlying], leg, cash_rate)

    return closes, cash_rate, fx_rate


def _find_idea_path(idea_id: str, ideas_dir: Path | str | None = None) -> Path:
    norm = idea_id.strip().zfill(3) if idea_id.strip().isdigit() else idea_id.strip()
    for p in discover_ideas(ideas_dir):
        if p.stem.startswith(f"{norm}_") or p.stem == norm:
            return p
    raise SystemExit(f"no idea matching {idea_id!r} in {ideas_dir or IDEAS_DIR}")


def run_idea_cli(
    idea_id: str,
    *,
    as_of: str | None = None,
    cost_bps: float | None = None,
    write_ledger: bool = True,
    period: str = "max",
    extend_proxy: bool = False,
    mem_extra_drag: float | None = None,
) -> EvaluationResult:
    """Load, fetch, verify zero-look-ahead, evaluate, save report, and update ledger.

    `extend_proxy` runs the idea on its pre-inception proxy history and scores only cohorts
    starting before `spec.oos_before` (the pre-registered out-of-sample test); its ledger row
    is `<id>X`. `mem_extra_drag` overrides the MEM drag as a sensitivity: never in the ledger."""
    import runmeta

    path = _find_idea_path(idea_id)
    spec, weights_fn = load_idea_module(path)
    if cost_bps is not None:
        spec = IdeaSpec(**{**spec.__dict__, "cost_bps": float(cost_bps)})
    if extend_proxy and not spec.oos_before:
        raise SystemExit(f"idea {spec.id} has no pre-registered oos_before for --extend-proxy")

    closes, cash_rate, fx_rate = _fetch_closes_for_idea(
        spec, as_of, period=period, extend_proxy=extend_proxy, mem_extra_drag=mem_extra_drag
    )
    panel = build_lab_panel(
        closes,
        benchmark="QQQ" if extend_proxy else "SPY",
        cash_rate=cash_rate,
        fx_rate=fx_rate,
    )
    window = (None, pd.Timestamp(spec.oos_before)) if extend_proxy else (None, None)
    res = evaluate_idea(
        spec, panel, weights_fn, bench="QQQ", verify_lookahead=True, start_window=window
    )

    suffix = ""
    if extend_proxy:
        suffix += "_ext"
    if mem_extra_drag is not None:
        suffix += f"_memdrag{round(float(mem_extra_drag) * 10_000):d}bp"
    IDEAS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = IDEAS_OUT_DIR / f"{spec.id}_{spec.slug}{suffix}"
    res.summary.to_csv(stem.with_suffix(".csv"), index=False)
    md = format_idea_report_md(res, as_of=as_of)
    if extend_proxy:
        md = _extend_block_md(spec, res) + md
    if mem_extra_drag is not None:
        md = (
            f"> **Sensitivity run:** MEM extra drag `{float(mem_extra_drag):.2%}`/yr instead of "
            f"the pre-registered `{spec.mem_extra_drag:.2%}` (not written to the ledger).\n\n" + md
        )
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(
        stem.with_suffix(".csv"),
        runmeta.run_meta(as_of=as_of, idea_id=spec.id, slug=spec.slug, verdict=res.verdict),
    )
    if write_ledger and mem_extra_drag is None:
        row = result_to_ledger_row(res)
        if extend_proxy:
            prim = res.primary_row
            row.update(
                id=f"{spec.id}X",
                slug=f"{spec.slug}_ext",
                trials_added=1,
                span=f"{str(prim['start_date'])[:7]}..{str(prim['last_start'])[:7]} starts",
                notes=(
                    f"[OOS proxy cohorts < {spec.oos_before}] 60m E1={float(prim['E1']):+.3f}, "
                    f"E2={float(prim['E2']):+.3f}, n_eff={float(prim['n_eff']):.1f} -> "
                    + (
                        "consistent (E1>0 & E2>0)"
                        if float(prim["E1"]) > 0 and float(prim["E2"]) > 0
                        else "NOT consistent"
                    )
                ),
            )
        upsert_ledger(row)
    print(md)
    return res


def _extend_block_md(spec: IdeaSpec, res: EvaluationResult) -> str:
    """Header block of an `--extend-proxy` report: proxies and the pre-registered OOS rule."""
    prim = res.primary_row
    e1, e2 = float(prim["E1"]), float(prim["E2"])
    ok = e1 > 0 and e2 > 0
    rows = pd.DataFrame(
        [
            {
                "ticker": pl.ticker,
                "proxy_source": pl.source,
                "fee_annual": pl.fee_annual,
                "splice": pl.splice or "real series' first close",
            }
            for pl in spec.proxy_legs
        ]
    ).set_index("ticker")
    return "\n".join(
        [
            f"# Out-of-sample proxy run: `{spec.id}X` (cohorts starting before `{spec.oos_before}`)",
            "",
            "> Pre-registered criterion (written in the idea file before this run): pooled 60m "
            "20:80 cohorts starting before the cut must show **E1 > 0 and E2 > 0**. Era rows "
            "in section 3 are descriptive only. Benchmark before 1999-03-10 = ^NDX price + 1% "
            "yield − 0.20% fee (the `beat_qqq_test` QQQ proxy). Ken French rows before 1985 are "
            "never read.",
            "",
            f"- **Pooled OOS 60m 20:80:** `{prim['starts']}` starts "
            f"(`{prim['start_date']}`..`{prim['last_start']}`), n_eff `{float(prim['n_eff']):.1f}`, "
            f"E1 `{e1:+.3f}`, E2 `{e2:+.3f}`, beat `{float(prim['beat_qqq']):.1%}`, "
            f"TWR max DD `{float(prim['twr_dd_max']):.1%}` → "
            f"**{'consistent with the hypothesis' if ok else 'NOT consistent with the hypothesis'}**",
            "",
            frame_md(rows, digits=4),
            "",
            "---",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Beat-QQQ Research Lab experiment runner & registry.")
    p.add_argument(
        "--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD point-in-time cutoff"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", help="scaffold a new pluggable idea under experiments/ideas/")
    p_new.add_argument("--name", required=True, help="short slug, e.g. vol-managed-qld")
    p_new.add_argument(
        "--channel", required=True, choices=CHANNELS, help="Beat-QQQ research channel"
    )
    p_new.add_argument("--title", default=None, help="optional human title")

    p_run = sub.add_parser(
        "run", help="run one idea (or --all) against the canonical QQQ yardstick"
    )
    p_run.add_argument("--id", default=None, help="idea ID (e.g. 000, 001) or stem")
    p_run.add_argument("--all", action="store_true", help="run every idea in experiments/ideas/")
    p_run.add_argument(
        "--as-of",
        dest="run_as_of",
        type=ta.iso_date,
        default=None,
        help="YYYY-MM-DD point-in-time cutoff",
    )
    p_run.add_argument("--cost-bps", type=float, default=None, help="override cost_bps per side")
    p_run.add_argument(
        "--no-ledger", action="store_true", help="do not update experiments/ledger.csv"
    )
    p_run.add_argument("--period", default="max", help="yfinance history period (default max)")
    p_run.add_argument(
        "--extend-proxy",
        action="store_true",
        help="run on pre-inception proxy history; score only cohorts before spec.oos_before",
    )
    p_run.add_argument(
        "--mem-drag",
        type=float,
        default=None,
        help="sensitivity: override MEM extra annual drag (never written to the ledger)",
    )

    sub.add_parser("board", help="print the Beat-QQQ Experiment Leaderboard & Graveyard")

    args = p.parse_args(argv)
    if args.cmd == "new":
        created = scaffold_idea(args.name, args.channel, title=args.title)
        print(f"Created idea template: {created}")
    elif args.cmd == "run":
        as_of = args.run_as_of or args.as_of
        if args.all:
            for path in discover_ideas():
                run_idea_cli(
                    path.stem[:3],
                    as_of=as_of,
                    cost_bps=args.cost_bps,
                    write_ledger=not args.no_ledger,
                    period=args.period,
                    extend_proxy=args.extend_proxy,
                    mem_extra_drag=args.mem_drag,
                )
        elif args.id:
            run_idea_cli(
                args.id,
                as_of=as_of,
                cost_bps=args.cost_bps,
                write_ledger=not args.no_ledger,
                period=args.period,
                extend_proxy=args.extend_proxy,
                mem_extra_drag=args.mem_drag,
            )
        else:
            p.error("pass --id <ID> or --all to `run`")
    elif args.cmd == "board":
        print(format_leaderboard_md(load_ledger()))


if __name__ == "__main__":
    main()
