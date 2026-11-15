"""Evidence prior: where each fund stands on the facts that ranked forward returns. A rank.

`make signal-test` measures which pack facts ordered this watchlist's forward
returns in the past. `prior_signals` in config/run.yaml names the ones the owner
leans on, each with a sign (1 = higher is better, -1 = lower is better). For one
evidence pack this module ranks the ranking universe on each of them, averages the
percentiles, and ranks that average:

  <signal>_pctile  the fund's percentile on that signal (1 = best by its sign)
  prior_score      mean of those percentiles (only when every signal is present)
  prior_pctile     percentile of prior_score among the ranked funds (1 = best)
  prior_tercile    top / middle / bottom third
  prior_via        a leveraged long fund shows its underlying's rank, named here
  prior_note       why a fund has no rank

It is the one place this toolkit ranks funds, and it ranks them on price history
only. It knows nothing about business demand, valuation or news, so it is a prior
to argue with, not a pick list: the brief still leads with fundamentals, and has to
say so when a pick sits in the bottom third here. The same `composite` is scored
by `signal_test` (row `prior`), so the evidence for it is one command away.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from digest import frame_md

DEFAULT_MIN_FUNDS = 20


def configured_signals(cfg: Mapping) -> dict[str, int]:
    """`prior_signals` of run.yaml as {fact column: +1 | -1}. ValueError if absent or bad."""
    raw = cfg.get("prior_signals") or {}
    if not raw:
        raise ValueError("run.yaml: prior_signals is missing or empty")
    out = {}
    for name, sign in raw.items():
        if isinstance(sign, bool) or sign not in (1, -1):
            raise ValueError(f"run.yaml: prior_signals.{name} must be 1 or -1, got {sign!r}")
        out[str(name)] = int(sign)
    return out


def composite(frames: Mapping[str, pd.DataFrame], signs: Mapping[str, int]) -> pd.DataFrame:
    """Mean signed percentile across the signals, per day (rows) and fund (columns).

    Each signal is ranked across the funds that have it on that day; a fund missing
    any signal gets no value.
    """
    total = None
    for name, sign in signs.items():
        pct = frames[name].rank(axis=1, pct=True, ascending=sign > 0)
        total = pct if total is None else total + pct
    if total is None:
        raise ValueError("no signals given")
    return total / len(signs)


def _tercile(pctile: float) -> str | None:
    if pd.isna(pctile):
        return None
    return "top" if pctile > 2 / 3 else "bottom" if pctile <= 1 / 3 else "middle"


def prior_table(
    facts: pd.DataFrame,
    signs: Mapping[str, int],
    universe: Sequence[str] | None = None,
    min_funds: int = DEFAULT_MIN_FUNDS,
) -> pd.DataFrame:
    """One row per fund of `facts` (indexed by ticker) with its prior columns.

    Only `universe` funds are ranked (default: all of them). Empty when the pack
    lacks a signal column or fewer than `min_funds` funds can be ranked: a
    percentile among a handful of funds says nothing.
    """
    if any(name not in facts.columns for name in signs):
        return pd.DataFrame()
    values = facts[list(signs)].apply(pd.to_numeric, errors="coerce")
    inside = [t for t in values.index if universe is None or t in set(universe)]
    pool = values.loc[inside]
    # one-day frames (a single row, funds across) so the pack and signal_test share `composite`
    frames = {name: pd.DataFrame([pool[name].to_numpy()], columns=pool.index) for name in signs}
    score = composite(frames, signs).iloc[0].astype(float)
    ranked = score.dropna()
    if len(ranked) < min_funds:
        return pd.DataFrame()

    out = pd.DataFrame(index=facts.index)
    for name, sign in signs.items():
        out[f"{name}_pctile"] = pool[name].rank(pct=True, ascending=sign > 0)
    out["prior_score"] = score
    out["prior_pctile"] = ranked.rank(pct=True)
    out["n_ranked"] = len(ranked)
    out["prior_via"] = None
    out["prior_note"] = None
    for t in out.index:
        if t not in pool.index:
            out.loc[t, "prior_note"] = "not_in_ranking_universe"
        elif pd.isna(score.get(t)):
            gaps = [name for name in signs if pd.isna(pool.loc[t, name])]
            out.loc[t, "prior_note"] = "no_signal: " + ", ".join(gaps)
    if {"letf_leverage", "letf_underlying"} <= set(facts.columns):
        lev = pd.to_numeric(facts["letf_leverage"], errors="coerce")
        for t in out.index[lev > 0]:
            under = facts.loc[t, "letf_underlying"]
            if t not in pool.index and under in ranked.index:
                cols = [c for c in out.columns if c.endswith("_pctile")] + ["prior_score"]
                out.loc[t, cols] = out.loc[under, cols]
                out.loc[t, "prior_via"] = under
    out["prior_tercile"] = out["prior_pctile"].map(_tercile)
    return out


def prior_md(table: pd.DataFrame, signs: Mapping[str, int]) -> str:
    named = ", ".join(
        f"`{n}` ({'higher' if s > 0 else 'lower'} is better)" for n, s in signs.items()
    )
    cols = ["prior_pctile", "prior_tercile", *[f"{n}_pctile" for n in signs]]
    cols += ["prior_via", "prior_note"]
    shown = table.sort_values("prior_pctile", ascending=False, na_position="last")[cols]
    n_ranked = int(table["n_ranked"].iloc[0]) if len(table) else 0
    return "\n".join(
        [
            "# Evidence prior",
            "",
            f"Signals (config/run.yaml `prior_signals`): {named}. {n_ranked} funds ranked "
            "(watchlist minus leveraged rows and hedges).",
            "",
            "- `prior_pctile` — percentile of the fund's mean signal percentile (1 = best)",
            "- `prior_tercile` — top / middle / bottom third of the ranked funds",
            "- `<signal>_pctile` — percentile on that signal alone",
            "- `prior_via` — a leveraged long fund shows its underlying's rank",
            "- `prior_note` — why a fund has no rank",
            "",
            frame_md(shown, digits=2),
            "",
            "A rank on price history only, not a recommendation. It has ordered this "
            "watchlist's forward returns slightly better than chance (`make signal-test`, row "
            "`prior`), with long stretches where it did not. It sees no business demand, "
            "valuation or news: lead with fundamentals, and say so plainly when a pick sits "
            "in the bottom third here.",
            "",
        ]
    )
