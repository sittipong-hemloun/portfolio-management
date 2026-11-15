"""Loader for the editable watchlist + run parameters.

The data lives in plain YAML you own and edit without touching Python:
  config/watchlist.yaml   — the ETF list + your editorial tags
  config/run.yaml         — periods, windows, benchmarks, macro proxies, cache TTL

This module just reads those files and exposes them under stable names so the
rest of the code (and older imports) keep working:
  ETF_UNIVERSE, universe_tickers(), universe_frame(), BENCHMARKS, MACRO_PROXIES,
  RUN_CONFIG, load_run_config(), LETF_WINDOWS
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import yaml

_CFG_DIR = Path(__file__).resolve().parent


def load_dotenv(path: Path | str | None = None) -> list[str]:
    """Put KEY=VALUE lines of `.env` (repo root) into the environment; return the names set.

    A variable that is already set wins, so the shell can override the file. Blank
    values and malformed lines are skipped. Values are never returned or printed:
    `.env` holds the free API keys (see `.env.example`) and is git-ignored.
    """
    path = Path(path) if path is not None else _CFG_DIR.parent / ".env"
    if not path.exists():
        return []
    added = []
    for raw in path.read_text().splitlines():
        line = raw.strip().removeprefix("export ").strip()
        name, sep, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not name.isidentifier() or line.startswith("#"):
            continue
        if value[:1] in "'\"" and value[-1:] == value[:1] and len(value) > 1:
            value = value[1:-1]
        else:
            value = value.split(" #")[0].strip()
        if value and name not in os.environ:
            os.environ[name] = value
            added.append(name)
    return added


load_dotenv()
_WATCHLIST_YAML = _CFG_DIR / "watchlist.yaml"
_RUN_YAML = _CFG_DIR / "run.yaml"


@lru_cache(maxsize=1)
def load_watchlist() -> list[dict]:
    data = yaml.safe_load(_WATCHLIST_YAML.read_text())
    rows = data["watchlist"] if isinstance(data, dict) else data
    out, seen = [], set()
    for r in rows:
        t = str(r["ticker"]).strip().upper()
        if not t or t in seen:
            continue
        seen.add(t)
        lev = r.get("leverage")
        under = r.get("underlying")
        out.append(
            {
                "ticker": t,
                "name": r.get("name", ""),
                "sub_sector": r.get("sub_sector", ""),
                "group": r.get("group", ""),
                "benchmark": str(r.get("benchmark", "SPY")).strip().upper(),
                # daily-reset leveraged / inverse funds only: multiple and what it tracks
                "leverage": float(lev) if lev is not None else None,
                "underlying": str(under).strip().upper() if under else None,
            }
        )
    return out


@lru_cache(maxsize=1)
def load_run_config() -> dict:
    cfg = yaml.safe_load(_RUN_YAML.read_text()) or {}
    cfg.setdefault("price_period", "3y")
    cfg.setdefault("cache_ttl_hours", 12)
    cfg.setdefault("risk_free_annual", 0.0)
    cfg.setdefault("return_windows", {"1w": 5, "1m": 21, "3m": 63, "6m": 126, "12m": 252})
    cfg.setdefault("rs_windows", {"1m": 21, "3m": 63, "6m": 126, "12m": 252})
    cfg.setdefault("rrg", {"window": 63, "momentum_window": 10})
    cfg.setdefault("benchmarks", ["SPY", "QQQ", "IWM", "RSP"])
    cfg.setdefault("macro_proxies", {})
    cfg.setdefault("macro_factors", {"tnx": "^TNX", "dxy": "DX-Y.NYB", "wti": "CL=F"})
    cfg.setdefault("cmf_windows", [10, 20, 60])
    cfg.setdefault("fred_series", {})
    cfg.setdefault("letf_windows", {"3m": 63, "12m": 252})
    cfg.setdefault("ranking_exclude_groups", ["hedge"])
    cfg.setdefault(
        "prior_signals", {"ret_12_1_over_vol": 1, "close_over_sma200": 1, "dist_from_252d_high": 1}
    )
    return cfg


# ---- stable module-level names (evaluated once at import) --------------------
ETF_UNIVERSE: list[dict] = load_watchlist()
RUN_CONFIG: dict = load_run_config()
BENCHMARKS: list[str] = list(RUN_CONFIG["benchmarks"])
MACRO_PROXIES: dict[str, str] = dict(RUN_CONFIG["macro_proxies"])
MACRO_FACTORS: dict[str, str] = dict(RUN_CONFIG.get("macro_factors", {}))
MACRO_FACTOR_DIFF: tuple[str, ...] = tuple(RUN_CONFIG.get("macro_factor_diff", []))
FRED_SERIES: dict[str, str] = dict(RUN_CONFIG.get("fred_series", {}))
FRED_RELEASE_LAG: dict[str, int] = dict(RUN_CONFIG.get("fred_release_lag_bdays", {}))
CMF_WINDOWS: tuple[int, ...] = tuple(RUN_CONFIG.get("cmf_windows", [10, 20, 60]))
LETF_WINDOWS: dict[str, int] = dict(RUN_CONFIG["letf_windows"])
RANKING_EXCLUDE_GROUPS: tuple[str, ...] = tuple(RUN_CONFIG["ranking_exclude_groups"])


def universe_tickers() -> list[str]:
    return [r["ticker"] for r in ETF_UNIVERSE]


def ranking_universe(
    rows: list[dict] | None = None, exclude_groups: Iterable[str] | None = None
) -> list[str]:
    """Funds that compete for a pick: the watchlist minus leveraged / inverse rows
    (they repeat their underlying's bet) and the `ranking_exclude_groups` of run.yaml.

    Used wherever funds are compared with each other (outcomes' universe rank,
    signal_test, prior). It filters nothing out of the evidence pack.
    """
    rows = ETF_UNIVERSE if rows is None else rows
    skip = set(RANKING_EXCLUDE_GROUPS if exclude_groups is None else exclude_groups)
    return [r["ticker"] for r in rows if r.get("leverage") is None and r.get("group") not in skip]


def universe_frame():
    import pandas as pd

    return pd.DataFrame(ETF_UNIVERSE).drop_duplicates("ticker").set_index("ticker")
