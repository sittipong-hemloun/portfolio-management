"""Federal Reserve Economic Data (FRED) fetcher and snapshot engine.

Fetches official, high-precision macroeconomic time series from the St. Louis Fed.
Numbers and mechanical arithmetic only — no regime calls, no scoring, no recommendations.

Default mode is keyless via the public FRED CSV endpoint, using TLS browser
impersonation (via `curl_cffi` or fallback system `curl`) to bypass bot protection.
If `FRED_API_KEY` is provided in environment or passed explicitly, uses the official
St. Louis Fed REST API.

Cached under `data/.cache/fred/<series_id>.parquet`.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))
sys.path.insert(0, str(_ROOT / "src"))

import analytics as ta  # noqa: E402
from etf_universe import FRED_RELEASE_LAG, FRED_SERIES, RUN_CONFIG  # noqa: E402

DEFAULT_CACHE_DIR = _ROOT / "data" / ".cache" / "fred"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"


def parse_fred_csv(content: str | io.StringIO, series_id: str) -> pd.Series:
    """Parse raw FRED CSV text into a clean numeric Series with DatetimeIndex."""
    if isinstance(content, str):
        if not content.strip():
            return pd.Series(dtype=float, name=series_id)
        content = io.StringIO(content)

    try:
        df = pd.read_csv(
            content,
            na_values=[".", "ND", "null", "nan", "NaN", ""],
            dtype={"observation_date": str},
        )
    except (pd.errors.EmptyDataError, ValueError):
        return pd.Series(dtype=float, name=series_id)

    if df.empty or "observation_date" not in df.columns:
        return pd.Series(dtype=float, name=series_id)

    # The value column usually matches the series_id (or second column)
    val_col = series_id if series_id in df.columns else df.columns[1]
    df["observation_date"] = pd.to_datetime(df["observation_date"], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["observation_date", val_col]).sort_values("observation_date")
    s = df.set_index("observation_date")[val_col]
    s.name = series_id
    return s


def release_gate(s: pd.Series, as_of: str | pd.Timestamp, lag_bdays: int) -> pd.Series:
    """Keep only observations FRED had published by `as_of`.

    A FRED date is the period an observation is FOR (M2SL 2026-08-01 is August),
    not when it became known. An observation counts once `date + lag_bdays` US
    business days (federal holidays excluded) is on or before `as_of`. Calendar
    arithmetic only; values are whatever revision was downloaded.
    """
    cutoff = np.datetime64(pd.Timestamp(as_of).date(), "D")
    days = s.index.values.astype("datetime64[D]")
    if s.empty or lag_bdays <= 0:
        return s[days <= cutoff]
    hol = USFederalHolidayCalendar().holidays(
        start=s.index.min(), end=pd.Timestamp(as_of) + pd.Timedelta(days=lag_bdays * 2 + 14)
    )
    avail = np.busday_offset(
        days, lag_bdays, roll="forward", holidays=hol.values.astype("datetime64[D]")
    )
    return s[avail <= cutoff]


def _download_via_curl_cffi(url: str, timeout: int = 15) -> str:
    """Fetch URL using curl_cffi with chrome impersonation."""
    from curl_cffi import requests

    resp = requests.get(url, impersonate="chrome", timeout=timeout)
    if resp.status_code != 200:
        msg = f"FRED HTTP {resp.status_code}: {resp.text[:200]}"
        raise RuntimeError(msg)
    return resp.text


def _download_via_curl_subprocess(url: str, timeout: int = 15) -> str:
    """Fallback fetch via system curl command."""
    cmd = [
        "curl",
        "-s",
        "-S",
        "--max-time",
        str(timeout),
        "-H",
        "User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout


def _download_via_api(series_id: str, api_key: str, timeout: int = 15) -> str:
    """Fetch from official FRED REST API and convert to CSV format."""
    import requests

    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
    }
    resp = requests.get(FRED_API_URL, params=params, timeout=timeout)
    if resp.status_code != 200:
        msg = f"FRED API HTTP {resp.status_code}: {resp.text[:200]}"
        raise RuntimeError(msg)

    data = resp.json().get("observations", [])
    df = pd.DataFrame(data)
    if df.empty or "date" not in df.columns or "value" not in df.columns:
        return f"observation_date,{series_id}\n"
    df = df.rename(columns={"date": "observation_date", "value": series_id})
    return df[["observation_date", series_id]].to_csv(index=False)


def fetch_raw_fred_csv(series_id: str, api_key: str | None = None) -> str:
    """Download raw FRED data for a series.

    Prefers official API if `api_key` or `FRED_API_KEY` is present.
    Otherwise uses keyless web endpoint with curl_cffi / curl fallback.
    """
    key = api_key or os.environ.get("FRED_API_KEY")
    if key:
        return _download_via_api(series_id, key)

    url = FRED_CSV_URL.format(series_id=series_id)
    try:
        return _download_via_curl_cffi(url)
    except Exception:
        return _download_via_curl_subprocess(url)


def fetch_fred_series(
    series_id: str,
    as_of: str | None = None,
    *,
    use_cache: bool = True,
    refresh: bool = False,
    cache_dir: Path | str | None = None,
    api_key: str | None = None,
) -> pd.Series:
    """Fetch a single FRED series as a pandas Series with DatetimeIndex.

    Handles disk caching under `cache_dir` and point-in-time filtering via `as_of`.
    """
    cdir = Path(cache_dir or DEFAULT_CACHE_DIR)
    cdir.mkdir(parents=True, exist_ok=True)
    cache_file = cdir / f"{series_id}.parquet"
    ttl_seconds = float(RUN_CONFIG.get("cache_ttl_hours", 12)) * 3600

    s: pd.Series | None = None

    if use_cache and not refresh and cache_file.exists():
        try:
            mtime = cache_file.stat().st_mtime
            if (time.time() - mtime) < ttl_seconds:
                df = pd.read_parquet(cache_file)
                if not df.empty and "date" in df.columns and series_id in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                    s = df.set_index("date")[series_id].sort_index()
        except Exception:
            s = None

    if s is None:
        try:
            raw_csv = fetch_raw_fred_csv(series_id, api_key=api_key)
            s = parse_fred_csv(raw_csv, series_id)
            if not s.empty and use_cache:
                cache_df = s.reset_index()
                cache_df.columns = ["date", series_id]
                cache_df.to_parquet(cache_file, index=False)
        except Exception as e:
            # If fetch fails but stale cache exists, fallback to stale cache
            if cache_file.exists():
                try:
                    df = pd.read_parquet(cache_file)
                    df["date"] = pd.to_datetime(df["date"])
                    s = df.set_index("date")[series_id].sort_index()
                except Exception:
                    pass
            if s is None:
                print(f"warning: failed to fetch FRED series {series_id}: {e}", file=sys.stderr)
                s = pd.Series(dtype=float, name=series_id)

    # Point-in-time: the as_of gate, then drop what FRED had not yet published
    s = ta.as_of(s, as_of)
    if as_of is not None:
        s = release_gate(s, as_of, FRED_RELEASE_LAG.get(series_id, 0))
    return s


def _time_lookback_change(s: pd.Series, days: int, max_gap_days: int | None = None) -> float:
    """Difference between the last observation and the observation ~`days` ago.

    Works across daily, weekly, or monthly frequencies. If the prior observation
    is older than `max_gap_days` (e.g. calculating 1-week change on a monthly series),
    returns NaN rather than conflating monthly change with weekly change.
    """
    if len(s) < 2:
        return float("nan")
    last_dt = s.index[-1]
    cutoff = last_dt - pd.Timedelta(days=days)
    prior = s.loc[s.index <= cutoff]
    if prior.empty:
        return float("nan")
    if max_gap_days is not None and (last_dt - prior.index[-1]).days > max_gap_days:
        return float("nan")
    return float(s.iloc[-1] - prior.iloc[-1])


def _time_lookback_pct(s: pd.Series, days: int = 25, max_gap_days: int | None = 45) -> float:
    """1-month percentage change if prior observation is strictly positive."""
    if len(s) < 2:
        return float("nan")
    last_dt = s.index[-1]
    cutoff = last_dt - pd.Timedelta(days=days)
    prior = s.loc[s.index <= cutoff]
    if prior.empty or prior.iloc[-1] <= 0:
        return float("nan")
    if max_gap_days is not None and (last_dt - prior.index[-1]).days > max_gap_days:
        return float("nan")
    return float(s.iloc[-1] / prior.iloc[-1] - 1.0)


def fred_snapshot(
    series_map: dict[str, str] | None = None,
    as_of: str | None = None,
    *,
    use_cache: bool = True,
    refresh: bool = False,
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Produce a macro snapshot DataFrame for FRED series.

    Returns a DataFrame matching the schema of macro.snapshot:
      columns: desc, last, chg_1w, chg_1m, chg_3m, pct_1m, as_of
      index: series_id (e.g. DFF, T10YIE, BAMLH0A0HYM2)
    """
    targets = series_map if series_map is not None else FRED_SERIES
    rows = []

    for sid, desc in targets.items():
        s = fetch_fred_series(
            sid,
            as_of=as_of,
            use_cache=use_cache,
            refresh=refresh,
            cache_dir=cache_dir,
        ).dropna()

        if s.empty:
            rows.append(
                {
                    "proxy": sid,
                    "desc": desc,
                    "last": np.nan,
                    "chg_1w": np.nan,
                    "chg_1m": np.nan,
                    "chg_3m": np.nan,
                    "pct_1m": np.nan,
                    "as_of": "no data",
                }
            )
            continue

        last_val = round(float(s.iloc[-1]), 4)
        chg_1w = _time_lookback_change(s, 6, max_gap_days=14)
        chg_1m = _time_lookback_change(s, 25, max_gap_days=45)
        chg_3m = _time_lookback_change(s, 80, max_gap_days=120)
        pct_1m = _time_lookback_pct(s, 25, max_gap_days=45)

        rows.append(
            {
                "proxy": sid,
                "desc": desc,
                "last": last_val,
                "chg_1w": round(chg_1w, 4) if not np.isnan(chg_1w) else np.nan,
                "chg_1m": round(chg_1m, 4) if not np.isnan(chg_1m) else np.nan,
                "chg_3m": round(chg_3m, 4) if not np.isnan(chg_3m) else np.nan,
                "pct_1m": round(pct_1m, 4) if not np.isnan(pct_1m) else np.nan,
                "as_of": str(s.index[-1].date()),
            }
        )

    return pd.DataFrame(rows).set_index("proxy")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Fetch FRED macroeconomic indicators.")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD cutoff")
    p.add_argument("--refresh", action="store_true", help="bypass cache")
    p.add_argument("--series", nargs="*", default=None, help="specific series IDs to fetch")
    a = p.parse_args()

    s_map = {s: s for s in a.series} if a.series else None
    snap = fred_snapshot(series_map=s_map, as_of=a.as_of, refresh=a.refresh)
    print(snap.to_string())
