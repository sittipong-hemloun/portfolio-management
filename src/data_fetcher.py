"""yfinance data fetcher for portfolio management.

Thin wrapper around yfinance that:
  - downloads OHLCV price history for one or many tickers
  - normalizes the result into a tidy pandas DataFrame
  - caches to disk (parquet or csv) and reloads from cache
  - pulls dividends, splits, and basic ticker metadata

Usage:
    from data_fetcher import DataFetcher

    fetcher = DataFetcher(cache_dir="data")
    prices = fetcher.get_prices(["AAPL", "MSFT"], start="2020-01-01")
    close = fetcher.get_close(["AAPL", "MSFT"], start="2020-01-01")
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

try:
    import yfinance as yf
except ImportError as exc:  # pragma: no cover
    raise ImportError("yfinance is not installed. Run: pip install -r requirements.txt") from exc


__all__ = ["DataFetcher", "FetchConfig"]


def _as_list(tickers: str | Iterable[str]) -> list[str]:
    if isinstance(tickers, str):
        return [t.strip().upper() for t in tickers.replace(",", " ").split() if t.strip()]
    return [str(t).strip().upper() for t in tickers if str(t).strip()]


def _cache_key(tickers: Sequence[str], start: str | None, end: str | None, interval: str) -> str:
    joined = "-".join(sorted(tickers))
    return f"{joined}__{start or 'min'}__{end or 'max'}__{interval}"


@dataclass
class FetchConfig:
    """Tunables for a fetch run."""

    interval: str = "1d"  # 1d, 1wk, 1mo, 1h, ...
    auto_adjust: bool = True  # adjust OHLC for splits/dividends
    retries: int = 3
    retry_wait: float = 2.0  # seconds, linear backoff
    cache_format: str = "parquet"  # "parquet" or "csv"


@dataclass
class DataFetcher:
    """Fetch + cache market data via yfinance."""

    cache_dir: str | Path = "data"
    config: FetchConfig = field(default_factory=FetchConfig)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------- prices
    def get_prices(
        self,
        tickers: str | Iterable[str],
        start: str | None = None,
        end: str | None = None,
        *,
        interval: str | None = None,
        use_cache: bool = True,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Return a long/tidy OHLCV DataFrame.

        Columns: date, ticker, open, high, low, close, adj_close, volume.
        One row per (date, ticker).
        """
        tickers = _as_list(tickers)
        if not tickers:
            raise ValueError("No tickers given.")
        interval = interval or self.config.interval

        key = _cache_key(tickers, start, end, interval)
        path = self.cache_dir / f"{key}.{self.config.cache_format}"

        if use_cache and not refresh and path.exists():
            return self._read_cache(path)

        raw = self._download(tickers, start, end, interval)
        tidy = self._tidy(raw, tickers)

        if use_cache:
            self._write_cache(tidy, path)
        return tidy

    def get_close(
        self,
        tickers: str | Iterable[str],
        start: str | None = None,
        end: str | None = None,
        *,
        column: str = "adj_close",
        **kwargs,
    ) -> pd.DataFrame:
        """Wide DataFrame of one price column: index=date, columns=tickers."""
        tidy = self.get_prices(tickers, start, end, **kwargs)
        if column not in tidy.columns:
            column = "close"
        wide = tidy.pivot(index="date", columns="ticker", values=column).sort_index()
        wide.columns.name = None
        return wide

    def get_returns(
        self,
        tickers: str | Iterable[str],
        start: str | None = None,
        end: str | None = None,
        *,
        kind: str = "simple",  # "simple" or "log"
        **kwargs,
    ) -> pd.DataFrame:
        """Wide DataFrame of periodic returns from adj_close."""
        px = self.get_close(tickers, start, end, **kwargs)
        if kind == "log":
            import numpy as np

            return np.log(px / px.shift(1)).dropna(how="all")
        return px.pct_change().dropna(how="all")

    # ------------------------------------------------------------ corp actions
    def get_dividends(self, ticker: str) -> pd.DataFrame:
        s = yf.Ticker(ticker).dividends
        return s.rename("dividend").rename_axis("date").reset_index()

    def get_splits(self, ticker: str) -> pd.DataFrame:
        s = yf.Ticker(ticker).splits
        return s.rename("split_ratio").rename_axis("date").reset_index()

    def get_info(self, tickers: str | Iterable[str]) -> pd.DataFrame:
        rows = []
        for t in _as_list(tickers):
            try:
                info = yf.Ticker(t).info
            except Exception as e:  # noqa: BLE001 - yfinance raises many types
                rows.append({"ticker": t, "error": str(e)})
                continue
            rows.append(
                {
                    "ticker": t,
                    "name": info.get("shortName") or info.get("longName"),
                    "currency": info.get("currency"),
                    "exchange": info.get("fullExchangeName") or info.get("exchange"),
                    "sector": info.get("sector"),
                    "industry": info.get("industry"),
                    "market_cap": info.get("marketCap"),
                    "pe_trailing": info.get("trailingPE"),
                    "pe_forward": info.get("forwardPE"),
                    "dividend_yield": info.get("dividendYield"),
                    "beta": info.get("beta"),
                }
            )
        return pd.DataFrame(rows).set_index("ticker")

    # ---------------------------------------------------------------- caching
    def to_csv(self, df: pd.DataFrame, name: str) -> Path:
        path = self.cache_dir / (name if name.endswith(".csv") else f"{name}.csv")
        df.to_csv(path, index=isinstance(df.index, pd.DatetimeIndex))
        return path

    def _read_cache(self, path: Path) -> pd.DataFrame:
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, parse_dates=["date"])
        return df

    def _write_cache(self, df: pd.DataFrame, path: Path) -> None:
        try:
            if path.suffix == ".parquet":
                df.to_parquet(path, index=False)
            else:
                df.to_csv(path, index=False)
        except Exception:  # noqa: BLE001 - fall back to csv if parquet engine missing
            df.to_csv(path.with_suffix(".csv"), index=False)

    # -------------------------------------------------------------- internals
    def _download(
        self, tickers: list[str], start: str | None, end: str | None, interval: str
    ) -> pd.DataFrame:
        last_err: Exception | None = None
        for attempt in range(1, self.config.retries + 1):
            try:
                raw = yf.download(
                    tickers=tickers,
                    start=start,
                    end=end,
                    interval=interval,
                    auto_adjust=self.config.auto_adjust,
                    actions=False,
                    progress=False,
                    group_by="ticker",
                    threads=True,
                )
                if raw is not None and not raw.empty:
                    return raw
                last_err = RuntimeError("yfinance returned an empty frame")
            except Exception as e:  # noqa: BLE001
                last_err = e
            if attempt < self.config.retries:
                time.sleep(self.config.retry_wait * attempt)
        raise RuntimeError(f"Download failed after {self.config.retries} tries: {last_err}")

    @staticmethod
    def _tidy(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
        """Flatten yfinance's MultiIndex columns into a long DataFrame."""
        frames: list[pd.DataFrame] = []

        # Single ticker -> flat columns; many tickers -> level-0 = ticker.
        if isinstance(raw.columns, pd.MultiIndex):
            for t in tickers:
                if t not in raw.columns.get_level_values(0):
                    continue
                sub = raw[t].copy()
                sub["ticker"] = t
                frames.append(sub)
        else:
            sub = raw.copy()
            sub["ticker"] = tickers[0]
            frames.append(sub)

        if not frames:
            raise RuntimeError("No data for any requested ticker.")

        out = pd.concat(frames).reset_index()
        out = out.rename(
            columns={
                "Date": "date",
                "Datetime": "date",
                "index": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        if "adj_close" not in out.columns:
            out["adj_close"] = out["close"]

        keep = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
        out = out[[c for c in keep if c in out.columns]]
        out = out.dropna(subset=["close"]).sort_values(["ticker", "date"])
        return out.reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Fetch price history via yfinance.")
    p.add_argument("tickers", nargs="+", help="e.g. AAPL MSFT SPY")
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--interval", default="1d")
    p.add_argument("--out", default=None, help="CSV path to write the tidy frame")
    args = p.parse_args()

    f = DataFetcher()
    df = f.get_prices(args.tickers, start=args.start, end=args.end, interval=args.interval)
    print(df.tail(10).to_string(index=False))
    print(f"\n{len(df):,} rows, {df['ticker'].nunique()} tickers")
    if args.out:
        path = f.to_csv(df, args.out)
        print(f"wrote {path}")
