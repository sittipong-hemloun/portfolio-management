from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = ["src", "config"]
import kfrench  # noqa: E402

MONTHLY = """Header junk line
another line

  Average Value Weighted Returns -- Monthly
,Food ,Fun  
192607,   1.44, -99.99
192608,   2.00, -999

  Average Value Weighted Returns -- Annual
,Food ,Fun  
1927,   5.0,   6.0

  Number of Firms in Portfolios
,Food ,Fun  
192607,   12,   3
"""

DAILY = """junk

  Average Value Weighted Returns -- Daily
,Food ,Fun  
19260701,   0.5,   1.0
"""


def _zip(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr(f"{name}.csv", text)
    return p


def test_read_section_splits_stacked_tables_and_scales(tmp_path):
    z = _zip(tmp_path, "m", MONTHLY)
    df = kfrench.read_section(z, "Average Value Weighted Returns -- Monthly")
    assert df.index[0] == pd.Timestamp("1926-07-31") and df.iloc[0, 0] == pytest.approx(0.0144)
    assert np.isnan(df.iloc[0, 1]) and np.isnan(df.iloc[1, 1]) and len(df) == 2
    assert list(df.columns) == ["Food", "Fun"]
    assert kfrench.read_section(z, "Number of Firms in Portfolios", scale=1).iloc[0, 0] == 12


def test_missing_codes_become_nan(tmp_path):
    z = _zip(tmp_path, "m", MONTHLY)
    df = kfrench.read_section(z, "Average Value Weighted Returns -- Monthly")
    assert df.isna().sum().sum() == 2
    assert df.index[1] == pd.Timestamp("1926-08-31")


def test_annual_rows_do_not_leak_into_monthly(tmp_path):
    z = _zip(tmp_path, "m", MONTHLY)
    df = kfrench.read_section(z, "Average Value Weighted Returns -- Monthly")
    assert len(df) == 2 and df.index.max() == pd.Timestamp("1926-08-31")
    with pytest.raises(ValueError, match="annual"):
        kfrench.read_section(z, "Average Value Weighted Returns -- Annual")


def test_daily_dates_parse(tmp_path):
    z = _zip(tmp_path, "d", DAILY)
    df = kfrench.read_section(z, "Average Value Weighted Returns -- Daily")
    assert df.index[0] == pd.Timestamp("1926-07-01") and df.iloc[0, 1] == pytest.approx(0.01)


def test_untitled_first_table(tmp_path):
    z = _zip(
        tmp_path,
        "f",
        "note\n\n,Mkt-RF,RF\n192607,   2.89,   0.22\n\n Annual Factors\n,Mkt-RF,RF\n1927, 1, 2\n",
    )
    df = kfrench.read_section(z, None)
    assert len(df) == 1 and df.iloc[0, 1] == pytest.approx(0.0022)


def test_missing_section_raises(tmp_path):
    z = _zip(tmp_path, "m", MONTHLY)
    with pytest.raises(KeyError):
        kfrench.read_section(z, "Nope")


def test_latest_vintage_and_sha(tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        kfrench.latest_vintage(tmp_path)
    (tmp_path / "2026-12-01").mkdir()
    (tmp_path / "2026-12-05").mkdir()
    assert kfrench.latest_vintage(tmp_path).name == "2026-12-05"
    v = tmp_path / "2026-12-05"
    (v / "a.zip").write_bytes(b"abc")
    assert kfrench.sha256s(v)["a.zip"].startswith("ba7816bf")
