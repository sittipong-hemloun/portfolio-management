"""Ken French Data Library loader: zips on disk -> DataFrames. Network only in `download`.

Each CSV stacks titled sections (monthly, annual, firm counts, ...). `read_section`
cuts one out by its title line; a section ends at the first line that is not a
`YYYYMM,` / `YYYYMMDD,` data row. Returns arrive in percent and leave as decimals;
-99.99 and -999 are the library's missing codes.

    d = kfrench.load(kfrench.latest_vintage())   # data/.cache/kfrench/<date>/
    d.ind49_m, d.ff_m["RF"]
"""

from __future__ import annotations

import hashlib
import io
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
KF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
KF_FILES: tuple[str, ...] = (
    "49_Industry_Portfolios_CSV.zip",
    "49_Industry_Portfolios_Wout_Div_CSV.zip",
    "49_Industry_Portfolios_daily_CSV.zip",
    "10_Industry_Portfolios_CSV.zip",
    "10_Industry_Portfolios_Wout_Div_CSV.zip",
    "10_Industry_Portfolios_daily_CSV.zip",
    "6_Portfolios_2x3_CSV.zip",
    "6_Portfolios_2x3_Wout_Div_CSV.zip",
    "6_Portfolios_2x3_daily_CSV.zip",
    "F-F_Research_Data_Factors_CSV.zip",
    "F-F_Research_Data_Factors_daily_CSV.zip",
    "Siccodes49.zip",
    "Siccodes10.zip",
)
KF_ROOT = _ROOT / "data" / ".cache" / "kfrench"
MISSING_CODES = (-99.99, -999.0)
_DATA_ROW = re.compile(r"^\s*\d{6,8}\s*,")
_VW_M = "Average Value Weighted Returns -- Monthly"
_VW_D = "Average Value Weighted Returns -- Daily"
_FIRMS = "Number of Firms in Portfolios"


def _lines(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith((".csv", ".txt")))
        return z.read(name).decode("latin-1").splitlines()


def _find_header(lines: list[str], title: str | None) -> int:
    """Index of the ',col,col' header line of the table under `title` (None: first table)."""
    start = 0
    if title is not None:
        hits = [i for i, ln in enumerate(lines) if ln.strip() == title.strip()]
        if not hits:
            raise KeyError(f"section {title!r} not found")
        start = hits[0] + 1
    for i in range(start, len(lines)):
        if lines[i].startswith(","):
            return i
        if title is not None and i > start + 1:
            break
    raise KeyError(f"no header line after section {title!r}")


def read_section(zip_path: Path, title: str | None, *, scale: float = 0.01) -> pd.DataFrame:
    """One titled table of a Ken French CSV zip. `title=None` takes the first table
    (the factors files have no title line before the monthly table).

    Index: month-end Timestamp for YYYYMM rows, the date for YYYYMMDD rows. Column names
    stripped. Missing codes become NaN before the values are multiplied by `scale`.
    """
    lines = _lines(Path(zip_path))
    h = _find_header(lines, title)
    cols = [c.strip() for c in lines[h].split(",")][1:]
    keys: list[str] = []
    rows: list[list[float]] = []
    for ln in lines[h + 1 :]:
        if not _DATA_ROW.match(ln):
            break
        parts = [p.strip() for p in ln.split(",")]
        keys.append(parts[0])
        rows.append([float(p) if p else np.nan for p in parts[1 : len(cols) + 1]])
    if not keys:
        raise ValueError(
            f"section {title!r} has no monthly or daily rows (annual tables are not read)"
        )
    df = pd.DataFrame(rows, columns=cols, dtype=float)
    df = df.mask(df.isin(MISSING_CODES))
    if len(keys[0]) == 6:
        idx = pd.to_datetime(keys, format="%Y%m") + pd.offsets.MonthEnd(0)
    else:
        idx = pd.to_datetime(keys, format="%Y%m%d")
    df.index = pd.DatetimeIndex(idx)
    return df * scale


@dataclass(frozen=True)
class KFData:
    """Returns as decimals; firms and size in their own units (scale=1)."""

    ind49_d: pd.DataFrame
    ind49_m: pd.DataFrame
    ind49_m_xd: pd.DataFrame
    firms49_m: pd.DataFrame
    size49_m: pd.DataFrame
    ind10_d: pd.DataFrame
    ind10_m: pd.DataFrame
    ind10_m_xd: pd.DataFrame
    firms10_m: pd.DataFrame
    p6_d: pd.DataFrame
    p6_m: pd.DataFrame
    p6_m_xd: pd.DataFrame
    ff_d: pd.DataFrame
    ff_m: pd.DataFrame


def load(vdir: Path) -> KFData:
    """Read the vintage folder `vdir` (the zips of `KF_FILES`) into a `KFData`."""
    vdir = Path(vdir)

    def z(name: str) -> Path:
        return vdir / name

    def ff(name: str) -> pd.DataFrame:
        return read_section(z(name), None)[["Mkt-RF", "SMB", "HML", "RF"]]

    return KFData(
        ind49_d=read_section(z(KF_FILES[2]), _VW_D),
        ind49_m=read_section(z(KF_FILES[0]), _VW_M),
        ind49_m_xd=read_section(z(KF_FILES[1]), _VW_M),
        firms49_m=read_section(z(KF_FILES[0]), _FIRMS, scale=1),
        size49_m=read_section(z(KF_FILES[0]), "Average Firm Size", scale=1),
        ind10_d=read_section(z(KF_FILES[5]), _VW_D),
        ind10_m=read_section(z(KF_FILES[3]), _VW_M),
        ind10_m_xd=read_section(z(KF_FILES[4]), _VW_M),
        firms10_m=read_section(z(KF_FILES[3]), _FIRMS, scale=1),
        p6_d=read_section(z(KF_FILES[8]), _VW_D),
        p6_m=read_section(z(KF_FILES[6]), _VW_M),
        p6_m_xd=read_section(z(KF_FILES[7]), _VW_M),
        ff_d=ff(KF_FILES[10]),
        ff_m=ff(KF_FILES[9]),
    )


def sha256s(vdir: Path) -> dict[str, str]:
    """SHA-256 of every .zip in `vdir`, by file name."""
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(vdir).glob("*.zip"))
    }


def latest_vintage(root: Path = KF_ROOT) -> Path:
    """Newest dated folder under `root`; FileNotFoundError names `--download` when none."""
    dirs = sorted(p for p in Path(root).glob("*") if p.is_dir()) if Path(root).is_dir() else []
    if not dirs:
        raise FileNotFoundError(f"no Ken French vintage under {root}: run with --download")
    return dirs[-1]


def download(vintage: str, root: Path = KF_ROOT) -> Path:
    """Fetch the 13 files into `root/<vintage>/` and write SHA256SUMS. Network."""
    vdir = Path(root) / vintage
    vdir.mkdir(parents=True, exist_ok=True)
    for name in KF_FILES:
        req = urllib.request.Request(
            f"{KF_URL}/{name}", headers={"User-Agent": "portfolio-management"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - fixed https URL
            (vdir / name).write_bytes(io.BytesIO(r.read()).getvalue())
    sums = sha256s(vdir)
    (vdir / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    return vdir
