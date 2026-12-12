"""Inline data.json and engine.js into index.src.html -> index.html (one self-contained page).

Run: .venv/bin/python analysis/scenario_10y_2026-12-12/build_page.py
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    src = (HERE / "index.src.html").read_text()
    data = (HERE / "data.json").read_text()
    engine = (HERE / "engine.js").read_text()
    for marker in ("/*__DATA__*/", "/*__ENGINE__*/"):
        if src.count(marker) != 1:
            raise SystemExit(f"{marker} must appear exactly once in index.src.html")
    out = src.replace("/*__DATA__*/", "const DATA = " + data + ";").replace(
        "/*__ENGINE__*/", engine
    )
    (HERE / "index.html").write_text(out)
    print(f"wrote {HERE / 'index.html'} ({len(out):,} bytes)")


if __name__ == "__main__":
    main()
