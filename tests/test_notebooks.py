"""Committed notebooks carry code and prose only — no outputs.

Rendered outputs (base64 charts, big tables) made the two notebooks 830 KB of JSON
that AI tools read poorly and git diffs could not show. `make nb` now writes its
executed copy to data/notebooks/ (git-ignored); `make nb-clean` strips a notebook
you ran by hand before committing it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parent.parent / "notebooks").glob("*.ipynb"))


def test_notebooks_found():
    assert NOTEBOOKS, "no notebooks/*.ipynb found"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_no_outputs(path):
    cells = json.loads(path.read_text())["cells"]
    dirty = [
        i
        for i, c in enumerate(cells)
        if c["cell_type"] == "code" and (c.get("outputs") or c.get("execution_count"))
    ]
    assert not dirty, f"{path.name}: cells {dirty} have outputs — run `make nb-clean`"
