"""Read the Annotate tab of an annotation sheet (scripts/build_check_annotation.py)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from openpyxl import load_workbook


def annotate_rows(path: Path) -> Iterator[dict]:
    """Rows of the Annotate tab as dicts keyed by its header, skipping rows without a
    unit_key. Annotators sometimes add help rows above the header (e.g. via Google
    Sheets), so the header is the first row whose first cell is "unit_key"."""
    ws = load_workbook(path)["Annotate"]
    first = next((r for r in range(1, 11) if ws.cell(r, 1).value == "unit_key"), None)
    if first is None:
        raise ValueError(f"{path.name}: no 'unit_key' header in the first 10 rows of the Annotate tab")
    header = [c.value for c in ws[first]]
    for values in ws.iter_rows(min_row=first + 1, values_only=True):
        row = dict(zip(header, values))
        if row.get("unit_key"):
            yield row
