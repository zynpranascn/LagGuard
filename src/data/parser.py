"""Parse the utility's Excel workbook into a canonical table (FR2; report Section 6.3, issue I1).

The İSAŞ workbooks have multi-line headers with the unit inside the header cell,
empty rows around the header, and different layouts between sheets. The parser
therefore does not rely on fixed row numbers:

1. it finds the header row by searching for the date column (TARİH),
2. it maps each original header to a canonical name using the regexes in the schema,
3. it keeps only rows whose first cell is a date.

Unknown columns are reported, not silently dropped, so a layout change is visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml
from openpyxl import load_workbook

_TR_FOLD = str.maketrans(
    {"ı": "i", "İ": "i", "I": "i", "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g",
     "ü": "u", "Ü": "u", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c", "'": " ", "’": " "}
)


def normalise_header(text: object) -> str:
    """Lower-case, fold Turkish characters, collapse whitespace."""
    s = "" if text is None else str(text)
    s = s.translate(_TR_FOLD).lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


class ParseError(RuntimeError):
    """Raised when the workbook structure cannot be understood (CRITICAL)."""


@dataclass
class ParseResult:
    frame: pd.DataFrame
    sheet: str
    header_row: int
    column_map: dict[str, str] = field(default_factory=dict)   # original -> canonical
    unmapped: list[str] = field(default_factory=list)


def load_schema(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _find_header_row(rows: list[tuple], date_regex: str, max_scan: int = 30) -> int:
    pattern = re.compile(date_regex)
    for i, row in enumerate(rows[:max_scan]):
        for cell in row[:3]:
            if pattern.search(normalise_header(cell)):
                return i
    raise ParseError(f"Date column matching {date_regex!r} not found in the first {max_scan} rows")


def parse_workbook(path: str | Path, schema: dict, sheet: str | None = None) -> ParseResult:
    path = Path(path)
    if not path.exists():
        raise ParseError(f"File not found: {path}")
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:  # corrupted / truncated file
        raise ParseError(f"Cannot open workbook {path.name}: {exc}") from exc

    if sheet is None:
        sheet = wb.sheetnames[0]
    if sheet not in wb.sheetnames:
        raise ParseError(f"Sheet {sheet!r} not found; available: {wb.sheetnames}")

    rows = list(wb[sheet].iter_rows(values_only=True))
    wb.close()
    if not rows:
        raise ParseError(f"Sheet {sheet!r} is empty")

    date_spec = schema["date_column"]
    h = _find_header_row(rows, date_spec["source"])
    header = [normalise_header(c) for c in rows[h]]

    # map original header -> canonical name
    column_map: dict[str, str] = {}
    positions: dict[str, int] = {}
    date_pattern = re.compile(date_spec["source"])
    for j, name in enumerate(header):
        if not name:
            continue
        if date_pattern.search(name):
            positions[date_spec["name"]] = j
            column_map[name] = date_spec["name"]
            continue
        for canon, spec in schema["columns"].items():
            if re.search(spec["source"], name):
                if canon in positions:
                    raise ParseError(f"Two headers map to {canon!r}: check the schema regexes")
                positions[canon] = j
                column_map[name] = canon
                break
    unmapped = [n for n in header if n and n not in column_map]

    # data rows: first cell (date column) must be a date
    di = positions[date_spec["name"]]
    records = []
    for row in rows[h + 1:]:
        if row is None or di >= len(row):
            continue
        d = row[di]
        if not hasattr(d, "year"):          # skips unit rows, blank rows, footers
            continue
        rec = {canon: (row[j] if j < len(row) else None) for canon, j in positions.items()}
        records.append(rec)
    if not records:
        raise ParseError("Header found but no dated data rows")

    df = pd.DataFrame.from_records(records)
    df[date_spec["name"]] = pd.to_datetime(df[date_spec["name"]]).dt.normalize()
    for c in df.columns:
        if c != date_spec["name"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    ordered = [date_spec["name"]] + [c for c in schema["columns"] if c in df.columns]
    df = df[ordered].reset_index(drop=True)

    return ParseResult(frame=df, sheet=sheet, header_row=h, column_map=column_map, unmapped=unmapped)
