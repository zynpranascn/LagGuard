"""Write a SYNTHETIC workbook that breaks a CRITICAL rule (fill ratio given in %
instead of 0-1), to demonstrate that ingest_and_validate stops the pipeline.
Contains no real data.

Usage:  uv run python scripts/make_broken_workbook.py data/demo/broken_synthetic.xlsx
        (not in data/landing/, or the sensor would pick it up as a new delivery)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_data import make_workbook  # noqa: E402


def percent_instead_of_ratio(rows):
    for r in rows[10:]:
        r[3] = r[3] * 100          # 0.70 -> 70.0
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/demo/broken_synthetic.xlsx")
    out.parent.mkdir(parents=True, exist_ok=True)
    make_workbook(out, n=60, mutate=percent_instead_of_ratio)
    print(f"wrote {out}")
