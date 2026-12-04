"""Ingest step: parse -> validate -> write Parquet (Airflow task `ingest_and_validate`).

Usage:  uv run python -m src.data.ingest configs/yuvacik.yaml [--source path/to/workbook.xlsx]

A CRITICAL validation failure raises, so the process exits non-zero and the
Airflow task fails: nothing is written and downstream training does not start (FR3).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import yaml

from src.data.parser import load_schema, parse_workbook
from src.data.validate import validate


def run(config_path: str, source: str | None = None) -> Path:
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    schema = load_schema(cfg["schema"])
    if source:
        src = source
    else:
        files = sorted(glob.glob(cfg["source"]))
        if not files:
            raise FileNotFoundError(f"No file matches {cfg['source']}")
        src = files[-1]                               # newest delivery

    res = parse_workbook(src, schema, cfg.get("sheet"))
    print(f"parsed {Path(src).name} / {res.sheet}: header row {res.header_row}, "
          f"{len(res.frame)} rows, {len(res.frame.columns)} columns")
    if res.unmapped:
        print("unmapped headers:", res.unmapped)

    clean, report = validate(res.frame, schema)
    print(report.summary())

    out_dir = Path(cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cfg['dataset']}.parquet"
    clean.to_parquet(out, index=False)
    (out_dir / f"{cfg['dataset']}_validation.json").write_text(json.dumps({
        "source": Path(src).name, "sheet": res.sheet, "rows": report.n_rows,
        "start": report.start, "end": report.end, "warnings": report.warnings,
        "zeroed": report.zeroed,
        "missing_share": {k: round(v, 4) for k, v in report.missing_share.items()},
        "unmapped": res.unmapped,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--source", default=None, help="workbook to ingest (default: newest match)")
    a = ap.parse_args()
    run(a.config, a.source)
