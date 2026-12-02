"""Data tests on a small synthetic workbook (never the real İSAŞ data)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from src.data.parser import ParseError, load_schema, normalise_header, parse_workbook
from src.data.validate import ValidationError, validate

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = load_schema(ROOT / "schemas" / "yuvacik_schema.yaml")

HEADERS = [
    "TARİH",
    "BARAJ GÖL SEVİYESİ\n(m)", "FAYDALI HACİM\n(hm³)", "YÜZDE DOLULUK\n(%)",
    "BARAJ GÖLÜNE GİREN\n(m³/gün)", "DEŞARJ\n(m³/gün)",
    "YAĞIŞ 1 TEPECİK", "YAĞIŞ 2 AYTEPE", "YAĞIŞ 3 KARTEPE", "YAĞIŞ 4 ÇİLEKLİ", "YAĞIŞ 5 KAZANDERE",
    "SICAKLIK 1 TEPECİK", "SICAKLIK 2 AYTEPE", "SICAKLIK 3 KARTEPE", "SICAKLIK 4 ÇİLEKLİ",
    "SICAKLIK 5 KAZANDERE",
    "KAR YÜKSEKLİĞİ 1 TEPECİK", "KAR YÜKSEKLİĞİ 2 AYTEPE", "KAR YÜKSEKLİĞİ 3 KARTEPE",
    "KAR YÜKSEKLİĞİ 4 ÇİLEKLİ",
    "BUHARLAŞMA",
    "NOT",   # unknown column -> reported as unmapped
]


def _row(day: dt.date, i: int) -> list:
    return [day, 160.0 + i * 0.01, 40.0, 0.70, 5e5, 2e5,
            1.0, 2.0, 3.0, 4.0, 5.0,
            10.0, 11.0, 12.0, 13.0, 14.0,
            0.0, 0.0, 0.0, 0.0,
            1e-17, None]


def make_workbook(path: Path, n: int = 40, mutate=None) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Yuvacik Baraji"
    ws.append(["YUVACIK BARAJI GÜNLÜK VERİLER"])   # title row
    ws.append([])                                    # blank row
    ws.append(HEADERS)
    start = dt.date(2006, 1, 1)
    rows = [_row(start + dt.timedelta(days=i), i) for i in range(n)]
    if mutate:
        rows = mutate(rows)
    for r in rows:
        ws.append(r)
    ws.append(["Toplam", None])                      # footer, not a date
    wb.save(path)
    return path


def test_normalise_header():
    assert normalise_header("YÜZDE  DOLULUK\n(%)") == "yuzde doluluk (%)"
    assert normalise_header("SICAKLIK 4 ÇİLEKLİ") == "sicaklik 4 cilekli"


def test_parser_finds_header_and_maps_columns(tmp_path):
    res = parse_workbook(make_workbook(tmp_path / "w.xlsx"), SCHEMA, "Yuvacik Baraji")
    df = res.frame
    assert res.header_row == 2
    assert len(df) == 40                                 # title / footer rows skipped
    assert df["date"].is_monotonic_increasing
    assert {"fill_ratio", "temp_cilekli_c", "evaporation"} <= set(df.columns)
    assert "not" in res.unmapped


def test_parser_missing_sheet(tmp_path):
    with pytest.raises(ParseError):
        parse_workbook(make_workbook(tmp_path / "w.xlsx"), SCHEMA, "Yok")


def test_validate_repairs_warnings(tmp_path):
    def bad_temp(rows):
        rows[5][14] = -171.0      # temp_cilekli_c (issue I2)
        return rows
    df = parse_workbook(make_workbook(tmp_path / "w.xlsx", mutate=bad_temp), SCHEMA).frame
    out, rep = validate(df, SCHEMA)
    assert rep.warnings == {"temp_cilekli_c": 1}
    assert np.isnan(out.loc[5, "temp_cilekli_c"])
    assert out["temp_cilekli_c__flag"].sum() == 1
    assert rep.zeroed["evaporation"] == 40
    assert (out["evaporation"] == 0).all()


def test_validate_critical_fill_ratio(tmp_path):
    def bad_fill(rows):
        rows[3][3] = 70.0         # percent instead of ratio
        return rows
    df = parse_workbook(make_workbook(tmp_path / "w.xlsx", mutate=bad_fill), SCHEMA).frame
    with pytest.raises(ValidationError, match="fill_ratio"):
        validate(df, SCHEMA)


def test_validate_critical_gap_and_duplicate(tmp_path):
    def gap(rows):
        del rows[10]
        rows[20][0] = rows[19][0]
        return rows
    df = parse_workbook(make_workbook(tmp_path / "w.xlsx", mutate=gap), SCHEMA).frame
    with pytest.raises(ValidationError) as exc:
        validate(df, SCHEMA)
    msg = str(exc.value)
    assert "duplicated" in msg and "missing dates" in msg


def test_validate_missing_required_column(tmp_path):
    df = parse_workbook(make_workbook(tmp_path / "w.xlsx"), SCHEMA).frame
    with pytest.raises(ValidationError, match="inflow_m3d"):
        validate(df.drop(columns=["inflow_m3d"]), SCHEMA)


def test_validate_does_not_modify_input(tmp_path):
    df = parse_workbook(make_workbook(tmp_path / "w.xlsx"), SCHEMA).frame
    before = df.copy()
    validate(df, SCHEMA)
    pd.testing.assert_frame_equal(df, before)
