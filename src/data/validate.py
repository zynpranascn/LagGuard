"""Schema-based validation with two severity levels (FR3; report Section 6.3, Table 19).

CRITICAL rules stop the pipeline:
  - a required column is missing (renamed / dropped)
  - duplicated or non-continuous dates
  - a value outside a `critical` range (e.g. fill ratio outside [0, 1])

WARNING rules repair and report:
  - a value outside a `warning` range is set to missing and flagged
    (e.g. the physically impossible -171 °C at Çilekli, issue I2)
  - values below `zero_below` are set to 0 (evaporation ~1e-17, issue I5)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class ValidationError(RuntimeError):
    """A CRITICAL rule failed; the pipeline must stop (FR3)."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass
class ValidationReport:
    n_rows: int
    start: str
    end: str
    warnings: dict[str, int] = field(default_factory=dict)   # rule -> count of values repaired
    zeroed: dict[str, int] = field(default_factory=dict)
    missing_share: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"rows={self.n_rows}  period={self.start} -> {self.end}"]
        if self.warnings:
            lines.append("warnings (set to missing): " +
                         ", ".join(f"{k}={v}" for k, v in sorted(self.warnings.items())))
        if self.zeroed:
            lines.append("set to zero: " + ", ".join(f"{k}={v}" for k, v in self.zeroed.items()))
        return "\n".join(lines)


def validate(df: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, ValidationReport]:
    """Return a repaired copy of `df` plus a report, or raise ValidationError."""
    date_col = schema["date_column"]["name"]
    problems: list[str] = []

    # --- CRITICAL: required columns ---
    for canon, spec in schema["columns"].items():
        if spec.get("required") and canon not in df.columns:
            problems.append(f"missing required column {canon!r}")
    if date_col not in df.columns:
        problems.append("missing date column")
    if problems:
        raise ValidationError(problems)

    # --- CRITICAL: dates unique and continuous ---
    dates = df[date_col]
    dup = int(dates.duplicated().sum())
    if dup:
        problems.append(f"{dup} duplicated dates")
    if not dates.is_monotonic_increasing:
        problems.append("dates are not sorted")
    full = pd.date_range(dates.min(), dates.max(), freq="D")
    gaps = len(full) - dates.nunique()
    if gaps:
        problems.append(f"{gaps} missing dates (series not continuous)")

    # --- CRITICAL: hard ranges ---
    for canon, spec in schema["columns"].items():
        if canon in df.columns and "critical" in spec:
            lo, hi = spec["critical"]
            bad = int(((df[canon] < lo) | (df[canon] > hi)).sum())
            if bad:
                problems.append(f"{bad} values of {canon!r} outside critical range [{lo}, {hi}]")
    if problems:
        raise ValidationError(problems)

    # --- WARNING: repair and report ---
    out = df.copy()
    report = ValidationReport(n_rows=len(out), start=str(dates.min().date()), end=str(dates.max().date()))
    for canon, spec in schema["columns"].items():
        if canon not in out.columns:
            continue
        col = out[canon]
        if "zero_below" in spec:
            mask = col.notna() & (col.abs() < spec["zero_below"]) & (col != 0)
            if mask.any():
                out.loc[mask, canon] = 0.0
                report.zeroed[canon] = int(mask.sum())
        if "warning" in spec:
            lo, hi = spec["warning"]
            mask = col.notna() & ((col < lo) | (col > hi))
            if mask.any():
                out.loc[mask, canon] = np.nan
                out[f"{canon}__flag"] = mask.astype("int8")
                report.warnings[canon] = int(mask.sum())
        report.missing_share[canon] = float(out[canon].isna().mean())
    return out, report
