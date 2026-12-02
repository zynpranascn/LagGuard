"""Chronological split (FR5; report Section 6.5).

A row belongs to a period only if both its origin date AND its target date
(origin + h) lie inside that period. This prevents the last h days of the
training period from "seeing" validation targets (leakage across the boundary).
"""

from __future__ import annotations

import pandas as pd


def chronological_split(f: pd.DataFrame, split_cfg: dict) -> dict[str, pd.DataFrame]:
    parts = {}
    for name, (start, end) in split_cfg.items():
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        m = (f.index >= s) & (f.index <= e) & (f["target_date"] <= e)
        parts[name] = f.loc[m & f["target"].notna() & f["y_now"].notna()]
    return parts
