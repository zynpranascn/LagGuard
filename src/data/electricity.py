"""Electricity stream (OpenML 151; report 4.x secondary dataset, 8.2, 10.6).

45,312 half-hourly records of the New South Wales electricity market, 7 May 1996 to
5 December 1998 (944 days x 48 periods). The class says whether the price went UP
or DOWN relative to the moving average of the last 24 hours. The stream has no gaps,
so record i is placed at 1996-05-07 00:00 + i x 30 min; this turns the replay's day
arithmetic (check interval, windows, label delay in days) into calendar time.

The frame has the same layout as the reservoir features so that the replay, the
controller and the gate run unchanged:
  features   day, period, nswprice, nswdemand, vicprice, vicdemand, transfer
  target     1 = UP, 0 = DOWN (the label of record i, horizon 0)
  target_date  the record's own time (the label refers to it)
  y_now      naive baseline for gate G2: the majority class of the initial
             training period (a constant; NOT a model input)
The absolute error |y_pred - y| of a class prediction is the 0-1 loss, so every
"MAE" in the replay is the error rate (1 - accuracy) on this dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("1996-05-07")
FEATURES = ["day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]


def read_arff(path: str | Path) -> pd.DataFrame:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    names, start = [], None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.lower().startswith("@attribute"):
            names.append(s.split()[1])
        elif s.lower() == "@data":
            start = i + 1
            break
    if start is None:
        raise ValueError("no @data section")
    rows = [r.split(",") for r in lines[start:] if r.strip() and not r.startswith("%")]
    d = pd.DataFrame(rows, columns=names)
    for c in names:
        if c != "class":
            d[c] = pd.to_numeric(d[c])
    return d


def build_frame(raw: pd.DataFrame, train_end) -> pd.DataFrame:
    if len(raw) % 48:
        raise ValueError("expected whole days of 48 half-hour periods")
    idx = START + pd.to_timedelta(np.arange(len(raw)) * 30, unit="min")
    f = raw[FEATURES].copy()
    f.index = pd.DatetimeIndex(idx, name="date")
    # The normalised `date` column is not monotone (it jumps back at 5 year/month
    # boundaries of its encoding), so continuity is checked on the weekday instead:
    # it must advance by one (mod 7) every 48 records.
    dow = raw["day"].to_numpy()[::48].astype(int)
    if not (((np.diff(dow)) % 7) == 1).all():
        raise ValueError("stream is not a continuous sequence of days")
    f["target"] = (raw["class"].str.strip().to_numpy() == "UP").astype(float)
    f["target_date"] = f.index
    train = f.index <= pd.Timestamp(train_end)
    f["y_now"] = float(f.loc[train, "target"].mean() >= 0.5)
    f["delta"] = f["target"]          # what the classifier learns
    return f


def load(cfg: dict) -> tuple[pd.DataFrame, list[str], Path]:
    path = Path(cfg["source"])
    f = build_frame(read_arff(path), cfg["split"]["train"][1])
    return f, list(FEATURES), path
