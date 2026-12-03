"""Label-delay model and label store (report 5.3, Equation 5).

The label of a forecast issued on day t for day t + h becomes available on

    a(t) = t + h + d

with d fixed (1, 7, 30 days) or drawn per forecast from U(low, high). Before a(t)
neither the controller nor retraining may see it; the store enforces this.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def parse_delay(spec) -> dict:
    """'7' -> fixed 7; 'u1-30' -> uniform 1..30; dicts pass through."""
    if isinstance(spec, dict):
        return spec
    s = str(spec)
    if s.startswith("u"):
        lo, hi = s[1:].split("-")
        return {"mode": "uniform", "low": int(lo), "high": int(hi)}
    return {"mode": "fixed", "days": int(s)}


def delay_label(spec) -> str:
    d = parse_delay(spec)
    return f"d{d['days']}" if d["mode"] == "fixed" else f"du{d['low']}-{d['high']}"


def arrival_dates(target_dates: pd.Series, spec, seed: int = 0) -> pd.Series:
    d = parse_delay(spec)
    if d["mode"] == "fixed":
        days = np.full(len(target_dates), d["days"])
    elif d["mode"] == "uniform":
        days = np.random.default_rng(seed).integers(d["low"], d["high"] + 1, len(target_dates))
    else:
        raise ValueError(f"unknown delay mode {d}")
    return pd.Series(pd.to_datetime(target_dates).to_numpy() + pd.to_timedelta(days, unit="D"),
                     index=target_dates.index)


class LabelStore:
    """Forecast table indexed by issue date with columns target_date, y_true, arrival."""

    def __init__(self, frame: pd.DataFrame):
        need = {"target_date", "y_true", "arrival"}
        if not need <= set(frame.columns):
            raise ValueError(f"label store needs {need}")
        self.f = frame

    def visible(self, asof: pd.Timestamp) -> pd.Series:
        """Boolean mask: label has arrived by `asof`."""
        return self.f["arrival"] <= asof

    def y_true_asof(self, asof: pd.Timestamp) -> pd.Series:
        """y_true where the label has arrived, NaN otherwise (never leaks the future)."""
        return self.f["y_true"].where(self.visible(asof))

    def coverage(self, asof: pd.Timestamp, since: pd.Timestamp) -> float:
        """L(t): share of forecasts issued in [since, asof) whose label arrived (Eq. 7)."""
        issued = (self.f.index >= since) & (self.f.index < asof)
        n = int(issued.sum())
        return float((issued & self.visible(asof)).sum() / n) if n else 0.0
