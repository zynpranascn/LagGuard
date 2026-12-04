"""Feature construction (FR4; report Section 6.4).

Every feature at forecast origin t uses only information available at t
(values up to and including day t). The target is the fill ratio at t + h.
The model learns the change  y(t+h) - y(t); the level is recovered by adding y(t)
back, because tree models cannot extrapolate beyond the training range.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STATIONS_RAIN = ["tepecik", "aytepe", "kartepe", "cilekli", "kazandere", "haciosman"]
STATIONS_SNOW = ["tepecik", "aytepe", "kartepe", "cilekli", "haciosman"]


def _row_mean(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    cols = [c for c in cols if c in df.columns]
    return df[cols].mean(axis=1, skipna=True) if cols else pd.Series(np.nan, index=df.index)


def build_features(df: pd.DataFrame, cfg: dict, horizon: int | None = None) -> pd.DataFrame:
    """Return a frame indexed by origin date with feature columns, `y_now`, `target`, `delta`."""
    h = int(horizon if horizon is not None else cfg["horizon"])
    tgt = cfg["target"]
    d = df.set_index("date").sort_index()

    f = pd.DataFrame(index=d.index)
    y = d[tgt]
    f["y_now"] = y
    for k in cfg["lags"]:
        f[f"y_lag{k}"] = y.shift(k)
        f[f"y_diff{k}"] = y - y.shift(k)

    rain = _row_mean(d, [f"rain_{s}_mm" for s in STATIONS_RAIN])
    temp = _row_mean(d, [f"temp_{s}_c" for s in STATIONS_RAIN])
    snow = _row_mean(d, [f"snow_{s}_cm" for s in STATIONS_SNOW])
    f["rain_basin"] = rain
    f["temp_basin"] = temp
    f["snow_basin"] = snow
    for w in cfg["rolling"]["rain_sum"]:
        f[f"rain_sum{w}"] = rain.rolling(w, min_periods=max(1, w // 2)).sum()
    # Inflow/discharge of day t correlate 0.97 with the volume change from t to t+1:
    # they are back-calculated from the NEXT day's water balance, so they are only
    # known at t+1. Use them with a one-day availability lag to avoid leakage.
    inflow = d["inflow_m3d"].shift(1)
    discharge = d["discharge_m3d"].shift(1)
    for w in cfg["rolling"]["inflow_sum"]:
        f[f"inflow_sum{w}"] = inflow.rolling(w, min_periods=max(1, w // 2)).sum()
    f["temp_mean7"] = temp.rolling(7, min_periods=3).mean()
    f["snow_change7"] = snow - snow.shift(7)
    f["inflow"] = inflow
    f["discharge"] = discharge
    f["discharge_sum7"] = discharge.rolling(7, min_periods=4).sum()

    # Sapanca transfer: 0 before its start, plus an indicator (report Table 13 / issue list).
    # Treated like the other operation variables: available with a one-day lag.
    if "sapanca_transfer_m3d" in d.columns:
        sap = d["sapanca_transfer_m3d"].shift(1)          # known one day later
        # causal: active from the day after the first recorded transfer, then stays on
        f["sapanca_active"] = (sap.fillna(0) > 0).cummax().astype("float64")
        f["sapanca_sum7"] = sap.fillna(0).rolling(7, min_periods=1).sum()

    doy = f.index.day_of_year
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # target: value h days ahead (aligned on the calendar, not on row position)
    fut = y.reindex(f.index + pd.Timedelta(days=h))
    f["target"] = fut.to_numpy()
    f["target_date"] = f.index + pd.Timedelta(days=h)
    f["delta"] = f["target"] - f["y_now"]
    f.index.name = "date"
    return f


def feature_columns(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c not in ("target", "target_date", "delta")]
