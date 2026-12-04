"""Leakage tests for features and the chronological split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import build_features, feature_columns
from src.data.split import chronological_split

CFG = {"target": "fill_ratio", "horizon": 7, "lags": [1, 7, 30],
       "rolling": {"rain_sum": [7, 30], "inflow_sum": [7, 30]}}


def _frame(n=400):
    dates = pd.date_range("2006-01-01", periods=n, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "date": dates,
        "fill_ratio": np.linspace(0.3, 0.9, n),
        "inflow_m3d": rng.uniform(0, 1e6, n),
        "discharge_m3d": rng.uniform(0, 1e5, n),
        "rain_tepecik_mm": rng.uniform(0, 10, n),
        "temp_tepecik_c": rng.uniform(0, 20, n),
        "snow_tepecik_cm": np.zeros(n),
        # Sapanca transfer starts on day 200 (NaN before, as in the raw sheet)
        "sapanca_transfer_m3d": np.r_[np.full(200, np.nan), rng.uniform(1e4, 1e5, n - 200)],
    })


RAW = ["fill_ratio", "inflow_m3d", "discharge_m3d", "rain_tepecik_mm", "temp_tepecik_c",
       "snow_tepecik_cm", "sapanca_transfer_m3d"]
OPERATION = ["inflow_m3d", "discharge_m3d", "sapanca_transfer_m3d"]


def test_target_is_h_days_ahead():
    df = _frame()
    f = build_features(df, CFG, horizon=7)
    t = pd.Timestamp("2006-03-01")
    assert f.loc[t, "target"] == df.set_index("date").loc[t + pd.Timedelta(days=7), "fill_ratio"]


def test_features_do_not_use_the_future():
    """Changing values after day t must not change any feature at day t."""
    df = _frame()
    t = pd.Timestamp("2006-06-01")
    a = build_features(df, CFG)
    df2 = df.copy()
    future = df2["date"] > t
    df2.loc[future, RAW] = df2.loc[future, RAW] * 5 + 1
    b = build_features(df2, CFG)
    cols = feature_columns(a)
    pd.testing.assert_series_equal(a.loc[t, cols], b.loc[t, cols])


def test_operation_variables_of_day_t_are_not_used_at_t():
    """Inflow, discharge and Sapanca transfer of day t are only known at t+1:
    changing them ON day t must not change any feature at t."""
    df = _frame()
    a = build_features(df, CFG)
    for t in [pd.Timestamp("2006-06-01"), pd.Timestamp("2006-07-20")]:   # transfer start day
        df2 = df.copy()
        on_or_after = df2["date"] >= t
        df2.loc[on_or_after, OPERATION] = 1e9
        b = build_features(df2, CFG)
        cols = feature_columns(a)
        pd.testing.assert_series_equal(a.loc[t, cols], b.loc[t, cols])


def test_sapanca_active_starts_the_day_after_the_first_transfer():
    f = build_features(_frame(), CFG)
    start = pd.Timestamp("2006-01-01") + pd.Timedelta(days=200)
    assert f.loc[start, "sapanca_active"] == 0.0
    assert f.loc[start + pd.Timedelta(days=1), "sapanca_active"] == 1.0
    assert f.loc[:start, "sapanca_active"].sum() == 0.0
    assert (f.loc[start + pd.Timedelta(days=1):, "sapanca_active"] == 1.0).all()


def test_inflow_used_with_one_day_lag():
    """Inflow of day t is back-calculated from day t+1, so feature at t uses inflow of t-1."""
    df = _frame()
    f = build_features(df, CFG)
    raw = df.set_index("date")["inflow_m3d"]
    t = pd.Timestamp("2006-03-01")
    assert f.loc[t, "inflow"] == raw.loc[t - pd.Timedelta(days=1)]


def test_split_respects_target_dates():
    f = build_features(_frame(), CFG, horizon=30)
    parts = chronological_split(f, {"train": ["2006-01-01", "2006-06-30"],
                                    "val": ["2006-07-01", "2006-12-31"]})
    assert parts["train"]["target_date"].max() <= pd.Timestamp("2006-06-30")
    assert parts["val"].index.min() >= pd.Timestamp("2006-07-01")
