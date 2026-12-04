"""Model smoke tests on synthetic data (report 6.4 CI pipeline): training completes,
is deterministic for a fixed seed, returns valid predictions, and the saved MLflow
artefact gives the same predictions as the in-memory model."""

from __future__ import annotations

import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from mlflow.models import infer_signature

from src.data.features import build_features, feature_columns
from src.data.split import chronological_split
from src.models.model import fit_forecaster

CFG = {"target": "fill_ratio", "horizon": 7, "lags": [1, 7, 30],
       "rolling": {"rain_sum": [7, 30], "inflow_sum": [7, 30]}}


@pytest.fixture(scope="module")
def parts():
    n = 900
    rng = np.random.default_rng(1)
    dates = pd.date_range("2006-01-01", periods=n, freq="D")
    season = 0.6 + 0.25 * np.sin(2 * np.pi * np.arange(n) / 365.25)
    df = pd.DataFrame({
        "date": dates,
        "fill_ratio": np.clip(season + rng.normal(0, 0.01, n), 0, 1),
        "inflow_m3d": rng.uniform(0, 1e6, n), "discharge_m3d": rng.uniform(0, 1e5, n),
        "rain_tepecik_mm": rng.uniform(0, 10, n), "temp_tepecik_c": rng.uniform(0, 20, n),
        "snow_tepecik_cm": np.zeros(n),
        "sapanca_transfer_m3d": np.where(np.arange(n) > 600, 1e4, np.nan),
    })
    f = build_features(df, CFG)
    p = chronological_split(f, {"train": ["2006-01-01", "2007-12-31"],
                                "val": ["2008-01-01", "2008-06-30"]})
    return p["train"], p["val"], feature_columns(f)


@pytest.mark.parametrize("name", ["ridge", "xgboost"])
def test_training_is_deterministic_and_valid(parts, name):
    tr, va, cols = parts
    a = fit_forecaster(name, tr, cols, 7, seed=42).predict(None, va)
    b = fit_forecaster(name, tr, cols, 7, seed=42).predict(None, va)
    np.testing.assert_array_equal(a, b)
    assert np.isfinite(a).all() and (a >= 0).all() and (a <= 1).all()


def test_saved_artefact_matches_memory(parts, tmp_path):
    tr, va, cols = parts
    model = fit_forecaster("xgboost", tr, cols, 7, seed=42)
    sig = infer_signature(va[cols], model.predict(None, va))
    mlflow.pyfunc.save_model(tmp_path / "m", python_model=model, code_paths=["src"], signature=sig)
    loaded = mlflow.pyfunc.load_model(str(tmp_path / "m"))
    np.testing.assert_allclose(loaded.predict(va[cols]), model.predict(None, va))
    # training-serving skew: the service sends every feature as float64
    served = va[cols].astype("float64")
    np.testing.assert_allclose(loaded.predict(served), model.predict(None, va))


def test_all_features_are_float(parts):
    tr, _, cols = parts
    assert all(str(t) == "float64" for t in tr[cols].dtypes), tr[cols].dtypes.to_dict()


def test_sapanca_indicator(parts):
    tr, _va, cols = parts
    assert "sapanca_active" in cols and tr["sapanca_active"].max() <= 1
