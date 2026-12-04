"""The deployable model: one MLflow pyfunc that maps a feature row to a fill-ratio forecast.

The regressor learns the change y(t+h) - y(t); this wrapper adds y(t) back and clips
to [0, 1], so the artefact that is evaluated is exactly the artefact that is served
(ML Test Score check, report 6.4).
"""

from __future__ import annotations

import os

import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def make_regressor(name: str, seed: int):
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    if name == "xgboost":
        return XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.03,
                            subsample=0.8, colsample_bytree=0.8, random_state=seed,
                            n_jobs=int(os.environ.get("LAGGUARD_NJOBS", "4")))
    raise ValueError(f"unknown model {name!r}")


class ReservoirForecaster(mlflow.pyfunc.PythonModel):
    def __init__(self, regressor, feature_cols: list[str], horizon: int, name: str):
        self.regressor = regressor
        self.feature_cols = list(feature_cols)
        self.horizon = horizon
        self.name = name

    def predict(self, context, model_input, params=None):
        X = model_input[self.feature_cols]
        level = X["y_now"].to_numpy() + self.regressor.predict(X)
        return np.clip(level, 0.0, 1.0)


def fit_forecaster(name: str, train: pd.DataFrame, cols: list[str], horizon: int,
                   seed: int) -> ReservoirForecaster:
    reg = make_regressor(name, seed)
    reg.fit(train[cols], train["delta"])
    return ReservoirForecaster(reg, cols, horizon, name)
