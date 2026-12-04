"""Classifier for the Electricity stream (report 5.1: same model family, XGBoost).

`predict` returns the predicted class as 0.0 / 1.0, so |y_pred - y| is the 0-1 loss
and the replay, controller and gate (written for absolute errors) work unchanged.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


class StreamClassifier:
    def __init__(self, clf, feature_cols: list[str]):
        self.clf = clf
        self.feature_cols = list(feature_cols)
        self.name = "xgboost_classifier"

    def predict(self, context, model_input: pd.DataFrame) -> np.ndarray:
        return (self.clf.predict_proba(model_input[self.feature_cols])[:, 1] >= 0.5).astype(float)


class _Constant:
    """A training set with one class only: predict that class."""

    def __init__(self, value: float):
        self.value = value

    def predict_proba(self, X):
        p = np.full(len(X), self.value)
        return np.column_stack([1 - p, p])


def fit_classifier(train: pd.DataFrame, cols: list[str], seed: int) -> StreamClassifier:
    y = train["target"].to_numpy().astype(int)
    if len(np.unique(y)) < 2:
        return StreamClassifier(_Constant(float(y[0])), cols)
    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                        colsample_bytree=0.8, random_state=seed, eval_metric="logloss",
                        n_jobs=int(os.environ.get("LAGGUARD_NJOBS", "4")))
    clf.fit(train[cols], y)
    return StreamClassifier(clf, cols)
