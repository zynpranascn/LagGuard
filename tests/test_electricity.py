"""Electricity loader and classifier (report 8.2, 10.6) on a small synthetic ARFF."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.electricity import FEATURES, START, build_frame, read_arff
from src.models.classifier import fit_classifier

RNG = np.random.default_rng(3)


def _arff(tmp_path, days=4, shuffle_day=False):
    n = days * 48
    day = np.repeat((np.arange(days) + 1) % 7 + 1, 48)
    if shuffle_day:
        day[48:96] = day[0]
    price = RNG.uniform(size=n)
    lines = ["@relation elec"] + [f"@attribute {c} numeric" for c in ["date"] + FEATURES] + \
        ["@attribute class {UP,DOWN}", "@data"]
    for i in range(n):
        vals = [i / n, day[i], (i % 48) / 47, price[i], RNG.uniform(), 0.0, 0.0, 0.5]
        lines.append(",".join(str(v) for v in vals) + ("," + ("UP" if price[i] > 0.5 else "DOWN")))
    p = tmp_path / "e.arff"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_read_and_build_frame(tmp_path):
    raw = read_arff(_arff(tmp_path))
    f = build_frame(raw, "1996-05-08 23:30")
    assert len(f) == 4 * 48
    assert f.index[0] == START and f.index[1] - f.index[0] == pd.Timedelta(minutes=30)
    assert (f["target_date"] == f.index).all()
    assert set(f["target"].unique()) <= {0.0, 1.0}
    # y_now is the constant majority class of the initial training period
    assert f["y_now"].nunique() == 1


def test_discontinuous_days_rejected(tmp_path):
    with pytest.raises(ValueError):
        build_frame(read_arff(_arff(tmp_path, shuffle_day=True)), "1996-05-08")


def test_classifier_returns_classes_and_learns(tmp_path):
    f = build_frame(read_arff(_arff(tmp_path, days=6)), "1996-05-09")
    m = fit_classifier(f.iloc[:200], FEATURES, seed=0)
    p = m.predict(None, f.iloc[200:])
    assert set(np.unique(p)) <= {0.0, 1.0}
    assert np.mean(p == f["target"].iloc[200:].to_numpy()) > 0.8


def test_single_class_training_set():
    f = pd.DataFrame({c: RNG.uniform(size=20) for c in FEATURES})
    f["target"] = 1.0
    m = fit_classifier(f, FEATURES, seed=0)
    assert (m.predict(None, f) == 1.0).all()
