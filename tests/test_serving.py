"""Service tests with a stub model (no MLflow, no real data)."""

from __future__ import annotations

import os

os.environ["LAGGUARD_NO_AUTOAPP"] = "1"

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.serving.app import LoadedModel, create_app
from src.serving.prediction_log import PredictionLog

COLS = ["y_now", "rain_sum7", "doy_sin"]


class StubModel:
    def predict(self, X):
        return np.clip(X["y_now"].to_numpy() + 0.01, 0, 1)


def _table():
    idx = pd.date_range("2009-01-01", periods=10, freq="D", name="date")
    return pd.DataFrame({"y_now": np.linspace(0.5, 0.6, 10), "rain_sum7": 3.0,
                         "doy_sin": 0.1}, index=idx)


@pytest.fixture()
def client(tmp_path):
    lm = LoadedModel(StubModel(), COLS, 7, "reservoir", "champion", "1", {"data_md5": "x"})
    app = create_app(model_loader=lambda: lm, feature_loader=lambda h: _table(),
                     log_path=str(tmp_path / "log.db"))
    with TestClient(app) as c:
        yield c


def test_health_and_model_info(client):
    assert client.get("/health").json()["model"] == "reservoir@champion:v1"
    info = client.get("/model-info").json()
    assert info["horizon"] == 7 and info["n_features"] == 3


def test_predict_by_origin_logs_table17_fields(client, tmp_path):
    r = client.post("/predict", json={"origin": "2009-01-03"})
    assert r.status_code == 200
    body = r.json()
    assert body["target_date"] == "2009-01-10"
    assert body["y_hat"] == pytest.approx(0.5222222 + 0.01, abs=1e-6)
    assert len(body["feature_hash"]) == 16
    # the row is really in the SQLite log, with every Table 17 field
    row = PredictionLog(tmp_path / "log.db").get(body["prediction_id"])
    assert row is not None
    assert row["issued_at"].startswith("2009-01-03") and row["target_date"].startswith("2009-01-10")
    assert row["horizon"] == 7 and "v1" in row["model_version"]
    assert row["y_hat"] == pytest.approx(body["y_hat"])
    assert row["feature_hash"] == body["feature_hash"]
    assert row["y_true"] is None and row["label_arrived_at"] is None


def test_prediction_log_roundtrip(tmp_path):
    log = PredictionLog(tmp_path / "x.db")
    pid = log.write(issued_at="2010-01-01", target_date="2010-01-08", horizon=7,
                    model_version="reservoir@champion:v1", y_hat=0.5, feature_hash="abc")
    assert log.count() == 1 and log.get(pid)["y_hat"] == 0.5 and log.get("nope") is None


def test_predict_with_feature_vector(client):
    r = client.post("/predict", json={"origin": "2009-01-03",
                                      "features": {"y_now": 0.7, "rain_sum7": 1, "doy_sin": 0}})
    assert r.status_code == 200 and r.json()["y_hat"] == pytest.approx(0.71)


def test_same_input_same_hash(client):
    f = {"y_now": 0.7, "rain_sum7": 1, "doy_sin": 0}
    a = client.post("/predict", json={"origin": "2009-01-03", "features": f}).json()
    b = client.post("/predict", json={"origin": "2009-01-04", "features": f}).json()
    assert a["feature_hash"] == b["feature_hash"] and a["prediction_id"] != b["prediction_id"]


@pytest.mark.parametrize("payload, code", [
    ({"origin": "2009-01-03", "features": {"y_now": 0.7}}, 422),   # missing features
    ({"origin": "1990-01-01"}, 404),                                 # no data that day
    ({"origin": "2999-01-01"}, 422),                                 # future origin
    ({"origin": "not-a-date"}, 422),
])
def test_bad_requests(client, payload, code):
    assert client.post("/predict", json=payload).status_code == code


def test_metrics_count_requests(client):
    client.post("/predict", json={"origin": "2009-01-03"})
    client.post("/predict", json={"origin": "1990-01-01"})
    text = client.get("/metrics").text
    assert 'predict_requests_total{status="ok"} 1.0' in text
    assert 'predict_requests_total{status="rejected"} 1.0' in text
    assert 'model_info{alias="champion",name="reservoir",version="1"} 1.0' in text


def test_fault_injection_errors(tmp_path, monkeypatch):
    """FAULT_ERROR_RATE (canary experiment only) fails requests and counts them as errors."""
    monkeypatch.setenv("FAULT_ERROR_RATE", "1.0")
    lm = LoadedModel(StubModel(), COLS, 7, "reservoir", "champion", "1", {})
    app = create_app(model_loader=lambda: lm, feature_loader=lambda h: _table(),
                     log_path=str(tmp_path / "log.db"))
    with TestClient(app) as c:
        assert c.post("/predict", json={"origin": "2009-01-05"}).status_code == 500
        assert 'predict_requests_total{status="error"} 1.0' in c.get("/metrics").text
