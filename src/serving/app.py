"""FastAPI prediction service (FR7, FR8; report 6.4).

Endpoints
  POST /predict      forecast the fill ratio h days ahead and log it (Table 17)
  GET  /health       liveness/readiness, with the loaded model version
  GET  /model-info   registry name, alias, version and lineage tags of the loaded model
  GET  /metrics      Prometheus metrics (requests, latency, forecast distribution)

The model is loaded once at start-up by its registry URI (models:/reservoir@<alias>),
so the image contains only serving code and the code-model pair is fixed at deployment.

A request gives either the feature vector itself (production) or only the origin
date, in which case the features are built from the processed dataset (demo/replay).

Run:  uv run uvicorn src.serving.app:app --port 8000
Env:  LAGGUARD_CONFIG (configs/yuvacik.yaml), MODEL_ALIAS (champion),
      MLFLOW_TRACKING_URI (overrides the config), PREDICTION_LOG (data/predictions/log.db)
"""

from __future__ import annotations

import datetime as dt
import os
import random
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, model_validator

from src.serving.prediction_log import PredictionLog, feature_hash


@dataclass
class LoadedModel:
    model: Any                      # object with .predict(DataFrame) -> array
    feature_cols: list[str]
    horizon: int
    name: str
    alias: str
    version: str
    tags: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.name}@{self.alias}:v{self.version}"


def load_from_registry(cfg: dict, alias: str) -> LoadedModel:
    from src.models.predict import load_model  # imports MLflow only when serving for real

    model, mv = load_model(cfg, alias)          # honours MLFLOW_TRACKING_URI
    cols = model.metadata.get_input_schema().input_names()
    return LoadedModel(model, cols, int(mv.tags.get("horizon", cfg["horizon"])),
                       mv.name, alias, str(mv.version), dict(mv.tags))


def load_feature_table(cfg: dict, horizon: int) -> pd.DataFrame | None:
    from src.data.features import build_features
    from src.models.train import load_processed
    try:
        data, _ = load_processed(cfg)
    except FileNotFoundError:
        return None
    return build_features(data, cfg, horizon=horizon)


class PredictRequest(BaseModel):
    origin: dt.date
    features: dict[str, float | None] | None = None

    @model_validator(mode="after")
    def _not_future(self):
        if self.origin > dt.date.today():
            raise ValueError("origin date is in the future")
        return self


class PredictResponse(BaseModel):
    prediction_id: str
    issued_at: dt.date
    target_date: dt.date
    horizon: int
    y_hat: float
    model_version: str
    feature_hash: str


def create_app(model_loader: Callable[[], LoadedModel] | None = None,
               feature_loader: Callable[[int], pd.DataFrame | None] | None = None,
               log_path: str | None = None) -> FastAPI:
    with open(os.environ.get("LAGGUARD_CONFIG", "configs/yuvacik.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    alias = os.environ.get("MODEL_ALIAS", "champion")
    model_loader = model_loader or (lambda: load_from_registry(cfg, alias))
    feature_loader = feature_loader or (lambda h: load_feature_table(cfg, h))
    log_path = log_path or os.environ.get("PREDICTION_LOG", "data/predictions/log.db")

    reg = CollectorRegistry()
    m_req = Counter("predict_requests_total", "Prediction requests", ["status"], registry=reg)
    m_lat = Histogram("predict_latency_seconds", "Latency of /predict", registry=reg,
                      buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5))
    m_yhat = Histogram("forecast_fill_ratio", "Distribution of forecasts", registry=reg,
                       buckets=[i / 10 for i in range(11)])
    m_info = Gauge("model_info", "Loaded model", ["name", "alias", "version"], registry=reg)

    state: dict[str, Any] = {}
    # Fault injection for the G7 canary experiment (scripts/canary.py): a release that
    # loads and becomes Ready but is slow or fails part of the requests. Off by default.
    fault_latency = float(os.environ.get("FAULT_LATENCY_MS", "0")) / 1000
    fault_error_rate = float(os.environ.get("FAULT_ERROR_RATE", "0"))
    fault_rng = random.Random(0)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        lm = model_loader()
        state["model"] = lm
        state["features"] = feature_loader(lm.horizon)
        state["log"] = PredictionLog(log_path)
        m_info.labels(lm.name, lm.alias, lm.version).set(1)
        yield

    app = FastAPI(title="LagGuard prediction service", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        lm: LoadedModel = state["model"]
        return {"status": "ok", "model": lm.label,
                "feature_table": state["features"] is not None}

    @app.get("/model-info")
    def model_info():
        lm: LoadedModel = state["model"]
        return {"name": lm.name, "alias": lm.alias, "version": lm.version,
                "horizon": lm.horizon, "n_features": len(lm.feature_cols), "tags": lm.tags}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        t0 = time.perf_counter()
        lm: LoadedModel = state["model"]
        if fault_latency:                               # canary experiment only (B4)
            time.sleep(fault_latency)
        if fault_error_rate and fault_rng.random() < fault_error_rate:
            m_req.labels("error").inc()
            m_lat.observe(time.perf_counter() - t0)
            raise HTTPException(500, "injected fault (FAULT_ERROR_RATE)")
        try:
            feats = _resolve_features(req, lm, state["features"])
        except HTTPException:
            m_req.labels("rejected").inc()
            raise
        X = pd.DataFrame([feats], columns=lm.feature_cols).astype("float64")
        y_hat = float(lm.model.predict(X)[0])
        target = req.origin + dt.timedelta(days=lm.horizon)
        fh = feature_hash(feats, lm.feature_cols)
        pid = state["log"].write(issued_at=str(req.origin), target_date=str(target),
                                 horizon=lm.horizon, model_version=lm.label,
                                 y_hat=y_hat, feature_hash=fh)
        m_req.labels("ok").inc()
        m_yhat.observe(y_hat)
        m_lat.observe(time.perf_counter() - t0)
        return PredictResponse(prediction_id=pid, issued_at=req.origin, target_date=target,
                               horizon=lm.horizon, y_hat=round(y_hat, 6),
                               model_version=lm.label, feature_hash=fh)

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    return app


def _resolve_features(req: PredictRequest, lm: LoadedModel, table: pd.DataFrame | None) -> dict:
    if req.features is not None:
        missing = [c for c in lm.feature_cols if c not in req.features]
        if missing:
            raise HTTPException(422, f"missing features: {missing[:5]}{'...' if len(missing) > 5 else ''}")
        feats = {c: req.features[c] for c in lm.feature_cols}
    else:
        if table is None:
            raise HTTPException(422, "no feature table loaded; send the feature vector")
        t = pd.Timestamp(req.origin)
        if t not in table.index:
            raise HTTPException(404, f"no data for origin {req.origin}")
        row = table.loc[t, lm.feature_cols]
        feats = {c: (None if pd.isna(v) else float(v)) for c, v in row.items()}
    if feats.get("y_now") is None:
        raise HTTPException(422, "y_now (fill ratio on the origin day) is required")
    return feats


app = create_app() if os.environ.get("LAGGUARD_NO_AUTOAPP") != "1" else None
