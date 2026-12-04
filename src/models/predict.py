"""Load a registered model by alias and forecast the fill ratio h days ahead.

Usage:  uv run python -m src.models.predict 2009-06-01 [--alias champion]
"""

from __future__ import annotations

import argparse
import json

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient

from src.data.features import build_features
from src.models.lineage import tracking_uri
from src.models.train import load_processed


def load_model(cfg: dict, alias: str = "champion"):
    mcfg = cfg["mlflow"]
    mlflow.set_tracking_uri(tracking_uri(cfg))
    uri = f"models:/{mcfg['model_name']}@{alias}"
    version = MlflowClient().get_model_version_by_alias(mcfg["model_name"], alias)
    return mlflow.pyfunc.load_model(uri), version


def forecast(origin: str, cfg: dict, alias: str = "champion") -> dict:
    model, mv = load_model(cfg, alias)
    data, _ = load_processed(cfg)
    h = int(mv.tags.get("horizon", cfg["horizon"]))
    f = build_features(data, cfg, horizon=h)
    t = pd.Timestamp(origin)
    if t not in f.index:
        raise KeyError(f"no data for origin date {origin}")
    pred = float(model.predict(f.loc[[t]])[0])
    actual = f.loc[t, "target"]
    return {"origin": str(t.date()), "target_date": str((t + pd.Timedelta(days=h)).date()),
            "horizon": h, "fill_ratio_forecast": round(pred, 4),
            "fill_ratio_actual": None if pd.isna(actual) else round(float(actual), 4),
            "model": f"{mv.name}@{alias}", "model_version": mv.version,
            "data_md5": mv.tags.get("data_md5")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("origin")
    ap.add_argument("--config", default="configs/yuvacik.yaml")
    ap.add_argument("--alias", default="champion")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    print(json.dumps(forecast(a.origin, cfg, a.alias), indent=2))
