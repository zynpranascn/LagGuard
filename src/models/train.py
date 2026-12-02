"""Train baselines and XGBoost, evaluate on the validation year, log to MLflow (FR6, FR7).

Models (report Table 26):
  persistence  y_hat(t+h) = y(t)
  ridge        linear model on the change y(t+h) - y(t)
  xgboost      gradient-boosted trees on the same change

Usage:  uv run python -m src.models.train configs/yuvacik.yaml [--horizons 1 7 30]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.data.features import build_features, feature_columns
from src.data.split import chronological_split


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


def make_models(seed: int) -> dict:
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)),
        "xgboost": XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.03,
                                subsample=0.8, colsample_bytree=0.8, random_state=seed,
                                n_jobs=4),
    }


def run(config_path: str, horizons: list[int]) -> pd.DataFrame:
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    data = pd.read_parquet(Path(cfg["processed_dir"]) / f"{cfg['dataset']}.parquet")
    data = data[[c for c in data.columns if not c.endswith("__flag")]]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(f"{cfg['dataset']}-baselines")

    rows = []
    for h in horizons:
        f = build_features(data, cfg, horizon=h)
        parts = chronological_split(f, {k: cfg["split"][k] for k in ("train", "val")})
        tr, va = parts["train"], parts["val"]
        cols = feature_columns(f)
        y_true = va["target"].to_numpy()

        preds = {"persistence": va["y_now"].to_numpy()}
        fitted = {}
        for name, model in make_models(cfg["seed"]).items():
            model.fit(tr[cols], tr["delta"])
            preds[name] = va["y_now"].to_numpy() + model.predict(va[cols])
            fitted[name] = model

        base = metrics(y_true, preds["persistence"])
        for name, p in preds.items():
            m = metrics(y_true, np.clip(p, 0, 1))
            m["mae_skill_vs_persistence"] = 1 - m["mae"] / base["mae"]
            with mlflow.start_run(run_name=f"{name}-h{h}"):
                mlflow.log_params({"model": name, "horizon": h, "n_train": len(tr),
                                   "n_val": len(va), "train": cfg["split"]["train"],
                                   "val": cfg["split"]["val"], "seed": cfg["seed"]})
                mlflow.log_metrics(m)
                if name == "xgboost":
                    imp = dict(zip(cols, fitted[name].feature_importances_.tolist()))
                    mlflow.log_dict(imp, "feature_importance.json")
            rows.append({"horizon": h, "model": name, **m, "n_train": len(tr), "n_val": len(va)})

    res = pd.DataFrame(rows)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    res.to_csv(out / "baseline_results.csv", index=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 7, 30])
    a = ap.parse_args()
    r = run(a.config, a.horizons)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
        print(r.to_string(index=False))
    print(json.dumps({"saved": "outputs/baseline_results.csv"}))
