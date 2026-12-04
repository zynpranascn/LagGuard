"""Train baselines and XGBoost, evaluate on the validation year, log and register (FR4-FR5).

Models (report 5.1, Table 26):
  persistence  y_hat(t+h) = y(t)
  ridge        linear model on the change y(t+h) - y(t)
  xgboost      gradient-boosted trees on the same change

Every run logs the dataset version (MD5, as stored by DVC), the Git commit and the
config file. For the main horizon the configured model is registered as a new version
of `reservoir` with alias `challenger`; if no champion exists yet and gate G2
(beats persistence) passes, it becomes the first `champion`. Later promotions go
through the full gate G1-G7 (controller/gate.py).

Usage:  uv run python -m src.models.train configs/yuvacik.yaml [--horizons 1 7 30]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from src.data.features import build_features, feature_columns
from src.data.split import chronological_split
from src.models.lineage import file_md5, git_commit, tracking_uri
from src.models.model import fit_forecaster

MODELS = ("ridge", "xgboost")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


def load_processed(cfg: dict) -> tuple[pd.DataFrame, Path]:
    path = Path(cfg["processed_dir"]) / f"{cfg['dataset']}.parquet"
    data = pd.read_parquet(path)
    return data[[c for c in data.columns if not c.endswith("__flag")]], path


def prepare(cfg: dict, data: pd.DataFrame, h: int):
    f = build_features(data, cfg, horizon=h)
    parts = chronological_split(f, {k: cfg["split"][k] for k in ("train", "val")})
    return parts["train"], parts["val"], feature_columns(f)


def _champion_exists(client: MlflowClient, name: str) -> bool:
    try:
        client.get_model_version_by_alias(name, "champion")
        return True
    except MlflowException:
        return False


def run(config_path: str, horizons: list[int]) -> pd.DataFrame:
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    mcfg = cfg["mlflow"]
    data, data_path = load_processed(cfg)
    data_md5 = file_md5(data_path)
    commit, dirty = git_commit()

    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(mcfg["experiment"])
    client = MlflowClient()
    lineage = {"data_md5": data_md5, "data_file": data_path.name,
               "git_commit": commit, "git_dirty": str(dirty)}

    rows = []
    for h in horizons:
        tr, va, cols = prepare(cfg, data, h)
        y_true = va["target"].to_numpy()
        base = metrics(y_true, va["y_now"].to_numpy())

        candidates = {"persistence": None}
        candidates.update({n: fit_forecaster(n, tr, cols, h, cfg["seed"]) for n in MODELS})
        for name, model in candidates.items():
            pred = va["y_now"].to_numpy() if model is None else model.predict(None, va)
            m = metrics(y_true, pred)
            m["mae_skill_vs_persistence"] = 1 - m["mae"] / base["mae"]
            register = model is not None and h == cfg["horizon"] and name == mcfg["register_model"]
            with mlflow.start_run(run_name=f"{name}-h{h}") as run_:
                mlflow.set_tags(lineage)
                mlflow.log_params({"model": name, "horizon": h, "n_train": len(tr),
                                   "n_val": len(va), "train": cfg["split"]["train"],
                                   "val": cfg["split"]["val"], "seed": cfg["seed"],
                                   "n_features": len(cols)})
                mlflow.log_metrics(m)
                mlflow.log_artifact(config_path, artifact_path="config")
                mlflow.log_artifact(cfg["schema"], artifact_path="config")
                if name == "xgboost":
                    imp = dict(zip(cols, model.regressor.feature_importances_.tolist()))
                    mlflow.log_dict(dict(sorted(imp.items(), key=lambda kv: -kv[1])),
                                    "feature_importance.json")
                if register:
                    info = mlflow.pyfunc.log_model(
                        name="model", python_model=model, code_paths=["src"],
                        signature=infer_signature(va[cols], pred),
                        input_example=va[cols].head(3),
                        registered_model_name=mcfg["model_name"],
                    )
                    _register(client, mcfg["model_name"], info.registered_model_version,
                              m, base, lineage, h)
            rows.append({"horizon": h, "model": name, **m,
                         "n_train": len(tr), "n_val": len(va), "run_id": run_.info.run_id})

    res = pd.DataFrame(rows)
    Path("outputs").mkdir(exist_ok=True)
    res.drop(columns="run_id").to_csv("outputs/baseline_results.csv", index=False)
    return res


def _register(client, name, version, m, base, lineage, h):
    version = str(version)
    for k, v in {**lineage, "horizon": h, "val_mae": round(m["mae"], 6),
                 "persistence_mae": round(base["mae"], 6)}.items():
        client.set_model_version_tag(name, version, k, str(v))
    client.set_registered_model_alias(name, "challenger", version)
    g2 = m["mae"] < base["mae"]
    client.set_model_version_tag(name, version, "gate_G2_beats_persistence", str(g2))
    if g2 and not _champion_exists(client, name):
        client.set_registered_model_alias(name, "champion", version)
        print(f"registered {name} v{version}: challenger -> first champion (G2 passed)")
    else:
        print(f"registered {name} v{version} as challenger (G2={'pass' if g2 else 'FAIL'}; "
              "promotion over an existing champion goes through the full gate)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 7, 30])
    a = ap.parse_args()
    r = run(a.config, a.horizons)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
        print(r.drop(columns="run_id").to_string(index=False))
