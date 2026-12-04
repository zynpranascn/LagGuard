"""PR1: train the registered model type N times with the same code, data and seed;
the coefficient of variation of validation MAE must be below 1% (report Table 2/27).

Usage:  uv run python -m src.models.reproducibility configs/yuvacik.yaml --runs 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import yaml

from src.models.lineage import file_md5, git_commit, tracking_uri
from src.models.model import fit_forecaster
from src.models.train import load_processed, metrics, prepare


def run(config_path: str, runs: int) -> dict:
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    data, path = load_processed(cfg)
    h, name = cfg["horizon"], cfg["mlflow"]["register_model"]
    tr, va, cols = prepare(cfg, data, h)
    maes = []
    for _ in range(runs):
        model = fit_forecaster(name, tr, cols, h, cfg["seed"])
        maes.append(metrics(va["target"].to_numpy(), model.predict(None, va))["mae"])
    maes = np.array(maes)
    cv = float(maes.std(ddof=1) / maes.mean()) if runs > 1 else 0.0
    res = {"model": name, "horizon": h, "runs": runs, "seed": cfg["seed"],
           "mae": maes.round(6).tolist(), "mae_mean": float(maes.mean()),
           "cv": cv, "pr1_pass": cv < 0.01, "data_md5": file_md5(path),
           "git_commit": git_commit()[0]}

    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"reproducibility-{name}-h{h}"):
        mlflow.set_tags({"data_md5": res["data_md5"], "git_commit": res["git_commit"]})
        mlflow.log_params({"model": name, "horizon": h, "runs": runs, "seed": cfg["seed"]})
        mlflow.log_metrics({"mae_mean": res["mae_mean"], "mae_cv": cv})
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/reproducibility.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    print(json.dumps(run(a.config, a.runs), indent=2))
