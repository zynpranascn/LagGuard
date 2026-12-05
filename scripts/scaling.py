"""Scaling with data volume (report 8.7, PR4): training cost for 1, 3, 5, 10, 17 years.

For each training-window length N (ending 2022-12-31) the script times the
compute steps of the training DAG: feature building and fitting ridge + XGBoost
for h = 1, 7, 30 (as in src.models.train), plus prediction on the 2023 rows.
MLflow logging is left out (constant per run, measured in the full DAG). Each
setting is repeated `--repeats` times; the median is reported. N = 3 is the
window used by the measured DAG run (50.5 s), so

    estimated DAG time(N) = 50.5 s + compute(N) - compute(3)

Usage:  PYTHONPATH=. uv run python scripts/scaling.py configs/yuvacik.yaml --out outputs/infra/scaling.csv
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml

from src.data.features import build_features, feature_columns
from src.data.split import chronological_split
from src.models.model import fit_forecaster
from src.models.train import load_processed

END = "2022-12-31"
VAL = ["2023-01-01", "2023-03-29"]


def one(cfg: dict, data: pd.DataFrame, years: int) -> dict:
    c = copy.deepcopy(cfg)
    start = f"{int(END[:4]) - years + 1}-01-01"
    c["split"] = {**c["split"], "train": [start, END], "val": VAL}
    t0 = time.perf_counter()
    t_feat = t_fit = t_pred = 0.0
    n_train = 0
    for h in (1, 7, 30):
        a = time.perf_counter()
        f = build_features(data, c, horizon=h)
        parts = chronological_split(f, {k: c["split"][k] for k in ("train", "val")})
        tr, va, cols = parts["train"], parts["val"], feature_columns(f)
        b = time.perf_counter()
        models = [fit_forecaster(n, tr, cols, h, c["seed"]) for n in ("ridge", "xgboost")]
        d = time.perf_counter()
        for m in models:
            m.predict(None, va)
        e = time.perf_counter()
        t_feat, t_fit, t_pred = t_feat + b - a, t_fit + d - b, t_pred + e - d
        n_train = max(n_train, len(tr))
    return {"years": years, "train_start": start, "n_train_rows": n_train,
            "features_s": t_feat, "fit_s": t_fit, "predict_s": t_pred,
            "compute_s": time.perf_counter() - t0,
            "rss_mb": psutil.Process(os.getpid()).memory_info().rss / 2**20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--years", nargs="+", type=int, default=[1, 3, 5, 10, 17])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dag-seconds", type=float, default=None,
                    help="measured DAG time for the 3-year window (default: outputs/pipeline_duration.json)")
    ap.add_argument("--out", default="outputs/infra/scaling.csv")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    data, _ = load_processed(cfg)
    first = pd.Timestamp(data["date"].min())
    rows = []
    for y in a.years:
        if pd.Timestamp(f"{int(END[:4]) - y + 1}-01-01") < first.normalize() - pd.Timedelta(days=1):
            print(f"skip {y} years: data start {first.date()}")
            continue
        for r in range(a.repeats):
            res = one(cfg, data, y)
            rows.append({**res, "repeat": r})
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                              for k, v in res.items()}), flush=True)
    df = pd.DataFrame(rows)
    med = df.groupby(["years", "train_start", "n_train_rows"], as_index=False)[
        ["features_s", "fit_s", "predict_s", "compute_s", "rss_mb"]].median()
    dag = a.dag_seconds
    if dag is None and Path("outputs/pipeline_duration.json").exists():
        dag = json.loads(Path("outputs/pipeline_duration.json").read_text())["total_seconds"]
    if dag is not None and 3 in set(med["years"]):
        base = float(med.loc[med["years"] == 3, "compute_s"].iloc[0])
        med["est_dag_s"] = dag + med["compute_s"] - base
    med["rows_per_s_fit"] = med["n_train_rows"] / med["fit_s"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    med.round(3).to_csv(a.out, index=False)
    print(med.round(3).to_string(index=False))
    slope = np.polyfit(med["n_train_rows"], med["compute_s"], 1)
    print(f"linear fit: compute_s = {slope[0] * 1000:.3f} ms/row * rows + {slope[1]:.2f} s")


if __name__ == "__main__":
    main()
