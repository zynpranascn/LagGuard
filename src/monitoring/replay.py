"""Historical replay 2010-2023 under label delay (report 5.6, Section 8).

The replay walks forward in time. At each decision time t (weekly checks plus any
times the policy schedules):

  1. monitor  W_cur = [t - w_cur, t) against the seasonally matched reference of
              the current champion: D(t) (KS + PSI over features), PSI of the
              prediction stream, labelled MAE in W_cur (only labels with a(t) <= t)
  2. decide   the policy maps that state to NO-OP / RETRAIN
  3. retrain  expanding window over the labels visible at t; the last `eval_window`
              labelled days are held out (training targets end before them)
  4. forecast origins in [t, next decision time) with the (possibly new) champion

ADWIN (delta = 0.002) runs afterwards over the prediction stream (in time order)
and over the absolute-error stream (in label ARRIVAL order, i.e. as the system
would have seen it).

Usage:
  uv run python -m src.monitoring.replay configs/yuvacik.yaml --policy P0 P1 --delay 7
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.monitoring.drift import AdwinMonitor, feature_drift, psi
from src.monitoring.labels import LabelStore, arrival_dates, delay_label
from src.monitoring.policies import RETRAIN, Policy, make_policy
from src.monitoring.reference import seasonal_reference_mask

NOT_MONITORED = ("doy_sin", "doy_cos")  # calendar encodings: shift by design


@dataclass
class Champion:
    model: object
    version: int
    trained_at: pd.Timestamp
    train_start: pd.Timestamp
    train_end: pd.Timestamp       # last training origin (bounds the reference window)
    n_train: int
    mae_ref: float                # MAE on its held-out window (the 2009 year for v0)


@dataclass
class ReplayResult:
    predictions: pd.DataFrame
    checks: pd.DataFrame
    events: pd.DataFrame
    summary: dict = field(default_factory=dict)


def _mae(y, p) -> float:
    m = ~(np.isnan(y) | np.isnan(p))
    return float(np.mean(np.abs(y[m] - p[m]))) if m.any() else float("nan")


def retrain_split(f: pd.DataFrame, visible: pd.Series, start: pd.Timestamp, eval_window: int):
    """Expanding-window training set and held-out eval set from labels visible at t.

    eval = the last `eval_window` labelled forecasts (by origin). Counting labelled
    forecasts rather than calendar days keeps the eval set at full size under a
    random label delay, where recent labels arrive out of order.
    train = labelled forecasts whose TARGET date is before the eval set starts,
    so no training label overlaps the evaluation period.
    """
    lab = f.loc[visible & (f.index >= start) & f["target"].notna() & f["y_now"].notna()].sort_index()
    if lab.empty:
        return lab, lab
    ev = lab.tail(eval_window)
    tr = lab.loc[lab["target_date"] < ev.index.min()]
    return tr, ev


def run_replay(f: pd.DataFrame, cols: list[str], policy: Policy, fit: Callable,
               init_train: tuple[str, str], init_val: tuple[str, str],
               replay: tuple[str, str], delay="7", seed: int = 42,
               check_every: int = 7, w_cur: int = 90, eval_window: int = 30,
               tau_D: float = 0.2, psi_threshold: float = 0.2, alpha: float = 0.05,
               adwin_delta: float = 0.002, min_train: int = 365,
               log: Callable = print) -> ReplayResult:
    """`f`: feature frame indexed by origin date (build_features). `fit(train_df, seed)`
    returns a model with .predict(None, df). `seed` drives both the model and the
    random label delay, so different seeds give genuinely different replays."""
    t_wall = time.perf_counter()
    f = f.copy()
    f["arrival"] = arrival_dates(f["target_date"], delay, seed)
    store = LabelStore(f.rename(columns={"target": "y_true"})[["target_date", "y_true", "arrival"]])
    monitored = [c for c in cols if c not in NOT_MONITORED]

    r0, r1 = pd.Timestamp(replay[0]), pd.Timestamp(replay[1])
    s0, s1 = pd.Timestamp(init_train[0]), pd.Timestamp(init_train[1])
    in_replay = (f.index >= r0) & (f.index <= r1) & (f["target_date"] <= r1)

    # initial champion v0: trained on the training years, MAE_ref on the validation year
    tr0 = f.loc[(f.index >= s0) & (f["target_date"] <= s1) & f["target"].notna() & f["y_now"].notna()]
    m0 = fit(tr0, seed)
    v0, v1 = pd.Timestamp(init_val[0]), pd.Timestamp(init_val[1])
    va = f.loc[(f.index >= v0) & (f.index <= v1) & (f["target_date"] <= v1)
               & f["target"].notna() & f["y_now"].notna()]
    champ = Champion(m0, 0, s1, s0, tr0.index.max(), len(tr0),
                     _mae(va["target"].to_numpy(), m0.predict(None, va)))

    pred = pd.Series(np.nan, index=f.index)
    version = pd.Series(np.nan, index=f.index)

    def forecast(a, b):
        idx = (f.index >= a) & (f.index < b)
        if idx.any():
            pred[idx] = champ.model.predict(None, f.loc[idx])
            version[idx] = champ.version

    times = set(pd.date_range(r0, r1, freq=f"{check_every}D"))
    times |= set(policy.extra_times(r0, r1))
    times = sorted(times) + [r1 + pd.Timedelta(days=1)]
    forecast(r0 - pd.Timedelta(days=w_cur), r0)       # warm-up so W_cur is full at the first check

    checks, events = [], []
    last_retrain = r0
    for i, t in enumerate(times[:-1]):
        # ---- 1. monitor ----
        cur = f.loc[(f.index >= t - pd.Timedelta(days=w_cur)) & (f.index < t)]
        ref_mask = seasonal_reference_mask(f.index, t, w_cur, champ.train_start, champ.train_end)
        ref = f.loc[ref_mask.to_numpy()]
        dr = feature_drift(ref, cur, monitored, alpha, psi_threshold)
        psi_pred = psi(champ.model.predict(None, ref), pred.loc[cur.index].to_numpy()) if len(ref) else np.nan
        y_vis = store.y_true_asof(t).loc[cur.index].to_numpy()
        n_lab = int((~np.isnan(y_vis)).sum())
        mae_cur = _mae(y_vis, pred.loc[cur.index].to_numpy())
        state = {"D": dr.D, "psi_pred": psi_pred, "mae_cur": mae_cur, "n_lab": n_lab,
                 "coverage": store.coverage(t, t - pd.Timedelta(days=w_cur)),
                 "mae_ref": champ.mae_ref, "last_retrain": last_retrain, "champion": champ.version}
        high = bool(dr.D >= tau_D or (not np.isnan(psi_pred) and psi_pred > psi_threshold))

        # ---- 2. decide ----
        action = policy.decide(t, state)
        checks.append({"t": t, "D": dr.D, "n_flagged": len(dr.flagged), "m": dr.m,
                       "flagged": ",".join(dr.flagged), "psi_pred": psi_pred, "high_drift": high,
                       "n_ref": len(ref), "n_lab": n_lab, "coverage": state["coverage"],
                       "mae_cur": mae_cur, "mae_ref": champ.mae_ref,
                       "champion": champ.version, "action": action})

        # ---- 3. retrain ----
        if action == RETRAIN:
            tr, ev = retrain_split(f, store.visible(t), s0, eval_window)
            if len(tr) < min_train or len(ev) < eval_window:
                events.append({"t": t, "event": "retrain_skipped", "n_train": len(tr)})
                forecast(t, times[i + 1])
                continue
            assert (tr["arrival"] <= t).all() and (ev["arrival"] <= t).all(), "label leak"
            t_fit = time.perf_counter()
            new = fit(tr, seed)
            fit_s = time.perf_counter() - t_fit
            y_ev = ev["target"].to_numpy()
            mae_new, mae_old = _mae(y_ev, new.predict(None, ev)), _mae(y_ev, champ.model.predict(None, ev))
            promoted = not policy.gated               # P1: promoted without a gate
            events.append({"t": t, "event": "retrain", "new_version": champ.version + 1,
                           "n_train": len(tr), "train_end": tr["target_date"].max(),
                           "eval_start": ev.index.min(), "eval_end": ev.index.max(),
                           "mae_new": mae_new, "mae_old": mae_old, "promoted": promoted,
                           "fit_seconds": fit_s})
            if promoted:
                champ = Champion(new, champ.version + 1, t, s0, tr.index.max(),
                                 len(tr), mae_new)
            last_retrain = t

        # ---- 4. forecast until the next decision ----
        forecast(t, times[i + 1])
        if i % 100 == 0:
            log(f"  {policy.name} {t.date()}  D={dr.D:.2f}  psi_pred={psi_pred:.3f}  "
                f"champion=v{champ.version}")

    preds = pd.DataFrame({"target_date": f["target_date"], "arrival": f["arrival"],
                          "y_true": f["target"], "y_pred": pred, "model_version": version}
                         ).loc[in_replay]
    preds.index.name = "origin"
    checks = pd.DataFrame(checks)
    events = pd.DataFrame(events, columns=["t", "event", "new_version", "n_train", "train_end",
                                           "eval_start", "eval_end", "mae_new", "mae_old",
                                           "promoted", "fit_seconds"])

    # ---- ADWIN, post hoc on the two streams ----
    ad_pred, ad_err = AdwinMonitor(adwin_delta), AdwinMonitor(adwin_delta)
    for t, v in preds["y_pred"].items():
        ad_pred.update(t, v)
    err = preds.assign(e=(preds["y_pred"] - preds["y_true"]).abs()).sort_values("arrival", kind="mergesort")
    for a, v in zip(err["arrival"], err["e"]):
        ad_err.update(a, v)
    adwin = pd.DataFrame([{"t": d, "event": kind} for kind, mon in
                          (("adwin_pred", ad_pred), ("adwin_error", ad_err)) for d in mon.detections],
                         columns=["t", "event"])
    events = pd.concat([events, adwin], ignore_index=True) if len(adwin) else events

    e = (preds["y_pred"] - preds["y_true"]).to_numpy()
    yr = preds.groupby(preds.index.year).apply(
        lambda g: float(np.mean(np.abs(g["y_pred"] - g["y_true"]))))
    early = checks["t"] < pd.Timestamp("2012-01-01")
    summary = {
        "policy": policy.name, "delay": delay_label(delay), "seed": seed,
        "n_forecasts": len(preds), "mae": float(np.nanmean(np.abs(e))),
        "rmse": float(np.sqrt(np.nanmean(e ** 2))),
        "mae_by_year": {int(k): round(v, 6) for k, v in yr.items()},
        "n_checks": len(checks), "n_retrains": int((events["event"] == "retrain").sum()),
        "high_drift_checks": int(checks["high_drift"].sum()),
        "false_alarm_rate_2010_2011": float(checks.loc[early, "high_drift"].mean()),
        "adwin_pred_detections": len(ad_pred.detections),
        "adwin_error_detections": len(ad_err.detections),
        "mae_ref_v0": float(checks["mae_ref"].iloc[0]),
        "fit_seconds_total": float(events["fit_seconds"].fillna(0).sum()),
        "wall_seconds": time.perf_counter() - t_wall,
    }
    return ReplayResult(preds, checks, events, summary)


# ---------------------------------------------------------------- CLI

def _yuvacik_inputs(cfg: dict):
    from src.data.features import build_features, feature_columns
    from src.models.model import fit_forecaster
    from src.models.train import load_processed

    data, path = load_processed(cfg)
    h = cfg["horizon"]
    f = build_features(data, cfg, horizon=h)
    cols = feature_columns(f)
    def fit(tr, seed):
        return fit_forecaster("xgboost", tr, cols, h, seed)
    return f, cols, fit, path


def save(res: ReplayResult, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    res.predictions.to_parquet(out / "predictions.parquet")
    res.checks.to_csv(out / "checks.csv", index=False)
    res.events.to_csv(out / "events.csv", index=False)
    (out / "summary.json").write_text(json.dumps(res.summary, indent=2, default=str))


def _log_mlflow(cfg, res: ReplayResult, out: Path, data_path):
    import mlflow

    from src.models.lineage import file_md5, git_commit, tracking_uri
    commit, dirty = git_commit()
    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(f"{cfg['dataset']}-replay")
    s = res.summary
    with mlflow.start_run(run_name=f"{s['policy']}-{s['delay']}-s{s['seed']}"):
        mlflow.set_tags({"data_md5": file_md5(data_path), "git_commit": commit,
                         "git_dirty": str(dirty)})
        mlflow.log_params({"policy": s["policy"], "delay": s["delay"], "seed": s["seed"],
                           "horizon": cfg["horizon"], **cfg["monitoring"]})
        mlflow.log_metrics({k: v for k, v in s.items() if isinstance(v, (int, float))
                            and not isinstance(v, bool) and k != "seed"})
        mlflow.log_artifacts(str(out), artifact_path="replay")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--policy", nargs="+", default=["P0", "P1"])
    ap.add_argument("--delay", nargs="+", default=["7"], help="7, 30 or u1-30")
    ap.add_argument("--seed", nargs="+", type=int, default=None)
    ap.add_argument("--out", default="outputs/replay")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    f, cols, fit, data_path = _yuvacik_inputs(cfg)
    mon, rt, lg = cfg["monitoring"], cfg["retraining"], cfg["lagguard"]
    for p in a.policy:
        for d in a.delay:
            for s in a.seed or [cfg["seed"]]:
                print(f"replay {p} {delay_label(d)} seed={s}")
                res = run_replay(f, cols, make_policy(p, cfg.get("policies", {})), fit,
                                 cfg["split"]["train"], cfg["split"]["val"], cfg["split"]["replay"],
                                 delay=d, seed=s, check_every=mon["check_every"],
                                 w_cur=mon["w_cur"], eval_window=rt["eval_window"],
                                 tau_D=lg["tau_D"])
                out = Path(a.out) / f"{p}_{delay_label(d)}_s{s}"
                save(res, out)
                if not a.no_mlflow:
                    try:
                        _log_mlflow(cfg, res, out, data_path)
                    except Exception as exc:  # replay results stay on disk either way
                        print(f"  MLflow logging skipped: {exc}")
                print(json.dumps({k: v for k, v in res.summary.items() if k != "mae_by_year"},
                                 default=str))


if __name__ == "__main__":
    main()
