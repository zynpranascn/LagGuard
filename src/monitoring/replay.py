"""Historical replay 2010-2023 under label delay (report 5.4-5.7, Section 8).

The replay walks forward in time. At each decision time t (weekly checks plus any
times the policy schedules):

  1. monitor  W_cur = [t - w_cur, t) against the seasonally matched reference of
              the current champion: D(t) (KS + PSI over features), PSI of the
              prediction stream; labelled errors (only labels with a(t) <= t),
              label coverage and MAE_ref
  2. decide   the policy maps that state to NO-OP / WATCH / RETRAIN / ESCALATE
  3. retrain  RETRAIN or ESCALATE (simulated operator approves): expanding window
              over the labels visible at t; the last `eval_window` labelled
              forecasts are held out; gated policies apply G1-G6 before promotion
  4. forecast origins in [t, next decision time) with the (possibly new) champion

MAE_ref (Eq. 8) is the MAE of out-of-sample forecasts in the same calendar window of
earlier years whose labels have arrived by t (the 2009 validation forecasts of v0,
then the replay's own forecasts). In-sample errors on the champion's training rows
would be optimistic and make every routine check look like a degradation.

Datasets without a seasonal cycle in the training data (Electricity: two months of
initial training) set `monitoring.reference: training_window` (W_ref = the
champion's training rows) and `monitoring.mae_ref: before_window` (MAE_ref = error
of the labelled out-of-sample forecasts issued before W_cur).

ADWIN (delta = 0.002) runs afterwards over the prediction stream (in time order)
and over the absolute-error stream (in label ARRIVAL order).

Usage:
  uv run python -m src.monitoring.replay configs/yuvacik.yaml --policy P0 P3 --delay 7 30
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

from src.controller.gate import evaluate_gate
from src.controller.lagguard import LagGuardInputs
from src.monitoring.drift import AdwinMonitor, feature_drift, psi
from src.monitoring.labels import LabelStore, arrival_dates, delay_label
from src.monitoring.policies import ESCALATE, RETRAIN, WATCH, Policy, make_policy
from src.monitoring.reference import seasonal_reference_mask

NOT_MONITORED = ("doy_sin", "doy_cos")  # calendar encodings: shift by design
YEAR = pd.DateOffset(years=1)
NEVER = pd.Timestamp("2200-01-01")     # arrival date of a label that never comes


@dataclass
class Champion:
    model: object
    version: int
    trained_at: pd.Timestamp
    train_start: pd.Timestamp
    train_end: pd.Timestamp       # last training origin (bounds the reference window)
    n_train: int
    ref_pred: np.ndarray | None = None   # cached predictions on W_ref (training window)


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


def monitor(f: pd.DataFrame, t: pd.Timestamp, w_cur: int, champ: Champion, pred: pd.Series,
            monitored: list[str], alpha: float = 0.05, psi_threshold: float = 0.2,
            reference: str = "same_calendar_period", ks_step: int = 1):
    """D(t) over features and PSI of the prediction stream for W_cur = [t - w_cur, t)."""
    cur = f.loc[(f.index >= t - pd.Timedelta(days=w_cur)) & (f.index < t)]
    if reference == "training_window":
        ref = f.loc[(f.index >= champ.train_start) & (f.index <= champ.train_end)]
        if champ.ref_pred is None and len(ref):
            champ.ref_pred = champ.model.predict(None, ref)
        ref_pred = champ.ref_pred
    elif reference == "same_calendar_period":
        ref = f.loc[seasonal_reference_mask(f.index, t, w_cur, champ.train_start,
                                            champ.train_end).to_numpy()]
        ref_pred = champ.model.predict(None, ref) if len(ref) else None
    else:
        raise ValueError(f"unknown reference {reference!r}")
    dr = feature_drift(ref.sort_index(), cur, monitored, alpha, psi_threshold, ks_step=ks_step)
    p_cur = pred.loc[cur.index].dropna().to_numpy()
    psi_pred = psi(ref_pred, p_cur) if len(ref) and len(p_cur) else np.nan
    return dr, float(psi_pred), len(ref)


def seasonal_window_mask(index: pd.DatetimeIndex, t: pd.Timestamp, w_cur: int,
                         first: pd.Timestamp) -> np.ndarray:
    """Origins in the same calendar window as [t - w_cur, t) in every earlier year >= first."""
    start, end = t - pd.Timedelta(days=w_cur), t
    m = np.zeros(len(index), bool)
    k = 1
    while end - k * YEAR > first:
        m |= (index >= start - k * YEAR) & (index < end - k * YEAR)
        k += 1
    return m


def run_replay(f: pd.DataFrame, cols: list[str], policy: Policy, fit: Callable,
               init_train: tuple[str, str], init_val: tuple[str, str],
               replay: tuple[str, str], delay="7", seed: int = 42,
               check_every: int = 7, w_cur: int = 90, eval_window: int = 30,
               tau_D: float = 0.2, tau_P: float = 0.2, psi_threshold: float = 0.2,
               alpha: float = 0.05, adwin_delta: float = 0.002, min_train: int = 365,
               epsilon: float = 0.02, block: int = 7, lineage: dict | None = None,
               label_outage=None, reference: str = "same_calendar_period",
               mae_ref_mode: str = "same_calendar_period",
               not_monitored: tuple | list = NOT_MONITORED,
               stable_period: tuple | list | None = ("2010-01-01", "2011-12-31"),
               ks_step: int = 1, sanity_window: int | None = None,
               log: Callable = print) -> ReplayResult:
    """`f`: feature frame indexed by origin date (build_features). `fit(train_df, seed)`
    returns a model with .predict(None, df). `seed` drives both the model and the
    random label delay, so different seeds give genuinely different replays.
    `tau_D`, `tau_P` only label checks as high-drift for reporting; the policy
    applies its own (identical, from config) thresholds. `label_outage`: labels of
    targets on or after this date never arrive (scenario S5)."""
    t_wall = time.perf_counter()
    f = f.copy()
    f["arrival"] = arrival_dates(f["target_date"], delay, seed)
    if label_outage is not None:
        f.loc[f["target_date"] >= pd.Timestamp(label_outage), "arrival"] = NEVER
    store = LabelStore(f.rename(columns={"target": "y_true"})[["target_date", "y_true", "arrival"]])
    monitored = [c for c in cols if c not in not_monitored]
    lineage = lineage or {}

    r0, r1 = pd.Timestamp(replay[0]), pd.Timestamp(replay[1])
    s0, s1 = pd.Timestamp(init_train[0]), pd.Timestamp(init_train[1])
    v0 = pd.Timestamp(init_val[0])
    in_replay = (f.index >= r0) & (f.index <= r1) & (f["target_date"] <= r1)

    tr0 = f.loc[(f.index >= s0) & (f["target_date"] <= s1) & f["target"].notna() & f["y_now"].notna()]
    champ = Champion(fit(tr0, seed), 0, s1, s0, tr0.index.max(), len(tr0))

    pred = pd.Series(np.nan, index=f.index)
    version = pd.Series(np.nan, index=f.index)
    y = f["target"].to_numpy()
    arrival = f["arrival"].to_numpy()
    idx = f.index

    def forecast(a, b):
        m = (idx >= a) & (idx < b)
        if m.any():
            pred[m] = champ.model.predict(None, f.loc[m])
            version[m] = champ.version

    times = set(pd.date_range(r0, r1, freq=f"{check_every}D"))
    times |= set(policy.extra_times(r0, r1))
    times = sorted(times) + [r1 + pd.Timedelta(days=1)]
    forecast(v0, r0)        # validation year (out-of-sample for v0) + warm-up of W_cur

    checks, events, retrains = [], [], []
    last_retrain = champ.trained_at
    for i, t in enumerate(times[:-1]):
        # ---- 1. monitor (only what is known at t) ----
        dr, psi_pred, n_ref = monitor(f, t, w_cur, champ, pred, monitored, alpha, psi_threshold,
                                      reference, ks_step)
        abs_err = np.abs(pred.to_numpy() - y)
        known = (arrival <= np.datetime64(t)) & ~np.isnan(abs_err)
        if mae_ref_mode == "before_window":
            ref_m = (idx >= v0) & (idx < t - pd.Timedelta(days=w_cur)) & known
        else:
            ref_m = seasonal_window_mask(idx, t, w_cur, v0) & known
        mae_ref = float(abs_err[ref_m].mean()) if ref_m.any() else float("nan")

        def errors_since(s, _t=t, _e=abs_err, _k=known):
            return _e[_k & (idx >= s) & (idx < _t)]

        def coverage_since(s, _t=t):
            return store.coverage(_t, s)

        x = LagGuardInputs(t, last_retrain, dr.D, psi_pred, mae_ref, errors_since, coverage_since)
        high = bool(dr.D >= tau_D or (np.isfinite(psi_pred) and psi_pred > tau_P))
        e_cur = errors_since(t - pd.Timedelta(days=w_cur))

        # ---- 2. decide ----
        dec = policy.decide(x)
        checks.append({"t": t, "D": dr.D, "n_flagged": len(dr.flagged), "m": dr.m,
                       "flagged": ",".join(dr.flagged), "psi_pred": psi_pred, "high_drift": high,
                       "n_ref": n_ref, "n_lab": len(e_cur),
                       "mae_cur": float(e_cur.mean()) if len(e_cur) else np.nan,
                       "mae_ref": mae_ref, "champion": champ.version,
                       "action": dec.action, "reason": dec.reason,
                       **{k: v for k, v in dec.info.items() if k != "t_watch"},
                       "t_watch": dec.info.get("t_watch"),
                       **{f"psi__{c}": v for c, v in dr.table["psi"].items()}})

        # ---- 3. retrain (ESCALATE: the simulated operator approves) ----
        if dec.action in (RETRAIN, ESCALATE):
            tr, ev = retrain_split(f, store.visible(t), s0, eval_window)
            if len(tr) < min_train or len(ev) < eval_window:
                events.append({"t": t, "event": "retrain_skipped", "action": dec.action,
                               "n_train": len(tr)})
            else:
                assert (tr["arrival"] <= t).all() and (ev["arrival"] <= t).all(), "label leak"
                t_fit = time.perf_counter()
                new = fit(tr, seed)
                fit_s = time.perf_counter() - t_fit
                t_gate = time.perf_counter()
                sanity = None
                if sanity_window and policy.gated:          # G6b: backtest of the procedure
                    tr_l, ev_l = retrain_split(f, store.visible(t), s0, sanity_window)
                    if len(tr_l) >= min_train and len(ev_l) == sanity_window:
                        sanity = (fit(tr_l, seed), ev_l)
                gate = evaluate_gate(new, champ.model, ev, schema_ok=True, lineage=lineage,
                                     refit=(lambda _tr=tr: fit(_tr, seed)) if policy.gated else None,
                                     epsilon=epsilon, block=block, seed=seed, sanity=sanity)
                gate_s = time.perf_counter() - t_gate
                promoted = gate.passed if policy.gated else True
                events.append({"t": t, "event": "retrain", "action": dec.action,
                               "reason": dec.reason, "new_version": champ.version + 1,
                               "n_train": len(tr), "train_end": tr["target_date"].max(),
                               "eval_start": ev.index.min(), "eval_end": ev.index.max(),
                               "mae_new": gate.details["mae_challenger"],
                               "mae_old": gate.details["mae_champion"],
                               "gate_passed": gate.passed, "gate_failed": ",".join(gate.failed),
                               "g6_ci_hi": gate.details["diff_ci_hi"],
                               "g6b_mae_shadow": gate.details.get("mae_shadow_long"),
                               "g6b_mae_champion": gate.details.get("mae_champion_long"),
                               "promoted": promoted, "fit_seconds": fit_s,
                               "gate_seconds": gate_s})
                retrains.append((t, champ.model, new, promoted))
                if promoted:
                    champ = Champion(new, champ.version + 1, t, s0, tr.index.max(), len(tr))
            last_retrain = t                         # cooldown after every retraining

        # ---- 4. forecast until the next decision ----
        forecast(t, times[i + 1])
        if i % 100 == 0:
            log(f"  {policy.name} {t.date()}  D={dr.D:.2f}  psi_pred={psi_pred:.3f}  "
                f"action={dec.action}  champion=v{champ.version}")

    preds = pd.DataFrame({"target_date": f["target_date"], "arrival": f["arrival"],
                          "y_true": f["target"], "y_pred": pred, "model_version": version}
                         ).loc[in_replay]
    preds.index.name = "origin"
    checks = pd.DataFrame(checks)
    events = pd.DataFrame(events, columns=[
        "t", "event", "action", "reason", "new_version", "n_train", "train_end", "eval_start",
        "eval_end", "mae_new", "mae_old", "gate_passed", "gate_failed", "g6_ci_hi", "promoted",
        "fit_seconds", "gate_seconds", "improved_next90", "unnecessary"])

    # ---- unnecessary retrainings (Table 23): rejected, or no MAE gain on the next 90 days
    events["improved_next90"] = events["improved_next90"].astype(object)
    events["unnecessary"] = events["unnecessary"].astype(object)
    rt_rows = events.index[events["event"] == "retrain"]
    for row, (t, old, new, promoted) in zip(rt_rows, retrains):
        nxt = f.loc[(idx >= t) & (idx < t + pd.Timedelta(days=90)) & in_replay & f["target"].notna()]
        improved = bool(len(nxt)) and _mae(nxt["target"].to_numpy(), new.predict(None, nxt)) < \
            _mae(nxt["target"].to_numpy(), old.predict(None, nxt))
        events.at[row, "improved_next90"] = bool(improved)
        events.at[row, "unnecessary"] = bool((not promoted) or (not improved))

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
    if stable_period:
        early = (checks["t"] >= pd.Timestamp(stable_period[0])) & \
            (checks["t"] <= pd.Timestamp(stable_period[1]))
    else:
        early = pd.Series(False, index=checks.index)
    rt = events[events["event"] == "retrain"]
    summary = {
        "policy": policy.name, "delay": delay_label(delay), "seed": seed,
        "n_forecasts": len(preds), "mae": float(np.nanmean(np.abs(e))),
        "rmse": float(np.sqrt(np.nanmean(e ** 2))),
        "mae_by_year": {int(k): round(v, 6) for k, v in yr.items()},
        "n_checks": len(checks), "n_retrains": len(rt),
        "n_promoted": int(rt["promoted"].astype(bool).sum()),
        "n_unnecessary": int(rt["unnecessary"].astype(bool).sum()),
        "n_escalations": int((checks["action"] == ESCALATE).sum()),
        "n_watch_checks": int((checks["action"] == WATCH).sum()),
        "high_drift_checks": int(checks["high_drift"].sum()),
        "false_alarm_rate_2010_2011": float(checks.loc[early, "high_drift"].mean())
        if early.any() else float("nan"),
        "adwin_pred_detections": len(ad_pred.detections),
        "adwin_error_detections": len(ad_err.detections),
        "fit_seconds_total": float(rt["fit_seconds"].fillna(0).sum()),
        "gate_seconds_total": float(rt["gate_seconds"].fillna(0).sum()),
        "wall_seconds": time.perf_counter() - t_wall,
    }
    return ReplayResult(preds, checks, events, summary)


# ---------------------------------------------------------------- CLI

def _inputs(cfg: dict, scenario: str | None = None, scenario_start=None):
    """Feature frame, columns, fit function and data path for the configured dataset."""
    if cfg["dataset"] == "electricity":
        if scenario and scenario != "S0":
            raise ValueError("drift scenarios are defined for the reservoir data only")
        from src.data.electricity import load
        from src.models.classifier import fit_classifier
        f, cols, path = load(cfg)

        def fit(tr, seed):
            return fit_classifier(tr, cols, seed)
        return f, cols, fit, path
    return _yuvacik_inputs(cfg, scenario, scenario_start)


def replay_kwargs(cfg: dict) -> dict:
    """Dataset-specific replay settings from the config (defaults = reservoir)."""
    mon, rt = cfg["monitoring"], cfg["retraining"]
    return {"reference": mon.get("reference", "same_calendar_period"),
            "mae_ref_mode": mon.get("mae_ref", "same_calendar_period"),
            "not_monitored": tuple(mon.get("not_monitored", NOT_MONITORED)),
            "stable_period": mon.get("stable_period", ("2010-01-01", "2011-12-31")),
            "min_train": rt.get("min_train", 365),
            "ks_step": mon.get("ks_step", 1),
            "sanity_window": rt.get("sanity_window"),
            "block": cfg.get("bootstrap_block", cfg["horizon"])}


def _yuvacik_inputs(cfg: dict, scenario: str | None = None, scenario_start=None):
    from src.data.features import build_features, feature_columns
    from src.models.model import fit_forecaster
    from src.models.train import load_processed

    data, path = load_processed(cfg)
    if scenario and scenario != "S0":
        from src.monitoring.scenarios import inject
        data = inject(data, scenario, scenario_start)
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


def _mlflow_up(uri: str) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def _log_mlflow(cfg, res: ReplayResult, out: Path, lineage: dict, experiment: str = "replay",
                tag: str = ""):
    import mlflow

    from src.models.lineage import tracking_uri
    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(f"{cfg['dataset']}-{experiment}")
    s = res.summary
    name = f"{s['policy']}-{s['delay']}-s{s['seed']}" + (f"-{tag}" if tag else "")
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({**lineage, "tag": tag})
        mlflow.log_params({"policy": s["policy"], "delay": s["delay"], "seed": s["seed"],
                           "horizon": cfg["horizon"], **cfg["monitoring"],
                           **{f"lg_{k}": v for k, v in cfg["lagguard"].items()},
                           **{f"rt_{k}": v for k, v in cfg["retraining"].items()},
                           "replay_window": "/".join(str(x) for x in cfg["split"]["replay"])})
        mlflow.log_metrics({k: v for k, v in s.items() if isinstance(v, (int, float))
                            and not isinstance(v, bool) and k != "seed"})
        mlflow.log_artifacts(str(out), artifact_path="replay")


def apply_override(cfg: dict, kv: str) -> None:
    """'a.b=value' -> cfg['a']['b'] = yaml-parsed value."""
    key, _, raw = kv.partition("=")
    if not raw:
        raise ValueError(f"--set needs KEY=VALUE, got {kv!r}")
    node = cfg
    *path, last = key.split(".")
    for k in path:
        node = node[k]
    if last not in node:
        raise KeyError(f"unknown config key {key!r}")
    node[last] = yaml.safe_load(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--policy", nargs="+", default=["P0", "P1"])
    ap.add_argument("--delay", nargs="+", default=["7"], help="1, 7, 30 or u1-30")
    ap.add_argument("--seed", nargs="+", type=int, default=None)
    ap.add_argument("--out", default="outputs/replay")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. lagguard.tau_L=0.7 (sensitivity, 10.4)")
    ap.add_argument("--scenario", choices=["S0", "S1", "S2", "S3", "S4", "S5"], default=None,
                    help="drift-injection scenario (report 8.6)")
    ap.add_argument("--scenario-start", default="2017-01-01")
    ap.add_argument("--experiment", default="replay", help="MLflow experiment suffix")
    a = ap.parse_args()

    from src.models.lineage import file_md5, git_commit, tracking_uri
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for kv in a.set:
        apply_override(cfg, kv)
    tag = ",".join(a.set + ([f"{a.scenario}@{a.scenario_start}"] if a.scenario else []))
    f, cols, fit, data_path = _inputs(cfg, a.scenario, a.scenario_start)
    outage = pd.Timestamp(a.scenario_start) if a.scenario == "S5" else None
    commit, dirty = git_commit()
    lineage = {"data_md5": file_md5(data_path), "git_commit": commit, "git_dirty": str(dirty)}
    use_mlflow = not a.no_mlflow and _mlflow_up(tracking_uri(cfg))
    if not a.no_mlflow and not use_mlflow:
        print("MLflow server not reachable: results are written to disk only")
    mon, rt, lg = cfg["monitoring"], cfg["retraining"], cfg["lagguard"]
    done = set()
    for p in a.policy:
        for d in a.delay:
            for s in a.seed or [cfg["seed"]]:
                pol = make_policy(p, cfg, seed=s)
                dd = pol.delay_override or d           # P4: d = 0 by definition
                key = (p, dd, s)
                if key in done:
                    continue
                done.add(key)
                print(f"replay {p} {delay_label(dd)} seed={s}", flush=True)
                res = run_replay(f, cols, pol, fit, cfg["split"]["train"], cfg["split"]["val"],
                                 cfg["split"]["replay"], delay=dd, seed=s,
                                 check_every=mon["check_every"], w_cur=mon["w_cur"],
                                 eval_window=rt["eval_window"], epsilon=rt["epsilon"],
                                 tau_D=lg["tau_D"], tau_P=lg.get("tau_P", 0.2),
                                 lineage=lineage, label_outage=outage, **replay_kwargs(cfg))
                res.summary.update({"horizon": cfg["horizon"], "tag": tag,
                                    "scenario": a.scenario or "", "scenario_start":
                                    a.scenario_start if a.scenario else ""})
                out = Path(a.out) / f"{p}_{delay_label(dd)}_s{s}"
                save(res, out)
                if use_mlflow:
                    try:
                        _log_mlflow(cfg, res, out, lineage, a.experiment, tag)
                    except Exception as exc:  # noqa: BLE001 - results stay on disk either way
                        print(f"  MLflow logging skipped: {exc}")
                print(json.dumps({k: v for k, v in res.summary.items() if k != "mae_by_year"},
                                 default=str), flush=True)


if __name__ == "__main__":
    main()
