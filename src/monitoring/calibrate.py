"""Calibrate the drift-alarm thresholds on the 2009 validation year (report 8.5).

Criterion PR6: at most 5% of checks on a stable period may be high-drift. The
champion v0 (trained 2006-2008) is monitored weekly over 2009 exactly as in the
replay; checks start once W_cur lies fully inside 2009, so the prediction stream
is out-of-sample. Each of the two alarm conditions gets half of the budget:

  tau_D = smallest value with  share(D >= tau_D)      <= 2.5%
  tau_P = smallest value with  share(PSI_pred > tau_P) <= 2.5%

so that the combined rule (D >= tau_D or PSI_pred > tau_P) stays <= 5%. Only these
two thresholds are calibrated; tau_L, delta_P, T_max, C and V keep their initial
values (report 8.5). The values are written to the config by hand and frozen.

Usage:  uv run python -m src.monitoring.calibrate configs/yuvacik.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.monitoring.replay import Champion, _inputs, monitor, replay_kwargs


def null_checks(f, cols, fit, cfg, w_cur: int, seed: int) -> pd.DataFrame:
    s0, s1 = (pd.Timestamp(x) for x in cfg["split"]["train"])
    v0, v1 = (pd.Timestamp(x) for x in cfg["split"]["val"])
    tr0 = f.loc[(f.index >= s0) & (f["target_date"] <= s1) & f["target"].notna() & f["y_now"].notna()]
    champ = Champion(fit(tr0, seed), 0, s1, s0, tr0.index.max(), len(tr0))
    pred = pd.Series(np.nan, index=f.index)
    m = (f.index >= v0) & (f.index <= v1)
    pred[m] = champ.model.predict(None, f.loc[m])
    kw = replay_kwargs(cfg)
    monitored = [c for c in cols if c not in kw["not_monitored"]]
    rows = []
    for t in pd.date_range(v0 + pd.Timedelta(days=w_cur), v1, freq=f"{cfg['monitoring']['check_every']}D"):
        dr, psi_pred, n_ref = monitor(f, t, w_cur, champ, pred, monitored,
                                      reference=kw["reference"], ks_step=kw["ks_step"])
        rows.append({"t": t, "D": dr.D, "psi_pred": psi_pred, "n_ref": n_ref,
                     "flagged": ",".join(dr.flagged)})
    return pd.DataFrame(rows)


def smallest_threshold(values: np.ndarray, budget: float, strict: bool) -> float:
    """Smallest threshold on a 0.01 grid with share of alarms <= budget."""
    for thr in np.round(np.arange(0, max(values.max(), 0) + 0.02, 0.01), 2):
        share = np.mean(values > thr) if strict else np.mean(values >= thr)
        if share <= budget:
            return float(thr)
    return float(np.round(values.max() + 0.01, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--w-cur", nargs="+", type=int, default=[90, 120, 180])
    ap.add_argument("--target", type=float, default=0.05)
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    f, cols, fit, _ = _inputs(cfg)
    lg = cfg["lagguard"]
    out = {}
    for w in a.w_cur:
        c = null_checks(f, cols, fit, cfg, w, cfg["seed"])
        tau_D = smallest_threshold(c["D"].to_numpy(), a.target / 2, strict=False)
        tau_P = smallest_threshold(c["psi_pred"].to_numpy(), a.target / 2, strict=True)
        before = float(((c["D"] >= lg["tau_D"]) | (c["psi_pred"] > 0.2)).mean())
        after = float(((c["D"] >= tau_D) | (c["psi_pred"] > tau_P)).mean())
        out[w] = {"n_checks": len(c), "D_min": c["D"].min(), "D_median": c["D"].median(),
                  "D_max": c["D"].max(), "psi_pred_median": c["psi_pred"].median(),
                  "psi_pred_max": c["psi_pred"].max(),
                  "alarm_rate_initial_thresholds": before,
                  "tau_D": tau_D, "tau_P": tau_P, "alarm_rate_calibrated": after}
        print(f"W_cur={w}: {json.dumps(out[w], default=float)}")
    path = Path("outputs/calibration")
    path.mkdir(parents=True, exist_ok=True)
    name = cfg.get("calibration_file") or ("calibration_2009.json" if cfg["dataset"] == "yuvacik"
                                           else f"calibration_{cfg['dataset']}.json")
    (path / name).write_text(json.dumps(out, indent=2, default=float))
    print("->", path / name)


if __name__ == "__main__":
    main()
