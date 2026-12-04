"""Promotion gate on deliberately constructed challengers (report 9.4, Table 29; H3).

At 24 decision times (1 January and 1 July, 2011-2022) the labels visible under a
7-day delay are split exactly as in a replay retraining (expanding window, last
V = 30 labelled forecasts held out). The champion is a model fitted on that
training set. Each constructed challenger is then put through G1-G6:

  degraded (should be REJECTED)
    copy          the champion itself (no improvement -> G6)
    bias          champion + 0.01 fill ratio (about half the typical MAE)
    noise         champion + Gaussian noise, sd = champion MAE on the eval window
    inverted      predicts the opposite change: y(t) - (champion - y(t))
    shuffled      XGBoost fitted on randomly permuted targets
    no_level      XGBoost fitted without the fill-level lags and differences
  infrastructure faults on an otherwise good challenger (fresh fit vs v0), so that
  only the targeted check can reject it
    nonrepro      refit with another seed differs (G3)
    no_lineage    no data hash / commit (G5)
    bad_schema    training snapshot failed validation (G1)
  For every case the next 90 days tell whether the challenger was really better
  than the model it was compared with (`really_better_next90`).
  good (should be ACCEPTED when really better)
    fresh_vs_v0   champion = v0 (trained 2006-2008 only), challenger = fresh fit at t;
                  "really better" = lower MAE than v0 on the following 90 days

The table reports the share rejected per challenger type and which checks failed.
H3 is additionally checked on the 90-replay grid: no promoted challenger may have a
higher evaluation-window MAE than the champion it replaced.

Usage:  uv run python -m src.controller.gate_experiment configs/yuvacik.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.controller.gate import evaluate_gate
from src.monitoring.labels import LabelStore, arrival_dates
from src.monitoring.replay import _yuvacik_inputs, retrain_split

DEGRADED = ["copy", "bias", "noise", "inverted", "shuffled", "no_level", "nonrepro",
            "no_lineage", "bad_schema"]


class Offset:
    def __init__(self, base, b):
        self.base, self.b = base, b

    def predict(self, context, df):
        return np.clip(self.base.predict(None, df) + self.b, 0, 1)


class Noisy:
    def __init__(self, base, sd, seed):
        self.base, self.sd, self.seed = base, sd, seed

    def predict(self, context, df):
        rng = np.random.default_rng(self.seed)
        return np.clip(self.base.predict(None, df) + rng.normal(0, self.sd, len(df)), 0, 1)


class Inverted:
    def __init__(self, base):
        self.base = base

    def predict(self, context, df):
        y0 = df["y_now"].to_numpy()
        return np.clip(y0 - (self.base.predict(None, df) - y0), 0, 1)


def _mae(model, df) -> float:
    return float(np.mean(np.abs(model.predict(None, df) - df["target"].to_numpy())))


def run(cfg: dict, seed: int = 42, delay: str = "7") -> tuple[pd.DataFrame, dict]:
    from src.models.model import fit_forecaster

    f, cols, fit, _ = _yuvacik_inputs(cfg)
    f = f.copy()
    f["arrival"] = arrival_dates(f["target_date"], delay, seed)
    store = LabelStore(f.rename(columns={"target": "y_true"})[["target_date", "y_true", "arrival"]])
    s0, s1 = (pd.Timestamp(x) for x in cfg["split"]["train"])
    rt, block = cfg["retraining"], cfg["horizon"]
    lineage = {"data_md5": "experiment", "git_commit": "experiment"}
    tr0 = f.loc[(f.index >= s0) & (f["target_date"] <= s1) & f["target"].notna() & f["y_now"].notna()]
    v0 = fit(tr0, seed)
    no_level_cols = [c for c in cols if not c.startswith("y_") or c == "y_now"]
    r1 = pd.Timestamp(cfg["split"]["replay"][1])

    rows = []
    times = [pd.Timestamp(f"{y}-{m:02d}-01") for y in range(2011, 2023) for m in (1, 7)]
    for t in times:
        tr, ev = retrain_split(f, store.visible(t), s0, rt["eval_window"])
        champ = fit(tr, seed)
        mae_c = _mae(champ, ev)
        nxt = f.loc[(f.index >= t) & (f.index < t + pd.Timedelta(days=90)) & f["target"].notna()
                    & (f["target_date"] <= r1)]
        rng = np.random.default_rng(seed)
        shuffled = tr.assign(delta=rng.permutation(tr["delta"].to_numpy()))
        cands = {
            "copy": (champ, None, {}),
            "bias": (Offset(champ, 0.01), None, {}),
            "noise": (Noisy(champ, mae_c, seed), None, {}),
            "inverted": (Inverted(champ), None, {}),
            "shuffled": (fit(shuffled, seed), lambda s=shuffled: fit(s, seed), {}),
            "no_level": (fit_forecaster("xgboost", tr, no_level_cols, block, seed),
                         lambda _tr=tr: fit_forecaster("xgboost", _tr, no_level_cols, block, seed), {}),
            "nonrepro": (champ, lambda _tr=tr: fit(_tr, seed + 1), {"against": v0}),
            "no_lineage": (champ, None, {"lineage": {}, "against": v0}),
            "bad_schema": (champ, None, {"schema_ok": False, "against": v0}),
        }
        for name, (chal, refit, kw) in cands.items():
            against = kw.get("against", champ)
            g = evaluate_gate(chal, against, ev, refit=refit,
                              schema_ok=kw.get("schema_ok", True),
                              lineage=kw.get("lineage", lineage), epsilon=rt["epsilon"],
                              block=block, seed=seed)
            rows.append({"t": t, "challenger": name, "kind": "degraded", "passed": g.passed,
                         "failed": ",".join(g.failed), "mae_challenger": g.details["mae_challenger"],
                         "mae_champion": g.details["mae_champion"],
                         "ci_hi": g.details["diff_ci_hi"],
                         "really_better_next90": _mae(chal, nxt) < _mae(against, nxt)})
        # good challenger: fresh fit against the stale v0
        g = evaluate_gate(champ, v0, ev, refit=lambda _tr=tr: fit(_tr, seed), lineage=lineage,
                          epsilon=rt["epsilon"], block=block, seed=seed)
        better = _mae(champ, nxt) < _mae(v0, nxt)
        rows.append({"t": t, "challenger": "fresh_vs_v0", "kind": "good", "passed": g.passed,
                     "failed": ",".join(g.failed), "mae_challenger": g.details["mae_challenger"],
                     "mae_champion": g.details["mae_champion"], "ci_hi": g.details["diff_ci_hi"],
                     "really_better_next90": better})
        print(f"{t.date()}  champion MAE {mae_c:.4f}  fresh-vs-v0 passed={g.passed} "
              f"better90={better}", flush=True)
    res = pd.DataFrame(rows)

    # H3 on the replay grid: promoted challengers never worse on the evaluation window
    h3 = {}
    ev_files = sorted(Path("outputs/replay").glob("P3*/events.csv")) + \
        sorted(Path("outputs/replay").glob("P4*/events.csv"))
    gated = [p for p in ev_files if not p.parent.name.startswith("P3-G")]
    if gated:
        e = pd.concat([pd.read_csv(p) for p in gated], ignore_index=True)
        e = e[e["event"] == "retrain"]
        prom = e[e["promoted"].astype(str) == "True"]
        h3 = {"runs": len(gated), "retrainings": len(e), "promoted": len(prom),
              "promoted_worse_on_eval": int((prom["mae_new"] >= prom["mae_old"]).sum()),
              "promoted_not_better_next90": int((prom["improved_next90"].astype(str) != "True").sum())}
    return res, h3


def table29(res: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, g in res.groupby("challenger", sort=False):
        fails = g.loc[~g["passed"], "failed"].str.split(",").explode()
        row = {"challenger": name, "kind": g["kind"].iloc[0], "n": len(g),
               "rejected": int((~g["passed"]).sum()), "accepted": int(g["passed"].sum()),
               "failed_checks": ", ".join(f"{k} ({v})" for k, v in fails.value_counts().items())}
        b = g["really_better_next90"].astype(bool)
        if name == "fresh_vs_v0" or g["passed"].any():
            row.update({"really_better": int(b.sum()),
                        "accepted_and_better": int((g["passed"] & b).sum()),
                        "accepted_but_worse": int((g["passed"] & ~b).sum()),
                        "rejected_but_better": int((~g["passed"] & b).sum())})
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/yuvacik.yaml")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    res, h3 = run(cfg, a.seed)
    out = Path("outputs/gate")
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "gate_cases.csv", index=False)
    t = table29(res)
    t.to_csv(out / "table29.csv", index=False)
    deg = res[res["kind"] == "degraded"]
    summary = {"degraded_rejected_share": float((~deg["passed"]).mean()),
               "n_degraded": len(deg), "h3_replay_grid": h3}
    (out / "gate_summary.json").write_text(json.dumps(summary, indent=2))
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(t.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
