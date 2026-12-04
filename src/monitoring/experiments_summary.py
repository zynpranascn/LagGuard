"""Summaries of the secondary experiments (report 8.6, 9.3, 10.4, 10.5).

  outputs/horizons/table_horizons.csv      h = 1, 7, 30: P0 / P2 / P3 at d = 7 (5 seeds),
                                           P3 - P2 paired block-bootstrap CI and DM test
  outputs/sensitivity/table33.csv          one-at-a-time sensitivity (3 seeds): does the
                                           P2 / P3 ranking in MAE and retrainings hold?
  outputs/scenarios/table24_results.csv    drift injection S0-S5: detection delay, actions
                                           after t0, MAE after t0 against the S0 run

Usage:  uv run python -m src.monitoring.experiments_summary
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.monitoring.stats import block_bootstrap_mean_ci, diebold_mariano

MAIN = Path("outputs/replay")


def _summaries(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(root.glob("**/summary.json")):
        s = json.loads(p.read_text())
        s.pop("mae_by_year", None)
        s["dir"] = str(p.parent)
        s["group"] = p.parent.parent.name
        rows.append(s)
    return pd.DataFrame(rows)


def _errors(run_dir: str | Path) -> pd.Series:
    p = pd.read_parquet(Path(run_dir) / "predictions.parquet")
    return (p["y_pred"] - p["y_true"]).abs()


def _paired(dir_a: str, dir_b: str, block: int, seed: int) -> dict:
    ea, eb = _errors(dir_a), _errors(dir_b)
    ea, eb = ea.align(eb, join="inner")
    ok = ea.notna() & eb.notna()
    lo, hi = block_bootstrap_mean_ci((eb - ea)[ok].to_numpy(), block, seed=seed)
    dm, p = diebold_mariano(eb[ok].to_numpy(), ea[ok].to_numpy(), block)
    return {"diff": float((eb - ea)[ok].mean()), "ci_lo": lo, "ci_hi": hi, "dm_stat": dm, "dm_p": p}


# ------------------------------------------------------------------ horizons

def horizons() -> pd.DataFrame | None:
    root = Path("outputs/horizons")
    if not root.exists():
        return None
    runs = _summaries(root)
    main = _summaries(MAIN)
    main = main[(main["delay"] == "d7") & main["policy"].isin(["P0", "P2", "P3"])].copy()
    main["horizon"] = 7
    main["group"] = "h7"
    runs = pd.concat([runs, main], ignore_index=True)
    rows = []
    for h, g in runs.groupby("horizon"):
        h = int(h)
        row = {"horizon": h}
        for p in ("P0", "P2", "P3"):
            q = g[g["policy"] == p]
            row.update({f"{p}_mae": q["mae"].mean(), f"{p}_mae_sd": q["mae"].std(),
                        f"{p}_retrains": q["n_retrains"].mean(), f"{p}_n": len(q)})
        q3 = g[g["policy"] == "P3"]
        row.update({"P3_unnecessary": q3["n_unnecessary"].mean(),
                    "P3_escalations": q3["n_escalations"].mean(),
                    "P3_watch": q3["n_watch_checks"].mean()})
        pr = []
        for s in sorted(set(q3["seed"])):
            a = g[(g["policy"] == "P2") & (g["seed"] == s)]
            if len(a):
                pr.append(_paired(a["dir"].iloc[0], q3[q3["seed"] == s]["dir"].iloc[0], h, s))
        if pr:
            pr = pd.DataFrame(pr)
            row.update({"P3_minus_P2": pr["diff"].mean(),
                        "seeds_P3_better_ci": int((pr["ci_hi"] < 0).sum()),
                        "seeds_P3_worse_ci": int((pr["ci_lo"] > 0).sum()),
                        "seeds_P3_better_dm": int(((pr["dm_p"] < 0.05) & (pr["dm_stat"] < 0)).sum()),
                        "seeds_P3_worse_dm": int(((pr["dm_p"] < 0.05) & (pr["dm_stat"] > 0)).sum())})
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("horizon")
    t.to_csv(root / "table_horizons.csv", index=False)
    return t


# --------------------------------------------------------------- sensitivity

BASE = {"tau_D": "0.86", "tau_L": "0.5", "delta_P": "0.10", "T_max": "30", "W_cur": "90",
        "cooldown": "30", "V": "30"}


def sensitivity() -> pd.DataFrame | None:
    root = Path("outputs/sensitivity")
    if not root.exists():
        return None
    runs = _summaries(root)
    seeds = sorted(set(runs["seed"]))
    main = _summaries(MAIN)
    base = main[(main["delay"] == "d7") & main["seed"].isin(seeds)]

    def agg(df, p):
        q = df[df["policy"] == p]
        return (q["mae"].mean(), q["n_retrains"].mean(), q["n_escalations"].mean(),
                q["false_alarm_rate_2010_2011"].mean(), len(q))

    b3, b2 = agg(base, "P3"), agg(base, "P2")
    rows = [{"parameter": "(calibrated base)", "value": "", "P3_mae": b3[0], "P3_retrains": b3[1],
             "P3_escalations": b3[2], "false_alarm_2010_11": b3[3], "P2_mae": b2[0],
             "P2_retrains": b2[1], "P2_from": "base", "n_seeds": b3[4]}]
    for name, g in runs.groupby("group"):
        par, _, val = name.partition("=")
        r3 = agg(g, "P3")
        has_p2 = (g["policy"] == "P2").any()
        r2 = agg(g, "P2") if has_p2 else b2      # P2 does not use tau_L, delta_P, T_max
        rows.append({"parameter": par, "value": val, "P3_mae": r3[0], "P3_retrains": r3[1],
                     "P3_escalations": r3[2], "false_alarm_2010_11": r3[3], "P2_mae": r2[0],
                     "P2_retrains": r2[1], "P2_from": "same setting" if has_p2 else "base",
                     "n_seeds": r3[4]})
    t = pd.DataFrame(rows)
    base_mae_rank = b3[0] < b2[0]
    base_rt_rank = b3[1] < b2[1]
    t["P3_lower_mae"] = t["P3_mae"] < t["P2_mae"]
    t["P3_fewer_retrains"] = t["P3_retrains"] < t["P2_retrains"]
    t["ranking_stable"] = (t["P3_lower_mae"] == base_mae_rank) & (t["P3_fewer_retrains"] == base_rt_rank)
    order = list(BASE)
    t["_o"] = t["parameter"].map({k: i for i, k in enumerate(order)}).fillna(-1)
    t["_v"] = pd.to_numeric(t["value"], errors="coerce")
    t = t.sort_values(["_o", "_v"]).drop(columns=["_o", "_v"]).reset_index(drop=True)
    t.to_csv(root / "table33.csv", index=False)
    return t


# ----------------------------------------------------------------- scenarios

def _scenario_row(run_dir: Path, s: dict) -> dict:
    t0 = pd.Timestamp(s["scenario_start"])
    c = pd.read_csv(run_dir / "checks.csv", parse_dates=["t"])
    e = pd.read_csv(run_dir / "events.csv", parse_dates=["t"])
    p = pd.read_parquet(run_dir / "predictions.parquet")
    after = c[c["t"] >= t0]
    hd = after[after["high_drift"].astype(bool)]
    act = after[after["action"].isin(["RETRAIN", "ESCALATE"])]
    rt = e[(e["event"] == "retrain") & (e["t"] >= t0)]
    pa = p[p.index >= t0]
    return {
        "first_high_drift_days": (hd["t"].iloc[0] - t0).days if len(hd) else np.nan,
        "flagged_at_first": hd["flagged"].iloc[0] if len(hd) else "",
        "detection_delay_days": (act["t"].iloc[0] - t0).days if len(act) else np.nan,
        "first_action": act["action"].iloc[0] if len(act) else "none",
        "first_reason": act["reason"].iloc[0] if len(act) else "",
        "watch_after": int((after["action"] == "WATCH").sum()),
        "escalate_after": int((after["action"] == "ESCALATE").sum()),
        "retrains_after": len(rt),
        "promoted_after": int(rt["promoted"].astype(str).eq("True").sum()),
        "high_drift_share_after": float(after["high_drift"].astype(bool).mean()),
        "mae_after": float((pa["y_pred"] - pa["y_true"]).abs().mean()),
    }


# features that each scenario changes directly (S3 and S5 change no monitored input)
SCENARIO_FEATURES = {"S1": ["temp_basin", "temp_mean7"],
                     "S2": ["inflow", "inflow_sum7", "inflow_sum30"],
                     "S4": ["inflow", "inflow_sum7", "inflow_sum30"]}


def _vs_s0(run_dir: Path, s0_dir: Path, scenario: str, t0: pd.Timestamp,
           psi_margin: float = 0.2) -> dict:
    """Detection measured against the unchanged S0 run on the same dates:
    feature level: first check after t0 at which the PSI of a changed feature exceeds
      its S0 value by more than `psi_margin` (works even when D(t) is high anyway);
    decision level: first check after t0 at which the policy decides RETRAIN/ESCALATE
      while the S0 run at the same check does not."""
    c = pd.read_csv(run_dir / "checks.csv", parse_dates=["t"]).set_index("t")
    c0 = pd.read_csv(s0_dir / "checks.csv", parse_dates=["t"]).set_index("t")
    c, c0 = c[c.index >= t0], c0[c0.index >= t0]
    out = {"feature_detect_days": np.nan, "feature_detected": "",
           "divergent_action_days": np.nan}
    feats = [f for f in SCENARIO_FEATURES.get(scenario, []) if f"psi__{f}" in c.columns]
    best = None
    for f in feats:
        d = (c[f"psi__{f}"] - c0[f"psi__{f}"].reindex(c.index)) > psi_margin
        if d.any():
            t1 = d.index[d.to_numpy().argmax()]
            if best is None or t1 < best[0]:
                best = (t1, f)
    if best:
        out["feature_detect_days"] = (best[0] - t0).days
        out["feature_detected"] = best[1]
    act = c["action"].isin(["RETRAIN", "ESCALATE"])
    act0 = c0["action"].reindex(c.index).isin(["RETRAIN", "ESCALATE"])
    div = act & ~act0
    if div.any():
        out["divergent_action_days"] = (div.index[div.to_numpy().argmax()] - t0).days
    return out


def scenarios(root: Path = Path("outputs/scenarios")):
    if not root.exists():
        return None, None
    rows = []
    for p in sorted(root.glob("*/*/summary.json")):
        s = json.loads(p.read_text())
        s0_dir = root / "S0" / p.parent.name
        extra = _vs_s0(p.parent, s0_dir, s["scenario"], pd.Timestamp(s["scenario_start"])) \
            if s0_dir.exists() and s["scenario"] != "S0" else {}
        rows.append({"scenario": s["scenario"], "policy": s["policy"], "delay": s["delay"],
                     "seed": s["seed"], **_scenario_row(p.parent, s), **extra})
    r = pd.DataFrame(rows)
    ref = r[r["scenario"] == "S0"].set_index(["policy", "delay", "seed"])
    r["mae_after_minus_S0"] = [
        row.mae_after - ref.loc[(row.policy, row.delay, row.seed), "mae_after"]
        if (row.policy, row.delay, row.seed) in ref.index else np.nan for row in r.itertuples()]
    r.to_csv(root / "scenario_runs.csv", index=False)
    g = r.groupby(["scenario", "policy", "delay"])
    t = g.agg(n_seeds=("seed", "nunique"),
              first_high_drift_days=("first_high_drift_days", "mean"),
              detection_delay_days=("detection_delay_days", "mean"),
              first_action=("first_action", lambda x: x.mode().iloc[0]),
              watch_after=("watch_after", "mean"), escalate_after=("escalate_after", "mean"),
              retrains_after=("retrains_after", "mean"), promoted_after=("promoted_after", "mean"),
              high_drift_share_after=("high_drift_share_after", "mean"),
              mae_after=("mae_after", "mean"),
              mae_after_minus_S0=("mae_after_minus_S0", "mean"),
              feature_detect_days=("feature_detect_days", "mean"),
              divergent_action_days=("divergent_action_days", "mean")).reset_index()
    t.to_csv(root / "table24_results.csv", index=False)
    return t, r


def main():
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 250,
                           "display.max_columns", 40, "display.max_colwidth", 40):
        h = horizons()
        if h is not None:
            print("== horizons ==\n", h.to_string(index=False), "\n")
        s = sensitivity()
        if s is not None:
            print("== sensitivity (Table 33) ==\n", s.to_string(index=False), "\n")
        for root in (Path("outputs/scenarios"), Path("outputs/v2/scenarios")):
            t, _ = scenarios(root)
            if t is not None:
                print(f"== scenarios (Table 24) {root} ==\n", t.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
