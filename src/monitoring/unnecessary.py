"""Unnecessary retraining under two definitions (A4, report H2 / Table 23).

Both are computed post hoc from the replay `events.csv` files; nothing is re-run.

  U1 (broad, Table 23 as used so far): a retraining is unnecessary if the gate rejected the
     candidate OR the candidate would not have beaten the old champion over the next 90 days.
     This penalises a gated policy for every rejection, even when the rejection was right.
  U2 (need-based): a retraining is unnecessary if the candidate would not have beaten the old
     champion over the next 90 days, whatever the gate decided. It measures whether the trigger
     fired when a new model was actually needed; the gate's decision does not enter.

Two diagnostic counts split U1 further:
  wasted_promotions = promoted and not better over the next 90 days (gate let a useless model in)
  missed_gains      = rejected although better over the next 90 days (gate blocked a useful model)

The 90-day outcome uses labels that were not available at decision time; it is an evaluation
measure, never an input to a decision.

Usage:
  PYTHONPATH=. uv run python -m src.monitoring.unnecessary outputs/replay [outputs/v2/replay ...]
writes <root>/unnecessary_two_defs.csv (per run) and <root>/unnecessary_two_defs_summary.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))


def count_run(events: pd.DataFrame) -> dict:
    rt = events[events["event"] == "retrain"]
    promoted = _bool(rt["promoted"])
    improved = _bool(rt["improved_next90"])
    n = len(rt)
    u1 = int(((~promoted) | (~improved)).sum())
    u2 = int((~improved).sum())
    return {"retrains": n, "promoted": int(promoted.sum()),
            "U1_broad": u1, "U2_need": u2,
            "U1_share": u1 / n if n else float("nan"),
            "U2_share": u2 / n if n else float("nan"),
            "needed": n - u2,
            "wasted_promotions": int((promoted & ~improved).sum()),
            "missed_gains": int((~promoted & improved).sum())}


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in root.iterdir() if (p / "events.csv").exists()):
        s = json.loads((d / "summary.json").read_text())
        ev = pd.read_csv(d / "events.csv")
        rows.append({"run": d.name, "policy": s["policy"], "delay": s["delay"],
                     "seed": s["seed"], "mae": s["mae"], **count_run(ev)})
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    cols = ["mae", "retrains", "promoted", "U1_broad", "U2_need", "needed",
            "wasted_promotions", "missed_gains"]
    t = runs.groupby(["policy", "delay"])[cols].mean().reset_index()
    t["U1_share"] = t["U1_broad"] / t["retrains"]
    t["U2_share"] = t["U2_need"] / t["retrains"]
    t["n_seeds"] = runs.groupby(["policy", "delay"])["seed"].nunique().to_numpy()
    return t


def h2_two_defs(runs: pd.DataFrame) -> pd.DataFrame:
    """Per delay and seed: does P3 have fewer unnecessary retrainings than P2 under U1 / U2?"""
    p3 = runs[runs["policy"] == "P3"].set_index(["delay", "seed"])
    p2 = runs[runs["policy"] == "P2"].set_index(["delay", "seed"])
    j = p3.join(p2, lsuffix="_P3", rsuffix="_P2", how="inner")
    out = pd.DataFrame({
        "U1_P3": j["U1_broad_P3"], "U1_P2": j["U1_broad_P2"],
        "U2_P3": j["U2_need_P3"], "U2_P2": j["U2_need_P2"],
        "needed_P3": j["needed_P3"], "needed_P2": j["needed_P2"]}).reset_index()
    out["P3_fewer_U1"] = out["U1_P3"] < out["U1_P2"]
    out["P3_fewer_U2"] = out["U2_P3"] < out["U2_P2"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    a = ap.parse_args()
    for r in a.roots:
        root = Path(r)
        runs = collect(root)
        if runs.empty:
            print(f"{root}: no runs")
            continue
        runs.to_csv(root / "unnecessary_two_defs.csv", index=False)
        t = summarise(runs)
        t.round(4).to_csv(root / "unnecessary_two_defs_summary.csv", index=False)
        print(f"== {root}")
        print(t.round(3).to_string(index=False))
        h = h2_two_defs(runs)
        if len(h):
            h.to_csv(root / "h2_two_defs.csv", index=False)
            g = h.groupby("delay")[["P3_fewer_U1", "P3_fewer_U2"]].agg(["sum", "count"])
            print(g.to_string())


if __name__ == "__main__":
    main()
