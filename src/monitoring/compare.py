"""Compare replay policies across seeds (report 8: metrics, 95% CIs).

For each seed, the paired daily absolute-error difference (policy B - policy A) on
the same forecast origins is resampled with a moving-block bootstrap (block = h,
as for Delta P in report 5.5), giving a 95% CI of the MAE difference that respects
the autocorrelation of daily errors.

Usage:
  uv run python -m src.monitoring.compare --a P0 --b P1 --delay d7 --seeds 42 43 44 45 46
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def block_bootstrap_mean_ci(x: np.ndarray, block: int, n_boot: int = 2000, seed: int = 0,
                            level: float = 0.95) -> tuple[float, float]:
    """Moving-block bootstrap CI of the mean of a (autocorrelated) series."""
    x = np.asarray(x, float)
    n = len(x)
    if n < block:
        raise ValueError("series shorter than one block")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def load_errors(root: Path, policy: str, delay: str, seed: int) -> pd.Series:
    p = pd.read_parquet(root / f"{policy}_{delay}_s{seed}" / "predictions.parquet")
    return (p["y_pred"] - p["y_true"]).abs()


def compare(root: Path, a: str, b: str, delay: str, seeds: list[int], block: int = 7) -> dict:
    rows = []
    for s in seeds:
        ea, eb = load_errors(root, a, delay, s), load_errors(root, b, delay, s)
        ea, eb = ea.align(eb, join="inner")
        ok = ea.notna() & eb.notna()
        diff = (eb - ea)[ok].to_numpy()
        lo, hi = block_bootstrap_mean_ci(diff, block, seed=s)
        sa = json.loads((root / f"{a}_{delay}_s{s}" / "summary.json").read_text())
        sb = json.loads((root / f"{b}_{delay}_s{s}" / "summary.json").read_text())
        rows.append({"seed": s, f"mae_{a}": ea[ok].mean(), f"mae_{b}": eb[ok].mean(),
                     "diff": diff.mean(), "ci_lo": lo, "ci_hi": hi,
                     f"retrains_{b}": sb["n_retrains"], f"wall_s_{a}": sa["wall_seconds"],
                     f"wall_s_{b}": sb["wall_seconds"]})
    t = pd.DataFrame(rows)
    out = {"a": a, "b": b, "delay": delay, "n_seeds": len(seeds), "block": block,
           f"mae_{a}_mean": t[f"mae_{a}"].mean(), f"mae_{a}_sd": t[f"mae_{a}"].std(),
           f"mae_{b}_mean": t[f"mae_{b}"].mean(), f"mae_{b}_sd": t[f"mae_{b}"].std(),
           "diff_mean": t["diff"].mean(),
           "seeds_b_worse_ci_above_0": int((t["ci_lo"] > 0).sum()),
           "seeds_b_better_ci_below_0": int((t["ci_hi"] < 0).sum()),
           "per_seed": t.to_dict(orient="records")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/replay")
    ap.add_argument("--a", default="P0")
    ap.add_argument("--b", default="P1")
    ap.add_argument("--delay", default="d7")
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--block", type=int, default=7)
    ar = ap.parse_args()
    res = compare(Path(ar.root), ar.a, ar.b, ar.delay, ar.seeds, ar.block)
    out = Path(ar.root) / f"compare_{ar.a}_vs_{ar.b}_{ar.delay}.json"
    out.write_text(json.dumps(res, indent=2, default=float))
    t = pd.DataFrame(res["per_seed"])
    with pd.option_context("display.float_format", "{:.5f}".format, "display.width", 140):
        print(t.to_string(index=False))
    print({k: v for k, v in res.items() if k != "per_seed"})


if __name__ == "__main__":
    main()
