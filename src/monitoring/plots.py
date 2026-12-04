"""Replay figures (report Section 8): drift-alarm timeline and P0 vs P1 error.

Usage:
  uv run python -m src.monitoring.plots --runs outputs/replay/P0_d7_s42 outputs/replay/P1_d7_s42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# reference palette (dataviz skill): categorical slots 1-2, text inks, recessive grid
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def load(run: Path):
    s = json.loads((run / "summary.json").read_text())
    checks = pd.read_csv(run / "checks.csv", parse_dates=["t"])
    events = pd.read_csv(run / "events.csv", parse_dates=["t"])
    preds = pd.read_parquet(run / "predictions.parquet")
    return s, checks, events, preds


def _mark(ax, when, label):
    if when is not None and when >= pd.Timestamp("2009-01-01"):
        ax.axvline(when, color=INK2, lw=1, ls="--")
        ax.annotate(label, (when, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", va="top", fontsize=8, color=INK2)


def drift_timeline(run: Path, out: Path, tau_D=0.2, psi_thr=0.2, sapanca=None):
    s, checks, events, _ = load(run)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1.4]})
    ax = axes[0]
    ax.plot(checks["t"], checks["D"], color=BLUE, lw=1.5)
    ax.axhline(tau_D, color=INK, lw=1, ls=":")
    ax.text(checks["t"].iloc[0], tau_D, f" τ_D = {tau_D}", va="bottom", fontsize=8, color=INK2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("D(t)")
    ax.set_title("Share of features flagged by KS (Bonferroni) or PSI > 0.2 — weekly checks, "
                 "90-day window vs. same season in training years")
    _mark(ax, sapanca, "Sapanca transfer starts")

    ax = axes[1]
    ax.plot(checks["t"], checks["psi_pred"], color=BLUE, lw=1.5)
    ax.axhline(psi_thr, color=INK, lw=1, ls=":")
    ax.text(checks["t"].iloc[0], psi_thr, f" {psi_thr}", va="bottom", fontsize=8, color=INK2)
    ax.set_ylabel("PSI")
    ax.set_title("PSI of the prediction stream")
    _mark(ax, sapanca, "")

    ax = axes[2]
    for y, kind, label in ((1, "adwin_pred", "predictions"), (0, "adwin_error", "|error| (arrival order)")):
        d = events.loc[events["event"] == kind, "t"]
        ax.scatter(d, [y] * len(d), marker="|", s=120, color=BLUE, lw=1.5)
        ax.text(1.005, y, f"{label}: {len(d)}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=INK2)
    ax.set_ylim(-0.7, 1.7)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set_title("ADWIN detections (δ = 0.002)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(checks["t"].min() - pd.Timedelta(days=30), checks["t"].max() + pd.Timedelta(days=30))
    fig.suptitle(f"Drift alarms, replay 2010–2023 · {s['policy']} · label delay {s['delay']} · "
                 f"high-drift checks {s['high_drift_checks']}/{s['n_checks']}",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def error_comparison(runs: list[Path], out: Path, window=90):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    colors = [BLUE, ORANGE]
    for run, c in zip(runs, colors):
        s, _, events, preds = load(run)
        err = (preds["y_pred"] - preds["y_true"]).abs()
        roll = err.rolling(f"{window}D", min_periods=window // 2).mean()
        ax.plot(roll.index, roll, color=c, lw=1.5)
        ax.annotate(f"{s['policy']}  MAE {s['mae']:.4f}", (roll.index[-1], roll.iloc[-1]),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        rt = events.loc[events["event"] == "retrain", "t"]
        if len(rt):
            ax.scatter(rt, [0] * len(rt), marker="|", s=40, color=c, lw=1, clip_on=False,
                       transform=ax.get_xaxis_transform())
    labels = []
    for run in runs:
        s = json.loads((run / "summary.json").read_text())
        labels.append(f"{s['policy']} ({s['n_retrains']} retrains)")
    ax.legend(handles=[plt.Line2D([], [], color=c, lw=1.5) for c in colors[:len(runs)]],
              labels=labels, loc="upper left", ncol=len(runs))
    ax.set_ylabel(f"MAE, {window}-day rolling")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Forecast error (h = 7 days, fill ratio) — ticks on the x-axis mark retrains")
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--config", default="configs/yuvacik.yaml")
    ap.add_argument("--out", default="outputs/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sapanca = None
    try:
        import yaml

        from src.models.train import load_processed
        with open(a.config, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        data, _ = load_processed(cfg)
        d = data.set_index("date").sort_index()
        on = d["sapanca_transfer_m3d"].fillna(0) > 0
        sapanca = on.idxmax() if on.any() else None
        lg = cfg["lagguard"]
    except (OSError, KeyError, ValueError) as exc:  # figure still useful without the marker
        print(f"Sapanca marker skipped: {exc}")
        lg = {"tau_D": 0.2}
    runs = [Path(r) for r in a.runs]
    drift_timeline(runs[0], out / f"drift_timeline_{runs[0].name}.png", lg["tau_D"], sapanca=sapanca)
    error_comparison(runs, out / f"error_{'_vs_'.join(r.name for r in runs)}.png")
    print("figures ->", out)


if __name__ == "__main__":
    main()
