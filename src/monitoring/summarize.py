"""Summarise the replay grid (report Table 28, H2) and draw the day-6 figures.

  outputs/replay/table28.csv     policy x delay: MAE, RMSE, retrains, unnecessary,
                                 false-alarm rate, escalations, compute time (mean, sd over seeds)
  outputs/replay/h2_p3_vs_p2.csv per delay: retrains / unnecessary P3 vs P2 and the
                                 paired block-bootstrap CI of the MAE difference per seed
  outputs/replay/pairs.csv       paired comparisons (B - A) per delay and seed: block-bootstrap
                                 CI and Diebold-Mariano test (report 8.8)
  outputs/replay/pairs_summary.csv  the same, aggregated over seeds
  outputs/figures/*.png

Usage:  uv run python -m src.monitoring.summarize
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import yaml

from src.monitoring.compare import load_errors
from src.monitoring.plots import BLUE, GRID, INK, INK2
from src.monitoring.stats import block_bootstrap_mean_ci, diebold_mariano

ORDER = ["P0", "P1", "P2", "P3", "P3-G", "P4"]
PAIRS = [("P0", "P1"), ("P0", "P2"), ("P0", "P3"), ("P2", "P3"), ("P3-G", "P3"), ("P3", "P4")]
SAPANCA = pd.Timestamp("2011-12-12")
DELAYS = ["d0", "d1", "d7", "d30", "du1-30"]
GREY = "#9c9c9c"


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(root.glob("*/summary.json")):
        s = json.loads(p.read_text())
        s.pop("mae_by_year", None)
        rows.append(s)
    return pd.DataFrame(rows)


def table28(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["policy", "delay"])
    t = g.agg(n_seeds=("seed", "nunique"), mae=("mae", "mean"), mae_sd=("mae", "std"),
              rmse=("rmse", "mean"), retrains=("n_retrains", "mean"),
              promoted=("n_promoted", "mean"), unnecessary=("n_unnecessary", "mean"),
              false_alarm_2010_11=("false_alarm_rate_2010_2011", "mean"),
              escalations=("n_escalations", "mean"), watch_checks=("n_watch_checks", "mean"),
              compute_s=("fit_seconds_total", "mean")).reset_index()
    t["policy"] = pd.Categorical(t["policy"], ORDER, ordered=True)
    t["delay"] = pd.Categorical(t["delay"], DELAYS, ordered=True)
    return t.sort_values(["policy", "delay"]).reset_index(drop=True)


def h2(root: Path, runs: pd.DataFrame, block: int) -> pd.DataFrame:
    """H2: P3 fewer (unnecessary) retrains than P2 without a significant MAE increase."""
    rows = []
    for d in DELAYS:
        seeds = sorted(set(runs.query("policy=='P3' and delay==@d")["seed"]) &
                       set(runs.query("policy=='P2' and delay==@d")["seed"]))
        for s in seeds:
            e3, e2 = load_errors(root, "P3", d, s), load_errors(root, "P2", d, s)
            e3, e2 = e3.align(e2, join="inner")
            ok = e3.notna() & e2.notna()
            lo, hi = block_bootstrap_mean_ci((e3 - e2)[ok].to_numpy(), block, seed=s)
            dm, p_dm = diebold_mariano(e3[ok].to_numpy(), e2[ok].to_numpy(), block)
            r3 = runs.query("policy=='P3' and delay==@d and seed==@s").iloc[0]
            r2 = runs.query("policy=='P2' and delay==@d and seed==@s").iloc[0]
            rows.append({"delay": d, "seed": s, "mae_P3": r3["mae"], "mae_P2": r2["mae"],
                         "diff_P3_minus_P2": float((e3 - e2)[ok].mean()), "ci_lo": lo, "ci_hi": hi,
                         "retrains_P3": r3["n_retrains"], "retrains_P2": r2["n_retrains"],
                         "unnecessary_P3": r3["n_unnecessary"], "unnecessary_P2": r2["n_unnecessary"],
                         "P3_significantly_worse": lo > 0, "dm_stat": dm, "dm_p": p_dm})
    return pd.DataFrame(rows)


def _run_delay(runs: pd.DataFrame, policy: str, d: str) -> str | None:
    """P0 and P4 do not depend on the delay: their runs are stored under one delay."""
    have = set(runs.loc[runs["policy"] == policy, "delay"])
    if d in have:
        return d
    if policy in ("P0", "P4") and len(have) == 1:
        return next(iter(have))
    return None


def pairs(root: Path, runs: pd.DataFrame, block: int) -> pd.DataFrame:
    """Paired comparisons B - A on the same origins: block-bootstrap CI and DM test."""
    rows = []
    for a, b in PAIRS:
        for d in ["d1", "d7", "d30", "du1-30"]:
            da, db = _run_delay(runs, a, d), _run_delay(runs, b, d)
            if da is None or db is None:
                continue
            seeds = sorted(set(runs.query("policy==@a and delay==@da")["seed"]) &
                           set(runs.query("policy==@b and delay==@db")["seed"]))
            for s in seeds:
                ea, eb = load_errors(root, a, da, s), load_errors(root, b, db, s)
                ea, eb = ea.align(eb, join="inner")
                ok = ea.notna() & eb.notna()
                diff = (eb - ea)[ok].to_numpy()
                lo, hi = block_bootstrap_mean_ci(diff, block, seed=s)
                dm, p_dm = diebold_mariano(eb[ok].to_numpy(), ea[ok].to_numpy(), block)
                rows.append({"a": a, "b": b, "delay": d, "seed": s, "mae_a": ea[ok].mean(),
                             "mae_b": eb[ok].mean(), "diff_b_minus_a": diff.mean(),
                             "ci_lo": lo, "ci_hi": hi, "dm_stat": dm, "dm_p": p_dm})
    return pd.DataFrame(rows)


def pairs_summary(pp: pd.DataFrame) -> pd.DataFrame:
    if pp.empty:
        return pp
    g = pp.groupby(["a", "b", "delay"], sort=False)
    return g.agg(n_seeds=("seed", "nunique"), diff_mean=("diff_b_minus_a", "mean"),
                 ci_b_worse=("ci_lo", lambda x: int((x > 0).sum())),
                 ci_b_better=("ci_hi", lambda x: int((x < 0).sum())),
                 dm_sig_b_worse=("dm_p", lambda x: int(((x < 0.05) &
                                 (pp.loc[x.index, "dm_stat"] > 0)).sum())),
                 dm_sig_b_better=("dm_p", lambda x: int(((x < 0.05) &
                                  (pp.loc[x.index, "dm_stat"] < 0)).sum())),
                 dm_p_median=("dm_p", "median")).reset_index()


def _style():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False})


def fig_policy_tradeoff(t: pd.DataFrame, out: Path):
    """Small multiples by delay: MAE (x) per policy, retrains as the label."""
    _style()
    delays = [d for d in ["d1", "d7", "d30", "du1-30"] if d in set(t["delay"].astype(str))]
    fig, axes = plt.subplots(1, len(delays), figsize=(3.1 * len(delays), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    ref = t[t["policy"] == "P0"]
    for ax, d in zip(axes, delays):
        sub = t[(t["delay"].astype(str) == d) & (t["policy"] != "P0")]
        sub = pd.concat([ref, sub, t[t["policy"] == "P4"]]).drop_duplicates("policy")
        sub = sub.set_index("policy").reindex([p for p in ORDER if p in set(sub["policy"].astype(str))])
        y = np.arange(len(sub))[::-1]
        for yi, (p, r) in zip(y, sub.iterrows()):
            c = BLUE if p == "P3" else GREY
            ax.errorbar(r["mae"], yi, xerr=r["mae_sd"] if np.isfinite(r["mae_sd"]) else 0,
                        fmt="o", ms=6, color=c, ecolor=c, elinewidth=1.2, capsize=0)
            ax.annotate(f"{r['retrains']:.0f}", (r["mae"], yi), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.set_yticks(y, list(sub.index))
        ax.set_title({"d1": "d = 1 day", "d7": "d = 7 days", "d30": "d = 30 days",
                      "du1-30": "d ~ U(1, 30) days"}[d])
        ax.set_xlabel("MAE (mean ± sd, 5 seeds)")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))
        ax.grid(axis="y", visible=False)
    fig.suptitle("Forecast error per policy — number next to each point = retrainings "
                 "(P0 and P4 do not depend on the delay)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_rolling_mae(root: Path, runs: pd.DataFrame, out: Path, delay: str = "d7",
                    window: int = 180, events_seed: int = 42, sapanca: bool = True,
                    ylabel: str = "MAE"):
    """Report 9.3: rolling MAE of each policy over 2010-2023 (mean over seeds),
    LagGuard retraining events and the start of the Sapanca transfer."""
    _style()
    fig, (ax, axe) = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True,
                                  gridspec_kw={"height_ratios": [5, 1]})
    end_labels = []
    for p in ORDER:
        d = _run_delay(runs, p, delay)
        if d is None:
            continue
        seeds = sorted(runs.query("policy==@p and delay==@d")["seed"])
        e = pd.concat([load_errors(root, p, d, s) for s in seeds], axis=1).mean(axis=1)
        r = e.rolling(f"{window}D", min_periods=window // 2).mean()
        col, lw, z = {"P0": (INK, 1.6, 3), "P3": (BLUE, 1.6, 4)}.get(p, (GREY, 0.8, 2))
        ax.plot(r.index, r.to_numpy(), color=col, lw=lw, zorder=z)
        end_labels.append((float(r.dropna().iloc[-1]), p, col))
    # direct labels at the right edge, nudged apart so they do not overlap
    end_labels.sort()
    ylim = ax.get_ylim()
    gap = (ylim[1] - ylim[0]) * 0.045
    last = -np.inf
    for y, p, col in end_labels:
        y = max(y, last + gap)
        last = y
        ax.text(1.005, y, p, transform=ax.get_yaxis_transform(), va="center", fontsize=8,
                color=col, fontweight="bold" if col != GREY else "normal")
    if sapanca:
        for a in (ax, axe):
            a.axvline(SAPANCA, color=INK2, lw=0.9, ls="--")
        ax.text(SAPANCA, 1.0, " Sapanca transfer starts", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color=INK2)
    ax.set_ylabel(f"{ylabel}, trailing {window} days")
    ax.set_ylim(bottom=0)
    n_seeds = runs.loc[(runs["policy"] == "P3") & (runs["delay"] == delay), "seed"].nunique()
    ax.set_title(f"Rolling forecast error per policy (label delay {delay[1:]} days, "
                 f"mean of {n_seeds} seeds)")
    ev = root / f"P3_{delay}_s{events_seed}" / "events.csv"
    if ev.exists():
        e = pd.read_csv(ev, parse_dates=["t"])
        rt = e[e["event"] == "retrain"]
        prom = rt[rt["promoted"].astype(str) == "True"]
        rej = rt[rt["promoted"].astype(str) != "True"]
        axe.scatter(rej["t"], [0] * len(rej), marker="|", s=120, color=GREY, lw=1.4)
        axe.scatter(prom["t"], [0] * len(prom), marker="|", s=120, color=BLUE, lw=2.2)
        axe.text(1.005, 0, f"P3 retrainings (seed {events_seed}):\npromoted {len(prom)}, "
                 f"rejected {len(rej)}", transform=axe.get_yaxis_transform(), va="center",
                 fontsize=8, color=INK2)
    axe.set_yticks([])
    axe.set_ylim(-1, 1)
    axe.grid(axis="y", visible=False)
    if sapanca:
        axe.xaxis.set_major_locator(mdates.YearLocator(2))
        axe.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    else:
        axe.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        axe.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_lagguard_timeline(run: Path, cfg: dict, out: Path):
    _style()
    c = pd.read_csv(run / "checks.csv", parse_dates=["t"])
    e = pd.read_csv(run / "events.csv", parse_dates=["t"])
    s = json.loads((run / "summary.json").read_text())
    lg = cfg["lagguard"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 3, 1.6]})
    ax = axes[0]
    ax.plot(c["t"], c["D"], color=BLUE, lw=1.3)
    ax.axhline(lg["tau_D"], color=INK, lw=1, ls=":")
    ax.text(1.005, lg["tau_D"], f"τ_D = {lg['tau_D']}\n(calibrated on 2009)",
            transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("D(t)")
    ax.set_title("Share of drifted features")
    ax = axes[1]
    ax.plot(c["t"], c["mae_cur"], color=BLUE, lw=1.3)
    ax.plot(c["t"], c["mae_ref"], color=GREY, lw=1.3)
    ax.annotate("labelled MAE in W_cur", (c["t"].iloc[-1], c["mae_cur"].iloc[-1]), xytext=(4, 0),
                textcoords="offset points", fontsize=8, va="center")
    ax.annotate("MAE_ref (same season, earlier years)", (c["t"].iloc[-1], c["mae_ref"].iloc[-1]),
                xytext=(4, -10), textcoords="offset points", fontsize=8, va="center", color=INK2)
    ax.set_ylabel("MAE")
    ax.set_ylim(bottom=0)
    ax.set_title("Labelled performance vs. reference (only labels that had arrived)")
    ax = axes[2]
    w = c[c["action"] == "WATCH"]
    ax.scatter(w["t"], [2] * len(w), marker="s", s=6, color=GREY, lw=0)
    rt = e[e["event"] == "retrain"]
    prom = rt[rt["promoted"].astype(str) == "True"]
    rej = rt[rt["promoted"].astype(str) != "True"]
    ax.scatter(rej["t"], [1] * len(rej), marker="|", s=110, color=GREY, lw=1.6)
    ax.scatter(prom["t"], [1] * len(prom), marker="|", s=110, color=BLUE, lw=2.2)
    esc = c[c["action"] == "ESCALATE"]
    ax.scatter(esc["t"], [0] * len(esc), marker="|", s=110, color=INK, lw=1.6)
    for y, lab in ((2, f"WATCH ({len(w)} checks)"),
                   (1, f"RETRAIN: promoted {len(prom)} / rejected by gate {len(rej)}"),
                   (0, f"ESCALATE ({len(esc)})")):
        ax.text(1.005, y, lab, transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.set_ylim(-0.7, 2.7)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set_title("LagGuard decisions")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle(f"LagGuard (P3) on the 2010–2023 replay · label delay {s['delay'][1:]} days · "
                 f"seed {s['seed']} · MAE {s['mae']:.4f}", x=0.01, ha="left", fontsize=10,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/replay")
    ap.add_argument("--config", default="configs/yuvacik.yaml")
    ap.add_argument("--figs", default=None, help="figure directory (default by dataset)")
    a = ap.parse_args()
    root = Path(a.root)
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    block = cfg.get("bootstrap_block", cfg["horizon"])
    reservoir = cfg["dataset"] == "yuvacik"
    runs = collect(root)
    runs.to_csv(root / "all_runs.csv", index=False)
    t = table28(runs)
    t.to_csv(root / "table28.csv", index=False)
    hh = h2(root, runs, block)
    hh.to_csv(root / "h2_p3_vs_p2.csv", index=False)
    pp = pairs(root, runs, block)
    pp.to_csv(root / "pairs.csv", index=False)
    ps = pairs_summary(pp)
    ps.to_csv(root / "pairs_summary.csv", index=False)
    figs = Path(a.figs) if a.figs else (
        Path("outputs/figures") if reservoir else Path("outputs/figures") / cfg["dataset"])
    figs.mkdir(parents=True, exist_ok=True)
    fig_policy_tradeoff(t, figs / "policies_mae_retrains.png")
    fig_rolling_mae(root, runs, figs / "rolling_mae_policies_d7.png",
                    window=180 if reservoir else 30, sapanca=reservoir,
                    ylabel="MAE" if reservoir else "Error rate")
    if reservoir and (root / "P3_d7_s42").exists():
        fig_lagguard_timeline(root / "P3_d7_s42", cfg, figs / "lagguard_timeline_P3_d7_s42.png")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(t.to_string(index=False))
        print()
        if len(hh):
            print(hh.groupby("delay")[["diff_P3_minus_P2", "retrains_P3", "retrains_P2",
                                       "unnecessary_P3", "unnecessary_P2",
                                       "P3_significantly_worse"]].agg(
                {"diff_P3_minus_P2": "mean", "retrains_P3": "mean", "retrains_P2": "mean",
                 "unnecessary_P3": "mean", "unnecessary_P2": "mean",
                 "P3_significantly_worse": "sum"}).to_string())
        print()
        print(ps.to_string(index=False))
    print(f"{len(runs)} runs summarised -> {root}/table28.csv, h2_p3_vs_p2.csv, {figs}")


if __name__ == "__main__":
    main()
