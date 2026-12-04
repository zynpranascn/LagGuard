"""lagguard-monitor: drift and LagGuard decisions as Prometheus metrics (report 3.3, FR9).

Plays back the monitoring checks of one replay run (`checks.csv` written by
`src.monitoring.replay`) at a fixed wall-clock pace and exposes, for the current
check, the drift score D and its threshold, the prediction PSI and its threshold,
the PSI of every monitored feature, the label-based MAE (current vs reference),
the champion version and counters of LagGuard actions. Prometheus scrapes
/metrics; the Grafana dashboard (observability/grafana.yaml) plots them.

The values are the ones computed in the replay (no recomputation here), so the
dashboard shows exactly what the experiments measured, compressed in time:
one weekly check per `--step` seconds. After the last check it starts again.

    uv run python -m src.monitoring.exporter --checks outputs/v2/replay/P3_d7_s42/checks.csv \
        --config configs/yuvacik_v2.yaml --port 9100 --step 2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml
from prometheus_client import CollectorRegistry, Counter, Gauge, start_http_server

ACTIONS = ("NO-OP", "WATCH", "RETRAIN", "ESCALATE")


class DriftExporter:
    """Prometheus metrics for one replay run, advanced one check at a time."""

    def __init__(self, checks: pd.DataFrame, tau_D: float, tau_P: float,
                 run: str = "", registry: CollectorRegistry | None = None):
        self.checks = checks.reset_index(drop=True)
        self.features = [c.removeprefix("psi__") for c in checks.columns if c.startswith("psi__")]
        self.i = 0
        reg = registry or CollectorRegistry()
        self.registry = reg
        lab = ["run"]
        self.run = run
        g = lambda name, doc, extra=(): Gauge(name, doc, lab + list(extra), registry=reg)
        self.m_D = g("lagguard_drift_score", "Share of monitored features with PSI > 0.2 (D)")
        self.m_tauD = g("lagguard_drift_threshold", "Calibrated threshold tau_D")
        self.m_P = g("lagguard_prediction_psi", "PSI of predictions vs reference")
        self.m_tauP = g("lagguard_prediction_psi_threshold", "Calibrated threshold tau_P")
        self.m_high = g("lagguard_high_drift", "1 if D >= tau_D or PSI_pred > tau_P")
        self.m_feat = g("lagguard_feature_psi", "PSI of one monitored feature", ["feature"])
        self.m_mae = g("lagguard_mae", "MAE on labels available at the check", ["window"])
        self.m_lab = g("lagguard_labelled_forecasts", "Labelled forecasts in the current window")
        self.m_champ = g("lagguard_champion_version", "Champion model index in the replay")
        self.m_t = g("lagguard_simulated_time_seconds", "Simulated date of the check (unix s)")
        self.m_idx = g("lagguard_check_index", "Index of the current check in the run")
        self.m_act = Counter("lagguard_actions", "LagGuard actions taken", lab + ["action"],
                             registry=reg)
        self.m_tauD.labels(run).set(tau_D)
        self.m_tauP.labels(run).set(tau_P)
        for a in ACTIONS:
            self.m_act.labels(run, a)           # export zeros from the start

    @staticmethod
    def _num(v) -> float:
        return float(v) if pd.notna(v) else float("nan")

    def step(self) -> pd.Series:
        """Publish the next check and return it (wraps around at the end)."""
        row = self.checks.iloc[self.i]
        r = self.run
        self.m_D.labels(r).set(self._num(row["D"]))
        self.m_P.labels(r).set(self._num(row["psi_pred"]))
        self.m_high.labels(r).set(1.0 if bool(row["high_drift"]) else 0.0)
        for f in self.features:
            self.m_feat.labels(r, f).set(self._num(row[f"psi__{f}"]))
        self.m_mae.labels(r, "current").set(self._num(row.get("mae_cur")))
        self.m_mae.labels(r, "reference").set(self._num(row.get("mae_ref")))
        self.m_lab.labels(r).set(self._num(row.get("n_lab")))
        self.m_champ.labels(r).set(self._num(row.get("champion")))
        self.m_t.labels(r).set(pd.Timestamp(row["t"]).timestamp())
        self.m_idx.labels(r).set(self.i)
        if row.get("action") in ACTIONS:
            self.m_act.labels(r, row["action"]).inc()
        self.i = (self.i + 1) % len(self.checks)
        return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True, help="checks.csv of a replay run")
    ap.add_argument("--config", required=True, help="config with monitoring tau_D / tau_P")
    ap.add_argument("--port", type=int, default=9100)
    ap.add_argument("--step", type=float, default=2.0, help="wall seconds per check")
    ap.add_argument("--run", default=None, help="run label (default: parent folder name)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    lg = cfg["lagguard"]
    checks = pd.read_csv(a.checks)
    run = a.run or Path(a.checks).parent.name
    exp = DriftExporter(checks, lg["tau_D"], lg["tau_P"], run=run)
    start_http_server(a.port, registry=exp.registry)
    print(f"lagguard-monitor: {len(checks)} checks of {run} on :{a.port}, {a.step}s per check",
          flush=True)
    while True:
        exp.step()
        time.sleep(a.step)


if __name__ == "__main__":
    main()
