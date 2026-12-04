"""Generate the Grafana dashboard observability/grafana/lagguard.json (report 3.3, FR9).

    uv run python scripts/make_dashboard.py observability/grafana/lagguard.json
"""
import json
import sys
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
pid = 0
def ts(title, targets, x, y, w=12, h=8, unit=None, thresholds=None, desc=""):
    global pid; pid += 1
    fc = {"defaults": {"custom": {"lineWidth": 2, "showPoints": "never"}}, "overrides": []}
    if unit: fc["defaults"]["unit"] = unit
    return {"id": pid, "type": "timeseries", "title": title, "description": desc, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h}, "fieldConfig": fc,
            "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                        "tooltip": {"mode": "multi"}},
            "targets": [{"datasource": DS, "refId": chr(65 + i), "expr": e, "legendFormat": l}
                        for i, (e, l) in enumerate(targets)]}
def stat(title, expr, x, y, w=6, h=4, unit=None, legend="", desc=""):
    global pid; pid += 1
    d = {"id": pid, "type": "stat", "title": title, "description": desc, "datasource": DS,
         "gridPos": {"x": x, "y": y, "w": w, "h": h},
         "fieldConfig": {"defaults": {"unit": unit or "none", "decimals": 0}, "overrides": []},
         "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value",
                     "graphMode": "none", "textMode": "value_and_name" if legend else "value"},
         "targets": [{"datasource": DS, "refId": "A", "expr": expr, "legendFormat": legend,
                      "instant": True}]}
    return d
R = '{run=~"$run"}'
panels = [
    stat("Simulated date of check", f"max(lagguard_simulated_time_seconds{R}) * 1000", 0, 0, unit="dateTimeAsIso"),
    stat("Champion model (replay index)", f"max(lagguard_champion_version{R})", 6, 0),
    stat("High drift now (1 = alarm)", f"max(lagguard_high_drift{R})", 12, 0),
    stat("LagGuard actions (since monitor start)", f"max by (action) (lagguard_actions_total{R})", 18, 0, legend="{{action}}"),
    ts("Feature drift score D vs tau_D", [(f"max by (run) (lagguard_drift_score{R})", "D"), (f"max by (run) (lagguard_drift_threshold{R})", "tau_D")], 0, 4,
       desc="Share of monitored features with PSI > 0.2 (Eq. 1); alarm when D >= tau_D (calibrated on 2009)."),
    ts("Prediction PSI vs tau_P", [(f"max by (run) (lagguard_prediction_psi{R})", "PSI_pred"), (f"max by (run) (lagguard_prediction_psi_threshold{R})", "tau_P")], 12, 4),
    ts("PSI per monitored feature", [(f"max by (feature) (lagguard_feature_psi{R})", "{{feature}}")], 0, 12, w=24, h=9),
    ts("MAE on available labels: current vs reference", [(f"max by (window) (lagguard_mae{R})", "{{window}}")], 0, 21),
    ts("Labelled forecasts in window (label delay)", [(f"max by (run) (lagguard_labelled_forecasts{R})", "labels")], 12, 21),
    ts("Serving: p95 latency of /predict", [("histogram_quantile(0.95, sum by (le) (rate(predict_latency_seconds_bucket[1m])))", "p95")], 0, 29, unit="s"),
    ts("Serving: requests per second by status", [("sum by (status) (rate(predict_requests_total[1m]))", "{{status}}")], 12, 29, unit="reqps"),
]
dash = {"uid": "lagguard", "title": "LagGuard drift and serving", "schemaVersion": 41, "version": 1,
        "editable": False, "refresh": "5s", "timezone": "utc", "time": {"from": "now-15m", "to": "now"},
        "description": "lagguard-monitor plays back the weekly checks of one replay run (2 s per check); values are the ones computed in the experiment.",
        "templating": {"list": [{"name": "run", "type": "query", "datasource": DS,
                                 "query": {"query": "label_values(lagguard_drift_score, run)", "refId": "run"},
                                 "refresh": 2, "includeAll": True, "multi": False,
                                 "current": {"text": "All", "value": "$__all"}}]},
        "panels": panels}
Path(sys.argv[1]).write_text(json.dumps(dash, indent=1) + "\n", encoding="utf-8")
