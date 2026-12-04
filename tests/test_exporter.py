"""lagguard-monitor exporter: values of the replay checks appear as metrics."""

import pandas as pd
from prometheus_client import CollectorRegistry, generate_latest

from src.monitoring.exporter import DriftExporter


def _checks():
    return pd.DataFrame({
        "t": ["2010-01-01", "2010-01-08"],
        "D": [0.5, 0.9], "psi_pred": [1.0, 4.0], "high_drift": [False, True],
        "mae_cur": [0.02, float("nan")], "mae_ref": [0.01, 0.01], "n_lab": [77, 84],
        "champion": [0, 1], "action": ["NO-OP", "RETRAIN"],
        "psi__inflow": [0.1, 0.5], "psi__rain_basin": [0.0, 0.3],
    })


def _val(text: str, prefix: str) -> float:
    line = next(ln for ln in text.splitlines() if ln.startswith(prefix))
    return float(line.rsplit(" ", 1)[1])


def test_exporter_steps_and_wraps():
    reg = CollectorRegistry()
    exp = DriftExporter(_checks(), tau_D=0.79, tau_P=3.24, run="r", registry=reg)
    assert exp.features == ["inflow", "rain_basin"]
    exp.step()
    exp.step()
    txt = generate_latest(reg).decode()
    assert _val(txt, 'lagguard_drift_score{run="r"}') == 0.9
    assert _val(txt, 'lagguard_drift_threshold{run="r"}') == 0.79
    assert _val(txt, 'lagguard_high_drift{run="r"}') == 1.0
    assert _val(txt, 'lagguard_feature_psi{feature="inflow",run="r"}') == 0.5
    assert _val(txt, 'lagguard_actions_total{action="RETRAIN",run="r"}') == 1.0
    assert _val(txt, 'lagguard_actions_total{action="ESCALATE",run="r"}') == 0.0
    assert _val(txt, 'lagguard_simulated_time_seconds{run="r"}') == pd.Timestamp(
        "2010-01-08").timestamp()
    assert exp.i == 0                       # wrapped around for the next pass
