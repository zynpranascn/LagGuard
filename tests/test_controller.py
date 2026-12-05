"""LagGuard (Algorithm 1) and promotion gate (Table 14) tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from src.controller.gate import artefact_hash, evaluate_gate
from src.controller.lagguard import (
    ESCALATE,
    NOOP,
    RETRAIN,
    WATCH,
    LagGuard,
    LagGuardConfig,
    LagGuardInputs,
)
from src.monitoring.policies import DriftTriggerPolicy, make_policy

T0 = pd.Timestamp("2012-01-01")
CFG = LagGuardConfig(tau_D=0.5, tau_P=1.0, tau_L=0.5, delta_P=0.10, T_max=30, cooldown=30,
                     block=7, w_cur=90)
RNG = np.random.default_rng(0)


def inputs(t=T0, D=0.0, psi_pred=0.0, err=0.01, n=80, mae_ref=0.01, L=1.0,
           last_retrain=None, err_after=None):
    if last_retrain is None:
        last_retrain = T0 - pd.Timedelta(days=365)
    e = np.abs(RNG.normal(err, err / 5, n))
    ea = e if err_after is None else np.abs(RNG.normal(err_after, err_after / 5, n))
    return LagGuardInputs(t, last_retrain, D, psi_pred, mae_ref,
                          errors_since=lambda s: ea if s > t - pd.Timedelta(days=89) else e,
                          coverage_since=lambda s: L)


def test_cooldown_blocks_everything():
    lg = LagGuard(CFG)
    d = lg.decide(inputs(D=1.0, err=0.05, last_retrain=T0 - pd.Timedelta(days=10)))
    assert d.action == NOOP and d.reason == "cooldown"


def test_routine_label_check_retrains_without_drift():
    """Line 4: actual drift that leaves inputs unchanged is caught from labels alone."""
    d = LagGuard(CFG).decide(inputs(D=0.0, err=0.02, mae_ref=0.01))
    assert d.action == RETRAIN and "routine" in d.reason


def test_no_drift_no_degradation_is_noop():
    lg = LagGuard(CFG)
    assert lg.decide(inputs(D=0.1, err=0.01)).action == NOOP
    assert lg.t_watch is None


def test_high_drift_without_labels_waits_then_escalates():
    lg = LagGuard(CFG)
    d = lg.decide(inputs(D=0.9, L=0.0))
    assert d.action == WATCH and lg.t_watch == T0
    d = lg.decide(inputs(t=T0 + pd.Timedelta(days=28), D=0.9, L=0.2))
    assert d.action == WATCH
    d = lg.decide(inputs(t=T0 + pd.Timedelta(days=35), D=0.9, L=0.2))
    assert d.action == ESCALATE and lg.t_watch is None


def test_prediction_psi_alone_raises_the_alarm():
    lg = LagGuard(CFG)
    assert lg.decide(inputs(D=0.0, psi_pred=2.0, L=0.0)).action == WATCH


def test_actual_drift_retrains_on_post_alarm_labels_only():
    lg = LagGuard(CFG)
    lg.decide(inputs(D=0.9, L=0.0))                                   # alarm starts at T0
    t = T0 + pd.Timedelta(days=28)
    # W_cur as a whole is not clearly worse, but the forecasts since the alarm are
    d = lg.decide(inputs(t=t, D=0.9, L=0.6, err=0.0105, err_after=0.03))
    assert d.action == RETRAIN and "actual drift" in d.reason and lg.t_watch is None


def test_virtual_drift_does_not_retrain():
    lg = LagGuard(CFG)
    lg.decide(inputs(D=0.9, L=0.0))
    d = lg.decide(inputs(t=T0 + pd.Timedelta(days=28), D=0.9, L=0.6, err=0.01, err_after=0.01))
    assert d.action == NOOP and "virtual" in d.reason


def test_too_few_labels_never_confirm_degradation():
    d = LagGuard(CFG).decide(inputs(D=0.0, err=0.05, n=5))
    assert d.action == NOOP


def test_drift_trigger_policy_p2():
    p = DriftTriggerPolicy(CFG)
    assert p.decide(inputs(D=0.9)).action == RETRAIN
    assert p.decide(inputs(D=0.1)).action == NOOP
    assert p.decide(inputs(D=0.9, last_retrain=T0 - pd.Timedelta(days=5))).action == NOOP


def test_policy_factory_and_p4_delay():
    with open("configs/yuvacik.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    assert cfg["lagguard"]["tau_D"] > 0.2 and "tau_P" in cfg["lagguard"]   # calibrated, frozen
    assert make_policy("P3", cfg).gated and not make_policy("P3-G", cfg).gated
    assert make_policy("P4", cfg).delay_override == "0"
    assert not make_policy("P2", cfg).gated and not make_policy("P1", cfg).gated
    with pytest.raises(ValueError):
        make_policy("P9", cfg)


# ---------------------------------------------------------------- gate

class Shift:
    """Model: y_now + constant change, plus optional noise (a degraded challenger)."""

    def __init__(self, d=0.0, noise=0.0, seed=0):
        self.d, self.noise, self.seed = d, noise, seed

    def predict(self, _ctx, df):
        r = np.random.default_rng(self.seed).normal(0, self.noise, len(df)) if self.noise else 0
        return np.clip(df["y_now"].to_numpy() + self.d + r, 0, 1)


def _eval_window(n=30):
    y_now = np.linspace(0.5, 0.6, n)
    return pd.DataFrame({"y_now": y_now, "target": y_now + 0.01},
                        index=pd.date_range("2012-01-01", periods=n))


LIN = {"data_md5": "abc", "git_commit": "123"}


def test_gate_accepts_a_better_challenger():
    g = evaluate_gate(Shift(0.01), Shift(0.0), _eval_window(), lineage=LIN,
                      refit=lambda: Shift(0.01))
    assert g.passed, g.failed


def test_gate_rejects_degraded_challenger_h3():
    """H3: a deliberately degraded challenger is always rejected."""
    for noise in (0.005, 0.02, 0.05):
        g = evaluate_gate(Shift(0.01, noise=noise), Shift(0.01), _eval_window(),
                          lineage=LIN)
        assert not g.passed and "G6" in g.failed


def test_gate_g2_g3_g4_g5():
    ev = _eval_window()
    assert "G2" in evaluate_gate(Shift(-0.02), Shift(-0.03), ev, lineage=LIN).failed
    assert "G3" in evaluate_gate(Shift(0.01), Shift(0.0), ev, lineage=LIN,
                                 refit=lambda: Shift(0.011)).failed
    assert "G4" in evaluate_gate(Shift(0.01), Shift(0.0), ev, lineage=LIN,
                                 promoted_hash="deadbeef").failed
    assert "G5" in evaluate_gate(Shift(0.01), Shift(0.0), ev, lineage={}).failed
    assert artefact_hash(Shift(0.01)) == artefact_hash(Shift(0.01))


def test_gate_g6b_sanity_backtest():
    """G6b: lucky on the 30-day window, but the procedure's shadow fit is worse on 90."""
    ev, ev90 = _eval_window(), _eval_window(90)
    good = evaluate_gate(Shift(0.01), Shift(0.0), ev, lineage=LIN, sanity=(Shift(0.01), ev90))
    assert good.passed and good.checks["G6b"]
    assert good.details["mae_shadow_long"] < good.details["mae_champion_long"]
    bad = evaluate_gate(Shift(0.01), Shift(0.0), ev, lineage=LIN, sanity=(Shift(0.03), ev90))
    assert not bad.passed and bad.failed == ["G6b"]
    # without the sanity argument G6b is not part of the gate (backward compatible)
    assert "G6b" not in evaluate_gate(Shift(0.01), Shift(0.0), ev, lineage=LIN).checks
