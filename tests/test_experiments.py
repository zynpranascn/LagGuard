"""Tests for the secondary experiments: Diebold-Mariano test, drift injection
(report 8.6), config overrides (10.4), label outage (S5) and the constructed
challengers of the gate experiment (Table 29)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.controller.gate import evaluate_gate
from src.controller.gate_experiment import Inverted, Noisy, Offset
from src.monitoring.policies import StaticPolicy
from src.monitoring.replay import NEVER, apply_override, run_replay
from src.monitoring.scenarios import S3_WITHDRAWAL_M3D, capacity_hm3, inject
from src.monitoring.stats import diebold_mariano
from tests.test_monitoring import MeanDelta, _synthetic

RNG = np.random.default_rng(1)


# ------------------------------------------------------------ Diebold-Mariano

def test_dm_no_difference_for_identical_losses_distribution():
    a, b = np.abs(RNG.normal(size=2000)), np.abs(RNG.normal(size=2000))
    _stat, p = diebold_mariano(a, b, h=7)
    assert p > 0.01


def test_dm_detects_larger_loss_and_sign():
    a = np.abs(RNG.normal(size=2000)) + 0.3
    b = np.abs(RNG.normal(size=2000))
    stat, p = diebold_mariano(a, b, h=7)
    assert stat > 0 and p < 0.001
    stat2, _ = diebold_mariano(b, a, h=7)
    assert stat2 == pytest.approx(-stat)


def test_dm_is_more_conservative_with_autocorrelated_differences():
    """Overlapping h-step errors: HAC variance must widen the test."""
    e = np.convolve(RNG.normal(size=3000), np.ones(7), mode="valid") / 7
    d = 0.02 + e
    _, p1 = diebold_mariano(d, np.zeros_like(d), h=1)
    _, p7 = diebold_mariano(d, np.zeros_like(d), h=7)
    assert p7 > p1


# ------------------------------------------------------------ scenarios

def _raw():
    dates = pd.date_range("2016-01-01", "2018-12-31")
    n = len(dates)
    return pd.DataFrame({"date": dates, "fill_ratio": np.full(n, 0.8),
                         "useful_volume_hm3": np.full(n, 0.8 * 50.0),
                         "inflow_m3d": np.full(n, 400_000.0),
                         "temp_tepecik_c": np.full(n, 10.0)})


def test_capacity_from_volume_and_fill():
    assert capacity_hm3(_raw()) == pytest.approx(50.0)


def test_scenarios_change_nothing_before_t0():
    d = _raw()
    for s in ("S1", "S2", "S3", "S4"):
        x = inject(d, s, "2017-01-01")
        before = x["date"] < "2017-01-01"
        pd.testing.assert_frame_equal(x[before], d[before])


def test_s1_s2_values_and_s3_mass_balance():
    d = _raw()
    after = d["date"] >= "2017-01-01"
    assert (inject(d, "S1", "2017-01-01").loc[after, "temp_tepecik_c"] == 15.0).all()
    assert (inject(d, "S2", "2017-01-01").loc[after, "inflow_m3d"] == 400.0).all()
    x = inject(d, "S3", "2017-01-01")
    one_year = x.loc[x["date"] == "2017-12-31", "fill_ratio"].iloc[0]
    assert 0.8 - one_year == pytest.approx(365 * S3_WITHDRAWAL_M3D / 1e6 / 50.0)
    assert x["fill_ratio"].between(0, 1).all()


def test_s4_is_gradual_and_lowers_inflow_and_level():
    x = inject(_raw(), "S4", "2017-01-01").set_index("date")
    q = x["inflow_m3d"]
    assert q["2017-01-01"] > q["2017-07-01"] > q["2017-12-31"] >= q["2018-06-01"]
    assert q["2018-06-01"] == pytest.approx(0.9 * 400_000)
    assert x["fill_ratio"]["2018-06-01"] < x["fill_ratio"]["2017-06-01"] < 0.8


def test_unknown_scenario_rejected():
    with pytest.raises(ValueError):
        inject(_raw(), "S9", "2017-01-01")


# ------------------------------------------------------------ overrides, S5

def test_apply_override_parses_values_and_rejects_unknown_keys():
    cfg = {"lagguard": {"tau_L": 0.5}, "split": {"replay": ["a", "b"]}}
    apply_override(cfg, "lagguard.tau_L=0.7")
    apply_override(cfg, 'split.replay=["2010-01-01","2018-06-30"]')
    assert cfg["lagguard"]["tau_L"] == 0.7
    assert cfg["split"]["replay"] == ["2010-01-01", "2018-06-30"]
    with pytest.raises(KeyError):
        apply_override(cfg, "lagguard.tau_X=1")


def test_label_outage_no_label_after_t0_ever_visible():
    f, cols = _synthetic()
    r = run_replay(f, cols, StaticPolicy(), MeanDelta, ("2006-01-01", "2008-12-31"),
                   ("2009-01-01", "2009-12-31"), ("2010-01-01", "2011-06-30"),
                   delay="7", label_outage="2010-09-01", log=lambda *_: None)
    p = r.predictions
    assert (p.loc[p["target_date"] >= "2010-09-01", "arrival"] == NEVER).all()
    # the labelled window empties once the outage covers all of W_cur
    late = r.checks[r.checks["t"] >= pd.Timestamp("2010-12-15")]
    assert (late["n_lab"] == 0).all()


# ------------------------------------------------------------ gate experiment

class _Const:
    def __init__(self, v):
        self.v = v

    def predict(self, context, df):
        return np.full(len(df), self.v)


def _ev(n=60):
    y_now = np.full(n, 0.5)
    return pd.DataFrame({"y_now": y_now, "target": 0.5 + RNG.normal(0, 0.002, n)})


def test_constructed_challengers_behave_as_defined():
    ev = _ev()
    base = _Const(0.52)
    assert np.allclose(Offset(base, 0.01).predict(None, ev), 0.53)
    assert np.allclose(Inverted(base).predict(None, ev), 0.48)
    n1, n2 = Noisy(base, 0.01, 0).predict(None, ev), Noisy(base, 0.01, 0).predict(None, ev)
    assert np.array_equal(n1, n2) and not np.allclose(n1, 0.52)


def test_gate_rejects_offset_and_copy_of_a_good_champion():
    ev = _ev()
    champ = _Const(0.5)
    lineage = {"data_md5": "x", "git_commit": "y"}
    assert not evaluate_gate(champ, champ, ev, lineage=lineage).passed
    g = evaluate_gate(Offset(champ, 0.01), champ, ev, lineage=lineage)
    assert not g.passed and "G6" in g.failed
