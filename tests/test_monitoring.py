"""Monitoring tests: drift detectors on synthetic shifts, seasonal reference,
label delay (no label before a(t)) and a replay smoke test (report 5.2-5.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift import AdwinMonitor, feature_drift, ks, psi
from src.monitoring.labels import LabelStore, arrival_dates, delay_label, parse_delay
from src.monitoring.policies import ScheduledPolicy, StaticPolicy
from src.monitoring.reference import seasonal_reference_mask
from src.monitoring.replay import retrain_split, run_replay

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- drift

def test_psi_near_zero_for_same_distribution():
    a, b = RNG.normal(size=5000), RNG.normal(size=5000)
    assert psi(a, b) < 0.02


def test_psi_flags_a_mean_shift():
    a, b = RNG.normal(size=2000), RNG.normal(loc=1.0, size=2000)
    assert psi(a, b) > 0.2


def test_psi_constant_reference_does_not_crash():
    assert psi(np.zeros(100), np.zeros(50)) < 0.01
    assert psi(np.zeros(100), np.ones(50)) > 0.2


def test_ks_detects_shift_and_handles_short_samples():
    _, p = ks(RNG.normal(size=300), RNG.normal(loc=0.8, size=300))
    assert p < 1e-6
    assert np.isnan(ks([1, 2], [3, 4])[1])


def test_feature_drift_bonferroni_and_D():
    n = 400
    ref = pd.DataFrame({f"x{i}": RNG.normal(size=n) for i in range(10)})
    cur = pd.DataFrame({f"x{i}": RNG.normal(size=n) for i in range(10)})
    cur["x0"] += 2.0
    cur["x1"] += 2.0
    r = feature_drift(ref, cur, list(ref.columns))
    assert r.m == 10
    assert {"x0", "x1"} <= set(r.flagged)
    assert r.D == pytest.approx(len(r.flagged) / 10)
    assert r.D <= 0.3                      # unchanged features mostly stay unflagged
    # Bonferroni: a p-value between alpha/m and alpha must NOT flag
    assert not ((r.table["ks_p"] > 0.05 / 10) & r.table["ks_flag"]).any()


def test_adwin_detects_a_mean_shift_but_not_a_stationary_stream():
    stable = AdwinMonitor(0.002)
    for i, v in enumerate(RNG.normal(0, 0.1, 2000)):
        stable.update(i, v)
    assert len(stable.detections) == 0
    shifted = AdwinMonitor(0.002)
    stream = np.r_[RNG.normal(0, 0.1, 1000), RNG.normal(1, 0.1, 1000)]
    for i, v in enumerate(stream):
        shifted.update(pd.Timestamp("2010-01-01") + pd.Timedelta(days=i), v)
    assert shifted.detections and shifted.detections[0] >= pd.Timestamp("2010-01-01") + pd.Timedelta(days=1000)


# ---------------------------------------------------------------- reference window

def test_seasonal_reference_same_calendar_period_in_training_years():
    idx = pd.date_range("2006-01-01", "2012-12-31")
    m = seasonal_reference_mask(idx, pd.Timestamp("2010-07-01"), 90,
                                pd.Timestamp("2006-01-01"), pd.Timestamp("2008-12-31"))
    sel = idx[m.to_numpy()]
    assert set(sel.year) == {2006, 2007, 2008}
    assert set(sel.month) <= {4, 5, 6}
    assert sel.max() < pd.Timestamp("2009-01-01")


def test_seasonal_reference_year_wrap():
    idx = pd.date_range("2006-01-01", "2012-12-31")
    m = seasonal_reference_mask(idx, pd.Timestamp("2010-02-01"), 90,
                                pd.Timestamp("2006-01-01"), pd.Timestamp("2008-12-31"))
    sel = idx[m.to_numpy()]
    assert set(sel.month) <= {11, 12, 1}
    # window Nov-2005..Jan-2006 lies partly before training: excluded
    assert sel.min() >= pd.Timestamp("2006-11-03")
    assert len(sel) == 2 * 90


# ---------------------------------------------------------------- label delay

def test_fixed_delay_arrival():
    td = pd.Series(pd.date_range("2010-01-08", periods=5))
    a = arrival_dates(td, "7")
    assert ((a - td).dt.days == 7).all()


def test_uniform_delay_bounds_and_seed():
    td = pd.Series(pd.date_range("2010-01-01", periods=2000))
    a1, a2 = arrival_dates(td, "u1-30", seed=3), arrival_dates(td, "u1-30", seed=3)
    d = (a1 - td).dt.days
    assert d.min() >= 1 and d.max() <= 30 and d.nunique() == 30
    assert a1.equals(a2)
    assert parse_delay({"mode": "uniform", "low": 1, "high": 30})["high"] == 30
    assert delay_label("u1-30") == "du1-30" and delay_label("7") == "d7"


def test_label_store_never_shows_a_label_before_arrival():
    origin = pd.date_range("2010-01-01", periods=60)
    f = pd.DataFrame({"target_date": origin + pd.Timedelta(days=7)}, index=origin)
    f["y_true"] = np.arange(60, dtype=float)
    f["arrival"] = arrival_dates(f["target_date"], "7")
    s = LabelStore(f)
    asof = pd.Timestamp("2010-02-01")
    y = s.y_true_asof(asof)
    assert y[f["arrival"] > asof].isna().all()
    assert y[f["arrival"] <= asof].notna().all()
    # forecasts issued 2010-01-01..2010-01-31: arrived iff origin + 14 <= 2010-02-01
    assert s.coverage(asof, pd.Timestamp("2010-01-01")) == pytest.approx(18 / 31)


# ---------------------------------------------------------------- replay

class MeanDelta:
    def __init__(self, tr):
        self.d = float(tr["delta"].mean())

    def predict(self, _ctx, df):
        return np.clip(df["y_now"].to_numpy() + self.d, 0, 1)


def _synthetic(h=7):
    idx = pd.date_range("2006-01-01", "2011-12-31")
    t = np.arange(len(idx))
    y = 0.6 + 0.2 * np.sin(2 * np.pi * t / 365.25) + RNG.normal(0, 0.01, len(idx))
    y[idx >= "2010-06-01"] -= 0.15                     # a level shift during the replay
    s = pd.Series(np.clip(y, 0, 1), index=idx)
    f = pd.DataFrame({"y_now": s, "x1": RNG.normal(size=len(idx)),
                      "doy_sin": np.sin(2 * np.pi * idx.day_of_year / 365.25)}, index=idx)
    f["target"] = s.shift(-h)
    f["target_date"] = idx + pd.Timedelta(days=h)
    f["delta"] = f["target"] - f["y_now"]
    return f.iloc[:-h], ["y_now", "x1", "doy_sin"]


def _run(policy):
    f, cols = _synthetic()
    return run_replay(f, cols, policy, MeanDelta, ("2006-01-01", "2008-12-31"),
                      ("2009-01-01", "2009-12-31"), ("2010-01-01", "2011-06-30"),
                      delay="7", log=lambda *_: None)


def test_replay_p0_never_retrains():
    r = _run(StaticPolicy())
    assert r.summary["n_retrains"] == 0
    assert (r.predictions["model_version"] == 0).all()
    assert r.predictions["y_pred"].notna().all()
    assert r.checks["t"].diff().dropna().dt.days.eq(7).all()


def test_replay_p1_retrains_on_schedule_without_leakage():
    r = _run(ScheduledPolicy(30))
    rt = r.events[r.events["event"] == "retrain"]
    assert len(rt) >= 15
    assert rt["t"].diff().dropna().dt.days.ge(30).all()
    assert (pd.to_datetime(rt["train_end"]) < pd.to_datetime(rt["eval_start"])).all()
    assert (pd.to_datetime(rt["eval_end"]) + pd.Timedelta(days=7 + 7) <= rt["t"]).all()
    # the last retrain can fall after the last scored origin (target date beyond the replay end)
    assert r.predictions["model_version"].max() >= len(rt) - 1


def test_retrain_split_respects_visibility():
    f, _ = _synthetic()
    f["arrival"] = arrival_dates(f["target_date"], "30")
    t = pd.Timestamp("2010-06-01")
    tr, ev = retrain_split(f, f["arrival"] <= t, pd.Timestamp("2006-01-01"), 30)
    assert (tr["arrival"] <= t).all() and (ev["arrival"] <= t).all()
    assert tr["target_date"].max() < ev.index.min()
    assert ev.index.nunique() == 30
