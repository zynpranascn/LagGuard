"""Monitoring tests: drift detectors on synthetic shifts, seasonal reference,
label delay (no label before a(t)) and a replay smoke test (report 5.2-5.6)."""

from __future__ import annotations

from typing import ClassVar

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


def test_psi_constant_reference_both_directions():
    assert psi(np.zeros(100), np.zeros(50)) < 0.01
    assert psi(np.zeros(100), np.ones(50)) > 0.2
    assert psi(np.ones(100), np.zeros(50)) > 0.2


def test_psi_zero_inflated_feature_two_quantile_edges():
    """Reviewer finding: with ~93% zeros the reference quantiles collapse to two
    values; PSI must still see a shift to 'always positive' (was 0.0 before)."""
    ref = np.r_[np.zeros(250), np.full(20, 15.0)]
    assert psi(ref, ref) < 0.01
    assert psi(ref, np.full(90, 15.0)) > 0.2
    # an emptied 7% bin still scores ~0.49: PSI is sensitive to EPS for empty bins
    # (documented property of the index, noted for the 2009 calibration)
    assert 0.2 < psi(ref, np.zeros(90)) < psi(ref, np.full(90, 15.0))


def test_psi_binary_indicator():
    ref = np.r_[np.zeros(189), np.ones(81)]        # 30% ones
    assert psi(ref, np.r_[np.zeros(63), np.ones(27)]) < 0.01
    assert psi(ref, np.ones(90)) > 0.2
    assert psi(ref, np.zeros(90)) > 0.2


def test_psi_distributions_sum_to_one_after_eps():
    from src.monitoring.drift import EPS, psi_bins
    ref = RNG.normal(size=500)
    assert len(psi_bins(ref)) == 9                 # 10 bins
    # all current mass in one bin: bounded, not inflated by un-normalised EPS
    v = psi(ref, np.full(90, 10.0))
    assert np.isfinite(v) and v < 10 * np.log(1 / EPS)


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


def test_bonferroni_threshold_is_alpha_over_m():
    """A KS p-value between alpha/m and alpha must not flag; below alpha/m it must."""
    rng = np.random.default_rng(7)
    base = rng.normal(size=300)
    ref = pd.DataFrame({"x": base})
    # find shifts giving p in (alpha/m, alpha) and p < alpha/m deterministically
    mid = next(s for s in np.arange(0.01, 1, 0.01)
               if 0.05 / 10 < ks(base, base[:200] + s)[1] < 0.05)
    big = next(s for s in np.arange(0.01, 2, 0.01) if ks(base, base[:200] + s)[1] < 0.05 / 10)
    cols = ["x"] + [f"n{i}" for i in range(9)]     # m = 10
    for c in cols[1:]:
        ref[c] = 0.0
    cur_mid = pd.DataFrame({c: 0.0 for c in cols}, index=range(200)); cur_mid["x"] = base[:200] + mid
    cur_big = cur_mid.copy(); cur_big["x"] = base[:200] + big
    t_mid = feature_drift(ref, cur_mid, cols, psi_threshold=np.inf).table.loc["x"]
    t_big = feature_drift(ref, cur_big, cols, psi_threshold=np.inf).table.loc["x"]
    assert 0.005 < t_mid["ks_p"] < 0.05 and not t_mid["ks_flag"]
    assert t_big["ks_p"] < 0.005 and t_big["ks_flag"]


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
    seeds: ClassVar[list] = []

    def __init__(self, tr, seed=None):
        self.d = float(tr["delta"].mean())
        MeanDelta.seeds.append(seed)

    def predict(self, _ctx, df):
        return np.clip(df["y_now"].to_numpy() + self.d, 0, 1)


def _synthetic(h=7):
    idx = pd.date_range("2006-01-01", "2011-12-31")
    t = np.arange(len(idx))
    y = 0.6 + 0.2 * np.sin(2 * np.pi * t / 365.25) + RNG.normal(0, 0.01, len(idx))
    # actual drift (report S3): an extra daily withdrawal from June 2010 changes the
    # dynamics, so a model of the daily change stays wrong until it is retrained
    after = np.asarray(idx >= "2010-06-01")
    y[after] -= 0.001 * np.arange(after.sum())
    s = pd.Series(np.clip(y, 0, 1), index=idx)
    f = pd.DataFrame({"y_now": s, "x1": RNG.normal(size=len(idx)),
                      "doy_sin": np.sin(2 * np.pi * idx.day_of_year / 365.25)}, index=idx)
    f["target"] = s.shift(-h)
    f["target_date"] = idx + pd.Timedelta(days=h)
    f["delta"] = f["target"] - f["y_now"]
    return f.iloc[:-h], ["y_now", "x1", "doy_sin"]


def _run(policy, delay="7", seed=42):
    f, cols = _synthetic()
    return run_replay(f, cols, policy, MeanDelta, ("2006-01-01", "2008-12-31"),
                      ("2009-01-01", "2009-12-31"), ("2010-01-01", "2011-06-30"),
                      delay=delay, seed=seed, log=lambda *_: None)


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


def test_seed_reaches_the_model():
    """Reviewer finding: --seed only changed the label delay, not the model."""
    MeanDelta.seeds = []
    _run(ScheduledPolicy(30), seed=5)
    assert MeanDelta.seeds and set(MeanDelta.seeds) == {5}


def test_replay_random_delay_keeps_full_eval_set_and_no_leak():
    r = _run(ScheduledPolicy(30), delay="u1-30", seed=3)
    rt = r.events[r.events["event"] == "retrain"]
    assert len(rt) >= 10
    assert (pd.to_datetime(rt["train_end"]) < pd.to_datetime(rt["eval_start"])).all()
    f, _ = _synthetic()
    arr = arrival_dates(f["target_date"], "u1-30", 3)
    for _, e in rt.iterrows():                      # every eval origin's label had arrived
        ev = arr.loc[pd.Timestamp(e["eval_start"]):pd.Timestamp(e["eval_end"])]
        assert (ev <= e["t"]).sum() == 30


def test_retrain_skipped_when_too_little_data():
    f, _ = _synthetic()
    f["arrival"] = arrival_dates(f["target_date"], "7")
    tr, ev = retrain_split(f, f["arrival"] <= pd.Timestamp("2006-01-20"), pd.Timestamp("2006-01-01"), 30)
    assert len(ev) < 30 or len(tr) < 365


def test_retrain_split_respects_visibility():
    f, _ = _synthetic()
    f["arrival"] = arrival_dates(f["target_date"], "30")
    t = pd.Timestamp("2010-06-01")
    tr, ev = retrain_split(f, f["arrival"] <= t, pd.Timestamp("2006-01-01"), 30)
    assert (tr["arrival"] <= t).all() and (ev["arrival"] <= t).all()
    assert tr["target_date"].max() < ev.index.min()
    assert len(ev) == 30


# ---------------------------------------------------------------- comparison CI

def test_block_bootstrap_ci_covers_mean_and_detects_shift():
    from src.monitoring.compare import block_bootstrap_mean_ci
    rng = np.random.default_rng(1)
    noise = pd.Series(rng.normal(0, 1, 2000)).rolling(7, min_periods=1).mean().to_numpy()
    lo, hi = block_bootstrap_mean_ci(noise, 7)
    assert lo < 0 < hi
    lo, hi = block_bootstrap_mean_ci(noise + 0.5, 7)
    assert lo > 0


def test_replay_lagguard_end_to_end_on_synthetic_shift():
    """P3 runs Algorithm 1 + gate inside the replay; the extra withdrawal from
    June 2010 must lead to at least one retraining decision, every retraining is
    gated, and the summary carries the Table 23 metrics."""
    from src.controller.lagguard import LagGuardConfig
    from src.monitoring.policies import LagGuardPolicy
    f, cols = _synthetic()
    pol = LagGuardPolicy(LagGuardConfig(tau_D=0.9, tau_P=5.0, w_cur=90, block=7), "P3", gated=True)
    r = run_replay(f, cols, pol, MeanDelta, ("2006-01-01", "2008-12-31"),
                   ("2009-01-01", "2009-12-31"), ("2010-01-01", "2011-06-30"), delay="7",
                   lineage={"data_md5": "x", "git_commit": "y"}, log=lambda *_: None)
    s = r.summary
    for k in ("n_retrains", "n_promoted", "n_unnecessary", "n_escalations", "false_alarm_rate_2010_2011"):
        assert k in s
    assert set(r.checks["action"]) <= {"NO-OP", "WATCH", "RETRAIN", "ESCALATE"}
    rt = r.events[r.events["event"] == "retrain"]
    assert len(rt) >= 1 and rt["gate_passed"].notna().all()
    assert (rt["promoted"] == rt["gate_passed"]).all()          # gated: promote iff gate passes
    assert r.checks["mae_ref"].notna().any()
