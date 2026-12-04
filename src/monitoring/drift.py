"""Drift detectors (report 5.2, Equations 3, 4, 6).

* KS: two-sample Kolmogorov-Smirnov per feature; flagged when p < alpha / m
  (Bonferroni over the m monitored features).
* PSI: 10 quantile bins of the reference window; flagged when PSI > 0.2.
* D(t): share of monitored features flagged by KS or PSI (Eq. 6).
* `ks_step` (design v2): the KS test uses every ks_step-th day of both windows.
  Daily reservoir data are strongly autocorrelated, so KS on all days treats ~90
  near-copies as independent evidence and its p-values are far too small (issue I16).
  PSI is an effect size, not a test, and keeps all days.
* ADWIN (river, delta = 0.002) on a stream: the prediction stream or the
  absolute-error stream (the latter only as labels arrive).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4  # added to empty bins (report 5.2)


def psi_bins(ref: np.ndarray, bins: int = 10) -> np.ndarray:
    """Interior cut points of the reference quantile bins; bins are right-closed:
    (-inf, c1], (c1, c2], ..., (ck, inf).

    Ties (point masses such as "no snow" = 0, or a 0/1 indicator) collapse
    duplicate quantiles, so a zero-inflated feature still gets a bin for the zeros
    and one for the positives. A constant reference gets three bins: below, equal,
    above the constant.
    """
    lo, hi = ref.min(), ref.max()
    if lo == hi:
        return np.array([np.nextafter(lo, -np.inf), lo])
    return np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))


def psi(ref, cur, bins: int = 10) -> float:
    """Population Stability Index with quantile bins of the reference (Eq. 4).
    Empty bins get EPS and both distributions are renormalised to sum to 1."""
    ref = np.asarray(ref, float); cur = np.asarray(cur, float)
    ref = ref[~np.isnan(ref)]; cur = cur[~np.isnan(cur)]
    if len(ref) < bins or len(cur) == 0:
        return float("nan")
    cuts = psi_bins(ref, bins)
    k = len(cuts) + 1
    p = np.bincount(np.searchsorted(cuts, ref, side="left"), minlength=k) / len(ref)
    q = np.bincount(np.searchsorted(cuts, cur, side="left"), minlength=k) / len(cur)
    p, q = np.where(p == 0, EPS, p), np.where(q == 0, EPS, q)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def ks(ref, cur) -> tuple[float, float]:
    """KS statistic and p-value (Eq. 3); NaNs dropped."""
    ref = pd.Series(ref).dropna().to_numpy(); cur = pd.Series(cur).dropna().to_numpy()
    if len(ref) < 5 or len(cur) < 5:
        return float("nan"), float("nan")
    r = ks_2samp(ref, cur)
    return float(r.statistic), float(r.pvalue)


@dataclass
class DriftResult:
    table: pd.DataFrame          # one row per feature
    D: float                     # share of flagged features (Eq. 6)
    m: int

    @property
    def flagged(self) -> list[str]:
        return self.table.index[self.table["flagged"]].tolist()


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], alpha: float = 0.05,
                  psi_threshold: float = 0.2, bins: int = 10, ks_step: int = 1) -> DriftResult:
    m = len(cols)
    rows = {}
    ref_k, cur_k = (ref.iloc[::ks_step], cur.iloc[::ks_step]) if ks_step > 1 else (ref, cur)
    for c in cols:
        stat, p = ks(ref_k[c], cur_k[c])
        v = psi(ref[c], cur[c], bins)
        ks_flag = bool(p < alpha / m) if not np.isnan(p) else False
        psi_flag = bool(v > psi_threshold) if not np.isnan(v) else False
        rows[c] = {"ks_stat": stat, "ks_p": p, "ks_flag": ks_flag, "psi": v,
                   "psi_flag": psi_flag, "flagged": ks_flag or psi_flag}
    table = pd.DataFrame.from_dict(rows, orient="index")
    return DriftResult(table, float(table["flagged"].mean()) if m else 0.0, m)


class AdwinMonitor:
    """ADWIN over one stream; records the dates at which a change is detected."""

    def __init__(self, delta: float = 0.002):
        from river.drift import ADWIN
        self._adwin = ADWIN(delta=delta)
        self.detections: list[pd.Timestamp] = []

    def update(self, when, value: float) -> bool:
        if value is None or np.isnan(value):
            return False
        self._adwin.update(float(value))
        if self._adwin.drift_detected:
            self.detections.append(pd.Timestamp(when))
            return True
        return False
