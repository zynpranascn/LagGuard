"""Drift detectors (report 5.2, Equations 3, 4, 6).

* KS: two-sample Kolmogorov-Smirnov per feature; flagged when p < alpha / m
  (Bonferroni over the m monitored features).
* PSI: 10 quantile bins of the reference window; flagged when PSI > 0.2.
* D(t): share of monitored features flagged by KS or PSI (Eq. 6).
* ADWIN (river, delta = 0.002) on a stream: the prediction stream or the
  absolute-error stream (the latter only as labels arrive).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4  # added to empty bins (report 5.2)


def psi(ref, cur, bins: int = 10) -> float:
    """Population Stability Index with quantile bins of the reference (Eq. 4)."""
    ref = np.asarray(ref, float); cur = np.asarray(cur, float)
    ref = ref[~np.isnan(ref)]; cur = cur[~np.isnan(cur)]
    if len(ref) < bins or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:                       # constant reference (e.g. no snow all summer)
        same = np.isclose(cur, edges[0]).mean()
        p, q = np.array([1.0, EPS]), np.array([max(same, EPS), max(1 - same, EPS)])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, edges)[0] / len(ref)
        q = np.histogram(cur, edges)[0] / len(cur)
        p, q = np.where(p == 0, EPS, p), np.where(q == 0, EPS, q)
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
                  psi_threshold: float = 0.2, bins: int = 10) -> DriftResult:
    m = len(cols)
    rows = {}
    for c in cols:
        stat, p = ks(ref[c], cur[c])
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
