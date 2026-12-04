"""LagGuard decision rule (report 5.4, Algorithm 1).

At every check time t:

   1  if t - t_retrain < C                          -> NO-OP      (cooldown)
   3  Delta P on the labelled forecasts of W_cur, 95% block-bootstrap CI [lo, hi]
   4  if lo > delta_P * MAE_ref                     -> RETRAIN    (routine label check)
   5  if D(t) >= tau_D or PSI_pred(t) > tau_P       (drift is high)
   6      t_watch <- t if not set                   (alarm starts)
   7      L(t) = label coverage of forecasts issued since t_watch
   8      if L(t) < tau_L:
   9          if t - t_watch > T_max                -> ESCALATE
  10          -> WATCH
  11      Delta P on labelled forecasts issued since t_watch, CI [lo_A, hi_A]
  12      t_watch <- none
  13      if lo_A > delta_P * MAE_ref               -> RETRAIN    (actual drift)
  14      -> NO-OP                                  (virtual drift)
  15  t_watch <- none; -> NO-OP                     (no drift)

delta_P is a share of MAE_ref (initially 10%, report Listing 2). The controller is
pure: it sees only what the monitoring layer gives it at time t (`LagGuardInputs`),
so it cannot look at labels that have not arrived.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.monitoring.stats import block_bootstrap_mean_ci

NOOP, WATCH, RETRAIN, ESCALATE = "NO-OP", "WATCH", "RETRAIN", "ESCALATE"


@dataclass
class LagGuardConfig:
    tau_D: float = 0.2
    tau_P: float = 0.2          # threshold on PSI of the prediction stream
    tau_L: float = 0.5
    delta_P: float = 0.10       # share of MAE_ref
    T_max: int = 30
    cooldown: int = 30
    block: int = 7              # bootstrap block length = horizon h
    w_cur: int = 90

    @classmethod
    def from_cfg(cls, cfg: dict) -> LagGuardConfig:
        lg = cfg["lagguard"]
        return cls(tau_D=lg["tau_D"], tau_P=lg.get("tau_P", 0.2), tau_L=lg["tau_L"],
                   delta_P=lg["delta_P"], T_max=lg["T_max"], cooldown=lg["cooldown"],
                   block=cfg.get("bootstrap_block", cfg["horizon"]),
                   w_cur=cfg["monitoring"]["w_cur"])


@dataclass
class LagGuardInputs:
    t: pd.Timestamp
    last_retrain: pd.Timestamp
    D: float
    psi_pred: float
    mae_ref: float
    errors_since: Callable[[pd.Timestamp], np.ndarray]   # labelled |errors| of origins in [s, t)
    coverage_since: Callable[[pd.Timestamp], float]      # L(t) for origins in [s, t)


@dataclass
class Decision:
    action: str
    reason: str
    info: dict = field(default_factory=dict)


def degradation(errors: np.ndarray, mae_ref: float, block: int, seed: int = 0):
    """Delta P = MAE - MAE_ref with its block-bootstrap CI; None if too few labels."""
    errors = np.asarray(errors, float)
    errors = errors[~np.isnan(errors)]
    if len(errors) < 2 * block or not np.isfinite(mae_ref):
        return None
    lo, hi = block_bootstrap_mean_ci(errors - mae_ref, block, seed=seed)
    return float(errors.mean() - mae_ref), lo, hi, len(errors)


class LagGuard:
    def __init__(self, cfg: LagGuardConfig, seed: int = 0):
        self.cfg = cfg
        self.seed = seed
        self.t_watch: pd.Timestamp | None = None

    def decide(self, x: LagGuardInputs) -> Decision:
        c, t = self.cfg, x.t
        margin = c.delta_P * x.mae_ref
        if (t - x.last_retrain).days < c.cooldown:                                   # 1
            return Decision(NOOP, "cooldown")
        routine = degradation(x.errors_since(t - pd.Timedelta(days=c.w_cur)),       # 3
                              x.mae_ref, c.block, self.seed)
        info = {"dP": routine[0] if routine else np.nan,
                "dP_lo": routine[1] if routine else np.nan, "margin": margin}
        if routine and routine[1] > margin:                                          # 4
            self.t_watch = None
            return Decision(RETRAIN, "routine label check: degradation confirmed", info)
        high = x.D >= c.tau_D or (np.isfinite(x.psi_pred) and x.psi_pred > c.tau_P)  # 5
        if high:
            if self.t_watch is None:                                                 # 6
                self.t_watch = t
            L = x.coverage_since(self.t_watch)                                       # 7
            info.update(L=L, t_watch=self.t_watch)
            if L < c.tau_L:                                                          # 8
                if (t - self.t_watch).days > c.T_max:                                # 9
                    self.t_watch = None
                    return Decision(ESCALATE, "drift high, labels missing beyond T_max", info)
                return Decision(WATCH, "drift high, waiting for labels", info)       # 10
            after = degradation(x.errors_since(self.t_watch), x.mae_ref,             # 11
                                c.block, self.seed)
            self.t_watch = None                                                      # 12
            info.update(dP_A=after[0] if after else np.nan,
                        dP_A_lo=after[1] if after else np.nan)
            if after and after[1] > margin:                                          # 13
                return Decision(RETRAIN, "actual drift: post-alarm degradation confirmed", info)
            return Decision(NOOP, "virtual drift: no confirmed degradation", info)   # 14
        self.t_watch = None                                                          # 15
        return Decision(NOOP, "no drift", info)
