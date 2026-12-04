"""Retraining policies (report 5.7, Table 15).

  P0    static          never retrain
  P1    scheduled       retrain every 30 days, no gate
  P2    drift trigger   retrain when drift is high (Eq. 6), cooldown C, no gate (AutoDrift)
  P3    LagGuard        Algorithm 1, promotion gate G1-G6
  P3-G  LagGuard        Algorithm 1, challenger always promoted (ablation)
  P4    oracle          Algorithm 1 + gate with d = 0 (labels as early as possible)

All policies share data, features, model, hyperparameters and the retraining
procedure; they differ only in when they retrain and whether the gate is used.
`decide(inputs)` gets a `LagGuardInputs` (what monitoring knows at t) and returns a
`Decision`. RETRAIN and ESCALATE both lead to a retraining (ESCALATE through the
simulated operator, report 5.4).
"""

from __future__ import annotations

import pandas as pd

from src.controller.lagguard import (ESCALATE, NOOP, RETRAIN, WATCH, Decision, LagGuard,
                                     LagGuardConfig, LagGuardInputs)

__all__ = ["NOOP", "WATCH", "RETRAIN", "ESCALATE", "Policy", "make_policy"]


class Policy:
    name = "base"
    gated = False
    delay_override: str | None = None       # P4: labels with d = 0

    def extra_times(self, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
        return []

    def decide(self, x: LagGuardInputs) -> Decision:
        raise NotImplementedError


class StaticPolicy(Policy):
    name = "P0"

    def decide(self, x):
        return Decision(NOOP, "static")


class ScheduledPolicy(Policy):
    name = "P1"

    def __init__(self, every: int = 30):
        self.every = every
        self._schedule: set[pd.Timestamp] = set()

    def extra_times(self, start, end):
        times = list(pd.date_range(start + pd.Timedelta(days=self.every), end,
                                   freq=f"{self.every}D"))
        self._schedule = set(times)
        return times

    def decide(self, x):
        return Decision(RETRAIN, "schedule") if x.t in self._schedule else Decision(NOOP, "schedule")


class DriftTriggerPolicy(Policy):
    name = "P2"

    def __init__(self, cfg: LagGuardConfig):
        self.cfg = cfg

    def decide(self, x):
        if (x.t - x.last_retrain).days < self.cfg.cooldown:
            return Decision(NOOP, "cooldown")
        if x.D >= self.cfg.tau_D or x.psi_pred > self.cfg.tau_P:
            return Decision(RETRAIN, "drift high")
        return Decision(NOOP, "no drift")


class LagGuardPolicy(Policy):
    def __init__(self, cfg: LagGuardConfig, name: str = "P3", gated: bool = True,
                 seed: int = 0):
        self.name, self.gated = name, gated
        self.controller = LagGuard(cfg, seed)
        if name == "P4":
            self.delay_override = "0"

    def decide(self, x):
        return self.controller.decide(x)


def make_policy(name: str, cfg: dict, seed: int = 0) -> Policy:
    lg = LagGuardConfig.from_cfg(cfg)
    if name == "P0":
        return StaticPolicy()
    if name == "P1":
        return ScheduledPolicy(cfg.get("policies", {}).get("schedule_every", 30))
    if name == "P2":
        return DriftTriggerPolicy(lg)
    if name == "P3":
        return LagGuardPolicy(lg, "P3", gated=True, seed=seed)
    if name in ("P3-G", "P3G"):
        return LagGuardPolicy(lg, "P3-G", gated=False, seed=seed)
    if name == "P4":
        return LagGuardPolicy(lg, "P4", gated=True, seed=seed)
    raise ValueError(f"unknown policy {name!r}")
