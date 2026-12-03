"""Retraining policies for the replay (report 5.6, Table 15).

Day 5 implements the two reference policies:

  P0  static     the initial champion is never retrained
  P1  scheduled  retrain every `every` days, promoted without a gate

P2 (drift trigger), P3 (LagGuard), P3-G and P4 plug into the same interface:
`extra_times` adds decision times to the weekly checks, `decide` maps the
monitoring state at time t to an action.
"""

from __future__ import annotations

import pandas as pd

NOOP, RETRAIN = "NO-OP", "RETRAIN"


class Policy:
    name = "base"
    gated = False

    def extra_times(self, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
        return []

    def decide(self, t: pd.Timestamp, state: dict) -> str:
        raise NotImplementedError


class StaticPolicy(Policy):
    name = "P0"

    def decide(self, t, state):
        return NOOP


class ScheduledPolicy(Policy):
    name = "P1"

    def __init__(self, every: int = 30):
        self.every = every

    def extra_times(self, start, end):
        return list(pd.date_range(start + pd.Timedelta(days=self.every), end, freq=f"{self.every}D"))

    def decide(self, t, state):
        last = state["last_retrain"]
        return RETRAIN if (t - last).days >= self.every else NOOP


def make_policy(name: str, cfg: dict) -> Policy:
    if name == "P0":
        return StaticPolicy()
    if name == "P1":
        return ScheduledPolicy(cfg.get("schedule_every", 30))
    raise ValueError(f"policy {name!r} not implemented yet (day 6: P2, P3, P3-G, P4)")
