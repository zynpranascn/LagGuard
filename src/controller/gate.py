"""Promotion gate G1-G6 (report 5.6, Table 14), as applied in replay.

G7 (canary) needs the serving cluster and is tested separately (report 8.7).

  G1  data schema        the training snapshot passed schema validation
  G2  beats baseline     challenger MAE < persistence MAE on the evaluation window
  G3  reproducibility    two fits with the same data and seed: max |pred diff| < 1e-6
  G4  artefact integrity hash of the evaluated artefact = hash of the promoted one
  G5  lineage            data version and code commit are known
  G6  champion-challenger challenger MAE < champion MAE on the evaluation window AND
                         upper bound of the 95% block-bootstrap CI of the difference
                         (challenger - champion) < epsilon * champion MAE
"""

from __future__ import annotations

import hashlib
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.monitoring.stats import block_bootstrap_mean_ci


def artefact_hash(model) -> str:
    return hashlib.sha256(pickle.dumps(model)).hexdigest()[:16]


@dataclass
class GateResult:
    passed: bool
    checks: dict[str, bool]
    details: dict = field(default_factory=dict)

    @property
    def failed(self) -> list[str]:
        return [k for k, v in self.checks.items() if not v]


def evaluate_gate(challenger, champion, ev: pd.DataFrame, *, refit: Callable | None = None,
                  schema_ok: bool = True, lineage: dict | None = None,
                  epsilon: float = 0.02, block: int = 7, seed: int = 0,
                  promoted_hash: str | None = None) -> GateResult:
    """`ev`: evaluation window (features + `target`). `refit()` returns a second fit of
    the challenger with the same data and seed (G3); skipped (passes) if None."""
    y = ev["target"].to_numpy()
    p_ch = challenger.predict(None, ev)
    p_cp = champion.predict(None, ev)
    e_ch, e_cp = np.abs(p_ch - y), np.abs(p_cp - y)
    mae_ch, mae_cp = float(e_ch.mean()), float(e_cp.mean())
    mae_pers = float(np.abs(ev["y_now"].to_numpy() - y).mean())

    h_eval = artefact_hash(challenger)
    g3 = True
    if refit is not None:
        g3 = bool(np.max(np.abs(refit().predict(None, ev) - p_ch)) < 1e-6)
    try:
        lo, hi = block_bootstrap_mean_ci(e_ch - e_cp, block, seed=seed)
    except ValueError:
        lo, hi = np.nan, np.nan
    lineage = lineage or {}
    checks = {
        "G1": bool(schema_ok),
        "G2": mae_ch < mae_pers,
        "G3": g3,
        "G4": (promoted_hash or artefact_hash(challenger)) == h_eval,
        "G5": bool(lineage.get("data_md5")) and bool(lineage.get("git_commit")),
        "G6": bool(mae_ch < mae_cp and np.isfinite(hi) and hi < epsilon * mae_cp),
    }
    return GateResult(all(checks.values()), checks,
                      {"mae_challenger": mae_ch, "mae_champion": mae_cp,
                       "mae_persistence": mae_pers, "diff_ci_lo": lo, "diff_ci_hi": hi,
                       "hash": h_eval})
