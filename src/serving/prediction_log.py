"""Prediction log (FR8; report Table 17).

Every forecast is stored with a UUID so that the label, which arrives late at
a(t) = t + h + d, can be joined later by the label store (report 5.3).
Stored in a SQLite file (data/predictions/log.db) mounted into the service. This is
enough for one service replica and for the offline replay; with several replicas
(Kubernetes, day 7) the same schema would move to the stack's PostgreSQL.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_log (
    prediction_id     TEXT PRIMARY KEY,
    issued_at         TEXT NOT NULL,      -- day t on which the forecast was made
    target_date       TEXT NOT NULL,      -- day t + h
    horizon           INTEGER NOT NULL,
    model_version     TEXT NOT NULL,      -- e.g. reservoir@champion:v1
    y_hat             REAL NOT NULL,
    feature_hash      TEXT NOT NULL,
    y_true            REAL,               -- empty until the label arrives
    label_arrived_at  TEXT,               -- a(t), Eq. 5
    logged_at         TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS ix_pred_target ON prediction_log(target_date);
"""


def feature_hash(features: dict[str, float | None], cols: list[str]) -> str:
    """Stable hash of the input vector (training-serving skew checks)."""
    vec = [None if features.get(c) is None else round(float(features[c]), 10) for c in cols]
    return hashlib.sha256(json.dumps(vec).encode()).hexdigest()[:16]


class PredictionLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def write(self, *, issued_at: str, target_date: str, horizon: int, model_version: str,
              y_hat: float, feature_hash: str) -> str:
        pid = str(uuid.uuid4())
        with self._conn() as c:
            c.execute(
                "INSERT INTO prediction_log (prediction_id, issued_at, target_date, horizon,"
                " model_version, y_hat, feature_hash) VALUES (?,?,?,?,?,?,?)",
                (pid, issued_at, target_date, horizon, model_version, y_hat, feature_hash))
        return pid

    def get(self, prediction_id: str) -> dict | None:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            row = c.execute("SELECT * FROM prediction_log WHERE prediction_id=?",
                            (prediction_id,)).fetchone()
        return dict(row) if row else None

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0]
