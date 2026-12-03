"""Shared settings for the LagGuard DAGs (not a DAG itself)."""

from __future__ import annotations

import os

import pendulum
from airflow.sdk import Asset

HOME = os.environ.get("LAGGUARD_HOME", "/opt/lagguard")
CONFIG = "configs/yuvacik.yaml"

# Every task: strict bash, project root, project venv first on PATH.
PRE = f"set -euo pipefail; cd {HOME}; export PATH=/opt/lagguard-env/.venv/bin:$PATH; "

# The validated, versioned dataset. Producing it triggers train_and_register.
PROCESSED = Asset(f"file://{HOME}/data/processed/yuvacik.parquet", group="lagguard")

START = pendulum.datetime(2026, 12, 1, tz="UTC")
DEFAULT_ARGS = {"owner": "lagguard", "retries": 0}
