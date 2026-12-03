"""DAG train_and_register (SS1; report 6.3, Figure 6).

Triggered by a new version of the processed dataset (asset-aware scheduling).

train_evaluate_register -> smoke_test_challenger

* train_evaluate_register builds features, splits chronologically, trains
  persistence / ridge / XGBoost for h = 1, 7, 30 with a fixed seed, logs metrics,
  dataset MD5, Git commit and config to MLflow, and registers the XGBoost h = 7
  model as a new version of `reservoir` with alias `challenger` (FR4, FR5).
  The first model that beats persistence (G2) becomes `champion`; later
  promotions go through the full gate G1-G7.
* smoke_test_challenger loads models:/reservoir@challenger from the registry and
  makes one forecast, so a broken artefact is caught before deployment.
"""

from __future__ import annotations

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG
from lagguard_common import CONFIG, DEFAULT_ARGS, PRE, PROCESSED, START

with DAG(
    dag_id="train_and_register",
    description="Train, evaluate and register a challenger model",
    schedule=[PROCESSED],
    start_date=START,
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["lagguard", "SS1"],
    doc_md=__doc__,
) as dag:
    train = BashOperator(
        task_id="train_evaluate_register",
        bash_command=PRE + f"python -m src.models.train {CONFIG} --horizons 1 7 30",
    )
    smoke = BashOperator(
        task_id="smoke_test_challenger",
        bash_command=PRE + f"python -m src.models.predict 2009-06-01 --config {CONFIG} "
                     "--alias challenger",
    )

    train >> smoke
