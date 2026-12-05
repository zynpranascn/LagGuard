"""DAG integrity tests (report 6.4, CI). They need Airflow, which is not in the
project environment, so pytest skips them on the host. Run them inside the stack:

    docker compose exec -T airflow-scheduler python /opt/airflow/dags/../tests/test_dags.py

(the project is mounted at the same path, see compose.yaml), or simply:

    docker compose exec -T airflow-scheduler python "$PWD/tests/test_dags.py"
"""

from __future__ import annotations

import itertools
import os
import sys

DAGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dags")


def _dagbag():
    from airflow.models.dagbag import DagBag
    return DagBag(dag_folder=DAGS_DIR, include_examples=False)


def check_no_import_errors(bag):
    assert not bag.import_errors, bag.import_errors


def check_expected_dags(bag):
    assert {"ingest_and_validate", "train_and_register", "replay_experiment"} <= set(bag.dag_ids)


def check_ingest_order(bag):
    dag = bag.get_dag("ingest_and_validate")
    order = ["wait_for_workbook", "parse_and_validate", "version_with_dvc", "push_data_version"]
    for a, b in itertools.pairwise(order):
        assert b in dag.get_task(a).downstream_task_ids, f"{a} -> {b} missing"
    assert dag.get_task("push_data_version").outlets, "asset outlet missing"
    assert dag.get_task("wait_for_workbook").mode == "reschedule"


def check_training_is_asset_triggered(bag):
    dag = bag.get_dag("train_and_register")
    cond = repr(dag.timetable.asset_condition)
    assert "data/processed/yuvacik.parquet" in cond, cond
    assert "smoke_test_challenger" in dag.get_task("train_evaluate_register").downstream_task_ids


def check_replay_dag(bag):
    dag = bag.get_dag("replay_experiment")
    assert dag.timetable.summary in ("None", "Never"), dag.timetable.summary   # manual only
    assert {"config", "policies", "delays", "seeds", "out", "scenario"} <= set(dag.params)
    assert "run_replay" in dag.get_task("plan_runs").downstream_task_ids
    assert "summarize" in dag.get_task("run_replay").downstream_task_ids
    assert dag.get_task("run_replay").max_active_tis_per_dag == 2


CHECKS = [check_no_import_errors, check_expected_dags, check_ingest_order,
          check_training_is_asset_triggered, check_replay_dag]

try:  # pytest entry points (skipped on the host, where Airflow is not installed)
    import pytest

    @pytest.fixture(scope="module")
    def bag():
        # a bare "airflow" namespace can exist without Airflow itself, so check the real module
        pytest.importorskip("airflow.models.dagbag", reason="Airflow not installed; run in the stack")
        sys.path.insert(0, DAGS_DIR)
        return _dagbag()

    def test_no_import_errors(bag): check_no_import_errors(bag)
    def test_expected_dags(bag): check_expected_dags(bag)
    def test_ingest_order(bag): check_ingest_order(bag)
    def test_training_is_asset_triggered(bag): check_training_is_asset_triggered(bag)
    def test_replay_dag(bag): check_replay_dag(bag)
except ImportError:
    pass


if __name__ == "__main__":
    sys.path.insert(0, DAGS_DIR)
    b = _dagbag()
    for c in CHECKS:
        c(b)
        print("ok ", c.__name__)
    print(f"{len(CHECKS)} DAG checks passed")
