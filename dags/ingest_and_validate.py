"""DAG ingest_and_validate (SS1; report 6.3, Figure 6).

wait_for_workbook -> parse_and_validate -> version_with_dvc -> push_data_version

* wait_for_workbook is a sensor (reschedule mode, so it holds no worker slot while
  waiting). It looks for a new delivery in data/landing/; if there is none, it uses
  the newest workbook already in data/raw/. A run can also name a file explicitly
  with {"source": "<path>"}.
* parse_and_validate fails on any CRITICAL schema rule (missing/renamed column,
  duplicated or missing dates, fill ratio outside [0, 1]); nothing is written and
  the rest of the pipeline does not run (FR3). WARNING rules repair and report.
* version_with_dvc moves an accepted landing file into data/raw/ (tracked by
  data/raw.dvc) and records the new snapshot in dvc.lock / the DVC cache; its MD5
  is the dataset version that train_and_register logs to MLflow.
* push_data_version pushes to the DVC remote and emits the PROCESSED asset,
  which triggers train_and_register.
"""

from __future__ import annotations

import glob
import os

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.sensors.python import PythonSensor
from airflow.sdk import DAG, Param
from lagguard_common import CONFIG, DEFAULT_ARGS, HOME, PRE, PROCESSED, START

try:
    from airflow.sdk import PokeReturnValue
except ImportError:  # older layout
    from airflow.sdk.bases.sensor import PokeReturnValue

LANDING = os.path.join(HOME, "data", "landing")
RAW_GLOB = os.path.join(HOME, "data", "raw", "yuvacik_hidromet_*.xlsx")


def find_workbook(source: str = "") -> PokeReturnValue:
    """Done when a workbook is available; its path goes to XCom."""
    if source:
        return PokeReturnValue(is_done=os.path.isfile(source), xcom_value=source)
    landed = sorted(glob.glob(os.path.join(LANDING, "*.xlsx")), key=os.path.getmtime)
    if landed:
        return PokeReturnValue(is_done=True, xcom_value=landed[-1])
    raw = sorted(glob.glob(RAW_GLOB))
    return PokeReturnValue(is_done=bool(raw), xcom_value=raw[-1] if raw else None)


with DAG(
    dag_id="ingest_and_validate",
    description="Wait for, parse, validate and version a workbook",
    schedule=None,
    start_date=START,
    catchup=False,
    default_args=DEFAULT_ARGS,
    params={"source": Param("", type="string",
                            description="Workbook path (empty = data/landing, else data/raw)")},
    tags=["lagguard", "SS1"],
    doc_md=__doc__,
) as dag:
    workbook = "{{ ti.xcom_pull(task_ids='wait_for_workbook') }}"

    wait = PythonSensor(
        task_id="wait_for_workbook",
        python_callable=find_workbook,
        op_kwargs={"source": "{{ params.source }}"},
        mode="reschedule",
        poke_interval=60,
        timeout=6 * 60 * 60,
    )
    parse_validate = BashOperator(
        task_id="parse_and_validate",
        bash_command=PRE + f"python -m src.data.ingest {CONFIG} --source '{workbook}' && "
                     "head -40 data/processed/yuvacik_validation.json",
    )
    version = BashOperator(
        task_id="version_with_dvc",
        bash_command=PRE + f"""
WB='{workbook}'
case "$WB" in
  {LANDING}/*) mv "$WB" data/raw/ && echo "accepted delivery -> data/raw/$(basename "$WB")"
               dvc add -q data/raw ;;
esac
dvc commit -f -q ingest
md5sum data/processed/yuvacik.parquet
""",
    )
    push = BashOperator(
        task_id="push_data_version",
        bash_command=PRE + "dvc push && dvc status",
        outlets=[PROCESSED],
    )

    wait >> parse_validate >> version >> push
