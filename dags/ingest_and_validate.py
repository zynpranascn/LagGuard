"""DAG ingest_and_validate (SS1; report 6.3, Figure 6).

check_new_workbook -> parse_and_validate -> version_with_dvc -> push_data_version

* parse_and_validate fails on any CRITICAL schema rule (missing/renamed column,
  duplicated or missing dates, fill ratio outside [0, 1]); nothing is written and
  the rest of the pipeline does not run (FR3). WARNING rules repair and report.
* version_with_dvc records the new snapshot in dvc.lock / the DVC cache; its MD5
  is the dataset version that train_and_register logs to MLflow.
* push_data_version emits the PROCESSED asset, which triggers train_and_register.

Trigger with {"source": "<path>"} to ingest a specific workbook (e.g. the
synthetic broken one used to demonstrate the stop rule).
"""

from __future__ import annotations

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param
from lagguard_common import CONFIG, DEFAULT_ARGS, PRE, PROCESSED, START

with DAG(
    dag_id="ingest_and_validate",
    description="Parse, validate and version a new workbook",
    schedule=None,
    start_date=START,
    catchup=False,
    default_args=DEFAULT_ARGS,
    params={"source": Param("", type="string",
                            description="Workbook path (empty = newest file in data/raw)")},
    tags=["lagguard", "SS1"],
    doc_md=__doc__,
) as dag:
    src_arg = "{% if params.source %} --source '{{ params.source }}'{% endif %}"

    check = BashOperator(
        task_id="check_new_workbook",
        bash_command=PRE + "{% if params.source %}test -f '{{ params.source }}' && "
                     "echo '{{ params.source }}'{% else %}ls -1 data/raw/yuvacik_hidromet_*.xlsx"
                     "{% endif %}",
    )
    parse_validate = BashOperator(
        task_id="parse_and_validate",
        bash_command=PRE + f"python -m src.data.ingest {CONFIG}{src_arg} && "
                     "cat data/processed/yuvacik_validation.json | head -40",
    )
    version = BashOperator(
        task_id="version_with_dvc",
        bash_command=PRE + "dvc commit -f ingest && md5sum data/processed/yuvacik.parquet",
    )
    push = BashOperator(
        task_id="push_data_version",
        bash_command=PRE + "dvc push && dvc status",
        outlets=[PROCESSED],
    )

    check >> parse_validate >> version >> push
