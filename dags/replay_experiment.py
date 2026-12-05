"""DAG replay_experiment (SS3; report 6.5, 8.3): label-delay replay as a pipeline.

Triggered by hand (UI "Trigger DAG w/ config" or `airflow dags trigger`) with
parameters: config, policies, delays, seeds, output folder and optional drift
scenario. One mapped task per (policy, delay, seed) runs `src.monitoring.replay`
(results and MLflow run per replay, same code as the command line); a final task
builds Table 28, the H2 tests and the figures for the folder.

plan_runs -> run_replay[policy x delay x seed] -> summarize

At most two replays run at the same time (`max_active_tis_per_dag`), each with
one XGBoost thread, so the stack stays responsive on a 4-core laptop.
"""

from __future__ import annotations

import itertools
import shlex

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param, task
from lagguard_common import DEFAULT_ARGS, PRE, START

REPLAY_PRE = PRE + "export LAGGUARD_NJOBS=1; "

with DAG(
    dag_id="replay_experiment",
    description="Label-delay replay of retraining policies (P0-P4) with summary",
    schedule=None,
    start_date=START,
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["lagguard", "SS3"],
    doc_md=__doc__,
    params={
        "config": Param("configs/yuvacik_v2.yaml", type="string"),
        "policies": Param(["P0", "P3"], type="array",
                          items={"enum": ["P0", "P1", "P2", "P3", "P3-G", "P4"]}),
        "delays": Param(["7"], type="array", items={"enum": ["0", "1", "7", "30", "u1-30"]},
                        description="P4 uses delay 0 (oracle labels)"),
        "seeds": Param([42], type="array", items={"type": "integer"}),
        "out": Param("outputs/airflow/replay", type="string"),
        "scenario": Param(None, type=["null", "string"],
                          enum=[None, "S0", "S1", "S2", "S3", "S4", "S5"]),
        "mlflow": Param(True, type="boolean"),
    },
) as dag:

    @task
    def plan_runs(params=None) -> list[str]:
        """One shell command per (policy, delay, seed); P4 only with delay 0."""
        p = params
        cmds = []
        for pol, d, s in itertools.product(p["policies"], p["delays"], p["seeds"]):
            if (pol == "P4") != (d == "0"):
                continue
            args = [p["config"], "--policy", pol, "--delay", d, "--seed", str(s),
                    "--out", p["out"], "--experiment", "airflow"]
            if p["scenario"]:
                args += ["--scenario", p["scenario"]]
            if not p["mlflow"]:
                args.append("--no-mlflow")
            cmds.append(REPLAY_PRE + "python -m src.monitoring.replay "
                        + " ".join(shlex.quote(a) for a in args))
        if not cmds:
            raise ValueError("no replay to run for these parameters")
        return cmds

    runs = BashOperator.partial(
        task_id="run_replay", max_active_tis_per_dag=2,
    ).expand(bash_command=plan_runs())

    summarize = BashOperator(
        task_id="summarize",
        bash_command=PRE + "python -m src.monitoring.summarize "
                     "--root {{ params.out }} --config {{ params.config }} "
                     "--figs {{ params.out }}/figures",
    )

    runs >> summarize
