# LagGuard

A label-delay-aware MLOps pipeline for reliable model deployment — Yuvacık Dam fill-level forecasting case study.
AIN 4991 Special Topics in AI Engineering, Bahçeşehir University.

## Structure

```
configs/        dataset configs (yuvacik.yaml, electricity.yaml, ...)
schemas/        data schemas (types, units, valid ranges)
dags/           Airflow DAGs (ingest_and_validate, train_and_register, replay)
src/data/       parser, validation, features, chronological split
src/models/     training, evaluation, baselines
src/monitoring/ drift detectors, label store, label-delay simulator
src/controller/ LagGuard decision rule, promotion gate
src/serving/    FastAPI prediction service
k8s/            Kubernetes manifests
observability/  Prometheus / Grafana
tests/          unit, data, leakage and model tests (synthetic sample only)
```

## Data

The İSAŞ data are proprietary and used with permission for academic purposes only.
They are **not** part of this repository (`data/` is git-ignored).

## Setup (once)

Windows 11 + WSL2 Ubuntu, Docker Desktop with WSL integration for Ubuntu, `uv`.
All commands run **inside Ubuntu (WSL), from the project root** `~/lagguard`.

```bash
uv sync                 # project environment (Python 3.12)
uv run pytest           # unit, data, leakage, model and service tests
uv run dvc pull         # restore data/ from the local DVC remote (~/dvc-storage)
```

## Start the system (after every reboot)

1. Open **Docker Desktop** on Windows and wait for *Engine running*.
2. In Ubuntu:

```bash
cd ~/lagguard
docker compose up -d                       # PostgreSQL, MLflow server, Airflow
docker compose --profile serve up -d serve # prediction service (needs a champion model)
docker compose ps                          # all services should be "healthy" (~1-2 min)
```

| UI / API            | Address                 | Login             |
|---------------------|-------------------------|-------------------|
| Airflow             | http://localhost:8080   | airflow / airflow |
| MLflow              | http://localhost:5000   | –                 |
| Prediction service  | http://localhost:8000/docs | –              |

Local development credentials only; nothing is exposed outside the machine.

## Run the pipeline

```bash
# full pipeline: ingest -> validate -> version (DVC) -> [asset] -> train -> register
docker compose exec airflow-scheduler airflow dags trigger ingest_and_validate

# a new delivery: put the workbook in data/landing/ and trigger (the sensor picks it up)

# stop rule demo: a synthetic workbook that breaks a CRITICAL rule
uv run python scripts/make_broken_workbook.py data/demo/broken_synthetic.xlsx
docker compose exec airflow-scheduler airflow dags trigger ingest_and_validate \
  -c "{\"source\": \"$PWD/data/demo/broken_synthetic.xlsx\"}"

# one forecast
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{"origin":"2009-06-01"}'

# DAG integrity checks (need Airflow, so they run inside the stack)
docker compose exec -T airflow-scheduler python "$PWD/tests/test_dags.py"
```

## Stop

```bash
docker compose --profile serve down   # keeps the database volume (runs, models)
# docker compose down -v              # ALSO deletes the database volume
```

Without Docker, the same steps run directly: `uv run dvc repro`,
`uv run python -m src.models.train configs/yuvacik.yaml` (needs `MLFLOW_TRACKING_URI`).
