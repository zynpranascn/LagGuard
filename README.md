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

## Setup

```bash
uv sync
uv run pytest
```
