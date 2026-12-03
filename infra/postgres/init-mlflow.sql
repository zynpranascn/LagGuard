-- Second database on the same PostgreSQL instance: the MLflow backend store
-- (report 6.3: "MLflow server (tracking API, PostgreSQL backend, artefact store)").
-- Local development credentials only.
CREATE USER mlflow WITH PASSWORD 'mlflow';
CREATE DATABASE mlflow OWNER mlflow;
