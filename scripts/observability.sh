#!/usr/bin/env bash
# Observability stack on the kind cluster (report 3.3 / 6.6, FR9): Prometheus,
# lagguard-monitor (drift metrics of one replay run) and Grafana with the LagGuard
# dashboard. Run from the repository root in WSL after the cluster and serving exist:
#   bash scripts/observability.sh [outputs/v2/replay/P3_d7_s42]
# Grafana: http://localhost:3000/d/lagguard   Prometheus: http://localhost:9091
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH
RUN=${1:-outputs/v2/replay/P3_d7_s42}
# multi-platform images from Docker Hub fail with `kind load docker-image`
# (content digest not found) -> save a single-platform archive and load that
for img in grafana/grafana:12.1.1 prom/prometheus:v3.5.0; do
  tar=/tmp/$(echo "$img" | tr '/:' '__').tar
  docker save --platform linux/amd64 "$img" -o "$tar"
  kind load image-archive "$tar" --name lagguard
done
kind load docker-image lagguard-serve:local --name lagguard
# checks.csv (~0.4 MB) is too large for client-side apply's annotation -> server-side
kubectl create configmap lagguard-checks --from-file=checks.csv="$RUN/checks.csv" \
  --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts -f -
kubectl create configmap grafana-dashboards --from-file=observability/grafana/lagguard.json \
  --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts -f -
kubectl apply -f observability/prometheus.yaml -f observability/grafana.yaml -f k8s/monitor.yaml
kubectl rollout restart deployment/prometheus deployment/lagguard-monitor deployment/grafana
kubectl rollout status deployment/prometheus --timeout=180s
kubectl rollout status deployment/lagguard-monitor --timeout=180s
kubectl rollout status deployment/grafana --timeout=300s
echo "Grafana http://localhost:3000/d/lagguard  Prometheus http://localhost:9091"
