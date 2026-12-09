#!/usr/bin/env bash
# Pre-demo check (DEMO.md): starts the compose stack and checks every service of the
# demo. Run from WSL about 10 minutes before the demo, after Docker Desktop is running:
#   bash scripts/demo_check.sh
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH
cd "$(dirname "$0")/.."
FAIL=0
ok()  { printf '  OK    %s\n' "$1"; }
bad() { printf '  FAIL  %s\n' "$1"; FAIL=1; }

docker info >/dev/null 2>&1 || { echo "Docker is not running: open Docker Desktop and wait for 'Engine running'."; exit 1; }

echo "1) compose stack (PostgreSQL, MLflow, Airflow)"
docker compose up -d >/dev/null 2>&1
for _ in $(seq 1 36); do
  curl -sf localhost:5000/health >/dev/null && curl -sf localhost:8080/api/v2/monitor/health >/dev/null && break
  sleep 5
done
curl -sf localhost:5000/health >/dev/null && ok "MLflow   http://localhost:5000" || bad "MLflow (docker compose logs mlflow)"
curl -sf localhost:8080/api/v2/monitor/health >/dev/null && ok "Airflow  http://localhost:8080  (airflow / airflow)" || bad "Airflow (docker compose ps)"

echo "2) kind cluster"
if ! kind get clusters 2>/dev/null | grep -qx lagguard; then
  bad "cluster 'lagguard' missing. Recreate (about 5 min):"
  echo "      kind create cluster --name lagguard --config k8s/kind-config.yaml"
  echo "      kind load docker-image lagguard-serve:local --name lagguard"
  echo "      kubectl apply -f k8s/serve.yaml && bash scripts/observability.sh"
  exit 1
fi
# After a reboot Docker may give the kind nodes their IPs in a different order. The
# control plane then cannot reach its own API server (its certificates and kubelet
# config use the old IP). Fix: restart the nodes so that the control plane gets its IP back.
CP=lagguard-control-plane
want=$(docker exec $CP grep -o 'https://[0-9.]*' /etc/kubernetes/kubelet.conf 2>/dev/null | cut -d/ -f3)
have=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $CP 2>/dev/null)
if [[ -n $want && $want != "$have" ]]; then
  echo "  control-plane IP changed ($want -> $have): restarting the nodes in order (~2 min)"
  docker stop lagguard-worker lagguard-worker2 $CP >/dev/null
  before=$(( ${want##*.} - 2 ))              # workers to start first (IPs start at .2)
  for w in lagguard-worker2 lagguard-worker; do
    if (( before > 0 )); then docker start $w >/dev/null; before=$((before - 1)); sleep 3; fi
  done
  docker start $CP >/dev/null; sleep 3
  docker start lagguard-worker lagguard-worker2 >/dev/null
  for _ in $(seq 1 30); do
    [[ $(kubectl get nodes --no-headers 2>/dev/null | grep -c ' Ready') == 3 ]] && break; sleep 6
  done
fi
ready=$(kubectl get nodes --no-headers 2>/dev/null | grep -c ' Ready')
[[ $ready == 3 ]] && ok "3 nodes Ready" || bad "nodes Ready: $ready/3 (kubectl get nodes)"
for dep in lagguard-serve prometheus grafana lagguard-monitor; do
  kubectl rollout status deployment/$dep --timeout=180s >/dev/null 2>&1 \
    && ok "deployment $dep" || bad "deployment $dep (kubectl get pods)"
done

echo "3) endpoints"
curl -sf localhost:8001/health >/dev/null && ok "serving   http://localhost:8001/docs  ($(curl -s localhost:8001/health))" || bad "serving :8001"
curl -sf localhost:9091/-/ready >/dev/null && ok "Prometheus http://localhost:9091" || bad "Prometheus :9091"
curl -sf localhost:3000/api/health >/dev/null && ok "Grafana   http://localhost:3000/d/lagguard" || bad "Grafana :3000"

echo
[[ $FAIL == 0 ]] && echo "All checks passed - ready for the demo." || echo "Some checks failed - see above."
exit $FAIL
