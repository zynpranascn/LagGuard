#!/usr/bin/env bash
# Infrastructure experiments on the kind cluster (report 8.7, Table 25; Table 32).
#   load     1, 2, 4, 8 replicas: single-client latency (PR2) and throughput (PR7)
#   rollback 10 faulty releases (model alias that does not exist): time from the
#            failed canary pod to the restored champion (PR5); requests keep flowing
#   podkill  delete a serving pod under load: failed requests, time to Ready again
# Results: outputs/infra/*.jsonl. Run from the repository root in WSL:
#   bash scripts/k8s_experiments.sh [load|rollback|podkill|all]
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH
URL=http://localhost:8001
OUT=outputs/infra
mkdir -p $OUT
what=${1:-all}

scale() {
  kubectl scale deployment/lagguard-serve --replicas="$1" >/dev/null
  kubectl rollout status deployment/lagguard-serve --timeout=600s >/dev/null
  sleep 5
}

now() { date +%s.%N; }

if [[ $what == load || $what == all ]]; then
  for r in 1 2 4 8; do
    scale "$r"
    echo "replicas=$r"
    uv run python scripts/loadtest.py --url $URL --concurrency 1 --duration 20 \
      --label "replicas=$r,single" --out $OUT/loadtest.jsonl
    uv run python scripts/loadtest.py --url $URL --concurrency $((r * 8)) --duration 30 \
      --label "replicas=$r,saturate" --out $OUT/loadtest.jsonl
  done
  scale 2
fi

if [[ $what == rollback || $what == all ]]; then
  scale 2
  for i in $(seq 1 10); do
    # background probe: one request every 0.2 s during the whole trial
    uv run python scripts/loadtest.py --url $URL --concurrency 1 --duration 75 \
      --label "rollback_probe,trial=$i" --out $OUT/rollback_probe.jsonl >/dev/null &
    probe=$!
    sleep 2
    kubectl set env deployment/lagguard-serve MODEL_ALIAS=broken-$i >/dev/null
    # failed canary: the new pod never becomes Ready (model cannot be loaded)
    t_fail=""
    for _ in $(seq 1 120); do
      st=$(kubectl get pods -l app=lagguard-serve \
             -o jsonpath='{range .items[*]}{.status.containerStatuses[0].lastState.terminated.reason}{.status.containerStatuses[0].state.waiting.reason} {end}')
      if echo "$st" | grep -qE 'Error|CrashLoopBackOff'; then t_fail=$(now); break; fi
      sleep 0.5
    done
    [[ -z $t_fail ]] && { echo "trial $i: canary did not fail"; kill $probe; continue; }
    kubectl rollout undo deployment/lagguard-serve >/dev/null
    kubectl rollout status deployment/lagguard-serve --timeout=300s >/dev/null
    t_ok=$(now)
    alias=$(kubectl get deployment lagguard-serve -o jsonpath='{.spec.template.spec.containers[0].env[0].value}')
    ready=$(kubectl get deployment lagguard-serve -o jsonpath='{.status.readyReplicas}')
    wait $probe || true
    python3 -c "import json;print(json.dumps({'trial':$i,'rollback_s':round($t_ok-$t_fail,2),'alias_after':'$alias','ready_replicas':int('$ready' or 0)}))" \
      | tee -a $OUT/rollback.jsonl
  done
fi

if [[ $what == podkill || $what == all ]]; then
  scale 2
  for i in 1 2 3; do
    uv run python scripts/loadtest.py --url $URL --concurrency 4 --duration 60 \
      --label "podkill,trial=$i" --out $OUT/podkill_load.jsonl > /tmp/podkill_$i.json &
    load=$!
    sleep 15
    victim=$(kubectl get pods -l app=lagguard-serve -o jsonpath='{.items[0].metadata.name}')
    t0=$(now)
    kubectl delete pod "$victim" --wait=false >/dev/null
    kubectl rollout status deployment/lagguard-serve --timeout=300s >/dev/null
    until [[ $(kubectl get deployment lagguard-serve -o jsonpath='{.status.readyReplicas}') == 2 ]]; do sleep 0.5; done
    t1=$(now)
    wait $load || true
    python3 - "$i" "$victim" "$t0" "$t1" /tmp/podkill_$i.json <<'PY' | tee -a $OUT/podkill.jsonl
import json, sys
i, victim, t0, t1, f = sys.argv[1:]
load = json.loads(open(f).read().strip().splitlines()[-1])
print(json.dumps({"trial": int(i), "deleted": victim,
                  "back_to_2_ready_s": round(float(t1) - float(t0), 2),
                  "requests_ok": load["ok"], "requests_failed": load["failed"],
                  "p95_ms": load["p95_ms"]}))
PY
  done
fi
echo done
