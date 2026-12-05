"""G7 canary experiment on the kind cluster (B4): 10 faulty + 10 sound releases.

For each release a canary Deployment (1 pod, same `app=lagguard-serve` label, so the
Service sends it about 1/3 of the traffic next to the 2 stable pods) is created with
the release's settings. Faulty releases load the model and become Ready, but are slow
(FAULT_LATENCY_MS) or fail part of the requests (FAULT_ERROR_RATE); this is the kind of
fault the readiness probe cannot catch. Closed-loop load runs through the Service the
whole time. Every `--every` seconds the controller reads the canary and stable metrics
from Prometheus and applies src.controller.canary.decide; on "rollback" the canary
Deployment is deleted at once (automatic rollback), otherwise the release is promoted
after `--window` seconds. Promotion is recorded, not applied to the stable Deployment
(the stable pods already run the same code without faults).

Order of releases is shuffled with a fixed seed. Thresholds are fixed in
src/controller/canary.py before the run.

Usage (WSL, cluster + Prometheus + MLflow up):
  PYTHONPATH=. uv run python scripts/canary.py --out outputs/infra/canary.jsonl
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import random
import subprocess
import threading
import time
from pathlib import Path

import httpx
import yaml

from src.controller.canary import CanaryMetrics, decide, p95_limit, queries

NAME = "lagguard-serve-canary"


def releases(seed: int) -> list[dict]:
    rel = ([{"kind": "sound", "env": {}} for _ in range(10)]
           + [{"kind": "faulty-latency", "env": {"FAULT_LATENCY_MS": "300"}} for _ in range(5)]
           + [{"kind": "faulty-errors", "env": {"FAULT_ERROR_RATE": "0.10"}} for _ in range(5)])
    random.Random(seed).shuffle(rel)
    for i, r in enumerate(rel, 1):
        r["release"] = f"r{i:02d}"
    return rel


def canary_manifest(base: Path, rel: dict) -> str:
    dep = next(d for d in yaml.safe_load_all(base.read_text()) if d["kind"] == "Deployment")
    d = copy.deepcopy(dep)
    d["metadata"] = {"name": NAME, "labels": {"app": "lagguard-serve", "track": "canary"}}
    d["spec"]["replicas"] = 1
    d["spec"]["selector"] = {"matchLabels": {"app": "lagguard-serve", "track": "canary"}}
    d["spec"]["template"]["metadata"]["labels"] = {"app": "lagguard-serve", "track": "canary"}
    c = d["spec"]["template"]["spec"]["containers"][0]
    c["env"] = c["env"] + [{"name": "RELEASE", "value": rel["release"]}] + \
        [{"name": k, "value": v} for k, v in rel["env"].items()]
    return yaml.safe_dump(d)


def kubectl(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["kubectl", *args], input=stdin, text=True, check=True,
                          capture_output=True).stdout


def prom(url: str, q: str) -> float | None:
    r = httpx.get(url + "/api/v1/query", params={"query": q}, timeout=10).json()
    res = r.get("data", {}).get("result", [])
    if not res:
        return None
    v = float(res[0]["value"][1])
    return None if math.isnan(v) else v


def ms(v: float | None) -> float | None:
    return None if v is None else v * 1000


class Load:
    """`n` clients in threads; records (time, ok) of every request."""

    def __init__(self, url: str, n: int):
        self.url, self.n, self.log, self.stop = url, n, [], threading.Event()
        self.lock = threading.Lock()

    def _client(self, i: int):
        rng = random.Random(i)
        with httpx.Client(timeout=10, limits=httpx.Limits(max_keepalive_connections=0)) as c:
            while not self.stop.is_set():
                origin = dt.date(2010, 1, 1) + dt.timedelta(days=rng.randrange(0, 4800))
                try:
                    ok = c.post(self.url + "/predict", json={"origin": str(origin)}).status_code == 200
                except httpx.HTTPError:
                    ok = False
                with self.lock:
                    self.log.append((time.time(), ok))

    def __enter__(self):
        self.th = [threading.Thread(target=self._client, args=(i,), daemon=True) for i in range(self.n)]
        for t in self.th:
            t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for t in self.th:
            t.join()

    def count(self, t0: float, t1: float) -> tuple[int, int]:
        with self.lock:
            sel = [ok for t, ok in self.log if t0 <= t < t1]
        return len(sel), sum(not ok for ok in sel)


def wait_gone(timeout: float = 120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not kubectl("get", "pods", "-l", "track=canary", "-o", "name").strip():
            return
        time.sleep(0.5)


def trial(a, rel: dict, load: Load) -> dict:
    kubectl("apply", "-f", "-", stdin=canary_manifest(Path(a.base), rel))
    kubectl("rollout", "status", f"deployment/{NAME}", "--timeout=300s")
    t_ready = time.time()
    decision, reason, m = "continue", "", None
    while decision == "continue":
        time.sleep(a.every)
        el = time.time() - t_ready
        w = max(15, int(el))
        q = queries(w)
        m = CanaryMetrics(requests=prom(a.prom, q["requests"]) or 0.0,
                          errors=prom(a.prom, q["errors"]) or 0.0,
                          p95_ms=ms(prom(a.prom, q["p95"])),
                          stable_p95_ms=ms(prom(a.prom, q["stable_p95"])))
        decision, reason = decide(m, window_done=el >= a.window)
    t_dec = time.time()
    kubectl("delete", "deployment", NAME, "--wait=false")
    wait_gone()
    t_gone = time.time()
    time.sleep(3)                                     # let in-flight requests finish
    n, bad = load.count(t_ready, t_gone)
    return {"release": rel["release"], "kind": rel["kind"], "env": rel["env"],
            "decision": decision, "reason": reason,
            "correct": (decision == "promote") == (rel["kind"] == "sound"),
            "time_to_decision_s": round(t_dec - t_ready, 1),
            "rollback_s": round(t_gone - t_dec, 2) if decision == "rollback" else None,
            "canary_requests": round(m.requests, 1), "canary_error_rate": round(m.error_rate, 4),
            "canary_p95_ms": None if m.p95_ms is None else round(m.p95_ms, 1),
            "stable_p95_ms": None if m.stable_p95_ms is None else round(m.stable_p95_ms, 1),
            "p95_limit_ms": round(p95_limit(m.stable_p95_ms), 1),
            "client_requests": n, "client_failed": bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--prom", default="http://localhost:9091")
    ap.add_argument("--base", default="k8s/serve.yaml")
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--window", type=float, default=60)
    ap.add_argument("--every", type=float, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", type=int, default=None, help="run only the first N releases")
    ap.add_argument("--out", default="outputs/infra/canary.jsonl")
    a = ap.parse_args()
    rel = releases(a.seed)[: a.only]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kubectl", "delete", "deployment", NAME, "--ignore-not-found"], check=True)
    wait_gone()
    with Load(a.url, a.clients) as load, open(a.out, "a") as fh:
        time.sleep(10)
        for r in rel:
            res = trial(a, r, load)
            print(json.dumps(res), flush=True)
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            time.sleep(10)                            # metrics of the next canary start clean


if __name__ == "__main__":
    main()
