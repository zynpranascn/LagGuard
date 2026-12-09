"""Autoscaling experiment (report 8.7 / 9.5, scalability, PR7): does the HPA add
replicas under load and remove them afterwards?

Load phases against http://localhost:8001 (closed loop, scripts/loadtest.py):
  low   `--low-s`  seconds with `--low-c` clients      (baseline, expect 2 replicas)
  high  `--high-s` seconds with `--high-c` clients     (expect scale-out)
  idle  `--idle-s` seconds without load                (expect scale-in)
Load is measured in windows of `--window` seconds. A sampler thread reads the HPA
and the Deployment every `--every` seconds. Writes one JSON line per sample / window
and a summary line to `--out`.

Needs k8s/metrics-server.yaml and k8s/hpa.yaml to be applied.

Usage:  PYTHONPATH=. uv run python scripts/hpa_experiment.py --out outputs/infra/hpa.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import subprocess
import threading
import time
from pathlib import Path

from scripts.loadtest import run as load


def kube_state() -> dict:
    hpa = json.loads(subprocess.run(["kubectl", "get", "hpa", "lagguard-serve", "-o", "json"],
                                    capture_output=True, text=True, check=True).stdout)
    dep = json.loads(subprocess.run(["kubectl", "get", "deploy", "lagguard-serve", "-o", "json"],
                                    capture_output=True, text=True, check=True).stdout)
    cpu = None
    for m in hpa.get("status", {}).get("currentMetrics") or []:
        if m.get("type") == "Resource":
            cpu = m["resource"]["current"].get("averageUtilization")
    return {"cpu_pct": cpu,
            "desired": hpa["status"].get("desiredReplicas"),
            "replicas": dep["status"].get("replicas"),
            "ready": dep["status"].get("readyReplicas")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--low-c", type=int, default=2)
    ap.add_argument("--high-c", type=int, default=24)
    ap.add_argument("--low-s", type=float, default=60)
    ap.add_argument("--high-s", type=float, default=300)
    ap.add_argument("--idle-s", type=float, default=240)
    ap.add_argument("--window", type=float, default=30)
    ap.add_argument("--every", type=float, default=5)
    ap.add_argument("--out", default="outputs/infra/hpa.jsonl")
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    t0 = time.time()
    phase = {"name": "low"}
    samples: list[dict] = []
    windows: list[dict] = []

    def write(rec: dict):
        with lock, open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                s = {"kind": "sample", "t": round(time.time() - t0, 1), "phase": phase["name"],
                     **kube_state()}
                samples.append(s)
                write(s)
            except (subprocess.CalledProcessError, KeyError, json.JSONDecodeError) as e:
                print("sample failed:", e, flush=True)
            stop.wait(a.every)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    def loaded(name: str, clients: int, seconds: float):
        phase["name"] = name
        end = time.time() + seconds
        while time.time() < end - 1:
            r = asyncio.run(load(a.url, clients, min(a.window, end - time.time())))
            w = {"kind": "window", "t": round(time.time() - t0, 1), "phase": name, **r}
            windows.append(w)
            write(w)

    loaded("low", a.low_c, a.low_s)
    t_high = time.time() - t0
    loaded("high", a.high_c, a.high_s)
    t_idle = time.time() - t0
    phase["name"] = "idle"
    time.sleep(a.idle_s)
    stop.set()
    th.join()

    def first(cond, after):
        return next((s["t"] - after for s in samples if s["t"] >= after and cond(s)), None)

    high_w = [w for w in windows if w["phase"] == "high"]
    summary = {
        "kind": "summary", "time": dt.datetime.now().isoformat(timespec="seconds"),
        "min_replicas_start": samples[0]["ready"] if samples else None,
        "max_ready": max((s["ready"] or 0) for s in samples) if samples else None,
        "max_desired": max((s["desired"] or 0) for s in samples) if samples else None,
        "first_scale_up_s": first(lambda s: (s["desired"] or 0) > 2, t_high),
        "first_extra_ready_s": first(lambda s: (s["ready"] or 0) > 2, t_high),
        "back_to_2_s_after_load": first(lambda s: (s["replicas"] or 0) <= 2, t_idle),
        "rps_first_high_window": high_w[0]["throughput_rps"] if high_w else None,
        "rps_last_high_window": high_w[-1]["throughput_rps"] if high_w else None,
        "p95_first_high_window": high_w[0]["p95_ms"] if high_w else None,
        "p95_last_high_window": high_w[-1]["p95_ms"] if high_w else None,
        "failed_requests": sum(w["failed"] for w in windows),
        "ok_requests": sum(w["ok"] for w in windows),
        "params": vars(a),
    }
    write(summary)


if __name__ == "__main__":
    main()
