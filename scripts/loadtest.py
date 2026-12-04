"""Closed-loop load test of /predict (report 8.7, Table 25; PR2, PR7).

`concurrency` clients each send one request after the other for `duration` seconds
(random origin dates from the replay period). Reports throughput, p50/p95/p99
latency and the number of failed requests. Results are appended as JSON lines.

Usage:  uv run python scripts/loadtest.py --url http://localhost:8001 --concurrency 16 \
            --duration 30 --label replicas=4 --out outputs/infra/loadtest.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import random
import time
from pathlib import Path

import httpx
import numpy as np


async def _client(c: httpx.AsyncClient, url: str, stop: float, lat: list, errors: list,
                  rng: random.Random):
    start = dt.date(2010, 1, 1)
    while time.perf_counter() < stop:
        origin = start + dt.timedelta(days=rng.randrange(0, 4800))
        t = time.perf_counter()
        try:
            r = await c.post(url + "/predict", json={"origin": str(origin)})
            ok = r.status_code == 200
        except httpx.HTTPError:
            ok = False
        (lat if ok else errors).append(time.perf_counter() - t)


async def run(url: str, concurrency: int, duration: float, seed: int = 0) -> dict:
    lat: list[float] = []
    errors: list[float] = []
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=0)
    async with httpx.AsyncClient(timeout=10, limits=limits) as c:
        await c.get(url + "/health")                      # warm-up
        t0 = time.perf_counter()
        stop = t0 + duration
        await asyncio.gather(*[_client(c, url, stop, lat, errors, random.Random(seed + i))
                               for i in range(concurrency)])
        wall = time.perf_counter() - t0
    ms = np.array(lat) * 1000
    return {"concurrency": concurrency, "duration_s": round(wall, 2), "ok": len(lat),
            "failed": len(errors), "throughput_rps": round(len(lat) / wall, 2),
            "p50_ms": round(float(np.percentile(ms, 50)), 1) if len(ms) else None,
            "p95_ms": round(float(np.percentile(ms, 95)), 1) if len(ms) else None,
            "p99_ms": round(float(np.percentile(ms, 99)), 1) if len(ms) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--duration", type=float, default=30)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="outputs/infra/loadtest.jsonl")
    a = ap.parse_args()
    res = {"label": a.label, "time": dt.datetime.now().isoformat(timespec="seconds"),
           **asyncio.run(run(a.url, a.concurrency, a.duration))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(res) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
