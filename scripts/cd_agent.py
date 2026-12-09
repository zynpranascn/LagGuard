"""Pull-based continuous deployment (CD) for the local kind cluster (report 6.4).

GitHub Actions cannot reach a cluster that runs on a laptop, so the direction is
reversed, as in pull-based GitOps tools (Argo CD Image Updater, Flux): an agent next
to the cluster asks the registry for new images and deploys them itself.

  1. every `--every` seconds read the digest of ghcr.io/<owner>/lagguard-serve:latest
     (anonymous registry API; the image is public, published by the CI `publish` job)
  2. if it differs from the last deployed digest: pull it, tag it lagguard-serve:<sha12>
     (<sha> = the Git commit in the image label org.opencontainers.image.revision)
     and load it into the kind nodes
  3. canary (G7, src/controller/canary.py): one pod with the new image next to the
     stable pods; light smoke traffic (`--clients`) runs through the Service so the
     canary is measured even without users; Prometheus metrics decide
  4. promote: `kubectl set image` on the stable Deployment + rollout status, or
     rollback: the canary is deleted and the stable Deployment is left unchanged
Every release is written as one JSON line to `--out` (commit, digest, decision, times).

Usage (WSL, cluster + Prometheus + MLflow up):
  PYTHONPATH=. uv run python scripts/cd_agent.py                 # loop
  PYTHONPATH=. uv run python scripts/cd_agent.py --once          # one check
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path

import httpx
import yaml

from scripts.canary import NAME, Load, kubectl, ms, prom, wait_gone
from src.controller.canary import CanaryMetrics, decide, queries

REGISTRY = "ghcr.io"
ACCEPT = ("application/vnd.oci.image.index.v1+json, "
          "application/vnd.oci.image.manifest.v1+json, "
          "application/vnd.docker.distribution.manifest.v2+json, "
          "application/vnd.docker.distribution.manifest.list.v2+json")


def remote_digest(repo: str, tag: str) -> str:
    """Digest of repo:tag on GHCR, read with an anonymous pull token."""
    tok = httpx.get(f"https://{REGISTRY}/token", params={"scope": f"repository:{repo}:pull"},
                    timeout=30).json()["token"]
    r = httpx.head(f"https://{REGISTRY}/v2/{repo}/manifests/{tag}", timeout=30,
                   headers={"Authorization": f"Bearer {tok}", "Accept": ACCEPT})
    r.raise_for_status()
    return r.headers["docker-content-digest"]


def sh(*args: str) -> str:
    return subprocess.run(list(args), text=True, check=True, capture_output=True).stdout.strip()


def stable_image() -> str:
    return kubectl("get", "deployment", "lagguard-serve", "-o",
                   "jsonpath={.spec.template.spec.containers[0].image}").strip()


def fetch(repo: str, digest: str, cluster: str) -> tuple[str, str]:
    """Pull repo@digest, tag it lagguard-serve:<sha12>, load it into kind. -> (tag, sha)."""
    ref = f"{REGISTRY}/{repo}@{digest}"
    sh("docker", "pull", "-q", ref)
    sha = sh("docker", "inspect", "-f",
             '{{index .Config.Labels "org.opencontainers.image.revision"}}', ref) or digest[7:19]
    tag = f"lagguard-serve:{sha[:12]}"
    sh("docker", "tag", ref, tag)
    sh("kind", "load", "docker-image", tag, "--name", cluster)
    return tag, sha


def canary_manifest(base: Path, image: str) -> str:
    dep = next(d for d in yaml.safe_load_all(base.read_text()) if d["kind"] == "Deployment")
    dep["metadata"] = {"name": NAME, "labels": {"app": "lagguard-serve", "track": "canary"}}
    dep["spec"]["replicas"] = 1
    dep["spec"]["selector"] = {"matchLabels": {"app": "lagguard-serve", "track": "canary"}}
    dep["spec"]["template"]["metadata"]["labels"] = {"app": "lagguard-serve", "track": "canary"}
    dep["spec"]["template"]["spec"]["containers"][0]["image"] = image
    return yaml.safe_dump(dep)


def run_canary(a, image: str) -> tuple[str, str, CanaryMetrics | None, float]:
    kubectl("apply", "-f", "-", stdin=canary_manifest(Path(a.base), image))
    try:
        kubectl("rollout", "status", f"deployment/{NAME}", "--timeout=300s")
    except subprocess.CalledProcessError:
        return "rollback", "canary pod never became Ready", None, 0.0
    t_ready = time.time()
    decision, reason, m = "continue", "", None
    with Load(a.url, a.clients):
        while decision == "continue":
            time.sleep(a.check)
            el = time.time() - t_ready
            q = queries(max(15, int(el)))
            m = CanaryMetrics(requests=prom(a.prom, q["requests"]) or 0.0,
                              errors=prom(a.prom, q["errors"]) or 0.0,
                              p95_ms=ms(prom(a.prom, q["p95"])),
                              stable_p95_ms=ms(prom(a.prom, q["stable_p95"])))
            decision, reason = decide(m, window_done=el >= a.window)
    return decision, reason, m, time.time() - t_ready


def release(a, digest: str) -> dict:
    t0 = time.time()
    rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "digest": digest,
           "previous_image": stable_image()}
    tag, sha = fetch(a.repo, digest, a.cluster)
    rec |= {"commit": sha, "image": tag, "fetch_s": round(time.time() - t0, 1)}
    decision, reason, m, obs = run_canary(a, tag)
    t_dec = time.time()
    if decision == "promote":
        kubectl("set", "image", "deployment/lagguard-serve", f"serve={tag}")
        kubectl("rollout", "status", "deployment/lagguard-serve", "--timeout=300s")
    kubectl("delete", "deployment", NAME, "--wait=false")
    wait_gone()
    rec |= {"decision": decision, "reason": reason, "canary_s": round(obs, 1),
            "apply_s": round(time.time() - t_dec, 1),
            "total_s": round(time.time() - t0, 1),
            "canary_requests": None if m is None else round(m.requests, 1),
            "canary_error_rate": None if m is None else round(m.error_rate, 4),
            "canary_p95_ms": None if m is None or m.p95_ms is None else round(m.p95_ms, 1),
            "stable_image_after": stable_image()}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="zynpranascn/lagguard-serve")
    ap.add_argument("--tag", default="latest")
    ap.add_argument("--cluster", default="lagguard")
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--prom", default="http://localhost:9091")
    ap.add_argument("--base", default="k8s/serve.yaml")
    ap.add_argument("--clients", type=int, default=2, help="smoke-traffic clients during the canary")
    ap.add_argument("--window", type=float, default=60, help="canary observation window (s)")
    ap.add_argument("--check", type=float, default=5, help="seconds between canary checks")
    ap.add_argument("--every", type=float, default=60, help="seconds between registry polls")
    ap.add_argument("--state", default="outputs/infra/cd_state.json")
    ap.add_argument("--out", default="outputs/infra/cd.jsonl")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    state = Path(a.state)
    state.parent.mkdir(parents=True, exist_ok=True)
    seen = json.loads(state.read_text())["digest"] if state.exists() else None
    while True:
        try:
            digest = remote_digest(a.repo, a.tag)
        except httpx.HTTPError as e:
            print("registry not reachable:", e, flush=True)
            digest = seen
        if digest and digest != seen:
            print(f"new image {digest[:19]}: canary", flush=True)
            rec = release(a, digest)
            print(json.dumps(rec), flush=True)
            with open(a.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            seen = digest                    # a rolled-back digest is not retried
            state.write_text(json.dumps({"digest": seen, "decision": rec["decision"]}))
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
