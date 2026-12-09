from pathlib import Path

import yaml

from scripts.cd_agent import canary_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_canary_uses_new_image_and_one_pod():
    d = yaml.safe_load(canary_manifest(ROOT / "k8s/serve.yaml", "lagguard-serve:abc123"))
    assert d["metadata"]["name"] == "lagguard-serve-canary"
    assert d["spec"]["replicas"] == 1
    tpl = d["spec"]["template"]
    assert tpl["spec"]["containers"][0]["image"] == "lagguard-serve:abc123"
    # same app label as the stable pods, so the Service sends it part of the traffic
    assert tpl["metadata"]["labels"] == {"app": "lagguard-serve", "track": "canary"}
    assert d["spec"]["selector"]["matchLabels"] == tpl["metadata"]["labels"]


def test_stable_manifest_untouched():
    dep = next(d for d in yaml.safe_load_all((ROOT / "k8s/serve.yaml").read_text())
               if d["kind"] == "Deployment")
    assert dep["spec"]["template"]["spec"]["containers"][0]["image"] == "lagguard-serve:local"
