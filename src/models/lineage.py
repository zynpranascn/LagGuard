"""Lineage helpers: dataset version (DVC-compatible MD5) and Git commit (FR4, FR11)."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path


def tracking_uri(cfg: dict) -> str:
    """MLFLOW_TRACKING_URI (set inside containers) overrides the config value."""
    return os.environ.get("MLFLOW_TRACKING_URI") or cfg["mlflow"]["tracking_uri"]


def file_md5(path: str | Path) -> str:
    """MD5 of a file's bytes: the same value DVC stores for a single-file output."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> tuple[str, bool]:
    """(commit hash, working tree dirty?). ('unknown', True) outside a Git checkout."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                             text=True).strip())
        return sha, dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", True
