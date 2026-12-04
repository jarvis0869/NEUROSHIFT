"""Run records: everything needed to reproduce or audit a run."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = ["numpy", "scipy", "scikit-learn", "pandas", "pynwb", "pyyaml", "matplotlib"]


def git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return ""

    if run("rev-parse", "--show-toplevel") != str(repo.resolve()):
        # Installed packages can be nested below an unrelated repository. Do not
        # attribute that repository's commit or enumerate its private file names.
        return {"commit": None, "dirty": True, "dirty_paths": []}
    status = run("status", "--porcelain", "--untracked-files=all")
    # Exclude only new run artifacts, never new source files. V1's old implementation
    # could call a run clean even when its experiment module was not in the recorded commit.
    paths = [line for line in status.splitlines() if not line.startswith("?? results/")]
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(paths), "dirty_paths": paths}


def environment() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_run_dir(results: Path, name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = results / f"{stamp}_{name}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_default, allow_nan=True))


def _default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not serialisable: {type(o)}")
