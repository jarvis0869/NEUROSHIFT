"""Independent checks of completed Gate 1 coverage, provenance and saved predictions."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/v2/gate1/20261204T230238Z_C0_C1_F0"


def validate(run: Path = RUN) -> dict[str, Any]:
    cfg = json.loads((run / "config.json").read_text())
    meta = json.loads((run / "input_manifest.json").read_text())
    env = json.loads((run / "environment.json").read_text())
    rows = json.loads((run / "rows.json").read_text())
    fits = json.loads((run / "fits.json").read_text())
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "pass": bool(value)})

    revision = env["git"]["commit"]
    check("committed_clean_research_revision", not env["git"]["dirty"])
    for name, field in [("gate1.json", "config_sha256"), ("gate1_data_manifest.json", "manifest_sha256")]:
        committed = subprocess.run(
            ["git", "show", f"{revision}:configs/v2/{name}"], cwd=ROOT, capture_output=True, check=True
        ).stdout
        check(name + "_hash_matches_committed_revision", hashlib.sha256(committed).hexdigest() == env[field])
    logs = json.loads((run / "read_log.json").read_text())
    allowed = {r["file"]: r for r in meta["files"]}
    check(
        "all_and_only_allowlisted_files_read", len(logs) == len(allowed) and {r["file"] for r in logs} == set(allowed)
    )
    check(
        "only_S0_to_S5",
        all(r["session"] in [f"S{i}" for i in range(6)] and r["split"] == "held_in_calib" for r in logs),
    )
    check("every_read_hash_matches_manifest", all(r["sha256"] == allowed[r["file"]]["sha256"] for r in logs))
    planned = {
        (
            r["session"],
            r["family"],
            "CV" if r["mode"] == "five_block_CV" else "prefix",
            r.get("fold", round(r.get("calibration_bins", [0, 0])[1] * 0.02)),
        )
        for r in cfg["allowed_fits"]
    }
    actual = {(r["session"], r["family"], r["mode"], r.get("outer_fold", r.get("label_budget_s"))) for r in fits}
    check("all_prespecified_calibration_cells_recorded", planned == actual and len(actual) == len(fits))
    worst = 0.0
    for sid in ("S3", "S4", "S5"):
        with np.load(run / f"{sid}_predictions.npz") as z:
            y = z["labels"]
            for row in rows:
                if row["session"] != sid or row["status"] != "ok":
                    continue
                p = z[f"{row['mode']}/{row['label_budget_s']}/{row['method']}"]
                m = z["eligible"].copy()
                if row["mode"] == "prefix":
                    m &= np.arange(len(m)) >= 3000
                measured = float(r2_score(y[m], p[m], multioutput="variance_weighted"))
                difference = abs(measured - row["r2"])
                worst = max(worst, difference)
                check(
                    f"{sid}/{row['mode']}/{row['label_budget_s']}/{row['method']}",
                    difference < 2e-7 and np.isfinite(p).all(),
                )
    f0 = json.loads((run / "f0.json").read_text())
    check("all_F0_real_checks_pass", f0["all_checks_pass"] and len(f0["checks"]) == len(meta["channel_partitions"]) * 2)
    old = subprocess.run(
        ["git", "ls-tree", "-r", cfg["protocol_commit"], "--", "results"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    protected = 0
    for line in old.splitlines():
        header, path = line.split("\t", 1)
        expected = header.split()[2]
        actual_hash = subprocess.run(
            ["git", "hash-object", "--", path], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        check("preserved/" + path, actual_hash == expected)
        protected += 1
    tag = subprocess.run(
        ["git", "rev-parse", "v1-research-baseline"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    check("v1_tag_object_preserved", tag == "aa4379bf5568fa72a46b5918585c3c97c4899b5a")
    raw_cpu = sum(json.loads(p.read_text())["cpu_seconds"] for p in run.parent.glob("*/resources.json"))
    analysis_cpu = sum(
        json.loads(p.read_text())["cpu_seconds"]
        for p in (ROOT / "results/v2/gate1_analysis").glob("*/analysis_resources.json")
    )
    size = sum(p.stat().st_size for p in (ROOT / "results/v2").rglob("*") if p.is_file())
    check("recorded_research_and_analysis_CPU_within_budget", raw_cpu + analysis_cpu < cfg["budget"]["cpu_seconds"])
    check("all_V2_artifacts_within_budget", size < cfg["budget"]["scratch_bytes"])
    return {
        "all_checks_pass": all(c["pass"] for c in checks),
        "checks": checks,
        "max_r2_difference": worst,
        "protected_preexisting_result_files": protected,
        "raw_CPU_seconds": raw_cpu,
        "analysis_CPU_seconds": analysis_cpu,
        "artifact_bytes": size,
        "research_revision": revision,
    }


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
