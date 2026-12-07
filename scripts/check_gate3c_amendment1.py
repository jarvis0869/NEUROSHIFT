"""Check the frozen proposal and provenance without opening any raw recording."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v3/gate3c_amendment1.json"
FREEZE = ROOT / "docs/protocol_reviews/gate3c_amendment1_freeze.json"
CHECKPOINT = "bd234e53e3f0d6309cb1af011def4c982f0424f9"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check() -> dict:
    cfg = json.loads(CONFIG.read_text())
    old = json.loads((ROOT / "configs/v3/gate3c.json").read_text())
    freeze = json.loads(FREEZE.read_text())
    assert cfg["publication_checkpoint"] == CHECKPOINT
    subprocess.run(["git", "merge-base", "--is-ancestor", CHECKPOINT, "HEAD"], cwd=ROOT, check=True)
    assert cfg["status"] == "frozen_proposal_awaiting_owner_approval"
    assert cfg["execution_approved"] is False
    assert cfg["no_broad_search"] is True and cfg["neural_candidate_settings"] == 1
    assert cfg["model"]["rank"] == 2 and cfg["model"]["online_parameter_rows"] == 5
    assert cfg["data"]["raw_reads_before_approval"] == 0 and cfg["data"]["new_downloads"] is False
    assert cfg["data"]["source_fit_dates"] == old["tuning_dates"]
    assert cfg["data"]["source_calibration_dates"] == old["calibration_dates"]
    assert cfg["data"]["assessment_dates"] == old["development_dates"]
    roles = [cfg["data"][k] for k in ["source_fit_dates", "source_calibration_dates", "assessment_dates"]]
    assert list(map(len, roles)) == [3, 3, 55]
    assert len(set(sum(roles, []))) == 61
    assert cfg["secondary"]["conditional_on_primary_pass"] is True
    assert cfg["secondary"]["not_primary_rescue"] is True
    assert cfg["secondary"]["requires_separate_owner_approval_after_primary"] is True
    assert cfg["primary"]["memory"] == "none" and cfg["primary"]["verification"] == "none"
    assert cfg["primary"]["queries"] == 10 and cfg["primary"]["minimum_paired_dates"] == 30
    with (ROOT / cfg["grid_file"]).open() as handle:
        rows = list(csv.DictReader(handle))
    counts = {stage: sum(row["stage"] == stage for row in rows) for stage in {r["stage"] for r in rows}}
    assert counts == {"P": 14, "D-memory": 6, "D-query": 9, "D-verification": 4}
    assert len(rows) == cfg["grid_rows"] == 33
    assert len({row["id"] for row in rows}) == len(rows)
    assert [row["id"] for row in rows if row["stage"] == "P"] == cfg["primary"]["ids"]
    assert all(row["memory"] == "none" and row["verifier"] == "none" for row in rows if row["stage"] == "P")
    assert cfg["secondary"]["memory"]["default_candidate"] == "pooled; selective is comparator only"
    budget = cfg["budget"]
    assert budget["cpu_seconds"] == sum(budget["allocations_cpu"].values()) == 7200
    assert budget["new_scratch_and_artifact_bytes"] == sum(budget["scratch_allocations_bytes"].values()) == 1000000000
    assert budget["new_runtime_dependencies"] == budget["new_dataset_download_bytes"] == 0
    assert budget["numerical_threads"] == 1
    for rel, expected in cfg["preserved_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    for rel, expected in freeze["proposal_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    historical = {}
    for line in git("ls-tree", "-r", CHECKPOINT, "results").splitlines():
        meta, rel = line.split("\t", 1)
        historical[rel] = meta.split()[2]
    current = {}
    for line in git("ls-tree", "-r", "HEAD", "results").splitlines():
        meta, rel = line.split("\t", 1)
        current[rel] = meta.split()[2]
    assert all(current.get(rel) == blob for rel, blob in historical.items())
    for tag, expected in freeze["milestone_tags"].items():
        assert git("rev-parse", "refs/tags/" + tag) == expected, tag
    return dict(
        status="proposal_verified_not_approved",
        publication_checkpoint=CHECKPOINT,
        publication_checkpoint_is_ancestor=True,
        neural_candidate_settings=1,
        comparison_rows=counts,
        historical_result_blobs_unchanged=len(historical),
        execution_approved=False,
        raw_recordings_opened=0,
        new_scientific_experiments=0,
        proposal_files_sha256_verified=len(freeze["proposal_sha256"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional new evidence file; existing paths are never overwritten")
    args = parser.parse_args()
    result = check()
    text = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        with args.output.open("x") as handle:
            handle.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
