"""Validate the unapproved Amendment 2 proposal without opening recordings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "2b85d5e62529ab4d227cf7936f498531314d0ec0"
CONFIG = ROOT / "configs/v3/gate3c_amendment2.json"
FREEZE = ROOT / "docs/protocol_reviews/gate3c_amendment2_freeze.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def validate_config(cfg: dict) -> None:
    old = json.loads((ROOT / "configs/v3/gate3c_amendment1.json").read_text())
    assert cfg["execution_approved"] is False
    assert cfg["status"] == "frozen_proposal_awaiting_owner_approval"
    assert cfg["accepted_negative_checkpoint"] == CHECKPOINT
    assert cfg["no_broad_search"] is True and cfg["model_settings"] == 1
    assert cfg["primary_id"] == "F20"
    assert cfg["curve"]["query_budgets"] == [0, 1, 2, 5, 10, 20]
    assert cfg["curve"]["query_indices_one_based"] == list(range(5, 101, 5))
    assert cfg["curve"]["primary_budget"] == 20
    assert cfg["curve"]["no_best_budget_selection"] is True
    assert cfg["absolute"] == old["primary"]["absolute"]
    assert cfg["locked_future_verification_requirements"] == old["secondary"]["verification"]["safety"]
    assert cfg["latency"]["p95_per_bin_ms_max"] == 1.0
    assert cfg["data"]["assessment_dates"] == old["data"]["assessment_dates"]
    assert cfg["data"]["source_fit_dates"] == old["data"]["source_fit_dates"]
    assert cfg["data"]["source_calibration_dates_closed"] == old["data"]["source_calibration_dates"]
    assert cfg["data"]["future_after_structural_trials"] == 100
    assert cfg["data"]["raw_opens_before_approval"] == cfg["data"]["raw_source_fits_after_approval"] == 0
    assert cfg["data"]["new_source_label_fits_after_approval"] == 0
    gate = json.loads((ROOT / "results/v3/gate3c_a1/20261207T154133Z_analysis/gate.json").read_text())
    assert gate["status"] == "failed"
    assert cfg["data"]["future_panel_dates"] == gate["dates"]
    assert cfg["data"]["whole_panel_dates"] == gate["whole_dates"]
    assert len(gate["dates"]) == 44 and len(gate["whole_dates"]) == 52
    assert cfg["model"]["penalty"] == 10 and cfg["model"]["feature_rows"] == 193
    assert cfg["model"]["noise_variance"] == 0.21623432713247906
    assert cfg["model"]["forgetting"] == 1 and cfg["model"]["source_refit"] is False
    assert cfg["model"]["mean_trial_weighting"] is True
    assert cfg["model"]["divide_cumulative_loss_by_query_count"] is False
    for key in ["memory", "verification", "error_detection", "query_optimization"]:
        assert cfg["model"][key] is False
    assert cfg["increments"]["matched_controls"] == ["A20", "L20", "Q20"]
    assert cfg["increments"]["cost_justification_control"] == "F10"
    assert cfg["increments"]["paired_mean_R2_gain_min"] == 0.02
    assert cfg["increments"]["CI_lower_strictly_positive"] is True
    gates = cfg["execution_gates"]
    assert gates["attempts"] == 1 and gates["retry"] is False
    assert gates["secondary_approved"] is gates["protected_data_approved"] is gates["auto_advance"] is False
    assert gates["stop_after_primary_regardless_of_outcome"] is True
    budget = cfg["budget"]
    assert budget["cpu_seconds"] == sum(budget["allocations_cpu"].values()) == 7200
    assert budget["new_scratch_and_artifact_bytes"] == sum(budget["allocations_bytes"].values()) == 1_000_000_000
    assert budget["new_runtime_dependencies"] == budget["new_dataset_download_bytes"] == 0
    assert budget["numerical_threads"] == 1 and budget["projection_cache_bytes"] == 0
    contract = json.loads((ROOT / "configs/v3/gate3c_a1_execution.json").read_text())
    assert cfg["allowed_inputs_after_approval"] == [
        contract["input_roles"]["source"][0],
        *contract["input_roles"]["primary"],
    ]
    assert cfg["frozen_source"]["refit"] is False
    assert cfg["data"]["minimum_paired_dates"] == 30
    assert cfg["statistics"]["bootstrap_resamples"] == 10000
    assert cfg["statistics"]["circular_chronological_block_length"] == 5
    assert cfg["statistics"]["require_both_CI_methods"] is True
    assert cfg["seeds"] == dict(primary=0, iid_bootstrap=0, block5_bootstrap=0)
    assert cfg["reproduction"]["stop_on_mismatch"] is True
    assert cfg["reproduction"]["tolerance"] == 1e-8


def check() -> dict:
    cfg = json.loads(CONFIG.read_text())
    validate_config(cfg)
    freeze = json.loads(FREEZE.read_text())
    for rev in [CHECKPOINT, cfg["publication_checkpoint"]]:
        subprocess.run(["git", "merge-base", "--is-ancestor", rev, "HEAD"], cwd=ROOT, check=True)
    for rel, digest in freeze["proposal_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    for rel, digest in cfg["preserved_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel
    source = cfg["frozen_source"]
    assert hashlib.sha256((ROOT / source["path"]).read_bytes()).hexdigest() == source["sha256"]
    with (ROOT / cfg["comparison_grid"]).open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len({r["id"] for r in rows}) == 20
    assert sum(r["stage"] != "archival_only" for r in rows) == cfg["replay_traces"] == 16
    assert sum(r["stage"] == "archival_only" for r in rows) == cfg["archival_references"] == 4
    assert [r["id"] for r in rows if r["stage"] == "primary"] == ["F20"]
    assert all(r["memory"] == r["verifier"] == "none" for r in rows)
    for family in ["F", "A"]:
        assert [int(r["query_cap"]) for r in rows if r["id"].startswith(family)] == [0, 1, 2, 5, 10, 20]
    assert all(r["fit"] == "none; existing results only" for r in rows if r["stage"] == "archival_only")

    def tree(rev: str) -> dict:
        return {
            line.split("\t")[1]: line.split("\t")[0].split()[2]
            for line in git("ls-tree", "-r", rev, "results").splitlines()
        }

    original, current = tree(CHECKPOINT), tree("HEAD")
    assert all(current.get(name) == blob for name, blob in original.items())
    assert not set(git("diff", CHECKPOINT, "--name-only", "--", "results").splitlines()).intersection(original)
    for tag, expected in freeze["milestone_tags"].items():
        assert git("rev-parse", "refs/tags/" + tag) == expected
    analysis = json.loads((ROOT / freeze["artifact_analysis"]).read_text())
    assert analysis["primary_status_unchanged"] == "failed"
    assert analysis["raw_recordings_opened"] == analysis["new_model_fits"] == analysis["secondary_experiments"] == 0
    for name, digest in analysis["input_sha256"].items():
        assert name.startswith("results/v3/gate3c_a1/")
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    return dict(
        status="proposal_verified_not_approved",
        execution_approved=False,
        primary="F20",
        scientific_model_settings=1,
        replay_traces=16,
        archival_references=4,
        historical_result_blobs_preserved=len(original),
        proposal_hashes_verified=len(freeze["proposal_sha256"]),
        raw_recordings_opened=0,
        new_scientific_fits=0,
        secondary_experiments=0,
        artifact_analysis_inputs_verified=len(analysis["input_sha256"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check()
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as handle:
            handle.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
