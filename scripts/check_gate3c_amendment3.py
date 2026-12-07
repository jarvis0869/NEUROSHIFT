"""Validate the unapproved A3 proposal and accepted artifacts without raw data or fitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "03daeebdd9f457459bd4242d8524f39457dda219"
CONFIG = ROOT / "configs/v3/gate3c_amendment3.json"
FREEZE = ROOT / "docs/protocol_reviews/gate3c_amendment3_freeze.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def validate_config(c: dict) -> None:
    a = json.loads((ROOT / "configs/v3/gate3c_amendment2.json").read_text())
    assert c["execution_approved"] is False and c["accepted_checkpoint"] == CHECKPOINT
    assert c["primary_id"] == "P10" and c["primary_current_query_cap"] == 10
    assert c["source_fits"] == 0 and c["model_settings"] == 1
    assert c["accepted_decoder"] == a["model"] and c["frozen_source"] == a["frozen_source"]
    for key in [
        "assessment_dates",
        "source_fit_dates",
        "source_calibration_dates_closed",
        "future_panel_dates",
        "whole_panel_dates",
    ]:
        assert c["data"][key] == a["data"][key], key
    assert c["data"]["raw_source_access"] is False
    assert len(c["allowed_inputs"]) == 55
    assert c["allowed_inputs"] == [
        v for v in a["allowed_inputs_after_approval"] if v["date"] in a["data"]["assessment_dates"]
    ]
    assert c["absolute"] == a["absolute"]
    assert c["locked_future_verification_requirements"] == a["locked_future_verification_requirements"]
    assert c["budget_curve"] == [0, 1, 2, 5, 10, 20]
    assert c["query_schedule"]["query_indices_one_based"] == a["curve"]["query_indices_one_based"]
    m = c["memory"]
    assert m["initial_DEV_bank"] == "empty" and m["prior_copies"] == 1 and m["data_weights"] == 1
    for key in [
        "source_likelihood_readded",
        "prior_or_posterior_as_donor",
        "carry_preprocessing_state",
        "selective_similarity_retrieval",
        "history_weight_search",
    ]:
        assert m[key] is False, key
    assert m["dedup_key"] == ["dataset_sha256", "date", "trial_id", "start", "end"]
    assert m["forgetting"] == 1 and m["teacher_labels_per_date"] == 0
    assert m["random_sort_key"] == ["origin_session_ordinal", "query_ordinal_one_based", "trial_id"]
    assert m["history_cap_matches_current_cap"] and m["random_seed"] == 0
    assert m["zero_current_probe"] == dict(
        id="Z00",
        history="P10 available prior history",
        current_queries=0,
        conditional=True,
        self_funded_zero_query_policy=False,
        can_rescue_primary=False,
    )
    assert c["noninferiority"] == dict(
        reference="F20_reference",
        future_R2_CI_lower_strictly_greater_than=-0.02,
        whole_R2_CI_lower_strictly_greater_than=-0.02,
        angle_difference_CI_upper_strictly_less_than_degrees=3.0,
        require_both_methods=True,
    )
    assert c["added_value"] == dict(
        reference="R10", future_mean_R2_gain_min=0.02, paired_CI_lower_strictly_positive=True
    )
    assert c["harmful_transfer"] == dict(
        reference="R10",
        harm_date_if_R2_difference_less_than=-0.02,
        harm_date_fraction_max=0.1,
        harm_fraction_CI_upper_max=0.2,
        worst_date_R2_difference_min=-0.1,
        abstention=False,
        drop_adverse_dates=False,
    )
    assert c["feedback_reduction"]["post_source_target_scalar_ratio_max"] == 0.6
    assert c["feedback_reduction"]["post_source_query_ratio_max"] == 0.6
    assert c["feedback_reduction"]["source_plus_trajectory_scalar_ratio_strictly_less_than"] == 1.0
    assert c["feedback_reduction"]["source_cost_charged_once"] is True
    assert c["statistics"]["bootstrap_resamples"] == 10000 and c["statistics"]["seed"] == 0
    assert c["statistics"]["circular_chronological_block_length"] == 5
    assert c["statistics"]["require_both_CI_methods"] is True
    assert c["adverse_dates"] == ["2018-01-08", "2018-01-17", "2018-06-11"]
    assert c["budget"]["cpu_seconds"] == 7200 and c["budget"]["new_scratch_and_artifact_bytes"] == 1000000000
    assert c["budget"]["new_runtime_dependencies"] == c["budget"]["new_dataset_download_bytes"] == 0
    assert c["budget"]["numerical_threads"] == 1 and not c["budget"]["retry_authorized"]
    g = c["execution_gates"]
    assert g["attempts_after_approval"] == 1 and g["automatic_retries"] == 0 and g["stop_on_interruption"]
    for key in [
        "recording_access_now",
        "new_scientific_fits_now",
        "runner_implemented",
        "diagnostic_rescue",
        "protected_data_approved",
        "secondary_family_approved",
        "auto_advance",
    ]:
        assert g[key] is False, key
    assert g["stop_after_primary_regardless_of_outcome"] is True


def check() -> dict:
    cfg = json.loads(CONFIG.read_text())
    validate_config(cfg)
    freeze = json.loads(FREEZE.read_text())
    for name, expected in {**freeze["proposal_sha256"], **cfg["accepted_sha256"]}.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    grid = list(csv.DictReader((ROOT / cfg["comparison_grid"]).open()))
    assert len(grid) == 28 and len({r["id"] for r in grid}) == 28
    for family in ["R", "P", "M", "J"]:
        rows = [r for r in grid if r["id"] in {f"{family}{k:02}" for k in cfg["budget_curve"]}]
        assert [int(r["current_cap"]) for r in rows] == cfg["budget_curve"]
        assert all(r["current_cap"] == r["historical_acquisition_cap"] for r in rows)
    assert [r["id"] for r in grid if r["role"] == "sole primary"] == ["P10"]
    gate = json.loads((ROOT / freeze["accepted_gate"]).read_text())
    assert gate["status"] == "passed" and gate["primary"] == "F20"
    assert gate["dates"] == cfg["data"]["future_panel_dates"]
    analysis = json.loads((ROOT / freeze["proposal_analysis"]).read_text())
    assert (
        analysis["raw_recordings_opened"]
        == analysis["new_model_fits"]
        == analysis["new_memory_policies_evaluated"]
        == 0
    )
    assert analysis["storage"]["retained_upper_bound_bytes"] == 674410576
    for name, expected in analysis["input_sha256"].items():
        assert name.startswith("results/v3/gate3c_a2/") or name == "configs/v3/gate3c_amendment2.json"
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected

    def tree(rev: str) -> dict[str, str]:
        return {
            line.split("\t")[1]: line.split("\t")[0].split()[2]
            for line in git("ls-tree", "-r", rev, "results").splitlines()
        }

    old, current = tree(CHECKPOINT), tree("HEAD")
    assert all(current.get(n) == h for n, h in old.items())
    assert not set(git("diff", CHECKPOINT, "--name-only", "--", "results").splitlines()).intersection(old)
    for tag, expected in freeze["milestone_tags"].items():
        assert git("rev-parse", "refs/tags/" + tag) == expected
    assert subprocess.run(["git", "merge-base", "--is-ancestor", CHECKPOINT, "HEAD"], cwd=ROOT).returncode == 0
    return dict(
        status="frozen_proposal_verified_not_approved",
        primary="P10",
        execution_approved=False,
        accepted_F20_preserved=True,
        accepted_input_hashes=len(cfg["accepted_sha256"]),
        proposal_hashes=len(freeze["proposal_sha256"]),
        historical_result_blobs_preserved=len(old),
        grid_rows=len(grid),
        new_model_fits=0,
        new_memory_policies_evaluated=0,
        raw_recordings_opened=0,
        retained_upper_bound_bytes=analysis["storage"]["retained_upper_bound_bytes"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(check(), indent=2) + "\n"
    if args.output:
        with args.output.open("x") as f:
            f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
