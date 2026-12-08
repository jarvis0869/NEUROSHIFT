"""Postrun challenge: independently verify generated worlds, remaining metadata and cost labels.

No fits or new observations. The original audit is retained unchanged.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from neuroshift.telemetry.record import new_run_dir, write_json


def normalized_noise(seed: int, day: int, count: int, stream: int, amplitude: float) -> np.ndarray:
    a = np.random.default_rng(np.random.SeedSequence([seed, day + 10, stream])).normal(size=(count, 2))
    return amplitude * a / np.linalg.norm(a, axis=1)[:, None]


def verify_world(cfg: dict, data: dict, scenario: str, seed: int) -> float:
    maximum = 0.0
    for day, x in enumerate(data["x"]):
        stage = day - cfg["warmup_days"]
        angle, mean_shift = 0.0, 0.0
        if stage >= 0:
            if scenario == "stable_covariate_shift":
                mean_shift = 0.5 * np.sin(stage)
            elif scenario == "gradual_drift":
                angle = stage * np.pi / (cfg["assessment_days"] - 1)
            elif scenario == "abrupt_drift" and stage >= cfg["assessment_days"] // 2:
                angle = np.pi
            elif scenario == "recurring_states":
                state = (stage // 2) % 2
                angle, mean_shift = state * np.pi / 2, (2 * state - 1) * 0.8
            elif scenario == "misleading_history":
                angle = np.pi
        z = np.random.default_rng(np.random.SeedSequence([seed, day + 10, 0])).normal(
            size=(len(x), cfg["feature_dimension"])
        )
        z[:, 2] += mean_shift
        z /= np.sqrt(np.sum(z * z, axis=1))[:, None]
        expected_x = np.column_stack([z, np.ones(len(z))]) / np.sqrt(2)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        mean = (expected_x[:, :2] * 0.5) @ rotation
        if stage >= 0 and scenario == "late_hidden_flip":
            mean[cfg["calibration_rounds"] :] *= -1
        if stage >= 0 and scenario == "support_gap":
            mean[expected_x[:, 0] < 0] *= -1
        target = mean + normalized_noise(seed, day, len(x), 1, 0.02)
        paid = target + normalized_noise(seed, day, len(x), 2, 0.25 if scenario == "noisy_feedback" else 0)
        q = data["queried"][day]
        for actual, expected in [
            (x, expected_x),
            (data["target_mean"][day], mean),
            (data["target"][day], target),
            (data["feedback"][day, q], paid[q]),
        ]:
            error = np.max(np.abs(actual - expected)) if actual.size else 0.0
            maximum = max(maximum, float(error))
            if error > 1e-12:
                raise AssertionError("registered synthetic world mismatch")
    return maximum


def challenge(run: Path, out: Path) -> dict:
    start = time.process_time()
    cfg = json.loads((run / "environment.json").read_text())["config"]
    worst, cells = 0.0, 0
    for scenario in cfg["scenarios"]:
        for seed in cfg["seeds"]:
            for budget in cfg["expected_queries"]:
                for policy in cfg["query_policies"]:
                    with np.load(run / f"{scenario}_seed{seed}_B{budget}_{policy}.npz", allow_pickle=False) as a:
                        worst = max(worst, verify_world(cfg, dict(a), scenario, seed))
                    cells += 1
    rows = json.loads((run / "scalar_stress.json").read_text())
    order = ["null", "helpful", "harmful", "late_flip", "feedback_bias", "propensity_mismatch"]
    with np.load(run / "scalar_stress.npz", allow_pickle=False) as a:
        for row in rows:
            case, p, seed = row["case"], row["p"], row["seed"]
            n = cfg["verification_rounds"]
            mean = (
                np.zeros(n)
                if case == "null"
                else np.full(n, -0.2 if case in ["harmful", "feedback_bias", "propensity_mismatch"] else 0.2)
            )
            if case == "late_flip":
                mean[n // 2 :] = -0.2
            rng = np.random.default_rng(np.random.SeedSequence([seed, order.index(case), int(p * 1000), 991]))
            true = cfg["prior_radius"] * (2 * (rng.random(n) < (mean / cfg["prior_radius"] + 1) / 2) - 1)
            feedback = -true if case == "feedback_bias" else true
            probability = np.where(feedback > 0, min(1, 2 * p), 0) if case == "propensity_mismatch" else p
            query = rng.random(n) < probability
            prefix = f"{case}_p{int(p * 1000)}_seed{seed}"
            for key, expected in [("_true", true), ("_feedback", feedback), ("_q", query)]:
                np.testing.assert_array_equal(a[prefix + key], expected)
            expected_valid = case not in ["feedback_bias", "propensity_mismatch"] or (
                row["estimand"] == "proxy_average" and case == "feedback_bias"
            )
            assert row["assumptions_hold"] == expected_valid
            assert row["forecast_stationary"] == (case != "late_flip")
            assert row["final_target_mean"] == mean[-1]
            assert abs(row["final_average"] - mean.mean()) < 1e-12
    frame = pd.DataFrame(json.loads((run / "rows.json").read_text()))
    by_policy = (
        frame[frame.method == "reset"]
        .groupby(["budget_expected", "policy"])
        .agg(
            actual_mean_queries=("current_queries", "mean"),
            actual_max_queries=("current_queries", "max"),
            acquisitions=("current_queries", "sum"),
            dates=("current_queries", "size"),
        )
    )
    by_policy.to_csv(out / "actual_feedback_by_policy.csv")
    anchors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    null = np.array([[0.0], [0.0], [1.0]])
    alternative = null @ np.array([[1.0, -1.0]])
    assert np.array_equal(anchors @ alternative, np.zeros((2, 2)))
    write_json(
        out / "semantic_anchor_witness.json",
        dict(
            anchor_rank=int(np.linalg.matrix_rank(anchors)),
            feature_dimension=3,
            output_dimension=2,
            anchor_prediction_difference=(anchors @ alternative).tolist(),
            unlabelled_prediction_difference=(np.array([0.0, 0.0, 1.0]) @ alternative).tolist(),
            new_fits=0,
            real_recording_reads=0,
        ),
    )
    result = dict(
        passed=True,
        generated_decoder_cells_verified=cells,
        maximum_generated_world_error=worst,
        scalar_rows_additionally_verified=len(rows),
        scalar_final_means_assumption_flags_and_fixed_world_seeds_verified=True,
        audit_scope_clarification=(
            "Original scalar audit checked recorded inference outcomes. "
            "This addition covers remaining metadata and generated-world identities."
        ),
        cost_label_discrepancy=(
            "Frozen budget_expected/expected_queries B is an exact expected query count only "
            "for uniform sampling. Disagreement gives a conditional count between B/2 and1.5B. Report actual costs; "
            "do not interpret policy contrasts as equal expected-budget efficiency."
        ),
        primary_unchanged=True,
        new_fits=0,
        real_recording_reads=0,
        CPU_seconds=time.process_time() - start,
    )
    write_json(out / "verification_addendum.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = new_run_dir(args.run.parent, "challenge")
    challenge(args.run, out)
    print(out)


if __name__ == "__main__":
    main()
