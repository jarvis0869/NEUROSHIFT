"""Reconstruct omitted control snapshots and correct payload accounting from stored statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neuroshift.telemetry.record import new_run_dir, write_json


def control_audit(root: Path, out: Path) -> dict:
    run = root / "results/v3/gate3c/20261207T015102Z_dev"
    rows = json.loads((run / "rows.json").read_text())
    events = json.loads((run / "events.json").read_text())
    noise = float(np.load(root / "results/v3/gate3c/20261207T013055Z_source/reference.npz")["noise"])
    identity = np.r_[np.eye(2), np.zeros((1, 2))]
    costs, metrics = [], []
    for row in rows:
        if row["memory"] != "bias_only":
            continue
        date = row["date"]
        s = np.load(run / (date + "_trial_stats.npz"))
        queries = np.arange(4, min(100, len(s["ids"])), 5)
        cost = int(s["target_scalars"][queries].sum())
        costs.append(
            {
                "date": date,
                "recorded_target_scalars": row["target_scalars"],
                "correct_target_scalars": cost,
                "queries": len(queries),
                "derived_label_vectors_unchanged": row["derived_label_vectors"],
            }
        )
        if row.get("score_10") is None:
            continue
        # Bias-only posterior is a scalar precision and a two-coordinate information vector.
        # Verify against the next fixed queried trial, using residual sufficient statistics.
        residual_sum = s["sum_y"] - s["xx"][:, 2, :2]
        residual_yy = (
            s["yy"]
            + np.stack([s["xx"][:, 0, 0], s["xx"][:, 1, 1]], 1)
            - 2 * np.stack([s["xy"][:, 0, 0], s["xy"][:, 1, 1]], 1)
        )
        precision = 1.0
        information = np.zeros(2)
        deployed = np.zeros(2)
        pending = None
        q = 0
        biases = []
        for i in range(len(s["ids"])):
            biases.append(deployed.copy())
            if (i + 1) % 5 or q >= 10:
                continue
            count = int(s["count"][i])

            def loss(b, yy=residual_yy[i], num=count, rs=residual_sum[i]):
                return float(np.sum(yy + num * b * b - 2 * b * rs))

            base = loss(np.zeros(2))
            if count and loss(deployed) > base:
                deployed = np.zeros(2)
            if pending is not None and count and loss(pending) < min(loss(deployed), base):
                deployed = pending.copy()
            if count:
                precision += 1 / noise
                information += residual_sum[i] / (count * noise)
            pending = information / precision
            q += 1
        theta = np.tile(identity, (len(s["ids"]), 1, 1))
        theta[:, 2, :] = np.array(biases)
        den = s["yy"].sum(0) - s["sum_y"].sum(0) ** 2 / s["count"].sum()

        def score(t, statistics=s, denominator=den):
            per_axis = []
            for j in range(2):
                a = t[:, :, j]
                error = (
                    (np.matmul(statistics["xx"], a[:, :, None])[:, :, 0] * a).sum(1)
                    - 2 * (a * statistics["xy"][:, :, j]).sum(1)
                    + statistics["yy"][:, j]
                )
                per_axis.append(1 - error.sum() / denominator[j])
            return float(np.mean(per_axis))

        bias_value = score(theta)
        metrics.append(
            {
                "date": date,
                "method": "bias_only",
                "stored_r2": row["score_10"]["r2"],
                "reconstructed_r2": bias_value,
                "absolute_error": abs(bias_value - row["score_10"]["r2"]),
            }
        )
        e = next(e["events"] for e in events if e["date"] == date and e["memory"] == "selective_no_verification")
        checkpoints = np.array([e[0]["pre_update_coefficients"]] + [v["deployed_coefficients"] for v in e])
        t = checkpoints[np.minimum(np.arange(len(s["ids"])) // 5, 10)]
        other = next(r for r in rows if r["date"] == date and r["memory"] == "selective_no_verification")
        value = score(t)
        metrics.append(
            {
                "date": date,
                "method": "selective_no_verification",
                "stored_r2": other["score_10"]["r2"],
                "reconstructed_r2": value,
                "absolute_error": abs(value - other["score_10"]["r2"]),
            }
        )
    record = {
        "analysis_only": True,
        "model_fits": 0,
        "raw_reads": 0,
        "old_artifacts_modified": False,
        "costs": costs,
        "metrics": metrics,
        "all_metrics_match": all(v["absolute_error"] < 1e-9 for v in metrics),
        "maximum_r2_error": max(v["absolute_error"] for v in metrics),
        "corrected_bias_payload_mean": float(np.mean([v["correct_target_scalars"] for v in costs])),
        "recorded_bias_payload_mean": float(np.mean([v["recorded_target_scalars"] for v in costs])),
        "underreported_cost_sessions": sum(v["correct_target_scalars"] > v["recorded_target_scalars"] for v in costs),
        "scope": (
            "Independent scalar posterior reconstruction of existing fixed controls;"
            " no alternative algorithm, tuning or replay attempt."
        ),
    }
    write_json(out / "controls.json", record)
    assert record["all_metrics_match"], "Control reconstruction failed; do not alter stored metrics"
    return record


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = new_run_dir(root / "results/v3/gate3c_analysis", "control_audit")
    r = control_audit(root, out)
    print(out)
    print(
        json.dumps(
            {
                k: r[k]
                for k in [
                    "all_metrics_match",
                    "maximum_r2_error",
                    "corrected_bias_payload_mean",
                    "recorded_bias_payload_mean",
                    "underreported_cost_sessions",
                ]
            }
        )
    )
