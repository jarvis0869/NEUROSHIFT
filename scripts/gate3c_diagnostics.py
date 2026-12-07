"""Descriptive artifact diagnostics only. No fits, threshold selection or raw data access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.neurobench.v3.gate3c_report import average_by_date, contrast
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json


def diagnostics(run: Path, out: Path) -> dict:
    rows = json.loads((run / "rows.json").read_text())
    diag = json.loads((run / "diagnostics.json").read_text())
    events = json.loads((run / "events.json").read_text())
    primary = {r["date"] for r in rows if r["memory"] == "selective" and r["schedule"] == "fixed" and r.get("score_10")}
    identity = np.r_[np.eye(2), np.zeros((1, 2))]
    memory = {}
    future = {}
    harm = {}
    for name in ["none", "selective", "random", "carry_all", "most_recent", "continual"]:
        selected = [r for r in rows if r["memory"] == name and r["schedule"] == "fixed" and r["memory_seed"] == 0]
        memory[name] = {
            "seed0_recorded_sessions": len(selected),
            "seed0_retrieved_sessions": sum(bool(r["memory_sessions"]) for r in selected),
            "seed0_nonidentity_initial_map_sessions": sum(
                np.linalg.norm(np.array(r["coefficients"][0]) - identity) > 1e-8 for r in selected
            ),
            "seed0_initial_coefficient_distance_mean": float(
                np.mean([np.linalg.norm(np.array(r["coefficients"][0]) - identity) for r in selected])
            ),
        }
        values = average_by_date(rows, name, "fixed", lambda r: r["curves"][10] if len(r["curves"]) > 10 else None)
        future[name] = {"dates": len(values), "mean_future_r2_at10": float(np.mean(list(values.values())))}
        values_harm = average_by_date(rows, name, "fixed", lambda r: (r.get("score_10") or {}).get("harmful_share"))
        beneficial = average_by_date(
            rows,
            name,
            "fixed",
            lambda r: (
                r["score_10"]["beneficial_retained"] / r["score_10"]["trial_count"] if r.get("score_10") else None
            ),
        )
        conditional = average_by_date(
            rows,
            name,
            "fixed",
            lambda r: (
                r["score_10"]["harmful_share"] / r["score_10"]["coverage"]
                if r.get("score_10") and r["score_10"]["coverage"] > 0
                else None
            ),
        )
        harm[name] = {
            "mean_harmful_trial_share": float(np.mean(list(values_harm.values()))),
            "mean_beneficial_trial_share": float(np.mean(list(beneficial.values()))),
            "mean_harmful_share_conditional_on_correction": float(np.mean(list(conditional.values()))),
        }
    angle = {
        m: {
            d["date"]: float(np.nanmean(d["angular_error"]) * 180 / np.pi)
            for d in diag
            if d["memory"] == m and d["date"] in primary
        }
        for m in ["selective", "none"]
    }
    selected_auroc = {
        m: {d["date"]: d[m + "_auroc"] for d in diag if d["memory"] == "selective" and d["date"] in primary}
        for m in ["risk", "movement"]
    }
    transition = {}
    for name in ["selective", "none", "selective_no_verification"]:
        records = [v for e in events if e["memory"] == name and e["date"] in primary for v in e["events"]]
        transition[name] = {
            "queried_trial_records": len(records),
            "accepted": sum(v["pending_verdict"] == "accepted" for v in records),
            "rejected": sum(v["pending_verdict"] == "rejected" for v in records),
            "rollbacks": sum(bool(v.get("rolled_back_to_reference", False)) for v in records),
            "harmful_prevented": sum(bool(v.get("harmful_prevented", False)) for v in records),
        }
    baseline = {}
    primary_rows = [r for r in rows if r["memory"] == "selective" and r["schedule"] == "fixed" and r["date"] in primary]
    for name in primary_rows[0]["baseline"]:
        values = {r["date"]: r["baseline"][name] for r in primary_rows}
        baseline[name] = {
            "median": float(np.median(list(values.values()))),
            "worst_dates": sorted(values.items(), key=lambda p: p[1])[:3],
        }
    record = {
        "analysis_only": True,
        "posthoc_descriptive": True,
        "model_fits": 0,
        "raw_reads": 0,
        "primary_k10_dates": len(primary),
        "memory_actual_parameter_loads": memory,
        "fixed_future_accuracy": future,
        "harm_and_benefit": harm,
        "angular_error_degrees": {k: float(np.mean(list(v.values()))) for k, v in angle.items()},
        "selective_minus_reset_angle": contrast(angle["selective"], angle["none"]),
        "risk_auroc_means": {k: float(np.mean(list(v.values()))) for k, v in selected_auroc.items()},
        "verification_transitions": transition,
        "baseline_distribution": baseline,
    }
    write_json(out / "diagnostics.json", record)
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = new_run_dir(root / "results/v3/gate3c_analysis", "descriptive_diagnostics")
    write_json(out / "environment.json", {"git": git_state(root), "environment": environment(), "analysis_only": True})
    diagnostics(args.run.resolve(), out)
    print(out)


if __name__ == "__main__":
    main()
