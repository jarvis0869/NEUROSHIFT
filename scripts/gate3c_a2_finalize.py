"""Finalize approved A2 reporting from immutable artifacts; no raw reads or fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/v3/gate3c_a2"
RUN = BASE / "20261207T193634Z_restart_primary"
ANALYSIS = BASE / "20261207T200634Z_restart_analysis"
FAILED = BASE / "20261207T180315Z_primary"
OLD = ROOT / "results/v3/gate3c_a1/20261207T153623Z_primary"


def read(path: Path):
    return json.loads(path.read_text())


def finalize(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    cfg = read(ROOT / "configs/v3/gate3c_amendment2.json")
    gate = read(ANALYSIS / "gate.json")
    rows = read(RUN / "rows.json")
    ledger = read(ANALYSIS / "feedback_accounting.json")
    by_date = {(r["date"], r["arm"]): r for r in rows}
    dates = cfg["data"]["future_panel_dates"]
    failures = dict(
        negative_F20_dates=[
            dict(date=d, R2=by_date[d, "F20"]["future_r2"], angle=by_date[d, "F20"]["future_angle"])
            for d in dates
            if by_date[d, "F20"]["future_r2"] <= 0
        ],
        F20_worse_than_F10_dates=[
            dict(date=d, gain=by_date[d, "F20"]["future_r2"] - by_date[d, "F10"]["future_r2"])
            for d in dates
            if by_date[d, "F20"]["future_r2"] < by_date[d, "F10"]["future_r2"]
        ],
        worst_F20_date=min((by_date[d, "F20"] for d in dates), key=lambda x: x["future_r2"]),
        mean_harmful_trial_share_all_scored={
            a: float(np.mean([r["harmful_trial_share"] for r in rows if r["arm"] == a]))
            for a in ["F10", "F20", "A20", "L20", "Q20"]
        },
        scope="Descriptive registered-output failure analysis, no new hypothesis/model/panel.",
    )
    (out / "failure_analysis.json").write_text(json.dumps(failures, indent=2) + "\n")
    failed_events = read(FAILED / "2016-10-12_diagnostics.json")["feedback"]
    historical = []
    for d in sorted({r["date"] for r in rows}):
        historical.extend(dict(date=d, **e) for e in read(OLD / (d + "_diagnostics.json"))["feedback"])
    executed = [dict(date="2016-10-12", **e) for e in failed_events] + ledger["events"]
    failed_ids = {("2016-10-12", e["trial_id"]) for e in failed_events}
    restart_ids = {(e["date"], e["trial_id"]) for e in ledger["events"]}
    old_ids = {(e["date"], e["trial_id"]) for e in historical}
    feedback = dict(
        scope="Simulated per-policy task-target access; no actual new human-feedback acquisition is claimed.",
        original_failed_attempt_queries=len(failed_events),
        restart_query_union=len(restart_ids),
        A2_executed_reveal_deliveries=len(executed),
        unique_A2_information_union=len(failed_ids | restart_ids),
        repeated_failed_attempt_queries=len(failed_ids & restart_ids),
        historical_A1_query_union=len(old_ids),
        historical_A1_overlap_with_restart=len(old_ids & restart_ids),
        union_with_A1_and_failed_attempt=len(old_ids | failed_ids | restart_ids),
        totals_including_failed_attempt={
            k: sum(e[k] for e in executed)
            for k in [
                "target_scalars",
                "target_change_indices",
                "derived_label_vectors",
                "compressed_target_payload_bytes",
                "materialized_label_array_bytes",
                "duration_seconds",
            ]
        },
        failed_attempt_totals={
            k: sum(e[k] for e in failed_events)
            for k in ["target_scalars", "target_change_indices", "derived_label_vectors"]
        },
        source_supervision=ledger["source_supervision"],
        source_fits=0,
        historical_teacher_acquisition=0,
        current_policy_prefix_costs=(
            "Unchanged in registered feedback_accounting.json; all six caps charged their own actual prefix."
        ),
        privileged_cost_limitation=(
            "H12/H13 derived-label counts available; scalar/change-index totals absent and never imputed."
        ),
    )
    (out / "cumulative_feedback_ledger.json").write_text(json.dumps(feedback, indent=2) + "\n")
    prior = read(ROOT / "configs/v3/gate3c_a2_restart.json")["prior_resources"]
    primary = read(RUN / "resources.json")
    analysis = read(ANALYSIS / "resources.json")
    primary_sum = prior["primary_cpu_seconds"] + primary["cpu_seconds"]
    analysis_sum = prior["analysis_cpu_seconds"] + analysis["cpu_seconds"]
    size = sum(f.stat().st_size for f in BASE.rglob("*") if f.is_file())
    resources = dict(
        status="within_original_cumulative_caps",
        prior_primary_cpu_seconds=prior["primary_cpu_seconds"],
        restart_primary_cpu_seconds=primary["cpu_seconds"],
        cumulative_primary_cpu_seconds=primary_sum,
        prior_analysis_cpu_seconds=prior["analysis_cpu_seconds"],
        restart_analysis_cpu_seconds=analysis["cpu_seconds"],
        cumulative_analysis_cpu_seconds=analysis_sum,
        original_engineering_charge_preserved=1600,
        restart_engineering_contingency_charge=1600,
        cumulative_engineering_charge=3200,
        total_conservative_cpu_charge=3200 + primary_sum + analysis_sum,
        cpu_ceiling=7200,
        retained_research_bytes_at_snapshot=size,
        retained_cap=700000000,
        total_artifact_cap=1000000000,
        max_batch_RSS_native=primary["max_rss_native_units"],
        RSS_units="bytes on measured Darwin run",
        precision_plus_information_bytes=(193**2 + 193 * 2) * 8,
        resource_snapshot_discrepancies=dict(
            primary_reported_cumulative_minus_stage_sum=primary["cumulative_primary_cpu_seconds"] - primary_sum,
            analysis_reported_cumulative_minus_stage_sum=analysis["cumulative_analysis_cpu_seconds"] - analysis_sum,
            explanation=(
                "Source ledgers call the CPU clock twice; their cumulative fields are "
                "microseconds-later snapshots. Consistent stage sums are used here; originals are "
                "preserved."
            ),
        ),
        storage_scope=(
            "Logical retained A2 artifacts include failures and all successful stages; "
            "Git/checkout duplication is not a second scientific artifact set."
        ),
        engineering_scope=(
            "Original engineering charge is never reset. The distinct original contingency is "
            "fully charged once for restart engineering/CI; exact local checks and CI timing are "
            "separate, not invented CPU measurements."
        ),
        new_download_bytes=0,
        new_runtime_dependencies=0,
        source_fits=0,
        secondary_experiments=0,
    )
    assert (
        primary_sum < 3000
        and analysis_sum < 1000
        and resources["total_conservative_cpu_charge"] < 7200
        and size < 700000000
    )
    (out / "resources.json").write_text(json.dumps(resources, indent=2) + "\n")
    text = (ANALYSIS / "REPORT.md").read_text()
    for a, b in [("same44", "same 44"), ("trials101", "trials 101"), ("fixed52", "fixed 52")]:
        text = text.replace(a, b)
    text += "\n## Complete primary criterion audit\n\n"
    f = gate["absolute"]["F20"]
    checks = [
        ("Mean future R²", f["mean_R2"], ">=0.20"),
        ("Median future R²", f["median_R2"], ">=0.20"),
        ("Positive-date fraction", f["fraction_positive"], ">=0.80"),
        ("Mean trial angular error", f["mean_angle"], "<=60 degrees"),
    ]
    text += "| Criterion | Observed | Requirement |\n|---|---|---|\n"
    for name, value, required in checks:
        text += f"| {name} | {value:.6f} | {required} |\n"
    for method in ["iid", "block5"]:
        m = f[method]
        text += f"| {method} lower mean R² | {m['R2_CI'][0]:.6f} | >=0.10 |\n"
        text += f"| {method} upper angle bound | {m['angle_CI'][1]:.6f} | <=75 degrees |\n"
        text += f"| {method} lower whole-session R² | {m['whole_R2_CI'][0]:.6f} | >0 |\n"
    text += (
        f"| Source-only inference p95 | {gate['source_latency']['p95_ms']:.6f} ms/bin | <1 |\n| "
        f"Paired future dates | {len(dates)} | >=30, exact fixed panel |\n"
    )
    text += (
        "\nAll four matched/control cost-justification contrasts above passed the >=0.02 gain "
        "and strictly positive lower-bound requirements under both methods. No zero-query "
        "baseline met the absolute floor, so the extra simplicity contrast was not triggered. "
        "No threshold or model was changed.\n"
    )
    text += (
        "\n## Full-neural learning-curve uncertainty\n\n| Queries | Mean future R² | IID 95% | "
        "Block-five 95% | Median | Angle degrees |\n|---|---:|---|---|---:|---:|\n"
    )
    for k in [0, 1, 2, 5, 10, 20]:
        m = gate["absolute"][f"F{k:02}"]
        text += (
            f"| {k} | {m['mean_R2']:.6f} | {m['iid']['R2_CI']} | {m['block5']['R2_CI']} | "
            f"{m['median_R2']:.6f} | {m['mean_angle']:.3f} |\n"
        )
    text += "\n## Failure cases and interpretation\n\n"
    text += (
        f"{len(failures['negative_F20_dates'])} of {len(dates)} dates have nonpositive future "
        f"R²; {len(failures['F20_worse_than_F10_dates'])} dates worsen from ten to twenty "
        f"queries. No date was removed. Worst future date: "
        f"{failures['worst_F20_date']['date']}, R² "
        f"{failures['worst_F20_date']['future_r2']:.6f}. Every adverse date and harmful-trial "
        f"share is in failure_analysis.json and the session table. No harmful-correction "
        f"prevention or verification claim follows from the mean gain.\n"
    )
    text += (
        "\nThe primary passes its frozen engineering floor on familiar DEV, with simulated "
        "task-target feedback. All six points were prespecified; twenty is the passing "
        "registered primary, not an identified minimum sufficient or optimal feedback budget. "
        "Ten versus twenty also changes the recency of the last label before the common future "
        "period, so quantity and timing are not isolated. Repeated one-participant development "
        "data and block-five sensitivity intervals do not constitute independent validation.\n"
    )
    text += (
        "\nThe matched twenty-query full-neural model strongly exceeds the registered "
        "affine/output-only controls. These controls share targets, paid trials and source "
        "supervision, while their function-space priors differ; this does not prove every "
        "low-dimensional representation fails. Each full readout still maps to two outputs. "
        "The extra capacity concerns available neural input directions, not an assertion "
        "of 193-dimensional human intention. H13 is a privileged reference with different label "
        "amount, timing, objective and prior; its descriptive score is not a matched-budget "
        "comparison or minimum-feedback bound.\n"
    )
    text += (
        "\nSupported capability is supervised within-session readout learning under this fixed "
        "offline replay. Genuine uncertainty recognition, autonomous mistake "
        "detection/identification, correction selection, prospective verification, independent "
        "validation and clinical/closed-loop performance remain unestablished. The original "
        "NeuroShift ambition remains intact. The next leading foundation is this frozen "
        "full-neural learner; any further study requires owner approval. No additional "
        "experiment or hardware step follows from this pass.\n"
    )
    text += "\n## Feedback, resource and preservation evidence\n\n"
    text += (
        f"The restart uses {len(restart_ids)} unique paid trial reveals. The failed attempt "
        f"adds {len(failed_events)} repeated deliveries, yielding {len(executed)} executed "
        f"deliveries and {len(failed_ids | restart_ids)} unique A2 (date,trial_id) records. "
        f"Source supervision and historical A1 overlap are retained in "
        f"cumulative_feedback_ledger.json; they are not free pretraining or newly acquired "
        f"human confirmations. Compressed target-coordinate/onset payloads, materialized "
        f"direction/validity arrays and observed cursor data are distinct costs. Every policy "
        f"is charged its own prefix. Privileged scalar/index costs remain unknown.\n"
    )
    text += (
        f"\nCumulative replay CPU is {primary_sum:.6f} seconds and artifact-analysis CPU "
        f"{analysis_sum:.6f}; preserving the original engineering charge and charging the "
        f"distinct restart contingency gives {resources['total_conservative_cpu_charge']:.6f} "
        f"seconds, below 7200. Retained A2 artifacts at this snapshot: {size} bytes, below 700 "
        f"MB/1 GB. There is no projection cache, new dataset or runtime dependency. Batch peak "
        f"RSS was {primary['max_rss_native_units']} bytes; this includes loaded "
        f"recordings/features/evaluation arrays. The 193-row precision/information state is "
        f"{resources['precision_plus_information_bytes']} bytes, plus factorization/workspace. "
        f"Batch RSS is not a streaming-hardware certification.\n"
    )
    text += (
        "\nThe original metadata failure and scientifically unevaluable partial run remain "
        "unchanged. Additive restart authorization de92230 preceded all restarted raw access; "
        "raw results were committed at 6612822 before independent analysis. First-date "
        "reproduction passed 504 checks with zero numerical array difference before the next "
        "recording. Every ten-query A1 prefix also reproduced within 1e-8. Source fitting, "
        "source-calibration recordings, all protected datasets, secondary experiments and "
        "hardware remain closed. Final engineering, exact-revision CI and SHA manifests "
        "accompany delivery.\n"
    )
    text += "\nStop for owner review. No further automatic retry or experiment is authorized.\n"
    (out / "REPORT.md").write_text(text)
    print(
        json.dumps(
            dict(
                primary=gate["status"],
                total_cpu_charge=resources["total_conservative_cpu_charge"],
                retained_bytes=size,
                negative_dates=len(failures["negative_F20_dates"]),
                regression_dates=len(failures["F20_worse_than_F10_dates"]),
            )
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    finalize(args.output)


if __name__ == "__main__":
    main()
