"""Publish completed A3 artifacts without recording access, fitting or new experiments."""

# ruff: noqa: E501

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/v3/gate3c_a3"
PRIMARY = BASE / "20261207T235854Z_primary"
ANALYSIS = BASE / "20261208T001218Z_analysis"


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    gate = read(ANALYSIS / "gate.json")
    assert gate["status"] == "failed" and gate["primary"] == "P10"
    assert gate["further_experiments_authorized"] is False
    assert read(PRIMARY / "status.json")["status"] == "completed"
    contract = read(ROOT / "configs/v3/gate3c_a3_execution.json")
    bindings = contract["bound_sha256"]
    assert all(sha(ROOT / p) == digest for p, digest in bindings.items())
    old = read(BASE / "20261207T232604Z_predata_engineering/historical_result_blobs.json")
    tree = subprocess.check_output(["git", "ls-tree", "-r", "HEAD", "results"], cwd=ROOT, text=True)
    current = {line.split("\t", 1)[1]: line.split()[2] for line in tree.splitlines()}
    assert all(current.get(p) == digest for p, digest in old.items())
    out = BASE / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_final_evidence")
    out.mkdir(exist_ok=False)
    rows = read(PRIMARY / "rows.json")
    table = {(r["date"], r["arm"]): r for r in rows}
    feedback = read(ANALYSIS / "feedback_accounting.json")
    costs = {(r["date"], r["arm"]): r for r in feedback["current_and_history_by_date"]}
    audit = read(ANALYSIS / "independent_audit.json")
    numeric = read(ANALYSIS / "numerical_latency.json")
    diagnostics = []
    for file in sorted(PRIMARY.glob("*_diagnostics.json")):
        date = file.name.split("_")[0]
        d = read(file)
        for arm, history in d["histories"].items():
            c = costs[date, arm]
            diagnostics.append(
                dict(
                    date=date,
                    arm=arm,
                    historical_records=len(history),
                    historical_target_scalars=c["historical_used_cost"]["target_scalars"],
                    historical_age_days=json.dumps(c["historical_used_age_days"], sort_keys=True),
                    last_current_feedback_bin=c["last_current_feedback_bin"],
                    current_feedback_to_common_future_bins=c["current_feedback_to_common_future_bins"],
                    history_trace=d["history_trace"][arm],
                    current_trace=d["current_trace"][arm],
                    history_to_current_trace_ratio=(
                        d["history_trace"][arm] / d["current_trace"][arm] if d["current_trace"][arm] else None
                    ),
                    coefficient_displacement=d["coefficient_displacement"][arm],
                    initial_condition=d["initialization"][arm]["condition"],
                    final_condition=(
                        d["learner_events"][arm][-1]["condition"]
                        if d["learner_events"][arm]
                        else d["initialization"][arm]["condition"]
                    ),
                    initial_relative_residual=d["initialization"][arm]["relative_residual"],
                    final_relative_residual=(
                        d["learner_events"][arm][-1]["relative_residual"]
                        if d["learner_events"][arm]
                        else d["initialization"][arm]["relative_residual"]
                    ),
                    streaming_maximum_difference=d["streaming_maximum_difference"],
                )
            )
    csv_rows(out / "all_date_diagnostics.csv", diagnostics)
    curve = []
    for arm, level in gate["absolute"].items():
        curve.append(
            dict(
                arm=arm,
                mean_R2=level["mean_R2"],
                median_R2=level["median_R2"],
                fraction_positive=level["fraction_positive"],
                mean_angle=level["mean_angle"],
                whole_mean_R2=level["whole_mean_R2"],
                absolute_passed=level["passed"],
                **{
                    method + "_" + metric + "_" + side: level[method][metric][i]
                    for method in ["iid", "block5"]
                    for metric in ["R2_CI", "angle_CI", "whole_R2_CI"]
                    for i, side in enumerate(["lower", "upper"])
                },
            )
        )
    csv_rows(out / "complete_curve_intervals.csv", curve)
    csv_rows(
        out / "trajectory_costs.csv",
        [dict(arm=arm, **v) for arm, v in feedback["self_funded_trajectory_totals"].items()],
    )
    adverse = [
        table[date, arm]
        for date in contract["adverse_dates"]
        for arm in ["R10", "R20", "P10", "M10", "J10", "Z00", "U00_reference"]
    ]
    csv_rows(out / "retained_adverse_dates.csv", adverse)
    csv_rows(out / "all_harmful_transfer_dates.csv", gate["harmful_transfer"]["adverse_dates"])
    scope = dict(
        inference="Recorded P10 causal preprocessing plus folded prediction, excluding I/O, update and memory initialization.",
        solve_update_ms="Begins after shared Gram/cross construction and Evidence creation. Includes data-term addition, condition check and solve; fold is separate.",
        initialization_ms="Begins after historical G/h accumulation. Measures initial solve, not full memory construction.",
        selection_ms="Metadata view/filter/sort or fixed random selection only. Excludes historical matrix accumulation.",
        unavailable="Complete reveal-to-update latency including shared Gram formation and complete historical-matrix accumulation latency were not separately retained.",
        accounting="Total measured replay CPU includes the excluded construction work. Do not advertise component percentiles as end-to-end latency. No rerun was performed.",
        whole_angles="Whole-session angles are descriptive saved per-trial summaries; independent reconstruction covers full future R2/angles and whole-session R2.",
        raw_acquisition="Threshold-RMS acquisition preprocessing timing remains unresolved, as in the accepted foundation.",
    )
    write(out / "measurement_scope.json", scope)
    stages = {name: read(path / "resources.json") for name, path in [("primary", PRIMARY), ("analysis", ANALYSIS)]}
    measured = sum(v["cpu_seconds"] for v in stages.values())
    resources = dict(
        stage_resources=stages,
        measured_scientific_CPU_seconds=measured,
        engineering_and_reserve_charge_once=3200,
        cumulative_conservative_CPU_seconds=3200 + measured,
        CPU_ceiling=7200,
        charge_scope="Proposal, implementation, all engineering/checks/CI/Git and artifact reporting are conservatively charged once, never reset. A2 remains a separate preserved ledger.",
        retained_byte_snapshot=sum(
            p.stat().st_size
            for d in [BASE, *(ROOT / "results/protocol_review").glob("*gate3c_amendment3*")]
            for p in d.rglob("*")
            if p.is_file()
        ),
        snapshot_scope="Includes all A3 preparation, pre-data failures, completed raw/analysis and final reporting written so far. Later engineering, lightweight delivery and Git transport files are recorded separately. No full array duplication.",
        retained_ceiling=700000000,
        total_incremental_file_ceiling=1000000000,
        replay_peak_RSS_Darwin_bytes=stages["primary"]["max_rss_native_units"],
        RAM_is_separate_from_file_budget=True,
        attempts=1,
        analysis_invocations=1,
        new_source_fits=0,
        protected_recording_reads=0,
        new_dependencies=0,
        downloads=0,
    )
    assert resources["cumulative_conservative_CPU_seconds"] < resources["CPU_ceiling"]
    assert resources["retained_byte_snapshot"] < resources["retained_ceiling"]
    write(out / "resource_ledger.json", resources)
    preservation = dict(
        status="passed",
        bound_files_unchanged=len(bindings),
        historical_result_blobs_preserved=len(old),
        implementation_freeze="e7b8a3d23d24447390aa08547d9e25492f18de7e",
        raw_commit="5e8c6c7f600ce77cf497719f272f32ec0ee1972d",
        analysis_commit="f1e9381",
        proposal=contract["proposal_commit"],
        accepted_F20=contract["accepted_F20_checkpoint"],
        all_reset_dates=len(read(PRIMARY / "reproduction.json")),
        maximum_reset_difference=max(d["maximum_difference"] for d in read(PRIMARY / "reproduction.json")),
        no_further_experiment_or_policy_selection=True,
    )
    write(out / "preservation.json", preservation)
    p10 = gate["absolute"]["P10"]
    last = [d for d in diagnostics if d["arm"] == "P10"][-1]
    text = (ANALYSIS / "REPORT.md").read_text()
    text += "\n## Completed execution and immutable evidence\n\n"
    text += (
        "The owner-approved proposal at `6ace784` was implemented and committed before data access at `e7b8a3d`; exact-revision CI [47948607256](https://github.com/jarvis0869/NEUROSHIFT/actions/runs/47948607256) passed before invocation. "
        "One attempt completed all 55 original DEV dates; 53 produced 1,484 arm/date rows and two registered dates were empty. "
        "All six reset budgets reproduced accepted A2 on all 53 scored dates with maximum difference zero before the next raw read. "
        "Raw outputs were committed at `5e8c6c7` before the single analysis; the analysis was preserved at `f1e9381`. "
        f"The independent reader passed {audit['total_checks']:,} checks. All {len(bindings)} frozen file bindings and {len(old):,} historical result blobs are unchanged. "
        "The three original adverse F20 dates remain with full weight; no numerical/date exclusion was introduced. Source and protected recording reads and source fits were zero.\n"
    )
    text += "\n## Absolute primary criteria in detail\n\n| Criterion | P10 observation | Required | Pass |\n|---|---:|---:|---|\n"
    for label, value, limit, passed in [
        ("Mean future R²", p10["mean_R2"], "≥0.20", p10["mean_R2"] >= 0.2),
        ("Median future R²", p10["median_R2"], "≥0.20", p10["median_R2"] >= 0.2),
        ("Positive-date fraction", p10["fraction_positive"], "≥0.80", p10["fraction_positive"] >= 0.8),
        ("Mean angle", p10["mean_angle"], "≤60°", p10["mean_angle"] <= 60),
    ]:
        text += f"| {label} | {value:.6f} | {limit} | {passed} |\n"
    for method in ["iid", "block5"]:
        for metric, index, limit, passed in [
            ("R2_CI", 0, "≥0.10", p10[method]["R2_CI"][0] >= 0.1),
            ("angle_CI", 1, "≤75°", p10[method]["angle_CI"][1] <= 75),
            ("whole_R2_CI", 0, ">0", p10[method]["whole_R2_CI"][0] > 0),
        ]:
            text += f"| {method} {metric} {'lower' if index == 0 else 'upper'} | {p10[method][metric][index]:.6f} | {limit} | {passed} |\n"
    text += (
        "\nNoninferiority requires both future and whole R² paired lower bounds strictly above −0.02 and angular upper bounds strictly below +3° under both methods. "
        "All three comparisons fail these requirements. Added value requires mean ≥+0.02 and both lower bounds >0; P10's mean is negative. "
        "The block-five P10−R10 interval crosses zero, so the mean loss is not sign-robust under both uncertainty methods. "
        "This qualification does not rescue the failed noninferiority, absolute or harmful-transfer criteria.\n"
    )
    text += "\n## Date-level harm and retained adverse cases\n\n| Date | P10−R10 future R² |\n|---|---:|\n"
    for row in gate["harmful_transfer"]["adverse_dates"]:
        text += f"| {row['date']} | {row['delta']:.6f} |\n"
    text += (
        "\nThere are 24/44 losses exceeding 0.02 R², against a maximum permitted rate of 10%. Both bootstrap upper rates exceed 0.20. "
        "The worst loss is −0.522436 on 2017-05-24, exceeding the allowed 0.10 loss. This is transfer harm on task-decoding metrics, not a clinical harm measurement.\n\n"
    )
    text += "| Original adverse F20 date | R10 R² | F20 R² | P10 R² | P10 angle |\n|---|---:|---:|---:|---:|\n"
    for date in contract["adverse_dates"]:
        text += (
            f"| {date} | {table[date, 'R10']['future_r2']:.6f} | {table[date, 'R20']['future_r2']:.6f} | "
            f"{table[date, 'P10']['future_r2']:.6f} | {table[date, 'P10']['future_angle']:.3f} |\n"
        )
    text += (
        "\nThe complete session CSV preserves all dates, arms, target moments, paid payloads and trial-harm shares. "
        "The additive final evidence CSV includes donor counts/ages, previous/current feedback gaps, precision traces, coefficient displacement and initial/final conditioning for every scored date and memory arm. "
        "No physiological cause is identified and no diagnostic-based predictor or selection rule is fitted.\n"
    )
    text += "\n## Why this result does not justify unweighted pooling\n\n"
    text += (
        f"On the last date, P10 used {last['historical_records']} earlier paid records and ten current records. Historical precision trace was {last['history_trace']:.3f}, "
        f"current trace {last['current_trace']:.3f}, a ratio of {last['history_to_current_trace_ratio']:.3f}. "
        "Trace is a scale-dependent diagnostic, not an effective sample count. Under the frozen unit trial-mean objective, "
        "accumulated historical evidence can dominate current feedback despite a single source prior. "
        "The results are consistent with conflicting evidence under distribution shift; they do not prove its physiological cause. "
        "Exact reset reproduction, independent normal-equation reconstruction and healthy numerical diagnostics argue against treating the primary failure as a hidden prior-duplication or solver failure.\n\n"
        "Most-recent and random curves are the prespecified diagnostics, not replacement primaries. M20's absolute floor and near-F20 mean use twenty current queries and establish no feedback reduction; "
        "M10 does not reach the absolute mean threshold. The single random draw provides limited stochastic evidence. Pooled P20 does not reach the floor. "
        "No alternative policy is selected. This experiment rejects the registered pooled-ten-query claim, not every possible future historical-learning method.\n"
    )
    text += "\n## Feedback and source supervision\n\n| Cost | P10 | F20 | P10/F20 |\n|---|---:|---:|---:|\n"
    for panel in ["common_future_44", "all_55_acquisition_trajectory"]:
        value = gate["feedback_reduction"][panel]
        for key in ["queries", "target_scalars"]:
            text += (
                f"| {panel}: {key} | {value['totals']['P10'][key]} | {value['totals']['R20'][key]} | "
                f"{value[key + '_ratio']:.6f} |\n"
            )
    totals = feedback["self_funded_trajectory_totals"]
    for key in [
        "derived_label_vectors",
        "target_change_indices",
        "compressed_target_payload_bytes",
        "materialized_label_array_bytes",
        "observed_cursor_bytes",
        "duration_seconds",
        "total_source_plus_trajectory_scalars",
    ]:
        text += f"| All-date {key} | {totals['P10'][key]} | {totals['R20'][key]} | {totals['P10'][key] / totals['R20'][key]:.6f} |\n"
    reduction = 100 * (1 - gate["feedback_reduction"]["source_plus_trajectory_scalar_ratio"])
    text += (
        f"\nThe fixed source union is 3,294 target-coordinate scalars and 165,736 derived direction vectors, charged once. Total source-plus-DEV scalars are 4,958 versus 6,376, a {reduction:.3f}% saving, not 50%. "
        "The experiment-wide maximum-prefix union contains 1,012 existing acquisition identities; the self-funded P10 trajectory owns 529, not all 1,012. "
        "P10 never receives queries 11–20 from earlier dates or the current date. Reused statistics contain no source prior; every solve has one 10I/10C_s term. "
        "Identical copies are idempotent, conflicting identities stop execution. Historical cumulative columns are available sets, never summed as new acquisitions each date.\n\n"
        "All DEV identities were already exposed in prior A1/A2: A1's 529 overlap accepted A2, the failed A2 attempt includes 20 repeated deliveries, and accepted A2 acquired 1,012 unique identities in its simulation. "
        "Those original ledgers and failed outputs remain unchanged. A3 is repeated computation of familiar data, not new human feedback. Derived labels are not independent feedback bits. "
        "Compressed targets plus change indices, observed cursor samples, valid direction arrays, duration and actual payload hashes are disclosed per event. "
        "Recent/random pay the full historical acquisition bank even when using a subset. Z00 borrows already funded P10 history and is not an indefinitely zero-feedback policy. "
        "Quantity, recency and historical evidence change together; no pure label-count causal effect is claimed. Privileged H12/H13 payload totals remain unknown and never enter this memory.\n"
    )
    text += "\n## Computation, numerical diagnostics and measurement limits\n\n"
    text += (
        f"The measured primary used {stages['primary']['cpu_seconds']:.6f} CPU seconds and {stages['primary']['wall_seconds']:.6f} wall seconds; "
        f"analysis used {stages['analysis']['cpu_seconds']:.6f} CPU seconds. With the unchanged 3,200-second engineering/reserve charge, cumulative charge is {resources['cumulative_conservative_CPU_seconds']:.6f}/7,200 CPU seconds. "
        f"The retained snapshot before final engineering/transport is {resources['retained_byte_snapshot']:,} bytes, below 700 MB retained and 1 GB total incremental-file ceilings. "
        f"Peak replay RSS was {resources['replay_peak_RSS_Darwin_bytes']:,} Darwin bytes; the file budget is not a RAM ceiling.\n\n"
        f"Actual causal P10 inference on {numeric['P10_DEV_timed_bins']:,} timed bins had p50/p95/p99 {numeric['P10_DEV_p50_ms']:.6f}/{numeric['P10_DEV_p95_ms']:.6f}/{numeric['P10_DEV_p99_ms']:.6f} ms/bin. "
        f"Inherited source p95 was {numeric['inherited_source_p95_ms']:.6f} ms/bin. Maximum measured condition was {numeric['maximum_condition']:.6f}, below 1e8 warning and 1e12 stop; zero jitter was used.\n\n"
    )
    text += "| Recorded component across registered memory paths | Count | p50 ms | p95 ms | p99 ms |\n|---|---:|---:|---:|---:|\n"
    for key, value in numeric["timing"].items():
        text += (
            f"| {key} | {value['count']} | {value['p50_ms']:.6f} | {value['p95_ms']:.6f} | {value['p99_ms']:.6f} |\n"
        )
    text += (
        "\n**Instrumentation limitation:** `solve_update_ms` starts after shared Gram/cross construction and Evidence creation; folding has a separate timer. "
        "`initialization_ms` starts after summing the historical G/h matrices and measures the initial solve. `selection_ms` covers metadata selection only. "
        "Complete reveal-to-update latency including shared Gram formation and complete memory-construction latency were not separately retained. "
        "The total replay CPU includes this work. These component percentiles must not be described as complete update or memory-build latency. "
        "No extra timing run or raw-data access was performed to fill this measurement gap. This limits latency reporting, not the failed accuracy/transfer verdict or the measured inference criterion. "
        "Raw threshold-RMS acquisition timing remains unresolved, and these are software measurements, not hardware certification.\n"
    )
    text += "\n## Reproducibility and review boundary\n\n"
    rel = out.relative_to(ROOT).as_posix()
    text += (
        f"Primary artifacts: [`{PRIMARY.name}`](../{PRIMARY.relative_to(ROOT)}). Frozen analysis: [`{ANALYSIS.name}`](../{ANALYSIS.relative_to(ROOT)}). "
        f"Additive artifact-only evidence: [`{out.name}`](../{rel}). "
        "The complete curve and both pointwise interval methods are in `complete_curve_intervals.csv`; source/current/history costs are in `feedback_accounting.json` and `trajectory_costs.csv`; "
        "`measurement_scope.json`, `resource_ledger.json`, `preservation.json` and SHA manifests disclose limits and provenance.\n\n"
        "[Mathematical walkthrough](V3_GATE3C_A3_MATHEMATICS.md) and [implementation correspondence](V3_GATE3C_A3_IMPLEMENTATION.md) explain source-frozen features, normalized trial increments, "
        "one prior, unique identities, chronological self-funded views, independent direct solves and folded causal inference. "
        "Run the engineering tests with `python -m pytest -q -W error::RuntimeWarning`, plus Ruff lint/format, mypy and pip check. "
        "The stored-result tests rebuild both bootstrap methods from committed date summaries and check the locked negative verdict without recording access. "
        "Do not invoke the primary or scientific analysis entry points again: their authorized invocations are spent.\n\n"
        "**Recommendation:** retain accepted reset F20. Unweighted pooled evidence does not justify reducing current feedback to ten queries. "
        "No most-recent/random/other-budget alternative is selected. Any weighting, forgetting, selective retrieval, detector, verifier, new recording access or further study requires a separately approved amendment. "
        "The original continual-learning ambition remains; this result narrows the evidence for how to pursue it. Stop for owner review.\n"
    )
    (out / "REPORT.md").write_text(text)
    (ROOT / "docs/V3_GATE3C_A3_REPORT.md").write_text(text)
    included = [
        p
        for d in [PRIMARY, ANALYSIS, BASE / "20261207T232604Z_predata_engineering", out]
        for p in d.rglob("*")
        if p.is_file()
    ]
    included += [BASE / "ATTEMPT.json", ROOT / "docs/V3_GATE3C_A3_REPORT.md"]
    write(out / "artifact_sha256.json", {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(included)})
    print(out)


if __name__ == "__main__":
    main()
