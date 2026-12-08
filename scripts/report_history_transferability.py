"""Synthesize artifact-only diagnostics and historical context, without fits or predictions."""

# ruff: noqa: E501

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results/v3/transferability/20261208T014055Z_artifact_analysis"


def read(path: str):
    return json.loads((ROOT / path).read_text())


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    summary = json.loads((ANALYSIS / "summary.json").read_text())
    assert summary["new_model_fits"] == summary["policy_replays"] == summary["recording_reads"] == 0
    out = ROOT / "results/v3/transferability" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_synthesis")
    out.mkdir(exist_ok=False)
    context_paths = [
        "results/v2/gate2b/20261206T214824Z_A/rows.json",
        "results/v2/gate2b/20261206T214824Z_A/gate.json",
        "results/v2/gate2c/20261206T230400Z_dev2B/A2_rows.json",
        "results/v3/gate3c_analysis/20261207T020547Z_artifact_analysis/summary.json",
        "docs/V2_GATE1_IDENTIFIABILITY.md",
        "docs/V2_GATE2_REPORT.md",
        "docs/V2_GATE2B_REPORT.md",
        "docs/V2_GATE2C_DEV_REPORT.md",
        "docs/V2_GATE2C_A2_REPORT.md",
        "docs/V2_GATE2C_A2_RESULTS.md",
        "docs/V3_GATE3C_REPORT.md",
        "docs/V3_GATE3C_A3_REPORT.md",
        "docs/V3_HISTORY_TRANSFERABILITY_MATHEMATICS.md",
    ]
    b = read(context_paths[0])
    c = read(context_paths[2])["criteria"]
    v3 = read(context_paths[3])
    context = dict(
        source_sha256={p: sha(ROOT / p) for p in context_paths},
        scope="Previously recorded context, separate from the numerical reader's 215-file allowlist. No recording reads or new fits.",
        V2B={
            s: dict(
                movement_AUROC=b[s]["controls"]["movement"]["auroc"],
                A0_AUROC=b[s]["tiers"]["A0"]["auroc"],
                lag1_1second=b[s]["target_utility_structure"]["50_future"]["rho75_lag1_corr"],
                U_R2=b[s]["fixed_and_reference_r2"]["U"],
                previous_window_oracle_R2=b[s]["fixed_and_reference_r2"]["oracle_previous_window"],
            )
            for s in ["S2", "S3"]
        },
        V2C_A2={k: c[k] for k in ["D1", "D2", "D3", "D5", "D6", "D7", "decay_ablation"]},
        original_V3=dict(
            criteria=v3["criteria"],
            memory_comparisons=v3["test4"],
            verification=v3["test5"],
            interval_coverage_min=min(v3["interval_coverage"].values()),
            interval_coverage_max=max(v3["interval_coverage"].values()),
        ),
    )
    (out / "historical_context.json").write_text(json.dumps(context, indent=2, allow_nan=False) + "\n")
    with (ANALYSIS / "dates.csv").open() as f:
        rows = list(csv.DictReader(f))
    ranges = summary["all_scored_descriptor_ranges"]
    last = summary["last_scored_date"]
    resources = json.loads((ANALYSIS / "resources.json").read_text())
    text = """# Historical evidence transferability: artifact-only investigation

**Decision for review:** keep accepted F20. The evidence justifies preparing one focused feasibility protocol for a bounded, reversible generic historical prior with prospective paid compatibility measurement. It does not justify implementing that method now, choosing recent/random retrieval, adding a similarity model or assuming forgetting will solve transfer. The prerequisite is evidence about future usefulness of fixed candidate maps, not merely retrospective fit or neural similarity.

The owner accepted Gate 3C Amendment 3 at `63ab321` as a completed negative primary. That status remains unchanged. This investigation introduces no experiment, fitted predictor, parameter search, new candidate coefficient, new prediction or policy replay. All recordings, protected splits, hardware and external submissions remain closed. The full autonomous loop remains a research objective, not a demonstrated capability.

## Evidence boundary

The calculation at `4eec242` reads only 215 accepted, SHA-checked result files and the explicitly registered array keys. No `future_y`, cursor/target payload array, raw recording or loader is opened. The source contributes its already-fitted coefficients and variance, not a new source fit. The supplementary historical-context JSON separately hashes the older reports and recorded summaries used below. The analysis scope and descriptor list were committed before calculation.

All original 55 DEV date statuses are retained: 53 scored, two registered empty. The identical 44-date future panel, cold start and all three adverse F20 dates remain. Associations use these familiar one-participant DEV summaries; history-age/moment associations have 43 pairs because cold start has no historical distribution. That missing descriptor does not remove its outcome. This is simulated task-target feedback and repeated computation of exposed data, not independent or human-intention validation.

## 1. Historical curvature suppresses the response to current evidence

The unchanged objective adds each earlier paid trial's mean-loss Gram while keeping the current cap at ten. It never normalizes by historical date count. Source precision 10I appears once. Old and current source-frozen coordinates agree, but the target relationship is not thereby guaranteed to agree.

For current reset A_R=10I+G_Q and pooled A_P=A_R+G_H, the existing coefficients obey

    (A_R+G_H)(C_P−C_R) = h_H−G_H C_R.

The historical disagreement pushes the map, while the accumulated curvature resists movement. A scalar trace alone cannot establish relevance. The generalized eigenvalues τ of (G_H,A_R) yield fixed-design cross-term response factors 1/(1+τ). These are mathematical sensitivities, not probabilities or effective label counts. A real query also changes its Gram, so these numbers are not the percentage of an actual useful update retained.

"""
    text += (
        f"Across {ranges['history_to_current_trace_ratio']['n']} scored dates, the median historical/current trace ratio was **{ranges['history_to_current_trace_ratio']['median']:.3f}** and maximum {ranges['history_to_current_trace_ratio']['maximum']:.3f}. "
        f"The median date's mean relative cross-term response was **{100 * ranges['mean_reset_relative_cross_response']['median']:.3f}%** of reset's in these generalized coordinates. "
        f"On the last date, {last['historical_records']} historical records competed with ten current queries: traces {last['history_trace']:.3f} versus {last['current_trace']:.3f}, ratio {last['history_to_current_trace_ratio']:.3f}. "
        f"The mean response was {100 * last['mean_reset_relative_cross_response']:.3f}%; the most suppressed direction's response was {100 * last['minimum_reset_relative_cross_response']:.5f}%.\n\n"
        f"The maximum normal-equation residual, scaled by max(1, RHS norm), was {summary['maximum_relative_equation_residual']:.3g}, using archived coefficients only. "
        "The original A3 independent audit and exact reset reproduction already exclude prior duplication and a silent solver failure as explanations for its primary result. Here the problem is a working objective that gives large mass to possibly incompatible evidence. A3 inverse precision is not a calibrated probability of correct intent.\n"
    )
    text += """
## 2. Age, shift and disagreement describe risk but do not identify donors

Every coefficient comparison uses an already stored map. Distribution comparisons use trial-mean moments of the first ten paid queries. Those moments depend on label-validity masks and cursor-derived targets; they are **not label-free context before calibration**. Coefficient disagreement with reset also requires paid current feedback. Moment differences can reflect movement composition, sampling or neural change; they do not isolate physiological drift or establish a change in P(Y|X).

The table reports the complete predeclared descriptor list, without choosing a predictor, threshold, age cutoff, weight or statistical significance gate. Spearman values are descriptive conditional associations, not out-of-sample predictive performance.

| Descriptor | Future R²-gain rho | Future MSE-gain rho | Pairs |
|---|---:|---:|---:|
"""
    corr = {(r["descriptor"], r["outcome"]): r for r in summary["descriptors"]}
    for field in json.loads((ROOT / "configs/v3/transferability_artifact_analysis.json").read_text())[
        "descriptive_association_fields"
    ]:
        x, y = corr[field, "future_R2_gain"], corr[field, "future_MSE_gain"]
        text += f"| {field} | {x['spearman']:.4f} | {y['spearman']:.4f} | {x['n']} |\n"
    text += """

Older mean donor age is associated with lower transfer gain, but ordinal and historical-count ranks coincide on the future panel. Age, time, bank mass and changing conditions are confounded. No causal age effect or useful forgetting timescale is identified. The paid-prefix marginal moment distances have small, positive associations with gain, rather than a clear larger-shift/larger-harm ordering. These measurements do not justify a similarity gate.

Raw coefficient distance is weakly associated with transfer. Prediction disagreement in the current paid design is more informative descriptively, especially for pooled versus reset maps, but has no sign telling which candidate is correct. It can reflect the same current fitting conflict it is being used to describe. No independent detector is established.

There are 1,378 strictly chronological donor/current pairs, sharing only 53 dates. Age associations are:

| Pairwise descriptor | Rho with donor age |
|---|---:|
"""
    for row in summary["donor_age_associations"]:
        text += f"| {row['outcome']} | {row['spearman']:.4f} |\n"
    text += """

These are not 1,378 independent transfer experiments. Individual donor utility was never measured, so an old donor with high coefficient disagreement cannot be labelled harmful from this table. No donor ablation or removal was performed.

## 3. Causal paid feedback contains a lead, not a reliable verifier

For each actually queried trial, the existing SSE summaries record the reset and pooled predictions **before that reveal**. The score is mean over the first ten paid trials of (SSE_reset−SSE_pool)/(2 valid bins). It uses no query 11–20 and no final map fitted to its own labels. Its correlation with later R² gain is shown above; the equal-axis MSE association uses the same loss units as the paid score. Primary R² uses its registered per-axis target-variance normalization, so the two objectives are not identical.

| Recorded mean paid prequential MSE gain | Later MSE gain positive | Later MSE gain nonpositive |
|---|---:|---:|
"""
    counts = summary["paid_prefix_positive_vs_future_positive_MSE"]
    text += f"| Positive | {counts['(True, True)']} | {counts['(True, False)']} |\n"
    text += f"| Nonpositive | {counts['(False, True)']} | {counts['(False, False)']} |\n"
    text += """

Zero includes the no-history cold-start tie. Nine dates with positive paid evidence had nonpositive later MSE benefit, and six with nonpositive paid evidence later benefited. This is a descriptive sign table, **not** a tested acceptance policy, false-safe rate or an estimate that the original harm criterion passes. No policy was replayed from the signs.

The candidates change after every query. This is evidence about a learning trajectory, not verification of either final map. The task distribution also changes between queried trials and trials 101 onward. The paid-prefix association makes an absolute claim that these data contain no transfer information untenable. It does not establish actionability, calibration, reliable future ranking or sufficient checking feedback. Fitting a classifier to these 44 outcomes now would be an unapproved, assessment-informed experiment.

## 4. Counterexamples and adverse dates remain visible

These dates were fixed in the analysis context: cold start, the registered worst-transfer date, the three previously adverse F20 dates, and the final chronology date. They are illustrations, not a favorable subset or a new scoring panel.

| Date | Earlier records | Mean age days | Trace ratio | Paid MSE gain | Future P10−R10 R² |
|---|---:|---:|---:|---:|---:|
"""
    chosen = {"2016-10-12", "2017-05-24", "2018-01-08", "2018-01-17", "2018-06-11", "2018-12-19"}
    for row in rows:
        if row["date"] in chosen:
            age = f"{float(row['mean_donor_age_days']):.1f}" if row["mean_donor_age_days"] else "undefined"
            text += (
                f"| {row['date']} | {row['historical_records']} | {age} | {float(row['history_to_current_trace_ratio']):.3f} | "
                f"{float(row['paid_prequential_MSE_gain']):.5f} | {float(row['future_R2_gain']):.6f} |\n"
            )
    text += """

The last date combines old, large history with a positive transfer gain despite a negative paid prequential score. Old evidence is not invariably harmful. The three adverse F20 dates also have positive P10−R10 differences, but that does not erase the failed aggregate absolute/noninferiority/harm criteria or select P10 for those dates. Its 24/44 registered harmful-transfer dates, worst loss and all original uncertainty estimates stand. No date-specific repair or exclusion follows.

## 5. Earlier failures constrain the interpretation

### V1 audit and V2 identifiability

V1 retrieval used an unavailable future prefix, recalled bias values were overwritten, and hysteresis timing differed from its prose. Those are implementation/provenance failures, not proofs that history cannot help. A3 instead has chronological metadata views, actual coefficient loads, deduplication and independent reconstruction. Its failure cannot be dismissed by relabelling those old bugs as its mechanism.

The V2 F0 neural likelihood/gauge counterexamples show that predicting channels well does not generally rank different semantic readouts. Stable anchors or trusted target/dynamics relationships can add identifying constraints, but their invariance is an assumption to test. A covariance inverse or smaller neural reconstruction loss alone is not intention verification.

### V2 Gate 2B: future utility and persistence

The earlier H1 Experiment A failed; B/C were correctly not run. From its recorded artifacts:

| Session | Movement AUROC | Neural A0 AUROC | Utility lag-1 at 1 s | U R² | One-window-delayed oracle R² |
|---|---:|---:|---:|---:|---:|
"""
    for session, value in context["V2B"].items():
        text += f"| {session} | {value['movement_AUROC']:.4f} | {value['A0_AUROC']:.4f} | {value['lag1_1second']:.4f} | {value['U_R2']:.4f} | {value['previous_window_oracle_R2']:.4f} |\n"
    text += """

Even perfect delayed knowledge could fail at that action horizon. This cautions against treating today's paid score as a certificate for later tasks. It does not prove the same information limit on PRI-T's different task/horizon, and finite model failures do not establish absence of every possible signal.

### V2 Gate 2C: reversibility is necessary but not sufficient

"""
    permanent = c["decay_ablation"]["Selective-G2C"]
    safety = c["D2"]["values"]
    text += (
        f"The recorded permanent-suspension ablation had correction coverage {permanent['cov']:.4f} and ΔR² {permanent['dr2']:+.6f}; it mainly stopped correcting. "
        f"The revised reversible method's D2 criteria report coverage {safety['cov_sel']:.4f}, but harmful share {safety['harm_sel']:.4f} versus NoMem {safety['harm_nomem']:.4f}. "
        f"Reinstatement improved the synthetic contradiction case to ΔR² {c['D3']['values']['s4_delta_r2']['Selective-A2']:.6f}, close to NoMem {c['D3']['values']['s4_delta_r2']['NoMem']:.6f}. "
        "Reversibility removed a lock-in failure; it did not create reliable verification.\n\n"
        f"Specificity D6 failed: random-mapped memory ΔR² {c['D6']['values']['dr2_random']:.6f} was not below selective {c['D1']['values']['sel']:.6f}. "
        f"D5 calibration and D7 feedback reduction also failed. Recorded selective 90% coverage ranged {min(c['D5']['values']['Selective-A2']):.3f}–{max(c['D5']['values']['Selective-A2']):.3f}. "
        "The prior-recipe repair did not cure the source/target mismatch; another claim that a prior-only engineering fix will solve transfer is unsupported. The 24 orders reuse four familiar H1 dates and are not independent replications.\n\n"
        "Historical narrative tables and exact criterion JSON use some different aggregations: for example the NoMem coverage in the narrative position-average table differs slightly from D2's criterion value. Values above explicitly use `decay_ablation` for the permanent-suspension result and D2 for revised safety. Neither aggregation changes the documented failures.\n"
    )
    text += """
### Original V3 Gate 3C: generic pooling and verification limits

The older affine learner benefited from generic pooling relative to its weak reset, while selective retrieval failed the required random/pooled controls. This cannot be promoted into a positive full-neural result: model dimension, historical supervision regimes and protocols differ across studies. A3's own self-funded comparison is the relevant negative result for its hypothesis.

"""
    text += (
        f"Original V3 verification had minimum coverage {v3['test5']['coverage_min']:.6f}, failing 0.8. "
        f"Its joint interval coverage ranged {context['original_V3']['interval_coverage_min']:.6f}–{context['original_V3']['interval_coverage_max']:.6f}, outside the required per-date band. "
        "Lower harm by withholding useful corrections is not successful verification. These failures are preserved; they do not justify a new confidence gate based on accumulated inverse precision.\n"
    )
    text += """
## 6. Minimal mathematical direction, not an evaluated algorithm

The [full derivation](V3_HISTORY_TRANSFERABILITY_MATHEMATICS.md) separates the information problem from the curvature mechanism. A possible generic history-only center C_H can shift **one** source prior by a bounded displacement D̃_H, while its precision remains 10I:

    J_s(C) = 10 ||C−(C_s+s D̃_H)||² + current paid trial losses,
    ||D̃_H||_F ≤ r,  s ∈ {0,1}.
    C_B(s)−C_R = 10s(10I+G_Q)^−1 D̃_H.
    ||C_B(s)−C_R||_F ≤ sr.

No historical likelihood is permanently added to current precision. Current feedback can retain reset's sensitivity, and disabling the separate prior returns the exact reset method at the actual paid budget. At ten queries that fallback is R10, not F20, so reversibility cannot be advertised as preserving F20 accuracy for free. Every earlier acquisition remains paid and deduplicated even if unused.

The accepted full-neural coordinates, source model, variance, λ, folded readout and architecture remain. This is a proposed change of prior center, not a repair or reinterpretation of A3. Neither radius nor switch rule is chosen and no candidate coefficient is evaluated. It controls mechanical influence; it does not establish which historical mean is useful, calibrated semantic uncertainty or future no-harm guarantees.

The derivation also identifies a limited neural-only exception: trusted unit-target geometry can sometimes establish squared-loss dominance of one badly scaled output. General comparable maps retain an unknown residual-alignment term. No dominance gate or new decoder output normalization is tested here.

## 7. Recommended decision for approval

**Approve preparation of one focused feasibility protocol, not another execution yet.** Its question should be whether a single bounded generic prior can contribute useful historical learning when compatibility is assessed prospectively with genuinely paid, pre-update target evidence. Keep F20 as the accepted/default reference; do not promote M10/M20/random or tune on these descriptor correlations. A statistical checker must compare fixed maps before each checking reveal, and its predictions about later benefit must exceed constant, time/movement and simple paid-history controls. Merely reporting current fitted loss or a retrospective association is insufficient.

The next proposal must disclose training versus checking labels, total source/history/current costs and loss of fitting opportunities at matched budgets. It must preserve absolute accuracy, noninferiority, harmful-transfer and feedback-cost requirements before claiming reduced feedback. No benefit can be manufactured by all-history rejection, dropping adverse dates or losing useful decoding coverage. A failed compatibility test should stop selection complexity, not trigger a search over kernels, forgetting rates or neural keys.

The present evidence supports this narrow preparatory step because the curvature defect is explicit and paid prequential association is nonzero. It does **not** establish that bounded priors improve accuracy or that sufficient verification is possible at a ten-query budget. If the necessary prospective information is absent at an acceptable total feedback cost, keep F20 and revisit an approved task/outcome/error-response data regime rather than adding architecture. Existing Wallace/Benyamini and human BrainGate leads remain research leads, not downloaded or newly validated data in this investigation.

PRI-T is demonstrably useful for offline budgeted task decoding under the accepted F20 DEV criteria. These artifacts cannot establish counterfactual outcomes of NeuroShift's new closed-loop corrections, nor do they prove the original recordings contain no useful unexamined error responses. Unrestricted neural-only semantic transfer is unidentifiable; this is a mathematical limitation under broad assumptions. Reliability in a narrower anchored regime remains an experimental question. Do not confuse that conditional theorem with a dataset-wide impossibility claim.

**No new experimental protocol is frozen, implemented or executed by this report. Return for owner approval.**

## Reproducibility and limits

"""
    rel = ANALYSIS.relative_to(ROOT).as_posix()
    text += (
        f"The artifact calculation used {resources['cpu_seconds']:.6f} CPU seconds and wrote {resources['output_bytes_snapshot']:,} bytes before its small resource JSON. "
        "This owner-authorized investigation and engineering have a separate ledger; the accepted A3 charge and files are never reset or rewritten. "
        f"[Summary](../{rel}/summary.json), [all dates](../{rel}/dates.csv), [all donor pairs](../{rel}/donor_pairs.csv), "
        f"[paid prequential losses](../{rel}/paid_prequential_losses.csv), [exact reads and array keys](../{rel}/input_reads.json), "
        f"[figure](../{rel}/descriptive_diagnostics.png) and [resources](../{rel}/resources.json). "
        f"Supplementary source hashes and historical values are [here](../{out.relative_to(ROOT)}/historical_context.json).\n\n"
        "Reproduce the artifact calculation from a clean checkout with `python -m benchmarks.neurobench.v3.transferability`; it opens only the hash-bound accepted result files. "
        "It never invokes a learner or raw loader. `python scripts/report_history_transferability.py` writes additive synthesis. "
        "Engineering tests include closed-path/array/hash guards, spectral/moment algebra, paid-prefix causality and a complete fixed-coefficient arithmetic fixture. "
        "These tests and all figure calculations are engineering/descriptive work, not substitutes for real neural validation. Full final checks and exact-revision CI are supplied in the delivery evidence.\n\n"
        "The stored normal equations are checked, not refitted. No future target array or new prediction is generated. The design response is not a confidence calibration; paid scores are not fixed-map verification; associations have dependence, confounding and post-assessment limitations. "
        "Earlier source threshold-RMS timing and partial update/memory-build latency instrumentation limitations remain unchanged. No latency rerun, source fit, protected-data access or new dependency occurred.\n"
    )
    (out / "REPORT.md").write_text(text)
    (ROOT / "docs/V3_HISTORY_TRANSFERABILITY_REPORT.md").write_text(text)
    print(out)


if __name__ == "__main__":
    main()
