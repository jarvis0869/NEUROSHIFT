# Research index

This index describes the accepted record through Gate 3C. A method appearing in a protocol or source snapshot is not necessarily implemented, evaluated or successful. Historical documents retain their original wording; later independent audits qualify earlier claims without changing the run artifacts.

| Stage | Report and mathematics | Specification | Canonical results |
|---|---|---|---|
| V1 | [Final](../results/final/FINAL_REPORT.md), [technical report](TECHNICAL_REPORT.md), [independent audit](INDEPENDENT_AUDIT.md) | [Original protocol](EXPERIMENT_PROTOCOL.md), [phase 2](PHASE2_PLAN.md), [phases 3–8](PHASE3_8_PROTOCOL.md) | [Frozen evaluation](../results/final/20261204T192257Z_h1_final), [phases 3–7](../results/PHASES3_7_REPORT.md), [figures](../results/phase8) |
| V2 Gate 1 | [Report](V2_GATE1_REPORT.md), [identifiability](V2_GATE1_IDENTIFIABILITY.md) | [C/F protocol](V2_C_F_PROTOCOL.md) | [Run and failed attempt](../results/v2/gate1), [derived analyses](../results/v2/gate1_analysis), [verification](../results/v2/gate1_validation) |
| V2 Gate 2 | [Report](V2_GATE2_REPORT.md), [algorithm](V2_GATE2_ALGORITHM.md) | [Protocol](V2_GATE2_PROTOCOL.md) | [Design attempts, assessment and analysis](../results/v2/gate2) |
| V2 Gate 2B | [Report](V2_GATE2B_REPORT.md), [generated results](V2_GATE2B_RESULTS.md), [dataset review](V2_GATE2B_DATASET_REVIEW.md) | [Protocol](V2_GATE2B_PROTOCOL.md) | [Source and Experiment A, later-gate skip records](../results/v2/gate2b) |
| V2 Gate 2C | [DEV report](V2_GATE2C_DEV_REPORT.md), [generated results](V2_GATE2C_DEV_RESULTS.md) | [Protocol](V2_GATE2C_PROTOCOL.md) | [Gate 2C](../results/v2/gate2c) |
| V2 Gate 2C Amendment 2 | [Report](V2_GATE2C_A2_REPORT.md), [generated results](V2_GATE2C_A2_RESULTS.md) | [Amendment](V2_GATE2C_AMENDMENT2.md) | [Amendment 2](../results/v2/gate2c) |
| V3 Gates 3A/3B | [Data audit](V3_GATE3A_AUDIT.md), [baseline](V3_GATE3B_BASELINE.md), [migration verification](V3_MIGRATION_VERIFICATION.md) | [Original V3 protocol](V3_PROTOCOL.md), [frozen splits](../configs/v3/splits.json) | [Data audit](../results/v3/gate3a), [DEV scalar reproduction](../results/v3/gate3b) |
| V3 Gate 3C | [Comprehensive report](V3_GATE3C_REPORT.md), [mathematics](V3_GATE3C_MATHEMATICS.md) | [Execution contract and approved restarts](V3_GATE3C_EXECUTION.md), [config](../configs/v3/gate3c.json), [DEV hashes](../configs/v3/dev_data_manifest.json) | [All attempts](../results/v3/gate3c), [analyses and figures](../results/v3/gate3c_analysis), [engineering and migration](../results/v3/takeover) |

Some historical directory names differ from stage labels; consult the [artifact manifest](ARTIFACT_MANIFEST.md) for exact claims and file paths. A protocol's original draft status is not silently rewritten: subsequent explicit approval records and execution contracts govern the accepted work.

## Gate 3C direct evidence

- [Completed replay status](../results/v3/gate3c/20261207T015102Z_dev/status.json), [access log](../results/v3/gate3c/20261207T015102Z_dev/read_log.json), [unevaluable dates](../results/v3/gate3c/20261207T015102Z_dev/unevaluable_sessions.json).
- [Primary criteria and intervals](../results/v3/gate3c_analysis/20261207T020547Z_artifact_analysis/summary.json).
- [All 2,279 comparison cells, original/corrected payload fields](../results/v3/gate3c_analysis/20261207T021853Z_control_audit/comparison_cells.csv).
- [Session comparisons](../results/v3/gate3c_analysis/20261207T020004Z_complete_audit/session_comparisons.csv), [independent reconstruction](../results/v3/gate3c_analysis/20261207T020004Z_complete_audit/independent_audit.json), [additional control reconstruction](../results/v3/gate3c_analysis/20261207T021853Z_control_audit/controls.json).
- [Future learning curves](../results/v3/gate3c_analysis/20261207T020004Z_complete_audit/feedback_curves.png), [all stored calibration diagnostics](../results/v3/gate3c_analysis/20261207T020004Z_complete_audit/calibration.png). The calibration figure includes the nine-query fallback; primary ten-query coverage uses 52 eligible dates in the summary.
- [Original relative-path failure](../results/v3/gate3c/20261207T013607Z_dev/status.json), [interrupted empty-session replay](../results/v3/gate3c/20261207T013844Z_dev/status.json), [failed report attempts](../results/v3/gate3c_analysis).
- [Successful engineering checks](../results/v3/takeover/20261207T022000Z_final_engineering/checks.json), [preserved earlier failing test](../results/v3/takeover/20261207T020244Z_report_repair/pre_restart_check_command.log), [historical integrity](../results/v3/takeover/20261207T022036Z_final_integrity/verification.json).

## Recovered evidence

[Recovered files](publication/RECOVERED_FILES.json) maps 112 external delivered files and the source/helper snapshots to canonical or archival locations. It distinguishes missing files from exact duplicates and older versions already present in Git history. [Local inventory](publication/LOCAL_INVENTORY.json) records branch/bundle coverage and exclusions. [Archive guide](../archive/README.md) explains the inactive drafts and historical source snapshots.

Publication recovery is not another experiment. No accepted result, threshold, split, parameter or scientific protocol is changed. [Reproducibility instructions](REPRODUCIBILITY.md) focus on stored-artifact reconstruction without raw data or protected-session access.

## Amendment proposal and approval history

[Gate 3C Amendment 1](V3_GATE3C_AMENDMENT1_PROTOCOL.md) and its [frozen comparison grid](V3_GATE3C_AMENDMENT1_GRID.csv) propose one fixed rank-two neural-residual candidate and an absolute-performance-first gate. Pooled memory, movement-matched feedback and one verification/calibration panel are conditional secondary diagnostics, not evidence of demonstrated capabilities. [Configuration](../configs/v3/gate3c_amendment1.json) and [proposal hashes](protocol_reviews/gate3c_amendment1_freeze.json) were frozen before approval. The subsequent [execution contract](V3_GATE3C_A1_EXECUTION.md) records primary-only approval; its completed negative result is linked below. Secondary execution remains unapproved. The branch incorporates publication checkpoint `bd234e5`.

## Gate 3C Amendment 1 completed primary, owner review

The [primary report](V3_GATE3C_A1_REPORT.md) records the failed absolute gate and all14 controls, with [registered verdicts](../results/v3/gate3c_a1/20261207T154133Z_analysis/gate.json), [session table](../results/v3/gate3c_a1/20261207T154133Z_analysis/session_comparisons.csv), [independent reconstruction](../results/v3/gate3c_a1/20261207T154133Z_analysis/independent_audit.json), [primary-only diagnostics](../results/v3/gate3c_a1/20261207T155102Z_primary_diagnostics/diagnostics.json) and [artifact hashes](V3_GATE3C_A1_ARTIFACTS.json). Source/primary access was approved separately from the preserved proposal snapshot. No secondary stage was run or authorized.


## Gate 3C Amendment 2, historical frozen proposal

[Protocol](V3_GATE3C_AMENDMENT2_PROTOCOL.md), [artifact-only motivation](V3_GATE3C_A2_ANALYSIS.md), [educational mathematical walkthrough](V3_GATE3C_A2_MATHEMATICS.md), [configuration](../configs/v3/gate3c_amendment2.json), [comparison grid](V3_GATE3C_AMENDMENT2_GRID.csv) and [proposal hashes](protocol_reviews/gate3c_amendment2_freeze.json). The accepted A1 negative checkpoint `2b85d5e` remains unchanged. One fixed full-neural family, a diagnostic calibration curve and a twenty-query primary are proposed. No new fit, recording access, memory, verification or error-detection experiment has run.

## Gate 3C Amendment 2 completed primary, stopped for owner review

The unchanged-method restart authorized after repair `7b75033` completed the original 55 DEV dates. F20 passed all frozen absolute, control and feedback-cost criteria. The historical A1 negative result and initial A2 metadata failure remain unchanged. [Complete report](V3_GATE3C_A2_REPORT.md), [all A2 attempts and evidence](../results/v3/gate3c_a2), [cumulative resources](V3_GATE3C_A2_RESOURCES.json) and [artifact hashes](V3_GATE3C_A2_ARTIFACTS.json). No source refit, protected data, secondary or independent-validation study followed. Earlier proposal and interruption sections describe their historical checkpoints.

## Gate 3C Amendment 3, historical frozen proposal

Reset F20 at `03daeeb` is accepted as the decoding foundation. [Protocol](V3_GATE3C_AMENDMENT3_PROTOCOL.md), [mathematical walkthrough](V3_GATE3C_A3_MATHEMATICS.md), [adverse-date diagnostics](V3_GATE3C_A3_ADVERSE_DATES.md), [configuration](../configs/v3/gate3c_amendment3.json), [grid](V3_GATE3C_AMENDMENT3_GRID.csv) and [proposal hashes](protocol_reviews/gate3c_amendment3_freeze.json). At this proposal checkpoint, no memory result existed and execution required explicit approval. The owner subsequently approved it unchanged; completed evidence is below.

## Gate 3C Amendment 3 completed negative primary, stopped for review

P10 failed its fixed absolute, noninferiority, added-value and harmful-transfer criteria. Mean future R² was 0.112464 versus reset R10 0.164430 and F20 0.252326. On 24/44 dates P10 lost more than 0.02 R² against R10. Feedback reduction passed but cannot rescue accuracy failure. All six reset budgets reproduced exactly and 29,298 independent checks passed. No alternative diagnostic policy was selected; F20 at `03daeeb` remains accepted. [Comprehensive report](V3_GATE3C_A3_REPORT.md), [registered verdict](../results/v3/gate3c_a3/20261208T001218Z_analysis/gate.json), [all sessions](../results/v3/gate3c_a3/20261208T001218Z_analysis/session_comparisons.csv), [feedback ledger](../results/v3/gate3c_a3/20261208T001218Z_analysis/feedback_accounting.json) and [implementation walkthrough](V3_GATE3C_A3_IMPLEMENTATION.md). Complete raw outputs, both interval methods, partial report export, test-isolation failure and final evidence are retained under [A3 artifacts](../results/v3/gate3c_a3). Component timing limitations are explicit in the report. No protected data or further scientific experiment was accessed.
