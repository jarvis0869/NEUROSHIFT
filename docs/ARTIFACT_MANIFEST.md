# Artifact manifest

Maps each major claim to code, configuration, raw run directory, report, figure, tests and commit. Paths are relative to the repository root. All run directories are tracked. Each one contains `environment.json` or `run.json` with the git commit and dirty state at run time.

To verify a claim, open the raw file listed, recompute the number with the report script, and check that the commit exists (`git show <hash> --stat`).

## Reserved evaluation (FALCON H1 S6–S12, run once)

| Claim | Code | Config | Raw results | Report / figure | Tests | Commit |
|---|---|---|---|---|---|---|
| U +0.059 R² over static, 7/7 sessions, p = 0.0156, CI [+0.039, +0.083]; static 0.120, U 0.179 | `benchmarks/neurobench/final/evaluate.py`, `final/verdicts.py`, `src/neuroshift/policy/phase2.py: RunningNorm` | `configs/h1_final.yaml` (SHA-256 `ec0bd3e0…53d1`) | `results/final/20261204T192257Z_h1_final/rows.json`, `arrays.npz`, `run.json`; ledger `results/final/ATTEMPTS.jsonl` | `results/final/FINAL_REPORT.md`, `docs/HYPOTHESIS_VERDICTS.md`; `…/figures/fig1_static_vs_adaptive.png`, `fig2_per_session_gain.png`, `fig3_trajectories.png` | `tests/integration/test_final_eval.py`, `test_phase2_policies.py::test_phase2_running_norm_matches_phase1_engine` | run code `1d3d0fc`, artifacts `86c4d71` |
| H4: worst session 0.123 (U) vs 0.080 (static) | as above | as above | as above | `FINAL_REPORT.md` | as above | `86c4d71` |
| Gates ≈ U: G 0.175, harmful windows 15.3% vs 16.4%, below U in 5/7; C4 0.177, 16.9% | `final/evaluate.py`, `policy/gate.py`, `policy/phase2.py: ConsistencyChecked` | `h1_final.yaml: strategies` | `rows.json`, `events.jsonl` | `FINAL_REPORT.md`; `fig4_rolling_error_events.png`, `fig8_benefit_vs_harm.png` | `tests/unit/test_gate.py` | `86c4d71` |
| H1 not supported (best AUROC 0.56); H1b supported (disagreement 0.66, 6/7) | `final/evaluate.py`, `reliability/scores.py` | `h1_final.yaml: detection` | `detection.json` | `fig6_detection_roc_pr.png`, `HYPOTHESIS_VERDICTS.md` | `test_decoder_metrics.py::test_detection_perfect_and_random` | `86c4d71` |
| Few-shot ridge with 30 s labels 0.125 vs U 0.171 on the same bins | `benchmarks/neurobench/baselines.py: few_shot` | `h1_final.yaml: strategies.fewshot` | `rows.json` | `fig7_supervision_budget.png` | `test_few_shot_reads_only_budget_labels` | `86c4d71` |
| Per-bin latency median 20.9 µs, p95 31.8 µs | `final/evaluate.py` | as above | `run.json` | `fig5_performance_vs_compute.png` | n/a | `86c4d71` |
| Preflight: H1b association not from reference re-normalisation | `final/audit_reference.py` | `configs/h1_final_proposed.yaml` | `results/preflight/audit_reference.json` | `docs/PREFLIGHT_AUDIT.md` | n/a | `18cc468` |

## Phase 1 (development)

| Claim | Code | Config | Raw results | Report | Tests | Commit |
|---|---|---|---|---|---|---|
| Phase 1 gate did not beat ungated; detection near chance | `benchmarks/neurobench/runner.py`, `src/neuroshift/replay/engine.py`, `policy/gate.py` | `configs/h1_dev.yaml` | `results/20261204T182918Z_h1_dev` (alpha 1e4, pre-tuning), `…183032Z_h1_dev`, `…183235Z_h1_dev` | `REPORT.md` in the later run dirs (the pre-tuning run has none) | `tests/integration/test_replay.py`, `tests/unit/test_gate.py` | `736b497`, `f822600`, `0b3416f`; tag `phase1-dev-baseline` |
| Synthetic plumbing only | same | `configs/smoke_synthetic.yaml` | `results/20261204T175*_smoke_synthetic` | n/a | n/a | `93328f1`, `9e868d3` |

## Phase 2 (development, rolling folds on S0–S5)

| Claim | Code | Raw results | Report | Commit |
|---|---|---|---|---|
| Neural lead 120–300 ms; strided 4-lag decoder 0.116 → 0.171 dev R² | `phase2/root_cause.py`, `phase2/decoder_grid.py`, `preprocessing/causal.py: lag_stack` | `results/phase2/root_cause/20261204T190547Z_root_cause` (and earlier `…185539Z`), `results/phase2/decoder_grid/20261204T190702Z_decoder_grid` (and `…185754Z`) | `results/phase2/PHASE2_REPORT.md`, `docs/PHASE2_ROOT_CAUSE.md` | `a88afd0`, `3a81a67` |
| Implementation matches FALCON (CV 0.247, minival 0.195) | `phase2/root_cause.py` (A1) | root_cause runs | same | `a88afd0` |
| Movement-speed confound: error vs energy Spearman 0.94–0.97, energy AUROC 0.98–0.99 | `phase2/root_cause.py` | root_cause runs | same | `3a81a67` |
| Excess-error AUROC 0.67 (became H1b) | `phase2/root_cause.py`, `baselines.py: oracle_pooled_predictions` | root_cause runs | same | `3a81a67` |
| H5 failed: utility LOFO AUROC 0.62, 0.64, 0.44, 0.47 | `policy/phase2.py: utility_features, UtilityGated` | `results/phase2/compare/20261204T190914Z_phase2_compare` | same, `docs/adr/0001-phase2-model-selection.md` | `3a81a67` |
| C1–C4 do not beat U; U +0.046 dev (4/4) | `phase2/compare.py`, `policy/phase2.py` | `results/phase2/compare/…190208Z`, `…190310Z`, `…190914Z` | same | `3a81a67` |
| Frozen thresholds | `phase2/freeze_values.py` | `results/phase2/freeze_values/20261204T191157Z_freeze_values` | `configs/h1_final_proposed.yaml` | `aec5aa0` |

Tests: `tests/integration/test_phase2_policies.py`, `tests/unit/test_preprocessing.py::test_strided_lags_are_causal_and_placed`, `tests/integration/test_replay.py::test_strided_history_replay_equals_batch`.

## Phases 3–8 (design S1–S3, validation S4/S5 tails)

The protocol (`docs/PHASE3_8_PROTOCOL.md`) is commit `061e55e`. All phases are summarised in `results/PHASES3_7_REPORT.md`, generated by `benchmarks/neurobench/phase8/report.py`. Shared tests: `tests/integration/test_self_correction.py`.

| Claim | Code | Raw results | Figure | Tests (in `test_self_correction.py` unless named) | Commit |
|---|---|---|---|---|---|
| Detect: movement-state classifier AUROC 0.74/0.79, ECE 0.09/0.08; other families 0.45–0.65; ceiling 0.98 | `src/neuroshift/detection/features.py`, `benchmarks/neurobench/phase3/detection.py` | `results/phase3/detection/20261204T193822Z_detection/detection.json`, `windows.npz` | `results/phase8/fig_p3_detection_families.png` | `test_detection_features_are_causal`, `test_modules_do_not_read_labels` | `a36415b` |
| Identify: macro-F1 0.906, ECE 0.064; crosstalk → gain 100%, unknown 0% | `src/neuroshift/attribution.py`, `src/neuroshift/perturb.py`, `phase4/attribution.py` | `results/phase4/attribution/20261204T194350Z_attribution/attribution.json` (bug run `…194136Z` kept) | `results/phase8/fig_p4_attribution_confusion.png` | `test_attribution_features_are_causal`, `test_attributor_unknown_threshold`, `test_perturbations_are_reproducible_and_start_at_onset` | `8efb125` |
| Correct (v3): bias −3.68 → −0.67, noise 0.04 → 0.15, dropout 0.209 → 0.212; natural = U; crosstalk 18 harmful windows | `src/neuroshift/correction.py: run_loop, Components`, `phase5/correction.py` | `results/phase5/correction/20261204T195736Z_correction/rows.json` (v1 `…194729Z`, v2 `…195107Z` kept) | `results/phase8/fig_p5_correction_by_cause.png` | `test_correction_loop_is_causal`, `test_hysteresis_ignores_short_false_attributions`, `test_release_after_persist_plus_release_quiet_windows` | `2207e67`, `e2ac06d`, `ff061e6` |
| Movement gain +0.039/+0.048 natural, harms under faults | `correction.py: GainTable` | same rows.json; Phase 7 rows | `fig_p7_ablation_heatmap.png` | `test_gain_table_fits_known_scale` | `ff061e6` |
| Learn: recurring bias 1.638 → 1.552 → 1.532 with memory (memoryless 1.613, 1.616); warm start hurts the first 10 s in 3/4 sessions; no forgetting | `correction.py` (memory), `phase6/learning.py` | `results/phase6/learning/20261204T200421Z_learning/learning.json` (errored run `…200220Z` kept) | `results/phase8/fig_p6_recurring_error.png` | `test_memory_stores_on_release_and_recalls_without_waiting` | `be1adfa` |
| Integrate: full = U = 0.267 natural; full + gain 0.310; ref 0.257; ablation trade-offs | `phase7/integrated.py: SYSTEMS` | `results/phase7/integrated/20261204T200754Z_integrated/rows.json` | `results/phase8/fig_p7_ablation_heatmap.png` | `test_components_replace_keeps_flags` | `9aec3f5` |
| Release rule is 10 quiet windows, not 5 | `correction.py` | n/a | n/a | `test_release_after_persist_plus_release_quiet_windows` | `7f4eeb8` |
| Streaming demo (single run, S5) | `phase8/demo_stream.py` | `results/phase8/demo/demo_log.json`, `demo_spans.json` | `results/phase8/demo/demo_timeline.png` | n/a | `7b88071` and earlier Phase 8 commits |
| FALCON submission decoder equals offline U (1e-8) | `submission/falcon/neuroshift_decoder.py`, `decode.py`, `Dockerfile` | frozen weights `results/final/20261204T192257Z_h1_final/decoder.npz` | n/a | `tests/integration/test_falcon_submission.py` | `7e4f25a` |

## Documents

| Document | Content |
|---|---|
| `HANDOVER.md` | Full context for the next agent |
| `AGENTS.md` | Mandatory rules |
| `docs/CAPABILITY_MATRIX.md` | Verdict per capability |
| `docs/TECHNICAL_REPORT.md` | Paper-style summary |
| `docs/ARCHITECTURE.md` | System and module map |
| `docs/RESEARCH_LOG.md` | Chronological log, including failures |
| `docs/EXPERIMENT_PROTOCOL.md` | Original protocol and amendments A0–A3 |
| `docs/PHASE2_PLAN.md`, `docs/PHASE3_8_PROTOCOL.md` | Pre-registrations |
| `docs/LIMITATIONS.md` | Limitations |
| `docs/RELATED_WORK.md` | Literature with verified citations |
| `docs/V2_RESEARCH_BACKLOG.md` | Next research directions |

## Artifacts not in Git

| Artifact | Location | How to recreate |
|---|---|---|
| FALCON H1 raw NWB | Mac `~/code/NeuroShift/data/raw/000954` | `scripts/acquire_falcon_h1.sh` |
| Held-in and minival caches | `data/cache/h1_held_in_calib.npz`, `h1_minival.npz` (Mac and cloud) | created automatically by `load_h1_cached` |
| Held-out cache | deleted after the reserved run | do not recreate for V2 development |
| falcon-challenge reference clone | cloud `/tmp/ext/falcon-challenge` (gone with the session) | `git clone https://github.com/snel-repo/falcon-challenge` |


## V2 Gate 1, approved 2026-12-04

| Evidence | Code and preregistration | Recorded artifacts | Interpretation |
|---|---|---|---|
| Expanded C0/C1 headroom comparison | `benchmarks/neurobench/v2/gate1.py`, `src/neuroshift/v2/headroom.py`; `configs/v2/gate1.json`, `gate1_data_manifest.json`; freeze `6f6e6cf`, control correction `bf39aa8` | `results/v2/gate1/20261204T230238Z_C0_C1_F0`: rows, fits, source models, calibration models, predictions, read log, environment and resource record | Familiar S4/S5 retrospective assessment; privileged CV and labelled-prefix comparisons kept separate |
| Interrupted run | Same first freeze `6f6e6cf` | `results/v2/gate1/20261204T225858Z_C0_C1_F0` | Stopped to include required unchanged-source candidate; partial design outputs and CPU retained |
| Independent metrics and uncertainty | `benchmarks/neurobench/v2/report.py`, `validate.py`; `tests/v2/test_metrics.py`, `test_recorded_gate1.py` | `results/v2/gate1_analysis/20261204T232119Z_20261204T230238Z_C0_C1_F0_report`: metrics, CSV tables, paired block intervals, criteria and model diagnostics | C0 fails operationally; C1 denominator absent; total headroom remains unresolved |
| Earlier derived analysis | Recorded analysis revision `8499a43` | `results/v2/gate1_analysis/20261204T231459Z_20261204T230238Z_C0_C1_F0_report` | Preserved, superseded presentation; same predictions and primary metrics |
| F0 invariance and leakage | `tests/v2/test_gate1.py`, `headroom.py: gaussian_score, neural_prediction`; mathematical analysis `docs/V2_GATE1_IDENTIFIABILITY.md` | Full raw run `f0.json`, `f0_tests.xml`, `f0_tests.log`; expanded tests in final validation | Same neural evidence cannot identify arbitrary semantic readout changes; no F1 utility claim |
| Audit findings | Normalisation-coordinate invariant, retrieval-prefix availability, preserved-loop bias overwrite and exact hysteresis tests | `tests/v2/test_gate1.py`; source-trained gain coefficients in `source_final.npz` | Distinguishes implementation flaws from model and identifiability limits; no historical rerun is relabelled |

Research log: `docs/RESEARCH_LOG.md`. Complete report: `docs/V2_GATE1_REPORT.md`. Gate 2 recommendation awaits explicit approval. All earlier V1 result files and milestone tags remain unchanged.


## Final Gate 1 verification

Evidence is stored in `results/v2/gate1_validation/20261204T235129Z_verification`. All 136 tests passed with RuntimeWarning treated as an error; pip check, lint, formatting, types, independent artifact validation and the synthetic smoke benchmark passed. The expanded F0/component suite has 24 tests, supplementing the preserved raw-run record of 17. All 164 prior result files and every existing milestone tag match their originals.

Recorded raw research, both derived analyses and final verification consumed 528.823 CPU seconds. V2 artifact files occupied 219030329 bytes before this small evidence ledger. Earlier incremental engineering checks were not separately metered; their retained logs and this accounting limitation are explicit. No new runtime dependency or new scientific fit was introduced after the successful raw run. CI status is verified on the final pushed revision and delivered separately.


## Gate 2, explicitly approved amendment

| Evidence | Specification/code | Artifact |
|---|---|---|
| Assessment-informed preregistration | `docs/V2_GATE2_PROTOCOL.md`, `docs/V2_GATE2_ALGORITHM.md`, `configs/v2/gate2.json`; initial freeze `ed1c6b2` | Source/design/assessment roles, finite fits, labels, seeds, grids, metrics and cap committed before execution |
| First design, invalid intercept null | Research code `ed1c6b2`; control repair `08657fb` | `results/v2/gate2/20261205T003338Z_design`, original warnings/status/models preserved |
| Repaired design and numerical freeze | Research code `08657fb`; assessment freeze `4f1a95e`; `configs/v2/gate2_assessment.json` | `results/v2/gate2/20261205T015936Z_design`; every artifact hash and selected parameter frozen before assessment |
| Only Gate 2 assessment | `benchmarks/neurobench/v2/gate2.py`, `gate2_models.py`, `gate2_h5.py`; core `src/neuroshift/v2/correction.py`; research revision `4f1a95e` | `results/v2/gate2/20261205T021025Z_assessment`: 346 comparison rows, 2430 feedback policies, banks, supervised deltas, actions, events, feedback payloads/state updates, environment and read logs |
| Independent rederivation and uncertainty | `benchmarks/neurobench/v2/gate2_report.py`, `gate2_metrics.py`; analysis revision `4844cda` | `results/v2/gate2/20261205T022540Z_analysis`: full tables, criteria, F1/F3, feedback grid/minimum, stratified diagnostics, block intervals, harm/cumulative/uncertainty figures |
| Reproducibility and causal safeguards | `gate2_validate.py`, `tests/v2/test_gate2.py`, `test_recorded_gate2.py` | Artifact-only CI contract, source/decoder channel isolation, label budgets, future isolation, feedback timing, one-assessment guard and historical hashes |

Complete report: `docs/V2_GATE2_REPORT.md`. All Gate1 and V1 results/tags remain immutable. Gate3 is stopped for review.


## Final Gate 2 verification

`results/v2/gate2/20261205T023823Z_verification` records 156 passing tests with RuntimeWarnings raised as errors, dependency validation, lint, formatting, types, independent artifact validation and synthetic smoke. All 8312 artifact checks passed, including 404 pre-Gate-2 result files, every milestone tag, label budgets, complete feedback coverage and delayed timing.

Recorded CPU across both design attempts, preflights, the single assessment, derived analysis and final checks is 1181.114 seconds. New Gate2 and engineering artifact files occupy 301234303 bytes before this small ledger. Incremental engineering/startup CPU was not individually metered; the accounting limitation is explicit. The two-hour/one-GB limits were not approached by recorded work. No new runtime dependency was introduced, and no H1 fitting followed assessment. CI is checked on the exact final pushed revision and delivered separately. Gate3 remains stopped.


## Gate 2B proposed protocol, not an executed experiment

`docs/V2_GATE2B_PROTOCOL.md` and `docs/V2_GATE2B_DATASET_REVIEW.md` are the proposed specification and primary-source dataset review. `results/v2/gate2b_protocol_review/20261205T035349Z_review` stores existing Gate2 artifact revalidation, engineering logs, source metadata and a preservation check. This directory records protocol review only: no new scientific fit, new dataset or Gate2B A/B/C result exists. A/B/C and Gate3 remain stopped pending the applicable approval gate. All earlier result directories and milestone tags are immutable.

## V2 Gate 2B (Experiment A)

| Claim | Code | Config | Raw results | Report | Tests | Commit |
|---|---|---|---|---|---|---|
| Source freeze: A0 linear/10, A1 factorised/1; source calibration A0 AUROC 0.670 < movement 0.692; utility lag-1 autocorrelation −0.09 | `benchmarks/neurobench/v2/gate2b.py` (source), `gate2b_data.py`, `gate2b_models.py`, `src/neuroshift/v2/predictability.py` | `configs/v2/gate2b.json`, `configs/v2/gate2b_data_manifest.json` | `results/v2/gate2b/20261206T214544Z_source` (`source_summary.json`, `frozen.pkl`, `freeze.json`) | `docs/RESEARCH_LOG.md` | `tests/v2/test_gate2b.py`, `tests/v2/test_gate2b_smoke.py` | `66131af`, `c6ebef1` |
| Experiment A failed on S2 and S3 in both tiers; movement-only 0.70 beats both; previous-window oracle worse than U | `gate2b.py` (A), `gate2b_eval.py` | same | `results/v2/gate2b/20261206T214824Z_A` (`rows.json`, `gate.json`, `feedback_events.json`) | `docs/V2_GATE2B_RESULTS.md` (generated by `gate2b_report.py`), `docs/V2_GATE2B_REPORT.md`, `docs/figures/v2_gate2b_A.png` | same | this commit |
| B and C not executed | n/a | n/a | `results/v2/gate2b/*_B_skipped`, `*_C_skipped` | same | n/a | this commit |


## V3 takeover and Gate3C implementation freeze

Owner explicitly accepted Gate3A/3B and approved development Gate3C. The local checkpoint `bd1b5af` and its15 unpublished commits are preserved. An existing Dryad ZIP restored61 DEV recordings without a download; its compressed prefix matches the historical truncated archive and full ZIP/gzip verification passes. Additional online holdouts are recorded in an additive config; original splits and every previous result remain unchanged.

`docs/V3_GATE3C_EXECUTION.md`, `configs/v3/gate3c.json` and `configs/v3/dev_data_manifest.json` freeze the causal implementation, source roles, information budgets and comparison rules before fitting. `results/v3/takeover/20261207T012852Z_migration_preflight` records migration, score-arithmetic verification, restoration and engineering preflight. Source selection will be committed before the55-session development replay; validation/evaluation remain closed.

## Gate3C interrupted replay and approved engineering restart

`results/v3/gate3c/20261207T013844Z_dev` preserves the failed 36th recording access, 35 completed sessions and 1,505 partial rows. The failure was an empty scoring session after calibration (2018-04-23), not a numerical RLS instability. All gates remain unadvanced. `results/v3/gate3c_analysis/20261207T015500Z_partial_audit_v2` reconstructs 4,160 profiles and all saved future curves with 43,419 successful checks, and provides explicitly incomplete descriptive tables/figures. The earlier partial audit remains preserved; its payload means were labelled as20-query means although they include actually delivered short-session budgets. The second audit corrects that field wording and records denominators. Their directory prefixes are manual labels; actual output times and script hashes are in provenance.json.

The owner explicitly approved an unchanged-model restart after review of the empty-session repair. `docs/V3_GATE3C_EXECUTION.md` records the narrow approval and guard. Source settings, thresholds, original splits and all previous results remain unchanged. `results/v3/takeover/20261207T014500Z_integrity` verifies all862 prior result blobs,61 restored DEV file hashes and protected tags, and records complete per-bin latency. `docs/V3_MIGRATION_VERIFICATION.md` and `docs/V3_GATE3C_MATHEMATICS.md` document migration, baseline limitations and the semantic information boundary.

## Gate3C final results and review gate

`results/v3/gate3c/20261207T015102Z_dev` is the completed 55-date access/53-date scoring run. `results/v3/gate3c_analysis/20261207T020547Z_artifact_analysis` is the successful registered report: V3-2 correction and V3-3 query efficiency met on DEV; V3-1 detection, V3-4 memory specificity, V3-5 verification coverage and V3-6 calibration failed. Independent reconstruction is `20261207T020004Z_complete_audit`; actual parameter loads, directional errors and future scores are `20261207T021054Z_descriptive_diagnostics`. Full owner report: `docs/V3_GATE3C_REPORT.md`; mathematics: `docs/V3_GATE3C_MATHEMATICS.md`; migration: `docs/V3_MIGRATION_VERIFICATION.md`.

`results/v3/takeover/20261207T020637Z_baseline_outlier_verification` independently reconstructs the fixed privileged supervised baseline on the extreme outlier and two neighbors. No outlier is removed or retuned. The baseline's typical median is positive while its mean is dominated by one very negative date. The source-geometry HMM remains a variant, not published-PRI-T superiority evidence.

`results/v3/gate3c_analysis/20261207T021853Z_control_audit` reconstructs 104 additional control metrics and corrects a payload-accounting error in the bias-only baseline: all 53 dates understated target-coordinate counts, mean38.188679 instead of58.150943 at actually delivered budgets. Original artifacts are immutable; corrected counts are separate. The final code fixes metadata only, with a regression proving predictions cannot change from payload metadata. Primary registered comparisons are unaffected.

`results/v3/takeover/20261207T021000Z_final_engineering` records 203 passing tests, four existing skips and all engineering checks passing. The subsequently added accounting regression passes; exact final-revision CI includes it. All failed invocation/report/test records remain retained. Stop for owner review before VAL/EVAL/online-holdout access, any additional experimental family or hardware.

Final post-accounting-repair verification: `results/v3/takeover/20261207T022000Z_final_engineering` records204 passes, four pre-existing skips, and passing lint, format, type, dependency and synthetic smoke checks. `results/v3/takeover/20261207T022036Z_final_integrity` verifies unchanged historical results/splits/tags,61 DEV hashes, exact55-date access order, source-freeze hashes, identity and artifact limits. Raw recordings remain ignored. The final report explicitly qualifies movement-confounded acquisition and poor absolute decoding; no additional control experiment is run. Exact final-revision CI and synchronization evidence accompany the owner delivery.

## Repository publication audit

Publication-only consolidation at `91cb09087e2b54c1b71d0ee81478e340cbcade93` recovers 101 byte-preserved archival files, indexes all accepted studies and updates README with mixed V3 results and weak absolute decoding. `docs/PUBLICATION_AUDIT.md` records local/branch coverage, missing external evidence and exclusions; `docs/publication/RECOVERED_FILES.json` maps every recovered file. `results/publication/20261207T032834Z_verification/verification.json` verifies all 1,088 accepted result blobs, all milestone tags and every frozen protocol/configuration blob unchanged, with zero scientific algorithm changes or new experiments. `results/publication/20261207T032459Z_engineering` records 207 passing tests, four existing skips, lint, formatting, types, dependency checks and synthetic engineering smoke. A history-preserving integration is prepared for owner review; main remains unchanged and is not merged. Final candidate SHA and exact-revision CI are provided in the publication delivery and GitHub checks.

`docs/publication/SECURITY_REVIEW.json` and `SECURITY_SCAN_SOURCE.py.txt` preserve the complete local known-signature history scan and exact source snapshot. GitGuardian skipped the oversized draft PR; that neutral outcome is explicitly disclosed in the publication audit. The local scan found no supported signatures, with limitations stated rather than treated as a full external security review.

## Gate 3C Amendment 1 proposal, awaiting approval

`experimental/v2` incorporates accepted publication merge `bd234e5`. `docs/V3_GATE3C_AMENDMENT1_PROTOCOL.md`, `configs/v3/gate3c_amendment1.json` and `docs/V3_GATE3C_AMENDMENT1_GRID.csv` freeze one rank-two neural-residual candidate and the absolute-performance-first primary hypothesis, with no setting search. Pooled memory, movement-matched acquisition and a fixed prospective verification/calibration panel are conditional secondary diagnostics, never primary-failure rescue. `docs/protocol_reviews/gate3c_amendment1_freeze.json` records exact proposal hashes; `scripts/check_gate3c_amendment1.py` verifies the scope and publication ancestry without raw-data access. `results/protocol_review/20261207T040744Z_gate3c_amendment1` preserves 207 passing tests/four existing skips, all engineering checks, four rejected synthetic configuration mutations and unchanged historical results. No new source/DEV model fit, protected-recording access or dataset download occurred. The earlier private draft was never executed. Stop for explicit approval of this exact proposal before scientific implementation/execution; no validation, evaluation or hardware advance is authorized.

The final proposal review boundary additionally requires owner review after the primary attempt and a further explicit approval before any secondary execution, even after P passes. The primary full-neural baseline uses the same cumulative ten query arrivals; the new verifier contrast uses common-candidate denominators. These are pre-approval clarifications, with no new fit or recording access. The earlier unapproved proposal commit remains preserved.

## Gate 3C Amendment 1 approved primary implementation freeze

The owner approved primary implementation and execution at frozen proposal `8c4093d`. `configs/v3/gate3c_a1_execution.json` and `docs/V3_GATE3C_A1_EXECUTION.md` bind primary-only approval, exact source/assessment roles, inputs, code, tests, fixed settings and budget. The additive `residual.py` and `gate3c_a1*` modules implement the14 primary controls without a secondary path. Pre-data engineering records under `results/v3/gate3c_a1` preserve217 passes/four existing skips, ten new synthetic invariants/end-to-end tests, and the repaired integer-penalty constructor failure. No recording has been read for this amendment at this freeze. Source artifacts will be committed before assessment; all failures and historical records remain immutable.

## Gate 3C Amendment 1 source freeze

`results/v3/gate3c_a1/20261207T153547Z_source` completed the one approved source attempt at implementation `c83891b`, reading exactly2016-09-26,2016-09-28 and2016-10-03. Serialized whitening, readout-nullspace, source-ridge priors and source samples passed independent verification; maximum whitening error 1.88738e-15. Source p95 inference was 0.063335 ms and measured CPU 3.148005 seconds. No assessment or source-calibration date was read. Models and their bound hashes are committed before the primary attempt; this is source feasibility, not evidence that the decoding hypothesis passed.

## Gate 3C Amendment 1 primary failed, stopped for owner review

The one frozen primary completed55 registered accesses,53 scoring dates and742 cells;44 dates support common-future scoring and52 ten-query whole-session scoring. P01 mean future R2 -0.043427, angle 78.956926 degrees, failed the absolute/increment criteria. Matched-feedback P07 reached 0.164430, still below the floor; privileged P13 reached 0.233942 with extra labels. Independent reconstruction passed4111 checks. Full report `docs/V3_GATE3C_A1_REPORT.md`, fixed verdict `20261207T154133Z_analysis/gate.json` and primary-only diagnostics `20261207T155102Z_primary_diagnostics` preserve all negative and positive controls. Conditioning and clipping did not indicate a runtime failure. Privileged first-block scalar/index payload totals were not saved; valid derived-label counts are available and the reference is never described as information-matched. No raw reread or alternative fit was added to conceal that limitation. No secondary or protected data access occurred; return for explicit owner review.


## Gate 3C Amendment 2 proposal, awaiting approval

The accepted negative A1 checkpoint `2b85d5e` and all results/tags remain preserved. `docs/V3_GATE3C_AMENDMENT2_PROTOCOL.md`, `configs/v3/gate3c_amendment2.json` and `docs/V3_GATE3C_AMENDMENT2_GRID.csv` freeze one full-neural residual ridge setting, sixteen replay traces and four archival rows. `docs/V3_GATE3C_A2_ANALYSIS.md` and `docs/V3_GATE3C_A2_MATHEMATICS.md` disclose information budgets, conditional geometric interpretation, remaining absolute gaps and efficient learning. `results/protocol_review/20261207T171525Z_gate3c_amendment2` retains artifact-only computations/input hashes and engineering evidence. No A2 scientific fit or recording read exists; no primary success, memory, verifier or validation advance is claimed.


## Gate3C Amendment2 implementation and approved attempt boundary

`docs/V3_GATE3C_A2_EXECUTION.md`, `configs/v3/gate3c_a2_execution.json`, `src/neuroshift/v3/budgeted.py` and `benchmarks/neurobench/v3/gate3c_a2*.py` implement the frozen primary without new source fitting. `tests/v3/test_gate3c_a2.py` covers canonical/folded/streaming equality, original ten-query updates, paid-prefix isolation, causality, role guards, empty/short/zero-valid data, hard limits and independent artifact reconstruction. Metadata-only storage and pre-data engineering records: `results/v3/gate3c_a2/20261207T175941Z_engineering`. Execution starts only from a committed complete freeze and produces one preserved primary run; protected data remain closed.


## Gate3C Amendment2 failed invocation and partial audit

`results/v3/gate3c_a2/20261207T180315Z_primary` is the sole spent attempt, interrupted on archival-only metadata after one completed DEV date. `20261207T180704Z_partial_audit` independently reconstructs all saved first-date results and ten-query A1 prefixes; cohort verdict is unevaluable. Source/DEV read log, failure, first-date six-budget arrays and all costs/times are preserved. `docs/V3_GATE3C_A2_INTERRUPTION_REPORT.md` discloses the implementation failure and test coverage gap. `configs/v3/gate3c_a2_retry_proposed.json` is explicitly unapproved; the original attempt marker remains. No scientific restart or protocol/model change is authorized by the metadata repair.


## Gate 3C Amendment 2 approved restart boundary

`configs/v3/gate3c_a2_restart.json`, `docs/V3_GATE3C_A2_RESTART.md`, additive `benchmarks/neurobench/v3/gate3c_a2_restart.py` and `tests/v3/test_gate3c_a2_restart.py` bind exactly one unchanged-method restart at owner-approved repair `7b75033`. Metadata preflight and engineering evidence: `results/v3/gate3c_a2/20261207T193105Z_restart_preflight`. The old failed attempt/marker remain immutable, both scientific stage CPU allocations subtract prior consumption, and storage includes prior artifacts. All154 earlier execution files match the repair checkpoint. No source fitting, secondary family or protected data is authorized.

## 2026-12-07: Gate 3C Amendment 2 completed approved restart

Authorization `de92230` preceded raw access; raw outputs `6612822` preceded independent analysis. `results/v3/gate3c_a2/20261207T193634Z_restart_primary` completed all 55 DEV dates, 53 scored and two registered empty. Fixed future/whole panels remain 44/52 dates. First-date reproduction passed 504 checks with zero numerical difference before the second DEV load; all 53 saved ten-query prefixes reproduced within 1e-8. Frozen analysis `20261207T200634Z_restart_analysis` reports F20 passed: mean R² 0.252326, median 0.262461, 41/44 positive and angle 50.007697 degrees. F20 minus F10 is 0.087896, with positive IID/block-five lower bounds; all matched controls pass. Independent reconstruction passed 19,824 checks. No excluded date, retuning or new family.

`docs/V3_GATE3C_A2_REPORT.md` links complete curve, sessions, intervals, actual paid payloads, adverse cases, numerical/latency evidence and all historical accounting. `20261207T202725Z_final_evidence` preserves artifact-only cumulative reporting: 1,012 unique restart query trials, 20 repeated failed-attempt deliveries, 529 historical A1 overlaps, 3,307.599637 conservative CPU-second charge including prior consumption, and a 616,929,342-byte retained-artifact snapshot before final engineering evidence. Three future dates remain nonpositive; three worsen from F10. Original metadata failure remains scientifically unevaluable, A1 remains negative, protocols and tags are unchanged. New source fitting, source-calibration recordings, protected data, secondary experiments and hardware remain closed. This is one-participant familiar DEV with simulated task feedback, not autonomous or clinical validation. Stop for owner review.

## 2026-12-07: F20 accepted; Amendment 3 proposal only

The owner accepted `03daeebdd9f457459bd4242d8524f39457dda219` as the successful registered A2 primary and froze reset F20 as the decoding foundation. No scientific file, learning-curve point, failed attempt, adverse date, source ledger or milestone tag is changed. `docs/V3_GATE3C_AMENDMENT3_PROTOCOL.md`, `configs/v3/gate3c_amendment3.json`, `docs/V3_GATE3C_AMENDMENT3_GRID.csv` and `docs/protocol_reviews/gate3c_amendment3_freeze.json` propose one self-funded pooled-ten-query primary with unchanged full-neural architecture/objective and exact source coordinates. Noninferiority to F20, absolute accuracy, cost reduction, added value over reset R10 and explicit harmful-transfer guards are conjunctive. Recent/random and budget curves are diagnostics, with one explicitly conditional zero-current probe and no primary-failure rescue. No source, memory-policy or scientific fit and no recording access occurred.

`docs/V3_GATE3C_A3_MATHEMATICS.md` explains unique acquisition identities, data-only historical increments, one source prior, chronology, self-funded histories, numerical solves and limitations. `docs/V3_GATE3C_A3_ADVERSE_DATES.md` derives diagnostics from accepted JSON artifacts without excluding or retuning against any date. Protocol-review directories ending `_gate3c_amendment3`, `_gate3c_amendment3_final` and `_gate3c_amendment3_freeze` preserve superseded/final storage arithmetic and engineering provenance. Final proposed retention bound is 674,410,576 bytes within the 700 MB retained allocation; the study ceiling remains 7,200 CPU-seconds and one GB incremental files, with all prior A2 accounting preserved separately. All protected data, source recordings, validation/evaluation, hardware and external submissions remain closed. Stop for approval before implementation or execution.

## Gate 3C Amendment 3 approved pre-data execution freeze

The owner approved the complete frozen protocol at `6ace784` for implementation and exactly one primary grid execution. `configs/v3/gate3c_a3_execution.json` and `docs/V3_GATE3C_A3_EXECUTION.md` are additive authorization; the proposal/model/grid/thresholds remain byte-preserved. `src/neuroshift/v3/evidence.py` and `benchmarks/neurobench/v3/gate3c_a3*.py` implement strictly earlier self-funded data-only memory, one source prior, acquisition deduplication and independent reconstruction. `docs/V3_GATE3C_A3_IMPLEMENTATION.md` maps the mathematics to code. F20 at `03daeeb` remains accepted; P10 alone determines the primary.

Pre-data evidence is `results/v3/gate3c_a3/20261207T232604Z_predata_engineering`: 306 full local passes/four existing skips, four final authorization/short-history guards and five changed replay/report checks, with exact-freeze CI required before raw access. Metadata-only allocation is below the frozen 674,410,576-byte estimate and 700 MB retained ceiling; all prior evidence is included. No recording, new source fit or scientific memory experiment has started at this freeze. Preserve all future negative transfers and failed attempts; stop for review on any interruption or after the final verdict without selecting a diagnostic alternative.


## 2026-12-07: Gate 3C Amendment 3 completed negative primary

The owner approved frozen proposal `6ace784`. Additive clean implementation freeze `e7b8a3d` passed exact-revision CI 47948607256 before the only primary invocation. `results/v3/gate3c_a3/20261207T235854Z_primary` completed all 55 DEV dates, 53 scored and two registered empty; 1,484 rows preserve the complete grid. All six reset-budget paths reproduced A2 exactly on all 53 scored dates before the next raw read. Raw outputs were committed at `5e8c6c7` before the single analysis at `20261208T001218Z_analysis`, preserved at `f1e9381`.

P10 **failed**: mean future R² 0.112464, median 0.153876, 33/44 positive and angle 63.518878 degrees. It failed absolute accuracy, noninferiority to F20, added value over R10 and harmful-transfer criteria. P10−F20 mean future difference was −0.139862; 24/44 dates lost >0.02 R² against R10, worst −0.522436 on 2017-05-24. Both uncertainty methods and every diagnostic arm/date are retained. Feedback-cost and computational criteria passed, but cannot override the conjunctive primary. No alternative retrieval or budget policy is selected. F20 at `03daeeb` remains accepted.

Independent reconstruction passed 29,298 checks; maximum coefficient/metric differences were 2.6701e-14/5.6577e-13. Chronology, self-funded cap prefixes, acquisition identities and one source prior per solve were verified. No source or protected recording was accessed and no source fit occurred. P10 owns 529 historical/current acquisition identities across the trajectory, 1,664 target-coordinate scalars; with source supervision once, 4,958 versus F20's 6,376 scalars. This is 22.24% total scalar reduction, not 50%, and does not compensate for accuracy failure.

`docs/V3_GATE3C_A3_REPORT.md` links full curves, both CIs, session and adverse-date tables, complete feedback payloads, resources and mathematical/implementation walkthroughs. Final evidence `20261208T005505Z_final_evidence` is artifact-only; a preceding partial reporting export `20261208T005445Z_final_evidence` preserves a CSV alias-column mismatch, repaired without a scientific replay. Recorded solve-update timings exclude shared Gram construction; initialization timings exclude historical matrix accumulation. Full end-to-end update/build latency was not separately retained, and no new benchmark fills that gap. Peak replay RAM was 3,042,754,560 Darwin bytes; it is separate from the file ceiling. Conservative cumulative CPU charge is 3,351.388642/7,200 seconds. All historical artifacts, the failed A2 attempt, adverse cases and tags remain unchanged. Stop for owner review; no further experiment, weighting, forgetting, selective retrieval, protected data, independent validation, hardware or submission.

Postrun engineering: the first full suite preserved 315 passes, four existing skips and one pre-data storage-test isolation failure. The production guard correctly rejected another allocation over completed artifacts. Additive temporary attempt isolation and a regression requiring completed-state rejection preserve every original assertion, frozen source file and resource threshold. See `results/v3/gate3c_a3/20261208T010824Z_postrun_engineering` for the failure, repair, pre-data CI and final checks. No scientific retry or raw access occurred.

## Historical trust investigation, artifact-only and synthetic scope

`results/v3/transferability/20261208T014023Z_preparation`, `20261208T014055Z_artifact_analysis` and `20261208T015355Z_synthesis` retain artifact-only analysis, source hashes and descriptive evidence. Documents: `V3_HISTORY_TRANSFERABILITY_SCOPE.md`, `V3_HISTORY_TRANSFERABILITY_MATHEMATICS.md`, `V3_HISTORY_TRANSFERABILITY_REPORT.md`. New `results/research/historical_trust/*_freeze` binds pre-execution engineering/resource evidence and unchanged accepted blobs. Literature catalog/query log: `configs/research/literature_*.json`. Synthetic protocol: `docs/HISTORICAL_TRUST_SYNTHETIC_PROTOCOL.md`; mathematical assumptions: `docs/MATHEMATICAL_FINDINGS.md`. No real recording is an input to this research workflow.

## Completed historical-trust synthetic study

- `results/research/historical_trust/20261208T032104Z_synthetic`: one frozen execution at647e0b2;256 cells,384 scalar trajectories, all source arrays, paid masks/payloads, core predictions, flags/weights, evaluator targets,30,720 rows, fixed algebraic witnesses and resource/environment ledgers. Preserved at65b4033 before analysis. No real recordings.
- `20261208T032345Z_independent_audit`: independent2,488,640-check reconstruction, all row metrics, raw-input hashes and failed primary screen.
- `20261208T032530Z_synthesis`: full tables, descriptive seed intervals, feedback ledger, scalar confidence/false-evidence results and figure.
- `20261208T032752Z_challenge`: independent registered-world and remaining metadata reconstruction; actual per-policy costs and nominal-B discrepancy, zero new fits.
- Further `_challenge` evidence adds the fixed semantic-anchor null-space witness without changing the scientific study. `_final_evidence` binds local engineering logs, historical/file/tag integrity, storage/resource accounting and blocked publication status.

Science source/config/protocol remain frozen. `scripts/check_historical_trust_integrity.py` verifies accepted files, original tags, frozen scientific hashes and unchanged local main using tracked artifacts only. The five requested maintained research documents and the owner report link all evidence. No Amendment4 neural protocol is issued after primary failure.
