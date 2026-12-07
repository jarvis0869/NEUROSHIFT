# Gate 3C Amendment 2: Full-Neural Regularized Decoding with Budgeted Calibration

Status: **frozen proposal awaiting explicit owner approval; execution is not authorized.** Prepared 2026-12-07, America/Toronto. The owner accepted Amendment 1 as a completed negative primary experiment at `2b85d5e62529ab4d227cf7936f498531314d0ec0`. That failure, every registered artifact and all milestone tags remain unchanged. This amendment is informed by familiar DEV results, not an independent validation opportunity.

The objective remains Predict → Recognize uncertainty → Select a correction → Obtain minimal feedback → Learn → Improve future decisions. This proposal tests only whether a sufficiently accurate, computationally modest supervised decoder foundation can be established. No memory, error detector, uncertainty calibrator, verifier, query optimizer, neural network or temporal architecture is introduced. No new recording was opened and no new scientific model was fitted in preparing it.

Read the [artifact analysis](V3_GATE3C_A2_ANALYSIS.md), [mathematical walkthrough](V3_GATE3C_A2_MATHEMATICS.md), machine configuration `configs/v3/gate3c_amendment2.json` and complete grid `docs/V3_GATE3C_AMENDMENT2_GRID.csv` together. The freeze records hashes; an execution approval must be additive and bound to those hashes. Do not flip the proposal's approval flag.

## One primary hypothesis, separate diagnostic curve

**P20:** The exact full-neural residual ridge family previously used as P07, with twenty fixed-schedule paid trials, meets every existing absolute decoding threshold, beats the matched-feedback affine/output-only controls, and adds a defensible increment over its ten-query version.

The single candidate is **F20**. Fixed penalty, source prior, coordinate system, preprocessing, noise variance and feedback schedule are inherited from Amendment 1. The only scientific intervention is the paid-trial cap: extend from ten to twenty. There is no new source fit, representation selection, regularization sweep or feedback-selection comparison.

**Diagnostic D-budget:** Report the nested full-neural and source-pretrained affine curves at k = 0, 1, 2, 5, 10, 20. Smaller k is not an internal advancement gate. Complete the registered curve in the one attempt even if F10 fails, because F20 is the preregistered primary. Never replace F20 with a favorable curve point or claim the smallest successful point as a confirmed minimum feedback requirement. No secondary experiment is authorized by a primary pass.

**Mechanistic interpretation:** If F20 passes and gains over F10, this supports additional task-label calibration for this fixed full-neural model under simulated feedback. If F20 fails, the tested calibration extension has failed. If F10 already reproduces a passing result, a new F20 claim still requires its own incremental criterion. Nonmonotonic curves are preserved; more labels need not help under drift or model misspecification.

## Frozen data and source roles

Use the exact Amendment 1 manifest, preprocessing, target construction, masks, exclusions and ordered 55 assessment dates, copied into the JSON. No new participant, recording date, archive or dataset is added. Dates remain chronological. Each assessment date resets to the same source state; no evidence carries between dates.

- Reuse `results/v3/gate3c_a1/20261207T153547Z_source/models.npz`, with its exact W0, mean mu, scale D, C_s, affine/quadratic priors and scalar noise variance. Reuse existing source diagnostics and label ledgers. Do not refit source priors or use the old `frozen.pkl`.
- Source-supervision roles remain 2016-09-26, 2016-09-28 and 2016-10-03, including inherited W0 pretraining. Their raw targets are not reacquired. Only 2016-09-26 may be reopened after approval for the original source-only causal latency benchmark, with no label use or fitting. The MATLAB container is a nested struct: its private evaluator loader may deserialize existing permitted source targets along with neural fields. Those targets must be discarded from the latency path and cannot enter any learner, calibration or model selection; this is not a claim of zero target bytes deserialized.
- Source-calibration dates 2016-10-05, 2016-10-07 and 2016-10-10 remain closed. They are not a reserve for rescue.
- PRI-T VAL, EVAL, all eleven online holdouts, all FALCON raw recordings/private feedback and mixed authors' result containers remain prohibited. Role checks must precede path resolution, stat, hashing or deserialization. No download or hardware work.
- Copy the 44 common-future dates and 52 whole-session ten-query eligible dates from the accepted A1 gate artifact. These are fixed structural panels, not newly selected favorable dates. Log all 55 accesses and the two previously empty dates, 2018-04-23 and 2018-06-25. Record the third short, scored date outside the 52-date whole panel. Never drop a model-failure date.

This remains development on a familiar one-participant dataset. No independent-subject claim, published-PRI-T superiority, reliable autonomous correction or clinical claim is available.

## Model and fixed statistical objective

Let x be the unchanged causal 192-channel feature vector, v = x W0, xi = [(x−mu)D^-1, 1] and C have shape 193 by 2. Predict

    yhat = v + xi C.

Keep lambda = 10, forgetting = 1 and sigma0_squared = 0.21623432713247906, the accepted variance, without squaring it again. C_s is the existing full-neural source residual prior. After k paid trials minimize

    J_k(C) = 10 ||C−C_s||_F²
             + sum_(q<=k) ||Xi_q C−(Y_q−V_q)||_F² / (n_q sigma0_squared).

The sum is not divided by k. Each completed trial contributes one mean-loss unit, rather than pretending each derived direction is an independent feedback event. A query with no valid direction consumes its query and payload cost but contributes zero fit information. All intercept coefficients are penalized exactly as in P07.

Use cumulative sufficient statistics and equilibrated Cholesky solves. Fold the resulting residual into a 192 by 2 effective readout and a two-vector bias for inference. This is algebraically the same model, not a new prior or feature normalization. Keep canonical coefficients/statistics for verification. The walkthrough gives derivation, dimensions, update equations, numerical tests and cost accounting.

Numerical limits stay: warning at condition > 1e8; stop for condition > 1e12, nonpositive precision, nonfinite values or relative solve residual > 1e−8. Use zero jitter; do not silently add ridge, pseudoinverse, clipping, output normalization or rescaling. A necessary solver repair requires review, not a data-dependent retry.

## Feedback chronology and information budgets

The shared query sequence is structural post-first-block trial indices 5, 10, …, 100 (one-based). Query the last completed trial in each nonoverlapping group of five. The first ten are the exact A1 query IDs. Every curve is a nested prefix of the same sequence; it stops updating after its own cap. No movement matching, information optimization or label-dependent selection is used.

A trial's target sequence is revealed only after its last bin has been predicted. Its update affects strictly later bins. Learner objects receive only neural designs and paid feedback, never the task-label owner, complete assessment arrays or privileged maps. Unrevealed target validity cannot enter query selection or preprocessing. Cursor observations, trial endpoints and previous completed block neural means have the same access for all arms. The evaluator may privately construct task metrics; these labels are not learner feedback.

Account separately for query count, target-coordinate scalar payload, target-change indices, valid derived label vectors, trial duration, availability time and unique (date, trial_id) acquisition. Two target coordinates per constant-target segment plus its onset index are the feedback payload, not one scalar correctness bit. Labels are derived using observed cursor positions and task targets, not directly measured intention. Each arm is charged its own actual prefix; the experiment also reports the deduplicated union across all arms. One broker reveal must not make later labels free to a smaller-budget arm.

Report inherited reference/source supervision separately and do not charge it afresh per assessment date as if newly acquired. It is still historical supervised information, not free unlabeled training. No new historical library is acquired or used. Source union metadata records 3,294 target-coordinate scalars and 165,736 derived label vectors; role-specific delivered counts differ because segments/repeated uses and source/reference overlap are logged separately.

The 20-query cap is a query budget, not a guaranteed scalar-label cap. Actual scalar/index/duration costs can vary. Plot score against both queries and realized payload; do not simulate an unseen affordable prefix by previewing target changes. Report counts separately on the 44-date common panel and all 53 scored dates. Do not impute the missing privileged first-block scalar/index costs.

## Complete comparison grid

| IDs | Fixed recipe | Paid assessment targets |
|---|---|---|
| F00/F01/F02/F05/F10/F20 | Full-neural residual ridge with inherited full source prior | Nested 0/1/2/5/10/20 prefixes |
| A00/A01/A02/A05/A10/A20 | Source-pretrained affine, exact A1 P03 recipe | Identical prefix for each k |
| L10/L20 | Exact legacy identity-prior affine, A1 P02 recipe | Same 10/20 prefixes; less additional source supervision is disclosed |
| Q20 | Exact source-pretrained output-quadratic P04 recipe | Same twenty trials, no extra neural features |
| U00 | Exact previous-completed-block neural centering, A1 P08 | No assessment targets |
| H01/H07/H12/H13 | Archived A1 rank-two10/full10/privilegedOLS/privilegedridge | Existing results only; no new fit or target reveal |

There are sixteen replay traces and four archival reference rows. This is one candidate family with a finite cost curve and mandatory controls, not an architecture search. F00 is the P06 source-only full-neural map. All new replay traces share the same future evaluation bins. H07/F10 must reproduce; H01 is contextual negative evidence. H12/H13 remain explicit privileged references, never matched-budget controls or theoretical upper bounds. No P13 refit or posthoc outlier removal.

## Scoring and uncertainty

Preserve A1's exact unit cursor-to-target direction and per-axis uniform R². Never normalize predictions before R²/MSE. Angular error normalizes the prediction separately; zero prediction gives 90 degrees. Average angular error within valid bins of a trial, then trials within date, then dates. Each date is one descriptive statistical unit.

**Primary future period is structural trials 101 onward**, exactly the A1 period, with no further updates by any trace. Query 20 finishes at trial 100, and training bins are never scored as future. F10 retains its original 50-trial washout; F20 has no equivalent washout. The common calendar period removes scoring-window confounding but does not isolate additional label quantity from recency/timing. The proposed intervention is the practical calibration schedule as a whole. Do not call it a pure sample-size experiment.

All six curve points use the same 44 dates and identical valid future bins. Also report whole-session prequential metrics on the fixed 52-date panel, including every pre-update prediction, actual delivered budgets and early costs. Short/empty sessions remain in complete access and per-date tables; missing scores require structural reasons. At least 30 paired future dates are required. Any unexpected change in the fixed panel or target sums compared with A1 makes the attempt unevaluable and stops rather than silently selecting a new panel.

Use the identical 10,000-resample, seed 0 paired IID date bootstrap and circular chronological block-five bootstrap, 95% percentile intervals. Apply the same sampled date indices to every contrast. Both methods must satisfy every registered bound. Date dependence and repeated DEV use make these descriptive intervals, not independent confirmatory inference. Diagnostic curve intervals are pointwise, not simultaneous assurances or a method-selection rule.

## Conjunctive primary acceptance and stopping rules

Retain every absolute threshold:

| Criterion for F20 | Requirement |
|---|---|
| Mean future date R² | ≥ 0.20 |
| Lower 95% mean R² bound, both methods | ≥ 0.10 |
| Median future R² | ≥ 0.20 |
| Positive future R² dates | ≥ 80% |
| Mean trial angular error | ≤ 60 degrees |
| Upper 95% angular bound, both methods | ≤ 75 degrees |
| Whole-session prequential mean R² lower bound, both methods | Strictly > 0 |
| Source-only causal inference p95 | < 1 ms/bin, 10,000 source bins after 1,000 warmup bins, full preprocessing and folded readout; source targets unused |
| Paired dates | ≥ 30, with exact registered panels preserved |

F20 must additionally gain ≥ 0.02 future R² over **each** A20, L20 and Q20, with strictly positive lower 95% paired bounds under both methods. This preserves the matched-control increment requirement. To justify doubling feedback, also require ≥ 0.02 versus F10 with strictly positive lower bounds under both methods. This is a new, explicit cost-justification criterion, not a relaxed replacement for the absolute floor. If F00, A00 or U00 meets all applicable absolute criteria, require the same increment over each qualifying zero-query baseline. A primary failure cannot be rescued by H13, a lower curve budget or a favorable subgroup.

Report harmful-trial share (excess per-valid-bin squared loss versus U00), worst date, all date losses, query/label cost and update latency. No abstention or clipping of adverse predictions is permitted. No uncertainty or correction-verification capability is asserted or tested here. The existing harm, coverage and calibration requirements remain unchanged and locked in the A1 protocol for any future separately approved verification study; an accurate decoder alone does not pass those gates.

Stop for owner review after the single attempt, regardless of pass/fail. Missing inputs, budget exhaustion, numerical failures, reproduction failure or insufficient scoring dates are reported without reconfiguration or retry. Preserve successful, failed, partial and superseded artifacts. No validation, evaluation, additional family, new source calibration, secondary experiment or hardware step follows automatically.

## Proposed resource budget and reproducibility

Approval would authorize a maximum **7,200 parent-plus-child CPU seconds**, one numerical thread, **1,000,000,000 new bytes**, no projection cache, no new runtime dependency and zero new dataset download bytes. Proposed allocations are 3,000 CPU seconds replay/latency, 1,000 artifact reconstruction/report, 1,600 engineering and 1,600 reserve. No scientific retry is funded. The reserve does not authorize another model or budget point.

Use one date at a time, shared full-neural paid-trial sufficient statistics and six coefficient snapshots. Do not store a 193-square Gram per all unqueried trials or duplicate it per curve point. Store the twenty actually paid query Grams (packed symmetric)/cross-products once, packed symmetric scoring-interval and common-future Grams, target moments, learned snapshots and per-trial scores. Retain complete future predictions for the six full-neural snapshots and targets for independent angles, subject to a preflight byte bound. Save the common future base outputs v so every affine/quadratic future angle can also be independently reconstructed without raw neural recordings. Store reference artifacts by hash instead of copying the A1 399 MB set. New retained artifacts allowance 700 MB, transient scratch 100 MB, engineering/reserve 200 MB; preserve failures and stop rather than deleting runs to stay under cap. The artifact-metadata estimate is 646,815,808 uncompressed bytes, including a 20 MB small-control/ledger margin; the earlier 600 MB allocation was rejected during proposal preparation and both estimates are retained. Verify exact implementation allocation from existing structural metadata before raw access; if worst-case retention exceeds allowance, return for amendment without starting.

Before any approved raw access: commit implementation, tests, exact allowed input hashes copied from the existing manifest, proposal hashes, seed, environment and attempt ledger. Verify exact source-model SHA and acceptance of checkpoint 2b85d5e/publication checkpoint bd234e5. One explicit attempt starts on the first allowed raw open, including a latency-only source read. No resume/retry flag. Source-only latency uses fixed initial full-neural coefficients; all feedback-update times are measured separately, as are I/O and peak resident memory. Source inference latency does not certify real-time feedback updates.

Required pre-data synthetic engineering tests: canonical versus folded inference; batch versus streaming centering/filtering; cumulative versus direct independent normal-equation solves; no-update equals C_s; F10/P07 numerical equivalence; correct prior under preconditioning; mean-trial weights and variance used once; frozen-prefix independence; future neural/target perturbation causality; broker/label isolation; blocked-role rejection before any filesystem access; empty/short/zero-valid sessions; hard budget and one-attempt guard. Synthetic tests validate plumbing, never real decoding performance.

Required independent artifact reconstruction: every stored learned update and R², complete future angular errors, payload prefix/union totals, scoring-bin identity, and archived H13 provenance. Assert F10/A10/L10/U00 reproduce A1 scores within 1e−8 and coefficient residuals within registered 1e−8 without retuning. Preserve all pre-2b85 result blobs and tags. Pass tests, lint, formatting, types, dependency checks and exact-revision CI. Deliver all per-date rows, both interval methods, failures, CPU/byte ledgers and a single gate.json verdict. No experiment runner is implemented or executed in this proposal.

## Proposal-only verification commands

`python scripts/check_gate3c_amendment2.py` validates the proposal hashes, accepted negative result, fixed grid and historical preservation without raw data. `python scripts/gate3c_a2_storage_estimate.py --output <new-file.json>` reproduces the metadata-only retention estimate. `python scripts/gate3c_a2_artifact_analysis.py --output <new-directory>` reproduces the coefficient/design diagnostics from archived A1 arrays; it fits no decoder and opens no recording. Existing output paths are rejected. These are not execution or approval commands.
