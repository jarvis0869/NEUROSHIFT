# NeuroShift V2 headroom and identifiability protocol

Version 1, proposed 2026-12-04. Status: awaiting explicit owner approval. This is a prospective protocol for new analyses of already familiar development data, not a claim that those data are untouched. No V2 experiment has run.

The objective remains a decoder that detects, identifies, corrects, adapts, learns and verifies its own mistakes. The first investigation asks whether there is useful performance to recover, which mechanisms could recover it, and what evidence could reliably justify a correction. No existing architecture is presumed necessary.

## Current answers and the decision this study can make

Recoverable decoding performance beyond V1 is currently unknown. The V1 pooled label-informed reference underperforms U and is not a ceiling. The unexplained fraction of label variance cannot be called recoverable signal. The proposed headroom analysis will estimate performance attainable by specified model classes and specified label budgets; it cannot measure an unrestricted Bayes or intention ceiling from these recordings.

There is already limited evidence of improvement beyond U in V1: reaggregating the saved natural-stream Phase 5 rows gives source-trained output-gain improvements of 0.039046591 R² on S4 and 0.047901584 on S5. These familiar, assessment-informed comparisons also show harm under faults. They establish neither remaining total headroom nor independent generalisation, and the gain method remains a mandatory comparator rather than a selected V2 architecture. Source: `results/phase5/correction/20261204T195736Z_correction/rows.json`.

Genuine decoding-error identification from causal neural observations is not guaranteed. Under unrestricted changes in the neural-to-intention mapping it is not identifiable. Under stable, testable structural assumptions or error-related neural signals it may become possible. H5 rejects its tested estimator, not every estimator. A failed verifier in this protocol will reject that verifier under the tested conditions, not prove that neural-only verification is universally impossible.

Additional feedback is necessary when the permitted observation model leaves behaviorally different worlds indistinguishable. It need not mean extra hardware, dense velocity labels or a separate recording modality. Task outcomes, selections, sparse calibration anchors, or semantically annotated neural error activity may provide sufficient information. The amount depends on the ambiguity being resolved.

## Research and original sources

All sources below were checked on 2026-12-04 against the original paper, author manuscript, proceedings, publisher or indexed author abstract. They motivate comparisons; their published outcomes are not NeuroShift measurements.

| Source | Verified contribution | Consequence for this protocol |
|---|---|---|
| Degenhart et al., 2020, [publisher](https://www.nature.com/articles/s41551-020-0542-9), [author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC7822646/) | Low-dimensional manifold alignment stabilized online monkey BCI control under recording instabilities; stable channel relationships help anchor alignment. | Include factor-analysis/Procrustes alignment as a low-cost hypothesis. Require an explicit anchor assumption and compare with a stronger fixed decoder. Distribution matching alone need not resolve orientation. |
| Farshchian et al., ICLR 2019, [original paper](https://openreview.net/pdf?id=Hyx6Bi0qYm) | ADAN aligns representations using adversarial domain adaptation. The conference venue can now be verified directly. | An alternative model class if affine/linear alignment is insufficient. It is not required for the first CPU study. |
| Ma, Rizzoglio et al., 2023, [eLife](https://elifesciences.org/articles/84296) | ADAN, Cycle-GAN and Procrustes comparisons; preprocessing and decoder choice affect apparent alignment benefits. | Match preprocessing and readout capacity in alignment ablations. Audit smoothing and adaptation data access before calling a replication causal. |
| Karpowicz et al., 2025, [Nature Communications](https://www.nature.com/articles/s41467-025-59652-y) | NoMAD combines latent dynamics with unsupervised alignment and demonstrates longer-term monkey decoding stability. | Test linear dynamics and alignment separately before neural dynamics models. A published sequence encoder is not automatically a causal online decoder. |
| Ye et al., NeurIPS 2023, [proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fe51de4e7baf52e743b679e3bdba7905-Abstract-Conference.html) | NDT2 supports multi-context neural pretraining and adaptation to new decoding contexts. | A later representation/readout-capacity comparison, subject to compute and data approval. It does not supply independent proof that a decoder corrected its own output. |
| Wilson et al., online 2025, issue 2026, [Nature Biomedical Engineering](https://www.nature.com/articles/s41551-025-01536-z) | PRI-T uses inferred target structure for recalibration; distribution alignment can accumulate errors in long sequential use. | Compare task-informed recalibration when appropriate data exist. Distinguish task priors from neural-only evidence and assess sequential drift, not just pairs of sessions. |
| Wallace et al., 2023, [original author abstract](https://pubmed.ncbi.nlm.nih.gov/37567222/), DOI [10.1088/1741-2552/acef95](https://doi.org/10.1088/1741-2552/acef95) | Execution errors during finger BMI control were detected from motor-cortex signals; stopping improved task performance. Error semantics depended on target-directed behavior, and sensitivity was limited at low false-positive rate. | Neural error signals are possible in a feedback task. This does not establish an error-awareness signal in open-loop H1. Future replication must use appropriately annotated data. |
| Hyvarinen, Sasaki and Turner, 2019, [AISTATS](https://proceedings.mlr.press/v89/hyvarinen19a.html) | Nonlinear ICA identifiability can follow from specified temporal/auxiliary-variable assumptions. | State and stress-test identifying assumptions. Identifying latent components does not by itself assign their behavioral meaning. |
| Pei et al., 2021, [Neural Latents Benchmark proceedings](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/979d472a84804b9f647bc185a877a8b5-Abstract-round2.html) | Evaluates latent models with neural prediction and behavioral tasks. | Neural prediction is useful as a measurement target. It must be separately validated as a ranking signal for behavioral correction. |

No source establishes that the proposed six-module loop is the best architecture. Published offline reconstruction, alignment, online correction and closed-loop learning answer different questions.

## Data firewall and preregistration

The first approved milestone uses existing H1 held-in calibration S0 to S5 only. S0 to S2 supply initial training; S3 supplies method and hyperparameter selection. S4 and S5 are a locked retrospective assessment after selection. They were used in V1, so every result remains development evidence. For this assessment all common source models use S0 to S3; S4 labels do not enter the S5 decoder, selector or verifier. The old rolling-fold results remain comparators, not directly interchangeable scores.

Frozen V1 means its algorithm and hyperparameters, with coefficients fitted only on the allowed source sessions. Do not reuse the final `decoder.npz`, whose fit includes S4 and S5, as a V2 assessment decoder. Match every baseline's source data, channel allocation and scored bins.

S6 to S12, their raw files, their caches and private-split feedback are prohibited for development. Historical reserved artifacts remain readable only by the separate V1 audit. V2 modules must use an explicit allowlist of held-in session IDs and fail before loading any forbidden split. Do not copy or remove the original held-out cache. No FALCON submission is included.

Before execution, commit the approved protocol, full config, data-file hashes, channel split, seed list, split/bin manifest, target definition and a fixed list of allowed fits. Record the Git revision, clean state, complete installed package freeze and config hash for every run. Tests run on synthetic fixtures. Labels are evaluator/calibration inputs with explicit budgets, never reachable by a neural-only online API. A sentinel-label substitution test must leave its predictions unchanged.

No new dataset is acquired in this milestone. External confirmation requires a later approved manifest naming dataset, licence, access restrictions, participant/session allocation, storage estimate, compute budget and untouched assessment units. A new time slice of a familiar session is not an independent participant or a pristine confirmatory set. FALCON private feedback is excluded even as a method-selection shortcut.

## Common evaluation contract

Use causal preprocessing with fixed source-training statistics or explicitly logged past-only adaptation. An update at the end of a window affects the next window. Preserve filter and lag context at split boundaries; purge overlapping contexts. No centered smoothing, bidirectional encoder, whole-evaluation-file normalisation or future-informed key may enter an online method. Noncausal privileged comparisons are labelled separately.

The primary decoding outcome is session-level FALCON variance-weighted R² on eval-mask bins, paired against U on exactly the same bins. Also report per-axis R²/RMSE, equal-axis training-variance MSE, movement and rest strata, worst-session change, and cumulative error over time. Do not pool windows as independent subjects. Do not equate a training-variance MSE difference with a change in FALCON R².

For each fully evaluable window, define e(c,k) as the mean across its valid bins and output axes of squared prediction error divided by source-training output variance. A window is evaluable when at least half its bins are eval bins. Harm relative to U means e(c,k) minus e(U,k) exceeds 0.02. Report harmful-window share, mean and worst excess error, first-30-second loss and all abstentions. These are operational diagnostic thresholds, not biological constants.

Uncertainty on S4/S5 is descriptive: show each session, participant identity and moving-block bootstrap sensitivity with block lengths 10, 30 and 60 seconds. The primary descriptive interval uses 30-second blocks and 10,000 resamples with seed 0. The two sessions do not support participant-level significance. Hyperparameter selection uses only source/design data and blocked splits with a 10-second embargo. Confirmatory inference will cluster at the participant/session level as appropriate, with its sample size and power procedure frozen before acquisition or outcome inspection.

## C Natural correction and headroom

### Hypotheses

C0: a coordinate-consistent, label-informed same-session readout comparison exceeds U by at least 0.02 mean session R² on common evaluation bins in both retrospective assessment sessions. This would demonstrate useful headroom for that model/data regime, not a strict upper bound.

C1: an input-affine or latent-alignment correction with fixed readout recovers at least half of the best privileged-readout gain on common bins. This would favor an input-stabilization explanation. Failure with readout headroom favors readout or representation change instead.

C2: a frozen-label-free causal correction selected on S3 improves mean R² over U by at least 0.02, improves both S4 and S5, does not lower either by more than 0.005, and does not increase harmful-window share. These are pilot advancement criteria. They do not replace the backlog's requirement for new-session confirmation.

C3: a stronger source-only decoder matches or exceeds the adaptive candidate. If so, adaptation-specific claims fail even if decoding improves. A system that needs no online correction is an acceptable outcome.

### Comparisons and model classes

| Role | Prespecified comparisons | What it resolves |
|---|---|---|
| Mandatory baselines | Zero velocity, training-mean output, frozen V1 static and U, source-trained movement-conditioned scalar output gain, and coordinate-consistent few-shot ridge. | Establishes trivial, current and inexpensive supervised performance. Gain is trained with source labels and frozen; do not call that training label free. |
| Source-only capacity controls | Ridge with the frozen temporal features; reduced-rank/PLS readout; a linear state-space/Kalman decoder with causal filtering. | Separates decoder/model mismatch from shift correction. Do not use target-inference ReFIT without task information. |
| Privileged input-affine diagnostic | Source readout fixed; fit per-channel gain and offset, shared across lags, using explicitly permitted target-session labels. Shrink to identity. | Tests whether marginal input changes can recover performance within this constrained class. |
| Privileged latent diagnostic | Source factor/PCA representation and readout fixed; fit an orthogonal latent transform using target-session calibration labels. Constrain Q transpose Q = I; report optimisation failures. | Tests rotational alignment headroom under a stated representation. It is neither arbitrary readout refitting nor guaranteed globally optimal. |
| Privileged readout diagnostic | Fit a new regularised readout and intercept, with normalization/prior coefficients transformed consistently. Include the original decoder as a selectable calibration candidate. | Measures attainable readout improvement under matched evaluation and a finite label budget. |
| Privileged representation diagnostic | A reduced-rank or state-space model trained/calibrated with the same permitted labels. | Tests whether richer temporal denoising matters beyond input or readout adjustment. |

For each privileged family run two distinct evaluations. First, nested five-block same-session CV with a 10-second embargo and no evaluation-fold labels in fitting; future training blocks are allowed and explicitly mark this analysis noncausal. Second, chronological labelled-prefix calibration budgets of 10, 30 and 60 seconds, scored for all budgets and U only after the common 60-second cut. Within each target calibration fold, hyperparameters use calibration data only. Report scored-bin counts and an unavailable result when too few valid bins remain. The retrospective CV analysis may use target-session neural statistics inside training folds only; never use the evaluation fold to tune normalisation.

These are achievable supervised comparisons, not information-theoretic ceilings. Do not select the best family using S4/S5 and then quote its performance as a fresh test. Report the prespecified family table in full. In-sample fits may be shown only as overfitting diagnostics, never as recoverable performance estimates.

Privileged source-comparable readout and representation fits use mean squared training loss plus lambda times penalty; lambda is selected from {0.001, 0.01, 0.1} in calibration-only nested splits. Source reduced rank is selected from {5, 10, 20} on S3, capped by feature/output rank. V1 static and U keep their existing unnormalised ridge alpha and frozen settings. Report objective scaling and parameter counts so sample size does not silently change regularisation strength. No unconstrained search or new architecture family is added after assessment.

### How headroom determines the next algorithm

If input-affine headroom dominates, test a U extension estimating per-channel affine changes from stable anchors or regularised neural consistency. If latent rotation adds headroom, compare anchored factor alignment and causal covariance/dynamics alignment. If readout dominates, compare sparse supervised calibration and task-informed pseudo-labels before attempting a neural-only readout update. If source-only state-space decoding dominates, improve the decoder before adding a correction loop. If only richer representation helps, propose a separate compute-budgeted NoMAD/NDT2 comparison, with causal and capacity-matched ablations.

No deep model, adversarial aligner or new dependency is necessary for the first headroom diagnostic. A selected label-free pilot is implemented only after the headroom review gate approves its class. Existing V1 movement gain is a useful baseline, not a presumed correct correction.

### Success, failure and stopping rules

Report privileged gain and residual fraction removed on matching bins, including negative values. Do not interpret 1 minus V1 R² as a recoverable fraction. If no privileged family reaches the C0 threshold in both sessions, stop label-free correction development for these recordings and report the unresolved ceiling/model-power question. If label-informed gains exist but causal methods fail C2 or lose to C3, report that gap and stop the architecture-specific claim.

The first milestone ends after the headroom table and identifying-assumptions analysis. It does not automatically authorize a deep-model search, new data, or a new assessment round. Any later pilot gets one S4/S5 assessment, all variants remain visible, and any revision after seeing those outcomes is marked assessment-informed.

## F Error identifiability and independent verification

### Identifiability argument

Let H(t) be every neural observation available by t. Suppose two target-session worlds have identical distributions of H(t), but in one world the correct intention mapping is f and in the other it is a behaviorally different mapping g. A detector or selector using H(t) has the same output distribution in both worlds. It cannot reliably choose opposite correct answers in the two worlds. For equally likely binary worlds its minimax error cannot be below chance without another restriction or observation. This is a proposed mathematical argument to formalize and test, not a conclusion drawn from a failed classifier.

A concrete ambiguity is a latent change of coordinates together with a compensating neural observation model. Neural likelihood can be unchanged while the interpretation of latent axes as velocity changes. Even more simply, changing only an output readout need not alter the neural marginal model at all. Adding held-out channels does not automatically remove this ambiguity: they are another view of the same neural process, not ground truth intention.

Source-trained behavior-conditioned neural prediction supplies a semantic anchor only under an assumption that the relevant neural-to-behavior relationship stays valid after shift. Distinctive dynamics or stable channels can also constrain transformations, but those assumptions must be stated and challenged. A good likelihood score is not by itself proof of correct behavior.

### Falsifiable hypotheses

F0: a candidate-independent neural predictor assigns identical scores to candidates whose neural representation is unchanged, including an output-only rotation or gain change. This must hold as a unit-test invariant. If it fails, inspect score leakage or candidate-dependent inputs before any performance claim.

F1: a frozen behavior-conditioned held-out-channel verifier ranks the utility of prespecified candidate corrections with within-session Spearman at least 0.30 in both assessment sessions and AUROC at least 0.65 for beneficial versus harmful candidates, beyond movement-only and time/shift baselines. Neutral differences with absolute utility at most 0.02 training-variance units are reported separately. These are pilot thresholds; confirmation needs an independent cohort and intervals excluding zero association and chance discrimination.

F2: a score that passes F1 also supports a causal accept/reject policy with lower cumulative error than U, harmful-acceptance fraction at most 0.10, nonzero acceptance coverage at least 0.20, and no session loss greater than 0.005 R². Report coverage against all eligible decisions and harm against accepted nonneutral candidates. Ranking without useful decisions fails F2. If the finite set contains too few harmful or beneficial candidates for stable estimates, report F1/F2 as underpowered rather than passing them.

F3: after conditioning on target-energy strata, a causal score detects operational residual errors with AUROC at least 0.65 while the movement-only comparator is at most 0.55 in both sessions. This is the necessary confound check before describing a score as genuine decoding-error detection. Failure means error detection has not been demonstrated for that target.

### Candidates and neural verifier

Freeze candidates to static, U and U plus source-trained movement gain. Include deliberately wrong output scaling/rotation only as negative controls, separately reported; easily detecting an artificial corruption cannot satisfy a natural-correction hypothesis. Do not add candidates after examining assessment outcomes.

Use five deterministic disjoint channel partitions generated with seed 0, reserving one partition at a time for verification. Fit every candidate decoder on only the remaining channels, and match baselines to those same channels. Reserved-channel observations never enter decoder features, normalization updates, PCA fitting for the candidate, gain tables or candidate selection. Compare separately with the all-channel U reference to expose the performance cost of verification. Channel partitions are robustness checks, not independent sessions.

Compare three fixed scores: an intercept-only neural-rate model, a causal history-based neural predictor independent of candidate output, and a common source-trained predictor of reserved-channel activity conditioned on candidate output and permitted neural history. Use regularised linear Gaussian prediction on transformed rates as the initial model; calibrate its residual variance on design blocks. A count-likelihood extension requires a separate prespecified model check. Tune only the stated regularisation grid on S3; freeze a common verifier for all candidates. Its semantic anchor is source behavioral labels. Do not fit a separate verifier to make each candidate explain its own assessment data.

For a window, score the reserved observations under each candidate's output with all score parameters fixed before the window. At window end this score may select an update for the next window. It cannot retroactively justify that window's online choice. Source fit, model-selection blocks and assessment sessions remain disjoint. Comparing held-out neural likelihood across candidates is meaningful only if the score actually depends on their distinct outputs; the candidate-independent predictor is an explicit null control.

Independently evaluate true candidate utility on matching labels and bins, unavailable to the online policy. Also compare next-window utility and delayed verification, with the delay recorded. Retrospective best-candidate switching and label-informed acceptance supply nondeployable decision headroom. The score must beat always-U, always-reject, random selection with matched acceptance rate, movement-only logistic prediction and source-trained time/shift logistic prediction. Reproduce the original H5 estimator as a named historical baseline without tuning it on new outcomes.

### Targets and controls

Define error against recorded attempted kinematics; do not equate that target with user-perceived failure or downstream task success. Derive five target-energy strata from source/design labels only. Within each stratum freeze a cross-fitted 80th-percentile static error threshold. Evaluate those thresholds on S4/S5 without recomputing assessment quantiles. Report rest and moving strata separately. True energy enters evaluation and privileged diagnostics only, never a neural-only predictor.

Report AUROC, AUPRC and event prevalence, Brier score, ECE, risk/coverage, selective MSE, worst error and score-utility Spearman. Use label-conditional analyses to check speed confounding, and a neural movement predictor as the online baseline. Calibration can fail even when AUROC improves. For F1 the primary summary is the equal-weight mean of the five within-partition correlations in each session; report every partition as a sensitivity result. Both sessions must meet the threshold. Treat the behavior-conditioned verifier as the sole primary score; the two other neural scores are controls. Require at least 20 beneficial and 20 harmful nonneutral windows per session before evaluating F1/F2 discrimination criteria. Report ties and undefined correlations rather than coercing them to zero.

Use block-shuffled labels and mismatched-session pairings as negative controls, preserving temporal dependence as far as possible. Test output-only transformations that preserve neural fit, null updates, and delayed versions of scores. Verify that changing future spikes, future labels, verifier-channel data unavailable at the decision, or a later retrieval key cannot affect prior predictions. A single real-data correlation must not substitute for these leakage checks.

### Minimum additional information

| Ambiguity | Sufficient information under stated assumptions | What is not sufficient by itself |
|---|---|---|
| Which of two fixed corrections is better now | A reliable, causally available preference for that pair, or a validated independent loss proxy. A noiseless binary preference resolves that particular binary decision. | An undirected error flag that says both candidates are wrong, or their disagreement alone. |
| A scalar gain with a trusted origin | A nonzero calibration anchor with known intended scale, under an otherwise fixed noiseless scalar model. Noise requires repeated informative anchors. | Merely matching the output variance to an old session when intended movement statistics may change. |
| Output offset | Verified zero-intention/rest intervals or an independent position/task constraint, under an additive-offset model. | A rest classifier whose own neural-to-state relation may have shifted. |
| General affine map from a latent vector of dimension d | At least d plus one affinely independent noiseless paired latent/intention anchors identify a full affine map; noisy finite data need replication and persistent excitation. | A fixed number of seconds regardless of movement diversity, or neural likelihood without a behavioral anchor. |
| Rotation/permutation of latent meaning | Sufficient independent directional anchors, or a demonstrably stable observation/dynamics structure that removes the specific symmetry. | A symmetric latent distribution with no reference orientation. |
| Error awareness or task success | Appropriately annotated error-related neural activity, target/selection/outcome information, or feedback delivered before the next update. | Open-loop residuals interpreted as subjective mistakes without such annotations. |

There is no universal minimum feedback rate for an unrestricted drifting decoder. For a finite set of indistinguishable mechanisms the information must separate the competing classes; for a continuous readout it must constrain the relevant degrees of freedom. Sparse feedback may suffice when structure is stable. If assumptions fail, more or different information may be needed, not simply a more complex neural score.

Feedback-ablation experiments, including simulated noise and delay, are a later milestone. They must distinguish simulated feedback from observed human feedback and report performance versus information budget. Actual closed-loop causal benefit eventually requires intervention or randomized/interleaved evaluation with appropriate washout and co-adaptation accounting. Offline shadow agreement is insufficient. Hardware work remains deferred.

## Budget, integrity and review gates

The first approval would authorize only the C0/C1 privileged headroom diagnostics and F0 identifiability analysis/tests on allowed held-in data, plus the common evaluation harness. It would not authorize new data acquisition, paid compute, FALCON submission or the later C2/F1/F2/F3 pilots. The proposed first-milestone cap is two CPU-hours, one GB of new scratch artifacts, no new runtime dependencies and seeds {0, 1, 2} only for explicitly stochastic fits. Stop and report if that cap is reached; do not silently expand it. Every run, including errors, is kept in a new V2 run directory and logged with the same prominence.

Gate 1: present the full headroom table, model-class limitations, exact causality/identifiability tests, and a recommendation to stop, collect information, improve a fixed decoder or implement one justified correction family. Obtain owner review before moving to a pilot milestone. Architecture, cost, compliance and user-data decisions remain review decisions.

Gate 2: if separately approved, implement the one selected correction family and the fixed F1/F2/F3 comparisons. Limit selection to the frozen grids and design data. All outcomes are retained. After one assessment pass, stop. Iterative algorithmic improvements within an approved design budget may continue on design data; a new family, budget increase or assessment-informed revision requires a dated protocol amendment before execution.

Gate 3: independent confirmation requires an approved untouched dataset manifest and power plan. The backlog target of improvement on at least four of five new sessions is an effect-consistency criterion, not sufficient participant-level inference. Do not claim general self-correction from the two familiar H1 assessment sessions.

The machine-checkable first-milestone done condition is: all relevant tests, lint, formatting and type checks pass; no forbidden input is present in the read log; every prespecified headroom cell has an artifact or an explicit failure record; all metrics regenerate from those artifacts; every run identifies a clean code revision and full environment; and a review report is produced before any subsequent pilot. Acceptance of this document is not assumed. Await explicit approval before implementing or running V2 research.
