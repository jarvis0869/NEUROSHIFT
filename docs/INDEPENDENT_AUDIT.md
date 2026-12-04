# NeuroShift independent audit

Audit date: 2026-12-04. Audited starting revision: `a5d2b411bd833808d5f9dad77d8063fabb832777`.

The five requested headline findings reproduce. They support short-horizon input adaptation and several negative findings. They do not establish an autonomous decoder that can identify, correct and independently verify natural errors. Recoverable performance beyond V1 remains unmeasured.

## Scope and evidence

The audit read AGENTS.md, HANDOVER.md, V2_RESEARCH_BACKLOG.md and ARTIFACT_MANIFEST.md in full, then inspected implementation, protocols, reports, tests and historical run provenance. BUILD_SPEC.md was absent; the owner explicitly approved using repository documents as the governing specification.

`python -m benchmarks.neurobench.audit_v1 --out <new-path-outside-results>` independently recomputes the final metrics from saved predictions and labels, the Phase 3 movement association from saved windows, attribution from saved probabilities, and H5 by reproducing its exact historical classifier on saved features. Memory comparisons are reaggregated from stored per-session and per-occurrence metrics. It does not load reserved raw data, train a new decoder, select a candidate, or run V2 research.

The adjacent `audits/2026-12-04/evidence.json` and `diagnostics.json` contain input SHA-256 hashes, rederived numbers and comparison checks. Archived final predictions and labels are float32, so comparisons with original float64 metrics allow a stated small quantisation tolerance. V1 results are compared byte-for-byte by Git blob hash with the baseline tag. The assertion count and checked-file count are machine generated in that evidence.

## Headline findings

| Finding | Independent result | Verdict and limit |
|---|---|---|
| U improves reserved S6 to S12 | Saved-prediction mean R²: static 0.120225538, U 0.179294358. Saved-row paired gain 0.059068820. All session gains positive. Exact two-sided sign p 0.015625; historical seeded percentile bootstrap CI [0.039318647, 0.082568945]. | Reproduced. These are correlated sessions from one participant, with documented prior exposure. The p value is conditional on the session-level sign-test assumptions, not participant-level population evidence. |
| Movement confounds error detection | Saved Phase 3 windows give Spearman(error, true energy) 0.985310, 0.970252, 0.963947 on design sessions, and 0.962360, 0.920517 on validation tails. True-energy diagnostic AUROC on validation is 0.984850 and 0.975568. | Reproduced from window arrays. This is variance-normalised kinematic energy, not an independently measured scalar movement speed or an online feature. |
| Unknown-fault identification fails | All 210 saved unseen crosstalk windows are classified as gain; unknown recall 0. Known macro-F1 0.906210841; known rejection 0.106499608. The saved confusion matrix is reproduced. | Reproduced for this injected fault distribution. The windows are correlated; 210 windows are not 210 independent failures or unseen mechanisms. |
| Adaptation utility prediction fails | Exact historical LOFO classifier AUROCs: f2 0.614540466, f3 0.644444444, f4 0.441426146, f5 0.468412943; 81 overlapping-horizon examples per fold. | Reproduced. Only two folds exceed the pre-registered threshold, so H5 fails. This is not a proof that all neural-only utility prediction is impossible. |
| Cross-session memory transfers negatively | Last-state first-10-second ΔR² versus cold U: S2 -0.134808354, S3 -0.225516531, S4 +0.038674411, S5 -0.106004868. Retrieved S4 Δ is -0.292643628, reproducing -0.436626143 versus cold -0.143982515. | Reproduced from stored scores. Last-state hurts three of four; retrieval hurts all four. Retrieval's first-two-second lookahead limits its interpretation as a causal online comparison. |

The final worst-session values also reproduce: static 0.079579402 and U 0.123060731. G and C4 remain below U in mean R². No headline numerical reversal was found.

## Discrepancies and qualifications

1. **A clean Git record sometimes omits the experiment itself.** Phase 3 records clean commit `061e55e`, but its experiment module is absent at that commit. Phase 4 similarly records clean `a36415b`, which does not contain the attribution module. Both buggy and fixed attribution runs have the same recorded revision. The old `git_state` excluded every untracked file, including source. Later commits preserve code, but the recorded clean revision alone cannot reconstruct these executions. Engineering now counts untracked code as dirty while ignoring only new result files, and refuses to inherit provenance from an unrelated ancestor repository when running an installed package. Historical metadata is preserved.

2. **Dirty runs are not exact snapshots.** Phase 6 and Phase 7 record modified correction code without storing the patch. Early synthetic runs have no commit, and several early real runs have modified source. The manifest's claim that each run records exact provenance is therefore too strong. A present commit hash is weaker evidence than an exact execution snapshot. Future experiments must start from committed code and record environment/config hashes; dirty research runs must not receive confirmatory status.

3. **Retrieval is noncausal at session start.** `phase6/learning.py:part_a` calculates `key = sp[:100].mean(0)`, selects a stored state, then replays from bin zero with that state. Predictions in the initial observation interval can depend on later observations. The last-state method does not use this key. Existing loop-level causality tests use a supplied warm state and therefore do not cover retrieval-state selection. Preserve these V1 outputs; V2 must cold-start until the key is available.

4. **Bias memory can change activation timing without reusing the stored correction value.** In `run_loop`, a recalled bias is assigned and then recomputed from the current rest buffer in the same iteration. With a nonempty rest buffer, the retrieved value never reaches a prediction. A synthetic diagnostic changing the remembered bias while keeping the trigger unchanged produces identical predictions. The recurring-bias result can support faster reactivation; it does not isolate benefit from learned parameter reuse. Dropout recall is additionally masked by current silence. A future comparison needs an earlier-trigger-only ablation.

5. **The release boundary is misstated.** For default persistence and release settings, the release action is recorded at the end of the ninth consecutive quiet window. Its first effect on predictions occurs in the tenth window. The old test checked only eight and ten quiet windows, so it could not establish an exact ten-window decision boundary. The test now includes nine. No V1 correction behavior was changed.

6. **Some rounded summaries are inaccurate.** H5 f2 is 0.614540466, not 0.62 to two decimal places. The Phase 2 minimum stored energy correlation is 0.934718615; the handover's 0.94 lower endpoint is approximate. Phase 2 retained summaries rather than the underlying error/energy pairs, so its exact original correlations cannot be independently recomputed from that run alone; Phase 3's full window artifacts corroborate the confound directly.

7. **G's harm advantage is closer to one percentage point.** Artifact shares are U 0.163503650 and G 0.153284672. The quoted 1.1 percentage points comes from subtracting rounded displayed percentages. This small descriptive difference and the development-to-reserved reversal do not establish useful gating.

8. **The pooled reference is not a ceiling.** Its final mean R² is 0.152871801, below U. Regularisation, coordinate choice and finite samples can make a label-informed comparison worse. It measures neither irreducible neural uncertainty nor recoverable headroom. Likewise, low within-session ridge CV does not demonstrate that no better decoder exists.

9. **The supervised normalisation baseline has a coordinate mismatch.** When `few_shot(..., refit_norm=True)` changes standardisation, it retains the old coefficient matrix as the ridge prior without transforming it. To preserve the old function, each channel's prior coefficient should scale by `std_new / std_old` for every lag, with a corresponding intercept adjustment for the mean change. This is a limitation of the V1 supervised comparator, not evidence against supervision. It is documented rather than changed in the preserved scientific path; V2 must include a coordinate-consistent supervised baseline.

10. **H1b does not identify a physical cause.** Static error minus pooled-reference error describes a difference between two decoders, not a counterfactual intervention on drift. The reference uses target-session labels and noncausal statistics explicitly. Calling the target correctable or shift-attributable requires additional assumptions. Its formulation after development is disclosed and remains exploratory.

11. **Removing a movement feature does not remove movement information.** The all-but-movement family still includes predicted energy, output peaks and neural population features. Its near-chance result is informative about that feature set, but is not a clean conditional-independence test. Dividing error by target energy also does not make the target independent of speed; near-rest denominator effects are substantial. Direction-specific error detection was not directly established by a dedicated direction-conditioned target.

12. **H5's negative result has a restricted population and model class.** Consecutive utility labels use heavily overlapping future horizons. LOFO trains a meta-model on later sessions when evaluating earlier ones, and later-fold decoder construction uses earlier-session labels. This is a retrospective development analysis, not a clean prospective test of online learning. It cannot prove an information-theoretic impossibility. The negative decision to drop the tested gate remains justified.

13. **Validation is spent.** Phase 5's repeated validation-informed revisions and the later phases inheriting them are exploratory. S4 and S5 cannot become fresh confirmatory sessions through a new split or seed. S6 to S12 had prior exposure and their final results are known. A different dataset split must be named and frozen before a new confirmatory claim.

14. **Metrics describe different objectives.** FALCON R² weights axes by evaluation variance. The error-event and harmful-window measures average errors divided by training variance across axes. These are different weightings and denominators. A 0.02 change in the latter is not a 0.02 change in FALCON R². RunningNorm's blended standard deviations are a tracking heuristic, not an exact pooled-variance estimator. The ridge objective and centred closed-form solver are mathematically consistent.

15. **Latency is narrower than the mission.** The stored per-bin timing measures filtering, features and frozen linear readout, not the full detection/attribution/memory/correction pipeline or normalisation updates. Report it as decoder inference latency on the recorded host. Submission equivalence is tested locally using a fallback interface; the evaluator image and closed-loop performance remain unverified as already disclosed.

16. **Access protection was incomplete.** Split and cache loaders checked held-out access, but direct `load_h1_file` did not. This is fixed before file access, with a regression test. The audit checkout exposes only held-in calibration files to real-data tests. The original held-out cache and raw files were neither loaded nor deleted.

17. **Installation and report edge cases were real failures.** Clean installation reproduced the undeclared matplotlib import failure and zero-baseline division warning. Warning-as-error verification then exposed an all-NaN time-to-benefit median. Packaging now declares matplotlib; nonpositive-baseline percentages are JSON null and displayed as n/a; no-benefit medians are n/a without warnings. Absolute paired statistics remain available. Stored V1 outputs are unchanged.

18. **There are policy and documentation inconsistencies.** The supplied instruction says proprietary software, while LICENSE and package metadata say MIT. No relicensing is inferred or performed. The handover's cloud no-remote statement does not describe the current Mac checkout, which has origin configured. The annotated baseline tag object and its target commit are different identifiers, not a history discrepancy: object `aa4379bf5568fa72a46b5918585c3c97c4899b5a`, commit `243b7cb5bb8c748290de1b06c1411d3a0303d528`. The original Mac environment's default Python symlink is broken; the fresh audit environments avoid changing it.

19. **Minor implementation descriptions need precision.** LinearDecoder has no `out_var` field; callers/reference objects supply training output variance. The spike-bin docstring describes right-closed bins, while `np.histogram` and the official comparison use left-closed bins except the final edge. The existing boundary test explicitly verifies actual behavior. Neither issue reverses the scientific metrics, but documentation is not a substitute for inspecting the executable path.

20. **Small benefits and retention claims have limited scope.** Recurring-bias memory mean window errors reproduce 1.638430692, 1.552486422, 1.531611943 versus memoryless 1.638430692, 1.612953459, 1.615502929. The claimed no dropout difference is approximate: the artifacts contain small numerical improvements. Replaying a single prior session with a fixed readout tests state reuse, not general absence of catastrophic forgetting under continual weight learning. Synthetic output bias, noise and dropout are not natural error labels.

## Engineering changes and verification

The changes are limited to dependency declaration, report edge cases, provenance, access guarding, regression coverage and CI checks. Existing scientific algorithms and all recorded V1 results remain in place. Matplotlib's reason and licence are recorded in DEPENDENCIES.md. Commit identity is configured locally and recorded in AGENTS.md; past attribution is preserved.

The original GitHub failure is [run 47420541820](https://github.com/jarvis0869/NEUROSHIFT/actions/runs/47420541820). Its failing plotting import and zero-baseline warning were independently reproduced. The post-fix verification record is linked from the delivery and includes command exit codes, logs, installed versions, smoke output paths, source checks and remote CI status.

The first pushed audit revision exposed an additional CI checkout issue in [run 47425894422](https://github.com/jarvis0869/NEUROSHIFT/actions/runs/47425894422): checkout's default shallow history omitted the baseline tag required by the artifact regression. The other tests passed. CI now fetches history and tags; the preservation test remains mandatory. This failed run is retained rather than bypassed.

The engineering reference was TracePilot's [CONTRIBUTING.md](https://github.com/jarvis0869/TracePilot/blob/main/CONTRIBUTING.md) and [CI workflow](https://github.com/jarvis0869/TracePilot/blob/main/.github/workflows/ci.yml), retrieved 2026-12-04: bug regressions, type checks, tests, a smoke benchmark, and no held-out threshold tuning. NeuroShift adds warning-as-error and dependency-consistency checks. A fully pinned dependency lock and broader Python-version matrix remain potential engineering improvements, not completed claims.

The official FALCON [evaluator](https://github.com/snel-repo/falcon-challenge/blob/main/falcon_challenge/evaluator.py) and [linear baseline](https://github.com/snel-repo/falcon-challenge/blob/main/decoder_demos/sklearn_decoder.py), retrieved 2026-12-04, corroborate variance-weighted R² averaged across sessions and per-file neural normalisation. Matching those conventions does not make a per-file noncausal reference deployable.

## Decision

Keep U as the supported V1 adaptation baseline. Do not promote the integrated architecture, memory mechanism, neural verifier or any alignment method to a V2 default on this evidence. First estimate held-in diagnostic headroom and test which assumptions or independent information can rank corrections. The separate V2 protocol is a proposal awaiting explicit owner approval; no new V2 experiments are authorised by this audit.
