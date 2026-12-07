# Gate 3C: relative task-decoding gains, failed autonomous verification

Status: completed approved DEV replay, stopped before independent validation/evaluation. Real PRI-T T5 recordings, offline replay, simulated revelation of completed-trial task targets. These are familiar development data from one participant, not a closed-loop intervention or a measurement of human intention.

The registered correction and query-efficiency criteria were met on DEV. Detection beyond movement, selective-memory specificity, verification with adequate coverage and interval calibration failed. Mean corrected R2 remains negative and mean task angular error is near85 degrees. The architecture is therefore not an established autonomous self-correcting decoder. The long-term objective remains detecting, identifying, correcting, adapting, learning and verifying mistakes.

## Execution and access

The existing Downloads ZIP was reused. Its complete tarball's prefix matches Claude's truncated SHA256; full ZIP/gzip checks pass. Only 61 allowlisted DEV recordings were extracted, totaling 262,315,125 MAT bytes. No dataset was downloaded. Original splits and all historical artifacts/tags remain intact. See [migration verification](V3_MIGRATION_VERIFICATION.md) for exact paths, 61 filenames, hashes, storage and original baseline limitations.

Implementation/configuration/data hashes were committed at `ad5ddd7` before source fitting. Source settings were committed at `07c9eab` before target-session replay. The successful restart ran committed implementation `b0c4595`: forgetting 1.0, identity strength 1, source interval factor 2, frozen source PCA/radius, registered seeds 0/1/2. Source occupies the first 6 dates; the remaining 55 DEV dates were accessed in chronological order. 53 had scoring trials and produced 2,279 cells. 2018-04-23 and 2018-06-25 contain no scoring trials after the mandatory calibration block and are explicitly unevaluable. 52 dates delivered 10 queries; 44 support the full 1–20-query common-future comparison. Below-budget fallback diagnostics are retained but excluded from registered 10-query comparisons.

Raw run: `results/v3/gate3c/20261207T015102Z_dev`. Registered analysis: `results/v3/gate3c_analysis/20261207T020547Z_artifact_analysis`. Independent extended audit: `results/v3/gate3c_analysis/20261207T020004Z_complete_audit`. Configurations: `configs/v3/gate3c.json`, `dev_data_manifest.json`, unchanged `splits.json`, additive `additional_online_holdouts.json`. All 11 online dates, VAL/EVAL, FALCON S6–S12 and private feedback remain closed.

## Registered verdicts

| Criterion | DEV result | Evidence |
|---|---|---|
| V3-1 Detect beyond movement | Failed | Variance minus movement AUROC: -0.059136 [-0.104826, -0.014792], n=52 |
| V3-2 Correct with 10 target queries | Met on DEV | R2 vs no recalibration: +0.201014 [+0.147470, +0.260838], n=52; vs previous-block mean: +0.141376 [+0.099030, +0.188047], n=52 |
| V3-3 Query efficiency | Met on DEV | Future-curve area vs fixed: +0.015383 [+0.000516, +0.031759], n=44; vs random: +0.017502 [+0.004502, +0.030994], n=44 |
| V3-4 Selective memory | Failed | Did not beat random at 0 queries or pooled memory at 0/5; all required controls must be beaten |
| V3-5 Verify without abstention | Failed | Harmful shadow proposals prevented increased, but minimum session correction coverage was 0.016988, below 0.8 |
| V3-6 Calibrate | Failed DEV indication | Joint-bin interval coverage range 0.704893–0.998825; required 0.85–0.95 in every eligible date |

The 10,000-resample paired bootstrap uses dates sharing one source reference and one participant. Seeds are averaged within date. Its intervals are descriptive and do not establish independent-person generalization; chronological dependence is not removed by resampling dates. The efficiency margin against fixed is small. No multiplicity-adjusted or independent-validation claim is made. The protocol's stop condition requiring V3-1 through V3-4 all to fail was not triggered, but owner review is still mandatory before 3D.

## Accuracy and harm at 10 fixed queries

Means and medians below use the same 52 eligible dates. Coverage is the fraction of trials with a nonidentity correction, not accuracy or confidence. Harm is excess trial MSE versus the immutable previous-block-mean base, divided by all trials. Different memory seeds are averaged within date.

| Memory/learning control | Mean R2 | Median date R2 | Mean correction coverage | Mean harmful-trial share |
|---|---:|---:|---:|---:|
| none | -0.125180 | -0.085334 | 0.625205 | 0.183524 |
| selective | -0.100544 | -0.069828 | 0.673049 | 0.196099 |
| random | -0.096071 | -0.087574 | 0.699942 | 0.194876 |
| carry_all | -0.051294 | -0.032111 | 0.816308 | 0.145151 |
| most_recent | -0.092296 | -0.060618 | 0.669209 | 0.178700 |
| continual | -0.076356 | -0.045248 | 0.714263 | 0.159230 |
| bias_only | -0.277523 | -0.258132 | 0.405035 | 0.218345 |
| selective_no_verification | -0.057379 | -0.040186 | 0.990679 | 0.312943 |

The primary corrected decoder's mean R2 remains negative. Improvement over a weak cross-date source decoder is not sufficient absolute decoding performance. There were 7 worse dates versus no recalibration and 8 versus previous-block mean. Worst paired gains were -0.123602 and -0.122577.

| Baseline on the same 52 dates | Mean R2 | Median R2 | Worst R2 |
|---|---:|---:|---:|
| recorded_velocity_direction | 0.038531 | 0.082903 | -1.207227 |
| no_recalibration | -0.301558 | -0.281203 | -1.025228 |
| previous_block_mean | -0.241920 | -0.240456 | -0.624942 |
| first_block_supervised_privileged | -1.289831 | 0.372250 | -82.267006 |
| pri_t_causal_geometry | -4.088100 | -0.715375 | -167.405664 |

The supervised first-block baseline has a severe 2018-11-28 outlier; its mean must not be treated as a reliable upper bound or used to claim superiority. Its fixed raw fit was independently reconstructed with neighboring dates, with discrepancies below 1e-8. The outlier is R2−82.267006, with retained-spectrum condition 286.78 versus 19.08 and 9.51 on the neighbors. This supports a numerical/distribution-sensitivity concern; it does not identify a physiological cause. No outlier was removed, model regularized, or threshold retuned. Typical supervised performance remains substantially stronger by the median. The source-geometry HMM is a causal comparison variant and also has extreme failure on that date. Its poor performance does not falsify the published PRI-T algorithm.

The original published reproduction used displacement targets and half-block scoring. New unit-direction R2 values cannot be compared directly with its stored 0.396 level. Published settings also overlap protected periods. Superiority to the published method remains unevaluable.

## Future performance and feedback efficiency

Each coefficient snapshot after k queries is frozen and scored on exactly the same later segment, after 100 eligible post-calibration trials. This tests future task prediction, not retrospective fit to the queried examples. Curve area is the normalized rectangular area, the mean gain over k=1..20. All feedback policies share opportunity times and select only among the preceding 5 completed trials. No final session length or unrevealed target enters selection.

| Information-matched contrast | Future-curve area difference, 95% descriptive interval |
|---|---|
| Information selection vs fixed | +0.019429 [+0.000430, +0.040514], n=44 |
| Information selection vs random | +0.016875 [+0.002258, +0.032003], n=44 |

This matches attainable prefixes by target-coordinate scalars 2..40; it is not an entropy-equivalence proof. Target-change indices and the number of derived labelled bins are also recorded. A revealed target can label many already observed cursor bins, which are not independent human confirmations. The direct query-count result also survives this coordinate-budget comparison on DEV.

| Selection schedule | Mean actual queries, cap 20 | Mean target-coordinate scalars | Mean derived label vectors | Dates delivering 20 |
|---|---:|---:|---:|---:|
| fixed | 19.094 | 58.151 | 2105.358 | 44 |
| random | 19.094 | 58.415 | 2176.447 | 44 |
| uncertainty | 19.094 | 59.698 | 2149.736 | 44 |

Historical library acquisition ranges from 60 to 579 queries before the current session. This is additional information, not free adaptation. Common-library controls use 10 queries per past eligible teacher session. Continual learning carries its separate 20-query-per-session history and is not information-matched to that library.

The RLS covariance is useful here as a design-information acquisition heuristic. It does not follow that it detects semantic mistakes: the error-risk comparison actually lost to movement. Its within-trial aggregate AUROC does not demonstrate advance warning of a future mistaken intention.

## Reusable knowledge and negative transfer

| Selective-minus-control future R2 | Paired mean and 95% descriptive interval |
|---|---|
| k0_vs_random | +0.049242 [-0.001285, +0.106113], n=44 |
| k0_vs_carry_all | -0.109028 [-0.152757, -0.060202], n=44 |
| k0_vs_none | +0.069030 [+0.022130, +0.125993], n=44 |
| k5_vs_random | +0.028898 [+0.001358, +0.057915], n=44 |
| k5_vs_carry_all | -0.046897 [-0.087254, -0.005273], n=44 |
| k5_vs_none | +0.046911 [+0.016349, +0.080468], n=44 |

Selective retrieval improves over reset in the 0/5-query future probes, but pooled evidence is better and the full specificity criterion fails. At 10 queries on whole sessions, selective-minus-reset is +0.024637 [-0.001337, +0.055307], n=52. Early first 5-trial MSE difference is -0.012972 [-0.043956, +0.020581], n=52; a positive MSE difference is harmful, so the bootstrap's generic `passes` flag for this diagnostic is not a benefit verdict. Mean early transfer is inconclusive and session-specific harm remains.

Actual correction matrices and covariances are loaded and saved; this is parameter reuse, not merely earlier triggering. Some retrieved teacher records can still represent identity/rollback states. The supplemental tables distinguish retrieval from nonidentity parameter loading. A neural mean/PCA key has not demonstrated reliable recognition of a recurring correctable cause. Do not ship selective retrieval as a proven capability.

## Verification and uncertainty

The next queried trial checks a shadow proposal against both the deployed decoder and immutable base, then the estimator learns from the newly arrived feedback. A harmful deployment can roll back and later recover. Preventing harmful shadow proposals on the checking trial is partly built into this rule; unqueried future harm and retained useful corrections are separate questions. Its mean harmful-proposal prevention contrast is +0.324786 [+0.273504, +0.376068], n=52, but minimum coverage 0.016988 fails the registered 0.8 floor. Lower harm accompanied by applying fewer corrections is not successful self-verification.

Calibration fails despite a source-frozen factor 2. The matrix inverse measures design information under a linear/noise assumption, not the chance that the decoder interpreted a person's intention correctly. The opposite-label invariance test gives identical covariance and different learned coefficients. See [mathematical analysis](V3_GATE3C_MATHEMATICS.md) for the observation-only ambiguity, full-rank feedback identification and why a single next-trial check cannot certify future benefit.

## Reproducibility, integrity and engineering

The independent audit passed 66802 checks and reconstructed 6320 profiles, maximum R2 error 3.33e-16. The registered report separately passed 44536 checks, including sampled raw-derived phi/target errors and all saved future curves. Direct raw reconstruction confirms the supervised outlier and two neighbors. Baseline scalars without saved predictions remain qualified; the original published scalar audit is not a new raw reproduction.

Downstream causality, unrevealed-label isolation, feedback availability, actual memory parameter reuse, covariance algebra, rollback and streaming/batch equivalence have automated tests. Unknown RMS-threshold estimation timing remains a preprocessing limitation. No task-error-related neural response, actual misunderstood intention or counterfactual closed-loop outcome is established.

Measured scientific-stage CPU across source, both failed invocations and the approved restart was 725.905346 seconds, below 7200. The run's measured research artifact footprint was 117849089 bytes, below 1 GB. Separate engineering/analysis timing and final total artifact sizes are retained in verification logs. No runtime dependency was added. Numerical libraries used one thread.

Per-bin latency includes all 192-channel filtering, previous-block normalization, frozen readout and affine output; 10,000 measured source bins after 1,000 warmups gave p50=0.019417 ms, p95=0.058419 ms, p99=0.102380 ms. Feedback updates, I/O and hardware scheduling are excluded. This is a local CPU benchmark, not a real-time hardware certification.

All failed/partial runs remain intact: relative-freeze-path invocation, empty-scoring-session replay, stale run-count test, empty-sample report and relative-path text report. The owner explicitly approved each experimental restart; artifact-only report repairs never reran predictions. All 1,505 earlier rows reproduced exactly after the empty-session repair. A latent label-validity skip condition was removed after verifying it was not exercised on any scored session. These are implementation failures/hardening repairs, not discarded negative algorithm results.

Final tests, Ruff, formatting, Mypy, dependency checks, synthetic smoke and exact-revision CI are recorded separately. Historical result blobs, split hashes, tags, configured identity and the absence of tracked raw data are machine-verified. Historical V1 issues remain attributed to their original implementation; the new path neither rewrites their artifacts nor silently changes their interpretation.

## Recommendation for owner review

Do not advance the full autonomous stack as established. The strongest next candidate is a **small feedback-anchored affine RLS learner with pooled reusable evidence and design-information query selection**, with reset/fixed/random controls retained. It combines mechanisms already inside the registered family, but choosing this combination after DEV is a new development-driven proposal, not validated superiority.

Use phi=[v_x,v_y, 1], Lambda=I+sum_q w_q Xq/sigma², eta=Theta 0+sum_q w_q Zq/sigma², Theta=Lambda⁻¹eta. Reuse historical evidence once, excluding the common identity prior. At each registered opportunity choose the completed trial maximizing tr(P−(P⁻¹+Xq/sigma²)⁻¹), with source-frozen settings and explicit target payload. Keep prospective verification as an ablation and research safeguard; do not label it reliable until accuracy, harm and per-session coverage all pass. Neural-key retrieval has not earned its additional complexity. Source-only decoding and calibration robustness remain limitations requiring a separately approved amendment before any new algorithm family or tuning.

Expected advantages are six output coefficients, closed-form updates, demonstrated DEV correction/query-efficiency potential and direct reuse of prior evidence. Limitations include reliance on revealed task targets in the successful arm, a weak frozen source decoder, loss outside the source readout span, uncalibrated semantic uncertainty, remaining harmful corrections and participant/dataset dependence. Pooled knowledge is generic evidence reuse, not demonstrated cause identification.

A proposed next validation must be frozen and approved before opening VAL: beat no/mean recalibration at 10 queries; beat fixed/random acquisition on the common future segment and matched payload; compare pooled against reset/random/selective at 0/5 queries; retain the original 0.8 coverage and 0.85–0.95 calibration criteria without weakening them; report every worst-session loss and historical acquisition cost. Failure on these controls rejects the corresponding capability, even if aggregate R2 improves. No VAL/EVAL/online-holdout or hardware run is authorized by this report.

The full learning cycle still needs an externally anchored task interpretation, reliable future harm verification and stronger absolute decoding. Stable neural dynamics alone cannot resolve semantic equivalence classes. Additional feedback may make task correction identifiable, but reliable autonomous interpretation of human intention remains unproven.

## Supplemental actual-learning and directional diagnostics

All values in this section are artifact-only descriptive analyses, not additional model fits or advancement criteria.

| Memory arm, seed 0 | Retrieved sessions | Nonidentity initial parameter loads | Total scored sessions |
|---|---:|---:|---:|
| none | 0 | 0 | 53 |
| selective | 52 | 31 | 53 |
| random | 52 | 33 | 53 |
| carry_all | 53 | 53 | 53 |
| most_recent | 53 | 35 | 53 |
| continual | 53 | 42 | 53 |

Selective retrieval therefore occurred more often than actual nonidentity knowledge reuse. Pooled evidence loaded nonidentity maps in every scored session. This supports generic parameter reuse while leaving context-specific retrieval unproven.

| Fixed-schedule future R2 at 10 queries | Dates | Mean future R2 |
|---|---:|---:|
| none | 44 | -0.094226 |
| selective | 44 | -0.072037 |
| random | 44 | -0.073134 |
| carry_all | 44 | -0.055964 |
| most_recent | 44 | -0.071491 |
| continual | 44 | -0.060142 |

Trial-averaged task angular error was 84.575014 degrees for selective and 85.101745 for reset. A negative R2 and an angular error near a right angle are poor absolute decoding, despite relative squared-error improvement. Gain stabilization can improve R2 without resolving intended direction; this experiment does not establish useful autonomous cursor control. Mean risk AUROC was 0.473279, versus 0.532415 for the source-frozen movement control.

The next proposed algorithm should not add memory complexity to compensate for a weak readout. A separately approved amendment could test a nested, regularized neural-residual extension at the same target payload: yhat=Theta^T[v; 1]+B^T z, where z is a source-frozen low-dimensional neural projection. Minimize queried-trial mean loss plus lambdaTheta||Theta-Theta 0||²+lambdaB||B||². B=0 recovers the current affine control; fixed source-only rank and regularization prevent a post-hoc representation search. Affine correction alone remains within the source readout span; this extension could recover information outside it, but that headroom is a hypothesis, not established by the unequal-feedback supervised baseline. Its falsifiable requirement is better future R2 than the best affine/pooling control at matched information, with no relaxation of harm, coverage or calibration criteria. Failure would favor the simpler affine learner. No such fit, amendment experiment, VAL access or new algorithm family has been run.

## Final engineering record and information accounting

`results/v3/takeover/20261207T022000Z_final_engineering` records 204 passing tests and four pre-existing skips, plus passing Ruff, formatting, Mypy, dependency checks and synthetic smoke. The skips cover unavailable H1 raw recordings and the optional slow synthetic check; no new scientific failure is skipped. Clean installation and the same checks are also exercised in GitHub Actions. Final exact-revision CI and local/remote synchronization evidence are supplied with the delivered verification JSON.

Source training labels are common supervised pretraining and are separate from current-session feedback budgets. The first-block supervised baseline has additional privileged target access. Historical library queries are also separate from source training. None of these labels is described as free human feedback.

The complete comparison CSV, feedback curves, all saved diagnostics, failed attempts and mathematical analysis are linked in the artifact manifest. The calibration figure in the extended audit shows all 53 stored diagnostics, including the nine-query fallback; the registered calibration verdict uses only the 52 eligible ten-query dates listed in the primary summary.

## Corrected bias-control information accounting

The original bias-only control recorded a constant target sequence when constructing residual sufficient statistics, understating feedback payload in all 53 scored dates. It reported a mean 38.188679 target-coordinate scalars at the actual delivered budget; independent reconstruction gives 58.150943, exactly the full fixed-schedule arm's payload. Query times, labels, fitted bias, decoding metrics and all primary criteria are unaffected. The original artifacts remain unchanged. `results/v3/gate3c_analysis/20261207T021853Z_control_audit/controls.json` records both original and corrected values, and the final implementation copies actual target-payload metadata.

The same audit independently reconstructed all 52 ten-query bias controls and all 52 no-verification controls, with maximum R2 discrepancy 1.7763568394002505e-15. This supplements the full-family reconstruction and resolves the omitted-control-snapshot verification limitation. It uses only saved sufficient statistics, event coefficients and source noise; no alternative fit, raw access or experiment rerun occurred.

## Zero-human-feedback control

The source-geometry HMM pseudo-label RLS arm used zero revealed target queries and up to 20 pseudo-label updates. On the same 52 primary dates, mean task R2 was -0.517313, median -0.484123. It did not solve the decoding problem. This is a negative result for this fixed inference variant, not evidence that every label-free method must fail or that human feedback is always mathematically necessary. Known task geometry, externally anchored dynamics or other identifying information could change that conclusion.

## Acquisition-mechanism limitation

The query score uses the frozen decoder's two output coordinates and covariance, rather than a richer independent neural-error observation. Its advantage could reflect movement excitation or design diversity. No movement-matched acquisition policy was registered, so the positive query-efficiency result does not establish information beyond movement for choosing feedback. A separately approved amendment should compare an output-energy/direction control at identical causal opportunities and payload before interpreting this as error awareness. This control has not been run.
