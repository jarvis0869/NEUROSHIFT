# Gate 3C Amendment 2 primary results

Primary F20 status: **passed**. All results are familiar one-participant DEV replay with simulated task-target feedback. No source fit, memory, verifier, detector or protected-recording access occurred.

| Arm | Mean future R² | Median R² | Positive dates | Angle degrees | Whole R² | Absolute floor |
|---|---:|---:|---:|---:|---:|---|
| F00 | -0.226024 | -0.195547 | 0.000 | 92.360 | -0.240063 | False |
| F01 | -0.090403 | -0.076699 | 0.227 | 77.108 | -0.101202 | False |
| F02 | 0.014602 | 0.044808 | 0.591 | 68.817 | 0.003033 | False |
| F05 | 0.111905 | 0.117649 | 0.773 | 59.421 | 0.104216 | False |
| F10 | 0.164430 | 0.148170 | 0.864 | 55.221 | 0.157887 | False |
| F20 | 0.252326 | 0.262461 | 0.932 | 50.008 | 0.217442 | True |
| A00 | -0.229807 | -0.200618 | 0.000 | 92.388 | -0.243415 | False |
| A01 | -0.524828 | -0.498356 | 0.000 | 89.236 | -0.507857 | False |
| A02 | -0.299153 | -0.274334 | 0.000 | 87.267 | -0.311542 | False |
| A05 | -0.126530 | -0.109816 | 0.136 | 84.559 | -0.151730 | False |
| A10 | -0.052108 | -0.035499 | 0.250 | 81.507 | -0.086531 | False |
| A20 | 0.005610 | 0.002618 | 0.545 | 77.682 | -0.045803 | False |
| L10 | -0.051986 | -0.035286 | 0.273 | 81.500 | -0.086341 | False |
| L20 | 0.005650 | 0.002675 | 0.545 | 77.677 | -0.045673 | False |
| Q20 | 0.007624 | 0.000894 | 0.523 | 77.453 | -0.046007 | False |
| U00 | -0.227658 | -0.202474 | 0.000 | 92.351 | -0.241920 | False |
| H01 | -0.043427 | -0.023892 | 0.364 | 78.957 | -0.074025 | False |
| H07 | 0.164430 | 0.148170 | 0.864 | 55.221 | 0.157887 | False |
| H12 | -0.962436 | 0.339762 | 0.864 | 49.119 | -1.289831 | False |
| H13 | 0.233942 | 0.244251 | 0.886 | 50.477 | 0.270830 | True |

| F20 minus control | Mean gain | IID 95% | Block-five 95% | Pass |
|---|---:|---|---|---|
| A20 | 0.246716 | [0.19249433567771806, 0.2944093146763388] | [0.17662047790146052, 0.3021720903151656] | True |
| L20 | 0.246676 | [0.1924490354602987, 0.2943515144721359] | [0.17658157628908236, 0.3021325165691905] | True |
| Q20 | 0.244702 | [0.19053199733107862, 0.29189819256037425] | [0.17547772804242898, 0.29926355238175306] | True |
| F10 | 0.087896 | [0.06579909665279965, 0.1121948258121706] | [0.0618995950793826, 0.11936852855526707] | True |

All six budget points use the same 44 dates and future trials 101 onward. Whole-session results use the fixed 52-date panel. The F10 washout is longer than F20; quantity and feedback recency are coupled. The curve is diagnostic and no smaller point can rescue a failed F20. H01/H07/H12/H13 are copied archival A1 results, not new fits; privileged H12/H13 are not information-matched.

| Full-neural budget | Mean target scalars | Mean change indices | Mean derived vectors | Mean materialized label bytes |
|---|---:|---:|---:|---:|
| 0 | 0.000 | 0.000 | 0.000 | 0.0 |
| 1 | 3.364 | 1.682 | 97.409 | 1656.0 |
| 2 | 6.364 | 3.182 | 218.955 | 3722.2 |
| 5 | 15.864 | 7.932 | 552.864 | 9398.7 |
| 10 | 31.318 | 15.659 | 1170.045 | 19900.8 |
| 20 | 60.864 | 30.432 | 2311.614 | 39327.6 |

Independent reconstruction passed 19824 checks; maximum R² difference 6.65579e-14, maximum coefficient difference 1.61238e-14. Complete future metrics and paid direction/validity digests were reconstructed; whole-session R² uses shared score-interval sufficient statistics. No second raw replay was performed.

Source-only folded inference p95 was 0.059335 ms/bin. Full-neural update timing: {'count': 1012, 'p50_ms': 3.0673125, 'p95_ms': 4.7037365, 'p99_ms': 7.172603629999997}. This includes solve/condition checks and folding; it does not certify hardware scheduling or real-time feedback deadlines. Condition maxima: {'full': 20312.556836832828, 'affine': 30.336067952774226, 'legacy': 30.336067952774226, 'quadratic': 181.01839603012502}. Full machine diagnostics are in numerical_latency.json.

Original absolute thresholds and both bootstrap methods remain conjunctive. Full intervals and every criterion are retained in gate.json. No outlier was removed, no penalty or prior was changed and no result is independent validation. Unit cursor-to-target prediction does not verify human intention. Published displacement scores are not comparable superiority evidence. No novelty, clinical or reliable autonomous-correction claim follows. Accurate decoding remains a prerequisite for the larger NeuroShift ambition, not its completion.

Stop for owner review regardless of verdict. Do not retune, add feedback budgets, access protected data or run another family.

## Complete primary criterion audit

| Criterion | Observed | Requirement |
|---|---|---|
| Mean future R² | 0.252326 | >=0.20 |
| Median future R² | 0.262461 | >=0.20 |
| Positive-date fraction | 0.931818 | >=0.80 |
| Mean trial angular error | 50.007697 | <=60 degrees |
| iid lower mean R² | 0.191351 | >=0.10 |
| iid upper angle bound | 52.707106 | <=75 degrees |
| iid lower whole-session R² | 0.170099 | >0 |
| block5 lower mean R² | 0.168295 | >=0.10 |
| block5 upper angle bound | 54.269710 | <=75 degrees |
| block5 lower whole-session R² | 0.157606 | >0 |
| Source-only inference p95 | 0.059335 ms/bin | <1 |
| Paired future dates | 44 | >=30, exact fixed panel |

All four matched/control cost-justification contrasts above passed the >=0.02 gain and strictly positive lower-bound requirements under both methods. No zero-query baseline met the absolute floor, so the extra simplicity contrast was not triggered. No threshold or model was changed.

## Full-neural learning-curve uncertainty

| Queries | Mean future R² | IID 95% | Block-five 95% | Median | Angle degrees |
|---|---:|---|---|---:|---:|
| 0 | -0.226024 | [-0.27277243938708606, -0.1857860201454394] | [-0.28320740708120534, -0.16565930536312676] | -0.195547 | 92.360 |
| 1 | -0.090403 | [-0.13973807858853002, -0.048491738043936604] | [-0.13117785981498845, -0.05419206166837445] | -0.076699 | 77.108 |
| 2 | 0.014602 | [-0.03379882694648907, 0.05667140729469678] | [-0.02384273988359684, 0.0560532274693098] | 0.044808 | 68.817 |
| 5 | 0.111905 | [0.05756072269588948, 0.1606764774994806] | [0.04653286140376583, 0.17329964279928145] | 0.117649 | 59.421 |
| 10 | 0.164430 | [0.11240051756519838, 0.21258664783987286] | [0.09391694983637269, 0.22808534972946726] | 0.148170 | 55.221 |
| 20 | 0.252326 | [0.19135101671616891, 0.3048540207695416] | [0.16829488057547115, 0.32388633762787156] | 0.262461 | 50.008 |

## Failure cases and interpretation

3 of 44 dates have nonpositive future R²; 3 dates worsen from ten to twenty queries. No date was removed. Worst future date: 2018-01-08, R² -0.408156. Every adverse date and harmful-trial share is in failure_analysis.json and the session table. No harmful-correction prevention or verification claim follows from the mean gain.

The primary passes its frozen engineering floor on familiar DEV, with simulated task-target feedback. All six points were prespecified; twenty is the passing registered primary, not an identified minimum sufficient or optimal feedback budget. Ten versus twenty also changes the recency of the last label before the common future period, so quantity and timing are not isolated. Repeated one-participant development data and block-five sensitivity intervals do not constitute independent validation.

The matched twenty-query full-neural model strongly exceeds the registered affine/output-only controls. These controls share targets, paid trials and source supervision, while their function-space priors differ; this does not prove every low-dimensional representation fails. Each full readout still maps to two outputs. The extra capacity concerns available neural input directions, not an assertion of 193-dimensional human intention. H13 is a privileged reference with different label amount, timing, objective and prior; its descriptive score is not a matched-budget comparison or minimum-feedback bound.

Supported capability is supervised within-session readout learning under this fixed offline replay. Genuine uncertainty recognition, autonomous mistake detection/identification, correction selection, prospective verification, independent validation and clinical/closed-loop performance remain unestablished. The original NeuroShift ambition remains intact. The next leading foundation is this frozen full-neural learner; any further study requires owner approval. No additional experiment or hardware step follows from this pass.

## Feedback, resource and preservation evidence

The restart uses 1012 unique paid trial reveals. The failed attempt adds 20 repeated deliveries, yielding 1032 executed deliveries and 1012 unique A2 (date,trial_id) records. Source supervision and historical A1 overlap are retained in cumulative_feedback_ledger.json; they are not free pretraining or newly acquired human confirmations. Compressed target-coordinate/onset payloads, materialized direction/validity arrays and observed cursor data are distinct costs. Every policy is charged its own prefix. Privileged scalar/index costs remain unknown.

Cumulative replay CPU is 89.749688 seconds and artifact-analysis CPU 17.849949; preserving the original engineering charge and charging the distinct restart contingency gives 3307.599637 seconds, below 7200. Retained A2 artifacts at this snapshot: 616929342 bytes, below 700 MB/1 GB. There is no projection cache, new dataset or runtime dependency. Batch peak RSS was 2590179328 bytes; this includes loaded recordings/features/evaluation arrays. The 193-row precision/information state is 301080 bytes, plus factorization/workspace. Batch RSS is not a streaming-hardware certification.

The original metadata failure and scientifically unevaluable partial run remain unchanged. Additive restart authorization de92230 preceded all restarted raw access; raw results were committed at 6612822 before independent analysis. First-date reproduction passed 504 checks with zero numerical array difference before the next recording. Every ten-query A1 prefix also reproduced within 1e-8. Source fitting, source-calibration recordings, all protected datasets, secondary experiments and hardware remain closed. Final engineering, exact-revision CI and SHA manifests accompany delivery.

Stop for owner review. No further automatic retry or experiment is authorized.
