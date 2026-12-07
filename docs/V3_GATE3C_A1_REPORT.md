# Gate 3C Amendment 1 primary results

Primary status: **failed**.
No secondary stage or protected recording was accessed. All findings are familiar one-participant DEV replay with simulated target feedback.

| Arm | Method | Mean future R2 | Median future R2 | Mean angular error | Whole-session mean R2 | Absolute floor |
|---|---|---:|---:|---:|---:|---|
| P01 | neural residual | -0.043427 | -0.023892 | 78.957 | -0.074025 | False |
| P02 | legacy affine | -0.051986 | -0.035286 | 81.500 | -0.086341 | False |
| P03 | source affine | -0.052108 | -0.035499 | 81.507 | -0.086531 | False |
| P04 | output quadratic | -0.051420 | -0.036784 | 81.499 | -0.087590 | False |
| P05 | neural residual static | -0.227588 | -0.202976 | 92.317 | -0.241905 | False |
| P06 | source full ridge static | -0.226024 | -0.195547 | 92.360 | -0.240063 | False |
| P07 | full neural ridge matched | 0.164430 | 0.148170 | 55.221 | 0.157887 | False |
| P08 | previous block mean | -0.227658 | -0.202474 | 92.351 | -0.241920 | False |
| P09 | no recalibration | -0.277979 | -0.242149 | 91.199 | -0.301558 | False |
| P10 | recorded velocity direction | -0.011668 | 0.047445 | 48.938 | 0.038531 | False |
| P11 | constant source direction | -1.177219 | -1.099451 | 92.916 | -1.148225 | False |
| P12 | first block supervised OLS | -0.962436 | 0.339762 | 49.119 | -1.289831 | False |
| P13 | first block supervised ridge | 0.233942 | 0.244251 | 50.477 | 0.270830 | True |
| P14 | causal PRI T variant | -3.249447 | -0.595676 | 101.234 | -4.088100 | False |

| Candidate minus control | Gain | IID 95% interval | Block-five 95% interval | Pass |
|---|---:|---|---|---|
| P01 minus P02 | 0.008559 | [-0.01292158527662809, 0.022708614887856565] | [-0.010079562587787591, 0.021638538667107802] | False |
| P01 minus P03 | 0.008681 | [-0.012788126719182736, 0.022854079926657795] | [-0.010013525344384277, 0.02180336502866891] | False |
| P01 minus P04 | 0.007993 | [-0.013789492340974655, 0.022261805035032462] | [-0.010220519713910265, 0.02012449208021408] | False |

## Recommendation

Do not add memory or verification complexity to this failed foundation. Review representation, source transfer and feedback headroom using these fixed controls before approving another algorithm.

## Interpretation and limits

The primary contains no memory, query-selection comparison or verifier. Those capabilities were not revalidated. Numerical ridge uniqueness and neural prediction do not establish correct human intention. No clinical or closed-loop intervention performance is claimed. Published PRI-T displacement scores remain non-comparable to these unit-direction scores. Fourteen primary arms include privileged references; they are not 14 searched architectures. All failed and empty dates remain recorded.

`independent_audit.json` reconstructs mean-trial updates, coefficient snapshots, sufficient-statistic R2 and complete candidate future angles. Reference-only baselines have aggregate-score verification and retained fit coefficients, not a second raw replay. `gate.json` contains all criteria and both bootstrap methods. Stop for owner review regardless of outcome.

## Primary failure analysis

There are 44 common future dates and 52 ten-query whole-session dates. All 55 registered dates were accessed; two lack structural scoring trials and remain unevaluable. Every primary arm used matching unit-direction targets and scoring bins. No outlier was removed.

| Prespecified diagnostic contrast | Mean future R2 difference | IID 95% | Block-five 95% |
|---|---:|---|---|
| P07_minus_P01 | 0.207857 | [0.15248259823727076, 0.2593631651942946] | [0.14252383389961462, 0.2636221338896596] |
| P07_minus_P03 | 0.216538 | [0.16077006876408143, 0.26758689162427707] | [0.14933380442841435, 0.27575881269283575] |
| P07_minus_P06 | 0.390454 | [0.3200484196048347, 0.45947991507217106] | [0.27136884018736085, 0.500925232334197] |
| P13_minus_P07 | 0.069512 | [0.02863774370271954, 0.10831012219696955] | [0.032746554934075564, 0.10522032682851094] |
| P13_minus_P12 | 1.196379 | [-0.08349309310873247, 3.725588741510864] | [-0.09216672820116992, 3.7231353529840336] |

The full-neural matched-feedback control achieves substantially better task prediction than the rank-two candidate at exactly the same paid trial IDs and source labels. This supports a limitation of the tested low-rank representation rather than a claim that no neural headroom exists. However, its mean and median R2 remain below 0.20, and its block-bootstrap mean lower bound is below 0.10. It is not a successful replacement selected after failure.

The privileged first-block ridge reference meets the absolute numerical floor, while the original OLS reference has a severe retained outlier. These fits have different label access and timing from the ten-query learners. They establish attainable task decoding under their privileged conditions, not that the same level is attainable with ten simulated queries or no feedback.

The worst OLS future date is 2018-11-28: R2 -54.890369; the fixed ridge counterpart on that date reaches 0.246882. Its OLS retained-spectrum condition is 286.782154. All data stay in the primary means. This suggests regularization/distribution sensitivity in that reference, not an identified physiological fault.

Candidate clipping fraction has median 0.000000 and maximum 0.001674 over scored sessions. Actual penalized condition maxima: {'P01': 102.34471685231574, 'P02': 24.163520821827003, 'P03': 24.163520821827003, 'P04': 181.01839603012502, 'P07': 7506.222749477068}. Independent coefficient/metric reconstruction passed, and no numerical-stage failure occurred. This is an observed algorithmic performance failure, not a failed invocation or a skipped test. The protocol's fixed rank, source PCA, clipping and penalties were never retuned.

Prediction RMS magnitudes are descriptive: a conditional mean of noisy unit-vector targets can optimally have norm below one, so a small norm alone does not prove gain bias or fix direction. Mean future RMS by model: {'P01': 0.37013737721097223, 'P02': 0.33489941814336066, 'P03': 0.3349216338891243, 'P04': 0.3381783806176425, 'P07': 0.7040942347085232}.

Across scored dates, actual delivered-query payload means were {'target_scalars': 31.39622641509434, 'target_change_indices': 15.69811320754717, 'derived_label_vectors': 1105.1509433962265}. The privileged first block supplied on average 12767.736 valid derived label vectors; its target-coordinate/change-index totals were not retained. This accounting limitation is disclosed and no raw replay/read was added to repair it. Current-query payloads are complete. Source supervision and inherited pretraining are separately logged; no memory library was acquired.

## Specific next-algorithm recommendation

Prioritize a separately approved **full-neural regularized residual readout**, the fixed P07 control, rather than additional memory or verifier complexity. Its formulation is yhat=v+xi C, with xi=[(x-mu)/D;1], a source-fitted C_s, and mean-trial ridge updates toward C_s. It can be folded into an effective 192-by-2 readout W_eff=W0+D^-1 C_weights and bias b_eff=C_intercept-mu^T D^-1 C_weights; inference remains a linear readout, while feedback updates use the larger 193-dimensional penalized system. This is a mathematical implementation option, not a new fit or benchmark executed here.

A next primary protocol should test whether explicitly budgeted early calibration and source-consistent regularization can close the remaining absolute-performance gap. Use identical causal query opportunities and target payloads, retain the current absolute/harm/calibration requirements, and do not select trials using unrevealed target directions. Do not claim the privileged baseline's scores as matched-budget evidence. This recommendation is development-informed and needs fresh approval before implementation or experimentation. The minimum additional feedback needed is not identified by this single-budget experiment. Neural prediction accuracy still cannot certify correct human intention, and offline replay cannot show the participant's response to deploying a different decoder.

## Mathematical and causal qualification

Without clipping, the tested residual model restricts neural readout directions to the span of the two accepted W0 columns and two frozen PCA columns, with an affine bias. It cannot in general recover a current-session map outside that fixed span. Clipping adds a particular bounded nonlinearity, not a learned task representation. The broader P07 model has more neural directions and a different function-space prior/regularization. Its matched-label advantage supports investigating that broader family; this comparison does not isolate extra feature information from regularization, and does not prove every two-dimensional representation must fail. The tested PCA axes were chosen by neural variance, not supervised decoding relevance.

The privileged ridge-minus-OLS mean difference is outlier-sensitive: both paired intervals include zero, despite fixing the extreme date. Do not claim uniform or statistically established superiority over OLS from the mean alone. The ridge reference meets the absolute level under its own privileged access; its extra labels and their early timing are confounded with algorithm differences relative to P07. Neither comparison identifies the minimum feedback requirement.

All novelty, autonomous-intention verification, clinical and counterfactual closed-loop claims remain unsupported. The recorded threshold RMS timing remains unresolved. Error variance under a fixed linear/noise model is not a probability that the participant's intention was correctly interpreted.

## Reproducibility and registered stop

Implementation freeze: `c83891b`. Source artifacts committed at `0ea4d89` before primary. Completed primary artifacts committed at `1fb2680`; independent report/reader at `f9cfa44`. All paths below are actual execution records:

- Source: `results/v3/gate3c_a1/20261207T153547Z_source`.
- Primary: `results/v3/gate3c_a1/20261207T153623Z_primary`.
- Primary analysis: `results/v3/gate3c_a1/20261207T154133Z_analysis`.
- Primary failure diagnostics: `results/v3/gate3c_a1/20261207T155102Z_primary_diagnostics`.

Independent reconstruction passed 4111 checks; maximum R2 discrepancy 1.0586e-13. These checks include complete candidate future angles and all saved learned-map updates; fixed references retain aggregate-score rather than a second raw-replay verification.


## Final engineering and resource evidence

The full local suite passed 222 tests with four existing skips. Lint, formatting, typing and dependency consistency passed. An additional invocation with a stale editable path failed before test collection; the declared isolated build repaired the local project installation without runtime dependency changes, and eight installed-project checks passed. Both failures and successful checks are retained under `results/v3/gate3c_a1/20261207T162011Z_final_engineering`. These engineering repairs did not rerun or alter scientific results.

Measured source-plus-primary CPU was 152.929175 seconds; artifact analyses used 6.794014. Conservatively charging the full 1600-second engineering reserve once gives 1759.723189 seconds, below 7200. Registered research artifacts occupy 398692755 bytes, below the 1 GB ceiling; no projection cache or new dataset exists. Git storage duplication is not represented as a second scientific artifact set. The byte and CPU ledgers describe their exact scope.

All 1122 pre-amendment result blobs, all three milestone tags and all execution-bound code/configuration files are unchanged. Final exact-revision CI and remote refs accompany the owner delivery. Main remains at the accepted publication checkpoint; this research stays on experimental/v2 pending review. Stop before any secondary experiment, protected data, new primary attempt or hardware work.

## Complete primary criterion audit

| Criterion | Observed | Required | Outcome |
|---|---|---|---|
| Mean future R² | -0.043427 | ≥ 0.20 | Failed |
| Lower mean R² bound | IID -0.075886; block-five -0.081140 | ≥ 0.10 under both | Failed |
| Median future R² | -0.023892 | ≥ 0.20 | Failed |
| Positive-date fraction | 0.363636 | ≥ 0.80 | Failed |
| Mean angular error | 78.957° | ≤ 60° | Failed |
| Upper angular bound | IID 81.222°; block-five 81.533° | ≤ 75° under both | Failed |
| Lower whole-session mean R² | IID -0.105973; block-five -0.100192 | > 0 under both | Failed |
| Gain over each matched control | See P02/P03/P04 contrasts above | ≥ 0.02 and positive lower bounds | Failed |
| Source inference p95 | 0.063335 ms | < 1 ms | Passed |

No fitted zero-current-feedback baseline met the absolute level, so the additional simplicity contrast was not triggered. P13 is a privileged supervised reference, not a zero-feedback or matched-budget learner. It also differs in training-time bin weighting and prior from P07; label quantity, timing, training distribution and regularization are not isolated by that contrast.
