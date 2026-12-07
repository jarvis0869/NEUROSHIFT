# Gate 3C Amendment 1 primary results

Primary status: **failed**.
No secondary stage or protected recording was accessed. All findings are familiar one-participant DEV replay with simulated target feedback.

| Arm | Mean future R2 | Median future R2 | Mean angular error | Whole-session mean R2 | Absolute floor |
|---|---:|---:|---:|---:|---|
| P01 | -0.043427 | -0.023892 | 78.957 | -0.074025 | False |
| P02 | -0.051986 | -0.035286 | 81.500 | -0.086341 | False |
| P03 | -0.052108 | -0.035499 | 81.507 | -0.086531 | False |
| P04 | -0.051420 | -0.036784 | 81.499 | -0.087590 | False |
| P05 | -0.227588 | -0.202976 | 92.317 | -0.241905 | False |
| P06 | -0.226024 | -0.195547 | 92.360 | -0.240063 | False |
| P07 | 0.164430 | 0.148170 | 55.221 | 0.157887 | False |
| P08 | -0.227658 | -0.202474 | 92.351 | -0.241920 | False |
| P09 | -0.277979 | -0.242149 | 91.199 | -0.301558 | False |
| P10 | -0.011668 | 0.047445 | 48.938 | 0.038531 | False |
| P11 | -1.177219 | -1.099451 | 92.916 | -1.148225 | False |
| P12 | -0.962436 | 0.339762 | 49.119 | -1.289831 | False |
| P13 | 0.233942 | 0.244251 | 50.477 | 0.270830 | True |
| P14 | -3.249447 | -0.595676 | 101.234 | -4.088100 | False |

| Candidate minus control | Gain | IID95% interval | Block595% interval | Pass |
|---|---:|---|---|---|
| P01 minus P02 | 0.008559 | [-0.01292158527662809, 0.022708614887856565] | [-0.010079562587787591, 0.021638538667107802] | False |
| P01 minus P03 | 0.008681 | [-0.012788126719182736, 0.022854079926657795] | [-0.010013525344384277, 0.02180336502866891] | False |
| P01 minus P04 | 0.007993 | [-0.013789492340974655, 0.022261805035032462] | [-0.010220519713910265, 0.02012449208021408] | False |

## Recommendation

Do not add memory or verification complexity to this failed foundation. Review representation, source transfer and feedback headroom using these fixed controls before approving another algorithm.

## Interpretation and limits

The primary contains no memory, query-selection comparison or verifier. Those capabilities were not revalidated. Numerical ridge uniqueness and neural prediction do not establish correct human intention. No clinical or closed-loop intervention performance is claimed. Published PRI-T displacement scores remain non-comparable to these unit-direction scores. Fourteen primary arms include privileged references; they are not14 searched architectures. All failed and empty dates remain recorded.

`independent_audit.json` reconstructs mean-trial updates, coefficient snapshots, sufficient-statistic R2 and complete candidate future angles. Reference-only baselines have aggregate-score verification and retained fit coefficients, not a second raw replay. `gate.json` contains all criteria and both bootstrap methods. Stop for owner review regardless of outcome.

## Primary failure analysis

There are 44 common future dates and 52 ten-query whole-session dates. All 55 registered dates were accessed; two lack structural scoring trials and remain unevaluable. Every primary arm used matching unit-direction targets and scoring bins. No outlier was removed.

| Prespecified diagnostic contrast | Mean future R2 difference | IID95% | Block595% |
|---|---:|---|---|
| P07_minus_P01 | 0.207857 | [0.15248259823727076, 0.2593631651942946] | [0.14252383389961462, 0.2636221338896596] |
| P07_minus_P03 | 0.216538 | [0.16077006876408143, 0.26758689162427707] | [0.14933380442841435, 0.27575881269283575] |
| P07_minus_P06 | 0.390454 | [0.3200484196048347, 0.45947991507217106] | [0.27136884018736085, 0.500925232334197] |
| P13_minus_P07 | 0.069512 | [0.02863774370271954, 0.10831012219696955] | [0.032746554934075564, 0.10522032682851094] |
| P13_minus_P12 | 1.196379 | [-0.08349309310873247, 3.725588741510864] | [-0.09216672820116992, 3.7231353529840336] |

The full-neural matched-feedback control adds a large amount of task-prediction information beyond the rank-two candidate at exactly the same paid trial IDs and source labels. This supports a limitation of the tested low-rank representation rather than a claim that no neural headroom exists. However, its mean and median R2 remain below 0.20, and its block-bootstrap mean lower bound is below 0.10. It is not a successful replacement selected after failure.

The privileged first-block ridge reference meets the absolute numerical floor, while the original OLS reference has a severe retained outlier. These fits have different label access and timing from the ten-query learners. They establish attainable task decoding under their privileged conditions, not that the same level is attainable with ten simulated queries or no feedback.

The worst OLS future date is 2018-11-28: R2 -54.890369; the fixed ridge counterpart on that date reaches 0.246882. Its OLS retained-spectrum condition is 286.782154. All data stay in the primary means. This suggests regularization/distribution sensitivity in that reference, not an identified physiological fault.

Candidate clipping fraction has median 0.000000 and maximum 0.001674 over scored sessions. Actual penalized condition maxima: {'P01': 102.34471685231574, 'P02': 24.163520821827003, 'P03': 24.163520821827003, 'P04': 181.01839603012502, 'P07': 7506.222749477068}. Independent coefficient/metric reconstruction passed, and no numerical-stage failure occurred. This is an observed algorithmic performance failure, not a failed invocation or a skipped test. The protocol's fixed rank, source PCA, clipping and penalties were never retuned.

Prediction RMS magnitudes are descriptive: a conditional mean of noisy unit-vector targets can optimally have norm below one, so a small norm alone does not prove gain bias or fix direction. Mean future RMS by model: {'P01': 0.37013737721097223, 'P02': 0.33489941814336066, 'P03': 0.3349216338891243, 'P04': 0.3381783806176425, 'P07': 0.7040942347085232}.

Across scored dates, actual delivered-query payload means were {'target_scalars': 31.39622641509434, 'target_change_indices': 15.69811320754717, 'derived_label_vectors': 1105.1509433962265}. The privileged first block supplied on average 12767.736 valid derived label vectors; its target-coordinate/change-index totals were not retained. This accounting limitation is disclosed and no raw replay/read was added to repair it. Current-query payloads are complete. Source supervision and inherited pretraining are separately logged; no memory library was acquired.

## Specific next-algorithm recommendation

Prioritize a separately approved **full-neural regularized residual readout**, the fixed P07 control, rather than additional memory or verifier complexity. Its formulation is yhat=v+xi C, with xi=[(x-mu)/D;1], a source-fitted C_s, and mean-trial ridge updates toward C_s. It can be folded into an effective 192-by-2 readout W_eff=W0+D^-1 C_weights and bias b_eff=C_intercept-mu^T D^-1 C_weights; inference remains a linear readout, while feedback updates use the larger 193-dimensional penalized system. This is a mathematical implementation option, not a new fit or benchmark executed here.

A next primary protocol should test whether explicitly budgeted early calibration and source-consistent regularization can close the remaining absolute-performance gap. Use identical causal query opportunities and target payloads, retain the current absolute/harm/calibration requirements, and do not select trials using unrevealed target directions. Do not claim the privileged baseline's scores as matched-budget evidence. This recommendation is development-informed and needs fresh approval before implementation or experimentation. The minimum additional feedback needed is not identified by this single-budget experiment. Neural prediction accuracy still cannot certify correct human intention, and offline replay cannot show the participant's response to deploying a different decoder.
