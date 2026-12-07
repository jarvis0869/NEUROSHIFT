# Gate 3C development results

Raw run: `results/v3/gate3c/20261207T015102Z_dev`. Analysis: `results/v3/gate3c_analysis/20261207T020547Z_artifact_analysis`.

Real PRI-T DEV recordings in offline replay; simulated end-of-trial target revelation. No counterfactual closed-loop or intention-awareness claim. Source-only settings were frozen before this development pass.

| Method / fixed schedule /10 queries | Mean R2 | Mean coverage | Mean harmful-trial share |
|---|---:|---:|---:|
| none | -0.125180 | 0.6252 | 0.1835 |
| selective | -0.100544 | 0.6730 | 0.1961 |
| random | -0.096071 | 0.6999 | 0.1949 |
| carry_all | -0.051294 | 0.8163 | 0.1452 |
| most_recent | -0.092296 | 0.6692 | 0.1787 |
| continual | -0.076356 | 0.7143 | 0.1592 |
| bias_only | -0.277523 | 0.4050 | 0.2183 |
| selective_no_verification | -0.057379 | 0.9907 | 0.3129 |

## Prespecified verdicts

- V3-1_detect: **failed or unevaluable**.
- V3-2_correct: **met on DEV**.
- V3-3_query_efficiency: **met on DEV**.
- V3-4_remember: **failed or unevaluable**.
- V3-5_verify: **failed or unevaluable**.
- V3-6_calibrate_DEV_indication: **failed or unevaluable**.

Full paired contrasts,10000-resample descriptive intervals, uncertainty by date, negative transfer and reconstruction checks are in `summary.json`. All share one source participant/reference; seeds are not independent subjects.

Published PRI-T superiority remains unevaluable because its retained reproduction uses different targets and scoring. The source-geometry HMM is a causal comparison variant. RMS-threshold timing remains unresolved.

Validation/evaluation and all online holdouts remain closed. Every failure is retained; development is not independent confirmation.
