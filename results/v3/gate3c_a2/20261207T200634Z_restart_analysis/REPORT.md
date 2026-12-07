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

All six budget points use the same44 dates and future trials101 onward. Whole-session results use the fixed52-date panel. The F10 washout is longer than F20; quantity and feedback recency are coupled. The curve is diagnostic and no smaller point can rescue a failed F20. H01/H07/H12/H13 are copied archival A1 results, not new fits; privileged H12/H13 are not information-matched.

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
