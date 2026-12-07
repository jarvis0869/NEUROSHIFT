# NeuroShift Gate 1 report

Raw execution: `results/v2/gate1/20261204T230238Z_C0_C1_F0`. Research code `bf39aa8a61d161685163bb81b6fd14677ea70c0a`. The approved model classes and data manifest were committed before execution.

## Scope and interpretation

These are real, open-loop H1 held-in recordings. S3 is design data; S4/S5 were already examined in V1 and remain retrospective development assessments. Results do not constitute independent participant-level validation or a FALCON submission. Privileged CV uses future calibration labels and is noncausal as a method; labelled-prefix results are scored only after the common 60-second cut. Source-only methods use no target labels. The displayed intervals are descriptive within-session moving-block bootstrap intervals, not population confidence guarantees.

The complete comparison contains 198 session/method/evaluation rows, of which 15 are explicitly unavailable. The expanded experiment contains 120 outer/prefix calibration cells. No unavailable cell is replaced by an unregistered fit.

## Retrospective five-block headroom

| Method | S4 R² / ΔU / 95% paired Δ interval | S5 R² / ΔU / 95% paired Δ interval |
|---|---|---|
| zero | -0.0001 / -0.2544 / [-0.2834, -0.2348] | -0.0001 / -0.2454 / [-0.2675, -0.2312] |
| source_mean | -0.0000 / -0.2544 / [-0.2834, -0.2348] | -0.0000 / -0.2454 / [-0.2676, -0.2312] |
| ridge_static | 0.1868 / -0.0676 / [-0.0772, -0.0570] | 0.1914 / -0.0539 / [-0.0651, -0.0456] |
| U | 0.2543 / +0.0000 / [+0.0000, +0.0000] | 0.2453 / +0.0000 / [+0.0000, +0.0000] |
| output_gain_U | 0.2855 / +0.0311 / [+0.0153, +0.0620] | 0.2741 / +0.0288 / [+0.0129, +0.0519] |
| latent_PCA10_static | -0.0574 / -0.3118 / [-0.3343, -0.2799] | -0.1317 / -0.3770 / [-0.4109, -0.3316] |
| latent_PCA10_U | 0.0306 / -0.2238 / [-0.2396, -0.1911] | 0.0423 / -0.2030 / [-0.2104, -0.1765] |
| reduced_rank_static | -0.4139 / -0.6682 / [-0.7563, -0.5249] | -0.0584 / -0.3037 / [-0.3562, -0.2306] |
| kalman_static | -33.6379 / -33.8922 / [-39.7481, -26.2530] | -18.1552 / -18.4005 / [-25.0124, -12.0419] |
| kalman_U | -5.4224 / -5.6768 / [-6.6122, -4.2203] | -6.8023 / -7.0476 / [-7.6910, -5.1011] |
| privileged_affine | 0.2639 / +0.0096 / [-0.0087, +0.0447] | 0.2424 / -0.0029 / [-0.0267, +0.0384] |
| privileged_rotation | 0.0371 / -0.2172 / [-0.2350, -0.1873] | 0.0512 / -0.1941 / [-0.2120, -0.1789] |
| privileged_readout | 0.1868 / -0.0676 / [-0.0772, -0.0570] | 0.0712 / -0.1741 / [-0.2355, -0.0758] |
| privileged_representation | 0.0347 / -0.2197 / [-0.2673, -0.1389] | 0.0669 / -0.1784 / [-0.2413, -0.0889] |
| privileged_kalman | -13.2627 / -13.5170 / [-17.5881, -8.5388] | -6.0953 / -6.3406 / [-7.0234, -5.1262] |

## Labelled prefix 10 seconds

All methods below are scored after the same 60-second cut. The budget is available calibration time, not labels consumed by source-only baselines.

| Method | S4 R² / ΔU / 95% paired Δ interval | S5 R² / ΔU / 95% paired Δ interval |
|---|---|---|
| zero | -0.0001 / -0.2609 / [-0.2865, -0.2388] | -0.0002 / -0.2508 / [-0.2729, -0.2300] |
| source_mean | -0.0001 / -0.2609 / [-0.2866, -0.2387] | -0.0002 / -0.2508 / [-0.2730, -0.2300] |
| ridge_static | 0.1946 / -0.0662 / [-0.0777, -0.0561] | 0.1970 / -0.0537 / [-0.0665, -0.0438] |
| U | 0.2608 / +0.0000 / [+0.0000, +0.0000] | 0.2506 / +0.0000 / [+0.0000, +0.0000] |
| output_gain_U | 0.3005 / +0.0396 / [+0.0197, +0.0636] | 0.2824 / +0.0317 / [+0.0102, +0.0525] |
| latent_PCA10_static | -0.0444 / -0.3052 / [-0.3352, -0.2759] | -0.0979 / -0.3485 / [-0.3872, -0.3235] |
| latent_PCA10_U | 0.0441 / -0.2167 / [-0.2400, -0.1890] | 0.0585 / -0.1921 / [-0.2099, -0.1777] |
| reduced_rank_static | -0.3423 / -0.6031 / [-0.6952, -0.5075] | -0.0223 / -0.2729 / [-0.3345, -0.2212] |
| kalman_static | -35.3351 / -35.5959 / [-41.6775, -28.5052] | -12.9904 / -13.2410 / [-16.4404, -10.8865] |
| kalman_U | -4.3393 / -4.6002 / [-5.3848, -4.0643] | -5.6595 / -5.9101 / [-7.0201, -4.9927] |
| privileged_affine | unavailable: insufficient inner folds after the committed 10-second embargo | unavailable: insufficient inner folds after the committed 10-second embargo |
| privileged_rotation | unavailable: insufficient inner folds after the committed 10-second embargo | unavailable: insufficient inner folds after the committed 10-second embargo |
| privileged_readout | unavailable: insufficient inner folds after the committed 10-second embargo | unavailable: insufficient inner folds after the committed 10-second embargo |
| privileged_representation | unavailable: insufficient inner folds after the committed 10-second embargo | unavailable: insufficient inner folds after the committed 10-second embargo |
| privileged_kalman | unavailable: insufficient inner folds after the committed 10-second embargo | unavailable: insufficient inner folds after the committed 10-second embargo |
| fewshot_fixed_norm | -0.0395 / -0.3003 / [-0.3294, -0.2751] | 0.0170 / -0.2336 / [-0.2675, -0.2078] |
| fewshot_coordinate_norm | -0.0284 / -0.2892 / [-0.3174, -0.2649] | 0.0153 / -0.2353 / [-0.2693, -0.2093] |

## Labelled prefix 30 seconds

All methods below are scored after the same 60-second cut. The budget is available calibration time, not labels consumed by source-only baselines.

| Method | S4 R² / ΔU / 95% paired Δ interval | S5 R² / ΔU / 95% paired Δ interval |
|---|---|---|
| zero | -0.0001 / -0.2609 / [-0.2865, -0.2388] | -0.0002 / -0.2508 / [-0.2729, -0.2300] |
| source_mean | -0.0001 / -0.2609 / [-0.2866, -0.2387] | -0.0002 / -0.2508 / [-0.2730, -0.2300] |
| ridge_static | 0.1946 / -0.0662 / [-0.0777, -0.0561] | 0.1970 / -0.0537 / [-0.0665, -0.0438] |
| U | 0.2608 / +0.0000 / [+0.0000, +0.0000] | 0.2506 / +0.0000 / [+0.0000, +0.0000] |
| output_gain_U | 0.3005 / +0.0396 / [+0.0197, +0.0636] | 0.2824 / +0.0317 / [+0.0102, +0.0525] |
| latent_PCA10_static | -0.0444 / -0.3052 / [-0.3352, -0.2759] | -0.0979 / -0.3485 / [-0.3872, -0.3235] |
| latent_PCA10_U | 0.0441 / -0.2167 / [-0.2400, -0.1890] | 0.0585 / -0.1921 / [-0.2099, -0.1777] |
| reduced_rank_static | -0.3423 / -0.6031 / [-0.6952, -0.5075] | -0.0223 / -0.2729 / [-0.3345, -0.2212] |
| kalman_static | -35.3351 / -35.5959 / [-41.6775, -28.5052] | -12.9904 / -13.2410 / [-16.4404, -10.8865] |
| kalman_U | -4.3393 / -4.6002 / [-5.3848, -4.0643] | -5.6595 / -5.9101 / [-7.0201, -4.9927] |
| privileged_affine | 0.2231 / -0.0378 / [-0.0468, -0.0301] | 0.2271 / -0.0235 / [-0.0312, -0.0175] |
| privileged_rotation | 0.0118 / -0.2490 / [-0.2805, -0.2184] | 0.0013 / -0.2493 / [-0.2761, -0.2286] |
| privileged_readout | 0.1946 / -0.0662 / [-0.0777, -0.0561] | 0.0228 / -0.2278 / [-0.2779, -0.1845] |
| privileged_representation | -0.2474 / -0.5082 / [-0.5601, -0.4593] | -0.3879 / -0.6385 / [-0.7295, -0.5658] |
| privileged_kalman | -2.1556 / -2.4164 / [-2.6810, -2.1765] | -5.2448 / -5.4954 / [-6.4586, -4.6966] |
| fewshot_fixed_norm | 0.2253 / -0.0355 / [-0.0431, -0.0286] | 0.2036 / -0.0470 / [-0.0555, -0.0404] |
| fewshot_coordinate_norm | 0.2297 / -0.0311 / [-0.0391, -0.0242] | 0.2037 / -0.0469 / [-0.0555, -0.0402] |

## Labelled prefix 60 seconds

All methods below are scored after the same 60-second cut. The budget is available calibration time, not labels consumed by source-only baselines.

| Method | S4 R² / ΔU / 95% paired Δ interval | S5 R² / ΔU / 95% paired Δ interval |
|---|---|---|
| zero | -0.0001 / -0.2609 / [-0.2865, -0.2388] | -0.0002 / -0.2508 / [-0.2729, -0.2300] |
| source_mean | -0.0001 / -0.2609 / [-0.2866, -0.2387] | -0.0002 / -0.2508 / [-0.2730, -0.2300] |
| ridge_static | 0.1946 / -0.0662 / [-0.0777, -0.0561] | 0.1970 / -0.0537 / [-0.0665, -0.0438] |
| U | 0.2608 / +0.0000 / [+0.0000, +0.0000] | 0.2506 / +0.0000 / [+0.0000, +0.0000] |
| output_gain_U | 0.3005 / +0.0396 / [+0.0197, +0.0636] | 0.2824 / +0.0317 / [+0.0102, +0.0525] |
| latent_PCA10_static | -0.0444 / -0.3052 / [-0.3352, -0.2759] | -0.0979 / -0.3485 / [-0.3872, -0.3235] |
| latent_PCA10_U | 0.0441 / -0.2167 / [-0.2400, -0.1890] | 0.0585 / -0.1921 / [-0.2099, -0.1777] |
| reduced_rank_static | -0.3423 / -0.6031 / [-0.6952, -0.5075] | -0.0223 / -0.2729 / [-0.3345, -0.2212] |
| kalman_static | -35.3351 / -35.5959 / [-41.6775, -28.5052] | -12.9904 / -13.2410 / [-16.4404, -10.8865] |
| kalman_U | -4.3393 / -4.6002 / [-5.3848, -4.0643] | -5.6595 / -5.9101 / [-7.0201, -4.9927] |
| privileged_affine | 0.2602 / -0.0007 / [-0.0140, +0.0165] | 0.2315 / -0.0191 / [-0.0274, -0.0127] |
| privileged_rotation | 0.0306 / -0.2302 / [-0.2622, -0.1981] | 0.0077 / -0.2430 / [-0.2692, -0.2243] |
| privileged_readout | 0.1946 / -0.0662 / [-0.0777, -0.0561] | 0.1970 / -0.0537 / [-0.0665, -0.0438] |
| privileged_representation | -0.0954 / -0.3562 / [-0.4206, -0.2831] | -0.0402 / -0.2909 / [-0.3659, -0.2287] |
| privileged_kalman | -11.5772 / -11.8381 / [-13.9404, -9.5983] | -10.6297 / -10.8803 / [-12.2354, -9.5080] |
| fewshot_fixed_norm | 0.2396 / -0.0212 / [-0.0298, -0.0126] | 0.2337 / -0.0169 / [-0.0253, -0.0106] |
| fewshot_coordinate_norm | 0.2393 / -0.0216 / [-0.0301, -0.0138] | 0.2325 / -0.0182 / [-0.0263, -0.0119] |

## Design results

| Method | S3 R² / ΔU / 95% paired Δ interval |
|---|---|
| zero | -0.0000 / -0.2284 / [-0.2507, -0.2085] |
| source_mean | -0.0001 / -0.2285 / [-0.2509, -0.2085] |
| ridge_static | 0.1959 / -0.0325 / [-0.0410, -0.0264] |
| U | 0.2284 / +0.0000 / [+0.0000, +0.0000] |
| output_gain_U | 0.2716 / +0.0431 / [+0.0191, +0.0724] |
| latent_PCA10_static | -0.0611 / -0.2895 / [-0.3280, -0.2519] |
| latent_PCA10_U | 0.0231 / -0.2054 / [-0.2275, -0.1805] |
| reduced_rank_static | -0.0579 / -0.2863 / [-0.3434, -0.2111] |
| kalman_static | -30.2235 / -30.4519 / [-38.3848, -23.3248] |
| kalman_U | -4.8425 / -5.0710 / [-5.7290, -3.7304] |
| privileged_affine | 0.2323 / +0.0039 / [-0.0182, +0.0273] |
| privileged_rotation | 0.0339 / -0.1945 / [-0.2230, -0.1727] |
| privileged_readout | 0.1959 / -0.0325 / [-0.0410, -0.0264] |
| privileged_representation | 0.0160 / -0.2125 / [-0.2638, -0.1399] |
| privileged_kalman | -7.2153 / -7.4437 / [-8.6982, -6.4016] |

### Design prefix 10 seconds

| Method | S3 R² / ΔU / 95% paired Δ interval |
|---|---|
| zero | -0.0000 / -0.2318 / [-0.2562, -0.2084] |
| source_mean | -0.0001 / -0.2319 / [-0.2563, -0.2085] |
| ridge_static | 0.1980 / -0.0338 / [-0.0432, -0.0268] |
| U | 0.2318 / +0.0000 / [+0.0000, +0.0000] |
| output_gain_U | 0.2786 / +0.0468 / [+0.0192, +0.0723] |
| latent_PCA10_static | -0.0448 / -0.2766 / [-0.3157, -0.2382] |
| latent_PCA10_U | 0.0367 / -0.1951 / [-0.2179, -0.1722] |
| reduced_rank_static | -0.0440 / -0.2758 / [-0.3456, -0.2043] |
| kalman_static | -26.7135 / -26.9453 / [-34.5425, -21.0399] |
| kalman_U | -3.9515 / -4.1833 / [-4.6550, -3.6414] |
| privileged_affine | unavailable: insufficient inner folds after the committed 10-second embargo |
| privileged_rotation | unavailable: insufficient inner folds after the committed 10-second embargo |
| privileged_readout | unavailable: insufficient inner folds after the committed 10-second embargo |
| privileged_representation | unavailable: insufficient inner folds after the committed 10-second embargo |
| privileged_kalman | unavailable: insufficient inner folds after the committed 10-second embargo |
| fewshot_fixed_norm | 0.1294 / -0.1025 / [-0.1193, -0.0865] |
| fewshot_coordinate_norm | 0.1286 / -0.1032 / [-0.1201, -0.0880] |

### Design prefix 30 seconds

| Method | S3 R² / ΔU / 95% paired Δ interval |
|---|---|
| zero | -0.0000 / -0.2318 / [-0.2562, -0.2084] |
| source_mean | -0.0001 / -0.2319 / [-0.2563, -0.2085] |
| ridge_static | 0.1980 / -0.0338 / [-0.0432, -0.0268] |
| U | 0.2318 / +0.0000 / [+0.0000, +0.0000] |
| output_gain_U | 0.2786 / +0.0468 / [+0.0192, +0.0723] |
| latent_PCA10_static | -0.0448 / -0.2766 / [-0.3157, -0.2382] |
| latent_PCA10_U | 0.0367 / -0.1951 / [-0.2179, -0.1722] |
| reduced_rank_static | -0.0440 / -0.2758 / [-0.3456, -0.2043] |
| kalman_static | -26.7135 / -26.9453 / [-34.5425, -21.0399] |
| kalman_U | -3.9515 / -4.1833 / [-4.6550, -3.6414] |
| privileged_affine | 0.1236 / -0.1082 / [-0.1369, -0.0821] |
| privileged_rotation | 0.0250 / -0.2068 / [-0.2323, -0.1804] |
| privileged_readout | 0.1980 / -0.0338 / [-0.0432, -0.0268] |
| privileged_representation | -0.0669 / -0.2988 / [-0.3417, -0.2509] |
| privileged_kalman | -4.4509 / -4.6828 / [-5.3475, -4.0695] |
| fewshot_fixed_norm | 0.2129 / -0.0190 / [-0.0293, -0.0101] |
| fewshot_coordinate_norm | 0.2120 / -0.0199 / [-0.0301, -0.0116] |

### Design prefix 60 seconds

| Method | S3 R² / ΔU / 95% paired Δ interval |
|---|---|
| zero | -0.0000 / -0.2318 / [-0.2562, -0.2084] |
| source_mean | -0.0001 / -0.2319 / [-0.2563, -0.2085] |
| ridge_static | 0.1980 / -0.0338 / [-0.0432, -0.0268] |
| U | 0.2318 / +0.0000 / [+0.0000, +0.0000] |
| output_gain_U | 0.2786 / +0.0468 / [+0.0192, +0.0723] |
| latent_PCA10_static | -0.0448 / -0.2766 / [-0.3157, -0.2382] |
| latent_PCA10_U | 0.0367 / -0.1951 / [-0.2179, -0.1722] |
| reduced_rank_static | -0.0440 / -0.2758 / [-0.3456, -0.2043] |
| kalman_static | -26.7135 / -26.9453 / [-34.5425, -21.0399] |
| kalman_U | -3.9515 / -4.1833 / [-4.6550, -3.6414] |
| privileged_affine | 0.2338 / +0.0020 / [-0.0116, +0.0138] |
| privileged_rotation | 0.0249 / -0.2069 / [-0.2325, -0.1810] |
| privileged_readout | 0.1980 / -0.0338 / [-0.0432, -0.0268] |
| privileged_representation | -0.2436 / -0.4754 / [-0.5602, -0.4028] |
| privileged_kalman | -4.3655 / -4.5973 / [-5.5584, -3.8271] |
| fewshot_fixed_norm | 0.2134 / -0.0184 / [-0.0317, -0.0080] |
| fewshot_coordinate_norm | 0.2164 / -0.0154 / [-0.0277, -0.0053] |

## Criteria and mechanism attribution

- CV / 0 seconds: C0 readout improvement at least 0.02 in both sessions = **False**. C1 affine = None; C1 rotation = None.
- prefix / 10 seconds: C0 readout improvement at least 0.02 in both sessions = **False**. C1 affine = None; C1 rotation = None.
- prefix / 30 seconds: C0 readout improvement at least 0.02 in both sessions = **False**. C1 affine = None; C1 rotation = None.
- prefix / 60 seconds: C0 readout improvement at least 0.02 in both sessions = **False**. C1 affine = None; C1 rotation = None.

The largest observed mean ΔU among this finite CV comparison is `output_gain_U` (+0.0300). This is a descriptive comparison for choosing a Gate 2 hypothesis, not a newly confirmed winner. Consult `criteria.json` for per-session headroom fractions and `metrics.json` for each method's gain over its own source model. A latent representation's baseline gain must not be attributed to its rotation step.

The static affine and rotation classes operate in fixed source coordinates, preventing target evaluation-fold statistics from entering offline calibration. They do not contain all trajectories of time-varying U. An unsuccessful class therefore does not establish a universal ceiling. Reduced-rank controls test a linear supervised representation; they do not rule out richer nonlinear representations. The Kalman model is a causal, linear, fixed-dimensional state-space comparison, not a test of every possible neural-dynamics decoder.

## Uncertainty, harm and operational limits

The main tables use paired 30-second blocks and 10,000 seeded draws. `metrics.json` also contains 10- and 60-second block sensitivity, per-axis R² and RMSE, first-30-second loss where scoreable, movement/rest losses, harmful-window fractions and worst excess error. All methods are compared against U on matching bins. Equal-axis training-variance MSE is different from FALCON variance-weighted R². Source mean/variance, masks and exact predictions are saved. No near-rest relative-error denominator is used.

The 10-second prefix has no trainable inner calibration fold after a 10-second embargo. Its privileged cells are unavailable under the protocol; fixed-setting few-shot comparators still run. Other unavailable cells also retain their fit counts and reasons. A small labelled prefix with a high-dimensional readout is heavily prior-dependent.

Rotation optimisation records 63 final starts; 21 did not satisfy the optimiser's convergence criterion. These fits are retained and their finite predictions reported. No claim of a globally optimal rotation or a certified rotational upper bound is made.

## Failure diagnosis

The reduced-rank and fixed-latent source controls selected the largest permitted regularisation value on S3. The registered grid did not establish a strong source baseline for those classes; its boundary optimum is a limitation, not proof that representations cannot help. The registered grid is not widened after assessment.

Kalman errors are large. Saved state/filter eigenvalues and prediction bias/scale diagnostics are retained in model_diagnostics.json and metrics.json. The independent scalar Riccati test checks the gain algebra, and component causality tests check future isolation. Numerical stability alone cannot certify the neural observation model, temporal assumptions or behavioral interpretation. These negative comparisons reject only this fixed state-space formulation and calibration regime.

The unchanged source decoder is often selected instead of an overfitted recalibration. The privileged finite classes are not nested around the full time-varying U trajectory. Failure to beat U therefore leaves recoverable headroom unresolved, especially because the separately prespecified source output-gain baseline does improve on U. C0 fails under its operational rule; a headroom-oracle failure is not an information-theoretic ceiling.

## Output gain and the audit findings

Historical V1 output-gain gains of about +0.039 and +0.048 R² remain familiar assessment-informed evidence. Their training folds and tail scoring differ from this study. The new `output_gain_U` baseline uses source-only, session-out gain training and appears in every matching-bin table; historical numbers are not calibration targets or independent validation. Gain can amplify errors under shift, so an offline benefit does not supply its own verification signal.

Noncausal retrieval, overwritten recalled bias and the exact release boundary are investigated using retained synthetic engineering tests, not new memory experiments. The coordinate-consistent supervised comparator fixes a representation error without altering V1 results. The separate mathematical analysis distinguishes these implementation failures from identifiability limits.

## F0 and information requirements

The real-recording F0 check passes = **True** across 10 session/channel partitions. The committed synthetic test suite reports 17 tests. Neural scores are invariant to output-only candidate changes and prior predictions are invariant to later observations. The mathematical analysis supplies exact counterexamples for rotational/signed dynamics ambiguity and rank-deficient stable anchors, and sufficient-rank affine feedback examples.

No candidate-utility correlation, error AUROC, acceptance policy or feedback learning curve was evaluated. Those would be F1/F2/F3 or later feedback experiments. A high neural likelihood is not evidence that human intention has been interpreted correctly. Additional information is needed whenever the permitted observation model leaves competing intentions indistinguishable. Under stated model assumptions, stable full-rank anchors or sufficiently informative semantic feedback can remove the ambiguity.

## Reproducibility and failures

The interrupted first run is preserved alongside the replacement run. Its omitted unchanged-source readout candidate was an implementation error; it was corrected before a new run without adding a family or tuning on assessment outcomes. Total recorded raw-experiment CPU is 376.553 seconds. Analysis CPU is recorded separately in `analysis_resources.json`; the configured overall ceiling is 7200 CPU seconds. All raw run resource records and the one-GB artifact cap are retained.

The read log contains only the allowlisted held-in files. Code, configuration hashes, full package freeze, input hashes, fitted models, optimizer statuses, predictions and calibration selections are stored. Every successful, unavailable and superseded comparison remains visible. No V1 artifact, baseline tag or historical attribution was changed.

## Gate 2 review

Gate 2 must select one justified mechanism from the per-session tables and keep a stronger fixed-decoder comparator. The accompanying recommendation specifies the mathematical update, identifying assumptions and a falsifiable pilot. It remains a proposal: no Gate 2 implementation or experiment is authorised by these results.

## Gain benefit and harm on the same bins

| Session | Whole-session ΔR² | Harmful windows relative to U | Worst normalised window excess |
|---|---|---|---|
| S4 | +0.031132 | 38.14% | 1.909440 |
| S5 | +0.028825 | 23.33% | 1.257436 |

Positive aggregate gain does not establish safe correction. S4's ten-second-block sensitivity interval includes zero even when the primary longer-block interval is positive. These are dependent observations from familiar sessions.

# Gate 2 recommendation pending approval

Do not advance the present alignment, full-readout or Kalman candidates, and do not ship ungated output gain. The operational C0 criterion was not met. C1's recovery fraction is not evaluable without positive readout headroom in both sessions. The protocol therefore stops further label-free correction development on these recordings at this gate.

The strongest defensible mechanism to investigate next is **low-dimensional output-amplitude correction with an explicit semantic verification signal**. Its motivation is the already-prespecified source-trained gain baseline, not the poorly performing complex controls. Aggregate improvement is accompanied by many harmful windows, so it is evidence of correction opportunity rather than a deployable self-verification mechanism.

## Required protocol amendment before a pilot

The registered supervised reference did not behave as a useful ceiling. The source reduced-rank/latent controls selected a boundary value in the allowed regularisation grid, and their assessment performance was weak. The static-coordinate privileged classes also do not contain time-varying U. Before inferring that little recoverable signal remains, a separately approved amendment should define a nested reference around U, permit an appropriately scaled source-selected regularisation grid, and explicitly retain the no-change candidate. No wider grid or U-plus-readout variant was run after seeing these results.

A causal labelled-prefix reference is the cleanest initial repair: fit only on the permitted prefix, form its features from past-only U states, and score every method after the same cut. Future assessment observations cannot enter its prefix calibration. For a readout change, solve mean squared error plus lambda times the squared deviation from the current readout; zero change must remain an available candidate. This is a proposed amendment, not a reinterpretation of the completed comparisons.

## Proposed correction and architecture

Keep the frozen source decoder and causal U path as the stable reference. Let p_move(t) be the source-trained neural movement probability, j(t) its fixed bin, and g_j the source-trained scalar gain. Consider

    y_hat_rho(t) = [1 + rho * (g_j(t) - 1)] * y_hat_U(t),  rho in {0, 1/4, 1/2, 3/4, 1}.

Caps and any rate limit must be selected and frozen using source/design data only. The rho = 0 candidate is exactly U. A scalar nonnegative gain preserves direction, so this mechanism cannot fix direction errors, remapping, unknown faults or every failure of a decoder.

Use four explicit components: causal features and U, a small bounded candidate set, a delayed semantic-evidence interface, and a shadow accept/retain/rollback controller. The semantic interface may receive permitted calibration anchors, task outcomes or reliable preferences for candidates. It must log what information was available and when. A candidate-independent neural likelihood is excluded as a sole acceptance signal by F0. A behavior-conditioned neural verifier remains an F1 hypothesis and cannot be promoted merely because it predicts held-out channels.

With paired intention/calibration anchors z, candidate utility can be estimated from differences in a pre-stated loss on matching observations. Select a candidate only when a conservative estimate of benefit exceeds a design-frozen margin; otherwise retain U. The accepted candidate affects later windows only. Maintain an immutable reference and log every proposal, rejection, acceptance and rollback. No new episodic memory should be added until the earlier-trigger-only and actual-parameter-reuse mechanisms are distinguishable.

This architecture is smaller than a freely adapting readout and has an explicit no-change option. It tests a correction beyond input normalisation. It does not presume that the intended six-capability architecture must contain these exact modules.

## Expected advantages and limitations

A small gain family has lower calibration dimensionality, makes an explicit source-observed amplitude bias testable, and permits direct comparison with a known strong baseline. It may require less semantic information than an unrestricted readout. These are hypotheses, not measured benefits of the proposed controller.

Movement probability is not an error detector. Gain can amplify noise, false movement and output bias. Independent labels or task structure may be delayed, noisy or unavailable; a single error flag may not rank competing corrections. Verification on recorded trajectories does not establish closed-loop causal benefit under user co-adaptation. Real intention and real task success remain distinct from recorded attempted-kinematic labels.

## Falsifiable pilot criteria

A future approved pilot should retain the existing C2/F1/F2 criteria: matched-bin mean gain over U of at least 0.02 R² in both familiar assessment sessions, no session loss beyond 0.005, no increase in the prespecified harmful-window share, utility Spearman at least 0.30 and AUROC at least 0.65 where both classes have adequate support, harmful acceptance at most 0.10, and acceptance coverage at least 0.20. Report every failed criterion. The current ungated gain baseline does not establish these safety conditions.

All candidate/cap/threshold choices must be locked on design data, never tuned on S4/S5. Those sessions are spent and can support only assessment-informed engineering evidence. Independent generalisation requires separately approved untouched data and a power plan. If feedback is simulated by revealing H1 labels, name it simulated feedback, record the information budget and delay, and do not call it real self-verification. New dataset acquisition and hardware work are not included.

Reject this pilot if its verification signal is invariant to behaviorally different candidates, if it remains a movement-only proxy after conditioning checks, if improvements require unavailable future information, or if acceptable aggregate accuracy still conceals unacceptable harm. Under those outcomes the next step is more informative feedback or a different justified model, not more modules.

No Gate 2 implementation, feedback experiment, new hyperparameter search or dataset acquisition has begun. Approval of a concrete amendment is required before proceeding.



## Additional finite-model limits and validation

Cayley parameterisation searches proper rotations with determinant positive one. It does not cover reflections, and finite parameters cannot reach an exact negative-one eigenvalue. Together with the iteration/convergence limits and weak fixed PCA baseline, this means the reported rotation failure cannot reject the full orthogonal-alignment class. This limitation is recorded rather than addressed by an assessment-informed expansion of the fit list.

The raw run retains its original synthetic F0 test record. Expanded post-run engineering tests independently check every prediction component's causality, the scalar Riccati gain, known reduced-rank recovery, bootstrap masking and primary-metric equivalence. They do not fit another H1 candidate. Their final logs and artifact-verification checks are kept in the validation record.

### Source-trained gain table

These values are fitted from source-only session-out predictions. They attenuate output at low movement probability and amplify it at high probability. They are not error probabilities or an online utility estimate.

| Movement probability interval | Frozen output multiplier |
|---|---|
| [0.0, 0.2] | 0.114904 |
| [0.2, 0.4] | 0.443275 |
| [0.4, 0.6] | 0.869472 |
| [0.6, 0.8] | 1.290998 |
| [0.8, 1.0] | 2.013537 |

### Mechanism of the gain improvement

The source table is the least-squares amplitude correction within movement-probability bins. Its improvement is consistent with source-conditioned output under/over-scaling. It does not establish error awareness. The exact per-window squared-error identity and its dependence on the unknown label-to-prediction inner product are derived in `docs/V2_GATE1_IDENTIFIABILITY.md`. Gain preserves decoded direction and can amplify a wrong direction. Aggregate R² and equal-axis harmful-window counts have different output weighting, so their trade-off must remain visible.


## Final Gate 1 verification

Evidence is stored in `results/v2/gate1_validation/20261204T235129Z_verification`. All 136 tests passed with RuntimeWarning treated as an error; pip check, lint, formatting, types, independent artifact validation and the synthetic smoke benchmark passed. The expanded F0/component suite has 24 tests, supplementing the preserved raw-run record of 17. All 164 prior result files and every existing milestone tag match their originals.

Recorded raw research, both derived analyses and final verification consumed 528.823 CPU seconds. V2 artifact files occupied 219030329 bytes before this small evidence ledger. Earlier incremental engineering checks were not separately metered; their retained logs and this accounting limitation are explicit. No new runtime dependency or new scientific fit was introduced after the successful raw run. CI status is verified on the final pushed revision and delivered separately.


## Delivered revision and CI

Revision `1a1c15435b65876ab170f6b9eedba9bf975b51dd` is pushed to `experimental/v2` and the original local checkout is clean at the same revision. [CI passed](https://github.com/jarvis0869/NEUROSHIFT/actions/runs/47451956730), including clean installation, dependency validation, lint, formatting, type checks, tests and the synthetic smoke benchmark. CI reports 133 passed and 2 skipped because raw recordings are absent. Local verification with permitted held-in recordings reports 136 passed. All eight new commits use the configured jarvis0869 identity. No Gate 2 experiment has begun.
