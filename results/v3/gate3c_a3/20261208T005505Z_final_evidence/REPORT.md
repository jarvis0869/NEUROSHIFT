# Gate 3C Amendment 3 registered primary

P10 verdict: **failed**. F20 at 03daeeb remains the accepted decoding foundation. No favorable diagnostic policy is selected.

| Arm | Mean future R² | Median | Positive fraction | Angle degrees | Whole R² | Absolute floor |
|---|---:|---:|---:|---:|---:|---|
| R00 | -0.226024 | -0.195547 | 0.000 | 92.360 | -0.240063 | False |
| R01 | -0.090403 | -0.076699 | 0.227 | 77.108 | -0.101202 | False |
| R02 | 0.014602 | 0.044808 | 0.591 | 68.817 | 0.003033 | False |
| R05 | 0.111905 | 0.117649 | 0.773 | 59.421 | 0.104216 | False |
| R10 | 0.164430 | 0.148170 | 0.864 | 55.221 | 0.157887 | False |
| R20 | 0.252326 | 0.262461 | 0.932 | 50.008 | 0.217442 | True |
| P00 | -0.226024 | -0.195547 | 0.000 | 92.360 | -0.240063 | False |
| P01 | -0.057386 | -0.027077 | 0.477 | 71.869 | -0.067597 | False |
| P02 | -0.009046 | -0.011375 | 0.477 | 69.085 | -0.001578 | False |
| P05 | 0.083475 | 0.106774 | 0.682 | 65.132 | 0.111932 | False |
| P10 | 0.112464 | 0.153876 | 0.750 | 63.519 | 0.146122 | False |
| P20 | 0.131970 | 0.148603 | 0.750 | 62.300 | 0.163004 | False |
| M00 | -0.226024 | -0.195547 | 0.000 | 92.360 | -0.240063 | False |
| M01 | -0.058480 | -0.052546 | 0.295 | 73.602 | -0.068795 | False |
| M02 | 0.036375 | 0.059297 | 0.636 | 65.649 | 0.032440 | False |
| M05 | 0.112095 | 0.145450 | 0.773 | 58.985 | 0.120304 | False |
| M10 | 0.175094 | 0.199413 | 0.841 | 54.884 | 0.182540 | False |
| M20 | 0.251641 | 0.276025 | 0.932 | 50.375 | 0.243154 | True |
| J00 | -0.226024 | -0.195547 | 0.000 | 92.360 | -0.240063 | False |
| J01 | -0.103765 | -0.081198 | 0.250 | 76.661 | -0.105372 | False |
| J02 | 0.008589 | 0.017713 | 0.545 | 68.172 | 0.003935 | False |
| J05 | 0.081128 | 0.099518 | 0.705 | 60.725 | 0.076820 | False |
| J10 | 0.162178 | 0.180352 | 0.818 | 56.069 | 0.158393 | False |
| J20 | 0.213535 | 0.214545 | 0.886 | 52.826 | 0.193838 | True |
| Z00 | 0.008633 | 0.044693 | 0.591 | 70.202 | 0.047270 | False |
| S00 | -0.226024 | -0.195547 | 0.000 | 92.360 | -0.240063 | False |
| F20_reference | 0.252326 | 0.262461 | 0.932 | 50.008 | 0.217442 | True |
| U00_reference | -0.227658 | -0.202474 | 0.000 | 92.351 | -0.241920 | False |

| Registered primary requirement | Passed |
|---|---|
| absolute | False |
| noninferiority | False |
| added_value | False |
| feedback_reduction | True |
| harmful_transfer | False |
| computational | True |
| exact_panels_and_coverage | True |

| P10 minus F20 | Mean | IID 95% | Block-five 95% |
|---|---:|---|---|
| future_R2 | -0.139862 | [-0.1899792860059983, -0.09211985095934871] | [-0.20172493177788103, -0.07443162538518183] |
| angle | 13.511181 | [10.545798511766225, 16.606310568465325] | [8.696877250982856, 18.175067475445818] |
| whole_R2 | -0.071320 | [-0.11920887141264784, -0.02504547364500273] | [-0.1446211011062706, 0.006757801229234996] |

Added value over reset R10: {'mean': -0.05196522866275373, 'iid_CI': [-0.09834599583372663, -0.0076861360790265575], 'block5_CI': [-0.11193441830440629, 0.009102699329895002], 'passed': False}. Harmful transfer: {'mean': 0.5454545454545454, 'iid_CI': [0.38636363636363635, 0.6818181818181818], 'block5_CI': [0.36363636363636365, 0.7272727272727273], 'worst_difference': -0.5224355605474368, 'adverse_dates': [{'date': '2016-12-15', 'delta': -0.042999008772891034}, {'date': '2017-02-15', 'delta': -0.02221853322661005}, {'date': '2017-04-26', 'delta': -0.03151296536544579}, {'date': '2017-05-24', 'delta': -0.5224355605474368}, {'date': '2017-07-07', 'delta': -0.11689679704589467}, {'date': '2017-07-31', 'delta': -0.08530718002119414}, {'date': '2017-09-20', 'delta': -0.08144346217020271}, {'date': '2018-01-19', 'delta': -0.2795483156466173}, {'date': '2018-01-22', 'delta': -0.1935497562074202}, {'date': '2018-01-24', 'delta': -0.13232377259988187}, {'date': '2018-04-09', 'delta': -0.10831873679851733}, {'date': '2018-04-18', 'delta': -0.41555315649365865}, {'date': '2018-05-14', 'delta': -0.2720690471622452}, {'date': '2018-06-27', 'delta': -0.1001867144679629}, {'date': '2018-07-02', 'delta': -0.16043628697722517}, {'date': '2018-07-06', 'delta': -0.2185005758646742}, {'date': '2018-07-11', 'delta': -0.1606798053144325}, {'date': '2018-07-27', 'delta': -0.199886137384292}, {'date': '2018-08-06', 'delta': -0.2280965486079372}, {'date': '2018-08-08', 'delta': -0.1738789672749832}, {'date': '2018-08-22', 'delta': -0.06701731511111325}, {'date': '2018-10-24', 'delta': -0.08045044843143873}, {'date': '2018-11-21', 'delta': -0.12277934965072429}, {'date': '2018-12-12', 'delta': -0.06854219923098992}], 'passed': False}. Feedback-cost criteria: {'common_future_44': {'totals': {'P10': {'queries': 440, 'target_scalars': 1378}, 'R20': {'queries': 880, 'target_scalars': 2678}}, 'queries_ratio': 0.5, 'target_scalars_ratio': 0.5145631067961165}, 'all_55_acquisition_trajectory': {'totals': {'P10': {'queries': 529, 'target_scalars': 1664}, 'R20': {'queries': 1012, 'target_scalars': 3082}}, 'queries_ratio': 0.5227272727272727, 'target_scalars_ratio': 0.5399091499026606}, 'source_plus_trajectory_scalar_ratio': 0.777603513174404, 'passed': True}.

Independent reconstruction: 29298 checks; maximum coefficient difference 2.67009e-14, maximum metric difference 5.6577e-13. Every historical view, paid prefix and new coefficient is reconstructed. Full future R² and angles are rebuilt from saved predictions; whole R² from shared score moments. Whole angles remain descriptive saved per-trial summaries.

All three previously adverse F20 dates remain with full weight. Complete date/arm scores, target moments, harmful-trial shares and current costs are in session_comparisons.csv. Historical used/acquired/source costs and conditional Z00 funding are in feedback_accounting.json. No history posterior, source likelihood or duplicate acquisition was added as new data.

The fixed 44-date future and 52-date whole panels include cold start and every adverse date. This is repeated one-participant DEV replay, not independent validation, human-intention verification, reliable autonomous correction or clinical evidence. Budget curves are diagnostic, and both history and current cost vary. All original absolute and transfer thresholds remain unchanged.

Stop for owner review; no retuning, weighting, forgetting, alternative selection, protected data, hardware or external submission.

## Completed execution and immutable evidence

The owner-approved proposal at `6ace784` was implemented and committed before data access at `e7b8a3d`; exact-revision CI [47948607256](https://github.com/jarvis0869/NEUROSHIFT/actions/runs/47948607256) passed before invocation. One attempt completed all 55 original DEV dates; 53 produced 1,484 arm/date rows and two registered dates were empty. All six reset budgets reproduced accepted A2 on all 53 scored dates with maximum difference zero before the next raw read. Raw outputs were committed at `5e8c6c7` before the single analysis; the analysis was preserved at `f1e9381`. The independent reader passed 29,298 checks. All 240 frozen file bindings and 1,651 historical result blobs are unchanged. The three original adverse F20 dates remain with full weight; no numerical/date exclusion was introduced. Source and protected recording reads and source fits were zero.

## Absolute primary criteria in detail

| Criterion | P10 observation | Required | Pass |
|---|---:|---:|---|
| Mean future R² | 0.112464 | ≥0.20 | False |
| Median future R² | 0.153876 | ≥0.20 | False |
| Positive-date fraction | 0.750000 | ≥0.80 | False |
| Mean angle | 63.518878 | ≤60° | False |
| iid R2_CI lower | 0.042424 | ≥0.10 | False |
| iid angle_CI upper | 67.796759 | ≤75° | True |
| iid whole_R2_CI lower | 0.085163 | >0 | True |
| block5 R2_CI lower | 0.018726 | ≥0.10 | False |
| block5 angle_CI upper | 70.721925 | ≤75° | True |
| block5 whole_R2_CI lower | 0.051474 | >0 | True |

Noninferiority requires both future and whole R² paired lower bounds strictly above −0.02 and angular upper bounds strictly below +3° under both methods. All three comparisons fail these requirements. Added value requires mean ≥+0.02 and both lower bounds >0; P10's mean is negative. The block-five P10−R10 interval crosses zero, so the mean loss is not sign-robust under both uncertainty methods. This qualification does not rescue the failed noninferiority, absolute or harmful-transfer criteria.

## Date-level harm and retained adverse cases

| Date | P10−R10 future R² |
|---|---:|
| 2016-12-15 | -0.042999 |
| 2017-02-15 | -0.022219 |
| 2017-04-26 | -0.031513 |
| 2017-05-24 | -0.522436 |
| 2017-07-07 | -0.116897 |
| 2017-07-31 | -0.085307 |
| 2017-09-20 | -0.081443 |
| 2018-01-19 | -0.279548 |
| 2018-01-22 | -0.193550 |
| 2018-01-24 | -0.132324 |
| 2018-04-09 | -0.108319 |
| 2018-04-18 | -0.415553 |
| 2018-05-14 | -0.272069 |
| 2018-06-27 | -0.100187 |
| 2018-07-02 | -0.160436 |
| 2018-07-06 | -0.218501 |
| 2018-07-11 | -0.160680 |
| 2018-07-27 | -0.199886 |
| 2018-08-06 | -0.228097 |
| 2018-08-08 | -0.173879 |
| 2018-08-22 | -0.067017 |
| 2018-10-24 | -0.080450 |
| 2018-11-21 | -0.122779 |
| 2018-12-12 | -0.068542 |

There are 24/44 losses exceeding 0.02 R², against a maximum permitted rate of 10%. Both bootstrap upper rates exceed 0.20. The worst loss is −0.522436 on 2017-05-24, exceeding the allowed 0.10 loss. This is transfer harm on task-decoding metrics, not a clinical harm measurement.

| Original adverse F20 date | R10 R² | F20 R² | P10 R² | P10 angle |
|---|---:|---:|---:|---:|
| 2018-01-08 | -0.338201 | -0.408156 | -0.252514 | 84.374 |
| 2018-01-17 | -0.338295 | -0.373566 | -0.285261 | 86.123 |
| 2018-06-11 | -0.036631 | -0.045873 | 0.005330 | 69.927 |

The complete session CSV preserves all dates, arms, target moments, paid payloads and trial-harm shares. The additive final evidence CSV includes donor counts/ages, previous/current feedback gaps, precision traces, coefficient displacement and initial/final conditioning for every scored date and memory arm. No physiological cause is identified and no diagnostic-based predictor or selection rule is fitted.

## Why this result does not justify unweighted pooling

On the last date, P10 used 519 earlier paid records and ten current records. Historical precision trace was 819087.312, current trace 10363.627, a ratio of 79.035. Trace is a scale-dependent diagnostic, not an effective sample count. Under the frozen unit trial-mean objective, accumulated historical evidence can dominate current feedback despite a single source prior. The results are consistent with conflicting evidence under distribution shift; they do not prove its physiological cause. Exact reset reproduction, independent normal-equation reconstruction and healthy numerical diagnostics argue against treating the primary failure as a hidden prior-duplication or solver failure.

Most-recent and random curves are the prespecified diagnostics, not replacement primaries. M20's absolute floor and near-F20 mean use twenty current queries and establish no feedback reduction; M10 does not reach the absolute mean threshold. The single random draw provides limited stochastic evidence. Pooled P20 does not reach the floor. No alternative policy is selected. This experiment rejects the registered pooled-ten-query claim, not every possible future historical-learning method.

## Feedback and source supervision

| Cost | P10 | F20 | P10/F20 |
|---|---:|---:|---:|
| common_future_44: queries | 440 | 880 | 0.500000 |
| common_future_44: target_scalars | 1378 | 2678 | 0.514563 |
| all_55_acquisition_trajectory: queries | 529 | 1012 | 0.522727 |
| all_55_acquisition_trajectory: target_scalars | 1664 | 3082 | 0.539909 |
| All-date derived_label_vectors | 58573 | 111584 | 0.524923 |
| All-date target_change_indices | 832 | 1541 | 0.539909 |
| All-date compressed_target_payload_bytes | 19968 | 36984 | 0.539909 |
| All-date materialized_label_array_bytes | 996183 | 1898254 | 0.524789 |
| All-date observed_cursor_bytes | 937584 | 1786592 | 0.524789 |
| All-date duration_seconds | 1171.98 | 2233.2400000000002 | 0.524789 |
| All-date total_source_plus_trajectory_scalars | 4958 | 6376 | 0.777604 |

The fixed source union is 3,294 target-coordinate scalars and 165,736 derived direction vectors, charged once. Total source-plus-DEV scalars are 4,958 versus 6,376, a 22.240% saving, not 50%. The experiment-wide maximum-prefix union contains 1,012 existing acquisition identities; the self-funded P10 trajectory owns 529, not all 1,012. P10 never receives queries 11–20 from earlier dates or the current date. Reused statistics contain no source prior; every solve has one 10I/10C_s term. Identical copies are idempotent, conflicting identities stop execution. Historical cumulative columns are available sets, never summed as new acquisitions each date.

All DEV identities were already exposed in prior A1/A2: A1's 529 overlap accepted A2, the failed A2 attempt includes 20 repeated deliveries, and accepted A2 acquired 1,012 unique identities in its simulation. Those original ledgers and failed outputs remain unchanged. A3 is repeated computation of familiar data, not new human feedback. Derived labels are not independent feedback bits. Compressed targets plus change indices, observed cursor samples, valid direction arrays, duration and actual payload hashes are disclosed per event. Recent/random pay the full historical acquisition bank even when using a subset. Z00 borrows already funded P10 history and is not an indefinitely zero-feedback policy. Quantity, recency and historical evidence change together; no pure label-count causal effect is claimed. Privileged H12/H13 payload totals remain unknown and never enter this memory.

## Computation, numerical diagnostics and measurement limits

The measured primary used 123.663365 CPU seconds and 139.785357 wall seconds; analysis used 27.725277 CPU seconds. With the unchanged 3,200-second engineering/reserve charge, cumulative charge is 3351.388642/7,200 CPU seconds. The retained snapshot before final engineering/transport is 568,887,528 bytes, below 700 MB retained and 1 GB total incremental-file ceilings. Peak replay RSS was 3,042,754,560 Darwin bytes; the file budget is not a RAM ceiling.

Actual causal P10 inference on 481,064 timed bins had p50/p95/p99 0.015625/0.046583/0.083000 ms/bin. Inherited source p95 was 0.059335 ms/bin. Maximum measured condition was 20271.255906, below 1e8 warning and 1e12 stop; zero jitter was used.

| Recorded component across registered memory paths | Count | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|
| solve_update_ms | 5895 | 2.561834 | 3.386558 | 3.769808 |
| fold_ms | 5895 | 0.012375 | 0.036750 | 0.073059 |
| initialization_ms | 795 | 2.505625 | 3.369046 | 3.726136 |
| selection_ms | 795 | 0.254333 | 0.702900 | 0.943108 |

**Instrumentation limitation:** `solve_update_ms` starts after shared Gram/cross construction and Evidence creation; folding has a separate timer. `initialization_ms` starts after summing the historical G/h matrices and measures the initial solve. `selection_ms` covers metadata selection only. Complete reveal-to-update latency including shared Gram formation and complete memory-construction latency were not separately retained. The total replay CPU includes this work. These component percentiles must not be described as complete update or memory-build latency. No extra timing run or raw-data access was performed to fill this measurement gap. This limits latency reporting, not the failed accuracy/transfer verdict or the measured inference criterion. Raw threshold-RMS acquisition timing remains unresolved, and these are software measurements, not hardware certification.

## Reproducibility and review boundary

Primary artifacts: [`20261207T235854Z_primary`](../results/v3/gate3c_a3/20261207T235854Z_primary). Frozen analysis: [`20261208T001218Z_analysis`](../results/v3/gate3c_a3/20261208T001218Z_analysis). Additive artifact-only evidence: [`20261208T005505Z_final_evidence`](../results/v3/gate3c_a3/20261208T005505Z_final_evidence). The complete curve and both pointwise interval methods are in `complete_curve_intervals.csv`; source/current/history costs are in `feedback_accounting.json` and `trajectory_costs.csv`; `measurement_scope.json`, `resource_ledger.json`, `preservation.json` and SHA manifests disclose limits and provenance.

[Mathematical walkthrough](V3_GATE3C_A3_MATHEMATICS.md) and [implementation correspondence](V3_GATE3C_A3_IMPLEMENTATION.md) explain source-frozen features, normalized trial increments, one prior, unique identities, chronological self-funded views, independent direct solves and folded causal inference. Run the engineering tests with `python -m pytest -q -W error::RuntimeWarning`, plus Ruff lint/format, mypy and pip check. The stored-result tests rebuild both bootstrap methods from committed date summaries and check the locked negative verdict without recording access. Do not invoke the primary or scientific analysis entry points again: their authorized invocations are spent.

**Recommendation:** retain accepted reset F20. Unweighted pooled evidence does not justify reducing current feedback to ten queries. No most-recent/random/other-budget alternative is selected. Any weighting, forgetting, selective retrieval, detector, verifier, new recording access or further study requires a separately approved amendment. The original continual-learning ambition remains; this result narrows the evidence for how to pursue it. Stop for owner review.
