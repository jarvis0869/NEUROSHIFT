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
