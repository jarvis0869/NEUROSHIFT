# Gate 2 report

Raw assessment: `results/v2/gate2/20261205T021025Z_assessment`. Frozen design: `results/v2/gate2/20261205T015936Z_design`.

This amendment was informed by Gate 1 development results. Historical C0 failed and C1 was not evaluable; neither is reclassified. S4/S5 are familiar, open-loop attempted-kinematic development assessments from one participant. No independent validation or intention-awareness claim is supported.

## Repaired all-channel supervised reference

| Method | S4 R² / ΔU | S5 R² / ΔU |
|---|---|---|
| U | 0.260815 / +0.000000 | 0.250623 / +0.000000 |
| ungated_gain | 0.300463 / +0.039647 | 0.282371 / +0.031749 |
| fixed_selected | 0.313404 / +0.052588 | 0.292070 / +0.041447 |
| supervised_residual_10s | 0.267464 / +0.006648 | 0.250049 / -0.000574 |
| supervised_residual_30s | 0.261370 / +0.000554 | 0.245364 / -0.005258 |
| supervised_residual_60s | 0.301155 / +0.040339 | 0.281933 / +0.031311 |
| historical_H5_normalization_gate | 0.260701 / -0.000115 | 0.251306 / +0.000684 |

The residual readout operates on full causal U features, shrinks to the existing function and includes exact U. Lambda is selected on S3, not assessment labels. Each prefix refit receives only its stated 10/30/60-second calibration labels; `headroom_and_policies.csv` records the actual counts. This finite reference is achievable supervised performance, never an information-theoretic ceiling.

## Independent-channel policies

| Policy | S4 ΔR² / harm / coverage | S5 ΔR² / harm / coverage |
|---|---|---|
| U | +0.000000 / 0.000 / 0.000 | +0.000000 / 0.000 / 0.000 |
| static | -0.056050 / 0.439 / 1.000 | -0.049843 / 0.676 / 1.000 |
| ungated_gain | +0.042102 / 0.342 / 1.000 | +0.033400 / 0.251 / 1.000 |
| fixed_selected | +0.052966 / 0.239 / 1.000 | +0.042274 / 0.179 / 1.000 |
| verified | +0.031703 / 0.186 / 0.630 | +0.026120 / 0.124 / 0.597 |
| movement_gate | +0.030982 / 0.078 / 0.380 | +0.034118 / 0.095 / 0.570 |
| timeshift_gate | +0.036137 / 0.093 / 0.450 | +0.030852 / 0.094 / 0.586 |
| history_only_verifier | +0.000000 / 0.000 / 0.000 | +0.000000 / 0.000 / 0.000 |
| no_bounds | +0.029187 / 0.203 / 0.628 | +0.024916 / 0.135 / 0.595 |
| no_rate_limit | +0.031703 / 0.186 / 0.630 | +0.026120 / 0.124 / 0.597 |
| no_abstention | +0.042603 / 0.208 / 1.000 | +0.034410 / 0.143 / 1.000 |
| no_rollback | +0.049163 / 0.292 / 1.000 | +0.036249 / 0.221 / 1.000 |
| matched_random_0 | +0.026261 / 0.191 / 0.630 | +0.025586 / 0.129 / 0.597 |
| online_random_0 | +0.023710 / 0.123 / 0.468 | +0.023508 / 0.076 / 0.470 |
| retrospective_oracle | +0.105922 / 0.000 / 0.666 | +0.082285 / 0.000 / 0.744 |
| previous_window_label_oracle | +0.021336 / 0.140 / 0.655 | +0.026064 / 0.148 / 0.738 |

Values above are equal-weight partition means. Every partition is retained; these are not five independent replicates. The all-channel table separately exposes the channel reservation cost. Harm means excess equal-axis source-variance loss >.02. Coverage alone is not safety, and pooled R² uses different output weights. The current-window oracle uses retrospective labels; the previous-window-label oracle assumes dense immediate label feedback and diagnoses temporal persistence. Both are nondeployable information diagnostics. The exact matched-coverage random reassignment uses retrospective information and are nondeployable diagnostics; online random uses only design-frozen acceptance probability.

## F1 utility ranking and F3 confounding

| Session | Primary F1 rho | F1 AUROC | F1 support/pass |
|---|---|---|---|
| S4 | 0.20063932951847202 | 0.6310608029189233 | True / False |
| S5 | 0.0834102485568799 | 0.5387025850607365 | True / False |

Primary F1 combines the prespecified static and uncapped-gain comparisons against U. Gain-only, bounded strengths, one-window-delayed utility, artificial negative controls, candidate-independent nulls, block-shuffled utility and mismatched-session results are all in `f1.json`. Pooling candidate identities can make a ranking easier; gain-only and next-window results must be checked before attributing a causal correction capability. A behavior-conditioned neural score uses source semantic labels and an invariance assumption; held-out channels do not independently measure intention.

| Session / target | Energy-conditioned AUROC | Movement AUROC | F3 support/pass |
|---|---|---|---|
| S4 / static_error | 0.5504293197516047 | 0.5568624920539491 | True / False |
| S4 / active_U_error | 0.5192112612398604 | 0.5250943360478806 | True / False |
| S5 / static_error | 0.5981248338921796 | 0.5858143532075192 | True / False |
| S5 / active_U_error | 0.5539904978367489 | 0.5358956635539427 | True / False |

Undefined strata are retained as not evaluable. Static-error detection alone does not establish awareness of active U mistakes. Calibration, prevalence, AUPRC, per-stratum outcomes and risk/coverage are recorded in `f3.json`.

## Simulated feedback comparisons

| Regime / query interval / session | ΔR² | harm | coverage | harmful acceptance |
|---|---|---|---|---|
| preference / 5s / S4 | +0.027881 | 0.062 | 0.832 | 0.18441678761556188 |
| preference / 5s / S5 | +0.031756 | 0.106 | 0.956 | 0.24483372484255778 |
| preference / 15s / S4 | +0.024038 | 0.101 | 0.708 | 0.27114295879164285 |
| preference / 15s / S5 | +0.024504 | 0.065 | 0.943 | 0.1852704000759684 |
| preference / 60s / S4 | +0.006478 | 0.036 | 0.188 | 0.40226365436731293 |
| preference / 60s / S5 | +0.008979 | 0.024 | 0.313 | 0.21923872875092387 |
| anchor / 5s / S4 | +0.026651 | 0.082 | 0.494 | 0.27893933327060905 |
| anchor / 5s / S5 | +0.029064 | 0.100 | 0.813 | 0.24592821558840244 |
| anchor / 15s / S4 | +0.040762 | 0.149 | 0.687 | 0.3368622263299065 |
| anchor / 15s / S5 | +0.037170 | 0.154 | 0.922 | 0.2854742911511949 |
| anchor / 60s / S4 | +0.043911 | 0.250 | 0.845 | 0.4103488596364164 |
| anchor / 60s / S5 | -0.000199 | 0.018 | 0.081 | None |
| error / 5s / S4 | +0.000000 | 0.000 | 0.000 | None |
| error / 5s / S5 | +0.004646 | 0.009 | 0.055 | 0.30444444444444446 |
| error / 15s / S4 | +0.000000 | 0.000 | 0.000 | None |
| error / 15s / S5 | +0.000000 | 0.000 | 0.000 | None |
| error / 60s / S4 | +0.000000 | 0.000 | 0.000 | None |
| error / 60s / S5 | +0.000000 | 0.000 | 0.000 | None |

These are simulated revelations of H1 labels, not human feedback. Binary preference/error payloads reveal one bit, derived by a simulator from an entire labelled query window. Anchors reveal one noisy seven-dimensional label vector. Error-bit queries are candidate-specific counterfactual requests. These assumptions supply information absent in the neural-only system and must remain visible. Feedback received at the end of k+delay affects k+delay+1 onward. Information gathered in the first60 seconds counts toward the total budget.

The complete grid covers three query intervals, three delays, three noise levels, three seeds, three semantic regimes, five partitions and two sessions. `feedback_grid.csv` records every run. Zero-noise seeds need not be independent. `feedback_minimum.json` reports the smallest successful tested rate only when all seeds and both sessions meet the specified accuracy and decision criteria; no universal minimum or human-information-rate claim follows.

## Prespecified verdicts

```json
{
  "S4": {
    "F1": false,
    "F2": false,
    "C2": false,
    "verified": {
      "session": "S4",
      "method": "verified",
      "allocations": 5,
      "r2": 0.2563374038416663,
      "delta_U": 0.03170315512491452,
      "normalized_mse": 0.4019700242190571,
      "cumulative_window_error": 165.2018237056262,
      "harmful_share": 0.18595641646489106,
      "coverage": 0.6295399515738499,
      "harmful_acceptance": 0.4243944127688285,
      "worst_partition_delta": 0.025680367517204275,
      "accepted_support_all": true
    },
    "fixed_correction_at_least_verified": true,
    "F3_static_error": false,
    "F3_active_U_error": false
  },
  "S5": {
    "F1": false,
    "F2": false,
    "C2": false,
    "verified": {
      "session": "S5",
      "method": "verified",
      "allocations": 5,
      "r2": 0.242938262946418,
      "delta_U": 0.026120347308305904,
      "normalized_mse": 0.435857195177913,
      "cumulative_window_error": 175.60376134448416,
      "harmful_share": 0.12388059701492538,
      "coverage": 0.5970149253731343,
      "harmful_acceptance": 0.31989358797972145,
      "worst_partition_delta": 0.010149056842592652,
      "accepted_support_all": true
    },
    "fixed_correction_at_least_verified": true,
    "F3_static_error": false,
    "F3_active_U_error": false
  }
}
```

F2 requires F1 as well as improvement, safety, coverage and support. C2 additionally requires +.02 R² in both sessions and zero increase in the operational harmful-window share. The strict criterion is not replaced with an aggregate gain or all-rejection policy. Actual preference/anchor/error statistics update from feedback; no episodic state retrieval or recalled bias mechanism is reused.

## Uncertainty, reproducibility and limits

`uncertainty.json` contains 10000-draw paired moving-block intervals at10/30/60 seconds for every neural policy/reference and clean delay5 seed0 feedback budgets. They are descriptive within-session intervals. Full feedback seed/noise/delay outcomes and every ablation are retained. Session and partition results must not be pooled as independent subjects.

Design search trials, selected caps/rates/margins/lambdas, source and OOF models, verifier parameters/variance, input hashes, labels, prediction banks, all actions, proposals, rejections, rollbacks, semantic-event schedules/payloads/state updates and resource ledgers are preserved. Report metrics are independently recomputed from those artifacts. Neural APIs receive no target labels. Feedback-assisted learning has an explicit separate API. All results concern fixed replay trajectories; closed-loop user co-adaptation and causal task benefit remain untested.

Gate3 independent validation remains stopped pending owner review and an approved untouched-data manifest and power plan.

## Primary descriptive uncertainty

Intervals below use paired 30-second moving blocks and 10000 draws. They describe these familiar sessions, with no participant-level inference.

| Session / allocation / method | 95% interval for ΔR² vs matching U |
|---|---|
| S4 / all / ungated_gain | [+0.019676, +0.063644] |
| S4 / all / fixed_selected | [+0.038281, +0.070027] |
| S4 / all / supervised_residual_10s | [+0.001118, +0.011045] |
| S4 / all / supervised_residual_30s | [-0.013520, +0.013970] |
| S4 / all / supervised_residual_60s | [+0.027783, +0.053512] |
| S4 / p0 / verified | [+0.008756, +0.044997] |
| S4 / p1 / verified | [+0.017137, +0.065384] |
| S4 / p2 / verified | [+0.009180, +0.044945] |
| S4 / p3 / verified | [+0.011489, +0.055505] |
| S4 / p4 / verified | [+0.013593, +0.053834] |
| S5 / all / ungated_gain | [+0.010160, +0.052469] |
| S5 / all / fixed_selected | [+0.025696, +0.056954] |
| S5 / all / supervised_residual_10s | [-0.004302, +0.002460] |
| S5 / all / supervised_residual_30s | [-0.017909, +0.005872] |
| S5 / all / supervised_residual_60s | [+0.018610, +0.042519] |
| S5 / p0 / verified | [+0.013889, +0.047227] |
| S5 / p1 / verified | [+0.019284, +0.054075] |
| S5 / p2 / verified | [+0.002317, +0.033135] |
| S5 / p3 / verified | [-0.002925, +0.026315] |
| S5 / p4 / verified | [+0.021621, +0.046138] |
