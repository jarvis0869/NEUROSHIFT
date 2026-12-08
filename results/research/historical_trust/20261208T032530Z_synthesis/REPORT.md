# Historical trust research: completed synthetic assessment

The frozen primary **FAILED**. This is synthetic mathematical research, not a neural-data experiment. F20 remains accepted, A3 remains negative and no alternative diagnostic is promoted. No Amendment4 or further neural-data execution is justified automatically.

## Primary screen

```json
{
  "candidate": "portfolio_gate",
  "passed": false,
  "comparisons": {
    "reset": {
      "mean_gain": 0.0,
      "seed_bootstrap_95": [
        0.0,
        0.0
      ],
      "passed": false
    },
    "label_efficient_hedge": {
      "mean_gain": -0.0012424920698243726,
      "seed_bootstrap_95": [
        -0.0013450761176107648,
        -0.001137268491322182
      ],
      "passed": false
    },
    "label_efficient_fixed_share": {
      "mean_gain": -0.001236977191980199,
      "seed_bootstrap_95": [
        -0.0013391125812273934,
        -0.0011323538842190947
      ],
      "passed": false
    }
  },
  "conditions": {
    "harm_rate": true,
    "harm_upper": true,
    "worst_excess": true,
    "history_use": false,
    "coverage": true
  },
  "harmful_episode_fraction": 0.0,
  "harm_fraction_upper95": 0.0,
  "worst_episode_excess": 0.0,
  "stable_recurring_history_use": 0.0,
  "episodes": 384,
  "independent_seed_clusters": 8,
  "automatic_neural_advancement": false
}
```

Fixed expected20/uniform future loss, including both deliberately broken-assumption worlds:

| scenario | source_only | reset | pooled | recent | bounded_prior | label_efficient_hedge | portfolio_gate |
|---|---|---|---|---|---|---|---|
| abrupt_drift | 0.028226 | 0.008044 | 0.017820 | 0.005920 | 0.006422 | 0.007156 | 0.008044 |
| gradual_drift | 0.028270 | 0.008151 | 0.015021 | 0.004744 | 0.005527 | 0.006670 | 0.008151 |
| late_hidden_flip | 0.055633 | 0.059177 | 0.062040 | 0.060538 | 0.062411 | 0.060782 | 0.059177 |
| misleading_history | 0.055633 | 0.016451 | 0.014805 | 0.009099 | 0.008320 | 0.011781 | 0.016451 |
| noisy_feedback | 0.000348 | 0.001563 | 0.000650 | 0.001300 | 0.001671 | 0.001575 | 0.001563 |
| recurring_states | 0.012991 | 0.004289 | 0.008603 | 0.004941 | 0.003640 | 0.003910 | 0.004289 |
| stable_covariate_shift | 0.000343 | 0.000184 | 0.000110 | 0.000139 | 0.000113 | 0.000136 | 0.000184 |
| support_gap | 0.027528 | 0.028196 | 0.030418 | 0.028938 | 0.030552 | 0.029353 | 0.028196 |

All12 methods, budgets, acquisition policies and descriptive seed-cluster intervals are in `all_comparisons.csv` and `descriptive_seed_intervals.csv`. All dates and unsuccessful outcomes remain in the raw rows. Only the registered primary screen determines the outcome. The six primary worlds give384 episodes but only8 independent seed clusters; within-seed dates/worlds are dependent. Intervals are limited synthetic uncertainty, not human-generalization evidence.

## Evidence and feedback

| case | p | trials | assumptions_hold | all_time_coverage | portfolio_cross_fraction | crossing_binomial_lower95 | crossing_binomial_upper95 | positive_CS_by10 | positive_CS_by20 | mean_queries |
|---|---|---|---|---|---|---|---|---|---|---|
| feedback_bias | 0.125000 | 32 | False | 0.000000 | 1.000000 | 0.891119 | 1.000000 | 0.000000 | 0.000000 | 516.343750 |
| feedback_bias | 1.000000 | 32 | False | 0.000000 | 1.000000 | 0.891119 | 1.000000 | 0.000000 | 0.000000 | 4096.000000 |
| harmful | 0.125000 | 32 | True | 1.000000 | 0.000000 | 0.000000 | 0.108881 | 0.000000 | 0.000000 | 512.312500 |
| harmful | 1.000000 | 32 | True | 1.000000 | 0.000000 | 0.000000 | 0.108881 | 0.000000 | 0.000000 | 4096.000000 |
| helpful | 0.125000 | 32 | True | 1.000000 | 1.000000 | 0.891119 | 1.000000 | 0.000000 | 0.000000 | 512.062500 |
| helpful | 1.000000 | 32 | True | 1.000000 | 1.000000 | 0.891119 | 1.000000 | 0.000000 | 0.000000 | 4096.000000 |
| late_flip | 0.125000 | 32 | True | 1.000000 | 1.000000 | 0.891119 | 1.000000 | 0.000000 | 0.000000 | 510.406250 |
| late_flip | 1.000000 | 32 | True | 1.000000 | 1.000000 | 0.891119 | 1.000000 | 0.000000 | 0.000000 | 4096.000000 |
| null | 0.125000 | 32 | True | 1.000000 | 0.062500 | 0.007661 | 0.208069 | 0.000000 | 0.000000 | 517.375000 |
| null | 1.000000 | 32 | True | 1.000000 | 0.000000 | 0.000000 | 0.108881 | 0.000000 | 0.000000 | 4096.000000 |
| propensity_mismatch | 0.125000 | 32 | False | 0.000000 | 1.000000 | 0.891119 | 1.000000 | 0.000000 | 0.000000 | 304.625000 |
| propensity_mismatch | 1.000000 | 32 | False | 0.000000 | 1.000000 | 0.891119 | 1.000000 | 0.000000 | 0.000000 | 1221.843750 |

Coverage concerns the running conditional-mean estimand only. Null/harmful all-time rejection is a false-rejection diagnostic under valid assumptions; late-flip rejection is not a false claim about the all-times null, since early mean is positive. It is still not a future certificate. Biased-feedback and propensity-mismatch rows deliberately violate semantic/selection assumptions. Proxy coverage can differ from semantic coverage.32 seeds do not establish exact nominal error rates; binomial intervals are descriptive.

```json
{
  "synthetic_trajectory_acquisitions": 31268,
  "warmup_acquisitions": 6155,
  "assessment_acquisitions": 25113,
  "target_coordinate_payloads": 62536,
  "unique_underlying_simulated_target_points": 26733,
  "unique_synthetic_source_labels": 1024,
  "unique_synthetic_source_coordinate_payloads": 2048,
  "source_fits": 8,
  "adaptive_methods_share_masks": true,
  "historical_labels_reused_not_reacquired": true,
  "no_real_feedback": true,
  "budgets_are_expectations_not_caps": true,
  "per_date_min_queries": 1,
  "per_date_max_queries": 30,
  "per_expected_budget": {
    "10": {
      "mean_queries": 8.36640625,
      "max_queries": 20,
      "dates_exceeding_expected": 354
    },
    "20": {
      "mean_queries": 16.06171875,
      "max_queries": 30,
      "dates_exceeding_expected": 363
    }
  },
  "reset_does_not_need_old_labels_but_shared_trajectory_cost_is_disclosed": true,
  "historical_A3_charge_unchanged": 3351.388642
}
```

Synthetic labels have two scalar coordinates; they are not PRI-T trial label payloads. Warmup is paid and included. Every adaptive arm uses the exact same masks. Reset does not need historical labels to initialize, but its matched chronological trajectory cost is disclosed, not silently discounted. Unique-source costs are counted once per shared seeded source; summing repeated row source fields would overcount. Different budgets/policies are counterfactual runs on shared worlds, not independent acquired human labels. The scalar evidence stress has its own786399 queried scalar targets, separately from the two-coordinate decoder simulation.

## Reproducibility and independent challenge

Scientific revision/config are recorded in the raw `environment.json`. The independent implementation reconstructed2488640 checks, with maximum absolute difference8.17124146124e-14. It uses independent linear solves, update equations, query reconstruction, prediction mixtures, gate decisions, all per-date metrics and scalar evidence trajectories. It imports neither the learner nor the data generator. Shared NumPy/telemetry and common mathematical specifications limit the meaning of independence; this is not an external human replication.

Scientific CPU109.283186 seconds, wall123.696423, recorded raw artifact bytes88755336; no new dependency, download, neural recording or protected-data access. Independent audit resources are recorded separately. The pre-execution freeze and engineering failures remain retained. No parameter search, best-seed reporting or alternative-primary selection occurred.

## Interpretation and next decision

A bounded prior limits operator influence; it does not establish future semantic trust. Past residual evidence and expert regret address narrower quantities. The hidden-flip and support-gap worlds explicitly test the missing assumptions. Simple controls can benefit from history under stable mappings without justifying a new algorithm. The literature audit identifies biased ridge, label-efficient experts, fixed share and a particularly close history-guided betting preprint. Novelty is not established.

Recommendation: keep accepted F20 as the real-data foundation. Do not deploy this toy gate or claim reliable autonomous correction. A further neural experiment requires a defensible semantic feedback channel, an explicitly fixed prospective assessment target and a justified persistence/drift assumption, plus enough paid evaluation to retain absolute decoding performance. If the conjunctive synthetic screen fails, no frozen Amendment4 neural protocol is prepared; an alternative diagnostic is not a substitute. The next owner decision is whether to pursue an information/feedback specification before another algorithm experiment. The original predict/uncertainty/correct/feedback/learn ambition remains intact; this work identifies what evidence that ambition still needs.
