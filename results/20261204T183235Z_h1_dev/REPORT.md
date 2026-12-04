# NeuroBench report: h1_dev

Data: **real recordings**. Generated from `20261204T183235Z_h1_dev` by `benchmarks/neurobench/report.py`.

Commit `93328f1ae774eaa19a48f021c1d6267e24462628`, dirty=True. Python 3.10.12, Linux-6.8.0-149-generic-aarch64-with-glibc2.35, 4 CPUs.

Train: ['S0', 'S1', 'S2']. Test: ['S3', 'S4', 'S5'].

## R² per session (FALCON variance-weighted, eval_mask bins)

| Strategy | S3 | S4 | S5 | mean | worst |
|---|---|---|---|---|---|
| A_static | 0.093 | 0.101 | 0.111 | 0.102 | 0.093 |
| E_runnorm_ungated | 0.115 | 0.113 | 0.143 | 0.124 | 0.113 |
| F_runnorm_gated | 0.111 | 0.101 | 0.130 | 0.114 | 0.101 |
| F_minus_trigger | 0.112 | 0.103 | 0.140 | 0.118 | 0.103 |
| F_minus_acceptance_test | 0.112 | 0.108 | 0.134 | 0.118 | 0.108 |
| F_minus_bounds | 0.112 | 0.102 | 0.130 | 0.114 | 0.102 |
| F_minus_rollback | 0.111 | 0.101 | 0.130 | 0.114 | 0.101 |
| H_oracle_retrospective | 0.026 | 0.046 | 0.060 | 0.044 | 0.026 |
| H_oracle_pooled_retrospective | 0.110 | 0.114 | 0.131 | 0.118 | 0.110 |

## Paired comparison against A_static (session level)

| Strategy | n | mean ΔR² | better / worse | exact Wilcoxon p | bootstrap 95% CI (descriptive) |
|---|---|---|---|---|---|
| E_runnorm_ungated | 3 | 0.022 | 3 / 0 | 0.250 | [0.012, 0.032] |
| F_runnorm_gated | 3 | 0.013 | 3 / 0 | 0.250 | [0.001, 0.019] |
| F_minus_trigger | 3 | 0.017 | 3 / 0 | 0.250 | [0.002, 0.029] |
| F_minus_acceptance_test | 3 | 0.016 | 3 / 0 | 0.250 | [0.007, 0.023] |
| F_minus_bounds | 3 | 0.013 | 3 / 0 | 0.250 | [0.001, 0.019] |
| F_minus_rollback | 3 | 0.013 | 3 / 0 | 0.250 | [0.001, 0.019] |

## Updates and their retrospective effect

Effect = change in error over the next horizon if the candidate is applied, other things equal (EXPERIMENT_PROTOCOL.md §4).

| Strategy | accepted | harmful | beneficial | harmful fraction | rejected | rejected that would have helped | rejected that would have harmed | rollbacks |
|---|---|---|---|---|---|---|---|---|
| E_runnorm_ungated | 270 | 0 | 1 | 0.000 | 0 | 0 | 0 | 0 |
| F_runnorm_gated | 73 | 0 | 2 | 0.000 | 61 | 0 | 0 | 0 |
| F_minus_trigger | 126 | 0 | 1 | 0.000 | 144 | 0 | 0 | 0 |
| F_minus_acceptance_test | 134 | 0 | 2 | 0.000 | 0 | 0 | 0 | 0 |
| F_minus_bounds | 73 | 0 | 2 | 0.000 | 61 | 0 | 0 | 0 |
| F_minus_rollback | 73 | 0 | 2 | 0.000 | 61 | 0 | 0 | 0 |

## Deployed state against static, per 1 s window

Harmful window: adaptive window error exceeds static by > 0.02 (training-variance units).

| Strategy | windows | harmful | beneficial | harmful fraction | worst excess error |
|---|---|---|---|---|---|
| E_runnorm_ungated | 295 | 44 | 104 | 0.149 | 0.573 |
| F_runnorm_gated | 295 | 51 | 109 | 0.173 | 0.559 |
| F_minus_trigger | 295 | 48 | 106 | 0.163 | 0.571 |
| F_minus_acceptance_test | 295 | 45 | 107 | 0.153 | 0.553 |
| F_minus_bounds | 295 | 51 | 109 | 0.173 | 0.559 |
| F_minus_rollback | 295 | 51 | 109 | 0.173 | 0.559 |

## Do label-free scores predict the static decoder's window error? (H1)

| Score | S3 | S4 | S5 | mean AUROC | sessions > 0.5 |
|---|---|---|---|---|---|
| shift | 0.559 | 0.394 | 0.527 | 0.493 | 2/3 |
| disagreement | 0.603 | 0.427 | 0.460 | 0.497 | 1/3 |
| jump | 0.521 | 0.410 | 0.621 | 0.517 | 2/3 |
| pred_magnitude | 0.490 | 0.476 | 0.487 | 0.484 | 0/3 |

## Limited supervision (Mode C): all strategies scored after the first 30 s

| Strategy | label s / session | mean R² | worst |
|---|---|---|---|
| G_fewshot[w,a=10000]_5s | 5 | 0.055 | 0.038 |
| G_fewshot[w+norm,a=10000]_5s | 5 | -0.129 | -0.304 |
| G_fewshot[w,a=100000]_5s | 5 | 0.053 | 0.040 |
| G_fewshot[w+norm,a=100000]_5s | 5 | -0.132 | -0.306 |
| G_fewshot[w,a=1e+06]_5s | 5 | 0.053 | 0.041 |
| G_fewshot[w+norm,a=1e+06]_5s | 5 | -0.132 | -0.306 |
| G_fewshot[w,a=10000]_10s | 10 | -0.083 | -0.137 |
| G_fewshot[w+norm,a=10000]_10s | 10 | -0.123 | -0.144 |
| G_fewshot[w,a=100000]_10s | 10 | -0.064 | -0.111 |
| G_fewshot[w+norm,a=100000]_10s | 10 | -0.131 | -0.154 |
| G_fewshot[w,a=1e+06]_10s | 10 | -0.062 | -0.101 |
| G_fewshot[w+norm,a=1e+06]_10s | 10 | -0.133 | -0.156 |
| G_fewshot[w,a=10000]_20s | 20 | 0.075 | 0.032 |
| G_fewshot[w+norm,a=10000]_20s | 20 | 0.082 | 0.039 |
| G_fewshot[w,a=100000]_20s | 20 | 0.096 | 0.058 |
| G_fewshot[w+norm,a=100000]_20s | 20 | 0.087 | 0.044 |
| G_fewshot[w,a=1e+06]_20s | 20 | 0.098 | 0.063 |
| G_fewshot[w+norm,a=1e+06]_20s | 20 | 0.087 | 0.043 |
| G_fewshot[w,a=10000]_30s | 30 | 0.102 | 0.097 |
| G_fewshot[w+norm,a=10000]_30s | 30 | 0.106 | 0.097 |
| G_fewshot[w,a=100000]_30s | 30 | 0.115 | 0.113 |
| G_fewshot[w+norm,a=100000]_30s | 30 | 0.110 | 0.101 |
| G_fewshot[w,a=1e+06]_30s | 30 | 0.113 | 0.111 |
| G_fewshot[w+norm,a=1e+06]_30s | 30 | 0.107 | 0.100 |
| A_static | 0 | 0.111 | 0.109 |
| E_runnorm_ungated | 0 | 0.138 | 0.130 |
| F_runnorm_gated | 0 | 0.126 | 0.115 |
| F_minus_trigger | 0 | 0.132 | 0.118 |
| F_minus_acceptance_test | 0 | 0.131 | 0.124 |
| F_minus_bounds | 0 | 0.126 | 0.115 |
| F_minus_rollback | 0 | 0.126 | 0.115 |

## Compute

Fit 1.87 s; total 15.0 s; peak traced memory 317.8 MB; decoder parameters 1591; ensemble 3.

| Strategy | median ms / window (scores + policy) | p95 ms / window |
|---|---|---|
| A_static | 0.49 | 0.93 |
| E_runnorm_ungated | 2.30 | 3.97 |
| F_runnorm_gated | 2.30 | 3.69 |
| F_minus_trigger | 2.23 | 5.05 |
| F_minus_acceptance_test | 2.69 | 4.79 |
| F_minus_bounds | 2.23 | 3.92 |
| F_minus_rollback | 2.44 | 3.72 |
