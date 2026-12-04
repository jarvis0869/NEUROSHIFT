# NeuroBench report: smoke_synthetic

Data: **SYNTHETIC (plumbing check, not evidence)**. Generated from `20261204T175341Z_smoke_synthetic` by `benchmarks/neurobench/report.py`.

Commit `None`, dirty=True. Python 3.13.18, Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39, 2 CPUs.

Train: . Test: .

## R² per session (FALCON variance-weighted, eval_mask bins)

| Strategy | syn3 | syn4 | syn5 | mean | worst |
|---|---|---|---|---|---|
| A_static | 0.819 | 0.796 | 0.736 | 0.784 | 0.736 |
| E_runnorm_ungated | 0.734 | 0.810 | 0.793 | 0.779 | 0.734 |
| F_runnorm_gated | 0.758 | 0.825 | 0.796 | 0.793 | 0.758 |
| F_minus_trigger | 0.758 | 0.825 | 0.796 | 0.793 | 0.758 |
| F_minus_acceptance_test | 0.734 | 0.810 | 0.794 | 0.779 | 0.734 |
| F_minus_bounds | 0.758 | 0.825 | 0.796 | 0.793 | 0.758 |
| F_minus_rollback | 0.758 | 0.825 | 0.796 | 0.793 | 0.758 |
| H_oracle_retrospective | 0.855 | 0.867 | 0.853 | 0.858 | 0.853 |

## Paired comparison against A_static (session level)

| Strategy | n | mean ΔR² | better / worse | exact Wilcoxon p | bootstrap 95% CI (descriptive) |
|---|---|---|---|---|---|
| E_runnorm_ungated | 3 | -0.005 | 2 / 1 | 1.000 | [-0.085, 0.057] |
| F_runnorm_gated | 3 | 0.010 | 2 / 1 | 1.000 | [-0.061, 0.060] |
| F_minus_trigger | 3 | 0.010 | 2 / 1 | 1.000 | [-0.061, 0.060] |
| F_minus_acceptance_test | 3 | -0.004 | 2 / 1 | 1.000 | [-0.085, 0.058] |
| F_minus_bounds | 3 | 0.009 | 2 / 1 | 1.000 | [-0.061, 0.060] |
| F_minus_rollback | 3 | 0.010 | 2 / 1 | 1.000 | [-0.061, 0.060] |

## Updates and their retrospective effect

Effect = change in error over the next horizon if the candidate is applied, other things equal (EXPERIMENT_PROTOCOL.md §4).

| Strategy | accepted | harmful | beneficial | harmful fraction | rejected | rejected that would have helped | rejected that would have harmed | rollbacks |
|---|---|---|---|---|---|---|---|---|
| E_runnorm_ungated | 210 | 9 | 15 | 0.043 | 0 | 0 | 0 | 0 |
| F_runnorm_gated | 68 | 6 | 13 | 0.088 | 142 | 8 | 19 | 0 |
| F_minus_trigger | 68 | 6 | 13 | 0.088 | 142 | 8 | 19 | 0 |
| F_minus_acceptance_test | 210 | 9 | 15 | 0.043 | 0 | 0 | 0 | 1 |
| F_minus_bounds | 68 | 6 | 13 | 0.088 | 142 | 8 | 20 | 1 |
| F_minus_rollback | 68 | 6 | 13 | 0.088 | 142 | 8 | 19 | 0 |

## Do label-free scores predict the static decoder's window error? (H1)

| Score | syn3 | syn4 | syn5 | mean AUROC | sessions > 0.5 |
|---|---|---|---|---|---|
| shift | 0.626 | 0.801 | 0.592 | 0.673 | 3/3 |
| disagreement | 0.665 | 0.767 | 0.740 | 0.724 | 3/3 |
| jump | 0.724 | 0.828 | 0.677 | 0.743 | 3/3 |

## Limited supervision (Mode C): all strategies scored after the first 15 s

| Strategy | label s / session | mean R² | worst |
|---|---|---|---|
| G_fewshot_5s | 5 | 0.396 | 0.162 |
| G_fewshot_15s | 15 | 0.723 | 0.707 |
| A_static | 0 | 0.791 | 0.746 |
| E_runnorm_ungated | 0 | 0.783 | 0.732 |
| F_runnorm_gated | 0 | 0.801 | 0.763 |
| F_minus_trigger | 0 | 0.801 | 0.763 |
| F_minus_acceptance_test | 0 | 0.783 | 0.732 |
| F_minus_bounds | 0 | 0.801 | 0.763 |
| F_minus_rollback | 0 | 0.801 | 0.763 |

## Compute

Fit 0.13 s; total 2.8 s; peak traced memory 17.4 MB; decoder parameters 386; ensemble 3.

| Strategy | median ms / window (scores + policy) | p95 ms / window |
|---|---|---|
| A_static | 0.23 | 0.59 |
| E_runnorm_ungated | 1.05 | 1.88 |
| F_runnorm_gated | 0.99 | 1.29 |
| F_minus_trigger | 0.92 | 1.37 |
| F_minus_acceptance_test | 1.15 | 2.23 |
| F_minus_bounds | 0.87 | 1.71 |
| F_minus_rollback | 0.96 | 1.74 |
