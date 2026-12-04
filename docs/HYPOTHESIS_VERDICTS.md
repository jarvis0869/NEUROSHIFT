# Hypothesis verdicts

Reserved evaluation on FALCON H1 S6–S12, run once (attempt 1) under `configs/h1_final.yaml` (SHA-256 `ec0bd3e0…53d1`), commit `1d3d0fc`. Numbers come from `results/final/FINAL_REPORT.md`, which is generated from the run's artifacts. Verdict rules were frozen in the configuration before the run (`docs/PREFLIGHT_AUDIT.md`).

S6–S12 is a reserved set with documented prior exposure: a different static decoder was scored on it in Phase 1 (amendment A1). It is not an untouched test set.

| ID | Status before the run | Frozen rule | Result | Verdict |
|---|---|---|---|---|
| H2 (primary) | supported on dev (+0.046, 4/4) | U > S in ≥ 5/7 sessions, mean ΔR² ≥ 0.002 | +0.059 R² (+49% relative), 7/7 sessions; exact Wilcoxon and sign test p = 0.0156 (minimum at n = 7); session-bootstrap 95% CI [+0.039, +0.083] | **Supported** |
| H4 (U) | — | worst-session R²(U) ≥ worst(S) | 0.123 vs 0.080 | **Supported** |
| H3 (G, Phase 1 gate) | unsupported on dev | harmful-window share < U's and gain ≥ 50% of U's | 15.3% vs 16.4%; gain +0.054 vs +0.030 needed | **Supported by the rule; practically equivalent to U** (see below) |
| H3 (C4, consistency check) | tie with U on dev | same | 16.9% vs 16.4% | **Not supported** |
| H4 (G) | — | worst-session R²(G) ≥ worst(S) | 0.101 vs 0.080 | **Supported** |
| H1 | not supported on dev | some score: mean per-session AUROC > 0.60 and > 0.5 in ≥ 5/7 | best mean AUROC 0.56 (shift) | **Not supported** |
| H1b (new) | formulated after development | shift or disagreement, same rule, correctable-error events | disagreement 0.66 (6/7 > 0.5); shift 0.60 (5/7) | **Supported, with the caveats below** |
| H5 | failed on dev | utility predictable from causal features | not re-tested | **Failed (development); not claimed** |

## How to read H3 for the Phase 1 gate

The frozen rule is met, so the verdict is "supported". The size of the effect matters more:

- G had 105 harmful windows against U's 112 (of about 685 scored windows), a 1.1 percentage-point difference.
- G's R² is lower than U's in 5 of 7 sessions (mean −0.005; exact Wilcoxon p = 0.22; 95% CI [−0.011, +0.000]).
- G adapts about one-third as often (18.6 vs 55.0 updates per minute) and costs about 3× the policy compute.

This replicates the development finding: gating trades a little gain for fewer updates. It does not show that the gate identifies harmful updates. On development data G had the *higher* harmful share (14.8% vs 13.2%); on reserved data it has the lower share. The sign of a ~1-point difference changed between data sets, so we do not treat it as a stable property.

## How to read H1b

- The target uses session labels retrospectively. A label-informed reference decoder (training data plus other folds of the same session) defines "correctable error". It shows whether label-free scores track error that labelled recalibration would remove. It does not show that a deployed system can estimate error size.
- The reference is not an upper bound: its mean R² (0.153) is below U's (0.179).
- The preflight audit found that the association does not come from the reference re-normalising to the session.
- H1b was formulated after looking at development data. This is its first test on new data, and one test. It needs replication before it is treated as established.

## What the evaluation supports overall

1. Ungated causal re-normalisation improves cross-session decoding over the improved static decoder in every reserved session (+0.059 R²). It matches a non-causal per-file normalisation reference within noise (U − reference: +0.003 mean, signs 4/3).
2. No gate tested gives a material benefit over not gating. This holds for the Phase 1 gate and for the Phase 2 redesigns evaluated on development data.
3. Label-free scores do not detect the Phase 1 error events, which mostly mark fast movements. On error that recalibration can remove, they are informative at a modest level (AUROC about 0.6–0.66).
4. With up to 30 s of labels per session, ridge recalibration toward the static decoder does not beat unlabeled re-normalisation (0.125 vs 0.171 on identical bins).
