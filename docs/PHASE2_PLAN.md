# Phase 2 pre-registration

Written 2026-12-04, before any Phase 2 experiment ran. Phase 1 code and results are preserved at tag `phase1-dev-baseline` (commit `0b3416f`). Hypotheses H1–H4 in `RESEARCH_BRIEF.md` are not changed; Phase 2 adds a new hypothesis (H5) and does not replace them.

## Data access during Phase 2

- Only held-in calibration (S0–S5) and held-in minival are used.
- S6–S12 is a **reserved evaluation set with documented prior exposure** (static decoder only; amendment A1). It is not a pristine test set.
- The loader refuses `held_out_calib` unless `NEUROSHIFT_ALLOW_HELDOUT=1` (tested). The held-out cache was not copied to the development machine.
- No untouched external dataset is available yet. FALCON's private evaluation set (EvalAI) is the only blind evaluation available; using it is a later, separate decision.

## Development validation

Rolling origin over held-in sessions, so that more than three test sessions are used and no test session precedes its training data:

| Fold | Train | Test (first 5,000 bins, as held-out length) |
|---|---|---|
| f2 | S0–S1 | S2 |
| f3 | S0–S2 | S3 |
| f4 | S0–S3 | S4 |
| f5 | S0–S4 | S5 |

n = 4 test sessions. Phase 1 used S3–S5 for every choice, so f3–f5 are already familiar: overfitting risk is acknowledged and reported. f2 is new to every method.

## Three problems, kept separate

1. **Shift detection:** do the inputs differ from training? Ground truth for evaluation: none needed; scored descriptively.
2. **Error detection:** is the static decoder wrong in this window? Retrospective label: window error (Phase 1 definition) and the alternatives tested in 2A.
3. **Adaptation-utility prediction:** would applying the available label-free candidate now reduce error over the next 10 s, compared with not applying it? Retrospective label: U_k = err(next 500 bins | current state) − err(next 500 bins | candidate at window k), training-variance units.

## H5 (new, adaptation utility)

From causally available features only, a model trained on development folds predicts the sign of U_k on a left-out development session with AUROC > 0.60 in at least 3 of 4 folds. If H5 fails, utility-based gating is not pursued (Phase 2C item 5 is dropped).

## Candidate set (fixed; no additions in Phase 2)

| ID | Method | Settings allowed (at most 3) |
|---|---|---|
| S | Static decoder | — |
| U | Ungated running normalisation (Phase 1 E) | Phase 1 settings |
| G | Original reliability gate (Phase 1 F) | Phase 1 frozen dev settings |
| C1 | Multivariate shift trigger (PCA-space Mahalanobis + covariance change) | threshold = dev quantile q ∈ {0.5, 0.75, 0.9} |
| C2 | Accumulated drift evidence (CUSUM on C1 score) | 3 values of h |
| C3 | Bounded-rate normalisation (EMA, always on) | rate η ∈ 3 values |
| C4 | Label-free consistency check on candidate output statistics | 3 tolerance values |
| C5 | Utility-estimator gate | only if H5 passes; 1 setting |
| M | Limited supervised recalibration (Mode C) | Phase 1 grid |
| R | References: FALCON-style session normalisation (non-causal, label-free), pooled oracle | — |

Budget: at most 16 adaptive configurations in total across C1–C5. Every configuration run is kept in `results/phase2/` whether or not it is selected.

## Selection rule and stopping criteria

A Phase 2 method replaces U as the proposed adaptive method only if, on the four rolling-origin folds:

1. its mean ΔR² over U is > 0, and it is ≥ U in at least 3 of 4 test sessions; **and**
2. its harmful-window fraction (deployed state vs static) is not higher than U's; **and**
3. its worst-session R² is not lower than U's by more than 0.005.

Ties go to the simpler method. If no candidate meets all three, the negative result is accepted: the proposed frozen configuration for the final evaluation is S, U and G (Phase 1 settings) plus M, and Phase 2 stops. There is no second redesign round in this phase.
