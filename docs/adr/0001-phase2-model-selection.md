# ADR 0001: Phase 2 model selection

Date: 2026-12-04. Status: proposed (awaiting review before the final evaluation).

## Context

Phase 1 proposed a reliability gate (G) for unsupervised normalisation updates. On development data it kept less of the adaptation gain than ungated updates (U) and did not reduce harm. Phase 2 (`docs/PHASE2_PLAN.md`) fixed in advance a candidate set (C1–C5), a budget, and a selection rule: a candidate replaces U only if it beats U on mean R², on at least 3 of 4 folds, on harmful-window share, and on worst session (within 0.005). The comparison script recorded before the run that differences within 0.002 go to the simpler method.

## Decision

1. Decoder: ridge with 4 causal lags at a stride of 8 bins, alpha 3e5 (best mean development R² in a 20-setting grid).
2. Adaptive method: **U, ungated running normalisation** (30 s lookback, blend 0.5 per 1 s window, 10 s minimum observation).
3. C4 (output-consistency check, tol 0.0) is evaluated as a secondary method only.
4. G is kept as the Phase 1 reference with development-frozen triggers.

## Evidence

From `results/phase2/PHASE2_REPORT.md`: U +0.046 R² over static in 4/4 folds; C4 tol 0.0 +0.0013 over U (inside the tie margin) at about 8× the per-window compute; every trigger-based gate (G, C1) adapts less, gains less and does not reduce the harmful-window share; C2 saturates to U; C3 is worse; H5 failed, so C5 was not run.

## Consequences

- H3 is expected to fail on the final evaluation. The project's contribution becomes the measurement: on FALCON H1, unlabeled normalisation adaptation helps, its harmful windows cannot be predicted from causal features, and gating only trades gain for fewer updates.
- If the final evaluation contradicts the development result, both are reported. No method is changed after the final run.
