# Research log

Entries are appended in time order. Each has: question, what was done, result, decision. Failed attempts stay.

## 2026-12-04 Phases 0–2 and reserved evaluation (summary)

- Phase 0–1: FALCON H1 verified; reliability gate did not beat ungated normalisation; error detection at chance. Tag `phase1-dev-baseline`.
- Phase 2: decoder ignored the 120–300 ms neural lead (fixed with strided lags, 0.116 → 0.171 dev R²); the Phase 1 error event tracked movement speed; five gate redesigns did not beat ungated; H5 (utility prediction) failed.
- Reserved evaluation S6–S12, run once: U +0.059 R² over static, 7/7 sessions; H1 not supported (AUROC 0.56); H1b supported (0.66, new). Tag `v0.2-adaptation-milestone`.

## 2026-12-04 Phase 3 start

- Protocol for Phases 3–8 written before experiments: `docs/PHASE3_8_PROTOCOL.md`.
- Held-out cache deleted from the development machine. FALCON M2 requested from the author for external validation.

## 2026-12-04 Phase 3: error detection (`results/phase3/detection/20261204T193822Z_detection`)

Question: why does detection sit near AUROC 0.56, and what information is missing?

Done: 12 causal window features in 5 families (decoder output and temporal consistency; bootstrap-ensemble disagreement; latent OOD, linear-autoencoder reconstruction, latent dynamics residual, population rate; CUSUM change point; a neural movement-vs-rest classifier trained on training sessions). Learned detectors (logistic regression, gradient boosting) trained on design folds S1–S3, evaluated once on validation S4/S5 tails. Targets: E_abs (H1 event), E_rel (error/energy), E_corr (H1b event). Label-informed ceiling: true target energy.

Results:
- Window error tracks true movement energy (Spearman 0.92–0.99). True energy alone gives AUROC 0.98–0.99 for E_abs: the information that predicts error is the intended movement, which the decoder underestimates.
- Decoder-output, ensemble and latent-shift features stay at 0.45–0.65 on their own; combined without movement information, validation AUROC is 0.53 and 0.60.
- The movement-state classifier recovers most of the missing information: E_abs validation AUROC 0.74 (S4) and 0.79 (S5), ECE 0.09 and 0.08, FPR at 80% TPR 0.42 and 0.38. It was also the best variant by design LOSO mean (0.67 vs 0.66 for all features), so the selection does not rely on validation.
- E_rel is dominated by near-still windows (tiny denominators); it is not a useful target.
- E_corr: movement-only 0.78 and 0.71 on validation.

Decision: Detect is **supported** under the pre-stated criterion, with the interpretation that the detectable errors are mostly the decoder under-shooting attempted movement. Errors in direction during movement remain undetected; no feature family here targets them, and H1 has no outcome or error-signal labels. The Wallace et al. 2023 dataset (intracortical error labels) was requested for that question.
