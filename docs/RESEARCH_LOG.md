# Research log

Entries are appended in time order. Each has: question, what was done, result, decision. Failed attempts stay.

## 2026-12-04 Phases 0–2 and reserved evaluation (summary)

- Phase 0–1: FALCON H1 verified; reliability gate did not beat ungated normalisation; error detection at chance. Tag `phase1-dev-baseline`.
- Phase 2: decoder ignored the 120–300 ms neural lead (fixed with strided lags, 0.116 → 0.171 dev R²); the Phase 1 error event tracked movement speed; five gate redesigns did not beat ungated; H5 (utility prediction) failed.
- Reserved evaluation S6–S12, run once: U +0.059 R² over static, 7/7 sessions; H1 not supported (AUROC 0.56); H1b supported (0.66, new). Tag `v0.2-adaptation-milestone`.

## 2026-12-04 Phase 3 start

- Protocol for Phases 3–8 written before experiments: `docs/PHASE3_8_PROTOCOL.md`.
- Held-out cache deleted from the development machine. FALCON M2 requested from the author for external validation.
