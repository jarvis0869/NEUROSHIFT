# Phases 3–8 protocol (written before any Phase 3 experiment)

Date 2026-12-04. Starting point: tag `v0.2-adaptation-milestone` (commit `9e868d3`). S6–S12 are finished as a reserved set and are not used again for any choice; their cache was removed from the development machine.

## Goal

The mission is a decoder that detects, identifies, corrects, adapts and learns. Phase 2 established adaptation. Phases 3–7 investigate the other four, and Phase 8 prepares external validation. Every capability gets an operational definition (`docs/CAPABILITY_MATRIX.md`) and a verdict from data.

## Data split for Phases 3–7 (FALCON H1 held-in calibration only)

Decoder for fold k: trained on S0..S(k−1) (Phase 2 decoder: 4 lags, stride 8 bins, alpha 3e5).

| Role | Folds and bins | Use |
|---|---|---|
| Design | k = 1, 2, 3: whole streams of S1, S2, S3 | all method development, training of meta-models (detectors, attributors, policies), threshold choice |
| Validation | k = 4, 5: S4 and S5 from bin 5,000 to the end (about 280–370 s each) | one frozen evaluation per phase; the first 5,000 bins of S4 and S5 were used in Phase 2, the rest never was |
| External | FALCON M2 (DANDI 000953): held-in for development; held-out reserved | Phase 8; held-out access requires explicit approval |

Design folds overlap the Phase 2 development sessions; that is accepted and stated. Validation results are reported as they come out, including negative ones. If a method is changed after its validation run, the change and the earlier result are both recorded, and the method is marked "validation-informed".

## Targets (retrospective; never inputs to an online component)

- **E_abs:** window error (training-variance units) above 0.80 (the Phase 2 frozen threshold). The H1 event.
- **E_rel:** window error divided by target energy, top 20% within a session. Wrong direction or shape, independent of speed.
- **E_corr:** correctable error (static minus pooled reference), above 0.077. The H1b event.
- **Shift onset:** onset of an injected perturbation with known time and cause (Phase 3 latency, Phase 4 attribution).

## Rules

- Every inference-time feature is computed from neural data and model outputs up to the end of the current window (tested).
- Labels enter only targets, metrics and explicitly supervised baselines.
- Meta-models are trained on design folds only, with leave-one-design-session-out estimates for design metrics.
- Perturbation parameters and seeds are recorded; synthetic perturbations are always reported separately from natural data.
- Budget: per phase at most 12 method variants evaluated on validation.
- A capability is **supported** if its pre-stated validation criterion is met; **partially supported** if met only on perturbations or only on design data; **unresolved** otherwise, with the missing information stated.

## Pre-stated validation criteria

| Phase | Capability | Criterion on validation (S4, S5 tails) |
|---|---|---|
| 3 | Detect | a causal detector reaches AUROC > 0.70 for E_abs in both validation sessions, with expected calibration error < 0.10 |
| 4 | Identify | on injected perturbations, macro-F1 > 0.6 over known causes, unknown-class recall > 0.5, and calibrated probabilities (ECE < 0.15) |
| 5 | Correct | the correction policy has mean R² ≥ U's on natural streams and higher R² than U during injected events, with harmful interventions not above U's |
| 6 | Learn | on recurring shifts, the memory-augmented decoder recovers faster than memoryless U, does not forget earlier sessions, and is not worse on unseen shifts |
| 7 | Integrate | the full system is ≥ U on natural streams and ≥ every ablation on perturbed streams |
