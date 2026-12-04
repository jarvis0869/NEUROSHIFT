# Capability matrix

Status 2026-12-04. Verdicts use the criteria stated before any Phase 3 experiment (`docs/PHASE3_8_PROTOCOL.md`). Data: FALCON H1 held-in sessions only. Design = S1–S3; validation = S4 and S5 from bin 5,000 onward. The reserved sessions S6–S12 were not used in Phases 3–8. Numbers come from `results/PHASES3_7_REPORT.md` and the final reserved evaluation (`results/final/FINAL_REPORT.md`).

Labels: **supported** = pre-stated criterion met on validation. **Partially supported** = met only on injected perturbations, or only some sub-criteria met (stated). **Unresolved** = not met, with the missing information named.

| Capability | Operational definition | Pre-stated criterion | Result on validation | Verdict |
|---|---|---|---|---|
| **Adapt** | Unlabeled causal update of input normalisation (U) | Improves cross-session R² over the static decoder (H2) | Reserved S6–S12: +0.059 R², 7/7 sessions, exact p = 0.0156. Validation natural streams: U 0.267 vs static 0.206 | **Supported** (reserved evaluation, with the A1 caveat) |
| **Detect** | Causal score per 1 s window predicting large decoding error (E_abs) | AUROC > 0.70 in both validation sessions, ECE < 0.10 | Movement-state classifier: AUROC 0.74 (S4), 0.79 (S5); ECE 0.09, 0.08. Output-only, ensemble and latent-shift scores: 0.51–0.65 | **Supported**, with a scope caveat: the detector works because large error on H1 is mostly fast intended movement. It predicts *when* error is likely, not that the decoder has failed |
| **Identify** | Classify the cause of a degraded window among 7 known causes, or "unknown" | Macro-F1 > 0.6, unknown recall > 0.5, ECE < 0.15, on injected causes | Macro-F1 0.906; ECE 0.064; unseen crosstalk flagged unknown 0% (all called "gain") | **Partially supported**: 2 of 3 sub-criteria met. Open-set rejection failed. On natural data the attributor mostly says "none" or "unknown", so natural causes are not identified |
| **Correct** | Cause-specific intervention (debias, noise hold, dropout fill) on top of U | R² ≥ U on natural streams; higher R² than U during injected events; harmful interventions not above U | Natural: identical to U (0 interventions). Events: bias −3.68 → −0.67, noise 0.04 → 0.15, dropout 0.209 → 0.212; drift, gain, remap identical to U; unseen crosstalk 18 harmful windows | **Partially supported**: works on injected bias, noise and dropout only. No correctable natural cause beyond drift was found. Validation-informed (v3) |
| **Learn** | Episodic memory of corrections reused when a cause recurs; warm start across sessions | Faster recovery on recurring shifts than memoryless; no forgetting; not worse on unseen shifts | Recurring bias: window error 1.638 → 1.552 → 1.532 (memoryless 1.613, 1.616). No forgetting on revisit. Unseen bias not worse. Warm start from the last state hurts the first 10 s in 3 of 4 sessions | **Partially supported**: small gain on one injected recurring cause; cross-session warm start does not help |
| **Integrate** | One loop: decode → detect → identify → correct → learn → adapt | Full ≥ U on natural; ≥ every ablation on perturbed streams | Full ≥ U everywhere tested. Not ≥ every ablation: no-hysteresis wins on recurring bias, abstention wins on single bias, gain wins on drift and dropout | **Partially supported** |

## What would change these verdicts

- **Detect, Identify on natural data:** recordings with real, labelled failure events (array artefacts, unit loss, outcome errors). Wallace et al. 2023 (monkey, error labels, CC BY 4.0) is the closest public candidate; it is not yet downloaded.
- **Correct on natural data:** a natural error source that U does not already handle. On H1, drift was the only one found.
- **Learn:** longer recordings with recurring states (weeks, not 100–400 s sessions).
- **Blind test:** FALCON's private EvalAI split. Submission package prepared in `submission/falcon/`, not submitted.
