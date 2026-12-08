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


## Gate 2 update, familiar held-in development assessments

The earlier V1 table is historical and retains the independent audit's qualifications. Current Gate 2 evidence is `docs/V2_GATE2_REPORT.md`; machine tables and raw predictions/actions are linked in the artifact manifest. Gate 1 C0 remains failed and C1 not evaluable.

| Capability | Gate 2 evidence | Current scope/verdict |
|---|---|---|
| Adapt | Frozen U is reproduced on identical source data and scoring bins | Preserved V1 capability; no new independent confirmation |
| Correct | Source-selected bounded partial gain and 60-second supervised residual readout improve familiar-session R² | Natural decoding improvement beyond U demonstrated retrospectively; strict C2 safety fails |
| Detect | Energy-conditioned static and active-U error scores fail F3 in both sessions | Genuine error detection beyond movement confounding not demonstrated |
| Identify | Finite gain candidate utilities are evaluated; F1 ranking fails | Neither reliable correction identification nor physical natural-fault identification established |
| Verify | Neural-verifier policy improves aggregate R² but harmful acceptance exceeds10%; independent-channel reservation has a decoding cost | F1 and F2 fail; held-out neural fit is not semantic verification |
| Learn | Explicit simulated preferences/anchors/error bits update posterior or utility statistics | Actual within-session parameter updates; no tested feedback profile meets joint accuracy/safety/coverage; no real human feedback or episodic-memory claim |
| Integrate | Bounds, abstention and rollback are implemented with delayed causal decisions and complete logs | Components run and tests pass; autonomous trusted self-correction remains unresolved |

No Gate3 independent validation has begun. The next proposed study is context-dependent semantic verification with a frozen information budget, subject to owner review.

The historical V1 memory verdict remains qualified by the independent audit: its retrieval used unavailable future observations and recalled bias values were overwritten. Gate2 does not reuse that mechanism. See `docs/V2_GATE1_IDENTIFIABILITY.md` for the implementation-level distinction.

## Gate3C current evidence, PRI-T familiar DEV replay

The long-term objective remains detect, identify, correct, adapt, learn and verify. Source settings were frozen before the55-date DEV replay;53 dates were scoreable. These are task-direction surrogates with simulated target feedback, one participant, and no independent validation or counterfactual closed loop. Full evidence: `docs/V3_GATE3C_REPORT.md`.

| Capability | Evidence | Current verdict |
|---|---|---|
| Adapt | V1 U and historical audit remain preserved; V3 source readout stays frozen | No new independent adaptation claim |
| Detect | Variance AUROC0.473 vs movement0.532, paired interval favors movement | Failed V3-1; semantic mistakes remain unrecognized |
| Identify | Affine coefficients are learned, but no causal fault labels or human-intention labels exist | Not established; coefficient fitting is not cause identification |
| Correct | At10 queries, +0.141376 R2 vs previous-block mean; mean absolute R2−0.100544 | V3-2 met on DEV with target feedback; absolute decoding remains poor |
| Learn/reuse | Actual nonidentity selective maps loaded in31/53 dates; pooled evidence is stronger than selective in0/5-query probes | Generic parameter learning/reuse exists; memory-specificity V3-4 failed |
| Feedback efficiency | Information-based selection beats fixed/random future-curve area at matched query and coordinate budgets | V3-3 met on familiar DEV, not independently confirmed |
| Verify | Harmful shadow proposals rejected, but minimum correction coverage0.016988 | V3-5 failed; lower harm is insufficient without coverage |
| Calibrate | Joint90% intervals violate85–95% coverage across dates | V3-6 failed DEV indication; covariance is not semantic-error probability |

No VAL/EVAL/online-holdout or hardware run has begun. A pooled feedback-anchored affine learner is the simplest candidate for owner review; any neural-residual extension needs a separate approved amendment. The six-part autonomous objective is not achieved.

## Gate 3C Amendment 2 decoder foundation

The approved full-neural twenty-query learner passed its fixed absolute and matched-control DEV primary: mean future R² 0.252326 and trial angle 50.007697 degrees on 44 fixed dates. It demonstrates supervised within-session readout learning in offline replay with simulated task-target feedback. The prior rank-two negative result remains negative. Detection, identification, autonomous correction selection, prospective verification, calibration, memory specificity, independent generalization and clinical usefulness remain unestablished. No secondary or protected-data experiment is authorized by this result. [Complete evidence](V3_GATE3C_A2_REPORT.md).

## Gate 3C Amendment 3 historical-evidence test

The registered unweighted pooled-ten-query learner **failed**: future R² 0.112464 and angle 63.518878 degrees, with noninferiority, added-value and harmful-transfer failures. F20 remains the accepted foundation. Feedback costs decreased, but reduced-feedback decoding with this mechanism is not supported. Recent/random/budget diagnostics are not promoted to replace the failed primary. Chronological self-funded reuse, unique acquisition identities, one prior per solve and exact reset reproduction were verified as engineering properties; they do not establish useful transfer. No autonomous detector, semantic correction identifier, prospective verifier, independent generalization or clinical result is established. [Complete negative evidence](V3_GATE3C_A3_REPORT.md). Stopped for owner review.
