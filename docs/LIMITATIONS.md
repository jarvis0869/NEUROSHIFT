# Limitations

Status 2026-12-04: final reserved evaluation complete (`results/final/FINAL_REPORT.md`).

## Most important

- **S6–S12 is not an untouched test set.** In Phase 1 a different static decoder (1 or 5 lags, alpha ≤ 1e4) was scored on these sessions by mistake (amendment A1). The evaluated decoder and every method setting were chosen on held-in data only, and the run happened once under a frozen, hashed configuration. Readers should still treat the reserved results as having weaker guarantees than a blind test. FALCON's private EvalAI evaluation is the available blind test and has not been used.
- **Offline replay of open-loop data.** No claim is made about real-time closed-loop control, user co-adaptation or clinical use.
- **One participant, seven reserved sessions of about 100 s each.** Session-level tests have at most 7 paired observations; the sessions are not fully independent.

## Further limitations


- **Open-loop data only.** FALCON H1 is open loop. Offline replay cannot show how a user reacts to an adapting decoder. No claim about real-time control or clinical use is made.
- **No error-related neural signals in H1.** Feedback-mode E cannot be run on H1. Mode D feedback is simulated.
- **Local reserved numbers are not FALCON leaderboard numbers.** They use the public held-out calibration split, not the private evaluation split.
- **The gate scores candidates with ensemble disagreement, which it also tries to reduce.** A candidate that shrinks all inputs can lower disagreement without being correct. Bounded updates guard against this; the "no bounds" ablation measures it.
- **Harmful-update fraction can mislead.** Fewer, better-chosen updates can raise the harmful fraction while lowering the harmful count (seen in the synthetic smoke run). Reports give both.
- **Counterfactual update effects are marginal.** Each update is scored alone over a fixed horizon, other things equal; interactions between successive updates are not attributed.
- **Synthetic data checks plumbing only.** It is never reported as evidence.
- **Reserved set with prior exposure.** S6–S12 had the Phase 1 static decoder evaluated on it once by mistake (protocol amendment A1). It is a reserved evaluation set, not an untouched one.
- **Development reuse.** S3–S5 informed Phase 1 and Phase 2 decisions; Phase 2 decoder and method choices used the same four folds. Development gains are optimistic.
- **Short streams.** Held-out calibration streams are about 100 s per session. Long-term accumulation of adaptation error (as reported by Wilson et al.) cannot be tested on H1.
- **Imperfect "excess error" label.** The pooled oracle used to define decoder-attributable error is not an upper bound in every session.
- **Kinematic axes are unequally weighted.** Axes 0–2 have about 30× less variance than axes 3–6, so the FALCON variance-weighted R² mostly reflects axes 3–6.
- **H1b was formulated after development and tested once.** Its target relies on a label-informed reference decoder, so it measures detection of recalibration-correctable error, not of decoder failure in general.
- **The H3 verdict for the Phase 1 gate rests on a 1.1-point difference** in harmful-window share whose sign reversed between development and reserved data.
- **Absolute decoding quality is modest.** Mean reserved R² is 0.12 (static) and 0.18 (adaptive); decoded velocities are strongly shrunk by the ridge penalty (see trajectory figure). The study is about relative changes under drift, not about a deployable decoder.

## Phases 3–8 (detect, identify, correct, learn)

- **Injected faults, not real ones.** Every identification, correction and learning result comes from faults added to real recordings. Their realism is unknown. No natural fault other than drift was found in H1, so these results show the mechanism works, not that it helps on real data.
- **Detection is movement prediction.** The detector that meets the criterion predicts fast intended movement, which is when large error occurs on H1. It would not flag a decoder that fails during rest.
- **No open-set rejection.** The unseen cause (crosstalk) was always assigned to a known class ("gain"). A system that relies on the attributor will apply the wrong correction to new fault types.
- **Validation-informed methods.** Phase 5 v3 (hysteresis) was written after seeing v1 and v2 validation results, and Phases 6–7 build on it. S4/S5 tails are no longer clean validation data for these methods.
- **Release rule found by testing.** Active interventions release after 10 quiet windows, not the documented 5. All results use the actual rule; the demo shows the cost (a correction held about 10 s past the fault).
- **Memory evidence is thin.** One recurring cause, three occurrences, two seeds, a gain of about 5% in window error. Warm start across sessions hurt.
- **Ablation trade-offs unresolved.** No single configuration beats every ablation; the movement gain improves natural data and harms faulted data.
- **No blind external test.** FALCON's private split was not used; the submission package is untested inside the evaluator image. FALCON M2 was downloaded for external validation and then deleted for disk space before any analysis.
