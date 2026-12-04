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
