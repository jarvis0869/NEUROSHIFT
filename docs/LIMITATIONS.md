# Limitations

Status 2026-12-04: development results exist (Phase 1 and Phase 2); no final held-out result yet.

- **Open-loop data only.** FALCON H1 is open loop. Offline replay cannot show how a user reacts to an adapting decoder. No claim about real-time control or clinical use is made.
- **No error-related neural signals in H1.** Feedback-mode E cannot be run on H1. Mode D feedback is simulated.
- **One participant, seven held-out sessions.** Session-level paired tests have little power (exact two-sided Wilcoxon minimum p = 0.0156 at n = 7).
- **Local held-out numbers are not FALCON leaderboard numbers.** The official held-out evaluation set is private.
- **The gate scores candidates with ensemble disagreement, which it also tries to reduce.** A candidate that shrinks all inputs can lower disagreement without being correct. Bounded updates guard against this; the "no bounds" ablation measures it.
- **Harmful-update fraction can mislead.** Fewer, better-chosen updates can raise the harmful fraction while lowering the harmful count (seen in the synthetic smoke run). Reports give both.
- **Counterfactual update effects are marginal.** Each update is scored alone over a fixed horizon, other things equal; interactions between successive updates are not attributed.
- **Synthetic data checks plumbing only.** It is never reported as evidence.
- **Reserved set with prior exposure.** S6–S12 had the Phase 1 static decoder evaluated on it once by mistake (protocol amendment A1). It is a reserved evaluation set, not an untouched one.
- **Development reuse.** S3–S5 informed Phase 1 and Phase 2 decisions; Phase 2 decoder and method choices used the same four folds. Development gains are optimistic.
- **Short streams.** Held-out calibration streams are about 100 s per session. Long-term accumulation of adaptation error (as reported by Wilson et al.) cannot be tested on H1.
- **Imperfect "excess error" label.** The pooled oracle used to define decoder-attributable error is not an upper bound in every session.
- **Kinematic axes are unequally weighted.** Axes 0–2 have about 30× less variance than axes 3–6, so the FALCON variance-weighted R² mostly reflects axes 3–6.
