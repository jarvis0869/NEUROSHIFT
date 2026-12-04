# Limitations

Status 2026-12-04: no real-data result exists yet. This list will grow with results.

- **Open-loop data only.** FALCON H1 is open loop. Offline replay cannot show how a user reacts to an adapting decoder. No claim about real-time control or clinical use is made.
- **No error-related neural signals in H1.** Feedback-mode E cannot be run on H1. Mode D feedback is simulated.
- **One participant, seven held-out sessions.** Session-level paired tests have little power (exact two-sided Wilcoxon minimum p = 0.0156 at n = 7).
- **Local held-out numbers are not FALCON leaderboard numbers.** The official held-out evaluation set is private.
- **The gate scores candidates with ensemble disagreement, which it also tries to reduce.** A candidate that shrinks all inputs can lower disagreement without being correct. Bounded updates guard against this; the "no bounds" ablation measures it.
- **Harmful-update fraction can mislead.** Fewer, better-chosen updates can raise the harmful fraction while lowering the harmful count (seen in the synthetic smoke run). Reports give both.
- **Counterfactual update effects are marginal.** Each update is scored alone over a fixed horizon, other things equal; interactions between successive updates are not attributed.
- **Synthetic data checks plumbing only.** It is never reported as evidence.
