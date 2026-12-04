# NeuroShift research brief

Status: Milestone 0 (feasibility). Written 2026-12-04, before any NeuroShift experiment was run. Nothing in this document is a result.

> Final verdicts for H1–H5 (reserved evaluation, 2026-12-04): [HYPOTHESIS_VERDICTS.md](HYPOTHESIS_VERDICTS.md). The hypotheses below are kept as originally written.

## 1. The problem

An intracortical decoder trained on earlier sessions loses accuracy on later sessions because the recorded signals change (electrode micromotion, unit turnover, noise, behavioural context). Two operational questions follow for a deployed decoder that has no labels:

1. Can it tell, from information available at time t, that its current predictions are becoming unreliable?
2. If it adapts without labels, how often does an update make decoding worse, and can a gate prevent those updates without discarding the useful ones?

The first question is about error detection, not shift detection. A shift in firing statistics is not by itself evidence that the decoded velocity is wrong. The second question is about the cost of adaptation, which is usually reported only as an average gain.

## 2. What is already solved, or largely solved

We do not claim to have invented any of the following (sources in `RELATED_WORK.md`):

- Supervised and closed-loop recalibration (ReFIT, CLDA) restores performance when labels or inferred intent are available.
- Retrospective target inference (RTI, Jarosiewicz 2015) and HMM-based target inference (Wilson et al.) recalibrate cursor decoders without explicit calibration blocks, using task structure. These need a closed-loop task with selectable targets.
- Unsupervised input stabilisation: manifold alignment (Degenhart 2020), distribution alignment (DAD, Dyer 2017), adversarial alignment (ADAN, Cycle-GAN), and alignment with latent dynamics (NoMAD). These recover much of the lost performance on monkey data without labels.
- Robust training across many days (Sussillo 2016) and large-scale pretraining with few-shot fine-tuning (NDT2).
- Neurally decoded outcome-error signals in motor and premotor cortex (Even-Chen 2017, 2018).
- Benchmarking: FALCON standardises held-in/held-out evaluation for zero-shot and few-shot methods.
- Outside BCI: test-time adaptation (Tent), continual learning (EWC), uncertainty under shift (Ovadia 2019), selective prediction (Geifman and El-Yaniv 2017).

Wilson et al. report that distribution-matching recalibration accumulates error over long time scales. That is direct prior evidence that unlabeled adaptation can be harmful, and it motivates measuring harm explicitly.

## 3. Proposed contribution (narrow and falsifiable)

**A label-free, explicit gate for unsupervised decoder adaptation, evaluated by its effect on harmful updates, measured retrospectively on real cross-session human iBCI data.**

Concretely: every candidate update (for example, a new normalisation or alignment) is proposed, scored by label-free reliability signals, accepted or rejected by an inspectable rule, and can be rolled back. Ground truth is used only after the fact to label each update as beneficial, neutral or harmful. The contribution is the measurement framework plus the gate, not a new decoder or a new alignment method.

This is only worth doing if the gate changes the harm profile. If label-free signals do not predict decoding error on held-out sessions, the gate cannot work, and we will report that.

## 4. Data that is genuinely available

FALCON H1 (DANDI 000954), verified from the FALCON code (`falcon_challenge/config.py`, `evaluator.py`, `dataloaders.py`):

- One human participant, Utah arrays in motor cortex, attempted 7-DoF reach and grasp, open loop.
- 13 sessions: S0–S5 held-in, S6–S12 held-out. Some sessions are split across files.
- 20 ms bins, 7 velocity outputs. Channel count: the evaluator config says 176, the FALCON paper figure lists 172. To be resolved on the real files.
- Public: held-in calibration data, held-in minival, a small labelled held-out calibration set. **Held-out evaluation data is private** and is scored only by EvalAI submission.

The local "deployment stream" is therefore the public held-out calibration data of S6–S12. It is small. This is the main statistical constraint.

## 5. What we cannot establish with this data

- **No closed-loop behaviour.** H1 is open loop. We cannot measure how a user responds to an adapting decoder, co-adaptation, or real-time control quality.
- **No error-related neural signals.** H1 has no outcome-error annotations. Feedback-mode E is not possible on H1. EEG ErrP datasets (for example BNCI 2015-013) are a different modality, different subjects and a different task. We will not merge them with H1 into one "closed-loop" experiment.
- **No clinical claim.** Offline replay is not clinical validation.
- **Limited generality.** One participant and seven held-out sessions. Session-level paired tests have little power: a two-sided Wilcoxon signed-rank test on n = 7 cannot give p below 0.0156.
- **Official held-out numbers** require an EvalAI submission. Local numbers on held-out calibration data are not FALCON leaderboard numbers.

## 6. Falsifiable hypotheses (frozen before held-out evaluation)

Thresholds below are pre-registered here and in `EXPERIMENT_PROTOCOL.md`.

- **H1 (error detection).** A label-free reliability score predicts windowed decoding error on held-out sessions: pooled-by-session AUROC > 0.60 and above 0.5 in at least 5 of 7 sessions. Falsified otherwise. Distribution-shift scores are tested separately from predictive-disagreement scores.
- **H2 (unsupervised adaptation helps).** At least one label-free adaptation method improves session-mean R² over the static decoder in at least 5 of 7 held-out sessions.
- **H3 (gating reduces harm).** Gated adaptation has a lower fraction of harmful updates than the same method ungated, and keeps at least 50% of the ungated mean R² gain. Falsified if harm is not reduced or the gain is lost.
- **H4 (worst case).** Gated worst-session R² is not below static worst-session R².

## 7. The smallest credible experiment

1. Load H1. Bin causally. Train a ridge (Wiener) decoder with spike history on S0–S5 held-in calibration data.
2. Development protocol only on held-in data: train on S0–S2, replay S3–S5 chronologically. Choose error definitions, window sizes and gate thresholds here.
3. Freeze. Replay S6–S12 held-out calibration data chronologically with: static; causal running normalisation (ungated); the same, gated; few-shot supervised recalibration at fixed label budgets; and a retrospective oracle.
4. Report session-level R², the H1 AUROC, the count and fraction of harmful updates, worst session, and latency. Every number comes from stored run artifacts.

Distribution alignment (Procrustes on factor-analysis subspaces, after Degenhart) and a small GRU are second-stage additions, only if the smallest experiment runs cleanly.
