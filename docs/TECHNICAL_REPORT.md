# NeuroShift: what an intracortical motor decoder can and cannot do about its own errors without labels

Technical report, 2026-12-04. Code, configurations and every run directory cited here are in this repository.

## Abstract

We asked whether a causal intracortical motor decoder can adapt to cross-session drift without labels, and whether it can detect, identify, correct and learn from its own errors. We used the public FALCON H1 dataset (one human participant, 176 units, 7-D attempted reach and grasp, open loop) in offline chronological replay, with pre-registered criteria and a single locked evaluation on reserved sessions. Unlabeled causal re-normalisation (U) improved cross-session R² from 0.120 to 0.179 and improved all seven reserved sessions (exact p = 0.0156). Gating those updates with label-free reliability scores gave no material benefit. Window-level decoding error was detectable (validation AUROC 0.74 and 0.79) but mainly because error on H1 tracks fast intended movement; output, ensemble and latent-shift scores were weak (0.51–0.65). Injected faults (output bias, noise bursts, channel dropout) were identified with macro-F1 0.91 and partly corrected by cause-specific interventions, but an unseen fault was never flagged as unknown, and on natural recordings no correctable cause beyond drift was found. An episodic memory of corrections gave a small benefit on one recurring injected fault. Taken together, adaptation is supported; detection is supported with a scope caveat; identification, correction and learning are supported only on injected faults.

## 1. Introduction

Decoders trained on earlier sessions degrade on later ones as recorded signals change. Label-based recalibration (ReFIT, CLDA, retrospective target inference) needs task structure; label-free alignment (manifold alignment, ADAN, NoMAD) can drift without warning (Wilson et al.). Label-free instability metrics such as MINDFUL (Pun et al. 2024) tell a user when to recalibrate, and outcome or execution errors can be decoded from motor cortex (Even-Chen et al. 2017; Wallace et al. 2023). We test five capabilities in one causal loop and report each against a criterion written before its experiment. Related work: `docs/RELATED_WORK.md`.

## 2. Data and protocol

- **Dataset:** FALCON H1 (DANDI 000954, CC-BY-4.0). Held-in sessions S0–S5, held-out S6–S12 (about 100 s each). 20 ms bins; FALCON evaluation mask; variance-weighted R².
- **Phase 1–2 (adaptation):** rolling-origin folds on S0–S5; settings frozen and hashed; S6–S12 evaluated once (`docs/PREFLIGHT_AUDIT.md`, `results/final/`). S6–S12 had one accidental earlier exposure to a different decoder (amendment A1).
- **Phases 3–7 (other capabilities):** design = S1–S3 (meta-models, thresholds); validation = S4 and S5 from bin 5,000 (never used before). Decoder for fold k is trained on S0..S(k−1). Protocol and criteria: `docs/PHASE3_8_PROTOCOL.md`.
- **Injected faults:** drift, global gain, channel dropout, noise burst, channel remap, output bias; crosstalk held back as an unseen cause. Onsets and seeds recorded; always reported apart from natural data.

## 3. System

Causal exponential filter (240 ms), 4 lags at 160 ms stride, ridge readout (alpha 3e5). U updates the input mean and standard deviation once per second from the last 30 s (blend 0.5, after 10 s). The integrated loop adds a movement-state risk detector, a 7-cause attributor with an unknown threshold, hysteresis (act after 5 consistent windows, release after 10 quiet ones, noise at once), three targeted corrections and an episodic memory. Details: `docs/ARCHITECTURE.md`.

## 4. Results

### 4.1 Adapt (reserved S6–S12)

| Decoder | Mean R² | Worst session | Sessions improved |
|---|---|---|---|
| Static | 0.120 | 0.080 | n/a |
| U (ungated) | 0.179 | 0.123 | 7/7 (p = 0.0156) |

No reliability gate beat U materially. Full tables: `results/final/FINAL_REPORT.md`; verdicts: `docs/HYPOTHESIS_VERDICTS.md`.

### 4.2 Detect

Validation AUROC for large-error windows (E_abs): output-only 0.51/0.53, ensemble 0.55/0.65, latent shift 0.56/0.59, movement-state classifier 0.74/0.79 (ECE 0.09/0.08). A label-informed ceiling (true movement energy) reaches 0.98. Error windows on H1 are mostly fast-movement windows, so the best causal detector is one that predicts movement.

### 4.3 Identify

On injected faults, macro-F1 0.906 and top-label ECE 0.064; 10.6% of known-cause windows were rejected as unknown. The unseen cause (crosstalk) was labelled "gain" in 100% of windows and "unknown" in 0%. On natural windows the attributor said "none" (65–98%) or "unknown" (1–52%), depending on session and decoder age.

### 4.4 Correct

Targeted correction (v3, validation-informed) on top of U, event R² after onset: bias −3.68 → −0.67 (oracle-cause −0.64), noise 0.04 → 0.15, dropout 0.209 → 0.212 with recovery 4.7 s → 2.5 s; drift, gain, remap unchanged (U is already the right fix); crosstalk 0.035 → 0.044 but 18 harmful windows. Natural streams: identical to U, 0 interventions. The targeted policy matched the oracle-cause policy wherever both applied, so the limit is the set of available interventions, not attribution.

### 4.5 Learn

On a recurring injected bias, mean window error fell 1.638 → 1.552 → 1.532 with memory, versus 1.613 and 1.616 without. Dropout recurrences: no difference. No forgetting on revisiting S1. A different, unseen bias was not handled worse. Warm-starting a session from the previous session's state hurt the first 10 s in 3 of 4 sessions.

### 4.6 Integrated system

Full ≥ U on every scenario. Removing re-normalisation is the largest loss everywhere. Not every ablation is beaten: removing hysteresis helps on recurring bias, abstention beats correction on single bias (a zero output beats a strongly biased one), and the movement gain helps on natural data (R² 0.267 → 0.310) and on drift and dropout while badly hurting bias, noise and crosstalk. A FALCON-style non-causal per-file normalisation reached 0.257 on the same natural streams.

A streaming demonstration (`benchmarks/neurobench/phase8/demo_stream.py`) replays 280 s of S5 with an injected recurring bias and a noise burst, and prints, per second, the detector risk, the attributed cause and the action taken. In that run the bias was acted on 7 s after onset and held 10 s past its end, which cost accuracy in those 10 s; a memory recall fired 7 s before the bias recurred.

## 5. Discussion

The useful finding is a decomposition. On H1, most of the recoverable cross-session loss is input drift, which U fixes without labels and without needing to know that anything went wrong. The other capabilities only show their value when something other than drift happens, and in the natural held-in recordings we replayed (design S1–S3 and the S4/S5 validation tails) the loop never found one. That makes the self-correction results an existence proof on injected faults, not evidence of benefit on real data. Two practical points carry over. First, detection targets matter: "large error" and "fast movement" are nearly the same event in open-loop reaching. Second, interventions trade robustness for gain (the movement gain), and no fixed configuration dominated.

## 6. Limitations

One participant; offline replay of open-loop data; short sessions; reserved set with prior exposure; injected faults whose realism is unknown; Phase 5 v3 and everything after are validation-informed; the attributor has no working open-set rejection. Full list: `docs/LIMITATIONS.md`.

## 7. Reproducibility

`python -m pytest` (95 tests; 2 need raw data), `python -m benchmarks.neurobench.phaseN.<script>` per phase, `python -m benchmarks.neurobench.phase8.report <run dirs>` to rebuild `results/PHASES3_7_REPORT.md`. Every run directory stores its git commit, dirty flag and package versions. Research log with every deviation: `docs/RESEARCH_LOG.md`.

## References

Adams & MacKay 2007, arXiv:0710.3742. Even-Chen et al. 2017, J. Neural Eng. 14(6), doi 10.1088/1741-2552/aa8dc1. Karpowicz et al. (FALCON), see `docs/RELATED_WORK.md`. Lakshminarayanan et al. 2017, NeurIPS. Lee et al. 2018, NeurIPS. Pun et al. 2024, Commun. Biol. 7:1363, doi 10.1038/s42003-024-06784-4. Wallace et al. 2023, J. Neural Eng. 20(4) 046037, doi 10.1088/1741-2552/acef95. Wang et al. (Tent) 2021, ICLR. Wilson et al., see `docs/RELATED_WORK.md`.
