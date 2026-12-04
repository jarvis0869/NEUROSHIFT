# Related work

Scope: methods that NeuroShift builds on or must be compared against. Every entry has a source that was opened during Milestone 0 (2026-12-04). Where a detail was not checked against the paper itself, it is marked **(unverified)**. Do not cite those details until they are checked.

Conventions: "labels" means simultaneous behavioural ground truth on the new session. "Task structure" means knowledge of targets or selections, which exists only in closed-loop tasks.

## A. Benchmarks and decoders

### FALCON benchmark
- **Source:** Karpowicz, Ye et al., "Few-shot Algorithms for Consistent Neural Decoding (FALCON) Benchmark", NeurIPS 2024 Datasets and Benchmarks; bioRxiv 10.1101/2024.09.15.613126. Code: github.com/snel-repo/falcon-challenge (MIT).
- **Problem:** standardised evaluation of decoders on later sessions.
- **Data:** H1, H2 (human), M1, M2 (monkey), B1 (songbird).
- **Feedback:** held-in calibration data; small labelled held-out calibration set; private evaluation data.
- **Mechanism:** none; it is a benchmark. Baselines span static (Wiener filter, RNN), unsupervised alignment (NoMAD, Cycle-GAN) and few-shot supervised (NDT2).
- **Evaluation:** per-session variance-weighted R², averaged across sessions, separately for held-in and held-out (verified in `evaluator.py`).
- **Strengths:** real multi-session iBCI data; fixed splits; private test set.
- **Limitations:** open loop; few sessions per dataset; evaluation through Docker on EvalAI.
- **Relation:** primary dataset and metric for NeuroShift. Local results are not leaderboard results.

### Wiener filter / ridge regression with spike history
- **Source:** standard. FALCON's `decoder_demos/sklearn_decoder.py` is the reference implementation we match.
- **Relation:** static baseline A.

### Kalman filter and ReFIT
- **Source:** Gilja et al., "A high-performance neural prosthesis enabled by control algorithm design", Nature Neuroscience 2012 (PMC3638087).
- **Problem:** closed-loop cursor control quality.
- **Feedback:** closed-loop data with intent re-estimated toward the target.
- **Relation:** H1 is open loop, so the ReFIT intention assumption cannot be applied. A plain Kalman filter is a possible static baseline.

### Robust training across days (MRNN)
- **Source:** Sussillo, Stavisky, Kao, Ryu, Shenoy, "Making brain–machine interfaces robust to future neural variability", Nature Communications 2016, 10.1038/ncomms13749.
- **Mechanism:** multiplicative RNN trained on a large, perturbed multi-day dataset.
- **Relation:** a no-adaptation route to robustness. Our perturbation experiments resemble their training-time perturbations, but we use them only for evaluation.

### NDT2
- **Source:** Ye, Collinger, Wehbe, Gaunt, "Neural Data Transformer 2: Multi-context Pretraining for Neural Spiking Activity", NeurIPS 2023.
- **Mechanism:** pretrained spatiotemporal Transformer with context embeddings; fine-tuned on new contexts.
- **Feedback:** few-shot labels.
- **Relation:** a strong few-shot baseline in FALCON. Too expensive for our CPU-first path; we report FALCON's published number only as context, never as our own run.

## B. Closed-loop and self-recalibration

### Closed-loop decoder adaptation (CLDA)
- **Source:** Orsborn et al., "Closed-loop decoder adaptation shapes neural plasticity for skillful neuroprosthetic control", Neuron 82(6), 2014.
- **Feedback:** closed-loop task with known targets.
- **Relation:** shows decoder and brain co-adapt. Offline replay cannot capture this. Stated as a limitation.

### Retrospective target inference (RTI)
- **Source:** Jarosiewicz et al., "Virtual typing by people with tetraplegia using a self-calibrating intracortical brain-computer interface", Sci. Transl. Med. 7(313), 2015, 10.1126/scitranslmed.aac7328.
- **Mechanism:** after each selection, infer that intended movement pointed at the selected target; recalibrate on those inferred labels. Also tracks neural statistics during pauses and corrects velocity bias.
- **Feedback:** task structure (selections). No explicit calibration blocks.
- **Relation:** the clearest precedent for "indirect feedback". H1 has no selections, so RTI is not reproducible on H1. Our Mode D simulator is an abstraction of this kind of feedback and is labelled as simulated.

### HMM target inference (PRI-T)
- **Source:** Wilson et al., "Long-term unsupervised recalibration of cursor-based intracortical brain-computer interfaces using a hidden Markov model", Nat. Biomed. Eng. 2025, 10.1038/s41551-025-01536-z; preprint bioRxiv 10.1101/2023.02.03.527022. Data on Dryad.
- **Mechanism:** HMM infers targets and confidence; decoder retrained on pseudo-labels.
- **Evaluation:** closed-loop simulation over months, one month with a human user, and a five-year offline dataset.
- **Key finding:** per the Dryad abstract, distribution-matching methods appear to accumulate compounding error over long time scales, while target-inference methods do not.
- **Relation:** the strongest evidence that ungated unlabeled adaptation can drift into harm. NeuroShift's harm accounting targets this failure mode directly. Not reproducible on H1 (needs targets).

## C. Unsupervised input stabilisation

### Manifold alignment stabiliser
- **Source:** Degenhart et al., "Stabilization of a brain-computer interface via the alignment of low-dimensional spaces of neural activity", Nat. Biomed. Eng. 4(7), 672–685, 2020.
- **Mechanism:** factor analysis per day; align the new day's low-dimensional space to the original using stable electrodes; keep the original decoder.
- **Feedback:** none (does not need intent).
- **Relation:** the most reproducible published alignment baseline for a linear decoder on CPU. Candidate baseline D.

### Distribution alignment decoding (DAD)
- **Source:** Dyer et al., "A cryptography-based approach for movement decoding", Nat. Biomed. Eng. 1, 967–976, 2017.
- **Mechanism:** align projected neural activity to a prior over kinematics by minimising KL divergence.
- **Relation:** relies on a stable kinematic prior; H1's phasic translation/orientation/grasp structure makes that prior less simple **(unverified)**. Not planned.

### ADAN and Cycle-GAN
- **Sources:** Farshchian et al., ADAN, ICLR 2019 **(venue cited via Ma et al.; unverified directly)**. Ma, Rizzoglio et al., "Using adversarial networks to extend brain computer interface decoding accuracy over time", eLife 12:e84296, 2023.
- **Mechanism:** adversarial alignment of latent (ADAN) or full-dimensional (Cycle-GAN) neural data to day-0 statistics; day-0 decoder fixed.
- **Evaluation:** multiple monkeys and tasks; per the authors, Cycle-GAN performed best and was easier to train than ADAN.
- **Relation:** FALCON baseline. GPU-heavy; we cite FALCON's numbers, not our own.

### NoMAD
- **Source:** Karpowicz et al., "Stabilizing brain-computer interfaces through alignment of latent dynamics", Nature Communications 16:4662, 2025; bioRxiv 10.1101/2022.04.06.487388.
- **Mechanism:** RNN model of latent dynamics; align new-day data by matching latent-state distributions.
- **Relation:** strongest unsupervised baseline in this family. Not reproduced in v1.

## D. Error signals

### Intracortical outcome-error decoding
- **Source:** Even-Chen et al., "Augmenting intracortical brain-machine interface with neurally driven error detectors", J. Neural Eng. 14(6), 2017, 10.1088/1741-2552/aa8dc1. Human follow-up: Even-Chen et al., IEEE TBME 65(8), 2018.
- **Finding:** trial outcome decoded from M1/PMd spiking with 96% accuracy after the trial and 84% before it ended; used for real-time "detect-and-act".
- **Relation:** proof that error signals exist in the arrays used for motor decoding. H1 has no outcome annotations, so this cannot be replicated on H1.

### EEG ErrPs
- **Sources:** Chavarriaga, Sobolewski, Millán, "Errare machinale est", Front. Neurosci. 2014 (review). Dataset: BNCI 2015-013 (NEMAR nm000168): 64-channel EEG, 512 Hz, 6 subjects, subjects observe an autonomous cursor with 20% or 40% error probability; CC-BY-NC-ND-4.0 per the EEGDash listing.
- **Relation:** a possible separate Mode E study of feedback noise rates. It is not intracortical, not the same subjects and not closed loop. It will never be fused with H1.

## E. General ML

- **Test-time adaptation:** Wang et al., "Tent: Fully test-time adaptation by entropy minimization", ICLR 2021. Updates normalisation statistics and affine parameters at test time. Our running-normalisation adapter is the regression analogue of its statistics update; entropy minimisation has no direct analogue for a ridge regressor.
- **Continual learning:** Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", PNAS 114(13), 2017 (EWC). Relevant to retention; in v1 retention is measured by replaying a held-in session after adaptation.
- **Uncertainty under shift:** Ovadia et al., "Can you trust your model's uncertainty?", NeurIPS 2019. Calibration that holds i.i.d. can fail under mild shift. This is why NeuroShift tests whether reliability scores predict error on held-out sessions rather than assuming they do.
- **Selective prediction:** Geifman and El-Yaniv, "Selective classification for deep neural networks", NeurIPS 2017. Risk-coverage curves; we use the regression version.

## Phase 2 additions (2026-12-04)

- **FALCON's zero-shot linear baseline normalises each file with that file's own neural statistics** (`decoder_demos/sklearn_decoder.py`, `fit_sklearn_decoder`: per-file `x_mean`, `x_std` computed from calibration and evaluation files). It is label-free but non-causal within a file. NeuroShift reports it as reference R and treats causal running normalisation (U) as its online counterpart. On development data U matched or exceeded it in every fold.
- **Wilson et al.** found that distribution-matching recalibration accumulates error over months. Our development streams are about 100 s, so they cannot test that time scale; U's benefit on H1 is a short-horizon result.
- **Ovadia et al. 2019** report that uncertainty estimates degrade under shift. Our Phase 2 finding is narrower and complementary: on H1 the main reason reliability scores failed was the error-event definition (it selected fast-movement windows), not the scores alone.
- **Tent** adapts normalisation statistics at test time. U is the regression analogue. Tent's entropy objective has no counterpart for a ridge decoder, and our attempt to gate updates with a label-free proxy (output consistency, C4) was indistinguishable from not gating.

## Phase 3–8 additions (2026-12-04, citations checked against publisher or repository pages)

- **Execution-error detection in intracortical BMIs.** Wallace, Benyamini, Nason-Tomaszewski, et al., "Error detection and correction in intracortical brain–machine interfaces controlling two finger groups", J. Neural Eng. 20(4) 046037, 2023, doi 10.1088/1741-2552/acef95. They decode movements away from the target from the same motor-cortex activity that drives the Kalman filter and correct them by stopping; data (two monkeys, spiking-band power, error labels) at doi 10.7302/np99-cz36. **Relation:** the closest public test for NeuroShift's Detect capability on real error events; H1 has none. Not yet used.
- **Label-free instability measurement in humans.** Pun, Khoshnevis, Hosman, et al., "Measuring instability in chronic human intracortical neural recordings towards stable, long-term brain-computer interfaces" (MINDFUL), Commun. Biol. 7:1363, 2024, doi 10.1038/s42003-024-06784-4. KL divergence between a reference and a current neural-feature distribution tracks decoding performance in two BrainGate2 participants and is proposed for deciding when to recalibrate. **Relation:** closest prior work to NeuroShift's latent-shift detectors. On H1, latent-shift scores (Mahalanobis, PCA reconstruction) reached validation AUROC 0.56–0.59 for window-level error; MINDFUL works at a coarser, session-to-session time scale, so the results are not in conflict.
- **Ensemble uncertainty.** Lakshminarayanan, Pritzel, Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles", NeurIPS 2017. Basis of the bootstrap ensemble disagreement feature.
- **Mahalanobis out-of-distribution scores.** Lee, Lee, Lee, Shin, "A simple unified framework for detecting out-of-distribution samples and adversarial attacks", NeurIPS 2018. Basis of the latent Mahalanobis feature.
- **Online change-point detection.** Adams and MacKay, "Bayesian online changepoint detection", arXiv:0710.3742, 2007. NeuroShift uses a simpler CUSUM on reconstruction error; BOCPD is the principled alternative and was not tested.

## Novelty matrix

✓ = yes, ✗ = no, ~ = partly, ? = not checked.

| Method | No new-session labels | Needs task structure | Explicit accept/reject of updates | Rollback | Reports harmful-update rate | Tests whether uncertainty predicts error | Real human iBCI data |
|---|---|---|---|---|---|---|---|
| ReFIT / CLDA | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ~ (ReFIT: monkey) |
| RTI (Jarosiewicz 2015) | ✓ | ✓ | ? | ? | ✗ | ✗ | ✓ |
| PRI-T (Wilson) | ✓ | ✓ | ~ (confidence-weighted labels) | ? | ~ (long-term degradation) | ✗ | ✓ |
| Degenhart 2020 | ✓ | ✗ | ? | ✗ | ✗ | ✗ | ✗ (monkey) |
| Cycle-GAN / ADAN | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ (monkey) |
| NoMAD | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ (human data in journal version, unverified) |
| NDT2 | ✗ (few-shot) | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| Even-Chen 2017/2018 | n/a | ✓ | n/a | n/a | n/a | ~ (error decoding) | ✓ (2018) |
| Wallace 2023 | n/a | ✓ (target known) | n/a | n/a | n/a | ✓ (execution errors) | ✗ (monkey) |
| Pun 2024 (MINDFUL) | ✓ | ✗ | ✗ (recalibration trigger) | ✗ | ✗ | ✓ (session level) | ✓ |
| **NeuroShift (proposed)** | ✓ (Modes A, B) | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ (FALCON H1) |

After Phase 2, the gate itself is not supported on development data (`docs/PHASE2_ROOT_CAUSE.md`). The remaining contribution is the measurement framework and the negative and diagnostic findings.

Reading the matrix honestly: NeuroShift's adaptation methods are not new. The proposed difference is the last four columns used together: an explicit, inspectable gate with rollback, evaluated by the rate of harmful updates and by whether its signals actually predict error, on public human data. The "?" cells must be checked before any claim of difference is made in the README.
