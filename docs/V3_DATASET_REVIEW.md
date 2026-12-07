# V3 dataset feasibility review

Date: 2026-12-06. Status: **review complete, awaiting approval.** No data was downloaded for this review and no H1 experiment was run. Two public *code* repositories were cloned into `/tmp` to read their preprocessing code; neither contains data.

## 1. Why the environment must change

Gate 2B and Gate 2C (amendments 1 and 2) established three information limits of FALCON H1 for our question:

- H1 has no closed loop. The decoder never drove the effector, so there is no decoder-caused error for a self-correcting system to see or repair.
- H1 has no task outcome. Feedback can only be simulated from kinematic labels, so "minimal feedback" is an artefact of our own masking.
- H1 has six development sessions and no recurring conditions we can identify. Selective memory had nothing specific to retrieve (Amendment 2: RandomMem and CarryAll matched Selective).

The research objective is unchanged: Predict, recognise uncertainty, select a correction, obtain minimal feedback, learn, improve future decisions. The successful adaptive decoder, pooled-label learning and reversible memory implementations from Gate 2C remain the baselines.

## 2. Criteria

| Code | Requirement |
|---|---|
| C1 | Real human or nonhuman primate intracortical recordings |
| C2 | Closed-loop motor control (a decoder drove the effector online) |
| C3 | Task targets and behavioural outcomes |
| C4 | Multiple longitudinal sessions |
| C5 | Recurring neural conditions |
| C6 | Error-related neural activity |
| C7 | Causally usable features |
| C8 | Clear research-use permissions |

Grades: **Y** verified on the source page or in released code; **P** partial or derivable; **N** absent; **?** not verifiable without the data or the authors.

C5 note: no dataset found labels recurring conditions. Recurrence can only be tested from long longitudinal spans. C6 note: in the error-signal literature the relevant signal is the task-outcome error after a failed selection (Even-Chen et al. 2017, monkeys; Even-Chen et al. 2018, two BrainGate2 participants). A dataset scores Y on C6 only if errors occur in closed loop *and* outcomes are recorded, so the signal is testable; no released human dataset provides error labels directly.

## 3. Candidates

### 3.1 Wilson et al., "Long-term unsupervised recalibration of cursor BCIs" (PRI-T)

- Source: Dryad doi:10.5061/dryad.1jwstqk6g. Paper: Nature Biomedical Engineering, doi:10.1038/s41551-025-01536-z. Code: github.com/guyhwilson/nonstationarities (no licence file).
- Participant: T5, BrainGate2, 192 channels. T11 personal-use data was withheld by the authors for privacy.
- Sessions: historical closed-loop cursor sessions 2016.09.26 to 2020.02.26, newer sessions 2021.04.26 to 2021.07.26, plus a one-month online comparison of recalibration methods. Session count is not stated on the page.
- Variables (README and `utils/preprocessing/preprocess.py`): binned threshold-crossing counts (`TX`), the per-channel RMS threshold, cursor position, target position, target and cursor size, decoded velocity, decoded click, on-target flag, trial epochs, inter-trial periods, block labels, game name, and per-trial success. The online one-month data adds raw velocity before smoothing and gain, and the decoder coefficients and bias.
- Size: 1.69 GB (`PRIT_paper_data.tar.gz`), plus an 11 KB README.
- Licence: Dryad publishes all datasets under CC0 (Dryad publication policy and reuse guide). Citation is a courtesy.
- Bin width: not stated for the real data. The authors' simulator uses 20 ms. **To confirm from the data.**
- Causality: the loader exposes an optional causal Gaussian smoother (`causal_filter`, `causal=True`). Raw `TX` is binned counts. Open item: whether the RMS threshold was set from an earlier block (causal) or from the whole session.
- Grades: C1 Y, C2 Y, C3 Y, C4 Y (about 5 years), C5 P, C6 P, C7 P, C8 Y.

### 3.2 MINDFUL (Pun et al.)

- Source: Dryad doi:10.5061/dryad.n2z34tn5s, 411.95 MB, CC0 (Dryad policy).
- Participants: T5, 6 sessions over 28 days (trial days 2121 to 2149), random-target task. T11, 15 sessions over about 4 months (trial days 658 to 800), centre-out-and-back point-and-click. Both used **fixed** decoders (T5 linear, T11 RNN).
- Variables: threshold crossings (RMS < -3.5), spike power (T11), decoded velocity, inferred cursor-to-target vector, target and cursor position, trial success, time to target, path efficiency, angular error. 20 ms bins.
- Causality: the README labels the threshold crossings "non-causal" without further explanation. **Must be resolved with the authors before use.**
- Grades: C1 Y, C2 Y, C3 Y, C4 P (weeks to months), C5 P, C6 P, C7 ?, C8 Y.

### 3.3 Hahn, Stein et al., 20-year array performance (decoding subset)

- Source: Dryad doi:10.5061/dryad.x0k6djj1h; CC0 stated on the page. Code: github.com/nptl-stanford/array-paper (MIT).
- Content: 729 closed-loop cursor-control sessions from nine participants (T2, T3, T5 to T11). Per-participant archives from 0.62 GB (T3) to 21.24 GB (T11); decoding subset about 79.4 GB; T5 alone 11.34 GB.
- Variables: post-implant day, 10 ms bins, cursor and target position, blocks, go-period trial indices, spike-band power (250 to 5000 Hz) and threshold crossings at six robust-SD thresholds (1.4826 x MAD). The release is not normalised; the paper normalises block-wise before fitting (`blockwise_normalize_features`), which is non-causal and would not be used.
- Not included: online decoder outputs and trial outcome fields. Outcome would have to be derived from cursor and target geometry; target radius is not listed.
- Causality: the window used to compute the MAD thresholds is not stated.
- Grades: C1 Y, C2 Y, C3 P, C4 Y (largest span and participant count), C5 P, C6 P, C7 ?, C8 Y. Storage requires a separate approval.

### 3.4 Wallace, Benyamini et al., error detection and correction (Chestek lab)

- Source: Deep Blue Data doi:10.7302/np99-cz36, 14 files, about 1020 MB. Paper: J. Neural Eng. 20 046037 (2023, open access).
- Content: two macaques with Utah arrays, finger BMI driven by a Kalman filter on spiking-band power. Released: error-classifier training and test data with ground-truth error labels for several days per monkey, and full trial data for **one** example day (Monkey N, Day 6) with offline calibration, online brain control, online error monitoring and online error correction runs.
- Licence: the page shows a licence field that the fetch tool could not read. **Not verified.** Contact: cchestek@umich.edu (named in the README for questions and additional data).
- Grades: C1 Y, C2 Y, C3 Y, C4 N for trial data (one day), C5 N, C6 Y (the only candidate with explicit error labels), C7 ?, C8 ?.

### 3.5 Singer-Clark et al., speech motor cortex cursor control

- Source: Dryad doi:10.5061/dryad.prr4xgxzq, 1.47 GB, CC0 (Dryad policy). Contact tsingerclark@ucdavis.edu.
- Content: T15, 256 channels in ventral precentral gyrus, 10 ms bins, threshold crossings and spike-band power, target and cursor position, and **online decoder outputs** (velocity, click). Three recording days (day 39, 202 and 468).
- Grades: C1 Y, C2 Y, C3 P (outcome not listed explicitly), C4 P (three days), C5 N, C6 P, C7 ?, C8 Y.

### 3.6 LINK (Temmar et al., Chestek lab)

- Source: DANDI 001201, CC-BY-4.0, 11.7 GiB, 312 NWB sessions on 303 days over 1,242 days, one macaque, 96 channels, 20 ms threshold-crossing rate and SBP.
- Task: trial-based finger movements in hand control. The public pages do not describe closed-loop brain control or trial outcomes.
- Grades: C1 Y, C2 N, C3 P, C4 Y, C5 P, C6 N, C7 ?, C8 Y. Best long-span recurrence test, but it cannot test self-correction of a deployed decoder.

### 3.7 Screened out

| Dataset | Reason |
|---|---|
| FALCON M2 (DANDI 000953, CC-BY-4.0, 14.8 GiB) | Manipulandum finger task; evaluation splits are held privately by FALCON. Same structural limits as H1. |
| Chestek ANN finger BMI (Willsey et al., Deep Blue) | Closed-loop, 20 sessions in two monkeys, but a decoder comparison study with no error labels; licence page not readable. Reserve only. |
| Nason two-finger groups (Deep Blue 0g354f51t, 1.59 GB) | Example data with closed-loop KC/RC runs at 32 ms bins; few sessions; licence not readable. |
| NoMAD (Dryad q83bk3jtp, 247 MB) | Two sessions only. |
| Bimanual T5 (Dryad sn02v6xbb, 138 MB) | Closed-loop but few sessions; two-effector task changes the question. |
| Gusman multi-gesture (Dryad 98sf7m0v1) | Gesture decoding focus. |
| Preparatory encoding (Dryad brv15dvr9, 1.54 GB) | Delay-period encoding study. |
| DDS simulator study (Dryad wh70rxwx6) | Synthetic firing rates from able-bodied subjects; fails C1. |
| Even-Chen et al. 2017/2018 error-signal data | No public data repository found. Contact route: Stanford NPTL. |
| Gontier et al. error signals (Pitt RNEL) | Code only at github.com/pitt-rnel/error_signal_analysis; recordings not released. |

## 4. Ranking

| Rank | Dataset | Self-correction | Selective memory | Feedback efficiency | Blocking issue |
|---|---|---|---|---|---|
| 1 | Wilson PRI-T (T5) | Strong: online decoded velocity against target gives the decoder's own error | Strong: about 5 years of sessions | Strong: per-trial success and end-of-trial target are natural minimal feedback | Bin width, session count, threshold causality to confirm |
| 2 | MINDFUL | Good: fixed decoder degrades over time | Moderate: weeks to months | Good | "Non-causal" threshold label |
| 3 | Hahn/Stein T5 subset | Moderate: no decoder outputs | Strong | Moderate: outcome must be derived | 11.34 GB; threshold window |
| 4 | Wallace error | Strong for error detection only | Weak | Strong for labelled errors | One trial-data day; licence unverified |
| 5 | Singer-Clark T15 | Good | Weak | Good | Three days |
| 6 | LINK | None (open loop) | Strong | Weak | Not closed loop |

## 5. Recommendation

**Primary: Wilson PRI-T (T5).** It is the only verified candidate that meets C1 to C4 and C8 together *and* records the online decoder's outputs. That turns "error" from a simulated quantity into an observed one: the angle between decoded velocity and the cursor-to-target vector, available every bin, with trial success as a sparse, real feedback signal. Five years of sessions give room for recurring conditions to exist, which H1 lacked.

**Validation: MINDFUL**, restricted to T5 if the causality label is resolved. It is a later T5 period with a fixed decoder and outcome metrics, so it can serve as a held-out test that our development work never touches.

**Optional scale-up: Hahn/Stein `decoding_T5`**, only after a separate storage approval, for cross-session replication.

**Error-signal component: Wallace et al.**, only after the licence is confirmed or permission is obtained from the Chestek lab.

### Prior-art caution

Wilson et al. already infer targets with a hidden Markov model and retrain without labels on this exact data. Their method is the baseline any NeuroShift result must beat or complement. No novelty is claimed.

### Risks

- PRI-T threshold crossings may embed a session-wide threshold; if so, the first block of each session must be treated as calibration.
- Online cursor control is closed loop: the participant corrects the decoder's errors, so offline replay with a new decoder cannot reproduce the behaviour that new decoder would have caused. Offline evaluation can test detection, selection and learning on the recorded loop, not the counterfactual loop. This limit must be stated in every result.
- Session counts may be smaller than the date span suggests.

## 6. Contact routes

| Dataset | Route | Purpose |
|---|---|---|
| PRI-T | fwillett@stanford.edu (corresponding author on the paper) | Confirm bin width and threshold computation if the README does not |
| MINDFUL | Tsam Kiu Pun, Brown University (via the paper) | Meaning of the "non-causal" threshold label |
| Hahn/Stein | nickhahn26@gmail.com, fwillett@stanford.edu | Threshold window; outcome derivation |
| Wallace error | cchestek@umich.edu | Licence; additional days of trial data |
| Singer-Clark | tsingerclark@ucdavis.edu | Trial outcomes; more days |
| Even-Chen error data | Stanford NPTL | Availability of human outcome-error data |

No contact has been made. Contact requires your approval.

## 7. Proposed next steps (not executed)

1. Approve PRI-T (1.69 GB) and MINDFUL (412 MB) downloads into the cloud workspace only.
2. Read both READMEs and audit causality before any modelling; record the result in a data-status document.
3. Freeze a split: PRI-T historical sessions for development, PRI-T newer and online sessions for validation, MINDFUL T5 held out.
4. Write a preregistered protocol for the closed-loop environment before any experiment.

## Sources

- Dryad: 10.5061/dryad.1jwstqk6g, 10.5061/dryad.n2z34tn5s, 10.5061/dryad.x0k6djj1h, 10.5061/dryad.prr4xgxzq, 10.5061/dryad.q83bk3jtp, 10.5061/dryad.sn02v6xbb, 10.5061/dryad.98sf7m0v1, 10.5061/dryad.brv15dvr9, 10.5061/dryad.wh70rxwx6
- Dryad publication policy and reuse guide (CC0 for all datasets): datadryad.org/publication_policy, datadryad.org/stash/reuse
- DANDI 001201 (LINK), DANDI 000953 (FALCON M2); chesteklab.github.io/LINK_dataset; snel-repo.github.io/falcon/datasets
- Deep Blue Data: 10.7302/np99-cz36 (Wallace), 0g354f51t (Nason), 7w62f969z (Willsey)
- Code read: github.com/guyhwilson/nonstationarities, github.com/nptl-stanford/array-paper
- Even-Chen et al. 2017, J. Neural Eng., doi:10.1088/1741-2552/aa8dc1; Even-Chen et al. 2018, IEEE TBME
- Wallace et al. 2023, J. Neural Eng. 20 046037, doi:10.1088/1741-2552/acef95
