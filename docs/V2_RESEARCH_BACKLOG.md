# V2 research backlog

Status 2026-12-04. Nothing here is implemented. Each item states the gap in V1, the evidence, approaches, data, a falsifiable hypothesis, a first experiment and the risks. Citations marked † were checked against publisher or repository pages during V1 (`docs/RELATED_WORK.md`); others are pointers to verify before relying on them.

**Ground rules for V2.** FALCON H1 S6–S12 is spent (`HANDOVER.md` §6). Use H1 held-in for development with a fresh pre-registered split, and get confirmatory evidence from data not yet looked at. Pre-register each hypothesis before running it.

---

## A. Genuine error detection

- **Why it matters:** a decoder that knows it is wrong can abstain, ask for feedback or trigger recalibration.
- **What V1 cannot do:** its best detector (AUROC 0.74/0.79) predicts fast intended movement. Window error correlates with movement energy at Spearman 0.92–0.99 (`results/phase3/…193822Z_detection`). Direction errors during movement are not detected. Output, ensemble and latent-shift scores reach 0.45–0.65.
- **Research:**
  - Even-Chen et al. 2017/2018† (outcome error decoded from M1/PMd).
  - Wallace et al. 2023† (execution errors decoded from the same motor-cortex activity; monkey data with error labels, doi 10.7302/np99-cz36).
  - Ovadia et al. 2019† (uncertainty under shift).
- **Approaches:**
  1. *Movement-conditioned reliability*: model error given predicted speed (e.g. quantile regression of error on movement state) and flag windows whose error-proxy exceeds the conditional expectation.
  2. *Normalised targets*: define error relative to movement-conditioned baseline error, not raw error; V1's E_rel failed because of tiny denominators at rest, so condition on speed bins instead.
  3. *Neural error signals*: train an error-signal classifier on Wallace 2023 data and test transfer of the method (not the weights) to its held-out days.
- **Data:** H1 held-in (movement-conditioned targets); Wallace 2023 (real error labels).
- **Hypothesis A1:** a movement-conditioned score detects windows in the top 20% of *speed-conditioned* error with AUROC > 0.65 on a new validation split, while a movement-only classifier stays ≤ 0.55 on the same target.
- **First experiment:**
  - Build the speed-conditioned target on H1 design sessions.
  - Show that the movement classifier is at chance on it; that is the confound check.
  - Then evaluate the V1 feature families and a conditional residual model.
- **Risks:** on open-loop H1 there may be no direction-error signal at all (no feedback, no error awareness). Wallace 2023 is monkey, finger task, spiking-band power, so only the method transfers.

## B. Unknown-fault identification

- **Why it matters:** applying the correction for a known fault to an unseen fault does harm. In V1, crosstalk was always called "gain" (`results/phase4/…194350Z_attribution`), and its correction produced 18 harmful windows.
- **What V1 cannot do:** the max-softmax threshold rejected 10.6% of known windows and 0% of unknown ones.
- **Research:**
  - Lee et al. 2018† (Mahalanobis OOD).
  - Lakshminarayanan et al. 2017† (ensembles).
  - Open-set recognition and conformal prediction are pointers to verify.
- **Approaches:** class-conditional Mahalanobis in attribution-feature space; conformal prediction sets (abstain when the set is empty or contains several mechanistically incompatible causes); leave-one-cause-out training to calibrate rejection; physics-style consistency checks (e.g. a true gain change scales all channels multiplicatively; crosstalk adds a common mode).
- **Data:** injected faults on H1 held-in; more unseen causes (correlation change, slow multi-channel remap, intermittent bursts) kept out of training.
- **Hypothesis B1:** with leave-one-cause-out calibration, unknown recall > 0.5 on held-out cause types at known-cause false-rejection ≤ 15%, and macro-F1 on known causes stays > 0.8.
- **First experiment:** leave-one-cause-out over the 6 known causes plus crosstalk, comparing max-softmax, Mahalanobis, and conformal.
- **Risks:** injected faults may not resemble real ones; good results on synthetic causes do not imply real-world coverage.

## C. Natural neural correction beyond renormalisation

- **Why it matters:** U recovers +0.059 R², but absolute R² stays low (0.18). The pooled label-informed reference (0.153) is below U, so V1 never measured what headroom exists.
- **What V1 cannot do:** on natural data the targeted loop made 0 interventions. The movement gain helped (+0.04) but harmed under faults.
- **Research:**
  - Degenhart et al. 2020 (manifold alignment), ADAN / Cycle-GAN, NoMAD, NDT2 (`docs/RELATED_WORK.md`).
  - Wilson et al. on long-term accumulation of alignment error.
- **Approaches:** latent alignment (procrustes / factor-analysis alignment of a low-dimensional latent to training, causal and windowed); state-space decoders (Kalman with adaptive noise); self-supervised latent dynamics models (LFADS/NDT-style) trained on held-in sessions with unlabeled adaptation; targeted parameter adaptation (per-channel gain/offset estimated by latent consistency).
- **Data:** H1 held-in; FALCON M2 and H2 (other tasks, same benchmark); NLB datasets.
- **Hypothesis C1:** causal latent alignment on top of U raises cross-session R² by ≥ 0.02 over U on at least 4 of 5 new validation sessions, without increasing the harmful-window share.
- **First experiment:** an upper-bound analysis first. Use a label-informed oracle per session to estimate how much R² is recoverable by (i) input affine changes, (ii) latent rotation, and (iii) readout changes. This tells which class of correction has headroom.
- **Risks:** short sessions (100–400 s) limit unsupervised alignment; deep models may overfit 6 training sessions.

## D. Competing decoder hypotheses

- **Why it matters:** a stable reference, an adaptive decoder and specialised candidates fail in different ways. Choosing between them online could take the best of each.
- **What V1 cannot do:** gates scored candidate updates with ensemble disagreement and output consistency. Neither beat ungated U, and H5 (utility predictable from causal features) failed.
- **Do not assume disagreement alone identifies the correct decoder.** Disagreement says the candidates differ, not which one is right.
- **Approaches:**
  - Keep K decoders: static, U, latent-aligned, gain-corrected.
  - Select by causally available evidence that is independent of the candidates themselves:
    - predictive consistency of neural dynamics, i.e. does decoded intention predict the next neural state;
    - kinematic plausibility priors (smoothness, reach statistics learned on held-in data);
    - in closed loop only, task feedback.
  - Use Bayesian model averaging with evidence from a held-out neural likelihood.
- **Hypothesis D1:** a selector using a neural-dynamics likelihood picks the better of {static, U} per window more often than chance (> 60% of windows where they differ by > 0.02) on new validation data.
- **First experiment:** retrospective oracle analysis of per-window best decoder on H1 held-in. If the oracle switching gain is < 0.01 R², drop this direction.
- **Risks:** identifiability. In open loop, neural data may not contain enough information to rank decoders (see F).

## E. Continual learning and selective memory

- **Why it matters:** recurring states should be recognised and their corrections reused.
- **What V1 cannot do:** warm starting from the previous session hurt the first 10 s in 3 of 4 sessions; retrieval hurt S4 badly (−0.437 vs −0.144 cold). Memory helped only on a recurring injected bias, by about 5%. A recall fired before the fault recurred in the demo.
- **Likely reasons, to be tested:** session-to-session normalisation states do not transfer, because each session starts in a different place; retrieval had no similarity check; the recall trigger (2 consecutive attributions) is too permissive.
- **Approaches:** retrieve only when the current neural statistics are closer to the stored state than to the training state (similarity gating); context keys from early-session statistics; shrink retrieved states toward training (partial warm start); require a verification signal (F) before keeping a recalled correction.
- **Data:** H1 held-in (6 sessions, short); longer multi-day datasets are needed (MINDFUL data, Pun et al. 2024†, Dryad doi 10.5061/dryad.n2z34tn5s: two BrainGate2 participants, longitudinal).
- **Hypothesis E1:** similarity-gated retrieval never does worse than a cold start by more than 0.01 R² in the first 30 s, and does better when the similarity is high.
- **First experiment:** measure the distance between each session's first-30 s statistics and every earlier session's end state, and correlate it with the warm-start benefit observed in V1 (`results/phase6/…200421Z_learning`).
- **Risks:** with 6 sessions the correlation is weakly powered.

## F. Correction verification

- **Why it matters:** this is the sixth capability in the vision and the one V1 never achieved. Without verification, every correction is a guess.
- **What V1 cannot do:** H5 failed (utility sign LOFO AUROC 0.44–0.64). Gates did not separate helpful from harmful updates; G's harmful-share advantage flipped sign between development and reserved data.
- **Identifiability problem:** in open-loop recordings the user's intention is observed only through the same neural data that the decoder reads. Two decoders that explain the neural data equally well but output different velocities cannot be ranked from neural data alone. Verification needs either:
  - (i) a signal independent of the decoder: task context, outcome or error-related neural activity, or closed-loop behaviour;
  - (ii) structural assumptions: kinematic priors, or neural dynamics that constrain intention.

  State which one a method relies on.
- **Approaches:** shadow evaluation (run the candidate in parallel and accept it only if a pre-registered independent signal improves); neural self-consistency (decoded intention + dynamics model predicts held-out channels better); error-signal feedback (A3) as the verification signal; in closed-loop simulation, task success.
- **Hypothesis F1:** a held-out-channel prediction score ranks candidate corrections by their true R² change with Spearman > 0.3 on new validation data. If it does not, verification is not possible from neural data alone on H1, and that is a valid result.
- **First experiment:** compute held-out-channel likelihood for {static, U, U+gain} per window on H1 held-in, and correlate it with the label-based ΔR².
- **Risks:** the answer may be "not identifiable in open loop". Plan for that outcome.

## G. Independent validation

- **What is needed:**
  - a new confirmatory split never looked at;
  - real faults and error labels;
  - longer recordings;
  - closed-loop or simulated closed-loop feedback.
- **Candidate datasets:**

| Dataset | Use | Notes |
|---|---|---|
| FALCON M2 (DANDI 000953) | external replication of U and detectors | downloaded once (partially, 6.3 GB on disk) and deleted unanalysed; check Mac disk first |
| FALCON H2, M1 | other effectors/tasks | not yet acquired |
| FALCON private split (EvalAI) | single blind confirmation of a frozen V2 decoder | one submission per frozen method, owner approval, never for tuning |
| Wallace et al. 2023† | error detection with labels | monkey, CC BY 4.0, about 1 GB |
| Pun et al. 2024 MINDFUL data† | long-term instability, recalibration triggers | human, Dryad |
| BNCI 2015-013 (EEG ErrP) | feedback-noise studies only | not intracortical; never fused with H1 |

- **Rule:** do not expose the FALCON private evaluation data or use private benchmark feedback for iterative tuning.

## H. Future hardware integration (deferred)

Kept on the roadmap, not started until A–F are further along:
- **Real-time streaming:** a bin-level streaming API already exists (`StreamingFeatures`, `submission/falcon/neuroshift_decoder.py`). Add a ring-buffer ingestion interface with timestamps and dropped-packet handling.
- **Hardware-independent acquisition:** an abstract `AcquisitionSource` (spike counts or threshold crossings per channel, bin clock). Adapters for file replay, LSL, and vendor SDKs later.
- **Closed-loop simulation:** a simulated user that uses decoded velocity with feedback (for example a cursor-control simulator with intention models) to test co-adaptation and verification signals.
- **Hardware-in-the-loop validation:** replay recorded data through the acquisition interface on target hardware with timing checks.
- **Edge deployment:** the V1 decoder costs a median 21 µs per bin on CPU. Port the decoder and U to fixed-point or C, and measure.
- **Latency and fault-tolerance benchmarking:** p50/p95/p99 latency, behaviour under dropped bins, channel loss and clock jitter; a TracePilot-style fault-injection harness.

## Suggested order

1. C (headroom analysis) and F (identifiability analysis). Both are cheap, retrospective, and decide whether D and E are worth doing.
2. A (movement-conditioned target).
3. B (open-set).
4. E.
5. D.
6. G throughout.
7. H last.
