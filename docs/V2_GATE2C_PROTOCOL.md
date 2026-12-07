# Gate 2C protocol: Bayesian correction memory (proposed; awaiting owner approval)

**Status: proposed. Nothing here has been run.** No dataset will be downloaded and no development or confirmatory experiment will start until the owner approves this document and each acquisition listed in §8. The rationale is in `docs/V2_GATE2C_REVIEW.md`.

The research question is unchanged: can a decoder detect, identify, correct, adapt, learn and verify? The target cycle is **predict → recognise uncertainty → select a correction → obtain minimal feedback → learn → improve future decisions**. Previously learned corrections must be reused when a similar situation recurs.

## 1. Algorithm (frozen definition)

All operations are causal, run per 20 ms bin on one CPU core, and use no labels except arrived feedback payloads. The V1 decoder (causal filter, 4 lags at 160 ms, ridge readout) and U are unchanged and remain the baseline.

### 1.1 Class N: neural-observation faults (label-free)

- **Observation model (fit on source only).** Factor analysis on U-normalised smoothed rates: z_t = Λ f_t + ε_t, with ε ~ N(0, Ψ) and k = 10.
  - Latent estimate f̂_t: two iterations of Huber-reweighted generalised least squares, so a faulty minority of channels cannot capture the latent.
  - Per-channel leave-one-out prediction ẑ_{i,t} and its predictive SD s_i come from a closed-form rank-one downdate, at O(Ck) cost per bin.
- **Innovation.** r_{i,t} = (z_{i,t} − ẑ_{i,t}) / s_i. Its exponentially weighted mean and second moment use a 1 s half-life.
- **Detect.** Channel i is flagged when its EW χ² statistic exceeds τ_N. τ_N is fixed on clean source data so that at most one channel flag occurs per 10 min across all channels.
- **Correct (continuous).** For each flagged channel, recursive least squares with a 5 s half-life fits z_i ≈ a_i ẑ_i + b_i. q_i is the EW innovation-variance ratio.
  - If a_i ≥ 0.2 and q_i ≤ 4, apply the affine correction z̃_i = (z_i − b_i)/a_i.
  - Otherwise impute z̃_i = ẑ_i.
  - The decoder reads z̃. The type label (dropout, gain, offset, noise, unresolved) is reported for analysis but does not gate the correction.
- **Verify (label-free).** One second after a correction is applied, the corrected channel's EW χ² must fall below τ_N and the population normalised innovation must not rise. Otherwise the correction is reverted and the episode is recorded as *failed*. Identifiability assumption: at most 25% of channels are faulty and the clean rows of Λ have full column rank. This is checked online, and the module abstains when it fails.
- **Memory M_N.** Each episode stores:
  - the fault signature: channel-indexed (a_i, b_i, log q_i) from the first 1 s after detection;
  - the final θ_i;
  - whether it was verified or failed;
  - its timestamp.

  At a new detection, the nearest *verified* episode within radius h_N is retrieved. Its θ becomes the recursive-least-squares prior, with covariance ×4. h_N is fixed on source simulations as the 5th percentile of distances between *different* faults. An episode that failed in a matching context is never re-applied. If nothing lies within h_N, the module abstains and estimates from scratch.

### 1.2 Class B: behavioural (output-space) errors (needs feedback)

- **Context.** c_t is one of five source quintiles of the trailing 1 s inferred movement probability. This is the minimal representation, chosen because Gate 2B found movement state was the only informative group.
- **Correction (continuous).** ŷ_t = clip(m_{c_t}, 0, 2) · U_t, where the gain posterior in each cell is N(m_c, v_c). The posterior mean is the expected-squared-loss minimiser.
- **Feedback.** Uniform valid-bin anchors, the same simulator as Gate 2B: one recorded kinematic vector, 5 s delay, at most one query per 5 s.
- **Query policy.** Uncertainty-triggered: query only if v_c > v_q = 0.05² for the cell holding most of the window. The comparison arm queries on a fixed 5 s schedule.
- **Update when an anchor arrives (conjugate, O(1)).** 1/v_c ← 1/v_c + U'MU/σ², then m_c ← v_c (m_c,old/v_c,old + U'MY/σ²). σ² is the source residual variance. A forgetting variance ω per second is chosen on source from {0, 1e-4, 1e-3}.
- **Verify (prequential).** Before each anchor is used to update, record d = loss(U) − loss(m_c U) at the anchor bin. This is unbiased for window utility under uniform sampling (Gate 2B identity). For each cell:
  - "verified" when the 90% lower bound of the running mean of d is above 0;
  - "harmful" when the 90% upper bound is below 0. The cell then reverts to gain 1, and that cell-and-context is stored as a harmful episode.
- **Memory M_B.** For each session, store the cell posteriors and a session key κ. κ is the U normalisation shift after 30 s, projected on the source top-10 PCs, plus three decoded-speed quantiles.
  - At a new session, after 30 s, form a kernel-weighted pooled prior over stored sessions: w_j = exp(−d²/2h²), with h the source median inter-session distance, and each stored precision multiplied by w_j × 0.25.
  - If max w_j < 0.1, abstain and use the source prior.
  - A cell stored as harmful in a similar context starts at gain 1, with its uncertainty kept.
- **Task-informed variant (only for datasets with targets).** A ReFIT-style pseudo-anchor ‖U_t‖ · unit(target − cursor) is available every bin with no query. It is treated as a noisy anchor with its own source-calibrated σ². Its validity is an assumption tested against outcomes, not a given.

### 1.3 Arms, all on the identical decoder and bins

| Arm | Definition |
|---|---|
| U | V1 baseline |
| Fixed | Source-selected fixed gain (Gate 2/2B family) |
| NoMem | Bayesian correction from the source prior every session or fault, with no memory |
| CarryAll | Retains all previous posteriors or θ without similarity gating |
| **Selective (primary)** | Similarity-gated, verified memory, as defined above |
| RandomMem (negative control) | Retrieves a random stored episode, or permutes the cell mapping of the retrieved prior |
| Oracle (not deployable) | True fault parameters, or the per-session label-fitted g*(c) |
| Gate 2B selector | Retained failed baseline, reported only |
| EW-ratio / MAP-without-P | Ablations: same mean as RLS, without retained uncertainty (review §8) |

**Feedback-efficiency arms** (class B; every arm has the same anchor simulator, delay and decoder):

| Arm | Learning | Retained experience | Query rule |
|---|---|---|---|
| F0 no learning | none (U, or Fixed) | none | none |
| F1 learning, no retention | per-cell RLS reset every session | none | periodic, every 5 s |
| F2 continual | per-cell RLS carried within and across sessions (CarryAll) | all | periodic |
| F3 selective reuse | per-cell RLS with similarity-gated, verified retrieval | selective | periodic |
| F4 uncertainty-triggered | F3 | selective | query only if v_c > v_q |
| F5 random, matched budget | F3 | selective | random query times, **same query count per session as F4** |
| F6 uncertainty, no memory | F1 | none | v_c > v_q |

F4 against F5 separates "where to ask" from "how many labels". F4 against F6 separates "experience" from "querying". Improvement from more labels alone is never counted as learning: every learning claim compares arms at equal query counts or reports gain per query.

## 2. Data roles

- **Development (familiar, exploratory):** FALCON H1. S0/S1 are the source for every fit and threshold; S2–S5 are development replays. Class N uses injected faults on the real recordings, clearly labelled synthetic. Class B uses simulated anchors from recorded kinematics. H1 results cannot pass a confirmatory criterion.
- **Confirmatory (untouched; needs acquisition approval):**
  - **LINK** (DANDI 001201): the first 5 sessions are burn-in and source, and the next ≥ 20 chronological sessions are confirmatory. They provide real recurring channel changes for class N and many sessions for memory in class B.
  - **MINDFUL** (Dryad): task-informed class B and outcome verification, *only if* a causal-feature audit passes. Otherwise exploratory.
  - Session lists, file hashes and splits are committed before any confirmatory file is opened.
- S6–S12 and private FALCON feedback remain prohibited.

## 3. Experiments

- **E0, engineering.** Tests:
  - causality (future perturbation invariance);
  - label isolation;
  - leave-one-out downdate equals brute force;
  - conjugate update equals batch MAP;
  - innovation calibration on synthetic clean data;
  - memory load changes outputs, while a trigger-only sham does not;
  - abstention at the radius;
  - a harmful episode is never re-applied;
  - per-bin latency.

  Synthetic end-to-end smoke.
- **N1, recurring neural faults.**
  - Each stream contains three occurrences of the same fault on the same channel set, one *different* fault as a control, and clean periods.
  - Known types: dropout of 10% of channels, gain ×0.5 on 15%, offset, noise burst. Unseen type: crosstalk.
  - Confirmatory runs use LINK sessions with natural faults *and* the same injections.
  - Natural LINK channel changes are scored with label-based ΔR² only, since their ground-truth parameters are unknown.
- **B1, learning with minimal feedback across sessions.** Chronological sessions, identical anchor simulator and budget for every arm.
- **S1, shorter horizon (H1, diagnostic only).** The same class B mechanism with 0.2 s context cells and decisions, reported against the 1 s version. Not eligible for any success criterion on H1, which has no same-window signal (review §9).
- **T1, task-informed (MINDFUL).** Pseudo-anchors versus explicit anchors versus none. Outcome metrics are time-to-target and path efficiency, with targets as an independent verification signal. Exploratory unless the causal audit passes.

**Separating learning from earlier detection.** Every recovery metric is aligned to the *detection time* of each occurrence. Learning means a smaller post-detection error integral, faster parameter convergence (|θ̂ − θ|), fewer queries or fewer repeated harms on the 2nd and 3rd occurrences, at equal or better detection delay. A shorter delay alone does not count.

## 4. Pre-registered success criteria (confirmatory data; development results are reported but cannot pass)

**Statistics:**
- Paired, session-level or fault-instance-level comparisons.
- 95% moving-block bootstrap within sessions, using 30 s blocks.
- Exact sign tests across sessions.
- No pooled-window significance.

| ID | Capability | Criterion |
|---|---|---|
| N-detect | Detect | Median detection delay ≤ 2 s for faults affecting ≥ 5% of channels; false alarms on clean data ≤ 1 per 10 min per session |
| N-identify | Identify | Reported type correct for ≥ 80% of known-type episodes; unseen crosstalk *not* assigned a known type in ≥ 50% of episodes |
| N-correct | Correct | Median recovered fraction (R²_Sel − R²_U)/(R²_Oracle − R²_U) ≥ 0.5 per known type, with ΔR² vs U 95% lower bound > 0; clean-stream ΔR² ≥ −0.005 |
| N-verify | Verify | ≥ 90% of verifier-accepted corrections have label-based utility > 0; ≥ 80% of deliberately wrong sham corrections are rejected |
| N-learn | Learn | Post-detection error integral on 2nd/3rd occurrences ≤ 50% of NoMem's, lower bound > 0, with harmful corrections not increased; RandomMem not better than NoMem; retrieval rate on the different-fault control ≤ 10% |
| B-improve | Correct/Adapt | Selective ΔR² vs U ≥ +0.01 median across confirmatory sessions, positive in ≥ 70% of sessions (exact sign test p < 0.05), and not below Fixed |
| B-safe | Fewer harmful corrections | Harmful-window share (u < −0.02 vs U) ≤ Fixed's; repeated mistakes (harmful windows in cells already marked harmful) < NoMem's |
| B-feedback | Less feedback | Queries to reach 90% of NoMem's final session gain are ≥ 30% fewer for Selective than NoMem (uncertainty arm), paired lower bound > 0; RandomMem not better than NoMem; queries per session decrease with session index for Selective (Spearman upper bound < 0) |
| B-uncertainty | Recognise uncertainty | Central 90% posterior-predictive intervals for anchor-level utility cover 0.85–0.95 |
| B-verify | Verify | Cells declared "harmful" by the prequential test have oracle g* on the U side (\|g* − 1\| < \|m − 1\| or opposite sign) with precision ≥ 0.8 |
| F-eff | Feedback efficiency | Cumulative learning benefit per query (area under ΔR² vs queries) for F4 ≥ 1.3 × F6 and ≥ F5 at equal query count, paired lower bound > 0 |
| RT | Real-time | Per-bin latency p99 ≤ 1 ms on one core (V1 reference median 21 µs); memory ≤ 10 MB |

Claims are made per capability. A failed criterion is reported with the same prominence as a pass. Passing B-feedback but not B-improve, for example, would mean memory saves queries but does not improve decoding.

## 5. Falsification and fixed interpretations

- **Learning is not supported** if Selective does not beat NoMem on N-learn or B-feedback, or if RandomMem matches Selective. The latter would mean any prior helps, not *relevant* experience.
- **Negative transfer** is confirmed if CarryAll is worse than NoMem; that result is retained.
- **Class B correction has no generalisable structure** if Fixed ≥ Selective with fewer queries. The fixed correction then remains the recommendation.
- **The verification claim is limited to class N** if N-verify fails while N-correct passes.

## 6. Integrity rules

These carry over from Gates 2/2B:
- freeze implementation, configuration and source-selected settings before any confirmatory read;
- one confirmatory run per dataset;
- preserve failed and interrupted runs;
- no target-driven refits;
- stop immediately on any leakage, a hash mismatch or a RuntimeWarning;
- injected, simulated-feedback and natural results are always labelled separately;
- no LLM, natural-language component or external agent in the operating loop.

## 7. Resources

| Stage | CPU s | New bytes |
|---|---|---|
| E0 and H1 development | 3600 | 300 MB |
| LINK confirmatory (N1 + B1) | 3600 | 400 MB results, plus the data subset |
| MINDFUL T1 | 1800 | 200 MB results, plus about 412 MB data |

Data lives in the cloud workspace, not the Mac (disk at 97%).

## 8. Approvals requested

1. This protocol, and development on H1 S0–S5 (E0, N1-dev, B1-dev).
2. Acquisition of a LINK subset: about 25 sessions. Size will be estimated from the DANDI manifest before download, roughly 1 GB on average metadata, and stays in the cloud workspace.
3. Acquisition of MINDFUL (about 412 MB) and a causal-feature audit before any T1 analysis.

No confirmatory file is opened before items 2–3 are approved *and* the development freeze is committed.
