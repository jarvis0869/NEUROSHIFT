# Gate 2C review: why the earlier algorithms failed, and the simplest mechanism that could self-correct

Status 2026-12-06. Analysis and literature only. No experiment has been run for Gate 2C. The research question is unchanged: can a decoder autonomously **detect, identify, correct, adapt, learn from and verify** its own errors? This document challenges the *algorithms* used so far. The accompanying pre-registration is `docs/V2_GATE2C_PROTOCOL.md`.

## 1. What the evidence rules out

| Finding (artifact) | Consequence for the algorithm |
|---|---|
| Ungated running normalisation U: +0.059 R² on 7/7 reserved sessions (`results/final/`) | Keep U as the adaptation baseline; it is the one verified component. |
| Gates on U never beat U (V1, Gate 2) | Do not gate adaptation that already helps on average. |
| Large decoding error ≈ fast intended movement (V1 Phase 2–3) | Raw error magnitude is a movement detector, not a failure detector. |
| Injected-fault attribution F1 0.91, but unseen faults never "unknown" (V1 Phase 4) | Classifying causes into a fixed library is brittle. Prefer models whose residuals measure "does not fit" directly. |
| Gate 2B: next-1 s ρ.75 utility AUROC 0.57/0.62 (neural), 0.64/0.61 (with anchors); movement-only 0.70; lag-1 autocorrelation −0.11/−0.06 at 1 s, 0.67/0.66 at 0.2 s (`results/v2/gate2b/20261206T214824Z_A`) | Forecasting **per-window** utility is the wrong target. The window-specific part does not persist; only a movement-state-conditioned average does. |
| Fixed ρ.5 beats U on S2/S3 (+0.016/+0.032), as on S4/S5 in Gate 2 | A stable, state-dependent systematic error exists and is learnable. |
| Gate 1: neural-only verification of output-space corrections is impossible under unrestricted mapping change (`docs/V2_GATE1_IDENTIFIABILITY.md`) | Output-space corrections need an identifying signal: labels, anchors or task semantics. Input-space corrections can be identified from channel redundancy. |
| V1 Phase 6: warm start hurt; memory helped only on a recurring injected bias | Memory must be **selective**, must carry **uncertainty**, and must be **verified on reuse**. |

## 2. The reformulation that the evidence points to

Write the decoder's error in the movement state c (a few source-defined bins of decoded speed or movement probability) as

    Y_t = g*(c_t) U_t + e_t,      E[e_t U_t' M | c_t] = 0,
    g*(c) = E[U'MY | c] / E[U'MU | c].

For the gain family, Gate 2B's per-window utility is u_ρ(k) = 2ρA_k − ρ²B_k, with A_k = Ā(c) + η_k. Gate 2B asked the system to forecast A_{k+1}, which is dominated by the non-persistent η. The quantity that *is* stable is the conditional mean Ā(c), equivalently g*(c). It can be estimated by **pooling** feedback within a context rather than predicting it window by window.

Two consequences follow, both standard results for linear-Gaussian models:

1. **Continuous correction replaces discrete selection.** With a Gaussian posterior g(c) ~ N(m_c, v_c), the correction that minimises expected squared loss is the posterior mean m_c. The expected excess loss relative to the oracle g*(c) is v_c E[U'MU | c], which shrinks as evidence accumulates. Uncertainty therefore *shrinks* the correction toward the prior instead of triggering an all-or-nothing accept/reject rule. That rule is what made the Gate 2B policy abstain in 99–100% of windows.
2. **Feedback is needed only where the posterior is uncertain.** The information an anchor adds to cell c is U_t'MU_t / σ². Querying only when v_c exceeds a threshold (uncertainty sampling) makes the number of queries fall as knowledge accumulates. A good prior from memory reduces it further: reaching variance v needs n ≈ σ²(1/v − 1/v_prior) observations.

**Memory as a prior, with the negative-transfer condition made explicit.** Retrieving a past posterior N(m_mem, v_mem) as the prior lowers the evidence needed. If the retrieved mean is wrong by δ, the estimate is biased by δ·(1/v_mem)/(1/v_mem + n/σ²) until fresh evidence overrides it. Retrieval helps when δ² < v_mem roughly, and hurts otherwise. Hence:

- (i) inflate retrieved variances by a fixed source-chosen factor;
- (ii) retrieve only from similar contexts, using a similarity kernel with an abstention radius;
- (iii) keep verifying the retrieved correction against new evidence and drop it when the evidence contradicts it.

V1's warm start, which carried a state without uncertainty or similarity, is the case that fails.

## 3. Two error classes with different identifiability

| | Class N: neural-observation faults | Class B: behavioural (output-space) errors |
|---|---|---|
| Examples | Channel dropout, gain/offset change, noise burst, remap, slow drift | Systematic under/overshoot by movement state; direction errors |
| Identifiable without labels? | Yes, when the faulty channels are a minority: the clean channels identify the latent state, so each channel's expected activity is known (Gate 1 "stable channel anchors": a full-column-rank clean subset fixes the gauge) | No (Gate 1 impossibility). Needs anchors, task targets or an independent error signal |
| Persistent? | Yes (seconds to days); recurs on the same electrodes | The state-conditioned mean is persistent (fixed ρ helps across sessions); the per-window part is not |
| Label-free verification | Yes: after correction, the channel's innovations should return to their source distribution | Only with feedback: test each anchor against the current correction before learning from it (prequential), which gives an unbiased benefit estimate (Gate 2B uniform-anchor identity) |
| Natural examples in H1 | Mostly slow drift, which U handles; other faults are rare, so injected faults are needed in development | Present (fixed ρ.5 helps) |

Treating these classes separately is the main structural change. Earlier gates mixed them: neural-only scores were asked to verify output-space corrections.

## 4. Candidate simple mechanisms, judged against the requirements

| Mechanism | Used for | Why chosen or not |
|---|---|---|
| Exponentially weighted innovation statistics | Class N detection | O(C) per bin; normalised by the model's own predicted variance, so not confounded with movement speed. **Chosen.** |
| Recursive least squares with forgetting, i.e. a Kalman filter on a random-walk parameter | Class N per-channel affine correction θ_i = (a_i, b_i) | The exact Bayesian posterior mean under Gaussian assumptions; constant memory per channel. **Chosen.** |
| Context-conditioned correction table, conjugate Gaussian per cell | Class B gain g(c) | Gate 2B shows movement state is the only informative context, so a 5-cell table is the minimal representation. Closed-form updates and uncertainty. **Chosen.** |
| Nearest-neighbour episodic memory with abstention radius | Retrieval of verified past corrections (class N fault signatures; class B session keys) | The library is small (tens of episodes); no training; abstention is natural. **Chosen.** |
| Regularised online (MAP) updates | Same as above | Identical means to the Gaussian posterior (Gate 2B anchor algebra). Subsumed; not a separate arm. |
| Contextual / delayed bandits | Selection | Open-loop replay has no action-dependent outcomes; exploration assumptions without new information (Gate 2B §6). **Not chosen.** |
| Learned utility forecasters (ridge, factorised, additive) | Per-window selection | Failed Gate 2B. **Retained only as baselines.** |
| Deep latent models (LFADS/NDT-style), EWC, HMM recalibration | Representation or continual learning | Heavier, need more data, and are not needed to test the core question. The HMM approach of Wilson et al. is relevant once task targets are available. **Deferred.** |
| ReFIT / retrospective target inference pseudo-labels | Class B feedback without explicit queries | Requires known targets (closed-loop datasets). **Chosen for the task-informed arm only.** |

## 5. Closest existing work (novelty is not claimed)

- **Continuous decoder adaptation.** Closed-loop decoder adaptation already updates decoder parameters at every time step: recursive maximum likelihood adapts a Kalman decoder continuously with a single half-life parameter (Dangi et al., Neural Computation 26(9), 2014, doi 10.1162/neco_a_00632). It needs intention estimates from a closed-loop task. NeuroShift's class B arm is a narrower version: a few state-conditioned gains, from sparse feedback, plus memory.
- **Adaptive offset correction.** MOCA adaptively corrects the offset terms of a Kalman decoder by penalised maximum likelihood. It was evaluated retrospectively on data from two people with tetraplegia, and left error unchanged where the non-adaptive filter already worked (PMC4117314). This is close to the class N offset component.
- **Carrying parameters across days.** Long-term closed-loop adaptation that carries decoder weights across sessions produced "plug-and-play" ECoG control (Silversmith et al., Nat. Biotechnol. 39:326–335, 2021, doi 10.1038/s41587-020-0662-5). This is the carry-all memory arm, without selection or verification.
- **Recognising the environment and reusing a matching controller.** Multiple-model adaptive control combines fixed and adaptive models with switching and tuning (Narendra and Balakrishnan, IEEE TAC 42(2):171–187, 1997, doi 10.1109/9.554398). MOSAIC-style motor learning pairs forward and inverse models and learns which pair suits the current context (Wolpert and Kawato, Neural Networks 11:1317–1329, 1998; Haruno, Wolpert and Kawato, NIPS 11, 1998). NeuroShift's selective memory is in this family.
- **Kalman decoding.** The Kalman filter gives recursive Bayesian decoding with linear-Gaussian likelihood and prior (Wu et al., Neural Computation 18:80–118, 2006).
- **Other related work** already in `docs/RELATED_WORK.md`: ReFIT (Gilja 2012), RTI (Jarosiewicz 2015), HMM recalibration (Wilson et al. 2025), manifold alignment (Degenhart 2020), NoMAD (Karpowicz 2025), error decoding (Even-Chen 2017; Wallace 2023), MINDFUL (Pun 2024).

Each component exists in prior work. The proposed contribution is a specific combination and a falsifiable test:

- class-separated identification;
- label-free verification for class N;
- prequential verification for class B;
- verified, similarity-gated memory with explicit uncertainty.

Whether this combination is new, and whether it works, is exactly what has to be established by comparison and independent validation.

## 6. Data needed, and what each dataset adds

Metadata below comes from `docs/V2_GATE2B_DATASET_REVIEW.md` (retrieved 2026-12-05) and must be re-verified before acquisition.

| Dataset | What it adds for this question | Status |
|---|---|---|
| FALCON H1 S0–S5 (have) | Development only: real neural recordings, attempted-kinematics anchors; injected class N faults; natural class B structure | Familiar; not validation |
| LINK (DANDI 001201, CC-BY 4.0, one monkey, 312 sessions over about 3.4 years, about 12.6 GB total, file subsets possible) | **Real** recurring channel changes and many sessions. This tests class N detection on natural faults and memory across many sessions, which H1's six short sessions cannot | Untouched; download needs approval |
| MINDFUL (Dryad CC0, about 412 MB, two people, 6 and 15 sessions) | Closed-loop cursor with target vectors and outcomes. Gives **task-informed pseudo-anchors** (free feedback) and outcome-based verification for class B | Untouched; released threshold crossings are non-causal, so a causal-feature audit is required |
| Wallace/Benyamini 2023 | Real, labelled execution errors in closed-loop finger control: true error events for detection | Licence/size unverified |
| FALCON M2 (DANDI 000953) | Same-benchmark replication of the class B arm | Untouched; about 6–15 GB; disk constraint |

H1 alone can test the *mechanism*: class N on injected faults, class B with simulated anchors. It cannot test autonomy on real faults, or verification with free task feedback.
