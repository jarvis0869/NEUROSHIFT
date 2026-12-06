# Gate 2B: Experiment A failed. Interpretation and recommendation

Status 2026-12-06. Numbers are copied from `docs/V2_GATE2B_RESULTS.md`, which `benchmarks/neurobench/v2/gate2b_report.py` generates from `results/v2/gate2b/20261206T214544Z_source` and `results/v2/gate2b/20261206T214824Z_A`. Every figure here comes from real FALCON H1 recordings in offline replay. The A1 tier's feedback is simulated from recorded kinematics.

## 1. Outcome

**Question:** can NeuroShift predict, before applying it, whether a correction will help in the next second?

**Answer: not with this design.** No tier passed the pre-registered gate on either session.

- **A0 (neural-only)** failed every accuracy, calibration and interval criterion on S2 and S3.
- **A1 (noiseless anchor feedback, 5 s delay)** also failed everything except history superiority on S3.
- B and C were not executed (`*_B_skipped`, `*_C_skipped`).

Nothing was refit after the target read. A single S2/S3 read exists, and the driver refuses a second one.

| Next-1 s window, ρ = 0.75 | S2 | S3 | Gate |
|---|---|---|---|
| A0 Spearman / AUROC | 0.095 / 0.573 | 0.198 / 0.621 | ≥ 0.30 / ≥ 0.65 |
| A1 Spearman / AUROC | 0.177 / 0.636 | 0.184 / 0.606 | ≥ 0.30 / ≥ 0.65 |
| Movement-only control AUROC (2 features) | **0.700** | **0.703** | model must beat it by ≥ 0.05 |
| ECE, beneficial head, A0 / A1 | 0.350 / 0.248 | 0.251 / 0.161 | ≤ 0.10 |
| 90% interval coverage, A0 / A1 | 0.780 / 0.785 | 0.807 / 0.790 | 0.85–0.95 |
| Decision policy coverage, A0 / A1 | 0.0 / 0.0 | 0.0 / 0.012 | ≥ 0.20 (F2) |

The criteria were evaluable on both sessions: S2 had 128 beneficial and 186 harmful windows, S3 had 141 and 128, and each had 13–14 thirty-second blocks.

## 2. Why it failed

**(a) Almost all of the predictable utility is movement intensity.**
- The two-feature movement model (inferred movement probability and output energy) is the best predictor of next-window benefit, at AUROC 0.70 in both sessions.
- The 80-feature A0 model is worse: 0.57 and 0.62. Its margin over movement is negative, with block-bootstrap intervals entirely below 0 (S2 [−0.188, −0.075], S3 [−0.132, −0.030]).
- The strongest negative control was a permutation of utilities within movement quintiles, at AUROC 0.52–0.56. The model's margin over it has a lower bound below zero in every tier and session.
- So once movement is accounted for, the context features carry no usable information about which correction will help.
- The source-only calibration fold had already shown the same ordering before the target read (A0 0.670 vs movement 0.692; recorded in the research log at the freeze).
- With 324 source fitting windows, the additional groups add variance, not signal.

**(b) The part of utility that is not intensity does not persist to the next window.** From the exact identity u_ρ = 2ρA − ρ²B:
- B is the energy of the correction. It is computable from the decoder output and follows movement.
- A is the alignment between the decoder's residual (Y − U) and the correction direction.
- The lag-1 autocorrelation of ρ.75 utility is 0.67 and 0.66 at 0.2 s, but **−0.11 and −0.06 at the 1 s action horizon** (source: −0.09). The best candidate changes in 69–71% of consecutive 1 s windows.
- The privileged diagnostic isolates A. Combining the predicted A with the *observed* future B gives AUROC 0.43 and 0.40 (A0). Knowing B does not help, so the unpredictable quantity is A.

**(c) Delayed feedback cannot fix non-persistence.**
- Perfect, noiseless anchors that arrive after 5 s moved AUROC by +0.06 on S2 and −0.02 on S3. That is still below movement-only.
- A label oracle that sees each window's true utility one window late is *worse than doing nothing*: R² changes by −0.028 (S2) and −0.008 (S3) against U.
- This repeats Gate 2's "perfect previous-window feedback is insufficient" finding, now under a locked, pre-registered test.

**(d) The models are over-confident on new sessions.**
- Beneficial-head ECE is 0.16–0.35, and harm-head ECE is 0.21–0.37.
- Central 90% intervals cover only 78–81% of outcomes.
- The safety-gated policy therefore almost never accepts a correction, so policy R² equals U's.

**(e) The headroom exists; it just isn't forecastable.**

| R² on identical bins | S2 | S3 |
|---|---|---|
| U | 0.156 | 0.186 |
| Fixed ρ = 0.5 (best fixed in hindsight) | 0.172 | 0.218 |
| Source-selected fixed ρ = 1.0 | 0.145 | 0.205 |
| Current-window oracle (not deployable) | 0.241 | 0.290 |
| 60 s supervised prefix reference | 0.195 | 0.219 |

A fixed correction still beats every adaptive choice tested, as in Gate 2. The source-selected fixed ρ (1.0) was worse than U on S2, so even choosing a single fixed strength transfers imperfectly across sessions.

**Retained contracts also fail:**
- Historical F1: pooled AUROC 0.56 on both sessions.
- F3 genuine-error detection: equal-energy-stratum AUROC 0.58 and 0.52, versus 0.58 and 0.61 for movement-only.

## 3. Which factor is limiting?

- **Algorithm (learner).** It is not the main limit inside this envelope:
  - three model families and ten feature-group variants all sit at or below movement-only;
  - the dynamics, ensemble, direction and adaptation groups add nothing reproducible;
  - even the label oracle with a one-window delay loses.

  A richer learner fit on the same 324 windows would chase the same absent signal. This is a finite test, not a proof that no model can do it.
- **Information available at decision time: this is the binding limit.** In open-loop H1 replay, the residual alignment A_{k+1} is not forecastable from H_k, whether H_k is neural data alone or includes delayed outcome feedback. The benefit of an amplitude correction one second ahead depends on where the attempted movement goes next. That is the very quantity being decoded, so the observation history cannot reveal it.
- **Dataset and task.** H1 has no task targets, no user response to our outputs and no closed loop. Nothing observable *within the window being decided* constrains A except the labels themselves.

## 4. Recommendation (not executed; needs approval)

1. **Stop "predict, then select" for amplitude corrections.** The evidence says the only predictable structure is movement state. It belongs *inside* a correction applied continuously at the error's own time scale, not in a 1 s-ahead selector.

   Proposed **Gate 2C**: a source-fit, causal, movement-state-dependent output correction, i.e. gain as a fixed function of the decoder's own speed estimate and its first difference. Compare it against U and fixed ρ under the same metrics and harm rule.

   This is a small, testable algorithmic change motivated directly by (a) and (b). It does not claim self-verification.
2. **Use untouched data for confirmation.** H1 has no clean sessions left for this: S2/S3 were used here, S4/S5 in Gate 2, and S6–S12 are prohibited. The candidates are FALCON M1/H2 (same benchmark, open data) or the MINDFUL release, which has targets. Both need a metadata-first review, a pre-registered split and your approval before any download.
3. **For the Verify capability:** the minimum identifying information is a signal about the *same* window, such as a known target (ReFIT-style intention priors) or an independently calibrated error signal. That points to closed-loop datasets with targets and outcomes (Wallace/Benyamini, MINDFUL, Hahn/Stein; see `docs/V2_GATE2B_DATASET_REVIEW.md`), not to more delayed feedback on H1.

Nothing beyond Experiment A has been run. B and C remain unexecuted, as the protocol requires.
