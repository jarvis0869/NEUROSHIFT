# Gate 2C development review: what the Bayesian correction memory did on H1

Status 2026-12-06. Every number is copied from `docs/V2_GATE2C_DEV_RESULTS.md`, which `benchmarks/neurobench/v2/gate2c_report.py` generates from `results/v2/gate2c/20261206T223504Z_source` (S0/S1) and `results/v2/gate2c/20261206T223554Z_dev` (S2–S5, read once).

**Evidence class.** H1 S2–S5 are familiar sessions, so this is development evidence. Nothing here can pass a confirmatory criterion, and no novelty or autonomous self-verification is claimed. Feedback is simulated anchors drawn from recorded kinematics. Faults and the two scenario manipulations are synthetic injections on real recordings.

## 1. Outcome against the pre-registered criteria (development-level reading)

| Criterion | Development result | Reading |
|---|---|---|
| B-improve (decoding) | Learning arms ΔR² vs U ≈ 0. Selective averaged over 24 orders: −0.002, −0.004, −0.000, +0.001 by session position. Fixed source prior: −0.009 | **Not met** |
| B-safe (fewer harmful corrections) | Harmful-window share falls with experience for Selective: 0.456 → 0.266 → 0.089 → 0.089. NoMem stays flat (0.45–0.48), as do CarryAll (0.45–0.48) and RandomMem (0.46–0.50); Fixed is 0.551 | **Indication met** (with the negative-transfer caveat below) |
| B-feedback (less feedback) | The uncertainty trigger never withheld a query: 91, 87, 93, 92 queries, identical to periodic. No arm reached occupancy-weighted gain error ≤ 0.05 | **Not met** |
| B-uncertainty (calibration) | Anchor-level 90% interval coverage 0.70–0.84 | **Not met** (over-confident) |
| B-verify | One cell declared harmful, consistent with the oracle | Too few cases to evaluate |
| N-detect | Offset, noise and unseen crosstalk detected 12/12 each, median 0.93, 0.78 and 0.94 s. Dropout and gain 0/12. Clean false alarms 0, 0, 1.25 and 1.28 per 10 min | **Partly met** |
| N-correct | Median recovered fraction: noise +0.32, crosstalk +0.50, offset −0.02. Clean-stream ΔR² ≥ −0.0014 | **Partly met** |
| N-identify, N-verify, N-learn | No episode was recorded (bookkeeping defect, §3) | **Unevaluable** |
| RT (latency) | Per-bin latency was not instrumented in this run | **Not measured** |

## 2. What learned and what did not

- **The reusable knowledge was *where not to correct*, not *how much to correct*.**
  - Selective memory suspends cells that earlier, similar sessions marked harmful. That cut harmful windows by about 80% in later sessions without lowering R².
  - RandomMem (the same evidence with permuted cells) produced no reduction, so the effect is cell-specific experience, not a generic prior.
  - Selective_random_matched, which has the same memory but random query timing, shows the same pattern (0.484 → 0.090). This is the clearest development-level sign so far that previous mistakes changed later decisions.
- **Gain magnitudes did not transfer.**
  - The per-session oracle gain g* is unstable across sessions. In cell 0 it was 0.81, 0.81, 0.00 and 1.66 for S2–S5; in S4, cells 0–1 have g* ≈ 0.
  - The learned gains saturated at the clip value 2.0 in cells 1–3 of every session, while g* ranged 1.05–1.81.
  - Two causes, both recorded before the development read:
    1. The source prior (2.28, 2.83, 2.66 in moving cells) came from single-session fold decoders, which are more shrunk than the deployed S0∪S1 decoder.
    2. One-bin anchors carry little information per query, so about 18 anchors per cell barely move a wide prior.
- **Uncertainty-triggered feedback gave no benefit.** The posterior SD never fell below the query threshold (0.05) within a session. As the owner asked, this is reported and the mechanism should be **simplified away** (periodic feedback) unless more informative feedback becomes available.
- **Negative transfer occurred, and is preserved.** In the contradiction scenario (S4 outputs ×0.5, invisible to the neural session key), Selective suspended the very cells that now needed correction. It gained +0.016 R² where NoMem and Fixed gained +0.066 to +0.067. Verification did not reinstate the cells fast enough. A neural-only context key cannot detect an output-space change, as Gate 1 predicted.
- **Context change:** S5 with a 30% channel shift lowered retrieval weights from 0.81–0.91 to 0.28–0.41. That was below the suspension weight (0.5) but above the abstention weight (0.1). Selective then behaved like NoMem (+0.008), which is the intended fallback.
- **Ablations:**
  - Removing verification gating (NoUncertainty) kept harmful share at 0.52–0.53 in every position, so prequential verification plus harm memory carries the safety effect.
  - The EW-ratio estimator (no prior, no uncertainty) had lower early harm (0.28–0.40) but no consistent R² gain.

## 3. Class N: assumption check and a defect

- **Redundancy assumption weak.** The 10-factor model leaves a median noise variance of 0.993 of each channel's U-normalised variance. Channels share little predictable variance at 20 ms, so leave-one-out predictions are weak. This is consistent with detection of large additive faults (offset, noise, crosstalk; channel precision 0.87–0.89) and with no detection of dropout or gain on these low-rate channels.
- **Physical faults vs intention errors.** The observer reads only neural data. An output-space error (the contradiction scenario) cannot trigger it by construction, and channel faults can. The separation holds by design, but class N's own sensitivity is limited to large additive faults.
- **Defect (implementation, not a scientific result).** An episode closed only when *no* channel anywhere was flagged. Natural flags (0.8–2.4% of channel-bins on clean streams) kept an episode open, so later faults never formed episodes. No verification, type labels or memory ran, and Selective and RandomMem are identical to NoMem. Detection and correction results are unaffected.
- **Under the one-shot rule, it is not fixed and rerun without owner review.**

## 4. Recommended amendments (not executed; need approval)

1. **Class N bookkeeping fix.** Close an episode when *its own* channels are released. Rerun class N development only, on the same frozen observer.
2. **Class B prior from the deployed decoder.** Nested out-of-fold estimates on S0/S1 (the Gate 2B construction) instead of single-session fold decoders.
3. **Simplify.** Drop uncertainty-triggered feedback (no benefit observed). Keep periodic feedback, prequential verification and harm memory.
4. **Make suspension overridable.** A suspended cell is reinstated when its own shadow benefit becomes significantly positive (the existing prequential test), addressing the observed negative transfer.
5. **More informative feedback.** One-bin anchors are too weak to learn gain magnitudes in about 100 s sessions. Task-informed feedback (targets in closed-loop data) is the identified route. MINDFUL and LINK remain blocked on licence and causality verification and on a cloud transfer route (`docs/V2_GATE2C_DATA_STATUS.md`).

Amendments 2–4 change the algorithm after seeing development data. They would need a fresh pre-registration and, eventually, untouched data before any claim.
