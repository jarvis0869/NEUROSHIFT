# V3 research protocol: self-correction on PRI-T (draft for approval)

Date: 2026-12-06. Status: **draft, not approved, nothing executed.** Splits were frozen in `configs/v3/splits.json` before any PRI-T data was accessed.

## 1. Question (unchanged)

Predict, recognise uncertainty, select a correction, obtain minimal feedback, learn, improve future decisions.

V3 changes the environment, not the question. H1 could not test it: no closed loop, no outcomes, six sessions (see `docs/V3_DATASET_REVIEW.md`). PRI-T has closed-loop T5 cursor sessions over 5.8 years, the online decoder's outputs and trial outcomes.

## 2. Lessons carried from H1 (binding)

1. Every uncertainty signal is compared against a trivial movement-only baseline (Gate 2B: movement alone beat our predictors).
2. Harm reduction is reported with coverage, beneficial retained and harmful prevented (Amendment 2: Gate 2C's harm reduction was mostly abstention).
3. Memory must beat random and carry-all retrieval to count as selective (Amendment 2, D6 failed).
4. Feedback policies are compared at equal budget with random and fixed schedules (Amendment 2, D7 failed).
5. One attempt per frozen stage; failures are reported, not retuned on the same split.

## 3. Definitions that keep the claims honest

| Term | Definition | What it is not |
|---|---|---|
| Intention label y_t | Unit vector from cursor to target, as in Wilson et al. | Not a measurement of T5's intention. It is an assumption. |
| Recorded task error | Angle between a decoder's output and y_t; trial failure as recorded | Not the cause of failure. |
| Recorded outcome | Success or failure of the trial **under the original online decoder** | Not the outcome a NeuroShift decoder would have produced. |
| Offline replay | Running recorded neural data through a NeuroShift decoder | Not closed-loop intervention: T5's reactions to a different decoder are unknown. |
| Feedback query | Revealing the target of one finished trial to the learner | Free-use BCI has no targets; the query simulates a user confirmation. |

No V3 result will be described as closed-loop performance. Only the authors' 2022 online sessions contain closed-loop comparisons, and those are held out.

## 4. Data and splits

Frozen in `configs/v3/splits.json` by calendar date, from the authors' session list:

| Split | Dates | Sessions in code | Use |
|---|---|---|---|
| DEV | 2016-09-26 to 2018-12-31 | 66 | Development, tuning, baseline reproduction |
| VAL | 2019-01-01 to 2020-02-26 | 22 | One pass per gate |
| EVAL | 2021-04-26 to 2021-07-26 | 20 | Untouched until the final protocol is approved |
| ONLINE_HOLDOUT | 2022-06-08 to 2022-07-06 | 6 | Untouched; equals MINDFUL T5 |

Within each session the first block is calibration only. Precomputed result files in the archive are filtered by session pair before reading, so no VAL, EVAL or holdout metric is seen early.

## 5. Method (lightweight, all closed form)

**Features.** 192 binned threshold-crossing counts, causal half-Gaussian smoothing (the authors' option), means from the prior block only.

**Base decoder.** Linear map W from features to y_t, fitted on a reference session (the authors' offline setup). Frozen after fitting.

**Correction (reusable parameters).** An affine output correction v' = A v + b: six parameters, learned by recursive least squares with forgetting factor lambda. Optional second stage: a mean-shift input correction, also by RLS. Both are small enough to store and reuse.

**Uncertainty.** The RLS posterior covariance gives a predictive variance for v'. It is calibrated on DEV with one scale factor per stage (as c_L in Amendment 2) and checked by interval coverage.

**Feedback selection.** Budget k queries per session. Policies at equal k:
- uncertainty (largest expected reduction in posterior trace);
- random;
- fixed schedule;
- none: label-free, using Wilson's PRI-T inferred targets as pseudo-labels.

**Verification.** Before an update is kept, its effect is checked on the next queried trial (pre-update shadow benefit). Rejected updates are reversible, as in Amendment 2.

**Memory.** Stored corrections (A, b, posterior) keyed by a session signature computed from the calibration block (the Gate 2C key: mean shift projected on reference principal components). Compared against random retrieval, carry-all, most-recent and none.

**Complexity budget.** No neural networks, no LLM, no external agent. Per-bin cost O(d^2) with d at most 8; latency target under 1 ms per bin on one thread.

## 6. Gates

**3A Data audit (after download).** Confirm bin width, session count per split, fields, failure rates, threshold causality, decoder parameters. Any session-level deviation from `splits.json` is logged, not fixed by moving sessions.

**3B Baseline reproduction (DEV only).** Rerun the authors' code on DEV session pairs: no recalibration, mean recalibration, supervised recalibration, PRI-T (HMM), and Stabilizer and RTI if they run. Pass: our rerun matches the authors' own stored scores for the same DEV pairs (median absolute R^2 difference at most 0.02). Their full-paper numbers include later sessions, so they are compared only in direction, not value. No NeuroShift method is run before 3B passes.

**3C Development (DEV).** Test the hypotheses below with paired session-pair bootstrap (10,000 resamples). One frozen attempt.

**3D Validation (VAL).** The same frozen code, one pass.

**3E Evaluation (EVAL).** After your approval of the final protocol, one pass. ONLINE_HOLDOUT is reported descriptively only; it cannot test our decoder in closed loop.

## 7. Hypotheses and criteria

All differences are paired across session pairs; "beats" means the 95% bootstrap interval of the difference excludes zero in the stated direction.

| ID | Claim | Criterion |
|---|---|---|
| V3-1 Detect | Predictive variance flags high-error trials | AUROC for top-quartile angular-error trials beats the movement-only baseline |
| V3-2 Correct | RLS correction with k target queries improves on no recalibration and mean recalibration | R^2 gain beats both at k = 10 trials per session |
| V3-3 Efficient | Uncertainty-selected queries beat random and fixed schedules | Area under the gain-versus-queries curve (k = 1 to 20) beats both |
| V3-4 Remember | Retrieved corrections beat random retrieval, carry-all and none on the first k queries of a new session | Gain at k = 0 and k = 5 beats all three |
| V3-5 Verify | Verification prevents harm without abstention | Harmful updates prevented beats no verification while coverage stays at least 0.8 |
| V3-6 Calibrate | Uncertainty is calibrated | 90% intervals cover 0.85 to 0.95 of bins on held-out sessions |
| Reference | Compare with label-free PRI-T | Reported for every claim; no claim of superiority without the V3-2 criterion against PRI-T |

## 8. What would count as failure

- 3B fails: stop and report; no NeuroShift results.
- V3-1 to V3-4 all fail on DEV: report as a negative finding; no VAL run without a new approved amendment.
- Any metric on VAL or EVAL is used for tuning: the affected result is withdrawn.

## 9. Not in scope

Closed-loop claims, claims about T5's intention, error-related neural activity analysis (no labels are available; it waits for author replies), MINDFUL T11 (waits for the causality answer), novelty claims.
