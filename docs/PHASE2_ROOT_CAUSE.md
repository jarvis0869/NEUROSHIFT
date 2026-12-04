# Phase 2: root cause, redesign and model selection

Status 2026-12-04. Development data only (held-in S0–S5). S6–S12 was not loaded in Phase 2; the loader refuses it without an explicit opt-in, and its cache was never copied to the development machine. Every number below is copied from `results/phase2/PHASE2_REPORT.md`, which `benchmarks/neurobench/phase2/report.py` generates from the stored runs (commit `a88afd0`; freeze values at `aec5aa0`). Plan and stopping rule: `docs/PHASE2_PLAN.md`, written before any Phase 2 run. Phase 1 is preserved at tag `phase1-dev-baseline`.

## 1. Summary

1. **Low static performance had a methodological cause first.** Neural activity leads the recorded kinematics by about 120–300 ms. The Phase 1 decoder used only the current smoothed rate. Adding three past lags spaced 160 ms apart raised static development R² from 0.116 to 0.171 (4/4 folds). Most of the gap between Phase 1 and the references was decoder design, not drift.
2. **The implementation matches FALCON.** Binning is identical to the official loader. The FALCON-style 80/20 CV gives 0.247 (README: 0.26), and held-in minival gives 0.195 (README: 0.195).
3. **The Phase 1 error event measured movement, not decoder failure.** Window error correlates with target energy at Spearman 0.94–0.97, and target energy alone ranks the "error events" with AUROC 0.98–0.99. That is why every label-free score sat at 0.5.
4. **Against a decoder-attributable error target, label-free scores carry information.** For "excess error over the pooled oracle", per-channel shift and ensemble disagreement both reach mean AUROC 0.67 (4/4 folds above 0.55). This target was defined after seeing Phase 1 and is pre-registered for the final evaluation as H1b, not claimed as confirmed.
5. **Adapting is usually useful, and its utility is not predictable.** Resetting normalisation to the last 30 s helps in 71–90% of windows (A6). A classifier on seven causal features predicts the sign of utility with leave-one-fold-out AUROC 0.62, 0.64, 0.44, 0.47: H5 fails, and utility gating (C5) was dropped as pre-registered.
6. **No redesigned gate beats ungated adaptation by a meaningful margin.** Ungated running normalisation (U) improves R² by +0.046 over static (4/4 folds). Shift triggers (C1) and the Phase 1 gate (G) adapt less and lose R² while increasing the share of harmful windows. CUSUM (C2) saturates and becomes identical to U. Bounded-rate EMA (C3) is worse. The output-consistency check (C4) is +0.0013 above U, inside the 0.002 tie margin, at about 8× the compute.
7. **Decision: U is the proposed adaptive method.** H3 (gating reduces harm) is not supported on development data. This is accepted as the Phase 2 result; there is no further redesign round.

## 2. Root-cause investigation (2A)

### 2.1 Is the implementation wrong?

| Check | Result | Evidence |
|---|---|---|
| Binning vs official loader | identical on real files | `tests/regression/test_h1_real.py` |
| Channels | 176 in every file; 1–2 channels below 0.1 Hz per session | A3 |
| FALCON 80/20 CV (README 0.26) | 0.243–0.247 for alpha 1e2–1e4 | A1 |
| Held-in minival (README 0.195) | 0.195 at alpha 1e5 | A1 |
| Normalisation | FALCON normalises each file with its own neural statistics (label-free, non-causal). As a reference this adds 0.009–0.021 R² on dev | A1, A4/A5 session level |
| Regularisation | Cross-session R² peaks at alpha 1e5 (1 lag) or 3e5 (4 lags); weaker regularisation goes strongly negative across sessions | A1, decoder grid |
| Temporal alignment | Best R² when the prediction at t is compared with kinematics 6–15 bins later, in-sample (12) and out of sample | A2 |

The alignment curve is the one finding that changed the design. It is consistent with motor-cortical activity leading the (cued, open-loop) kinematics. It is not a timestamp error: the in-sample curve shows the same lead, and the official binning is reproduced exactly.

### 2.2 Is the loss caused by drift?

Partly, and less than Phase 1 implied. With the Phase 1 decoder, the pooled oracle (training data plus the target session's other folds, with labels) is only 0.014–0.021 above static. Per-session normalisation recovers a similar amount. A within-session decoder trained on about 80 s scores near zero: 100 s of H1 data is not enough to fit 176 channels.

Drift is real at the input level: between 50 and 67 of 176 channels change their mean rate more than two-fold relative to S0, and channel-rate vectors correlate only 0.74–0.91 between sessions. A heavily regularised linear decoder absorbs much of it.

Kinematic variance differs about 30-fold between axes 0–2 and axes 3–6, so the variance-weighted R² is dominated by axes 3–6. Per-axis results are stored in every run.

### 2.3 Why four reliability scores gave AUROC 0.5

The Phase 1 error event (top 20% of window error) selected windows with fast movement: 80–90% of error events fall in the top energy quintile. Shift scores change slowly within a session and do not track movement, so they cannot rank those windows. When the target is the error a better decoder would remove (excess over the pooled oracle), shift and disagreement rank windows above chance in every fold. Caveat: the pooled oracle is not an upper bound everywhere (U beats it in three folds), so "excess error" is an imperfect label.

## 3. Three problems, measured separately (2B)

| Problem | Label | Best label-free score | Mean AUROC (4 folds) | Status |
|---|---|---|---|---|
| Distribution shift | none needed | per-channel and PC-space shift scores rise on new sessions | descriptive | present in every fold |
| Error detection (Phase 1 event) | window error, top 20% | covariance change | 0.562 | not useful |
| Error detection (decoder-attributable) | excess over pooled oracle, top 20% | shift_diag, disagreement | 0.670, 0.670 | promising; becomes H1b |
| Adaptation utility | sign of U_k (next 10 s) | logistic model, 7 features | 0.62, 0.64, 0.44, 0.47 | H5 fails |

## 4. Candidate comparison (2C, 2D)

Chosen decoder for all rows: 4 lags, stride 8 bins (160 ms), alpha 3e5. Full table, recovery times, updates per minute and latency are in `PHASE2_REPORT.md`.

| Method | mean R² | ΔR² vs static (folds better) | worst | harmful windows | note |
|---|---|---|---|---|---|
| S static | 0.171 | — | 0.148 | — | |
| U ungated running norm | 0.217 | +0.046 (4/4) | 0.161 | 13.2% | selected |
| G Phase 1 gate | 0.209 | +0.039 (4/4) | 0.158 | 14.8% | adapts 18/min vs 55/min |
| C1 PC-Mahalanobis trigger (q 0.5–0.9) | 0.208–0.212 | +0.037 to +0.042 | 0.158–0.160 | 14.8–16.0% | stricter trigger = less gain, more harm |
| C2 CUSUM (h 2, 5, 10) | 0.217 | +0.046 | 0.161 | 13.2% | saturates: identical to U |
| C3 bounded-rate EMA (η 0.01–0.1) | 0.198–0.212 | +0.027 to +0.041 | 0.150–0.160 | 10.2–16.3% | slower tracking costs R² |
| C4 output consistency (tol 0–0.5) | 0.217–0.218 | +0.046 to +0.047 | 0.161 | 13.2% | tie with U, ~8× compute |
| C5 utility gate | — | — | — | — | not run: H5 failed |
| M few-shot, 30 s labels (scored after 30 s) | 0.213 | U on same bins: 0.235 | 0.145 | — | U beats every label budget tested |
| R FALCON session norm (non-causal) | 0.209 | +0.039 | 0.151 | — | reference |
| R pooled oracle | 0.211 | +0.041 | 0.172 | — | reference, not an upper bound |

Why gating does not help here: adaptation helps in most windows (A6), and the windows where it hurts cannot be identified from causal features (H5). A gate can then only trade benefit for fewer updates. Every gate that adapts less, loses R² and does not reduce the harmful-window share.

Statistics: n = 4 sessions. The U vs S exact Wilcoxon p is 0.125, the smallest value possible at n = 4. The development numbers support a direction, not significance.

## 5. Overfitting risk on development folds

- The decoder (lags, stride, alpha) and the method comparison used the same four folds. The +0.055 static improvement and the +0.046 adaptation gain are therefore optimistic estimates.
- f3–f5 (S3–S5) were already used throughout Phase 1. f2 (S2) is the only fold that no Phase 1 decision touched; on f2, U gains +0.012 over static, the smallest of the four.
- 12 adaptive configurations from C1–C4 were run (the plan allowed 16; C5 was not run), plus U and G, and 20 static decoder settings.

## 6. Model-selection decision

The pre-registered rule passes C4 at tol 0.0 and 0.1 by +0.0013 and +0.0010 over U. The comparison script, written before the run, records the tie-break as "within 0.002, the simpler method". Both C4 settings are inside that margin, so **U is selected**. C4 is kept in the final evaluation as a secondary comparison, not as the proposed method. See `docs/adr/0001-phase2-model-selection.md`.

## 7. Proposed frozen configuration (not approved, not run)

`configs/h1_final_proposed.yaml`, summarised:

- Decoder: ridge, 4 lags at stride 8 bins, causal exponential smoothing (240 ms), alpha 3e5, trained on held-in calibration S0–S5.
- Strategies: S, U (primary), G with dev-frozen triggers (shift 1.11, disagreement 0.00374), C4 tol 0.0 (secondary), M few-shot at 5/10/20/30 s (weights-only and weights+norm), references R.
- Hypotheses tested once: H2 (U > S in ≥ 5 of 7 sessions), H3 (G and C4 reduce harmful windows vs U without losing > 50% of U's gain; expected to fail), H4 (worst session), H1 with the Phase 1 event (threshold 0.80) and H1b with excess error over the pooled oracle (threshold 0.077, AUROC > 0.60 in ≥ 5 of 7 sessions).
- Interpretation: S6–S12 is a reserved set with documented prior exposure of the Phase 1 static decoder (amendment A1). The Phase 2 decoder has never been evaluated on it.
- External validation: FALCON's private evaluation set through EvalAI, if approved, as a separate blind test of S and U.

`benchmarks/neurobench/phase2/final_eval.py` implements this run. It refuses to start unless the config says `approved: true` and `NEUROSHIFT_ALLOW_HELDOUT=1` is set.
