# Preflight audit for the reserved evaluation (S6–S12)

Date 2026-12-04, before any held-out data was loaded for this evaluation. Audited configuration: `configs/h1_final.yaml`, derived from `configs/h1_final_proposed.yaml` (commit `3a81a67`). Runner: `benchmarks/neurobench/final/evaluate.py`. Verdict rules: `benchmarks/neurobench/final/verdicts.py`.

## 1. Frozen protocol

| Check | Status | Where |
|---|---|---|
| Decoder hyperparameters frozen | pass: tau 240 ms, 4 lags, stride 8, alpha 3e5, still bins dropped in training | `decoder` |
| Normalisation and adaptation parameters frozen | pass: lookback 1,500 bins, blend 0.5, 500-bin minimum observation; C4 tol 0.0 | `adapter`, `strategies` |
| Gate thresholds frozen | pass: G shift 1.11388, disagreement 0.00373686 (pooled development medians, `results/phase2/freeze_values`) | `strategies.gate_G` |
| Seeds | pass: no stochastic component in fitting or replay (closed-form ridge, deterministic policies); bootstrap seed 0, 10,000 draws | `evaluation.seeds` |
| Evaluation windows and exclusions | pass: FALCON eval_mask; 50-bin windows; windows with < 50% eval bins excluded from window metrics; Mode C and all strategies scored after 30 s | `evaluation` |
| Hypotheses stated | pass: H2 primary; H3, H4 secondary; H1; H1b marked as new; H5 recorded as failed, not re-tested | `hypotheses` |
| Success, failure and tie criteria | pass: written per hypothesis; tie for H2 is \|mean ΔR²\| < 0.002 | `hypotheses` |
| No dependence on exposed held-out scores | pass: amendment A1 exposed a 1-lag or 5-lag decoder at alpha 1, 100 and 1e4. The final decoder (4 lags at stride 8, alpha 3e5) is outside that set and was chosen on held-in folds only | `results/phase2/decoder_grid` |
| No unset values | pass (tested) | `tests/integration/test_final_eval.py` |

Deviation recorded: the original H3 counted harmful *updates*. Phase 1 development showed per-update effects are too small to classify (all neutral), so harm is measured on the deployed state per window (Phase 1 dev, amendment A0 context). This change was made on development data.

## 2. Fairness

| Check | Status |
|---|---|
| Identical evaluation bins | All strategies are scored on the same eval_mask bins of the whole stream. All strategies, including S and U, are also scored after the 30 s cut that Mode C requires (`r2_after_cut`). |
| Calibration periods | U and C4 make no update during the first 500 bins (10 s); those bins count against them. Mode C uses 5–30 s of labels and is compared only after 30 s. |
| Causal preprocessing and history | Exponential filter and lags use past bins only; batch equals bin-by-bin streaming; future-perturbation tests pass for every policy. |
| Label access | `replay` and `replay_policy` take a `NeuralStream` only; their modules contain no label fields (tested). In `run_final`, labels reach only metrics, Mode C and the references. |
| Latency and history | Prediction at bin t uses bins ≤ t; an update decided at the end of window k affects window k+1 onward (tested). |
| References | `R_falcon_session_norm_noncausal` uses the whole stream's neural statistics (label-free, non-causal). `R_reference_pooled` (renamed from "oracle") uses target labels from other folds. Neither is described as an upper bound: on development folds U beat the pooled reference in 3 of 4 folds. |
| One-shot execution | `results/final/ATTEMPTS.jsonl` is written before data is loaded; a second attempt is refused unless it is an infrastructure retry with the identical config hash (tested). |

## 3. Audit of the H1b target (correctable error)

The target is "static window error minus the pooled reference's window error". Two concerns were checked on development folds (`results/preflight/audit_reference.json`, nothing tuned):

1. **Circularity through normalisation.** The reference re-fits normalisation on training plus target neural data, which could make "correctable error" a function of input shift by construction. A variant that keeps the training normalisation and adds only target labels gives similar AUROCs: shift 0.61, 0.73, 0.74, 0.56 vs 0.65, 0.69, 0.76, 0.58 (f2–f5). The association is not produced by the normalisation refit.
2. **Not an upper bound.** 10–33% of windows have negative "excess error" (the reference is worse than static). The target is therefore "error that a label-informed reference removes", not "decoder failure". H1b is reported with that wording.

Residual limitation: the reference still uses target-session labels, so H1b measures detection of error that labelled recalibration would fix. It does not show that a deployed system could know the error size.

## 4. Data integrity plan

- The held-out cache `data/cache/h1_held_out_calib.npz` was built on the author's machine from the DANDI files listed in `data/manifest.json`. Its SHA-256 is recorded on the author's machine and again after transfer; the run records it in `environment.json`.
- The run happens once on the approved configuration, whose SHA-256 is recorded in `results/final/ATTEMPTS.jsonl` and in the approval commit message.

## Result

All checks pass. No material implementation or protocol issue was found. The configuration is approved by setting `approved: true` in `configs/h1_final.yaml` in a dedicated commit.
