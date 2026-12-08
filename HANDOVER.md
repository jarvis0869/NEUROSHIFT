# NeuroShift engineering handover

Written 2026-12-04 at the end of V1 (tag `v1-research-baseline`). Audience: an engineering agent with no prior context. Read `AGENTS.md` first, then this file, then `docs/V2_RESEARCH_BACKLOG.md` and `docs/ARTIFACT_MANIFEST.md`.

Development is being transferred, not concluded.

---

## 1. Project vision

NeuroShift aims to be an autonomous neural decoding system that can:

1. **Detect** when its interpretation of the user's intention may be wrong.
2. **Identify** the underlying cause.
3. **Correct** the decoding mechanism.
4. **Adapt** to changing neural signals.
5. **Learn** from previous mistakes.
6. **Verify** whether its corrections actually improve performance.

The long-term ambition is a hardware-compatible, self-correcting BCI decoding engine.

**Where V1 stands.** Adapt is supported on reserved data. Detect is supported with a scope caveat: it predicts fast movement. Identify, Correct and Learn are supported only on synthetic faults injected into real recordings. Verify is unaddressed: no causal signal was found that predicts whether an update helps (H5 failed). See `docs/CAPABILITY_MATRIX.md`.

---

## 2. One-paragraph summary of what is known

On FALCON H1 (one human participant, 176 units, 7-D attempted reach and grasp velocity, open loop), a causal ridge decoder with 4 lags at 160 ms stride gets cross-session R² 0.120 on reserved sessions S6–S12. Unlabeled causal running re-normalisation of its inputs (U) raises this to 0.179 (+0.059, 7/7 sessions, exact p = 0.0156). No reliability gate improved on ungated U. Large decoding error on H1 is mostly fast intended movement, which the decoder under-shoots. Label-free scores therefore look like error detectors only when they predict movement. A loop that attributes and corrects injected faults works on injected bias, noise and dropout. It never says "unknown" for an unseen fault, and it found nothing to correct in natural recordings beyond drift, which U already handles.

---

## 3. Technical architecture

Package layout: `src/neuroshift/` (library), `benchmarks/neurobench/` (experiments, called NeuroBench), `tests/`, `configs/`, `results/` (tracked run artifacts), `docs/`, `submission/falcon/`, `scripts/`. Diagram: `docs/ARCHITECTURE.md`.

### 3.1 Neural data ingestion
- `src/neuroshift/data/types.py`: `NeuralStream` (spikes `[n_bins, n_ch]`, bin size), `SessionLabels` (kinematics `[n_bins, 7]`, `eval_mask`, trial info), `Session`, `concat_sessions`.
- `src/neuroshift/data/falcon_h1.py`:
  - `parse_h1_filename`, `bin_spike_times`, `load_h1_file` (NWB via pynwb), `load_h1_sessions(root, split)`.
  - `load_h1_cached(root, split, cache_dir)`: caches each split to `data/cache/h1_<split>.npz`.
  - `_guard_heldout(split)`: raises unless env `NEUROSHIFT_ALLOW_HELDOUT=1` for any held-out split.
  - `H1_NEW_TO_OLD`: session id map.
  - Binning reproduces the official FALCON loader exactly; `tests/regression/test_h1_real.py` checks this (needs raw data).
- `src/neuroshift/data/synthetic.py`: synthetic drifting sessions (`drifting_sessions`). Plumbing checks only, never evidence.
- `scripts/acquire_falcon_h1.sh` (download), `scripts/build_manifest.py` (writes `data/manifest.json`, which is tracked).

### 3.2 FALCON integration
- Splits used: `held_in_calib` (S0–S5, development), `held_out_calib` (S6–S12, reserved, read once), `minival` (held-in minival, sanity check only).
- Metric: FALCON variance-weighted R² on `eval_mask` bins (`benchmarks/neurobench/metrics.py`).
- External package: `submission/falcon/` (see 3.13).

### 3.3 Temporal preprocessing (`src/neuroshift/preprocessing/causal.py`)
- `exp_kernel(tau_ms=240, bin_ms=20)`: truncated causal exponential kernel, as in FALCON's baseline. `causal_filter`, `smooth(spikes, cfg)`.
- `FeatureConfig(tau_ms, n_lags, bin_ms, lag_stride)`; `history_bins` property.
- `lag_stack(z, n_lags, stride)`: features `[z_t, z_{t-8}, z_{t-16}, z_{t-24}]`, zero-padded at the start.
- `NormParams(mean, std)`, `features_from_smoothed(s, norm, cfg)`.
- `StreamingFeatures`: bin-by-bin equivalent of the offline path (tested).
- `preprocessing/channels.py`: `fill_missing_channels`, `silent_channels`.

### 3.4 Decoder mathematics (`src/neuroshift/decoders/linear.py`)
- Prediction: `y_t = W^T x_t + b` with `x_t` the lag stack of z-scored smoothed rates. `W` minimises `||Y - XW - b||^2 + alpha ||W - W_prior||^2` (`ridge_solve`; the prior is zero unless given).
- `fit_linear(sessions, cfg, alpha)`: frozen setting `alpha = 3e5`. `train_mask` drops still bins (the FALCON convention).
- `fit_ensemble`: bootstrap / leave-one-session-out members, used for disagreement scores.
- `LinearDecoder` holds `w`, `b`, `norm`, `cfg`, `out_var`; it has `predict_smoothed`.
- **Why 4 lags at stride 8:** motor-cortex activity leads the recorded kinematics by 120–300 ms (Phase 2 root cause). This moved development R² from 0.116 to 0.171.

### 3.5 Neural normalisation and online adaptation (U)
- U is `policy/phase2.py: RunningNorm`; the Phase 1 equivalent is `adaptation/running_norm.py: RunningNormAdapter`.
- At the end of each 50-bin (1 s) window, with the last `lookback=1500` bins (30 s) of smoothed rates having mean m and sd v, it sets `mu <- (1-blend) mu + blend m` and `sigma <- (1-blend) sigma + blend v`, with `blend = 0.5`.
- It starts after `min_obs = 500` bins (10 s). Weights never change. An update affects later windows only.
- Config keys: `adapter.lookback_bins`, `adapter.blend`, `adapter.min_observation_bins`.
- Replay drivers: `policy/phase2.py: replay_policy(stream, decoder, policy) -> PolicyLog`, and the Phase 1 `replay/engine.py: replay`.

### 3.6 Reliability estimation and gating
- `reliability/scores.py`: `shift_score` (diagonal Mahalanobis of the window's smoothed rates vs training), `ensemble_disagreement`, `prediction_jump`.
- `policy/gate.py`: Phase 1 `Gate`, `GateConfig`, `Decision`. Trigger, then accept or reject the candidate update, bounded step, then rollback.
- `policy/phase2.py`: Phase 2 policies.
  - `Static`, `RunningNorm` (U).
  - `ShiftTriggered` (C1, PCA Mahalanobis plus covariance change); CUSUM (C2) is a mode of it.
  - `BoundedRateEMA` (C3), `ConsistencyChecked` (C4, output-consistency check), `UtilityGated` (C5, dropped when H5 failed).
- None beat U materially.

### 3.7 Fault detection (`src/neuroshift/detection/features.py`)
- `DetectorReference.build(train_sessions, dec, n_members=8, k=10)`: training statistics, ensemble, PCA latent model, latent dynamics, movement-vs-rest classifier.
- `window_features(spikes, dec, ref, window=50, preds=None)` returns 12 causal features per window (`FEATURE_NAMES`):
  - `pred_energy`, `pred_peak`, `pred_jump`, `ar_residual`;
  - `ens_disagreement`;
  - `latent_mahal`, `recon_error`, `dyn_residual`, `pop_rate`, `pop_rate_sd`;
  - `cusum_recon`, `p_move`.
- Learned detectors (logistic, GBM) live in `benchmarks/neurobench/phase3/detection.py`.

### 3.8 Fault classification
- `src/neuroshift/perturb.py`:
  - `KNOWN = [none, drift, gain, dropout, noise, remap, bias]`; `UNSEEN = [crosstalk]`.
  - `Perturbation(kind, t0, params).apply(spikes, rng)` and `.output_bias(n, d)`.
  - `sample(kind, n_bins, n_ch, out_sd, rng)`.
- `src/neuroshift/attribution.py`:
  - `TrainingStats.build`.
  - `attribution_features(spikes, preds, dec, ref, ts, window=50, ctx=250, long=1500)`.
  - `Attributor(classes).fit/predict/predict_proba`: multinomial logistic regression; "unknown" when the top probability is below `tau`, which is set on design data.

### 3.9 Correction policies (`src/neuroshift/correction.py`)
- `Components(renorm, targeted, fill_dropout, hold_noise, remove_bias, freeze_on_noise, gain, memory, oracle_cause, persist=5, release=5, abstain_risk)` selects the active parts of the loop.
- `run_loop(spikes, dec, comps, pm_bins, attr_labels, gain=None, train_mean_counts=None, window=50, lookback=1500, min_obs=500, blend=0.5, warm_norm=None, oracle_t0=None, injected_bias=None, rest_ref=None, memory_state=None) -> Log(predictions, attributed, interventions)`.
- Interventions:
  - dead-channel fill with training mean counts;
  - noise hold (freeze output) and freeze of normalisation updates;
  - rest-period debias (output offset estimated on likely-rest bins vs `rest_ref`);
  - optional movement-gated output gain (`GainTable.fit`).
- **Actual hysteresis rule (found by testing):** an intervention starts after 5 consecutive windows with the same attribution, and is released after **10** quiet windows (`persist + release`), not 5. Noise acts at once. All results use this rule.

### 3.10 Memory and learning
- `run_loop(..., memory_state=dict)` stores the correction parameters per cause when an intervention is released.
- They are recalled when the same cause is attributed for at least 2 consecutive windows.
- Warm start across sessions uses `warm_norm`.
- Experiments: `benchmarks/neurobench/phase6/learning.py`.

### 3.11 Streaming execution
- All online components are causal and bin- or window-incremental.
- `StreamingFeatures` and the submission decoder are tested to equal the offline path.
- Demo: `benchmarks/neurobench/phase8/demo_stream.py [--realtime --speed N]`.
- Latency on the reserved run: median 20.9 µs per bin, p95 31.8 µs (`results/final/FINAL_REPORT.md`).

### 3.12 NeuroBench (`benchmarks/neurobench/`)
- `runner.py` (Phase 1 config-driven runner), `metrics.py`, `baselines.py` (`few_shot`, `oracle_predictions`, `oracle_pooled_predictions`), `report.py`.
- `phase2/`: `root_cause`, `decoder_grid`, `compare`, `freeze_values`, `report`. `final_eval.py` is superseded and kept.
- `final/`: `evaluate` (`run_final`, `check_approved`, `check_attempts`, one-shot ledger `results/final/ATTEMPTS.jsonl`), `verdicts`, `figures`, `report`, `audit_reference`.
- `phase3/detection.py`, `phase4/attribution.py` (`make_fold`, `segment`, `run_kind`, `SEG = 12000`), `phase5/correction.py` (`POLICIES`, `build_meta`, `pm_bins`, `wins_err`, `design_check`), `phase6/learning.py`, `phase7/integrated.py` (`SYSTEMS`, `FULL`).
- `phase8/report.py`, `phase8/demo_stream.py`.
- Every script writes a timestamped directory via `telemetry/record.py: new_run_dir, write_json, git_state, environment`.

### 3.13 External evaluation packaging (`submission/falcon/`)
- `neuroshift_decoder.py: NeuroShiftH1Decoder(BCIDecoder)` implements `reset`, `predict`, `observe` and `on_done`. It uses the frozen weights in `results/final/20261204T192257Z_h1_final/decoder.npz` (keys `w (704,7)`, `b`, `mean`, `std`) plus U.
- `decode.py` is the entry point. The `Dockerfile` copies FALCON's sklearn template.
- `tests/integration/test_falcon_submission.py` checks streaming equals offline U to 1e-8.
- **Not built, not run in the evaluator image, not submitted.** Submission requires the owner's explicit approval.

---

## 4. Experimental history (chronological)

Commits are short hashes on `main`. All results directories are tracked.

### Phase 0: literature, datasets, protocol (commit `93328f1`)
- Docs: `RESEARCH_BRIEF.md`, `RELATED_WORK.md`, `DATASETS.md`, `EXPERIMENT_PROTOCOL.md`, `IMPLEMENTATION_PLAN.md`.
- Synthetic-only pipeline. Smoke runs: `results/20261204T175*_smoke_synthetic` (plumbing only).

### Phase 1: reliability-gated adaptation on development data (commits `736b497`, `f822600`, `0b3416f`; tag `phase1-dev-baseline`)
- **Hypotheses:**
  - H1: label-free reliability scores detect error events.
  - H2: unsupervised adaptation beats static.
  - H3: a gate reduces harmful updates while keeping at least 50% of the gain.
  - H4: worst session is not lowered.
- **Protocol:** train S0–S2, develop on S3–S5 (first 5,000 bins), config `configs/h1_dev.yaml`.
- **Methods:** static 1-lag ridge (alpha 1e4, later 1e5); ungated U; Phase 1 gate G (shift and disagreement triggers, acceptance test, bounded steps, rollback).
- **Results:** G did not beat ungated U. Error detection was near chance (AUROC about 0.5). Dev runs: `results/20261204T182918Z_h1_dev` (pre-tuning, alpha 1e4, kept), `…183032Z`, `…183235Z`.
- **Protocol deviation A1:** during a sanity check, static held-out R² on S6–S12 was computed for six decoder settings (session means −0.32 to −0.16). Disclosed in `docs/EXPERIMENT_PROTOCOL.md`.

### Phase 2: root cause and redesign, development only (commits `afb9513` … `3a81a67`)
- Pre-registration: `docs/PHASE2_PLAN.md` (rolling-origin folds on S0–S5, candidate budget of 16, stopping rules, H5).
- **Root causes** (`docs/PHASE2_ROOT_CAUSE.md`, `results/phase2/PHASE2_REPORT.md`):
  1. The decoder ignored the 120–300 ms neural lead. Strided lags raised dev static R² from 0.116 to 0.171 (4/4 folds).
  2. The implementation matches FALCON (80/20 CV 0.247 vs README 0.26; minival 0.195 vs 0.195).
  3. The Phase 1 error event measured movement speed. Window error vs target energy has Spearman 0.94–0.97, and energy alone gives AUROC 0.98–0.99.
  4. On "excess error over a pooled label-informed reference", shift and disagreement reach AUROC 0.67. This became H1b, formulated after seeing the data.
  5. **H5 failed.** Adaptation utility sign is not predictable (LOFO AUROC 0.62, 0.64, 0.44, 0.47). C5 was dropped as pre-registered.
  6. **No gate redesign (C1–C4) beat U** beyond a 0.002 tie. U gives +0.046 dev (4/4).
- **Decision:** U is the method; decoder 4 lags, stride 8, alpha 3e5. ADR: `docs/adr/0001-phase2-model-selection.md`.
- Runs: `results/phase2/{root_cause,decoder_grid,compare,freeze_values}/…`. Superseded runs are kept.
- **Failed approaches kept:** C1 shift trigger (lost R² and increased harm share), C2 CUSUM (saturated, identical to U), C3 bounded EMA (worse), C4 (tie), C5 (dropped).

### Reserved evaluation (commits `18cc468` preflight, `81ee060` approval, `1d3d0fc` run code, `86c4d71` artifacts; tag `v0.2-adaptation-milestone`)
- Preflight audit: `docs/PREFLIGHT_AUDIT.md`, `results/preflight/audit_reference.json`.
- Frozen config `configs/h1_final.yaml`, SHA-256 `ec0bd3e0b0b201350a0ea107bbd973746a5b168d1c0d4dbae99b1948343753d1`, `approved: true`.
- Ledger: one attempt, `results/final/ATTEMPTS.jsonl` (commit `1d3d0fc`, clean tree).
- Run: `results/final/20261204T192257Z_h1_final/`; report `results/final/FINAL_REPORT.md`; verdicts `docs/HYPOTHESIS_VERDICTS.md`.

| Method | Mean R² | Worst session | Δ vs static (sessions better) | Harmful windows |
|---|---|---|---|---|
| Static | 0.120 | 0.080 | n/a | n/a |
| **U** | **0.179** | **0.123** | **+0.059 (7/7), p = 0.0156, CI [+0.039, +0.083]** | 16.4% |
| G (Phase 1 gate) | 0.175 | 0.101 | +0.054 (7/7) | 15.3% |
| C4 | 0.177 | 0.122 | +0.057 (7/7) | 16.9% |
| Per-file norm, non-causal (ref) | 0.176 | 0.127 | +0.056 | n/a |
| Pooled label-informed (ref) | 0.153 | 0.099 | +0.033 | n/a |
| Few-shot ridge, 30 s labels | 0.125 (U on same bins 0.171) | n/a | n/a | n/a |

Verdicts:
- H2 supported. H4 supported.
- H3 for G is met by the rule, but only by a 1.1-point margin whose sign reversed from development, and G's R² is below U's in 5/7 sessions. **Treat it as practically equivalent to U.**
- H3 for C4 not supported.
- H1 not supported (best AUROC 0.56).
- H1b supported (disagreement 0.66, 6/7), formulated after development.
- H5 failed (development).

### Phase 3: Detect (protocol commit `061e55e`, results `a36415b`)
- Protocol for Phases 3–8: `docs/PHASE3_8_PROTOCOL.md`, written before experiments. Design = S1–S3; validation = S4 and S5 from bin 5,000.
- 12 features, learned detectors trained on design folds. Run `results/phase3/detection/20261204T193822Z_detection`.
- **Result:** movement-state classifier AUROC 0.74 (S4) and 0.79 (S5), ECE 0.09 and 0.08 (criterion: > 0.70 and < 0.10, met). It was selected by design LOSO, not validation. Output, ensemble and latent-shift features score 0.45–0.65. All features without movement information: 0.53 and 0.60. E_rel is not a useful target. E_corr (movement-only): 0.78 and 0.71.
- **Interpretation:** detectable error is mostly the decoder under-shooting attempted movement. Errors in direction are not detected.

### Phase 4: Identify (commit `8efb125`)
- Six known causes are injected into real recordings, plus clean, plus unseen crosstalk. The attributor uses a 5 s context.
- Runs: `…194136Z` has a bug (no noise windows, because bursts were shorter than the 5 s skip); `…194350Z` is the fixed rerun. Both are kept.
- **Result:** macro-F1 0.906, ECE 0.064, 10.6% of known windows rejected. Per-class recall: none 0.89, drift 0.73, gain 0.98, dropout 1.00, noise 0.82, remap 0.81, bias 0.76.
- **Unseen crosstalk went to "gain" 100% and "unknown" 0%** (criterion unknown recall > 0.5: failed).
- On natural windows the attributor says none or unknown (unknown 34–52% with older decoders).

### Phase 5: Correct (commits `2207e67`, `e2ac06d`, `ff061e6`)
- **v1** (`…194729Z`): targeted policy lost to U on natural streams. Dead-channel mask bug.
- **v2** (`…195107Z`): mask release fix; no help.
- **True cause:** false early "bias" attributions switched on a permanent debias.
- **v3** (`…195736Z`): hysteresis. Checked on design tails first (0 false interventions). **Validation-informed.**
- **v3 results:**
  - Natural: identical to U, 0 interventions.
  - Bias event R² −3.68 → −0.67 (oracle-cause −0.64).
  - Noise 0.040 → 0.150.
  - Dropout 0.209 → 0.212, recovery 4.7 → 2.5 s.
  - Drift, gain, remap identical to U.
  - Crosstalk 0.035 → 0.044 with 18 harmful windows.
- Movement gain: natural +0.039 / +0.048 over U, but it amplifies errors under faults.

### Phase 6: Learn (commit `be1adfa`)
- Run `…200220Z` errored (missing `memory_state` argument, a patch mismatch) and is kept. `…200421Z` is valid.
- **Warm start:** starting from the last state hurt the first 10 s in 3 of 4 sessions; retrieval hurt S4 badly (−0.437 vs −0.144).
- **Recurring bias:** window error 1.638 → 1.552 → 1.532 with memory, vs 1.613, 1.616 without.
- Dropout: no difference. Unseen bias: not worse. Retention: no forgetting (S1 revisit first-30 s 0.064 vs 0.053 cold).

### Phase 7: Integrate (commit `9aec3f5`)
- Run `results/phase7/integrated/20261204T200754Z_integrated`. Systems: static, U, detection-only (monitor, abstain), correction without memory, full, full + gain, six ablations.
- **Natural:** full = U = 0.267, full + gain 0.310, FALCON-style non-causal per-file norm 0.257, abstain 0.150.
- **Faults (event R², U → full):** bias −3.88 → −0.66, noise −0.01 → 0.13, recurring bias −2.17 → −1.38.
- Removing renorm is the largest loss everywhere.
- **Criterion partially met.** Full ≥ U everywhere, but not ≥ every ablation: no-hysteresis is better on recurring bias, abstain on single bias, gain on drift and dropout.

### Phase 8: synthesis and external preparation (commits `7f4eeb8` … `b236378`)
- Added 21 tests (`tests/integration/test_self_correction.py`, `test_falcon_submission.py`), which found the 10-window release rule.
- `results/PHASES3_7_REPORT.md` and `results/phase8/*.png`, generated from artifacts.
- Docs: `docs/CAPABILITY_MATRIX.md`, `docs/ARCHITECTURE.md`, `docs/TECHNICAL_REPORT.md`; `RELATED_WORK.md` extended with verified citations (Wallace 2023, Pun 2024 MINDFUL, Lakshminarayanan 2017, Lee 2018, Adams and MacKay 2007).
- **Streaming demo** (`results/phase8/demo/`): bias acted on 7 s late, held 10 s past the end (costing accuracy), and one memory recall fired 7 s early.
- FALCON submission package prepared.
- FALCON M2 (DANDI 000953) was downloaded for external validation and **deleted unanalysed** at the owner's request for disk space.

---

## 5. Evidence classes

| Class | Items |
|---|---|
| **Verified on reserved real data** (frozen config, one run) | U +0.059 R² 7/7; H4; H1 not supported; H1b supported (post-hoc hypothesis, one test); gate ≈ U |
| **Verified on development / validation real data** | 4-lag decoder 0.116 → 0.171 dev; movement confound (Spearman 0.94–0.97); H5 failure; gate redesign failures; movement-state detector 0.74/0.79; natural streams: no interventions; movement gain +0.04 natural |
| **Synthetic perturbations of real recordings** | attribution F1 0.906; unknown-fault failure; bias, noise and dropout correction; recurring-bias memory gain; ablation trade-offs |
| **Simulated feedback** | Phase 1 Mode D (simulated feedback) only; no real feedback signal was used |
| **Exploratory / single run** | streaming demo; Phase 5 v3 and later (validation-informed) |
| **Untested hypotheses** | real error-signal detection (Wallace 2023 data); open-set attribution; latent alignment; competing decoders; correction verification; long-horizon learning; closed loop |

---

## 6. Experimental integrity

- **A1 exposure:** static held-out R² for six settings was seen in Phase 1. No later choice used those numbers, but S6–S12 is a "reserved set with documented prior exposure".
- **S6–S12 cannot be a test set for future work.**
  - It has the A1 exposure.
  - It has been scored once with U, G, C4 and references, and those results are public in this repo. Any V2 method compared on it is chosen with knowledge of V1's per-session results.
  - The held-out cache was deleted from the cloud development workspace after the run. **The Mac still has `data/cache/h1_held_out_calib.npz`** (gitignored). V2 code must not load it. The owner should delete it, or move it outside the repo, before V2 development starts.
  - Future blind testing must use FALCON's private EvalAI split (submission only with approval, never iterative tuning) or new data.
- **Sessions per experiment:**
  - Phase 1: train S0–S2, dev S3–S5 (first 5,000 bins).
  - Phase 2: rolling folds on S0–S5 (first 5,000 bins of test folds).
  - Reserved run: train S0–S5, test S6–S12 (full held-out calibration streams).
  - Phases 3–7: design S1–S3 (whole streams, decoders trained on earlier sessions); validation S4 and S5 from bin 5,000.
  - Design folds overlap Phase 2 development data, which is accepted.
- **Post-hoc hypotheses:** H1b (after Phase 2 dev); E_corr target; Phase 5 v3 hysteresis (after v1 and v2 validation); Phases 6–7 build on v3.
- **Frozen final config:** `configs/h1_final.yaml` (hash above); proposed version `configs/h1_final_proposed.yaml`.
- **Amendments:** A0 (before real data), A1 (exposure), A2 (stream lengths and budgets), A3 (Phase 2 changes), all in `docs/EXPERIMENT_PROTOCOL.md`.
- **Other deviations:**
  - Phase 4 bug rerun.
  - Phase 5 v1 → v3 iterations on validation.
  - Phase 6 errored run.
  - Release rule of 10 windows, not 5.
  - The Phase 2 oracle within-session R² was near 0 and was replaced by a pooled reference, which is not an upper bound.
- **Leakage safeguards:**
  - `_guard_heldout` environment flag.
  - One-shot `ATTEMPTS.jsonl` with `check_attempts`.
  - Approval flag checked by `check_approved`.
  - Replay engines receive neural data only; labels enter only metrics, targets and explicit supervised baselines.
  - Causality tests in `tests/unit/test_preprocessing.py` and `tests/integration/test_self_correction.py`.
  - Each run records git commit and dirty state.
- **Statistical limits:** n = 7 sessions, so the minimum exact p is 0.0156. Sessions are from one participant and not independent. Validation uses 2 sessions. Perturbation results come from 2–3 seeds. Axes are unequally weighted (axes 0–2 have about 30× less variance).
- **FALCON blind submission:** package prepared, not built, not submitted. No private-split feedback has ever been seen.

---

## 7. Execution environment

- **Python:** cloud workspace 3.13; `pyproject.toml` requires ≥ 3.10; mypy targets 3.12; ruff targets py310. The Mac's Cowork Linux VM venv (`~/venv`) runs Python 3.10.12; all 98 tests pass there.
- **Versions used for V1 results (cloud):** numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.0.5, pynwb 4.2.0, h5py 3.16.0, matplotlib 3.11.2, PyYAML 6.0.3, pytest 9.1.1, ruff 0.17.6, mypy 2.3.1. Each run's `environment.json` records the exact versions.
- **Setup:**
  ```
  python -m venv .venv && source .venv/bin/activate
  pip install -e ".[dev,data]" matplotlib
  ```
  matplotlib is needed for figures but is not in `pyproject` dependencies (a known gap).
- **Data:**
  - FALCON H1: DANDI **000954**, CC-BY-4.0.
    ```
    mkdir -p data/raw/000954
    dandi download -o data/raw/000954 https://dandiarchive.org/dandiset/000954/draft
    python scripts/build_manifest.py --root data/raw/000954 --out data/manifest.json
    ```
    `scripts/acquire_falcon_h1.sh [dandi_version]` runs the download and manifest steps.
  - Expected layout: `data/raw/000954/sub-*/…nwb` (held-in calib, held-out calib, minival files).
  - Caches: `data/cache/h1_held_in_calib.npz`, `data/cache/h1_minival.npz`. Both `data/raw/` and `data/cache/` are gitignored.
  - FALCON M2: DANDI 000953 (deleted). Candidate next datasets: Wallace 2023 (doi 10.7302/np99-cz36), MINDFUL data (Dryad doi 10.5061/dryad.n2z34tn5s).
- **Hardware:** CPU only. Each phase script takes about 1–5 min; the reserved evaluation about 2 min.
- **Mac storage:** the disk was at 97% (about 15 GB free) at handover. Do not download large datasets to the Mac without checking.
- **Cloud workflow used in V1:**
  - Development ran in a cloud Linux workspace with a copy of `data/cache`.
  - The Mac repo (`~/code/NeuroShift`) was synced by git bundle (`git bundle create`, then `git pull --ff-only <bundle> HEAD`), because the cloud session could not push to GitHub.
  - The Mac's Cowork VM shell had a 45–180 s command limit, and background processes are killed, so long scripts ran in the cloud.
- **Commands:**
  ```
  pytest -q                                   # 95 pass + 2 skip without raw data; 98 pass with data
  ruff check . && ruff format --check . && mypy src benchmarks
  python -m benchmarks.neurobench.runner --config configs/smoke_synthetic.yaml
  python -m benchmarks.neurobench.phase2.root_cause | decoder_grid | compare | freeze_values | report
  python -m benchmarks.neurobench.phase3.detection
  python -m benchmarks.neurobench.phase4.attribution
  python -m benchmarks.neurobench.phase5.correction
  python -m benchmarks.neurobench.phase6.learning
  python -m benchmarks.neurobench.phase7.integrated
  python -m benchmarks.neurobench.phase8.report results/phase3/detection/<run> results/phase4/attribution/<run> results/phase5/correction/<run> results/phase6/learning/<run> results/phase7/integrated/<run>
  python -m benchmarks.neurobench.phase8.demo_stream [--realtime --speed 10]
  # reserved evaluation: already done once; the runner refuses to run again. Do not rerun.
  python -m benchmarks.neurobench.final.{verdicts,figures,report} results/final/20261204T192257Z_h1_final [...]
  ```
- **Not tracked in Git:**
  - `data/raw/000954` (Mac; `data/` totals about 125 MB).
  - `data/cache/*.npz` (Mac and cloud).
  - The cloud-only falcon-challenge reference clone (`/tmp/ext/falcon-challenge`, re-cloneable from github.com/snel-repo/falcon-challenge).
  - Any `.venv` / `~/venv`.
  - All result artifacts are tracked.

---

## 8. Known bugs and gaps

- Hysteresis releases after 10 quiet windows, not the documented 5 (documented, not changed, so V1 results stay valid).
- matplotlib is missing from `pyproject` dependencies.
- The attributor has no working unknown-class rejection.
- The FALCON Docker image is untested; the `evalai` phase name in `submission/falcon/README.md` must be checked on EvalAI before use.
- `benchmarks/neurobench/phase2/final_eval.py` is superseded by `final/evaluate.py`; it is kept for history.
- In the demo, a memory recall can fire before the recurring fault begins (a spurious recall trigger).

---

## 9. Handover verification record (2026-12-04)

- **Tag and history:** `v1-research-baseline` → `243b7cb`. History is unchanged; tags `phase1-dev-baseline` and `v0.2-adaptation-milestone` are preserved. This section was committed after the tag (documentation only).
- **Mac (`~/code/NeuroShift`, Cowork VM, Python 3.10.12):** `pytest -q` gave 98 passed, 0 failed, 0 skipped (raw data present).
- **Cloud (Python 3.13):** 95 passed, 2 skipped (raw-data tests), 0 failed. `ruff check` and `mypy src benchmarks` are clean.
- **Working tree:** clean, no uncommitted changes. Branch `main`. **No git remote configured.**
- **Repository size:** 266 tracked files, about 24 MB tracked content; `.git` 35 MB (pack 21 MB). The largest file is `results/final/…/arrays.npz` (6.1 MB). No raw datasets are tracked.
- **Secrets scan:** `git grep` for keys, tokens, passwords and private keys found only prose matches. No credentials are tracked.
- **Dataset availability on the Mac:**
  - `data/raw/000954` present.
  - `data/cache/h1_held_in_calib.npz` and `h1_minival.npz` present.
  - `h1_held_out_calib.npz` present (see §6).
  - A stale `data/cache/sync.bundle` (old sync artifact, ignored).
  - FALCON M2 deleted.
- **Missing artifacts:** none known. All run directories cited in `docs/ARTIFACT_MANIFEST.md` exist, except a `REPORT.md` for the pre-tuning Phase 1 run, which never had one.
- **Known bugs:** §8.
- **Pending external actions (owner approval required):**
  - push to GitHub;
  - FALCON EvalAI submission (not done; never use it for tuning);
  - acquiring new datasets (Wallace 2023, MINDFUL, FALCON M2/H2).

## 2026-12-07: Gate 3C Amendment 2 completed approved restart

Authorization `de92230` preceded raw access; raw outputs `6612822` preceded independent analysis. `results/v3/gate3c_a2/20261207T193634Z_restart_primary` completed all 55 DEV dates, 53 scored and two registered empty. Fixed future/whole panels remain 44/52 dates. First-date reproduction passed 504 checks with zero numerical difference before the second DEV load; all 53 saved ten-query prefixes reproduced within 1e-8. Frozen analysis `20261207T200634Z_restart_analysis` reports F20 passed: mean R² 0.252326, median 0.262461, 41/44 positive and angle 50.007697 degrees. F20 minus F10 is 0.087896, with positive IID/block-five lower bounds; all matched controls pass. Independent reconstruction passed 19,824 checks. No excluded date, retuning or new family.

`docs/V3_GATE3C_A2_REPORT.md` links complete curve, sessions, intervals, actual paid payloads, adverse cases, numerical/latency evidence and all historical accounting. `20261207T202725Z_final_evidence` preserves artifact-only cumulative reporting: 1,012 unique restart query trials, 20 repeated failed-attempt deliveries, 529 historical A1 overlaps, 3,307.599637 conservative CPU-second charge including prior consumption, and a 616,929,342-byte retained-artifact snapshot before final engineering evidence. Three future dates remain nonpositive; three worsen from F10. Original metadata failure remains scientifically unevaluable, A1 remains negative, protocols and tags are unchanged. New source fitting, source-calibration recordings, protected data, secondary experiments and hardware remain closed. This is one-participant familiar DEV with simulated task feedback, not autonomous or clinical validation. Stop for owner review.

## 2026-12-07: F20 accepted; Amendment 3 proposal only

The owner accepted `03daeebdd9f457459bd4242d8524f39457dda219` as the successful registered A2 primary and froze reset F20 as the decoding foundation. No scientific file, learning-curve point, failed attempt, adverse date, source ledger or milestone tag is changed. `docs/V3_GATE3C_AMENDMENT3_PROTOCOL.md`, `configs/v3/gate3c_amendment3.json`, `docs/V3_GATE3C_AMENDMENT3_GRID.csv` and `docs/protocol_reviews/gate3c_amendment3_freeze.json` propose one self-funded pooled-ten-query primary with unchanged full-neural architecture/objective and exact source coordinates. Noninferiority to F20, absolute accuracy, cost reduction, added value over reset R10 and explicit harmful-transfer guards are conjunctive. Recent/random and budget curves are diagnostics, with one explicitly conditional zero-current probe and no primary-failure rescue. No source, memory-policy or scientific fit and no recording access occurred.

`docs/V3_GATE3C_A3_MATHEMATICS.md` explains unique acquisition identities, data-only historical increments, one source prior, chronology, self-funded histories, numerical solves and limitations. `docs/V3_GATE3C_A3_ADVERSE_DATES.md` derives diagnostics from accepted JSON artifacts without excluding or retuning against any date. Protocol-review directories ending `_gate3c_amendment3`, `_gate3c_amendment3_final` and `_gate3c_amendment3_freeze` preserve superseded/final storage arithmetic and engineering provenance. Final proposed retention bound is 674,410,576 bytes within the 700 MB retained allocation; the study ceiling remains 7,200 CPU-seconds and one GB incremental files, with all prior A2 accounting preserved separately. All protected data, source recordings, validation/evaluation, hardware and external submissions remain closed. Stop for approval before implementation or execution.

## Gate 3C Amendment 3 approved pre-data execution freeze

The owner approved the complete frozen protocol at `6ace784` for implementation and exactly one primary grid execution. `configs/v3/gate3c_a3_execution.json` and `docs/V3_GATE3C_A3_EXECUTION.md` are additive authorization; the proposal/model/grid/thresholds remain byte-preserved. `src/neuroshift/v3/evidence.py` and `benchmarks/neurobench/v3/gate3c_a3*.py` implement strictly earlier self-funded data-only memory, one source prior, acquisition deduplication and independent reconstruction. `docs/V3_GATE3C_A3_IMPLEMENTATION.md` maps the mathematics to code. F20 at `03daeeb` remains accepted; P10 alone determines the primary.

Pre-data evidence is `results/v3/gate3c_a3/20261207T232604Z_predata_engineering`: 306 full local passes/four existing skips, four final authorization/short-history guards and five changed replay/report checks, with exact-freeze CI required before raw access. Metadata-only allocation is below the frozen 674,410,576-byte estimate and 700 MB retained ceiling; all prior evidence is included. No recording, new source fit or scientific memory experiment has started at this freeze. Preserve all future negative transfers and failed attempts; stop for review on any interruption or after the final verdict without selecting a diagnostic alternative.


## 2026-12-07: Gate 3C Amendment 3 completed negative primary

The owner approved frozen proposal `6ace784`. Additive clean implementation freeze `e7b8a3d` passed exact-revision CI 47948607256 before the only primary invocation. `results/v3/gate3c_a3/20261207T235854Z_primary` completed all 55 DEV dates, 53 scored and two registered empty; 1,484 rows preserve the complete grid. All six reset-budget paths reproduced A2 exactly on all 53 scored dates before the next raw read. Raw outputs were committed at `5e8c6c7` before the single analysis at `20261208T001218Z_analysis`, preserved at `f1e9381`.

P10 **failed**: mean future R² 0.112464, median 0.153876, 33/44 positive and angle 63.518878 degrees. It failed absolute accuracy, noninferiority to F20, added value over R10 and harmful-transfer criteria. P10−F20 mean future difference was −0.139862; 24/44 dates lost >0.02 R² against R10, worst −0.522436 on 2017-05-24. Both uncertainty methods and every diagnostic arm/date are retained. Feedback-cost and computational criteria passed, but cannot override the conjunctive primary. No alternative retrieval or budget policy is selected. F20 at `03daeeb` remains accepted.

Independent reconstruction passed 29,298 checks; maximum coefficient/metric differences were 2.6701e-14/5.6577e-13. Chronology, self-funded cap prefixes, acquisition identities and one source prior per solve were verified. No source or protected recording was accessed and no source fit occurred. P10 owns 529 historical/current acquisition identities across the trajectory, 1,664 target-coordinate scalars; with source supervision once, 4,958 versus F20's 6,376 scalars. This is 22.24% total scalar reduction, not 50%, and does not compensate for accuracy failure.

`docs/V3_GATE3C_A3_REPORT.md` links full curves, both CIs, session and adverse-date tables, complete feedback payloads, resources and mathematical/implementation walkthroughs. Final evidence `20261208T005505Z_final_evidence` is artifact-only; a preceding partial reporting export `20261208T005445Z_final_evidence` preserves a CSV alias-column mismatch, repaired without a scientific replay. Recorded solve-update timings exclude shared Gram construction; initialization timings exclude historical matrix accumulation. Full end-to-end update/build latency was not separately retained, and no new benchmark fills that gap. Peak replay RAM was 3,042,754,560 Darwin bytes; it is separate from the file ceiling. Conservative cumulative CPU charge is 3,351.388642/7,200 seconds. All historical artifacts, the failed A2 attempt, adverse cases and tags remain unchanged. Stop for owner review; no further experiment, weighting, forgetting, selective retrieval, protected data, independent validation, hardware or submission.

Postrun engineering: the first full suite preserved 315 passes, four existing skips and one pre-data storage-test isolation failure. The production guard correctly rejected another allocation over completed artifacts. Additive temporary attempt isolation and a regression requiring completed-state rejection preserve every original assertion, frozen source file and resource threshold. See `results/v3/gate3c_a3/20261208T010824Z_postrun_engineering` for the failure, repair, pre-data CI and final checks. No scientific retry or raw access occurred.

## 2026-12-07: historical-trust investigation completed, synthetic primary negative

The owner accepted A3 as negative and separately authorized literature, mathematical investigation, bounded synthetic experiments and education. Artifact-only checkpoints4eec242/7de366f precede synthetic freeze647e0b2. One clean execution produced256 decoder cells and384 scalar trajectories; raw results were committed at65b4033 before independent reconstruction. `results/research/historical_trust/20261208T032104Z_synthetic` retains every cell, paid payload and source array. The portfolio gate primary failed: zero history use, exactly reset loss and worse mean loss than established expert controls. No alternative is promoted and no Amendment4 neural protocol is prepared. F20 at03daeeb remains accepted.

Independent audit `20261208T032345Z_independent_audit` passed2,488,640 checks, max error8.1713e-14. Artifact-only challenge `20261208T032752Z_challenge` verifies generated worlds exactly and clarifies remaining scalar metadata. Disagreement-budget field B is nominal, not equal expected feedback across policies; actual costs are disclosed separately, primary unchanged. `20261208T032530Z_synthesis` contains complete comparisons/intervals/scalar failure tables. Primary CPU109.283186 seconds, independent reconstruction74.242873; raw bytes88,755,336 before resources JSON. No new runtime dependency, source neural fit or recording access.

`docs/HISTORICAL_TRUST_REPORT.md` gives the review decision and reproducibility instructions. `NOVELTY_AUDIT.md`, `MATHEMATICAL_FINDINGS.md`, `HISTORICAL_TRUST_SEMANTIC_LIMITS.md`, `LEARNING_GUIDE.md` and `OPEN_QUESTIONS.md` separate established tools, exact assumptions, ten educational concepts and unresolved feedback requirements. Future semantic risk needs an independently justified persistence/drift bridge; retrospective evidence and all-reset safety are insufficient. No novelty, autonomous correction or clinical claim is made. All historical files/tags are checked byte-preserved. Automatic approval review rejected publishing this new proprietary payload to GitHub without explicit authorization. Keep it local pending owner review; remote exact-revision CI remains pending, main unchanged.
