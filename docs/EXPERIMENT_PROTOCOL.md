# Experiment protocol

Version 0.1, written 2026-12-04, before any data was loaded. Changes after the first held-out run must be dated amendments at the end of this file. Discarded runs are kept and explained.

## 1. Splits

| Role | Data | Labels online? | Used for |
|---|---|---|---|
| Train | H1 held-in calibration, S0–S5 | yes | fitting decoders |
| Development | train on S0–S2, replay S3–S5 held-in data | no (Modes A, B) | choosing every threshold, window and hyperparameter |
| Held-out test | H1 held-out calibration, S6–S12, replayed in time order | never in Modes A, B, D; budgeted in Mode C | final numbers, once |
| Official | FALCON private evaluation | n/a | optional EvalAI submission, reported separately |

No random time-bin splits. All splits are by session, then by time within a session.

## 2. Causality contract

At replay step t the system may read neural bins 0..t of the current stream and anything from training sessions. It may not read behaviour of the current session, except:

- Mode C: labels of the first B seconds of each session (the label budget), which are then excluded from scoring.
- Mode D: simulated feedback events, which arrive with a configured delay and are derived from ground truth through a documented noise model.

The prediction for bin t is written to the run log before any feedback about bin t is released. Normalisation statistics are computed from past bins only. Ground truth enters only `neurobench/metrics`, after the replay ends. A test asserts that the replay engine never passes label arrays to the adapter or the policy in Modes A and B.

## 3. Feedback modes

- **A Static:** fixed decoder.
- **B Unsupervised:** adaptation from neural data and model-derived signals only.
- **C Limited supervised:** label budgets B ∈ {0, 5, 15, 30, 60} s per session, taken from the session start.
- **D Simulated implicit feedback:** binary "error" events derived from windowed true error, with false-positive rate, miss rate and delay as parameters. Reported as simulation, never as decoded neural feedback.
- **E Neural error feedback:** not possible on H1. Only as a separate EEG study if pursued.

## 4. Definitions (to be fixed on development data)

- **Window:** non-overlapping windows of W bins within `eval_mask`. Candidate W ∈ {25, 50} (0.5 s, 1 s); chosen on development data.
- **Windowed error:** variance-normalised MSE of the window, using the training-set variance of each output.
- **Error event:** windowed error above the 80th percentile of windowed error of the static decoder on development sessions. The percentile is pre-registered; the numeric threshold is computed on development data and frozen.
- **Update:** any change to decoder or preprocessing parameters. Each has an ID, a timestamp, a proposer and a gate decision.
- **Update effect:** retrospective, over the next H bins (H fixed on development data): Δ = (MSE without update − MSE with update) / training output variance, averaged over outputs, i.e. an R² change against the fixed training variance (a short horizon has too little variance of its own). Both counterfactuals use the same bins.
- **Harmful update:** ΔR² < −0.02. **Beneficial:** ΔR² > +0.02. Otherwise neutral. The 0.02 margin is pre-registered.

## 5. Hypotheses and decision rules

As stated in `RESEARCH_BRIEF.md` §6 (H1–H4). They are tested once, on held-out data, after this protocol is frozen.

## 6. Statistics

- Unit of analysis: session (n = 7 held-out). Bins and windows are never treated as independent samples for significance.
- Paired comparisons: per-session differences, reported in full; Wilcoxon signed-rank (exact) and sign counts. With n = 7 the minimum two-sided p is 0.0156; we report effect sizes and counts, not just p.
- Intervals: session-level bootstrap (resample sessions, 10,000 draws) for mean differences, labelled as descriptive given n = 7.
- AUROC/AUPRC: computed per session on windows, then summarised across sessions.
- No multiple-comparison claims beyond H1–H4.

## 7. Metrics recorded per run

Decoding: R² (FALCON definition), per-axis R², RMSE, Pearson r per axis. Reliability: AUROC, AUPRC, false alarm and miss rate at the frozen threshold, detection delay, risk-coverage curve. Adaptation: number of proposed / accepted / rejected / rolled-back updates, harmful / beneficial / neutral counts, recovery time, worst session, retention on a held-in replay. Systems: median and p95 per-bin latency, adaptation latency, peak memory.

## 8. Reproducibility record

Every run writes `results/<run_id>/` with: git commit and dirty state, `manifest.json` hash, session IDs, full resolved config, seed, package versions, CPU and OS, model parameters, feedback mode, per-bin predictions, adaptation event log, metrics and runtime. Reports are generated only from these files.

## 9. Perturbation experiments

Run after the natural-drift evaluation and reported separately. Applied to held-out streams: firing-rate gain, channel dropout, gradual drift, abrupt shift, added noise, correlation change; and for Mode D: delay, corruption. Every perturbation records its parameters and seed. A clean control (no perturbation) is run with the same seeds. Gate thresholds are not retuned for perturbations.

## Amendments

(none)

### Amendment A0 (2026-12-04, before any real data was loaded)

- Update effect uses the training output variance as denominator (see §4).
- H3 is assessed on both the harmful **count per session-hour** and the harmful **fraction**: the synthetic plumbing run showed the fraction can rise while the count falls.
- Mode C has two variants: weights-only and weights+normalisation; the few-shot ridge strength is chosen on development data from a grid.

### Amendment A1 (2026-12-04): protocol deviation, disclosed

During the first real-data sanity check I computed the **static** decoder's R² on the held-out calibration split (S6–S12) for six settings (n_lags ∈ {1, 5} × alpha ∈ {1, 100, 1e4}), alongside held-in minival. Session-mean held-out R² ranged from −0.32 to −0.16. This was not planned and breaks the rule that held-out data is looked at once, after freezing.

Mitigation: no choice is taken from those numbers. Features, ridge strength and every gate threshold are chosen on the development protocol only (S0–S2 → S3–S5), by the rule written in the dev config, and the choice is recorded before the held-out run. Readers should still treat the static held-out number as seen in advance. Adaptive strategies have not been run on held-out data.

### Amendment A2 (2026-12-04): stream length and label budgets, from the data manifest

Held-out calibration data is about 96–106 s per session (two files per session). Label budgets become {5, 10, 20, 30} s and Mode C is scored after the first 30 s. Development test streams are cropped to their first 5,000 bins (100 s) so that thresholds are set on streams of the same length as the held-out ones.

### Amendment A3 (2026-12-04): Phase 2

Phase 2 is pre-registered in `docs/PHASE2_PLAN.md` (rolling-origin development folds, candidate budget, selection and stopping rules, hypothesis H5). Results: `docs/PHASE2_ROOT_CAUSE.md`. Changes to the final protocol: the decoder uses 4 lags at a stride of 8 bins (alpha 3e5); H1b (excess-error events) is added; the proposed final configuration is `configs/h1_final_proposed.yaml`, which has not been approved or run. S6–S12 is described as a reserved evaluation set with documented prior exposure.
