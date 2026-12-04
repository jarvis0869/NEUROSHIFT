# Architecture

NeuroShift is a library (`src/neuroshift/`), a benchmark harness (`benchmarks/neurobench/`), and a set of frozen result directories (`results/`). Every component that runs at inference time is causal: its output for window *t* depends only on neural data and model outputs up to the end of *t*. Tests enforce this (`tests/unit/test_preprocessing.py`, `tests/integration/test_self_correction.py`).

## Inference loop

```mermaid
flowchart LR
  X[Binned spikes<br/>176 ch, 20 ms] --> S[Causal exp. filter<br/>240 ms]
  S --> Z[Normalise]
  Z --> L[4 lags, stride 160 ms]
  L --> D[Ridge readout<br/>7 velocities]
  D --> O[Output]
  S -->|every 1 s window| DET[Detect<br/>movement-state risk]
  D --> ATT
  S --> ATT[Identify<br/>attributor, 7 causes + unknown]
  ATT --> H[Hysteresis<br/>act after 5 windows, release after 10 quiet ones; noise at once]
  H --> C[Correct<br/>debias / noise hold / dropout fill]
  C --> O
  H --> M[(Episodic memory<br/>cause -> correction)]
  M -->|recall on recurrence| C
  S --> U[Adapt<br/>running normalisation U]
  U --> Z
```

The movement-gated gain (`GainTable`) is an optional output stage. It is off in the default "full" system because it amplifies errors under injected faults.

## Modules

| Module | Role | Key objects |
|---|---|---|
| `data/` | FALCON H1 loading from NWB, cached arrays, synthetic data | `load_h1_cached`, held-out guard (`NEUROSHIFT_ALLOW_HELDOUT`) |
| `preprocessing/causal.py` | Causal filter, lag stack, streaming features | `FeatureConfig`, `StreamingFeatures`, `NormParams` |
| `decoders/linear.py` | Ridge decoder and bootstrap ensembles | `fit_linear`, `fit_ensemble`, `train_mask` |
| `adaptation/running_norm.py`, `policy/phase2.py` | U and the Phase 2 policy family (gated, rate-bounded, utility-gated) | `RunningNorm`, `replay_policy` |
| `detection/features.py` | 12 causal window features: output energy, AR residual, ensemble disagreement, latent Mahalanobis, PCA reconstruction, dynamics residual, CUSUM, movement probability | `DetectorReference`, `window_features` |
| `perturb.py` | Injected causes with known onset: drift, gain, dropout, noise, remap, output bias; unseen crosstalk | `Perturbation`, `sample` |
| `attribution.py` | Cause classifier with an unknown threshold | `Attributor`, `attribution_features` |
| `correction.py` | The integrated loop, hysteresis, memory, gain table | `Components`, `run_loop`, `GainTable` |
| `replay/`, `telemetry/` | Chronological replay, run directories with git state and environment | `new_run_dir`, `write_json` |

## Experiment harness

Each phase has one script under `benchmarks/neurobench/phaseN/` that writes a timestamped run directory with `environment.json` (packages, git commit, dirty flag) and raw rows. Reports and figures are regenerated from those files only (`phase8/report.py`, `final/report.py`). Earlier runs are never overwritten; superseded runs stay and are referenced in `docs/RESEARCH_LOG.md`.

## Data discipline

- Held-in S0–S5: development. Phases 3–7 split them into design (S1–S3) and validation (S4/S5 tails).
- Held-out S6–S12: read once for the reserved evaluation (`results/final/`), guarded by an environment flag and an attempts ledger (`ATTEMPTS.jsonl`).
- Labels enter targets, metrics and explicitly supervised baselines only.

## External interface

`submission/falcon/neuroshift_decoder.py` wraps the frozen decoder and U in FALCON's `BCIDecoder` interface, bin by bin. A test checks it equals the offline replay to 1e-8. It is prepared, not built or submitted.
