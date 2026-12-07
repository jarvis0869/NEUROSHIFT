# NeuroShift

Current research asks whether a decoder can **detect, identify, correct, adapt, learn and verify its own mistakes**, using minimal feedback and reusable knowledge. V3 studies a lightweight affine RLS learner on existing PRI-T recordings. It requires no LLM or external reasoning agent at runtime. Independent validation, evaluation and hardware remain closed pending owner review.

The H1 results below are the historical V1 account. Later held-in studies found additional output-correction headroom, but failed to establish reliable causal correction prediction, memory specificity or autonomous semantic verification. They supersede any broader interpretation that normalization solves the full research problem. Gate3C met correction and feedback-efficiency criteria on DEV; detection, memory specificity, verification coverage and calibration failed. [Full Gate3C report](docs/V3_GATE3C_REPORT.md). Current provenance and data-access status: [migration verification](docs/V3_MIGRATION_VERIFICATION.md), [Gate3C execution contract](docs/V3_GATE3C_EXECUTION.md), [mathematical limits](docs/V3_GATE3C_MATHEMATICS.md), [research log](docs/RESEARCH_LOG.md).

**Can an intracortical motor decoder adapt to day-to-day neural drift without labels, and can it tell when adaptation will hurt?**

NeuroShift is a research codebase and benchmark (NeuroBench) that tests this question on the public FALCON H1 dataset: one human participant with Utah arrays in motor cortex, attempted 7-DoF reach and grasp, open loop. The answer it reached, under a pre-registered protocol and a single locked evaluation:

- **Unlabeled causal re-normalisation works.** It raises cross-session R² from 0.120 to 0.179 (+0.059, +49%) and improves all 7 reserved sessions.
- **Gating it does not help in any material way.** No reliability gate tested beat ungated updates beyond a trivial margin. Whether an update will help could not be predicted from causal signals.
- **The detection target changes the answer.** Label-free scores do not detect large decoding errors, which mostly mark fast movements. They do moderately detect error that labelled recalibration would remove (AUROC ≈ 0.66).

Phases 3–8 then asked whether the same decoder can **detect, identify, correct and learn** from its own errors, on held-in data only ([capability matrix](docs/CAPABILITY_MATRIX.md), [technical report](docs/TECHNICAL_REPORT.md)):

| Capability | Verdict | One-line evidence (validation S4/S5) |
|---|---|---|
| Adapt | Supported | U: +0.059 R² on reserved S6–S12, 7/7 sessions |
| Detect | Supported, with a caveat | AUROC 0.74/0.79 for large-error windows, but by predicting fast movement |
| Identify | Partially supported | Injected causes: macro-F1 0.91; an unseen cause is never flagged unknown |
| Correct | Partially supported | Fixes injected bias, noise, dropout; on natural data does nothing beyond U |
| Learn | Partially supported | Small gain on a recurring injected bias; warm start across sessions hurts |

The short version: on H1 nearly all recoverable loss is drift, which label-free re-normalisation already fixes. The self-correction machinery works on injected faults and found nothing to fix in natural recordings.

> **Read this before the numbers.** The reserved sessions S6–S12 are not an untouched test set. A different static decoder was scored on them once by mistake early in the project ([amendment A1](docs/EXPERIMENT_PROTOCOL.md)). Every evaluated setting was chosen on held-in sessions only, and the final run happened once under a frozen, hashed configuration ([preflight audit](docs/PREFLIGHT_AUDIT.md)). All results are offline replay of open-loop recordings; nothing here is closed-loop or clinical evidence.

## 1. Problem

Decoders trained on earlier sessions lose accuracy on later ones because recorded signals change. Existing remedies either need labels or task structure (ReFIT, CLDA, retrospective target inference) or align neural distributions without labels (manifold alignment, ADAN, Cycle-GAN, NoMAD). Unlabeled adaptation has a documented failure mode: distribution matching can accumulate error (Wilson et al.). Two questions are therefore practical. Does a decoder know when it is wrong? Can it decide when *not* to adapt? Sources and a novelty matrix: [RELATED_WORK](docs/RELATED_WORK.md).

## 2. What was tested

| ID | Hypothesis | Verdict on S6–S12 |
|---|---|---|
| H2 (primary) | Unsupervised adaptation improves cross-session R² over the improved static decoder | **Supported**: 7/7 sessions, +0.059 R², exact p = 0.0156 (the minimum at n = 7) |
| H4 | Adaptation does not lower the worst session | **Supported** (0.123 vs 0.080) |
| H3 | A gate reduces harmful updates while keeping ≥ 50% of the gain | Phase 1 gate: **met by a 1.1-point margin** whose sign reversed from development, with lower R² than ungated in 5/7 sessions. Consistency gate: **not supported** |
| H1 | Label-free scores detect large decoding errors | **Not supported** (best mean AUROC 0.56) |
| H1b (new) | Shift or disagreement scores detect recalibration-correctable error | **Supported** (disagreement AUROC 0.66, 6/7); formulated after development, needs replication |
| H5 | Adaptation utility is predictable from causal features | **Failed on development**; not claimed |

Full reasoning: [HYPOTHESIS_VERDICTS](docs/HYPOTHESIS_VERDICTS.md). All tables: [results/final/FINAL_REPORT.md](results/final/FINAL_REPORT.md).

## 3. System

```mermaid
flowchart LR
  N[Binned spikes<br/>176 ch, 20 ms] --> F[Causal exp. filter<br/>240 ms]
  F --> Z[Normalise<br/>mean, std]
  Z --> L[4 lags, stride 160 ms]
  L --> D[Ridge readout<br/>7 velocities]
  F --> P[Adaptation policy<br/>end of each 1 s window]
  P -->|accepted update| Z
  D --> R[Prediction log]
  R --> E[Retrospective evaluation<br/>only module that reads labels]
```

| Path | Content |
|---|---|
| `src/neuroshift/data` | NWB loading matching FALCON's binning exactly; manifest; held-out access guard |
| `src/neuroshift/preprocessing` | causal filter, strided lags, streaming equivalent, missing-channel handling |
| `src/neuroshift/decoders` | ridge with optional shrinkage to a prior; leave-one-session-out ensemble |
| `src/neuroshift/policy` | Phase 1 gate; Phase 2 policies (shift trigger, CUSUM, bounded EMA, consistency check, utility gate) |
| `src/neuroshift/replay` | chronological replay; receives neural data only |
| `benchmarks/neurobench` | runners, metrics, baselines, Phase 2 analyses, final evaluation, reports, figures |

## 4. Method

**Decoder.** For smoothed rates s_t (causal exponential kernel, τ = 240 ms, truncated at one τ as in FALCON), features are x_t = [z_t, z_{t−8}, z_{t−16}, z_{t−24}] with z = (s − μ)/σ. The prediction is ŷ_t = Wᵀx_t + b, where W minimises ‖Y − XW − b‖² + α‖W‖² with α = 3·10⁵ on held-in S0–S5 (still bins excluded). The lags cover the 120–300 ms by which neural activity leads the recorded kinematics ([root cause](docs/PHASE2_ROOT_CAUSE.md)).

**Adaptation (U).** After each 1 s window, with the last 30 s of smoothed rates having mean m and standard deviation v: μ ← ½μ + ½m, σ ← ½σ + ½v. Weights never change, no update happens in the first 10 s, and the update affects only later windows.

**Gates compared.** The Phase 1 reliability gate (G) uses shift and ensemble-disagreement triggers, an acceptance test, bounded steps and rollback. Phase 2 tested a PC-space Mahalanobis trigger, CUSUM accumulation, bounded-rate EMA, an output-consistency check (C4) and a learned utility gate. The utility gate was dropped when H5 failed.

**Evaluation.** The metric is FALCON variance-weighted R² on eval_mask bins, per session. Harm is counted per 1 s window: the deployed adaptive decoder's error exceeds static by > 0.02 training-variance units. Statistics are paired at session level (exact Wilcoxon, exact sign test, session bootstrap). Bins are never treated as independent.

## 5. Results (reserved S6–S12, n = 7)

| Method | mean R² | worst | Δ vs static (sessions better) | harmful windows | updates / min | policy ms / s |
|---|---|---|---|---|---|---|
| Static | 0.120 | 0.080 | n/a | n/a | 0 | 0.18 |
| **Ungated re-normalisation (U)** | **0.179** | **0.123** | **+0.059 (7/7)** | 16.4% | 55.0 | 1.04 |
| Phase 1 gate (G) | 0.175 | 0.101 | +0.054 (7/7) | 15.3% | 18.6 | 2.89 |
| Consistency gate (C4) | 0.177 | 0.122 | +0.057 (7/7) | 16.9% | 40.8 | 8.01 |
| Per-file normalisation, non-causal (reference) | 0.176 | 0.127 | +0.056 | n/a | n/a | n/a |
| Pooled, label-informed (reference) | 0.153 | 0.099 | +0.033 | n/a | n/a | n/a |
| Few-shot ridge, 30 s labels (after 30 s) | 0.125 | n/a | U on same bins: 0.171 | n/a | n/a | n/a |

Per-bin causal inference costs a median of 21 µs against a 20 ms bin. The development estimate of U's gain (+0.046, 4 folds) was close to the reserved one (+0.059).

![Static vs adaptive](results/final/20261204T192257Z_h1_final/figures/fig1_static_vs_adaptive.png)
![Per-session gain](results/final/20261204T192257Z_h1_final/figures/fig2_per_session_gain.png)

All eight figures (trajectories, rolling error with adaptation events, cost, ROC/PR, supervision budget, benefit vs harm) are in [the final report](results/final/FINAL_REPORT.md).

## 6. How the project got here (including what failed)

| Phase | Outcome | Record |
|---|---|---|
| 0 | Literature and dataset verification; protocol | [RESEARCH_BRIEF](docs/RESEARCH_BRIEF.md), [DATASETS](docs/DATASETS.md), [EXPERIMENT_PROTOCOL](docs/EXPERIMENT_PROTOCOL.md) |
| 1 | Reliability gate on development data: did not beat ungated adaptation; error detection at chance | tag `phase1-dev-baseline`, `results/2026*_h1_dev` |
| 2 | Root cause: decoder ignored the neural lead; error event measured movement speed. Five pre-registered redesigns: none beat ungated beyond a 0.002 tie | [PHASE2_PLAN](docs/PHASE2_PLAN.md), [PHASE2_ROOT_CAUSE](docs/PHASE2_ROOT_CAUSE.md), [ADR 0001](docs/adr/0001-phase2-model-selection.md) |
| Final | Preflight audit, approval commit, one run on S6–S12 | [PREFLIGHT_AUDIT](docs/PREFLIGHT_AUDIT.md), [FINAL_REPORT](results/final/FINAL_REPORT.md) |
| 3–7 | Detect, identify, correct, learn, integrate; design S1–S3, validation S4/S5 tails; injected faults reported apart from natural data | [PHASE3_8_PROTOCOL](docs/PHASE3_8_PROTOCOL.md), [PHASES3_7_REPORT](results/PHASES3_7_REPORT.md), [RESEARCH_LOG](docs/RESEARCH_LOG.md) |
| 8 | Tests, architecture, report, streaming demo, FALCON submission package (not submitted) | [ARCHITECTURE](docs/ARCHITECTURE.md), [TECHNICAL_REPORT](docs/TECHNICAL_REPORT.md), [submission/falcon](submission/falcon/README.md) |

Limitations: [LIMITATIONS](docs/LIMITATIONS.md).

## 7. Reproduce

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"
pytest -q                                                    # 95 tests; real-data tests run when data is present
mkdir -p data/raw/000954 && dandi download -o data/raw/000954 https://dandiarchive.org/dandiset/000954/draft
python scripts/build_manifest.py --root data/raw/000954 --out data/manifest.json
python -m benchmarks.neurobench.runner --config configs/smoke_synthetic.yaml     # plumbing smoke test
python -m benchmarks.neurobench.phase2.root_cause                                # Phase 2 analyses (held-in only)
python -m benchmarks.neurobench.phase2.decoder_grid
python -m benchmarks.neurobench.phase2.compare
# Final evaluation: refuses to run twice; see docs/PREFLIGHT_AUDIT.md
NEUROSHIFT_ALLOW_HELDOUT=1 python -m benchmarks.neurobench.final.evaluate configs/h1_final.yaml
python -m benchmarks.neurobench.final.verdicts results/final/<run>
python -m benchmarks.neurobench.final.figures  results/final/<run>
python -m benchmarks.neurobench.final.report   results/final/<run> results/phase2/compare/<run>
# Phases 3-7 (held-in only), report, and the streaming demo
python -m benchmarks.neurobench.phase3.detection
python -m benchmarks.neurobench.phase4.attribution
python -m benchmarks.neurobench.phase5.correction
python -m benchmarks.neurobench.phase6.learning
python -m benchmarks.neurobench.phase7.integrated
python -m benchmarks.neurobench.phase8.report <det> <attr> <corr> <learn> <integ>   # run directories
python -m benchmarks.neurobench.phase8.demo_stream [--realtime --speed 10]
```

![Streaming demo](results/phase8/demo/demo_timeline.png)

The held-out split cannot be loaded without `NEUROSHIFT_ALLOW_HELDOUT=1`, and the final runner keeps a one-shot attempt log. CPU only; the whole final evaluation takes about 2 minutes.

## Data, licence, AI assistance

FALCON H1: DANDI 000954, CC-BY-4.0 (Karpowicz, Ye et al., NeurIPS 2024 Datasets and Benchmarks). Loading follows github.com/snel-repo/falcon-challenge (MIT). NeuroShift code: MIT.

Parts of this repository were written with an AI assistant (Claude, by Anthropic). Every result is generated from stored run artifacts.
