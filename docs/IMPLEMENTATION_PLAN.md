# Implementation plan

## Lessons carried over from TracePilot

From reading `jarvis0869/TracePilot` (main and `experimental/external-validation`):

- Separate "executed" from "verified". Here: a decoder *proposes* an update; the gate *accepts* it; the metrics module, which alone reads ground truth, *verifies* its effect afterwards.
- Hard constraints before soft scores. The gate has hard rules (budget, minimum observation window, bounded parameter change) that a high reliability score cannot outvote.
- Abstention is a first-class outcome and is counted, not hidden.
- Ablations report what each safeguard costs and what it prevents.
- Pre-registration and dated amendments; rejected features stay in an experimental branch, off by default.
- Every README number traces to a raw trial file.

## Package layout (v1, kept small)

```
src/neuroshift/
  data/        nwb loading (FALCON-compatible), manifest, session index
  preprocessing/ causal binning check, causal normalisation, history features
  decoders/    ridge with history; GRU later only if justified
  reliability/ shift scores, ensemble disagreement, prediction-jump score
  adaptation/  running-normalisation adapter; FA-Procrustes aligner (v1.1)
  policy/      explicit gate: states, rules, budget, rollback
  replay/      chronological replay engine with the causality contract
  telemetry/   run records
benchmarks/neurobench/  runner, baselines, perturbations, metrics, report
```

`uncertainty/` and `drift/` from the original sketch are merged into `reliability/`, because both produce scores that the gate consumes and they are evaluated the same way. `streaming/` is `replay/`: there is no live stream.

## Milestones and exit criteria

| # | Deliverable | Exit criterion |
|---|---|---|
| 1a | Package, synthetic data generator, ridge decoder, replay engine, metrics, tests, CI | `pytest` green; leakage tests pass; R² matches sklearn on fixtures |
| 1b | Real H1 load and static baseline | Ridge CV R² on held-in calib comparable to FALCON's reported 0.26 (same order); manifest written |
| 2 | Reliability scores and H1 test on development sessions | Development AUROC computed; thresholds frozen in the protocol |
| 3 | Adapters (running norm; FA-Procrustes) and gate | Ungated vs gated runs on development sessions |
| 4 | NeuroBench held-out run, few-shot curve, ablations, perturbations | `results/REPORT.md` generated from raw runs |
| 5 | Hardening | CI with lint and types; regression test on a real file |
| 6 | Dashboard and README | Every figure from stored runs; data provenance labelled |

## Compute

CPU only. A ridge decoder with 7 outputs and a few hundred features trains in seconds. The replay engine processes one 20 ms bin at a time, with a batched fast path proven equivalent by test.

## Blockers (2026-12-04)

- Data download requires the local machine (`~/NeuroShift` folder connection).
- Push requires repository access for this session to `jarvis0869/NEUROSHIFT`.
