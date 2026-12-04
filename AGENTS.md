# Instructions for engineering agents (ChatGPT/Codex, Claude, others)

## Before you change anything

1. Read `HANDOVER.md`, then `docs/V2_RESEARCH_BACKLOG.md` and `docs/ARTIFACT_MANIFEST.md`.
2. Run `pytest -q`, `ruff check .`, `mypy src benchmarks` and record the result.

## Mandatory rules

- **Preserve the V1 research baseline.** Tag `v1-research-baseline` and every file under `results/` are a record. Never edit or delete a past run, never rewrite Git history, never move the tag. New work goes in new run directories and new modules or config entries; V1 code paths stay runnable and their tests stay green.
- **Never fabricate experimental results.** Every number in a document must come from a run directory in this repository. If a run fails or is skipped, say so.
- **Never hide negative findings.** Failed methods, buggy runs and superseded runs stay in `results/` and are logged in `docs/RESEARCH_LOG.md` with the same prominence as positive ones.
- **Never silently introduce unavailable behavioural labels into online adaptation.** Online components receive neural data and model outputs only. Labels may enter targets, metrics and baselines that are explicitly named "supervised" or "label-informed".
- **Never use future observations during causal inference.** The output for bin or window t depends only on data up to t. Add a causality test for every new online component (pattern: perturb data after t, assert outputs up to t are unchanged).
- **Never optimise against a supposedly independent test set.** FALCON H1 S6–S12 is spent; it is not a test set for V2 (see `HANDOVER.md` §6). FALCON's private split is never used for iterative tuning, and nothing is submitted to FALCON/EvalAI without the owner's explicit approval. Pre-register criteria (as in `docs/PHASE3_8_PROTOCOL.md`) before looking at any held-back data.
- **Distinguish real neural recordings, synthetic perturbations and simulated feedback** in every table, figure title and claim.
- **Generate metrics and figures from actual execution artifacts.** Report scripts read run directories; no hand-typed numbers in figures.
- **Implement meaningful automated tests.** Tests must be able to fail: causality, label isolation, equivalence of streaming and offline paths, reproducibility with seeds, and regression on stored artifacts.
- **Prefer experimentally justified algorithms over architectural complexity.** A component that does not beat its simpler ablation on pre-registered criteria is reported, not shipped as default.
- **Maintain TracePilot-level engineering and reproducibility standards** (https://github.com/jarvis0869/TracePilot): typed code, lint and type checks clean, every run records git commit, dirty state, config and environment, and a research log entry per experiment.

## Practical conventions

- Future commits use name `jarvis0869` and email `vohrap.works.uwaterloo@gmail.com`; preserve all historical attribution.
- Python ≥ 3.10; `ruff` line length 120; `mypy src benchmarks` clean.
- New experiments: `benchmarks/neurobench/<phase or topic>/<name>.py`, writing to `results/<topic>/<timestamp>_<name>/` via `neuroshift.telemetry.record.new_run_dir`.
- Commit messages describe what changed and whether outputs changed.
- Large raw data never goes into Git (`data/raw/`, `data/cache/` are ignored).
- Do not use em dashes in documentation (owner preference).
