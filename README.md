# NeuroShift

Research code for one question: can an intracortical motor decoder adapt to cross-session drift without labels, and can a label-free gate stop the updates that make it worse? Evaluated on FALCON H1 (human, open loop) with chronological replay.

**Status (2026-12-04): development phase complete; final held-out evaluation not yet run.** Start with [docs/PHASE2_ROOT_CAUSE.md](docs/PHASE2_ROOT_CAUSE.md).

Development findings so far (FALCON H1 held-in sessions only; [full report](results/phase2/PHASE2_REPORT.md)):

- A causal ridge decoder with neural history that covers the 120–300 ms neural lead raises cross-session R² from 0.116 to 0.171.
- Ungated running normalisation adds +0.046 R² (4/4 development sessions).
- No gate tested (reliability triggers, multivariate shift triggers, CUSUM, bounded rates, output consistency) improved on ungated adaptation beyond a 0.002 tie margin. Adaptation utility was not predictable from causal features (H5 failed).

| Document | Content |
|---|---|
| [RESEARCH_BRIEF](docs/RESEARCH_BRIEF.md) | Problem, prior work, contribution, hypotheses H1–H4, smallest experiment |
| [RELATED_WORK](docs/RELATED_WORK.md) | Verified sources and novelty matrix |
| [DATASETS](docs/DATASETS.md) | FALCON H1 facts, verified vs to-verify |
| [EXPERIMENT_PROTOCOL](docs/EXPERIMENT_PROTOCOL.md) | Splits, causality contract, definitions, statistics |
| [IMPLEMENTATION_PLAN](docs/IMPLEMENTATION_PLAN.md) | Milestones and exit criteria |
| [PHASE2_PLAN](docs/PHASE2_PLAN.md) | Phase 2 pre-registration |
| [PHASE2_ROOT_CAUSE](docs/PHASE2_ROOT_CAUSE.md) | Root cause, redesign, model selection, proposed frozen config |
| [LIMITATIONS](docs/LIMITATIONS.md) | What this cannot show |

## Commands

```
pip install -e ".[dev]"
pytest -q                                   # unit + integration tests (synthetic data)
python -m benchmarks.neurobench.runner --config configs/smoke_synthetic.yaml
python -m benchmarks.neurobench.report results/<run_dir>
scripts/acquire_falcon_h1.sh                # needs access to dandiarchive.org
python -m benchmarks.neurobench.runner --config configs/h1_dev.yaml
```

## AI assistance

Parts of this repository were written with an AI assistant (Claude, by Anthropic). Results tables are generated from stored runs only.

## Licence

MIT. FALCON loading logic follows github.com/snel-repo/falcon-challenge (MIT).
