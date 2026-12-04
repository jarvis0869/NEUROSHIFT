# NeuroShift

Research code for one question: can an intracortical motor decoder adapt to cross-session drift without labels, and can a label-free gate stop the updates that make it worse? Evaluated on FALCON H1 (human, open loop) with chronological replay.

**Status (2026-12-04): Milestone 0 complete, Milestone 1a complete. No real-data result yet.** Start with [docs/RESEARCH_BRIEF.md](docs/RESEARCH_BRIEF.md).

| Document | Content |
|---|---|
| [RESEARCH_BRIEF](docs/RESEARCH_BRIEF.md) | Problem, prior work, contribution, hypotheses H1–H4, smallest experiment |
| [RELATED_WORK](docs/RELATED_WORK.md) | Verified sources and novelty matrix |
| [DATASETS](docs/DATASETS.md) | FALCON H1 facts, verified vs to-verify |
| [EXPERIMENT_PROTOCOL](docs/EXPERIMENT_PROTOCOL.md) | Splits, causality contract, definitions, statistics |
| [IMPLEMENTATION_PLAN](docs/IMPLEMENTATION_PLAN.md) | Milestones and exit criteria |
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
