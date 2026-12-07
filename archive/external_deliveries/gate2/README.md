# Gate 2 delivery

Gate 2 is complete on `experimental/v2`, commit `df887390d98c9199f380d908b781417267039da8`. Gate 3 has not begun.

## Findings and deliverables

- `GATE2_REPORT.md`: complete results, uncertainty, negative findings, confounding, channel cost, temporal limits, feedback-grid sensitivity and review recommendation.
- `GATE2_PROTOCOL.md`: the assessment-informed amendment, finite grids, permitted fits, information budgets and stopping rules, committed before assessment.
- `ALGORITHM.md`: immutable U, nested residual readout, bounded gain, common behavior-conditioned verifier and explicit semantic-learning formulation.
- `headroom_and_policies.csv`: all 346 source/reference/policy comparisons, including every ablation and channel allocation.
- `feedback_grid.csv`: all 2430 separately reported simulated-feedback policies.
- `feedback_summary.csv`, `feedback_minimum.json`: complete noise/delay/budget sensitivity and the absence of a jointly successful tested information rate.
- `f1.csv`, `f1_summary.json`, `f3_summary.json`: utility ranking, negative controls and movement-conditioned error detection.
- `uncertainty.json`, `diagnostics.json`: descriptive paired block intervals, per-axis/stratified losses and operational risks.
- `tradeoffs.png`, `headroom_intervals.png`, `cumulative_error.png`: generated scientific figures.
- `evidence.json`, `artifact_validation.json`, `tests.xml`, `ci.json` and `delivery.json`: machine-checkable preservation, verification, resources and final CI evidence.

The source-selected bounded correction improves familiar-session decoding beyond U. The 60-second supervised residual reference also establishes attainable improvement. Reliable neural verification and all registered autonomous-correction safety requirements remain unmet. Simulated preference/anchor feedback sometimes improves accuracy, with safety or coverage failures. These findings do not establish subjective intention, real human feedback or independent generalisation.

## Reproducibility

[All committed Gate 2 artifacts](https://github.com/jarvis0869/NEUROSHIFT/tree/df887390d98c9199f380d908b781417267039da8/results/v2/gate2) include both design attempts, all tried settings, source/OOF/calibration models, the numerical freeze, data hashes, prediction banks, labels, all decisions and rollbacks, semantic event payloads/arrival times/statistical updates, package freezes and resource ledgers. The first design's invalid intercept-only Gaussian control and its warnings remain preserved. Raw NWB files are not duplicated or committed.

With declared development dependencies installed in a checkout containing full history and tags:

```sh
python -m benchmarks.neurobench.v2.gate2_validate results/v2/gate2/20261205T021025Z_assessment
pytest -q -W error::RuntimeWarning
ruff check .
ruff format --check .
mypy src benchmarks
pip check
```

Artifact validation requires no raw recordings or dataset downloads. Local verification also ran the unchanged raw-data binning checks using only permitted held-in files; CI skips those checks when raw files are absent.

The scientific assessment revision is `4f1a95e2359f267e4095e9c0704a25070b462367`. The approved model code, configuration, protocol and frozen parameters are unchanged since that assessment. Later engineering adds a guard preventing a second assessment and an artifact-only CI regression. No scientific experiment or H1 fit followed assessment. New research requires owner review and the next approved protocol.

## Interpretation of resources and uncertainty

The recorded ledger includes both design attempts, both full preflights, the single assessment, analysis and final automated verification. Earlier incremental engineering/startup CPU was not individually metered and is disclosed. All earlier V1/Gate 1 result files and milestone tags are preserved. Bootstrap intervals are descriptive within these familiar sessions; partitions and seeds are sensitivity analyses, not independent participants.
