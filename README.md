# NeuroShift

**Can a neural decoder learn from mistakes, reuse useful corrections and improve future decisions with minimal feedback?**

NeuroShift is an ongoing research codebase and benchmark, NeuroBench. Its objective is:

**Predict → Recognize uncertainty → Select a correction → Obtain minimal feedback → Learn → Improve future decisions.**

The long-term goal includes detecting, identifying, correcting, adapting, learning and verifying errors. The complete autonomous loop has **not** been demonstrated. There is no clinical, hardware or new closed-loop intervention result.

## Latest execution: Amendment2 interrupted, primary unevaluable

The one approved full-neural budgeted-calibration attempt completed its first DEV date, then stopped on an archival-metadata TypeError. All predictions and failures are preserved; the registered44-date future/52-date whole-session study is incomplete. [Interruption report](docs/V3_GATE3C_A2_INTERRUPTION_REPORT.md). A metadata-only repair and driver-level synthetic regression are prepared, with no new source fitting or protocol change. An unchanged-method restart requires explicit owner approval. No protected data or remaining A2 DEV date was accessed.

## Latest development: Gate 3C Amendment 1 primary

The fixed rank-two neural-residual candidate **failed** its absolute-performance gate: mean future R² -0.043427 and mean trial angular error 79.0°, versus required R² ≥0.20 and angle ≤60°. Its increment over matched affine/output-only controls was small and uncertain.

The matched ten-query full-neural ridge control reached R² 0.164430, demonstrating a stronger development candidate but still missing the absolute floor. The privileged first-block ridge reference reached 0.233942 with substantially more labels. These access conditions cannot be conflated. No secondary memory, acquisition or verification experiment ran. [Full primary report](docs/V3_GATE3C_A1_REPORT.md) · [registered verdict and intervals](results/v3/gate3c_a1/20261207T154133Z_analysis/gate.json).

Owner review is required before further research. All results below remain the accepted earlier Gate 3C record.

## Current evidence: V3 Gate 3C

Gate 3C is an accepted, completed development experiment with mixed outcomes. It replays real PRI-T T5 recordings offline and simulates revealing targets from completed trials. Task direction is a surrogate for intention, not a measurement of what the participant meant.

| Question | DEV evidence | Verdict |
|---|---|---|
| Does target-feedback correction improve task decoding? | At 10 queries, +0.141376 R² over previous-block mean recalibration, 95% descriptive interval [0.099030, 0.188047], 52 dates | Met on DEV |
| Does design-information selection use feedback more effectively? | Future learning-curve area beats fixed and random schedules; also positive at matched target-coordinate payload | Met on DEV; movement-matched acquisition control has not been tested |
| Does variance identify errors beyond movement? | Mean AUROC 0.473 versus movement-only 0.532 | Failed |
| Does selective memory demonstrate contextual specificity? | Failed required random and pooled-memory comparisons | Failed |
| Does verification prevent harm without excessive abstention? | Minimum correction coverage 0.016988, below the registered 0.8 floor | Failed |
| Are nominal 90% intervals calibrated? | Joint coverage ranged from 0.704893 to 0.998825; required 0.85–0.95 for every eligible date | Failed DEV indication |

**Absolute decoding remains the bottleneck.** The primary corrected decoder's mean R² was **−0.100544** and trial-averaged task angular error was about **84.6°**. Relative gains over a weak reference do not establish a useful autonomous decoder.

The replay accessed 55 DEV dates after six source dates; 53 had scoring trials, 52 supplied the ten-query comparison, and 44 supported the full common-future learning curves. All are familiar development data from one participant and one shared source reference. Confidence intervals are descriptive. Independent validation, evaluation and all eleven online holdouts remain closed.

[Full Gate 3C report](docs/V3_GATE3C_REPORT.md) · [mathematical analysis](docs/V3_GATE3C_MATHEMATICS.md) · [complete comparison cells](results/v3/gate3c_analysis/20261207T021853Z_control_audit/comparison_cells.csv) · [registered verdicts](results/v3/gate3c_analysis/20261207T020547Z_artifact_analysis/summary.json)

![Feedback learning curves on real DEV recordings with simulated target feedback](results/v3/gate3c_analysis/20261207T020004Z_complete_audit/feedback_curves.png)

The figure shows **R² gain**, not absolute R², on the same later segment after 100 completed trials. It does not demonstrate advance recognition of human intention errors.

## Implemented research architecture

```mermaid
flowchart LR
    N[192 threshold-crossing channels<br/>20 ms bins] --> F[Causal half-Gaussian filter<br/>previous completed-block mean]
    F --> W[Frozen neural readout]
    W --> A[Six-parameter affine correction]
    A --> O[Task-direction prediction]
    W --> Q[Design-information query selector]
    Q --> B[Budgeted completed-trial target broker]
    B --> R[Regularized RLS learning]
    M[Chronologically available<br/>historical evidence controls] --> R
    R --> V[Prospective shadow verification<br/>and reversible rollback]
    V --> A
```

The runtime uses closed-form mathematics, with no LLM or external reasoning agent. Causal access, unrevealed-label isolation, streaming equivalence and actual parameter loading are tested. Raw threshold-RMS estimation timing is unresolved, so downstream tests do not establish fully causal acquisition preprocessing.

This is an experimental architecture, not a production safety system. Pooled reusable evidence is the leading memory candidate; selective retrieval has not earned a default role. The fixed source-frozen rank-two extension was implemented and tested in Amendment 1 and failed its absolute gate. [Amendment 2](docs/V3_GATE3C_AMENDMENT2_PROTOCOL.md) proposes one full-neural regularized readout with budgeted calibration; it remains unapproved and unexecuted.

## Research history and limits

| Milestone | Main finding | Evidence |
|---|---|---|
| V1, FALCON H1 | Unlabeled normalization improved reserved-session R² by +0.059, 7/7 dates; error awareness and natural self-verification were not established | [Final report](results/final/FINAL_REPORT.md), [independent audit](docs/INDEPENDENT_AUDIT.md) |
| V2 Gate 1 | Studied headroom and identifiability; neural consistency alone did not establish semantic correction verification | [Report](docs/V2_GATE1_REPORT.md), [derivation](docs/V2_GATE1_IDENTIFIABILITY.md) |
| V2 Gate 2 | Familiar-data correction gains, but no simulated-feedback policy met the joint accuracy, harm and coverage requirements | [Report](docs/V2_GATE2_REPORT.md) |
| V2 Gate 2B | Future correction prediction lost to movement controls; later internal experiments were not run | [Report](docs/V2_GATE2B_REPORT.md) |
| V2 Gate 2C and Amendment 2 | Early harm reduction was mostly abstention; revised memory showed generic reuse without selective-memory superiority | [DEV report](docs/V2_GATE2C_DEV_REPORT.md), [Amendment 2 report](docs/V2_GATE2C_A2_REPORT.md) |
| V3 Gates 3A/3B | Restored existing PRI-T DEV data; published-baseline scalar agreement verified with documented limitations | [Data audit](docs/V3_GATE3A_AUDIT.md), [baseline report](docs/V3_GATE3B_BASELINE.md), [independent migration verification](docs/V3_MIGRATION_VERIFICATION.md) |
| V3 Gate 3C | Feedback correction and acquisition gains on DEV; weak absolute decoding and failed detection, memory specificity, verification and calibration | [Report](docs/V3_GATE3C_REPORT.md) |

V1's reserved S6–S12 sessions had documented prior exposure and are not an untouched future test set. V1 and V3 have different targets and metrics; their R² values are not directly comparable. Published PRI-T displacement scores also differ from Gate 3C's unit-direction scores. The supervised and PRI-T-style baselines have important outliers and access/geometry caveats. No novelty, autonomous-error-awareness or clinical claim follows from these studies.

## Find the complete record

- [Research index](docs/RESEARCH_INDEX.md): reports, derivations, protocols, figures and accepted run directories.
- [Artifact manifest](docs/ARTIFACT_MANIFEST.md) and [research log](docs/RESEARCH_LOG.md): provenance, failures and superseded attempts.
- [Capability matrix](docs/CAPABILITY_MATRIX.md): historical and current capability qualifications.
- [Publication audit](docs/PUBLICATION_AUDIT.md): branch coverage, recovered external evidence, exclusions and merge readiness.
- [Reproducibility guide](docs/REPRODUCIBILITY.md): artifact-only reconstruction and data-access limits.
- [Recovered historical deliveries and source snapshots](archive/README.md): clearly separated from active code and accepted protocols.

## Engineering checks

Python 3.10 or newer is required; GitHub Actions uses Python 3.12. Recorded run environments are the authority for historical versions. No raw dataset is required for the ordinary artifact and synthetic test suite.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pip check
ruff check .
ruff format --check .
mypy src benchmarks
pytest -q -W error::RuntimeWarning
```

Existing skips cover unavailable raw H1 checks and an optional slow synthetic test. They are disclosed rather than treated as scientific validation. CI additionally runs an engineering-only synthetic smoke benchmark. Raw recordings, credentials, caches and dependency environments are excluded from Git. Reuse existing data; do not download datasets, rerun protected studies or submit to FALCON without the applicable approval.

## Publication and next review gate

`experimental/v2` contains the full accepted research. At the publication audit's starting checkpoint, GitHub's default `main` was 48 commits behind it and contained no V3 result files. The proposed history-preserving integration is prepared for review; `main` and the default-branch setting are not changed before merge approval.

The next proposed priority is stronger absolute decoding using the [Amendment 2 frozen protocol](docs/V3_GATE3C_AMENDMENT2_PROTOCOL.md), its [existing-artifact analysis](docs/V3_GATE3C_A2_ANALYSIS.md) and [mathematical walkthrough](docs/V3_GATE3C_A2_MATHEMATICS.md). It tests one unchanged full-neural setting at a fixed calibration-budget curve, with twenty queries as the only primary. Memory, verification and error detection are deferred until an adequate foundation is established. No Amendment 2 experiment has run. The [focused amendment proposal](docs/V3_GATE3C_AMENDMENT1_PROTOCOL.md) remains preserved. Its separately approved primary attempt is complete and failed, as documented in the [primary report](docs/V3_GATE3C_A1_REPORT.md) and [execution contract](docs/V3_GATE3C_A1_EXECUTION.md). Owner review is required before any further research. No secondary experiment, independent validation, evaluation or hardware work is authorized by this README.

The previous README remains available [as a historical snapshot](docs/history/README_before_publication.md) and in Git history. The repository's existing MIT licence and historical attribution are retained; no new runtime dependency is added by this publication milestone.
