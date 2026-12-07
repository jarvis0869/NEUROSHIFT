# Amendment 3 implementation and mathematical correspondence

The [frozen mathematical walkthrough](V3_GATE3C_A3_MATHEMATICS.md) derives the objective. This additive guide maps each equation and information restriction to executable code. The protocol at `6ace784` is unchanged. Implementation and one primary execution were explicitly approved; this document is written before DEV access and contains no claimed A3 result.

## One prior and unique data increments

`src/neuroshift/v3/evidence.py` defines `Evidence`. It converts a paid trial's unscaled XX/XY/count into G = XX/(count sigma0²) and h = XY/(count sigma0²), exactly once. No prior term is in that record. Zero-valid feedback is paid but contributes zero matrices. Metadata and matrices are immutable, and the digest binds the acquisition metadata and canonical data terms.

The identity consists of the allowed dataset/file SHA, date, structural trial ID and bin interval. Schema hashes are compatibility checks, not a new acquisition identity that could double-count a previously paid label. Identical duplicates are idempotent; conflicting duplicates fail. Original, failed and restarted copies do not create extra statistical evidence.

`EvidenceLearner` starts each solve with A = 10I and b = 10C_s, adds the unique historical G/h terms and then the current paid prefix. It uses the unchanged `residual.solve_spd`. No complete posterior, source likelihood, learned history weight, decay or alternate feature representation is added. The current residual is always Y−xW0, never the output of another adapted map. This implements the exact registered loss over the available paid-trial union.

The equilibrated Cholesky solver transforms the entire canonical system, retaining the penalty in its original coordinates. It preserves the condition, residual and zero-jitter stops. The effective neural readout is folded with the unchanged `budgeted.fold`; the intercept and source-feature offset are retained. The dense mathematical state is not a calibrated uncertainty model or intention verifier.

## Chronological and self-funded views

`EvidenceBank.begin` enforces the next registered session ordinal. Its immutable view filters metadata by both earlier origin and the requested cap before accessing any evidence matrix. A shared physical record registry is only an experiment-storage optimization: each logical k-query trajectory can access earlier prefix-k records only. No P10 view contains earlier queries 11–20.

Pooled selects every eligible identity. Recent selects the latest earlier paid date, including paid records that supplied no valid label. Random draws once from sorted eligible IDs with the exact registered seed sequence and recent-matched record count. No current neural summary, label, outcome, donor utility or similarity score is available to selection. Reset uses no historical terms. The source-only/zero-cap identities are mathematically equal; Z00 uses only P10's initial historical coefficient and has its historical cost disclosed.

`EvidenceBank.finish` publishes only current-date data increments after the date has been fully processed and the reset reproduction check has passed. The prior and all earlier donors are excluded from this publication. The within-session learner clock resets at each new date; the bank independently controls across-date availability. No prior block mean or filter state is carried across dates.

## Private evaluator and reset reproduction

`benchmarks/neurobench/v3/gate3c_a3_eval.py` owns the task-label container. Learners receive paid data-only records, not the evaluator or label broker. The broker reveals the registered last-of-five completed trials. All predictions for that trial are made first, and parameter changes affect strictly later bins. A cap-stopped learner never receives higher-index current records, even while the evaluator computes the twenty-query reference.

All six reset points share the original `RidgePath` and its frozen prefix snapshots. Each memory cap has its own historical state; those trajectories cannot be obtained by stopping one common history-initialized posterior. They share paid data records and zero aliases, not posterior states.

`gate3c_a3.py` saves actual date predictions, coefficients, trial summaries and diagnostics before validating reproduction. It compares every reset snapshot, all six full-future reset prediction arrays, scores, fixed target moments, query Grams/cross-products/counts and paid payload metadata with accepted A2. A mismatch stops before the next raw load. F20 and U00 reference rows use the exact immutable accepted metrics, while the recomputed values are separately compared; archived reference rows never fit or seed memory.

After live equality verification, accepted A2 data-only query records are reused as canonical historical storage references. This is explicitly permitted by the protocol. They refer only to the queries actually paid on this date; a lower-cap view still receives only its own prefix. No whole-session labels, privileged first-block labels or future scoring targets enter the donor registry. Numerical equality is checked at the registered absolute tolerance; this is not a new source fit or a free teacher.

On a technical interruption, the driver preserves completed prior dates and available current-date partial coefficients/metrics. Unscored trial slots are not presented as measured results. There is no automatic retry or silent model-failure exclusion.

## Causal latency, storage and independent reconstruction

The P10 latency probe runs the accepted `StreamingFull` filter/previous-block centering and its current folded map on the actual ordered neural bins. It updates the map after paid feedback without resetting causal preprocessing. It samples the first up to 10,000 valid scoring bins after 1,000 valid scoring-bin warmup on each scored date, pooling bin durations as specified. Calibration/gap bins are processed to preserve state but are not scored/timed samples. Other research-arm computations, history lookup, I/O and feedback solves are outside the inference timer and reported separately. Each checked streaming prediction must agree with its batch counterpart within 1e-8. Raw threshold-RMS acquisition timing remains unresolved, as in the accepted foundation.

The metadata-only preflight counts exactly the arrays written: sixteen distinct new float64 future maps, canonical coefficient snapshots, per-trial metric arrays, reset reproduction states and latency samples, plus the registered metadata/header margin. It adds retained proposal evidence and requires free disk. Query/score-interval data and target arrays are SHA-referenced from accepted A2, not duplicated. No full neural projection cache is written. RAM is measured separately from the logical file ceiling.

`gate3c_a3_audit.py` is a separate reader. It derives eligible historical identities from earlier acquisitions, reconstructs the fixed recent/random selections, rebuilds A/b directly from accepted data-only Grams/cross-products and solves with `numpy.linalg.solve`. It does not call the deployed history bank or learning updates. It verifies source-prior multiplicity, cap/chronology, every learned coefficient, exact paid-direction/validity digests and prefix costs. Saved full future predictions reconstruct future R² and trial-averaged angles. Shared score-interval moments reconstruct whole-session R². Whole-session angular summaries are explicitly descriptive, not a claim of a second independent raw replay.

`gate3c_a3_report.py` applies the unchanged conjunctive primary criteria and both original bootstrap methods. Date bootstrap samples summarize the completed chronological trajectory; they never reorder training or create future donors. The fixed adverse dates remain in the panels. All diagnostic policies are reported, but only P10 determines pass/fail and no favorable alternative is selected.

Cost accounting separates source supervision once, current reveals, historical acquired versus used labels, computational re-deliveries and unique underlying acquisition. Recent/random pay for the entire bank they could access, not just their retrieved subset. Reset also incurs its earlier sessions' own feedback costs, even though it discards the records. Z00's historical funding is explicit. The source cost is not counted again at each date or advertised as part of a 50% total-label saving.

## Verification boundary

Synthetic tests cover direct-union normal equations, one prior, immutable/idempotent identities, cap-11-to-20 perturbation isolation for past and current P10, chronology and role guards, all-six reset reproduction, empty/short/zero-valid data, changing-map causal streaming, deterministic retrieval, storage/CPU ceilings, interruption preservation and every primary verdict clause. The complete synthetic driver and independent report paths run before DEV access. Synthetic results validate engineering, never real decoding performance.

Execution requires a committed clean tree and an additive hash-bound authorization. Exactly one primary attempt and one artifact analysis are permitted. A missing input, reproduction failure, numerical violation, budget stop or interruption returns for owner review. A completed negative P10 remains negative even if another budget or retrieval control looks favorable. A completed pass still requires approval before further research. The accepted F20 foundation, all historical results and tags remain unchanged.
