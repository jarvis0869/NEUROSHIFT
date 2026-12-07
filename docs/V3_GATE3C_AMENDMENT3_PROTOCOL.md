# Gate 3C Amendment 3: Historical Evidence Reuse and Feedback Reduction

Status: **frozen proposal for owner review; no execution approved.** Prepared 2026-12-07. The owner accepted Amendment 2 at `03daeebdd9f457459bd4242d8524f39457dda219` as a successful registered primary DEV experiment. **Reset F20 is the accepted decoding foundation and reference.** Its entire learning curve, scientifically unevaluable first attempt, adverse dates, source supervision, historical negative findings and tags remain immutable. Acceptance does not establish independent generalization or the complete autonomous loop.

The objective remains **Predict → Recognize uncertainty → Select a correction → Obtain minimal feedback → Learn → Improve future decisions.** This amendment addresses only historical supervised learning and reduced feedback, using the accepted decoder. No detector, verification rule, uncertainty calibrator, selective similarity retrieval, query optimizer, new representation, temporal architecture or regularization search is introduced. All targets remain simulated task-target feedback in familiar one-participant offline DEV replay, not direct intention or new human confirmations.

Read the [mathematical walkthrough](V3_GATE3C_A3_MATHEMATICS.md), [existing adverse-date analysis](V3_GATE3C_A3_ADVERSE_DATES.md), [machine configuration](../configs/v3/gate3c_amendment3.json), [complete comparison grid](V3_GATE3C_AMENDMENT3_GRID.csv) and proposal hash record together. No recording was opened and no new scientific model or memory policy was fitted in preparing this proposal. Proposed numerical criteria below require approval with the complete frozen protocol, not piecemeal tuning after execution.

## Sole primary hypothesis and diagnostic boundary

**P10:** A chronological, self-funded, unweighted pooled sufficient-statistics learner, paying at most ten scheduled trial reveals per date, preserves the accepted reset F20's absolute decoding performance within the registered noninferiority margins, improves over matched reset R10, reduces realized feedback cost, and passes every harmful-transfer guard.

P10 is the sole candidate that can pass this amendment. Its history contains only earlier dates' first ten paid trials, or fewer when structurally unavailable. It does not inherit twenty-query teachers, privileged first-block labels, all evaluation targets, old fitted memory maps or labels from future dates. Current and historical costs belong to the same ten-query deployment trajectory.

The fixed curves at 0/1/2/5/10/20 queries and most-recent/random controls diagnose history mass, recency and negative transfer. Each ordinary curve is a separate self-funded k-query trajectory: both past and current caps equal k. These curves do not isolate a pure current-session sample-size effect. Zero-cap trajectories acquire no DEV labels and therefore equal source-only. A single additional Z00 diagnostic tests zero **current** feedback with the already funded P10 history; it is a conditional probe, not a zero-cost continual policy. Neither another budget, another memory control nor Z00 can rescue a failed P10. No adaptive choice among these arms is allowed.

## Unchanged decoder and mathematical objective

Use exactly the accepted 192-channel causal preprocessing, previous-completed-block centering, frozen W0, source mean mu, diagonal scale D, source residual prior C_s, variance sigma0² = 0.21623432713247906, penalty lambda = 10, penalized intercept, forgetting = 1 and unnormalized R² predictions. Define

    v = x W0; xi = [(x−mu)D^-1, 1]; yhat = v + xi C.

For a paid trial q with n_q valid labels, E_q = Y_q−V_q and

    G_q = Xi_qᵀ Xi_q / (n_q sigma0²),
    h_q = Xi_qᵀ E_q / (n_q sigma0²).

A zero-valid query costs a reveal but contributes zero G/h. Let H be the chosen, deduplicated, strictly earlier paid-history set, and Q the current paid prefix. The accepted loss is extended only by additional legitimately acquired trial terms:

    J(C) = 10 ||C−C_s||²_F
           + sum_(q in H union Q) ||Xi_q C−E_q||²_F / (n_q sigma0²).
    A = 10 I + sum G_q; b = 10 C_s + sum h_q; A C = b.

All records have unit trial-mean weight. Do not divide by the number of trials or sessions, discount old records, rescale the history, search a memory weight, alter lambda/noise or exempt the intercept. More history changes the amount of evidence relative to the one source penalty. This may be harmful under shift and is precisely what the study must test.

Keep **data-only** G/h and acquisition identities in memory. Never add a donor's entire posterior precision/information or coefficients as a second prior: that repeats source regularization and possibly older donor evidence. Never form residual targets relative to an adapted map; subtract only the same frozen V0. The three source dates appear only through the accepted source model/prior and their historical cost ledger, not as additional memory likelihood terms. No source fit is repeated. Preserve source hashes and source/DEV identity disjointness.

Use the inherited equilibrated Cholesky solver and canonical checks. Warn for condition >1e8; stop for condition >1e12, nonpositive precision, nonfinite coefficients/predictions or relative solve residual >1e−8. Zero jitter; no pseudoinverse, extra ridge, clipping, output normalization, numerical rescue or data-dependent retry. Fold C into the accepted readout; history lookup never occurs per bin.

## Chronology and data firewall

Future execution, only after explicit approval, is restricted to the original ordered 55 DEV assessment dates and copied input hashes. The identical 44-date common-future panel and 52-date whole-session panel remain fixed. The two empty dates, 2018-04-23 and 2018-06-25, and the short scored date remain visible with their original structural status. No source, source-calibration, PRI-T VAL/EVAL, eleven online holdouts, FALCON recording/private feedback or mixed authors' result container may be opened, statted or hashed. Reuse already committed source and reference artifacts. No download, hardware or external submission. The previously documented raw threshold-RMS acquisition timing remains unresolved; downstream causal tests do not establish causal acquisition preprocessing.

Initialize all DEV history banks empty. For every date d, in this exact order:

1. Before the first current neural bin, freeze an immutable view of records with session ordinal strictly less than d. Selection sees record IDs, paid timestamps and the preregistered budget only. No current/future outcomes, labels, full-session neural summary or eventual score is available.
2. Reset causal preprocessing state to the accepted session start. Carry no previous-session neural mean, filter state, bias shortcut or normalization estimate. Reset the within-session feedback clock; historical date availability is checked separately. Source coordinates remain fixed. Load the history-derived C before the first post-calibration scoring bin; never use the current block's eventual mean.
3. Predict before revealing any target. Pay for the last completed structural trial in groups of five: indices 5, 10, ..., 100. Each arm receives only its own prefix, after the paid trial's final prediction. Update affects strictly later bins. No validity preview or target-dependent acquisition.
4. Hold the chosen historical view fixed throughout this date. Only the current prefix grows. At the arm's cap, freeze updates. The evaluator's complete labels and archival references stay outside learner objects.
5. Only after the entire date finishes, atomically append each trajectory's **current data-only** paid records, up to its own cap, for use on later dates. The prior history is never appended again. A date with no feedback adds no records. A zero-valid paid record remains in the cost/identity ledger. All completed paid dates can donate, whether or not they belong to the future scoring panel.

Every record binds dataset/file SHA, date, session ordinal, structural trial ID, bin interval, within-session availability, next-session availability, feature/target schema hashes, valid count, G/h hash and actual payload. Acquisition identity uses the allowed dataset/file SHA, date, structural trial ID and bin interval. Feature/target/source hashes are compatibility assertions, not a way to count the same label again. Identity is independent of run ID: duplicate copies in A1, failed A2 and restarted A2 are one supervision record. Same identity/same digest is idempotent; a conflicting digest is a hard error. Reject a forbidden role or unavailable date **before filesystem access**. Nothing from queries 11–20 enters a ten-query history, even when the experiment's evaluator also computes F20.

## Fixed matched comparisons

There are 24 policy rows: R/P/M/J crossed with k = 0,1,2,5,10,20, one Z00 probe and three source/reference aliases, listed individually in the CSV. Four zero-cap rows alias the same source-only map and must agree; store one copy. No extra architecture is fitted.

| Family | History before date d | Current budget | Interpretation |
|---|---|---|---|
| Rk, reset | None | k | Accepted full-neural model reset to C_s; R20 must reproduce F20 |
| Pk, pooled | Every unique paid prefix-k record from strictly earlier DEV dates | k | Unweighted sufficient-statistics accumulation; P10 sole primary |
| Mk, most recent | All prefix-k records from the latest earlier date with at least one paid record | k | Recency comparator, no carried posterior or hidden old evidence |
| Jk, random retrieval | Uniform without replacement from the same available prefix-k bank, with record count equal to Mk | k | Matches recent-memory record count, not pooled history mass |
| Z00 | P10 history at the start of the date; same initial C | 0 | Conditional no-current-feedback diagnostic; historical ten-query cost disclosed |
| S00 | R00 alias | 0 | Exact full-neural source-only prior, no DEV supervision |
| F20_reference | Immutable accepted A2 F20 | Existing artifact | Primary noninferiority reference; no memory added |
| U00_reference | Immutable accepted A2 U00 | Existing artifact | Contextual previous-block centering reference; no new fitting |

At cap k, R/P/M/J have the same source supervision, chronological prefix-k acquisition opportunity, current query IDs, paid payloads, causal preprocessing and evaluation bins. For longitudinal policy-cost comparison, reset also pays its earlier sessions' own k-query history even though it discards that information. P/M/J acquire the same full prefix-k bank; M/J are charged for all of it, not just retrieved entries. Report both acquired information and used information. Pooled uses more records than recent/random by design; its gain would not establish context-selective memory superiority.

For Jk, draw once at session start from IDs sorted by (origin session ordinal, one-based query ordinal, trial ID), using `SeedSequence([0, session_ordinal, k])`. Match the number of paid records in Mk, including any zero-valid records. If no donor exists, use empty history. Freeze that draw throughout the date. No current label, donor score, neural similarity or re-draw influences retrieval. One fixed draw is a limited stochastic control, not an estimate over retrieval randomness.

## Scoring, noninferiority and acceptance

Keep exact A2 targets, masks, per-axis uniform R² and trial-then-date angular averaging. Predict on all valid bins with no abstention, clipping or rewritten output. Primary future scoring is structural trials 101 onward on all 44 registered dates; whole-session prequential scoring uses the same 52 dates. Each curve uses identical current scoring bins, including cold-start and adverse dates. No donor-only warmup exclusion or late-date success panel. All six reset-budget points and source-only target moments, coefficients and metrics must reproduce accepted A2 within absolute 1e−8, relative zero, before advancing to the next date. New memory-policy outputs have no expected success values.

Use exactly 10,000 paired date bootstrap samples, seed 0, 95% percentile intervals, both IID and circular chronological block length five. Share sampled indices across all contrasts and harm fractions. Bootstrap **completed paired date summaries**; do not reorder training, rebuild history from resampled dates or allow circular chronological wrap to enter actual memory. With one dependent familiar DEV trajectory, these are descriptive conditional uncertainty estimates, not independent confirmatory confidence. The random draw is not resampled. Budget curves have pointwise intervals and cannot select a new primary.

P10 passes only if **every** row below passes. Proposed margins are fixed for review before any memory performance is observed.

| Primary requirement | Frozen criterion |
|---|---|
| Absolute future decoding | Mean R² ≥0.20, median ≥0.20, ≥80% positive dates; lower mean R² bound ≥0.10 under both methods |
| Absolute direction | Mean trial angle ≤60°; upper angle bound ≤75° under both methods |
| Absolute whole-session decoding | Lower prequential mean R² bound strictly >0 under both methods |
| Future R² noninferiority to F20 | Lower paired bound of P10−F20 strictly >−0.02 under both methods |
| Angular noninferiority to F20 | Upper paired bound of angle(P10)−angle(F20) strictly <+3° under both methods |
| Whole-session noninferiority | Lower paired prequential R² bound of P10−F20 strictly >−0.02 under both methods |
| Added value over reset R10 | Mean future gain ≥0.02 and paired lower bound strictly >0 under both methods |
| Current feedback reduction | Exactly ten vs twenty scheduled reveals on the common 44-date panel; realized query and target-scalar ratios ≤0.60 on both common panel and all 55-date acquisition trajectories |
| Complete cost reduction | Including shared fixed source supervision once, total acquired target-coordinate scalars strictly below the longitudinal reset F20 trajectory; no extra teacher labels or seed library |
| Harmful-transfer date rate | P10−R10 <−0.02 on no more than 10% of the 44 dates; bootstrap upper harm-fraction bound ≤0.20 under both methods |
| Worst transfer loss | No future date with P10−R10 <−0.10 R² |
| Coverage and panel integrity | All valid bins predicted; exact 44/52 panels preserved, at least 30 pairs; no numerical failure excluded as missing data |
| Computational eligibility | Inherited source-only causal inference p95 <1 ms/bin retained by hash; P10 measured DEV preprocessing-plus-folded inference p95 <1 ms/bin, no per-bin memory lookup; use the first up to 10,000 scoring bins per scored date after 1,000 scoring-bin warmup and pool per-bin timings |

The two-R²-point and three-degree noninferiority margins express the maximum proposed aggregate loss tolerated for a substantial feedback reduction. They are not estimated from unseen memory results. The harmful-transfer limits separately constrain meaningful date-level losses against the same-budget reset. Aggregate noninferiority does not guarantee benefit for every date or participant. Report every date and trial loss regardless of the verdict. Original future verifier coverage, harm and calibration requirements remain locked in A1/A2; these transfer guards do not pass or replace them.

## Feedback, historical costs and exposure

Keep separate ledgers for: (a) each policy's source/reference supervision once; (b) newly simulated current reveals; (c) its chronological acquired history; (d) historical records actually used; (e) repeated computational deliveries; and (f) the experiment-wide deduplicated acquisition union. Report queries, target-coordinate scalars, change indices, compressed target payload, valid derived direction vectors, materialized label bytes, observed cursor bytes, duration and availability. Derived vectors are not independent human feedback bits. Cached data does not make labels free.

No separate full-label teacher or twenty-query seed bank is acquired. P10's history is funded by its own prior ten-query dates, including dates outside the future panel. M10/J10 are charged the same acquisition trajectory. Z00 pays for that prior P10 history and cannot be advertised as an indefinitely self-funded zero-query policy. Across the self-funded curves, both historical and current caps vary; this is a longitudinal budget comparison, not an isolated effect of current label quantity.

Carry the inherited source union of 3,294 coordinate scalars and 165,736 derived vectors, with role-specific overlap and original pretraining intervals preserved. Source labels are neither re-fitted nor reacquired. All DEV records are already exposed in A1/A2 and earlier V3; A3 is not fresh acquisition or independent testing. Distinguish simulated policy costs from executed computational rereads. Deduplicate A1, failed A2 and successful A2 copies by underlying acquisition identity, never by artifact filename alone. Retain the failed attempt's repeated deliveries in the historical execution ledger; do not let them add statistical weight. Privileged H12/H13 scalar/index costs remain unknown, never imputed or used to fund memory.

Report cumulative cost against date ordinal and include the constant source cost in total-supervision tables. The ≥40% reduction criterion applies to post-source query/scalar acquisition, not to the already paid fixed source labels. Report the actual percentage including source and do not relabel it as a 50% total-supervision saving. Report current feedback recency, historical donor ages and calendar gaps; F20's last label is later than P10's, so quantity, recency and historical evidence differ in the practical intervention. No attempt is made to identify a pure label-count causal effect.


The following schedule-cost anchors are reconstructed from the accepted A2 ledger, not measured A3 outcomes:

| Panel / policy schedule | Queries | Target scalars | Derived vectors |
|---|---:|---:|---:|
| common_future_44 / F10 | 440 | 1378 | 51482 |
| common_future_44 / F20 | 880 | 2678 | 101711 |
| all_55_trajectory / F10 | 529 | 1664 | 58573 |
| all_55_trajectory / F20 | 1012 | 3082 | 111584 |

Including the shared fixed source union once gives 4,958 target scalars for the ten-query trajectory versus 6,376 for reset F20. These totals do not establish memory performance and do not count historical reuse as new label acquisition. Future P10 costs must independently reproduce the same registered prefix accounting.

## Adverse dates and distribution shift

Retain 2018-01-08, 2018-01-17 and 2018-06-11 with full weight and all original records. The linked artifact analysis shows why low R² cannot simply be dismissed as the archival bug or degenerate target variance. It does not identify a physiological cause. No date-specific exclusion, normalization, prior, gain, query schedule, memory weight or retrieval rule is permitted.

After an approved run, display these dates in the same session table as all others. Descriptive diagnostics are restricted to saved conditions/residuals, label counts, donor IDs/ages, trace of historical versus current data precision, coefficient displacement from C_s, future/whole R² and angular error, and trial-level excess squared loss versus R10/U00. Report these quantities on all dates as well. No predictor or selection rule is fitted to diagnostics. Long-lived history can overwhelm relevant current evidence under the unchanged objective; one recent or random subset may outperform the pool. Any such result is negative evidence for this registered default, not permission to switch defaults or search forgetting rates.

## Resource ceilings and engineering contract

Proposed A3 ceiling: **7,200 parent-plus-child CPU-seconds**, **1,000,000,000 incremental artifact/scratch bytes**, one numerical thread, no new runtime dependency and zero download bytes. Allocate 3,000 CPU-seconds replay, 1,000 independent analysis, 1,600 engineering and 1,600 reserve. Engineering includes this proposal preparation, later implementation checks and exact-revision CI; it is not reset when execution is approved. Allocate 700 MB retained research outputs, 100 MB transient scratch and 200 MB engineering/reserve. The accepted A2 accounting remains frozen and separate; it is not reset or relabeled as A3 consumption. All A3 failed invocations and engineering consumption count against the same A3 ceiling; the reserve authorizes no retry or extra family.

Process one date at a time. Keep canonical history data statistics and provenance; share paid query records by identity across prefix views. Reuse immutable A2 query/score-interval Grams, targets and reference outputs by SHA, with equality verified against the replay. Do not copy the entire A2 artifact set or cache full neural projections. Store the sixteen distinct new memory/probe future predictions as float64, canonical coefficients at every learned update, per-trial metric sufficient summaries and donor/cost/availability logs. Zero-budget duplicates and Z00's initial coefficient alias are verified and stored once. Independently reconstruct future R²/angles, whole-session R² and every coefficient from data-only records; full whole-session angular traces are descriptive per-trial outputs, with their reconstruction scope explicitly disclosed.

The committed metadata-only estimate is 674,410,576 uncompressed retained bytes, including a 60 MB ledger/header margin, using the accepted future-bin and trial counts. This is a bound, not a measured A3 performance or runtime. An earlier 15-map estimate remains as superseded proposal evidence. Before approved raw access, verify exact implementation allocation and free disk, preserving all older results. If the bound exceeds an allocation, stop for amendment; do not drop outputs, reduce precision, delete runs or alter the grid to fit. Peak resident RAM and Git/checkout duplication are reported separately from the logical artifact ceiling. No low-memory hardware claim.

Before execution, an additive contract must bind approval, protocol/config/grid hashes, accepted source and A2 artifact hashes, exact 55 allowed raw-input hashes, code/tests/environment/seeds and a single exclusive attempt marker. Commit this contract and passing mandatory engineering evidence before the first raw open. Primary implementation is not part of the present proposal approval request; no runner is implemented or executed now. After later approval, implement only this fixed study and return to review if the frozen specification cannot be met.

Required pre-data synthetic tests after implementation: accepted canonical/folded/streaming equivalence; no-history reset/F20 reproduction; direct union-of-trials normal equations versus pooled increments; source prior exactly once; no posterior-as-new-data double counting; duplicate replay idempotence and conflicting-hash rejection; source/DEV disjointness; coordinate/schema mismatch rejection; chronological eligibility before I/O; future neural/target perturbation invariance; future-date and cap-11-to-20 label isolation for P10; donation only after date completion; initial-date and zero-budget equalities; self-funded cost conservation; recent/random equal record counts and deterministic draw; zero-valid/empty/short cases; independent metric/feedback reconstruction; hard resource limits and one-attempt guard. These tests use synthetic or committed artifacts, never protected data.

## Stopping and delivery

Exactly one primary execution would be authorized by a later approval, with one committed pre-data freeze. There is no interim efficacy or futility stopping: finish the fixed grid and all 55 dates unless a registered technical stop occurs. Stop for review after pass, fail or unevaluable status. An unexpected input, date/panel/target-moment mismatch, F20 reproduction failure, numerical violation, leakage, missing acquisition identity, resource exhaustion or interruption halts the attempt, preserves partial outputs and requires review. No automatic resume, retune or retry. No diagnostic may rescue P10 or authorize a different default.

Deliver every policy/date score, complete fixed curves, both uncertainty methods, all criteria and failures, source/history/current/union cost ledgers, donor availability evidence, saved predictions/statistics, independent reconstruction, inference/update/memory-build latency, CPU/bytes/RAM, tests/lint/format/types/dependencies and exact-revision CI. Report pooled evidence as helpful only if the full conjunction passes. A failure means this tested unweighted historical mechanism failed or was unevaluable; it does not prove all continual learning impossible. No independent validation, verification/detection study, hardware, external submission or further research follows automatically. Return for owner approval.
