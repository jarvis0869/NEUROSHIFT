# Gate 3C Amendment 1: establish an adequate decoding foundation

Status: **frozen proposal for owner review; execution is not approved.** Prepared 2026-12-06 (America/Toronto). No new source/DEV model fit or recording read has occurred in preparing this proposal. This additive amendment leaves every accepted protocol, result, failed run and milestone tag unchanged. `experimental/v2` incorporates publication merge `bd234e53e3f0d6309cb1af011def4c982f0424f9` before this proposal.

The research objective remains **Predict → Recognize uncertainty → Select a correction → Obtain minimal feedback → Learn → Improve future decisions.** The immediate problem is inadequate absolute task decoding, rather than insufficient memory complexity. A positive relative gain is insufficient.

[Machine specification](../configs/v3/gate3c_amendment1.json) and [complete comparison grid](V3_GATE3C_AMENDMENT1_GRID.csv) freeze the scope. They are proposal records, not executable approval. There is **one neural candidate setting**, no rank/regularization sweep, no neural network, no new temporal model and no additional dataset. Scientific implementation starts only after explicit approval, with another committed execution freeze before source fitting. Record that approval in an additive execution contract bound to the proposal hashes; do not silently flip this proposal snapshot into an approved result.

## Primary hypothesis and decision

**P:** One fixed rank-two neural-residual extension can reach an adequate absolute level of future task decoding at ten target queries, and recover information beyond equally pretrained affine and output-only controls. All primary comparisons use no memory, no verification, the same fixed feedback schedule and the same future bins. Failure stops the amendment before any secondary memory, acquisition or verifier experiment. A pass returns to owner review: the approval requested now covers P only; secondary execution additionally requires explicit approval after reviewing P.

The candidate must meet every requirement below on the common future segment. Bounds must pass under both registered bootstrap methods.

| Requirement | Fixed threshold |
|---|---|
| Mean date R² | at least 0.20 |
| Lower 95% interval for mean R² | at least 0.10 |
| Median date R² | at least 0.20 |
| Dates with positive R² | at least 80% |
| Mean of trial-mean angular errors | at most 60 degrees |
| Upper 95% interval for that angular error | at most 75 degrees |
| Whole-session prequential mean R² | lower 95% interval strictly above zero |
| Neural increment over each of legacy affine, matched-source affine and matched-dimension output-only correction | paired mean future R² gain at least 0.02 and lower 95% interval strictly above zero |

These are proposed engineering floors, **not published PRI-T levels or clinical utility thresholds**. R² 0.20 requires positive explained target variance rather than improvement between two negative scores. The separate angular requirement prevents gain/amplitude correction alone from satisfying the intended directional task. Both can still be inadequate for useful cursor control. Targets, zero-vector conventions and sample access are held identical across arms. No claim of publication-grade or independent performance follows from familiar DEV data.

If a fitted zero-current-query baseline meets every applicable absolute requirement, the neural candidate must also beat it by at least 0.02 R² with a positive lower interval; otherwise the simpler source-only explanation wins and secondary experiments stop. The matched-feedback full-neural ridge baseline is a diagnostic competitor, not a replacement selected after failure. A failed residual model and successful full-neural baseline would implicate the chosen low-rank representation, not prove neural correction impossible. No model is switched or retuned on the assessment dates.

The candidate must also achieve source-only p95 inference latency below 1 ms per bin, including all 192-channel preprocessing/readout/projection/output, measured on 10,000 source bins after 1,000 warmups. Feedback updates, I/O and hardware scheduling are measured separately and are not hidden in this limit. This is a local CPU feasibility check, not hardware certification.

At least 30 common, structurally eligible assessment dates are required. Below this count the primary is unevaluable and stops. Numerical/model failures are failures, not dates that can be discarded to obtain a pass. A failure of any conjunct means P fails; there is no weighted composite score or success by a favorable subset.

## Why this is the next test

The accepted [Gate 3C report](V3_GATE3C_REPORT.md) records relative improvement but negative absolute corrected R² and poor angular error. Its pooled evidence outperformed selective retrieval; its verifier failed coverage and its intervals failed per-date calibration. The privileged supervised outlier was independently reconstructed and retained. Those observations motivate this proposal; they are not independent validation of it.

An affine output learner only changes the interpretation of two numbers v. Neural information discarded by the frozen readout is unavailable to it. A small additional source-frozen projection tests that specific bottleneck. Two competing explanations are explicitly retained: more source supervision alone, and a nonlinear recalibration of v without additional neural observations. A full-neural matched-label ridge reference tests whether the two-dimensional residual bottleneck is itself too restrictive.

## Data, roles and causal access

Use the existing 61-file manifest, original calendar splits and trial rules without modification. No dataset download, archive extraction, protected-recording probe or mixed authors' result-container deserialization is authorized here.

| Role | Exact allocation | Allowed use after approval |
|---|---|---|
| Accepted reference | 2016-09-26, earliest half of its recording blocks | Reuse exact accepted W0, source mean and scalar residual variance; do not refit or retune W0 |
| Fixed source fitting | 2016-09-26, 2016-09-28, 2016-10-03 | Fit one projection, source residual prior and fixed comparator priors; all used source targets are recorded as supervised pretraining |
| Source calibration | 2016-10-05, 2016-10-07, 2016-10-10 | Only after P passes: single empirical interval/gain calibration for conditional diagnostics; no representation or hyperparameter selection |
| Familiar assessment | The original 55 dates in `gate3c.json`, copied verbatim into the proposal config | One frozen primary assessment; conditional diagnostics only after P passes |
| Closed | PRI-T VAL, EVAL and all eleven online holdouts; FALCON raw recordings and private feedback | No access or development feedback |

Read only first-reference-date fields from accepted `reference.npz` for primary initialization. The old `frozen.pkl` is retained/hash-checked as provenance, not imported: it also contains later-source teachers/classifier/calibration state. New learner/query objects receive neural designs and paid Feedback, never the old `Prepared`/`TaskLabels` object containing full targets or privileged fitted baselines.

The first block of each assessment session supplies neural calibration only. It supplies no free target labels. Invalid/incomplete/block-crossing trials retain the existing structural exclusions. The two historically empty sessions remain recorded, never reassigned. Eligibility cannot inspect future target validity or outcomes. Source projection statistics use structurally eligible source trial bins, without a target-dependent selection mask; regression targets use valid labelled source bins.

All preprocessing remains the causal half-Gaussian (sigma two 20-ms bins, support eight previous bins), resetting at recording-block boundaries, with means from the previous completed block. The recorded threshold-RMS estimation window remains unresolved. The amendment cannot establish acquisition causality by testing only downstream code. The participant's recorded reactions belong to the original online decoder; replay cannot predict reactions to deploying our alternative.

## Fixed neural-residual mathematics

Let x_t be the existing 192-dimensional causal, prior-block-centered feature and v_t=W0ᵀx_t. Set phi_t=[v_tx,v_ty,1]ᵀ. Use

\[
\widehat y_t=\Theta^\top\phi_t+B^\top z_t,\qquad
\Theta\in\mathbb R^{3\times2},\ B\in\mathbb R^{2\times2}.
\]

Only ten scalar coefficients are learned online. The projection is frozen before assessment and requires one 192-by-2 multiplication per bin, not a dense channel-space projection at runtime.

**Projection.** Compute source-only mean mu and diagonal feature scale D, with the floor in the JSON. Let A=DW0 and Q=I−AA⁺, using SVD relative tolerance 1e−10. Fit the two largest PCA directions of Q D⁻¹(x−mu), equal-weighting source dates and trials. Whiten by their source eigenvalues, orient each loading by its largest absolute channel coefficient, and clip only these two coordinates to [−8,8]. Eigenvalues below 1e−6 make the representation unevaluable; do not substitute another rank or representation. Freeze the exact numerical matrix, scales, eigenvalues, signs and hashes. Projector construction and whitening are source-only; target labels cannot choose neural axes.

The geometric nullspace removes the original readout's two coefficient directions in standardized coordinates. It does not imply statistical independence from v or prove extra intention information. For a displacement h with W0ᵀh=0, the affine map cannot change; the residual can respond if its projected component is nonzero. Whether that response predicts y is the falsifiable empirical question. Noise, drift or nuisance variation can dominate these PCA directions.

**Source prior.** Fit B_s to residual y−v with fixed ridge alpha 10, holding Theta at identity. Source loss is averaged within each valid trial, then within date, then across the three source-fitting dates. No large source date gets extra weight solely by having more bins. Concretely, minimize the date/trial/bin-weighted mean squared residual loss plus 10 times the squared coefficient norm; do not divide this source-prior objective by sigma0². The matched-source affine prior fits a delta from identity to y−v on phi with alpha 1 and the same labels. The output-only comparator uses the two features v_x²−v_y² and 2v_xv_y, source-centered/whitened/clipped in the same manner, with the same residual alpha and online penalty. It has the same number of online coefficients as the neural candidate. All fits, including failed ones, are retained. There is no Huber or regularization search in this focused amendment.

**Online objective.** Write psi=[phi;z], M=[Theta;B], M0=[I;0;B_s], and R=diag(1,1,1,10,10). Here `[I;0]` is the original three-row identity-affine map. The accepted scalar `noise` is a variance, denoted sigma0², and is reused without squaring it again. Minimize

\[
J(M)=\|R^{1/2}(M-M_0)\|_F^2+
\frac1{\sigma_0^2}\sum_{q\in\mathcal Q}\frac1{n_q}
\sum_{t\in q}\|M^\top\psi_t-y_t\|_2^2.
\]

Thus Lambda=R+sum_q G_q/sigma0², eta=RM0+sum_q H_q/sigma0², where G_q=sum_t psi_t psi_tᵀ/n_q and H_q=sum_t psi_t y_tᵀ/n_q. Solve Lambda M=eta. Forgetting is fixed at one. Each trial is one mean-loss information unit, not n_q independent human confirmations. Targets revealed at a completed opportunity affect strictly later bins.

**Exact nesting.** Constrain B=0 and remove the residual rows from the estimation problem: its residual penalty is constant and the original affine RLS objective is recovered exactly. Zeroing B after a joint fit does not recover that solution because cross terms have already changed Theta. A numerical equivalence test must compare the constrained path with the accepted affine implementation, including identical priors, memory, query IDs and verification. The separately source-pretrained affine control is deliberately a stronger prior, not silently renamed the historical method.

**Conditioning.** Use positive-definite Cholesky or square-root solves, no explicit inverse. Any computational preconditioner must transform coefficients, prior precision, covariance and the information score consistently; it may not alter the statistical penalty by silently changing normalization coordinates. Warn at condition number 1e8; stop a stage above 1e12, nonfinite state, solve residual above 1e−8, or required relative jitter above 1e−10. Log all values. Do not delete outliers or search new penalties after seeing them. Ridge controls parameter sensitivity; it does not guarantee robustness to physiological distribution shift or label misspecification.

## Primary comparison panel

The CSV contains 14 primary rows, including explicit historical/privileged controls. There is one candidate, not 14 proposed architectures. Controls share causal preprocessing and exact score masks; source and current-session label access are separately disclosed.

| Rows | Purpose |
|---|---|
| P01 | Fixed rank-two neural-residual candidate |
| P02 | Exact legacy affine learner, no memory/verifier |
| P03 | Affine with matched additional source supervision |
| P04 | Two extra output-only quadratic features, matched source labels/dimension |
| P05/P06 | Static residual source decoder and full-neural source ridge; no current feedback |
| P07 | Full-neural ridge with the exact ten queried trials; same target payload, fixed alpha 10, no representation selection |
| P08/P09 | Prior-block mean and frozen no-recalibration baselines |
| P10/P11 | Recorded velocity direction and constant source-target mean direction; explicit behavioral/task-mix references |
| P12/P13 | Original first-block supervised OLS and fixed-ridge counterpart; privileged references with extra labels |
| P14 | Existing causal source-geometry PRI-T-style variant with its fixed settings; no published-method superiority claim |

P07 fits the same residual objective on all source-standardized neural coordinates plus an intercept using fixed ridge alpha 10 and the accepted W0 as the base. Its source prior uses exactly the three fitting dates. Its only assessment labels are the ten common paid trial sequences, accumulated and fitted after each of the same ten arrivals with no alternative penalty or stopping rule. P06 is its zero-current-feedback source counterpart. P12/P13 use all first-block targets and cannot be called information-matched upper bounds. For P13 apply the same source D to P12's centered first-block calibration features and causal evaluation features, with no new intercept. Fit mean valid-bin squared error plus 10||C||² and predict (x/D)C. This fixes normalization coordinates across calibration and prediction; the original P12 remains unchanged. Preserve the extreme OLS date in all tables. P11 predicts the normalized mean source target direction, or zero if that mean is zero.

At every nonoverlapping group of five eligible completed post-calibration trials, query the last trial, up to ten. Freeze the resulting M10 and score all primary arms on the same later trials after trial 100. This gap and common future avoid scoring a queried training example as future correction. Separately report whole-session prequential metrics with every actual update and the same ten-query cap. No true target is exposed before choosing a query. Trial completion and cursor observations are available to every arm.

R² is the existing uniform mean of axis-specific scores on unit-direction targets. Do not normalize predicted vectors before squared-error metrics. Angular error uses the existing prediction normalization, with zero prediction assigned 90 degrees. Average valid bins within trial, then trials within date, then dates. Degenerate target-axis denominators (at most 1e−10) are missing with reasons; adverse model outputs are not relabelled missing. Show all eligible per-date rows, worst losses, positive fractions and medians.

## Secondary diagnostics, conditional on primary success

These are distinct from P. They cannot rescue it, select a better residual setting or justify independent validation. No secondary fit runs unless every P criterion passes and the owner separately approves that diagnostic execution after reviewing P. The small panels do not form a Cartesian product over representations, memories, policies or verifiers. Deterministic duplicate traces are aliases, not extra observations. There are 33 registered rows in total: 14 primary, six memory, nine query and four verification rows. Source-only fit settings stay fixed throughout.

**D-memory: pooled evidence.** Leading candidate is pooled data evidence; selective retrieval remains a comparator only. Compare reset, pooled, selective, and three seeded random controls at 0/5/10 current-query probes, using one fixed schedule. At most 20 current queries generate learning curves. Each earlier teacher is reset, uses ten fixed-schedule queries and no verifier; its evidence is generic labelled history, not certified correction knowledge. Load data precision/information once, excluding the prior R and RM0. All records use the same frozen feature coordinates. No future/current-session record can be loaded. Initial teachers are the three source-calibration dates; exclude source-fitting dates to avoid double-use of pretraining evidence. Subsequent teachers become available only after their date ends.

All memory comparators receive the same teacher library, acquired at an explicit cost; reset deliberately discards it. Selective/random retain the accepted one-record count/radius/weight rule, with key scaling from the accepted reference and the radius computed only from the three completed source-calibration keys. Neither may be installed as a default based on a favorable assessment subset. Pooling is supported only if paired future gains over reset have positive lower intervals at both 0 and 5 queries, excess harmful-trial share has upper interval at most zero, and the absolute ten-query floor is retained. Otherwise pooled memory remains unsupported. Report random/selective specificity under the original all-controls criterion without rewriting its earlier failure.

**D-query: information versus movement.** Isolate acquisition with no memory and no verification. Compare information, fixed, random, movement-design and movement-matched schedules at identical opportunities, caps and source access. Only random and matching controls use seeds 0/1/2, averaged within each date. Keep the original A-optimal score tr(P)−tr((Lambda+G_all/sigma0²)⁻¹) in canonical feature coordinates. G_all uses all observed trial bins, not the unrevealed valid-target mask. The learner's P may depend on its own already paid feedback, never another arm's labels.

Movement-design uses the same trace rule on source-standardized [v_x,v_y,cursor_dx/0.02,cursor_dy/0.02,1], without z or target information, with fixed I5 design prior and the accepted scalar noise. Movement matching uses five source-standardized trial summaries: log1p mean v energy, mean normalized v_x and v_y, log1p mean cursor-speed-squared, and log1p duration in seconds. Zero-vector direction is zero. Cursor differences reset at block boundaries. Source scales have a 1e−6 floor.

A common **virtual design-only reference** chooses j_star among the five completed trials and updates a design precision with that trial's all-bin design, without revealing its target. This state is only a matching reference, not learner confidence or a source of supervision. Select uniformly among alternatives other than j_star within the source-frozen distance radius (90th percentile of source nearest-alternative distances). If none exist, choose the nearest alternative and mark it unmatched. Never borrow the information arm's labels or posterior. The virtual j_star need not equal the actual information arm's choice, so balance must be checked against the latter, not assumed.

Require at least 80% matched opportunities and absolute standardized mean difference at most 0.1 for each of the five summaries, both overall and on the primary common-future-eligible panel. Standardization is source-frozen; balance reports are date/seed weighted. Retain unmatched choices in full policy evaluation. Matching failure makes the claim of information beyond movement **unevaluable**, not positive. With adequate matching, information must beat all four controls in area over queries 1..20 and actually affordable payload prefixes 2..40, with positive lower intervals under both resampling methods, while retaining the absolute floor. A pass supports information beyond these prespecified movement summaries, not independence from every possible movement/task confound. This is acquisition utility, not semantic error detection.

**D-verification: one simple calibrated prospective check.** Keep this research panel separate from the successful primary decoder, with no memory. Compare immediate/no verification, matched-delay/no verification, the legacy next-query check, and one fixed two-audit check. No verifier or calibrator search is permitted. All four use the same causal schedule: positions 4/5 of each five-query cycle are common uniform audit choices; positions 1..3 are information choices. Total cap is still 20 queries, including audits. Score the corresponding ungated trace on this schedule as well; do not attribute changed query times to verification.

Freeze a candidate after query 3. The two audit trials must start strictly after its creation and are not fitted before its decision. Define trial MSE as the squared two-coordinate error summed over valid bins and divided by 2n_q. Let g be the smaller of its mean audit MSE improvements over the incumbent and over the immutable source-only M0 map. Generate gain-calibration cycles using the source matched-delay/no-verification trace, not the q-dependent gate itself, to avoid circular fitting. On those source-calibration cycles only, form d=g−u, with u the analogous frozen-map improvement on the next five complete trials. Set q=max(0,q90(d)), with order index ceil(0.9(m+1)); at least nine nonoverlapping cycles are required or this diagnostic is unevaluable. Accept only when g>0 and g−q>0; deploy strictly later. Then release both audit labels into the estimator for subsequent cycles. Rejection leaves the incumbent; two successive audit losses worse than M0 restore M0 without permanently suspending learning. The matched-delay control deploys at the same decision time without looking at audit outcomes. No benefit is inferred from the checking trials alone: evaluate the next five trials and the common future segment.

For intervals, use exactly one global source-frozen empirical quantile of max_j |y_j−yhat_j|/sqrt(sigma0²(1+psiᵀPpsi)), fitting on ungated prequential predictions from source-calibration dates under this panel's access schedule. Use the same interval multiplier for all four verifier arms; no model-specific multiplier selection is allowed. Give calibration dates equal weight and bins equal weight within date. Apply the same scalar to both coordinates. Do not change noise, learner coefficients or acceptance thresholds to repair assessment coverage. This is empirical joint calibration under dependent, drifting data, not a distribution-free per-session guarantee.

Preserve the original legacy-versus-immediate query-level harmful-prevention diagnostic as such. For the new two-audit versus matched-delay contrast, compare the same candidate frozen after query 3 on the same two audit trials and next-five-trial outcomes; do not compare raw counts across different proposal denominators.

Retain the original minimum 0.8 correction coverage, harmful-proposals-prevented comparison and joint 90% interval coverage in [0.85,0.95] for every eligible ten-query date. Extend the original identity-map definition by padding its residual rows with zero; use its existing 1e−8 map-norm threshold. Because B_s or a pooled prior could otherwise inflate coverage without new learning, additionally require feedback-specific coverage at least 0.8 on all trials after the common first decision time and a nonzero verified current-feedback update on at least 80% of eligible dates. Report early trials too; that additional conditional coverage never replaces the original whole-session denominator.

Also require at least 80% of the beneficial future gain of the paired-delay control, positive lower interval for future harmful-trial-share reduction, and false-safe acceptance at most 10%. False-safe acceptance means the accepted candidate's next-five-trial mean MSE exceeds the source-only map; report harm relative to the incumbent separately. If the delay control has no positive benefit or fewer than 30 paired dates, this diagnostic is unevaluable, not a success by abstention. The absolute primary floor must also remain satisfied by the deployed verified decoder. All conditions must pass for a verification/calibration claim. Failure does not invalidate a successful P but blocks any claim that the complete autonomous loop works.

## Feedback and provenance ledger

Every arm logs reveal ID, date/trial ID, selection time, source inputs to selection, target availability, update/deployment times, and actual parameters before/after loading. Report query count, target-coordinate scalars, target-change indices, derived labelled vectors, all source supervision and historical teacher acquisition. Deduplicate union costs by (date,trial_id); log source-calibration/teacher overlap instead of paying it twice in a total. Report source training and common library costs even when they dominate current-session query counts. Reset's acquired-but-unused library and its accessed label budget are distinct.

A target sequence can label many observed cursor bins; those bins are not independent human confirmations. Match payload using the largest actually delivered prefix affordable at each budget. Selection cannot preview target changes or stop before a costly reveal it has not paid for. Do not fractionalize a query, invent equal entropy or choose an ex-post best prefix. Query efficiency is reported both versus current cost and with common source/history costs shown. No claim of ten lifetime human confirmations is allowed.

## Statistics, diagnostics and interpretation

Use paired 10,000-resample 95% intervals with seed 0: the original date bootstrap and a circular chronological moving-block bootstrap of length five dates, concatenated/truncated to the original date count. Average random seeds within date first. Require both interval methods for advancement. These are descriptive sensitivity analyses for one participant and familiar development dates, not independent-person uncertainty. The primary is a conjunction of fixed tests, so no best arm, metric or seed can be selected. Secondary panels are exploratory mechanism analyses, explicitly separated from confirmatory claims and never used to lower P's thresholds.

Prespecified lightweight failure diagnostics reuse these fits: source and queried-design singular spectra/condition numbers; solver residuals and effective rank; feature clipping; source-versus-assessment feature scale and prediction norm; radial versus angular error; full-neural versus rank-two residual performance; matched-label versus privileged first-block supervision; the retained OLS outlier and fixed-ridge sensitivity. These distinguish an implementation/coordinate failure from the limits of the chosen representation or supervision budget. They cannot identify a physiological cause from correlation. No additional lag, representation, robust-loss or regularization sweep is authorized by these diagnostics.

Record all six original V3 capability metrics as diagnostics where defined, including the failed detection and specificity questions. Within-trial variance AUROC is not prospective recognition of an upcoming error. This amendment does not add a neural error-response classifier or establish correct human-intention interpretation. Ridge's unique optimizer is not identifiability: feedback must excite the five feature directions to determine the ten coefficients without the prior, and neural-only coordinate ambiguities remain without semantic anchors.

## Comparable published and supervised references

All new unit-direction arms share target convention, future bins, score definition and source/reference roles. Matched-label P07 is separated from P12/P13's privileged first-block labels. The accepted published PRI-T reproduction uses displacement targets, different half-block splits and full-session screen alignment/geometry. Its scalar levels cannot set this amendment's absolute threshold or establish superiority to P14. No new native-paper pair sweep is part of this focused amendment. Published-method superiority remains **unevaluable** unless a separately approved study matches target convention, bins, geometry, calibration access and feedback payload. Existing reproduction evidence remains linked, not relabelled independent validation.

Original sources rechecked 2026-12-06: [Wilson et al., publisher DOI](https://doi.org/10.1038/s41551-025-01536-z) and [authors' repository](https://github.com/guyhwilson/nonstationarities) establish the PRI-T context; the local frozen source audit is the authority for implementation-specific target/access differences. The publisher full text was not retrievable in this session, so no newly inferred paper-level performance claim is made. [Gibbs and Candès, original adaptive conformal paper](https://arxiv.org/abs/2106.00170) distinguishes long-run online coverage with ongoing feedback from the source-frozen empirical calibration proposed here. We do not import its guarantee into this different sparse-feedback procedure. No author source is copied or unlicensed code vendored.

## Frozen resources, checks and stopping rules

Propose the same ceiling of **7,200 CPU seconds, 1,000,000,000 new scratch/artifact bytes, one numerical thread, zero new runtime dependencies and zero dataset-download bytes** for approved execution. Existing raw data are reused. Stream one date at a time and share five-feature trial statistics across arms. Do not cache a 193-by-193 matrix for every trial: full-neural baselines accumulate only paid-query and score-interval matrices, with coefficients and target sums sufficient for independent reconstruction. The JSON allocates 3,000 CPU seconds to source/primary, 1,000 to conditional memory/query panels, 600 to conditional verification/calibration, 1,000 to diagnostics/reporting and 1,600 to engineering reserve. Scratch allocations are 400 MB temporary projections, 400 MB retained artifacts and 200 MB reserve. These allocations are caps/plans, not measured runtime claims.

Meter parent and child CPU, failed and successful attempts, all newly retained artifacts and cache footprint. Do not delete a run to meet the cap. Stop on cap exhaustion; preserve partial output with failed/unevaluable/not-executed status as appropriate. No repeat after a data-dependent failure, extra setting, resource extension or new dataset is allowed without approval. Reusing a byte-identical cached deterministic trace requires an explicit alias and cannot increase the sample count.

Before any real fit, implementation must pass exact B=0 equivalence, penalized batch/streaming equivalence, source-coordinate/prior transforms, finite/rank-deficient numerical cases, future-neural perturbation, hidden-target/valid-mask perturbation, query-design label isolation, same-bin update rejection, payload union accounting, chronologically available evidence-only memory, and prospective audit separation tests. Independent metric reconstruction must use saved sufficient statistics, coefficients and target sums, plus prescribed source-only samples; every run records code/config/manifest/projection/prior hashes and seeds. Existing failed runs are never edited.

The complete implementation, exact input manifest, allowed source fits, fixed model IDs, query rules, tests and resource meter must be committed before one source attempt. Source-derived projection/prior hashes must then be committed before one primary assessment attempt. A source numerical failure stops without accessing assessment. No new teacher-bank, verifier or interval/gain-calibration fit is performed until P passes. After P passes and an additional explicit owner approval, fit only the already specified source-calibration maps/teachers, commit their hashes and exact access ledger, then run the fixed secondary panels. Their settings and code cannot be changed in response to P or a secondary result. The proposal-only checker reads Git metadata, configuration and stored-artifact hashes; it cannot open recordings or run a fit.

**Approval requested now:** approve implementation and one source/primary attempt of this one-setting, absolute-performance-first amendment within the fixed resource ceiling. Stop for owner review after P. The secondary panels are fully specified to prevent post-hoc invention, but require a further explicit approval after P passes. Until that explicit approval, stop at protocol/configuration/engineering verification. No DEV recording is opened for a new experiment, and VAL/EVAL/online holdouts, FALCON private feedback, hardware and external submissions remain closed even after amendment approval. Return for owner review after these development results; no automatic advance to independent validation.
