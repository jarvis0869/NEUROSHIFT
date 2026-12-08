# Research log

Entries are appended in time order. Each has: question, what was done, result, decision. Failed attempts stay.

## 2026-12-04 Phases 0–2 and reserved evaluation (summary)

- Phase 0–1: FALCON H1 verified; reliability gate did not beat ungated normalisation; error detection at chance. Tag `phase1-dev-baseline`.
- Phase 2: decoder ignored the 120–300 ms neural lead (fixed with strided lags, 0.116 → 0.171 dev R²); the Phase 1 error event tracked movement speed; five gate redesigns did not beat ungated; H5 (utility prediction) failed.
- Reserved evaluation S6–S12, run once: U +0.059 R² over static, 7/7 sessions; H1 not supported (AUROC 0.56); H1b supported (0.66, new). Tag `v0.2-adaptation-milestone`.

## 2026-12-04 Phase 3 start

- Protocol for Phases 3–8 written before experiments: `docs/PHASE3_8_PROTOCOL.md`.
- Held-out cache deleted from the development machine. FALCON M2 requested from the author for external validation.

## 2026-12-04 Phase 3: error detection (`results/phase3/detection/20261204T193822Z_detection`)

Question: why does detection sit near AUROC 0.56, and what information is missing?

Done: 12 causal window features in 5 families (decoder output and temporal consistency; bootstrap-ensemble disagreement; latent OOD, linear-autoencoder reconstruction, latent dynamics residual, population rate; CUSUM change point; a neural movement-vs-rest classifier trained on training sessions). Learned detectors (logistic regression, gradient boosting) trained on design folds S1–S3, evaluated once on validation S4/S5 tails. Targets: E_abs (H1 event), E_rel (error/energy), E_corr (H1b event). Label-informed ceiling: true target energy.

Results:
- Window error tracks true movement energy (Spearman 0.92–0.99). True energy alone gives AUROC 0.98–0.99 for E_abs: the information that predicts error is the intended movement, which the decoder underestimates.
- Decoder-output, ensemble and latent-shift features stay at 0.45–0.65 on their own; combined without movement information, validation AUROC is 0.53 and 0.60.
- The movement-state classifier recovers most of the missing information: E_abs validation AUROC 0.74 (S4) and 0.79 (S5), ECE 0.09 and 0.08, FPR at 80% TPR 0.42 and 0.38. It was also the best variant by design LOSO mean (0.67 vs 0.66 for all features), so the selection does not rely on validation.
- E_rel is dominated by near-still windows (tiny denominators); it is not a useful target.
- E_corr: movement-only 0.78 and 0.71 on validation.

Decision: Detect is **supported** under the pre-stated criterion, with the interpretation that the detectable errors are mostly the decoder under-shooting attempted movement. Errors in direction during movement remain undetected; no feature family here targets them, and H1 has no outcome or error-signal labels. The Wallace et al. 2023 dataset (intracortical error labels) was requested for that question.

## 2026-12-04 Phase 4: error-cause attribution (`results/phase4/attribution/20261204T194350Z_attribution`)

Done: six known causes injected into real recordings (gradual drift, abrupt gain, channel dropout, transient noise burst, electrode remap, output bias) plus clean, and one cause never used in training (common-mode crosstalk). 12 causal attribution features on a 5 s trailing context; multinomial logistic attributor with an "unknown" class when the top probability is below a design-set threshold (90% coverage of known design windows). Trained on S1–S3 (seeds 0–2), validated on S4/S5 tails (seeds 100–102).

Bug found and fixed before interpretation: the first run (`…194136Z`) selected no windows for the noise class because bursts are shorter than the 5 s skip used for sustained causes. Fixed by scoring noise windows inside the burst. Both runs are kept. Nothing else changed.

Results (validation):
- Known causes: macro-F1 0.906; recall none 0.89, drift 0.73, gain 0.98, dropout 1.00, noise 0.82, remap 0.81, bias 0.76. Top-label ECE 0.064. 10.6% of known windows go to "unknown".
- Unseen cause: crosstalk is attributed to "gain" in 100% of windows; unknown recall 0.0. A max-probability rejection cannot flag a novel cause that resembles a known one.
- Natural data: with the matched decoder, S5 windows are "none" 98% of the time and S4 windows 65% (34% unknown). With an older decoder (trained on S0 only), unknown rises to about 50%. Natural day-to-day change is not recognised as any synthetic category; it shows up as "unknown".

Decision: Identify is **partially supported**: known, injected causes are identifiable with calibrated probabilities, but unseen causes are not flagged and natural drift does not map onto the synthetic categories. Whether the cause label is actionable is tested in Phase 5.

## 2026-12-04 Phase 5: targeted correction

Policies: S, U (strongest baseline), U+gain (movement-gated output gain fitted on design, from the Phase 3 detector), T (attribution-selected interventions: fill dead channels, hold output during noise, remove rest-period output bias, freeze normalisation during noise; U otherwise), T+gain, and O (oracle cause, diagnostic). Validation: S4/S5 natural tails and perturbed segments (6 known causes + unseen crosstalk, seeds 200–202).

- v1 (`…194729Z`): T lost to U on natural streams (0.221 vs 0.262 on S4). Diagnosis in two steps. First suspected a permanent dead-channel mask (fixed: masks released when a channel fires; v2 `…195107Z`, no change on natural data). Then found the real cause: two false "bias" attributions in the first 10 s switched on a permanent bias correction that fought re-normalisation.
- v3: hysteresis from the original specification (act after 5 consecutive attributions of the same cause, release after 5 windows without it; noise acted on at once). Checked on design natural tails first (T identical to U, 0 false interventions), then one validation run (`20261204T195736Z_correction`). **v3 is validation-informed**: it was written after v1 and v2 validation results were seen.

v3 validation results:
- Natural streams: T = U exactly (0 targeted interventions); no benefit, no harm.
- Output bias: event R² −3.68 (U) → −0.67 (T); oracle cause −0.64. U cannot correct an output-level error.
- Noise bursts: 0.040 → 0.150; dropout: 0.209 → 0.212 with recovery 4.7 s → 2.5 s; crosstalk (unseen): 0.035 → 0.044 but 18 harmful windows vs U; drift, gain, remap: identical to U (U is already the right intervention).
- Movement-gated gain: natural R² +0.039 (S4) and +0.048 (S5) over U, but it amplifies errors under bias, noise and crosstalk (event R² falls).
- T matches the oracle-cause policy wherever both apply, so attribution is not the bottleneck; the intervention set is. For the causes present in natural data, re-normalisation is already the intervention.

Decision: Correct is **supported on injected perturbations** (bias, noise, dropout) and **unresolved on natural data**, where no attributable, correctable cause other than drift was found. The gain correction is a separate, natural-data benefit with a robustness cost.

## 2026-12-04 Phase 7: integrated loop and ablations (`results/phase7/integrated/20261204T200754Z_integrated`)

One loop: decode → detect (movement-based risk) → identify (attributor) → select intervention → correct → learn (memory) → adapt (re-normalisation). Systems: static; U; detection-only (monitor; abstain when risk > 0.5); correction without memory; full; full + movement gain; six ablations. Validation S4/S5 tails, new seeds 500–501.

- Natural streams: full = correction-only = U (0.267 mean R²; 0 targeted interventions); full + gain 0.310; FALCON-style per-file normalisation reference (non-causal) 0.257. Detection-only abstention 0.150 (abstaining during likely-error windows means abstaining during movement).
- Injected causes (event R², U → full): bias −3.88 → −0.66; noise −0.01 → 0.13; dropout 0.197 → 0.199; crosstalk (unseen) −0.011 → −0.003 with 18.8 harmful windows vs U; drift, gain, remap identical to U.
- Recurring bias: U −2.17; correction without memory −1.43; full (with memory) −1.38.
- Ablations: removing re-normalisation is the largest loss everywhere; bias removal and noise hold account for the bias and noise gains; dropout fill adds +0.002; removing hysteresis is *better* on recurring bias (−1.24) but worse on single bias (−1.57 vs −0.66) and makes 2.5 false interventions per natural stream; detection-only abstention beats U and full on bias events (zero output is better than a strongly biased output) but is far worse elsewhere.

Decision against the pre-stated criterion (full ≥ U on natural, ≥ every ablation on perturbed): **partially met**. Full ≥ U everywhere tested, but not ≥ every ablation: no-hysteresis and abstention win on some bias scenarios, gain wins on drift/dropout. The components carry real trade-offs that a single fixed configuration does not resolve.

## 2026-12-04 Phase 8 test hardening: release rule discrepancy

New tests (`tests/integration/test_self_correction.py`, 20 tests: causality of detection, attribution and correction loop; label isolation; perturbation reproducibility; hysteresis; memory; attributor unknown class; gain fitting) found that an active targeted intervention is released after **10** consecutive windows without its cause (persist + release), not 5 as described, because the persistence filter also applies to "none". All Phase 5–7 results were produced with this behaviour. The code was not changed; its comments and the test now state the actual rule. In Phase 6, memory was stored only because the off-periods (40 windows) exceeded 10.

## 2026-12-04 Phase 8: synthesis and external-validation preparation

- `results/PHASES3_7_REPORT.md` and five figures are generated by `benchmarks/neurobench/phase8/report.py` from stored run directories only.
- FALCON H1 submission package in `submission/falcon/` (decoder class, entry point, Dockerfile). A test confirms the bin-by-bin submission decoder equals offline U to 1e-8. Not built, not submitted: needs the author's approval.
- Streaming demo (`phase8/demo_stream.py`, S5 validation, recurring injected bias and a noise burst). Observed: bias acted on 7 s after onset; correction held 10 s past the end of the fault (higher error than U there); noise hold for 2 of 5 s; a memory recall fired 7 s before the bias recurred (harmless in this run). Mean window error during bias 1.71 and 1.53 (NeuroShift) vs 2.83 and 2.70 (U). One run, one recording: a demonstration, not evidence.
- Literature additions checked against publisher or repository pages: Wallace et al. 2023 (execution-error detection, monkey data with error labels, doi 10.7302/np99-cz36) and Pun et al. 2024 (MINDFUL, label-free instability in humans). Neither dataset was analysed.
- External validation on FALCON M2 did not happen: the M2 download was deleted at the author's request for disk space.
- Final verdicts: `docs/CAPABILITY_MATRIX.md`. Adapt supported; Detect supported with a scope caveat; Identify, Correct, Learn, Integrate partially supported.


## Gate 1 initial run stopped for protocol compliance

The first Gate 1 execution at revision `6f6e6cf` is retained under `results/v2/gate1/20261204T225858Z_C0_C1_F0`. It was interrupted when implementation review found that readout calibration omitted the protocol-required unchanged-source candidate. This is an implementation failure, not evidence against recalibration. Its partial design results, metadata and consumed CPU are preserved. The correction adds the already-approved control without changing the model families, grids, data split or assessment criteria. The replacement run accounts for the earlier CPU use.


## Gate 1 completed on permitted H1 held-in recordings

The replacement execution `results/v2/gate1/20261204T230238Z_C0_C1_F0` used clean revision `bf39aa8`, the committed configuration/data manifest and only S0 to S5. All prescribed comparison cells are recorded, including unavailable short-prefix cells. C2 and F1/F2/F3 were not executed.

- S4: source gain ΔR² +0.031131942, harmful-window fraction relative to U 0.381355932.
- S5: source gain ΔR² +0.028824507, harmful-window fraction relative to U 0.233261339.

C0 did not meet its threshold in both sessions. C1's fraction is not evaluable without a positive readout denominator. Linear representation, rotation and state-space negatives are retained, including nonconverged rotation starts. The positive aggregate source-gain result does not establish safe acceptance, error identification or self-verification. The strict stopping rule is applied.

The first derived analysis is preserved under `gate1_analysis/20261204T231459Z_20261204T230238Z_C0_C1_F0_report`. A report-module type-annotation issue was fixed, and a replacement derived analysis added clearer failure/harm presentation under `gate1_analysis/20261204T232119Z_20261204T230238Z_C0_C1_F0_report`. No raw prediction, selected fit or metric was changed. Both derived versions remain available.

`docs/V2_GATE1_REPORT.md` contains complete tables and uncertainty; `docs/V2_GATE1_IDENTIFIABILITY.md` formalises the conditional impossibility and identifying assumptions; `docs/V2_GATE2_RECOMMENDATION.md` proposes an amendment and a bounded, semantically verified gain mechanism. No Gate 2 work has begun.


## Final Gate 1 verification

Evidence is stored in `results/v2/gate1_validation/20261204T235129Z_verification`. All 136 tests passed with RuntimeWarning treated as an error; pip check, lint, formatting, types, independent artifact validation and the synthetic smoke benchmark passed. The expanded F0/component suite has 24 tests, supplementing the preserved raw-run record of 17. All 164 prior result files and every existing milestone tag match their originals.

Recorded raw research, both derived analyses and final verification consumed 528.823 CPU seconds. V2 artifact files occupied 219030329 bytes before this small evidence ledger. Earlier incremental engineering checks were not separately metered; their retained logs and this accounting limitation are explicit. No new runtime dependency or new scientific fit was introduced after the successful raw run. CI status is verified on the final pushed revision and delivered separately.


## Gate 2 approval and first freeze

The owner accepted Gate 1 and explicitly authorised an assessment-informed amendment: nested U residual supervision, bounded amplitude candidates, source behavior-conditioned independent-channel verification and separately reported simulated sparse feedback. Historical C0 remains failed and C1 remains not evaluable. `docs/V2_GATE2_PROTOCOL.md`, `docs/V2_GATE2_ALGORITHM.md` and `configs/v2/gate2.json` define finite grids, data roles, metrics, support rules, stopping and resource caps.

Preflight `results/v2/gate2/20261205T003227Z_preflight` passed 150 tests, lint, formatting, types and dependency validation. An earlier synthetic integration test exposed empty utility-classification data; the corrected model returns an uninformative probability with zero support. The failing log is preserved. No scientific Gate 2 data were fitted before this freeze. Design selection will be committed before the single S4/S5 assessment.


### Gate 2 first design run, invalid Gaussian control

`results/v2/gate2/20261205T003338Z_design` completed in 411.055 CPU seconds but emitted RuntimeWarnings from zero variance in the intercept-only Gaussian null for a silent reserved channel. Its original status and every artifact remain unchanged. The conditional/history residual variance floors were already applied; the intercept control lacked the registered floor. Preserve this attempt, fix the control, and repeat only design before any assessment. The numerical repair does not widen a grid or add a family. The first freeze passed synthetic preflight; the real silent-channel case exposes a missing edge-case test.


### Gate 2 replacement design and assessment freeze

`results/v2/gate2/20261205T015936Z_design` completed with RuntimeWarnings raised as errors, 407.036 CPU seconds. Its complete selected settings match the preserved first design exactly; only the silent-channel intercept control variance repair changes that null. All six allocations selected cap1, no effective rate limit and fixed rho .75; residual lambda is100 for10 seconds and10 for30/60 seconds. None of the five S3 neural gates meets both safety and coverage. Preserve these negative design findings.

`configs/v2/gate2_assessment.json` freezes every design artifact hash and numerical setting before S4/S5 assessment. Additional artifact integrity checks, causal RNG isolation, per-axis/stratified diagnostics and the privileged previous-window-label oracle fulfil the approved verification/oracle scope. They introduce no new fitted family. No Gate2 assessment has occurred before this freeze.


### Gate 2 single assessment and artifact analysis

`results/v2/gate2/20261205T021025Z_assessment`, research revision `4f1a95e`, completed once: 346 policy/reference comparison rows and2430 separately reported simulated-feedback policies; CPU84.554 seconds. The repaired60-second supervised reference improves both familiar sessions, and source-selected bounded partial gain improves more. F1/F2/F3 and strict C2 fail; fixed correction beats the neural selector and channel reservation costs decoding accuracy. Every negative/positive/underpowered outcome is retained.

`results/v2/gate2/20261205T022540Z_analysis`, analysis revision `4844cda`, recomputes all recorded metrics, criteria, uncertainty and plots from artifacts; analysis CPU117.357 seconds. The preceding launch stopped at its clean-commit precondition while artifact staging was still active; no analysis artifacts or fits were produced, and the launch log is retained with engineering verification. No post-assessment scientific revision or second assessment was run.

Simulated preferences/anchors yield accuracy gains but no tested feedback profile meets joint accuracy, safety and coverage across both sessions and seeds. Error bits mostly abstain. These finite context-free controllers do not measure a universal minimum feedback rate. Neural likelihood is not evidence of intended-behavior correctness. Full interpretation and the review recommendation are in `docs/V2_GATE2_REPORT.md`; Gate3 remains stopped.


## Final Gate 2 verification

`results/v2/gate2/20261205T023823Z_verification` records 156 passing tests with RuntimeWarnings raised as errors, dependency validation, lint, formatting, types, independent artifact validation and synthetic smoke. All 8312 artifact checks passed, including 404 pre-Gate-2 result files, every milestone tag, label budgets, complete feedback coverage and delayed timing.

Recorded CPU across both design attempts, preflights, the single assessment, derived analysis and final checks is 1181.114 seconds. New Gate2 and engineering artifact files occupy 301234303 bytes before this small ledger. Incremental engineering/startup CPU was not individually metered; the accounting limitation is explicit. The two-hour/one-GB limits were not approached by recorded work. No new runtime dependency was introduced, and no H1 fitting followed assessment. CI is checked on the exact final pushed revision and delivered separately. Gate3 remains stopped.


## Gate 2B protocol prepared, execution awaiting approval

The owner accepted Gate 2 and requested a protocol before further experiments. `docs/V2_GATE2B_PROTOCOL.md` specifies causal correction-utility prediction, gated feedback learning and gated transfer on familiar development data restricted to S0–S3. Source fits use S0/S1; learner-unseen replays use S2/S3. `docs/V2_GATE2B_DATASET_REVIEW.md` verifies original publications/provider metadata and records unresolved licensing, storage and preprocessing issues. No new neural fit, A/B/C execution, dataset download or Gate3 work occurred. Historical results, source code, scientific configs and milestone tags are unchanged. Existing-artifact integrity and engineering checks are retained in `results/v2/gate2b_protocol_review/20261205T035349Z_review`. The proposal awaits explicit owner approval; previous failures are not reclassified.

## 2026-12-06 Gate 2B execution resumed (Claude), implementation freeze before any S2/S3 read

- **Approval.** The owner stated on 2026-12-06 that the Gate 2B protocol at `73ead37` was explicitly approved. The protocol document still carries its pre-approval status line; it is left unchanged as a historical record and the approval is recorded here and in `configs/v2/gate2b.json`.
- **State found.** `experimental/v2` was clean at `73ead37` locally and on GitHub. Codex's unfinished Gate 2B code existed only as three uncommitted files in its own checkout (`/private/tmp/neuroshift-gate1`); they are committed verbatim in `bac88ee`. Codex's two baseline logs (3 failures from PyNWB cache creation outside its sandbox; 156 passes after redirecting the cache) were never written to disk and cannot be preserved; `results/v2/gate2b/*_baseline/status.json` records this and a fresh 156-pass baseline in this environment.
- **Execution environment.** Cloud Linux workspace (Python 3.13, one numerical thread). The Mac Cowork shell cannot hold long jobs. Only the nine S0–S3 held-in-calib NWB files were copied there; S4/S5 and held-out files are absent, and the V1 combined cache was moved outside the repository before any Gate 2B code ran.
- **Implementation** (no scientific settings chosen by looking at any target data):
  - `benchmarks/neurobench/v2/gate2b.py`, the driver. Stage `source` reads S0/S1 only and writes a hashed freeze; stage `A` verifies that freeze, reads S2/S3 once and refuses a second attempt.
  - `benchmarks/neurobench/v2/gate2b_eval.py`, evaluator metrics and a time-anchored paired moving-block bootstrap.
  - `configs/v2/gate2b.json`: every gate number from protocol §8, written before target access.
  - `configs/v2/gate2b_data_manifest.json`: the S0–S3 subset.
- **Changes to Codex's files:**
  - stage-level session firewall applied before any file access;
  - a fix so cached decoders are no longer mutated;
  - anchor histories for seeds 0/1/2;
  - Python 3.10-compatible syntax;
  - renamed shadowing loop variables.
- **Interpretations fixed before execution**, all stated in the config:
  - Selection uses outer folds 0 and 1 (the earliest two thirds). Final utility models fit on the honest OOF bank of those folds, in the final basis. Calibration uses fold 2.
  - The primary AUROC score is the predicted ρ.75 utility (beneficial vs harmful, neutral excluded).
  - Calibration requires both the beneficial and harm heads to pass.
  - F3 scores the completed current window.
  - Anchor history resets at recording breaks.
- **Known limitation of the nesting.** The 35 s embargo applied at three levels (outer fold, inner fold, gain OOF fold) leaves some innermost gain decoders very small: 174–3,900 S0/S1 bins. The gain table falls back to 1 in movement bins with fewer than 200 bins. This weakens the inner banks used for model selection; it cannot leak target information.
- **Tests.** 12 new tests, including an end-to-end synthetic run of both stages. The full suite gives 168 passed with RuntimeWarnings as errors; lint, format and mypy are clean.

## 2026-12-06 Gate 2B source freeze (S0/S1 only), committed before any S2/S3 read

The run is `results/v2/gate2b/20261206T214544Z_source`. It used 116 CPU s, and only S0/S1 files appear in its read log. The freeze hash is recorded in `configs/v2/gate2b.json:source_freeze`.

**Selected models:**
- A0 (neural-only): linear, penalty 10.
- A1 (with anchor history): factorised, penalty 1.
- The honest OOF bank holds 324 fit windows and 175 calibration windows.
- Best source fixed correction: ρ = 1.0.
- Frozen B prior strength: 100 for both tiers.
- Prefix penalties: no change at 10 s and 30 s, 10 at 60 s.

**Source-only facts recorded before target access:**
- On the source calibration fold, A0's next-window ρ.75 AUROC is 0.670 (Spearman 0.342). The movement-only control scores 0.692, so A0 does not beat its nuisance control even on source.
- A1 reaches 0.738 (Spearman 0.404), against 0.547 for history-only.
- The lag-1 autocorrelation of ρ.75 utility across consecutive 1 s windows is −0.09, so utility does not persist from one window to the next.
- The optimal candidate changes in 60% of consecutive window pairs.
- The A0 decision policy accepts no correction on the source calibration fold (source coverage 0.0); A1 accepts 2.9%.

These numbers point to A0 failing, but they do not decide the gate. The gate is decided on S2/S3 alone, under the rules frozen above.

## 2026-12-06 Gate 2B Experiment A: single S2/S3 assessment, FAILED; B and C not executed

- **Run:** `results/v2/gate2b/20261206T214824Z_A`. The freeze was verified by hash, only S2/S3 were read, and it used 115 CPU s. Gate 2B in total used 231 CPU s of the 3600 s A allocation.
- **Neither tier passes on either session:**
  - **A0 (neural-only), next 1 s ρ.75:** Spearman 0.095 (S2) and 0.198 (S3); AUROC 0.573 and 0.621.
  - **A1 (noiseless 5 s anchors):** Spearman 0.177 and 0.184; AUROC 0.636 and 0.606.
  - **Movement-only control:** AUROC 0.700 and 0.703.
  - **Calibration:** ECE 0.16–0.37; 90% interval coverage 0.78–0.81.
  - **Policy:** coverage 0–1.2%.
- **Mechanism:**
  - Utility beyond movement intensity does not persist to the next window. The ρ.75 utility lag-1 autocorrelation is −0.11 and −0.06 at 1 s, against 0.67 and 0.66 at 0.2 s.
  - The privileged diagnostic gives AUROC 0.43 and 0.40 when the observed future B is used, so the alignment term A is what cannot be forecast.
  - A previous-window label oracle is worse than U (ΔR² −0.028 and −0.008).
- **Fixed ρ.5 still beats U** (+0.016 and +0.032 R²). The source-selected fixed ρ = 1 is worse on S2.
- **Retained contracts:** F1 and F3 fail.
- Explanation and recommendation are in `docs/V2_GATE2B_REPORT.md`; generated tables in `docs/V2_GATE2B_RESULTS.md`.
- **Next steps await owner approval:**
  - a proposed Gate 2C (a continuous movement-state-dependent correction);
  - confirmatory data on untouched sessions (FALCON M1/H2 or MINDFUL);
  - same-window identifying signals for verification.
- **Not pushed.** A push from the linked Mac was blocked by a permission check. The freeze commits `66131af` and `c6ebef1` predate the target read locally.

## 2026-12-06 Gate 2C redesign proposed (no experiments)

The owner kept the research question and asked for simpler algorithms that learn from previous mistakes. `docs/V2_GATE2C_REVIEW.md` reviews the evidence, the mathematics and the literature; `docs/V2_GATE2C_PROTOCOL.md` pre-registers the proposed experiments.

**Main reformulation.** Gate 2B forecast the per-window utility term A_{k+1}, which does not persist from one window to the next. The new design instead estimates the stable movement-conditioned mean gain g*(c) by pooling feedback, and applies its posterior mean as a continuous correction.

**Error classes.** Errors are split into two classes:
- **Class N (neural-observation faults):** identifiable without labels through channel redundancy, and verifiable through innovations.
- **Class B (output space):** needs feedback; verified prequentially.

**Memory.** Memory is a similarity-gated, verified Bayesian prior that abstains when nothing similar is stored. It has explicit negative controls (CarryAll, RandomMem).

**Status.** Nothing has been run or downloaded. The protocol, the H1 development work and the LINK and MINDFUL acquisitions all await approval.

## 2026-12-06 Gate 2C review extended with owner-listed studies

Each owner-listed study was checked against its original source (review §7). The Nature Communications URL for the insular study could not be retrieved, so its bioRxiv preprint was reviewed and the journal record remains unverified.

**Findings:**
- Error signals, detect-and-act correction and continual self-recalibration from task or language structure already exist.
- None of the sources reviewed shows selective, verified reuse of learned correction parameters that reduces feedback and repeated harm in continuous motor decoding. This was a targeted check, not a systematic review.

**Design decisions:**
- RLS on one-hot context, keeping P, is the same estimator as the per-cell conjugate correction table.
- LinUCB is not justified on replayed full-information feedback.
- H1 can test the learning mechanism but cannot provide same-window semantic signals.

**Protocol changes.** Feedback-efficiency arms F0–F6 were added, including a random matched-budget arm, along with an F-eff criterion and a 0.2 s diagnostic (S1). Nothing has been run.

## 2026-12-06 Gate 2C implementation freeze (development; H1 S0–S5 only)

- **Approval.** The owner approved the Gate 2C direction and H1 development work. LINK and MINDFUL are approved conditionally. Their conditions are not met (`docs/V2_GATE2C_DATA_STATUS.md`): licence and causality are unverified, and the cloud workspace cannot reach DANDI or Dryad. Nothing was downloaded.
- **Implementation:**
  - `src/neuroshift/v2/bcm.py` holds the class B five-cell conjugate gain table (exactly RLS on one-hot context, covariance retained), prequential verification on pre-update and deployed predictions, the three feedback rules (periodic, uncertainty, random matched) and similarity-gated memory with harmful-cell suspension. It also holds the class N factor-analysis observer: closed-form leave-one-out prediction, EW variance and mean tests, per-channel affine RLS, label-free verification and episodic memory, inside an exact re-implementation of V1 U.
  - The driver is `benchmarks/neurobench/v2/gate2c.py`; the configuration is `configs/v2/gate2c.json`; the data manifest is `configs/v2/gate2c_data_manifest.json`.
- **Pre-freeze changes made on synthetic data only**, before any H1 read and all recorded in the config:
  - noise-variance floor of 0.05;
  - wider threshold grid;
  - per-channel empirical innovation scale with winsorisation at 6 SD;
  - an added EW mean test;
  - a threshold rule that also requires at most 0.1% of clean time above threshold.

  Reason: the original variance-only statistic produced a threshold of 30 to 126, or a degenerate threshold of 1, on synthetic data. After these fixes the synthetic observer detected noise bursts (12/12) but not sustained dropout, gain or offset. Iteration stopped there to avoid fitting the detector to synthetic data.
- **Tests:** 175 passed and 1 skipped (the slow smoke, which passed separately), with RuntimeWarnings as errors; lint and type checks are clean.

## 2026-12-06 Gate 2C source freeze (S0/S1), committed before any S2–S5 Gate 2C read

The run is `results/v2/gate2c/20261206T223504Z_source` (28 CPU s).

**Class B:**
- Cell edges come from the inferred movement probability.
- The fold-honest prior gains are 0.96, 2.28, 2.83, 2.66 and 2.20, with prior SD 0.14–0.53. These come from single-session decoders, which are more strongly shrunk than the S0∪S1 decoder, so they probably overstate the gain the final decoder needs. That is recorded as a limitation, not changed.
- Forgetting 0.001 was selected; the session-key radius h is 9.28.

**Class N:**
- The variance threshold is 19.75 and the mean threshold 8.0.
- The median factor-analysis noise variance is **0.993**: the 10-factor model explains almost none of a channel's U-normalised variance. That weakens the redundancy assumption the observer needs.
- Only one cross-type signature distance was available, so the retrieval radius h_N is 61.7, which in practice means no gating.

All of these were fixed before development data were read.

## 2026-12-06 Gate 2C development run (S2–S5, one attempt): findings

The run is `results/v2/gate2c/20261206T223554Z_dev`; it used 389 CPU s. The report is `docs/V2_GATE2C_DEV_REPORT.md` and the generated tables are `docs/V2_GATE2C_DEV_RESULTS.md`.

**Class B:**
- No decoding improvement (ΔR² ≈ 0).
- Selective memory cut harmful-window share from 0.456 to 0.089 over session positions (24 orders). The NoMem, CarryAll and RandomMem controls stayed flat.
- Uncertainty-triggered feedback never withheld a query.
- Coverage was 0.70–0.84 (over-confident).
- Negative transfer in the contradiction scenario: Selective +0.016 against +0.066 for NoMem.

**Class N:**
- Offset, noise and crosstalk detected 12/12 (about 0.8–0.9 s); dropout and gain 0/12.
- Median factor-analysis noise variance is 0.993, so the redundancy assumption is weak.
- An episode-bookkeeping defect left verification and memory unexercised.

**Next steps.** Not rerun under the one-shot rule; amendments are proposed for owner review.

## 2026-12-06 Gate 2C amendment 1 (owner-approved): class N episode bookkeeping fix, committed before the rerun

**Defect.** An episode closed only when no channel anywhere was flagged.

**Fix.** Each episode closes when its own channels are released. Overlapping episodes are tracked independently. A new test covers this.

**Unchanged.** Detector thresholds, observer, frozen source artifacts and fault schedule are all unchanged. Per-bin wall-time instrumentation was added (`timing=True`); it does not affect outputs.

**Rerun scope.** Rerun only the class N development experiment (stage `devN2`, one attempt) on S2–S5. The original run `results/v2/gate2c/20261206T223554Z_dev` is preserved unchanged.

## 2026-12-06 Gate 2C class N rerun (amendment 1; `results/v2/gate2c/*_devN2`, one attempt, 403 CPU s)

- **Detection:** unchanged (offset, noise and crosstalk 12/12 at 0.8–0.9 s; dropout and gain 0/12).
- **False alarms:** with episodes now counted separately, clean multi-channel flag events are 1.28–4.03 per 10 min, above the 1 per 10 min target.
- **Identification:** offset is mostly labelled "noise" (128/132 channel labels), and crosstalk is labelled "noise" rather than unresolved. Identification fails.
- **Verification:** the sham (affine gain ×3) is accepted as often as real corrections (offset 40/49). Most corrections are imputations, which the label-free check accepts whenever fault evidence persists, so verification is insensitive. It fails.
- **Memory:** retrievals occur (10–13 per fault type) and abstain correctly on different-fault controls (0/27 retrievals). Post-detection excess on occurrences 2–3 is equal for Selective, NoMem and RandomMem (for example noise 0.028, 0.028 and 0.026). No learning effect: imputation dominates and makes the stored affine parameters irrelevant.
- **Latency (S2, Python, one thread):**
  - U alone: median 10.6 µs per bin, p99 1.11 ms.
  - U plus class N: median 204 µs, p99 1.11 ms; class N overhead median 194 µs against a 20 ms bin.
  - The p99 criterion (≤ 1 ms) is narrowly missed by both, from interpreter jitter.
  - Class B replay costs 0.25 µs per bin.

## 2026-12-06 Gate 2C amendment 2 protocol committed (before any amendment-2 learning run)

`docs/V2_GATE2C_AMENDMENT2.md`: deployed-recipe out-of-fold prior, reversible and decaying harm memory, aggregated block feedback, one-factor uncertainty calibration, fixed-schedule feedback only, a decision decomposition and development criteria D1–D8.

## 2026-12-06 Gate 2C amendment 2 implementation freeze (before any amendment-2 run)

**Library.** `bcm.session_B` gains block feedback (L bins per query), a variance-inflation factor c_L, reversible pooled harm evidence, and a per-anchor status log. `pooled_memory_a2` adds similarity × discount × age decay and returns benefit pseudo-observations; `apply_memory_a2` applies them.

**Driver.** `benchmarks/neurobench/v2/gate2c_a2.py` has two stages:
- `source2`: S0/S1 only; out-of-fold prior and c_L calibration;
- `dev2B`: S2–S5, one attempt; arms, scenarios, the decision decomposition and criteria D1–D8.

**Configuration.** `configs/v2/gate2c_a2.json`.

**Tests.** Two new tests cover reversibility and decay, and block aggregation. A slow synthetic smoke passed. The full suite passes with RuntimeWarnings as errors.

## 2026-12-06 Gate 2C amendment 2 source freeze (S0/S1), committed before the S2–S5 run

The run is `results/v2/gate2c/20261206T230337Z_source2` (9 CPU s).

**The out-of-fold prior from the deployed recipe is almost the same as Gate 2C's.**
- Amendment 2 gives 1.01, 2.41, 2.87, 2.60 and 2.09; Gate 2C's single-session-fold prior gave 0.96, 2.28, 2.83, 2.66 and 2.20.
- So the hypothesis that single-session decoders caused the high prior is not supported. Out-of-fold gains *within* S0/S1 are genuinely about 2.4–2.9 in moving cells.
- The Gate 2C development oracle gains on S2–S5 were 1.1–1.8, so a source-to-target difference remains.

**Calibration factors** c_L for L = 1, 5, 25 and 50 are 2, 8, 16 and 32. Information per query grows as L/c_L: 0.5, 0.63, 1.56 and 1.56. Adjacent bins are strongly correlated, so aggregation helps up to 0.5 s and then plateaus on source.

## 2026-12-06 Gate 2C amendment 2 development run (`results/v2/gate2c/*_dev2B`, one attempt, 81 CPU s)

**Criteria:** D1 (small decoding gain), D3 (reversibility), D4 (aggregation) and D8 (latency) pass. D2 (harm without abstention), D5 (calibration), D6 (specificity) and D7 (fewer queries) fail.

**Answer to "learned or stopped correcting?":** Gate 2C's harm reduction was mostly abstention. Coverage was 0.358 and beneficial corrections retained 0.339.

**Gains:**
- Aggregated feedback is the main gain source: NoMem +0.0058 at L = 1 against +0.0114 at L = 50.
- Memory gives a small, non-specific benefit: RandomMem and CarryAll match Selective.

**Report.** Interpretation in `docs/V2_GATE2C_A2_REPORT.md`; tables in `docs/V2_GATE2C_A2_RESULTS.md`.

## 2026-12-06 Amendment 2 accepted; V3 dataset feasibility review (no downloads, no H1 runs)

Amendment 2 is closed as a completed development experiment. Its positive and negative findings stand as recorded above. The adaptive decoder, pooled-label learning and reversible memory are kept as research baselines. No further H1 algorithm iteration.

**Review.** `docs/V3_DATASET_REVIEW.md` grades 16 datasets against eight criteria (intracortical, closed loop, targets and outcomes, longitudinal, recurrence, error activity, causal features, permissions). Only public pages and two public code repositories were read; no data was downloaded.

**Recommendation (awaiting approval).**
- Primary: Wilson et al. PRI-T (Dryad 1jwstqk6g, T5, closed-loop cursor sessions 2016 to 2021, online decoded velocity, trial success, 1.69 GB, CC0).
- Validation: MINDFUL T5, conditional on resolving its "non-causal" threshold label.
- Optional: Hahn/Stein decoding_T5 (11.34 GB, separate approval); Wallace error data (licence unverified).

**Open items.** PRI-T bin width, session count and threshold causality; the offline-replay limit of closed-loop data (the participant's corrections cannot be replayed for a new decoder).

## 2026-12-06 V3: PRI-T approved; access blocked; splits frozen before data; protocol drafted

- **Access.** `datadryad.org` is refused by the egress proxy in the cloud workspace and in the linked desktop VM. PRI-T is approved (CC0) but **not downloaded**. No workaround was attempted.
- **NEMAR nm001016 (MINDFUL mirror).** CC0-1.0, but its data host is also blocked, and the BIDS conversion keeps only neural data and trial onsets (no cursor, target, decoded velocity or success). It does not resolve the limitation.
- **Overlap.** The six 2022 PRI-T session dates match MINDFUL T5's day indices exactly (2121 to 2149). MINDFUL T5 is treated as the same recordings and held out.
- **Splits.** Frozen in `configs/v3/splits.json` from the authors' code session list, before data access: DEV 66, VAL 22, EVAL 20, ONLINE_HOLDOUT 6.
- **Docs.** `docs/V3_DATA_STATUS.md` (pre-download audit), `docs/V3_OUTREACH_DRAFTS.md` (four drafts, unsent), `docs/V3_PROTOCOL.md` (draft for approval).
- **Not done.** Data audit on files and Wilson baseline reproduction; both need the download.

## 2026-12-06 V3 preparation while PRI-T downloads (no data, no experiments)

- **Wilson code environment.** `/home/claude/envs/wilson` (Python 3.10; numpy 1.23.5, scipy 1.12.0, scikit-learn 1.1.3, numba 0.56.4, pandas 1.5.2) runs the authors' repo at commit 844f489. scikit-learn is pinned below 1.2 because their code passes `normalize=` to `LinearRegression`.
- **Bin width evidence.** `make_T5_optimization_dataset.ipynb` converts bins to minutes with x 0.02, so 20 ms bins are expected; the audit checks this against the session clocks.
- **Authors' baseline setup (from code).** 73 sessions, causal half-Gaussian smoothing (sigma 2 bins), half the blocks for training, block-wise mean subtraction, screen alignment using each session's full target extent, HMM on a 20 x 20 target grid with stay probability 0.999. The screen bounds and target grid use the whole session's target positions: a label-geometry lookahead in the baseline, not in the neural features. Recorded for the reproduction report.
- **Audit tool.** `benchmarks/neurobench/v3/prit_audit.py` with synthetic tests (`tests/v3/test_prit_audit.py`). Outcome values are computed for DEV only; held-out splits record field presence and shape only.
- **Transfer.** `scripts/prit_reassemble_verify.sh` (SHA-256 match, gzip CRC, full tar listing).

## 2026-12-06 Gate 3A: PRI-T acquired and audited (`docs/V3_GATE3A_AUDIT.md`)

- Archive transferred Mac to cloud with matching SHA-256 but **truncated by about 156 KB at download**; the break is inside the authors' simulator sweeps. All T5 data extracts cleanly.
- 20 ms bins confirmed from clocks; 192-channel threshold crossings at -3.5 x RMS; spike power field empty; decoded velocity and per-trial success in every session.
- Splits: DEV 61 (5 code dates absent), VAL 22, EVAL 20, ONLINE_HOLDOUT 6; 5 further online sessions (May to early June 2022) are unassigned and untouched.
- DEV only: median trial success 0.989; 1,150 failed trials of 36,140.
- Open: threshold-RMS causality (authors), handling of the 5 unassigned sessions (owner).

## 2026-12-06 Gate 3B: Wilson et al. baseline reproduced on DEV (`docs/V3_GATE3B_BASELINE.md`)

- Pass. Linear baselines on all 861 DEV pairs match the authors' stored scores to 3e-8 in R^2 (46 degenerate entries, mostly target session 2018-04-09, agree to 0.13% relative). HMM (PRI-T) on 40 seeded DEV pairs matches to a median of 1.5e-9 (max 5.2e-5).
- Five deviations from the released code, all needed to run it, are documented; the match confirms the HMM weighting fix.
- DEV levels (820 non-degenerate pairs): R^2 median no-recal -0.164, mean-recal -0.077, supervised 0.396; on the HMM subset, HMM r 0.192 vs mean-recal 0.105.
- Caveat: the authors' HMM hyperparameters were tuned over sessions that include our VAL and EVAL periods.


## V3 takeover and Gate3C implementation freeze

Owner explicitly accepted Gate3A/3B and approved development Gate3C. The local checkpoint `bd1b5af` and its15 unpublished commits are preserved. An existing Dryad ZIP restored61 DEV recordings without a download; its compressed prefix matches the historical truncated archive and full ZIP/gzip verification passes. Additional online holdouts are recorded in an additive config; original splits and every previous result remain unchanged.

`docs/V3_GATE3C_EXECUTION.md`, `configs/v3/gate3c.json` and `configs/v3/dev_data_manifest.json` freeze the causal implementation, source roles, information budgets and comparison rules before fitting. `results/v3/takeover/20261207T012852Z_migration_preflight` records migration, score-arithmetic verification, restoration and engineering preflight. Source selection will be committed before the55-session development replay; validation/evaluation remain closed.

## Gate3C source calibration freeze

`results/v3/gate3c/20261207T013055Z_source` completed on the six registered DEV source dates at implementation commit `ad5ddd7`. The finite source grid selected forgetting 1.0, joint interval factor 2 and neural-key radius 2.4289205140542456. Source CPU was 55.063081 seconds. These fitted settings and hashes are committed before reading the remaining 55 DEV sessions. No independent validation or protected outcomes were accessed.

## Approved pre-data invocation retry

The DEV invocation `results/v3/gate3c/20261207T013607Z_dev` failed before loading the frozen pickle or reading any DEV recording: a relative CLI freeze path was passed to an absolute-path provenance check. Its empty read log, traceback and 3.239344 CPU seconds remain immutable. The owner explicitly answered "Approve unchanged-method retry". The repair canonicalizes paths and rejects external freeze paths before creating an attempt. An explicit retry option permits only this single failed, zero-read predecessor; any recording read, result rows, completed predecessor or second retry is rejected. No algorithm, source fit, configuration, metric, threshold or split changed.

## Gate3C interrupted replay and approved engineering restart

`results/v3/gate3c/20261207T013844Z_dev` preserves the failed 36th recording access, 35 completed sessions and 1,505 partial rows. The failure was an empty scoring session after calibration (2018-04-23), not a numerical RLS instability. All gates remain unadvanced. `results/v3/gate3c_analysis/20261207T015500Z_partial_audit_v2` reconstructs 4,160 profiles and all saved future curves with 43,419 successful checks, and provides explicitly incomplete descriptive tables/figures. The earlier partial audit remains preserved; its payload means were labelled as20-query means although they include actually delivered short-session budgets. The second audit corrects that field wording and records denominators. Their directory prefixes are manual labels; actual output times and script hashes are in provenance.json.

The owner explicitly approved an unchanged-model restart after review of the empty-session repair. `docs/V3_GATE3C_EXECUTION.md` records the narrow approval and guard. Source settings, thresholds, original splits and all previous results remain unchanged. `results/v3/takeover/20261207T014500Z_integrity` verifies all862 prior result blobs,61 restored DEV file hashes and protected tags, and records complete per-bin latency. `docs/V3_MIGRATION_VERIFICATION.md` and `docs/V3_GATE3C_MATHEMATICS.md` document migration, baseline limitations and the semantic information boundary.

The local full test run started before the newly approved restart completed with197 passes,4 skips and1 failure: its already-loaded artifact test still expected exactly two DEV attempt directories while the approved third attempt was being created. This timing/provenance mistake is retained in the engineering logs. The updated regression verifies preservation and rejection of additional restarts, rather than treating the newly approved directory as an unexpected experiment. Final checks run against the final fixed revision; no failing test is bypassed.

The artifact report now explicitly excludes below10-query fallback diagnostics from the registered10-query comparisons, and reports eligible dates/empty-session exclusions. Their original stored diagnostics remain untouched. This preserves the registered budget rather than silently treating9-query diagnostics as10-query evidence. It does not alter any replay prediction, parameter, threshold or outcome.

## Gate3C DEV completed, artifact reporting repairs

`results/v3/gate3c/20261207T015102Z_dev` completed all55 registered DEV accesses at committed implementation `b0c4595`. It retained2,279 cells across53 scored sessions;2018-04-23 and2018-06-25 had no eligible trials after calibration and are explicitly unevaluable. This restart used441.602982 CPU seconds; source and both preserved failures bring measured scientific-stage CPU to725.905346 seconds. All1,505 earlier rows reproduced exactly in the restart, recorded under `results/v3/takeover/20261207T015552Z_restart_equivalence`.

`results/v3/gate3c_analysis/20261207T020004Z_complete_audit` passed66,802 artifact checks, reconstructing6,320 profiles with maximum R2 discrepancy3.3306690738754696e-16. No raw data or model fits were used in this analysis. The first primary reporting attempt under `20261207T020000Z_artifact_analysis` failed because JSON empty sample arrays lose their trailing matrix dimensions. Its traceback is preserved; restoring those dimensions in the independent sample check requires no replay rerun and cannot change predictions.

Post-run causal review also removed a latent whole-session label-validity condition from the new empty-session guard. Every one of the53 nonempty sessions had valid bins, so that condition was false throughout this execution; both actual skips were determined by zero neural/trial structure. The proof is stored in the report-repair verification run. Eligibility in the final implementation now depends only on trial structure. This is a causality hardening repair, not an algorithm fit or retrospective change to the recorded experiment. A regression rejects using all-invalid target masks to skip a nonempty learner session.

The repaired primary metric analysis completed its numerical summary but its text report then hit a second relative-path bug under `20261207T020310Z_artifact_analysis`. That summary and traceback remain preserved with failed status. Report entry paths are now canonicalized, CLI success/failure statuses are tested, and empty JSON samples are validated without losing matrix dimensions. These are artifact-only analysis repairs; they do not alter the completed replay or rerun model fitting.

## Gate3C final results and review gate

`results/v3/gate3c/20261207T015102Z_dev` is the completed 55-date access/53-date scoring run. `results/v3/gate3c_analysis/20261207T020547Z_artifact_analysis` is the successful registered report: V3-2 correction and V3-3 query efficiency met on DEV; V3-1 detection, V3-4 memory specificity, V3-5 verification coverage and V3-6 calibration failed. Independent reconstruction is `20261207T020004Z_complete_audit`; actual parameter loads, directional errors and future scores are `20261207T021054Z_descriptive_diagnostics`. Full owner report: `docs/V3_GATE3C_REPORT.md`; mathematics: `docs/V3_GATE3C_MATHEMATICS.md`; migration: `docs/V3_MIGRATION_VERIFICATION.md`.

`results/v3/takeover/20261207T020637Z_baseline_outlier_verification` independently reconstructs the fixed privileged supervised baseline on the extreme outlier and two neighbors. No outlier is removed or retuned. The baseline's typical median is positive while its mean is dominated by one very negative date. The source-geometry HMM remains a variant, not published-PRI-T superiority evidence.

`results/v3/gate3c_analysis/20261207T021853Z_control_audit` reconstructs 104 additional control metrics and corrects a payload-accounting error in the bias-only baseline: all 53 dates understated target-coordinate counts, mean38.188679 instead of58.150943 at actually delivered budgets. Original artifacts are immutable; corrected counts are separate. The final code fixes metadata only, with a regression proving predictions cannot change from payload metadata. Primary registered comparisons are unaffected.

`results/v3/takeover/20261207T021000Z_final_engineering` records 203 passing tests, four existing skips and all engineering checks passing. The subsequently added accounting regression passes; exact final-revision CI includes it. All failed invocation/report/test records remain retained. Stop for owner review before VAL/EVAL/online-holdout access, any additional experimental family or hardware.

Final post-accounting-repair verification: `results/v3/takeover/20261207T022000Z_final_engineering` records204 passes, four pre-existing skips, and passing lint, format, type, dependency and synthetic smoke checks. `results/v3/takeover/20261207T022036Z_final_integrity` verifies unchanged historical results/splits/tags,61 DEV hashes, exact55-date access order, source-freeze hashes, identity and artifact limits. Raw recordings remain ignored. The final report explicitly qualifies movement-confounded acquisition and poor absolute decoding; no additional control experiment is run. Exact final-revision CI and synchronization evidence accompany the owner delivery.

## Repository publication audit

Publication-only consolidation at `91cb09087e2b54c1b71d0ee81478e340cbcade93` recovers 101 byte-preserved archival files, indexes all accepted studies and updates README with mixed V3 results and weak absolute decoding. `docs/PUBLICATION_AUDIT.md` records local/branch coverage, missing external evidence and exclusions; `docs/publication/RECOVERED_FILES.json` maps every recovered file. `results/publication/20261207T032834Z_verification/verification.json` verifies all 1,088 accepted result blobs, all milestone tags and every frozen protocol/configuration blob unchanged, with zero scientific algorithm changes or new experiments. `results/publication/20261207T032459Z_engineering` records 207 passing tests, four existing skips, lint, formatting, types, dependency checks and synthetic engineering smoke. A history-preserving integration is prepared for owner review; main remains unchanged and is not merged. Final candidate SHA and exact-revision CI are provided in the publication delivery and GitHub checks.

## Gate 3C Amendment 1 proposal, awaiting approval

`experimental/v2` incorporates accepted publication merge `bd234e5`. `docs/V3_GATE3C_AMENDMENT1_PROTOCOL.md`, `configs/v3/gate3c_amendment1.json` and `docs/V3_GATE3C_AMENDMENT1_GRID.csv` freeze one rank-two neural-residual candidate and the absolute-performance-first primary hypothesis, with no setting search. Pooled memory, movement-matched acquisition and a fixed prospective verification/calibration panel are conditional secondary diagnostics, never primary-failure rescue. `docs/protocol_reviews/gate3c_amendment1_freeze.json` records exact proposal hashes; `scripts/check_gate3c_amendment1.py` verifies the scope and publication ancestry without raw-data access. `results/protocol_review/20261207T040744Z_gate3c_amendment1` preserves 207 passing tests/four existing skips, all engineering checks, four rejected synthetic configuration mutations and unchanged historical results. No new source/DEV model fit, protected-recording access or dataset download occurred. The earlier private draft was never executed. Stop for explicit approval of this exact proposal before scientific implementation/execution; no validation, evaluation or hardware advance is authorized.

The final proposal review boundary additionally requires owner review after the primary attempt and a further explicit approval before any secondary execution, even after P passes. The primary full-neural baseline uses the same cumulative ten query arrivals; the new verifier contrast uses common-candidate denominators. These are pre-approval clarifications, with no new fit or recording access. The earlier unapproved proposal commit remains preserved.

## Gate 3C Amendment 1 approved primary implementation freeze

The owner approved primary implementation and execution at frozen proposal `8c4093d`. `configs/v3/gate3c_a1_execution.json` and `docs/V3_GATE3C_A1_EXECUTION.md` bind primary-only approval, exact source/assessment roles, inputs, code, tests, fixed settings and budget. The additive `residual.py` and `gate3c_a1*` modules implement the14 primary controls without a secondary path. Pre-data engineering records under `results/v3/gate3c_a1` preserve217 passes/four existing skips, ten new synthetic invariants/end-to-end tests, and the repaired integer-penalty constructor failure. No recording has been read for this amendment at this freeze. Source artifacts will be committed before assessment; all failures and historical records remain immutable.

## Gate 3C Amendment 1 source freeze

`results/v3/gate3c_a1/20261207T153547Z_source` completed the one approved source attempt at implementation `c83891b`, reading exactly2016-09-26,2016-09-28 and2016-10-03. Serialized whitening, readout-nullspace, source-ridge priors and source samples passed independent verification; maximum whitening error 1.88738e-15. Source p95 inference was 0.063335 ms and measured CPU 3.148005 seconds. No assessment or source-calibration date was read. Models and their bound hashes are committed before the primary attempt; this is source feasibility, not evidence that the decoding hypothesis passed.

## Gate 3C Amendment 1 primary failed, stopped for owner review

The one frozen primary completed55 registered accesses,53 scoring dates and742 cells;44 dates support common-future scoring and52 ten-query whole-session scoring. P01 mean future R2 -0.043427, angle 78.956926 degrees, failed the absolute/increment criteria. Matched-feedback P07 reached 0.164430, still below the floor; privileged P13 reached 0.233942 with extra labels. Independent reconstruction passed4111 checks. Full report `docs/V3_GATE3C_A1_REPORT.md`, fixed verdict `20261207T154133Z_analysis/gate.json` and primary-only diagnostics `20261207T155102Z_primary_diagnostics` preserve all negative and positive controls. Conditioning and clipping did not indicate a runtime failure. Privileged first-block scalar/index payload totals were not saved; valid derived-label counts are available and the reference is never described as information-matched. No raw reread or alternative fit was added to conceal that limitation. No secondary or protected data access occurred; return for explicit owner review.


## 2026-12-07: Gate 3C Amendment 2 proposal, no execution

Owner accepted A1 checkpoint `2b85d5e` as a completed negative primary. Artifact-only coefficient geometry and saved-design diagnostics motivate one unchanged full-neural residual ridge family at a fixed 0/1/2/5/10/20 calibration curve; F20 is the only primary. No new scientific fit, raw recording read, dataset acquisition or secondary experiment occurred. `docs/V3_GATE3C_A2_ANALYSIS.md` separates observed representation/regularization evidence from unresolved label/timing/prior confounds; `docs/V3_GATE3C_A2_MATHEMATICS.md` derives the sufficient-statistic learner and folded inference; `docs/V3_GATE3C_AMENDMENT2_PROTOCOL.md` and JSON/grid specify unchanged absolute floors, cost justification, identical future bins and a two-CPU-hour/one-GB cap. Stop for explicit approval before implementation or raw access. Proposal-review evidence: `results/protocol_review/20261207T171525Z_gate3c_amendment2`.


## Gate3C Amendment2 approved implementation freeze

The owner approved unchanged primary execution at `7dd2460`. Additive budgeted ridge/evaluator/independent-reader modules implement the sixteen replay traces and four archival references with no source refit, new architecture or secondary path. `configs/v3/gate3c_a2_execution.json` binds source, input, code, tests, seeds, budget and metadata-only storage preflight before raw access. Synthetic failures/type/lint repairs and passing tests are retained under `results/v3/gate3c_a2/20261207T175941Z_engineering`. No A2 recording has yet been opened. The inherited A1 negative primary and all artifacts/tags are immutable.


## Gate3C Amendment2 interrupted after first DEV date, F20 unevaluable

The one registered primary at98e26b0 saved all first-date budget traces and then failed while copying archival label_access metadata (duplicate keyword). Raw run `20261207T180315Z_primary` and immutable partial audit `20261207T180704Z_partial_audit` preserve the failure,384 independent checks and84 A1 reproduction checks. Only latency source2016-09-26 and DEV2016-10-12 were read; all54 remaining DEV dates, source-calibration and protected recordings remain closed. The numerical learner did not fail, but F20 is unevaluable across incomplete panels. A metadata-only repair and missing driver-level synthetic regression are prepared; original contract/attempt marker block retry. `docs/V3_GATE3C_A2_INTERRUPTION_REPORT.md` and `configs/v3/gate3c_a2_retry_proposed.json` request explicit approval for any unchanged-method restart. No retuning, additional fit, reset or second attempt occurred.


## Gate 3C Amendment 2: one unchanged-method restart authorized

The owner accepted the first invocation as scientifically unevaluable and explicitly approved one restart at `7b75033`. Additive contract `configs/v3/gate3c_a2_restart.json` and `docs/V3_GATE3C_A2_RESTART.md` preserve the original marker/failed artifacts, all scientific code/configuration and historical resource charges. The entry point reuses the exact existing driver and report, requires complete first-date numerical reproduction before the next raw load, subtracts prior CPU and includes prior bytes in preflight. No restart recording has been read at this freeze. Another interruption stops for review; no third attempt is authorized.

## 2026-12-07: Gate 3C Amendment 2 completed approved restart

Authorization `de92230` preceded raw access; raw outputs `6612822` preceded independent analysis. `results/v3/gate3c_a2/20261207T193634Z_restart_primary` completed all 55 DEV dates, 53 scored and two registered empty. Fixed future/whole panels remain 44/52 dates. First-date reproduction passed 504 checks with zero numerical difference before the second DEV load; all 53 saved ten-query prefixes reproduced within 1e-8. Frozen analysis `20261207T200634Z_restart_analysis` reports F20 passed: mean R² 0.252326, median 0.262461, 41/44 positive and angle 50.007697 degrees. F20 minus F10 is 0.087896, with positive IID/block-five lower bounds; all matched controls pass. Independent reconstruction passed 19,824 checks. No excluded date, retuning or new family.

`docs/V3_GATE3C_A2_REPORT.md` links complete curve, sessions, intervals, actual paid payloads, adverse cases, numerical/latency evidence and all historical accounting. `20261207T202725Z_final_evidence` preserves artifact-only cumulative reporting: 1,012 unique restart query trials, 20 repeated failed-attempt deliveries, 529 historical A1 overlaps, 3,307.599637 conservative CPU-second charge including prior consumption, and a 616,929,342-byte retained-artifact snapshot before final engineering evidence. Three future dates remain nonpositive; three worsen from F10. Original metadata failure remains scientifically unevaluable, A1 remains negative, protocols and tags are unchanged. New source fitting, source-calibration recordings, protected data, secondary experiments and hardware remain closed. This is one-participant familiar DEV with simulated task feedback, not autonomous or clinical validation. Stop for owner review.

## 2026-12-07: F20 accepted; Amendment 3 proposal only

The owner accepted `03daeebdd9f457459bd4242d8524f39457dda219` as the successful registered A2 primary and froze reset F20 as the decoding foundation. No scientific file, learning-curve point, failed attempt, adverse date, source ledger or milestone tag is changed. `docs/V3_GATE3C_AMENDMENT3_PROTOCOL.md`, `configs/v3/gate3c_amendment3.json`, `docs/V3_GATE3C_AMENDMENT3_GRID.csv` and `docs/protocol_reviews/gate3c_amendment3_freeze.json` propose one self-funded pooled-ten-query primary with unchanged full-neural architecture/objective and exact source coordinates. Noninferiority to F20, absolute accuracy, cost reduction, added value over reset R10 and explicit harmful-transfer guards are conjunctive. Recent/random and budget curves are diagnostics, with one explicitly conditional zero-current probe and no primary-failure rescue. No source, memory-policy or scientific fit and no recording access occurred.

`docs/V3_GATE3C_A3_MATHEMATICS.md` explains unique acquisition identities, data-only historical increments, one source prior, chronology, self-funded histories, numerical solves and limitations. `docs/V3_GATE3C_A3_ADVERSE_DATES.md` derives diagnostics from accepted JSON artifacts without excluding or retuning against any date. Protocol-review directories ending `_gate3c_amendment3`, `_gate3c_amendment3_final` and `_gate3c_amendment3_freeze` preserve superseded/final storage arithmetic and engineering provenance. Final proposed retention bound is 674,410,576 bytes within the 700 MB retained allocation; the study ceiling remains 7,200 CPU-seconds and one GB incremental files, with all prior A2 accounting preserved separately. All protected data, source recordings, validation/evaluation, hardware and external submissions remain closed. Stop for approval before implementation or execution.

## Gate 3C Amendment 3 approved pre-data execution freeze

The owner approved the complete frozen protocol at `6ace784` for implementation and exactly one primary grid execution. `configs/v3/gate3c_a3_execution.json` and `docs/V3_GATE3C_A3_EXECUTION.md` are additive authorization; the proposal/model/grid/thresholds remain byte-preserved. `src/neuroshift/v3/evidence.py` and `benchmarks/neurobench/v3/gate3c_a3*.py` implement strictly earlier self-funded data-only memory, one source prior, acquisition deduplication and independent reconstruction. `docs/V3_GATE3C_A3_IMPLEMENTATION.md` maps the mathematics to code. F20 at `03daeeb` remains accepted; P10 alone determines the primary.

Pre-data evidence is `results/v3/gate3c_a3/20261207T232604Z_predata_engineering`: 306 full local passes/four existing skips, four final authorization/short-history guards and five changed replay/report checks, with exact-freeze CI required before raw access. Metadata-only allocation is below the frozen 674,410,576-byte estimate and 700 MB retained ceiling; all prior evidence is included. No recording, new source fit or scientific memory experiment has started at this freeze. Preserve all future negative transfers and failed attempts; stop for review on any interruption or after the final verdict without selecting a diagnostic alternative.


## 2026-12-07: Gate 3C Amendment 3 completed negative primary

The owner approved frozen proposal `6ace784`. Additive clean implementation freeze `e7b8a3d` passed exact-revision CI 47948607256 before the only primary invocation. `results/v3/gate3c_a3/20261207T235854Z_primary` completed all 55 DEV dates, 53 scored and two registered empty; 1,484 rows preserve the complete grid. All six reset-budget paths reproduced A2 exactly on all 53 scored dates before the next raw read. Raw outputs were committed at `5e8c6c7` before the single analysis at `20261208T001218Z_analysis`, preserved at `f1e9381`.

P10 **failed**: mean future R² 0.112464, median 0.153876, 33/44 positive and angle 63.518878 degrees. It failed absolute accuracy, noninferiority to F20, added value over R10 and harmful-transfer criteria. P10−F20 mean future difference was −0.139862; 24/44 dates lost >0.02 R² against R10, worst −0.522436 on 2017-05-24. Both uncertainty methods and every diagnostic arm/date are retained. Feedback-cost and computational criteria passed, but cannot override the conjunctive primary. No alternative retrieval or budget policy is selected. F20 at `03daeeb` remains accepted.

Independent reconstruction passed 29,298 checks; maximum coefficient/metric differences were 2.6701e-14/5.6577e-13. Chronology, self-funded cap prefixes, acquisition identities and one source prior per solve were verified. No source or protected recording was accessed and no source fit occurred. P10 owns 529 historical/current acquisition identities across the trajectory, 1,664 target-coordinate scalars; with source supervision once, 4,958 versus F20's 6,376 scalars. This is 22.24% total scalar reduction, not 50%, and does not compensate for accuracy failure.

`docs/V3_GATE3C_A3_REPORT.md` links full curves, both CIs, session and adverse-date tables, complete feedback payloads, resources and mathematical/implementation walkthroughs. Final evidence `20261208T005505Z_final_evidence` is artifact-only; a preceding partial reporting export `20261208T005445Z_final_evidence` preserves a CSV alias-column mismatch, repaired without a scientific replay. Recorded solve-update timings exclude shared Gram construction; initialization timings exclude historical matrix accumulation. Full end-to-end update/build latency was not separately retained, and no new benchmark fills that gap. Peak replay RAM was 3,042,754,560 Darwin bytes; it is separate from the file ceiling. Conservative cumulative CPU charge is 3,351.388642/7,200 seconds. All historical artifacts, the failed A2 attempt, adverse cases and tags remain unchanged. Stop for owner review; no further experiment, weighting, forgetting, selective retrieval, protected data, independent validation, hardware or submission.

Postrun engineering: the first full suite preserved 315 passes, four existing skips and one pre-data storage-test isolation failure. The production guard correctly rejected another allocation over completed artifacts. Additive temporary attempt isolation and a regression requiring completed-state rejection preserve every original assertion, frozen source file and resource threshold. See `results/v3/gate3c_a3/20261208T010824Z_postrun_engineering` for the failure, repair, pre-data CI and final checks. No scientific retry or raw access occurred.

## 2026-12-07: historical transferability investigation and synthetic authorization

F20 remains accepted and A3 remains a completed negative primary. Artifact-only scope at4eec242 and results at7de366f precede the owner-approved expansion to literature, mathematics and bounded synthetic testing. `docs/V3_HISTORY_TRANSFERABILITY_REPORT.md` retains all descriptive associations and their noncausal limitations. `docs/NOVELTY_AUDIT.md` identifies established hypothesis-transfer, sparse-expert and betting tools; novelty is not established. `docs/HISTORICAL_TRUST_SYNTHETIC_PROTOCOL.md` and `configs/research/trust_synthetic.json` freeze one synthetic comparison and one primary candidate before execution. No recordings, neural fits, protected data, Amendment4 execution or main merge is authorized.

## 2026-12-07: historical-trust investigation completed, synthetic primary negative

The owner accepted A3 as negative and separately authorized literature, mathematical investigation, bounded synthetic experiments and education. Artifact-only checkpoints4eec242/7de366f precede synthetic freeze647e0b2. One clean execution produced256 decoder cells and384 scalar trajectories; raw results were committed at65b4033 before independent reconstruction. `results/research/historical_trust/20261208T032104Z_synthetic` retains every cell, paid payload and source array. The portfolio gate primary failed: zero history use, exactly reset loss and worse mean loss than established expert controls. No alternative is promoted and no Amendment4 neural protocol is prepared. F20 at03daeeb remains accepted.

Independent audit `20261208T032345Z_independent_audit` passed2,488,640 checks, max error8.1713e-14. Artifact-only challenge `20261208T032752Z_challenge` verifies generated worlds exactly and clarifies remaining scalar metadata. Disagreement-budget field B is nominal, not equal expected feedback across policies; actual costs are disclosed separately, primary unchanged. `20261208T032530Z_synthesis` contains complete comparisons/intervals/scalar failure tables. Primary CPU109.283186 seconds, independent reconstruction74.242873; raw bytes88,755,336 before resources JSON. No new runtime dependency, source neural fit or recording access.

`docs/HISTORICAL_TRUST_REPORT.md` gives the review decision and reproducibility instructions. `NOVELTY_AUDIT.md`, `MATHEMATICAL_FINDINGS.md`, `HISTORICAL_TRUST_SEMANTIC_LIMITS.md`, `LEARNING_GUIDE.md` and `OPEN_QUESTIONS.md` separate established tools, exact assumptions, ten educational concepts and unresolved feedback requirements. Future semantic risk needs an independently justified persistence/drift bridge; retrospective evidence and all-reset safety are insufficient. No novelty, autonomous correction or clinical claim is made. All historical files/tags are checked byte-preserved. Automatic approval review rejected publishing this new proprietary payload to GitHub without explicit authorization. Keep it local pending owner review; remote exact-revision CI remains pending, main unchanged.

Final local evidence: `results/research/historical_trust/20261208T033553Z_final_evidence` retains336 full passes/four existing skips, all quality checks,2336 accepted files byte-preserved,13 scientific freeze hashes and unchanged tags. A missing-local-main verifier assumption and an overly broad whole-archive resource assertion were corrected only in additive reporting; both failures are disclosed. Full historical results occupy2.36GB and are preserved. The combined current-study/A3/test/cache allocation remains below the unchanged one-GB scope, and new artifacts remain below125MB. Final artifact-only challenge `20261208T033553Z_challenge` adds a constant-matrix semantic-anchor witness with zero new fits. No new neural experiment, remote publication or main merge occurred.
