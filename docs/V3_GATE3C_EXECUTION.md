# Gate 3C execution contract

Owner approval: the takeover instruction explicitly accepts 3A/3B and authorises 3C under `V3_PROTOCOL.md`. The subsequent data-recovery instruction authorises reuse/extraction of the existing archive. The historical protocol's draft status line is preserved; this records its approval and concrete implementation before new fitting. Validation, evaluation, all eleven online holdouts, hardware and external submission remain closed.

## Data and preflight

An existing Dryad ZIP in Downloads contains the complete tarball. Its prefix matches the prior truncated archive's SHA256 exactly; ZIP and gzip checks pass. Only the 61 DEV files are extracted. Their names/sizes agree with the prior audit and their new SHA256 hashes are frozen in `configs/v3/dev_data_manifest.json`. Original `splits.json` is unchanged. The five additional online dates are recorded as holdouts in an additive overlay, without opening their recordings.

The README specifies MATLAB 1-based inclusive trial indices. Some stored intervals extend beyond recording end or cross recording blocks. Such incomplete/ambiguous trials are excluded consistently and logged, rather than shifting endpoints. Format preflight excluded 190 of 36140 original DEV trials. No session is moved between splits. No model was fitted during format preflight.

`configs/v3/gate3c.json` freezes the execution details. The earliest six DEV dates are source: the first three for finite forgetting-factor selection and the next three for uncertainty calibration. The remaining 55 familiar DEV dates are the development replay. These internal roles do not create an independent validation set. This calendar-only allocation was fixed before any new model fitting. The base readout is fit on the earliest half of reference-session blocks. Every target's first block supplies neural calibration only and is excluded from scoring.

## Registered mathematical family

The base features use a causal half-Gaussian, sigma 2 bins, support 4 sigma, reset at recording-block changes. Means come from the prior completed block. Recorded threshold-crossing preprocessing may still contain an unknown RMS-estimation lookahead; downstream causality tests do not resolve it.

The correction has six coefficients: phi=[v_x,v_y,1], output=phi Theta. Identity correction is explicit. RLS retains a 3x3 covariance per output map, with fixed identity-prior strength 1 and forgetting selected from {.99,.999,1} on source only. Each completed queried trial contributes its mean sufficient statistics, so a long trial is not treated as many independent feedback confirmations. The source-calibrated variance factor is frozen before the 55-session replay. Coverage counts bins where both output coordinates are inside their intervals; coordinate-wise coverage is a separate diagnostic. The same joint-bin definition chooses the source factor and tests the 85–95% criterion. RLS covariance measures design information under its model, not semantic correctness; with fixed noise it cannot respond to unrevealed prediction error.

A proposed update stays in shadow until the next queried trial that starts after its creation. That new feedback checks it against both the deployed map and immutable reference before deployment. Harmful deployed corrections can revert to reference; knowledge is not permanently suspended. New feedback still updates the estimator after verification, so a rejected estimate can be revised. Every transition and actual parameter load is recorded.

## Causal feedback and memory controls

All feedback policies have identical opportunities: after each five completed, eligible post-calibration trials, at most 20 queries. Fixed selects the last trial of that completed group; random selects uniformly within it; uncertainty selects the largest expected covariance-trace reduction within it. No policy selects from future trials or uses final session length. Short sessions report missing budget cells. This implements online selection among already completed trials, not a retrospective global top-k schedule. Target contents never enter selection.

A query reveals the selected trial's target-coordinate sequence at that opportunity. The learner derives directions from already recorded cursor positions. Log coordinate scalars, target-change indices, derived labelled bins and time, in addition to query count. Gain-versus-query curves use the same future segment after 100 completed post-calibration trials for every budget. Information-matched analyses use actually attainable query prefixes, never fractional queries or a post-hoc best stopping point.

Memory controls are none/reset, continual, random, carry-all, most-recent and selective. A common library contains verified parameters learned from 10 fixed-schedule queries in each earlier session; its acquisition cost is reported separately from current-session queries. Teacher fits reset per session. Selective retrieves the nearest calibration-block neural key inside a source-frozen radius. Random matches its count/weight but changes the stored parameters. Carry-all pools evidence excluding the common identity prior to avoid counting that prior repeatedly. Continual carries the actual previous posterior and reports its distinct cumulative feedback budget. No target normaliser is carried. All first-block signatures become available only after calibration completes.

Memory probes at 0/5 current queries compare the same historical library. They test actual parameter reuse; earlier triggering alone is insufficient. A bias-only RLS model is a nested simpler recalibration control. No-verification holds the selective prior and fixed query schedule constant. A zero-human-feedback arm uses source-geometry HMM inferred targets, explicitly pseudo-labels.

## Baseline meaning and metrics

The published reproduction script forms displacement targets (`targetPos-cursorPos`), while the approved V3 protocol specifies unit directions. Its stored R2 values are therefore a separate reproduction reference, not directly comparable performance levels. The prior audit rederives scalar agreement on 861 DEV pairs and 40 HMM pairs without rerunning that research.

New comparisons use matching unit-direction targets and bins: no recalibration, prior-block mean, privileged first-block supervised recalibration, recorded velocity direction, and a source-geometry PRI-T-style HMM. The latter uses the published HMM parameter values but only reference-known target geometry and a completed calibration block; it is a causal comparison variant, not another reproduction of the authors' half-block/full-session-geometry procedure. No superiority to the published PRI-T implementation is claimed from this variant. The published settings' overlap with our protected periods remains a caveat.

All six original criteria and thresholds remain unchanged. Report source-held DEV indications separately from independent evidence. The bootstrap pairs sessions sharing one reference and one participant; its 10000 resamples are descriptive, not independent-subject inference. Memory/feedback seeds are averaged within each date. Record failed/unevaluable cells, harm, coverage, negative transfer, uncertainty, actual information budgets and latency. Never count abstention as learning.

The runtime has no LLM, neural network or external agent. No dependency is added. The existing two-CPU-hour/one-GB new-artifact ceiling is enforced, with a 600-second engineering/report reserve. Data recovery reused an existing archive and restored only 262315125 bytes of DEV MAT files, without another tarball or a new environment. Every previous result/tag/history remains immutable. Return for owner review after 3C regardless of development outcomes.

## Approved pre-data invocation retry

The DEV invocation `results/v3/gate3c/20261207T013607Z_dev` failed before loading the frozen pickle or reading any DEV recording: a relative CLI freeze path was passed to an absolute-path provenance check. Its empty read log, traceback and 3.239344 CPU seconds remain immutable. The owner explicitly answered "Approve unchanged-method retry". The repair canonicalizes paths and rejects external freeze paths before creating an attempt. An explicit retry option permits only this single failed, zero-read predecessor; any recording read, result rows, completed predecessor or second retry is rejected. No algorithm, source fit, configuration, metric, threshold or split changed.
