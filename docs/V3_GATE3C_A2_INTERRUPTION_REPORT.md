# Gate 3C Amendment 2: interrupted registered attempt

**F20 is unevaluable.** The single registered attempt started at clean implementation `98e26b0bdcd5371d06fc57be8d5528fc7371392a`. The approved source recording 2016-09-26 was read for latency only; 2016-10-12 completed all sixteen new traces and all six budget checkpoints. The attempt then aborted before any remaining DEV date was opened.

The failure is an implementation bug in archival row bookkeeping: an unpacked original row already supplied `label_access`, and the constructor supplied it again as a keyword. Python raised TypeError. The original protocol, source state, mathematical objective, chronology, evaluation bins and numerical thresholds did not cause this failure. The missing driver-level archival-copy test allowed it through the 247-test preflight. This was an avoidable engineering omission.

## Preserved evidence

- Raw failed attempt: `results/v3/gate3c_a2/20261207T180315Z_primary`; original status/traceback, source inference latency, two-entry read log, paid feedback, all first-date predictions/statistics and resource ledger remain immutable.
- Independent partial audit: `results/v3/gate3c_a2/20261207T180704Z_partial_audit`. It passed 384 independent update/metric/payload checks, with maximum R² discrepancy 1.1712852909795402e-14 and coefficient discrepancy 1.5681900222830336e-15. Separate A1 reproduction passed 84 checks, maximum difference 7.105427357601002e-15.
- `PARTIAL_session_comparisons.csv` contains the actual one-date six-budget curves and controls. These are not the registered 44-date future or 52-date whole-session results. No cohort bootstrap or F20 acceptance claim is valid from one date; the required minimum 30 paired dates is unmet.
- Source inference p95 was 0.03550205 ms/bin for 10,000 source bins after 1,000 warmup. This is the frozen initial full-neural map, not hardware certification. Per-query Gram/condition/solve/folding timings and complete label-payload counts are in the first-date diagnostics.

## Concrete repair and stop

Replace the duplicate-key constructor with an explicit dictionary overlay for archival metadata. The learning, evaluation, independent-reader and source modules remain byte-identical to the executed freeze. Add a driver-level synthetic regression that exercises source-latency dispatch, the full primary loop, all four archival metadata rows, final tables, six budget caps and persisted outputs. The same mathematical and causal tests remain in place. No test is bypassed and no dataset is substituted for validation.

The original execution contract and ATTEMPT.json are preserved and continue to block another run. `configs/v3/gate3c_a2_retry_proposed.json` records the exact two-file repair scope and projected storage. It explicitly does **not** authorize a retry. An additive, separately approved restart contract would be required; the original protocol/model/settings must remain unchanged.

No source refit, protected-data access, secondary experiment, retuning or second scientific attempt has occurred. All 54 remaining assessment dates are still unread for A2. The fixed publication checkpoint, accepted A1 negative result and milestone tags remain preserved. NeuroShift's full objective remains unchanged; this interrupted decoding study establishes no new autonomous correction capability.

The one-attempt protocol requires owner approval before an unchanged-method restart. Stop scientific work and return this concrete repair, passing engineering evidence and failed-run provenance for review.
