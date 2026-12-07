# Gate3C review package

Start with [the comprehensive report](V3_GATE3C_REPORT.md). [Migration and restored-data guide](V3_MIGRATION_VERIFICATION.md) provides the exact 61 filenames, durable placement, minimum storage and archive verification. [Mathematical analysis](V3_GATE3C_MATHEMATICS.md) separates task correction from intention interpretation.

The complete 2,279-cell table is `comparison_cells.csv`; it preserves original and independently corrected bias-baseline payload counts separately. `session_comparisons.csv` gives fixed-schedule comparisons. Primary criteria, intervals and eligible dates are in `registered_summary.json`. Independent reconstruction and all control corrections are in their audit JSON files. The frozen config and 61-file hash manifest are included.

`feedback_curves.png` uses the same later segment at every budget on 44 eligible dates. `all_session_calibration_diagnostic.png` shows all 53 stored diagnostics, including one 9-query fallback; registered 10-query calibration uses only 52 dates in the summary.

Final local checks, exact-revision CI, protected-tag verification and original-repository synchronization are recorded in `verification.json`. No validation, evaluation, online-holdout analysis or hardware integration has begun. Owner review is required before the next gate.

Exact final-revision CI passed with204 tests and four existing skips. A nonblocking warning notes older checkout/setup actions targeting Node20, forced by GitHub to Node24. This is retained in the CI log and verification record. CI evidence is stored outside Git so adding the evidence does not change the tested commit.
