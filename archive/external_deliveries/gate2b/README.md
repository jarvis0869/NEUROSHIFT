# Gate 2B approval package

The proposed protocol is committed on `experimental/v2` at `73ead37a70fc3b47a1a7d2bed242a277c3daaa89`, pushed, and fast-forwarded into the requested local checkout. No new scientific experiment or dataset acquisition was performed.

- `V2_GATE2B_PROTOCOL.md`: root-cause review, utility/identifiability mathematics, causal information boundaries, sequential A/B/C hypotheses, finite models/baselines, numerical gates and budget.
- `V2_GATE2B_DATASET_REVIEW.md`: original publications and provider metadata, with licences, storage, participants, annotations and unresolved access/causality limitations.
- `delivery_verification.json`: final revision, matching document hashes, preserved historical results and exact CI evidence.
- `verification.json`, `engineering_checks.json`, `pytest.log`: pre-commit review and existing engineering checks. Their baseline revision precedes the documentation commits; no scientific implementation changed.
- `ci.json`: successful exact-final-revision GitHub Actions run, including installation, dependencies, lint, format, types, tests and synthetic smoke.

The source report and all 745 historical result files remain unchanged, as do protected milestone tags. Existing local checks passed 156 tests; stored Gate2 revalidation passed 8312 checks. New protocol thresholds are proposals, not results. The review evidence lives under `results/v2/gate2b_protocol_review/20261205T035349Z_review` in the repository.

Gate2B A/B/C execution awaits explicit owner approval of the protocol. A failing or unevaluable internal gate stops the next experiment. Gate3, new datasets, broader algorithms and hardware remain outside this approval package.
