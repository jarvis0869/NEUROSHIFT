# Gate 3C Amendment 1 approved primary execution

The owner explicitly approved: "Implement and execute the frozen primary protocol at 8c4093d on experimental/v2 within the stated budget. Preserve all results and stopping rules. Stop for my review before any secondary experiments or protected-data access."

The proposal remains an immutable review snapshot. This additive contract, `configs/v3/gate3c_a1_execution.json`, records approval only for one source stage and one primary stage. No secondary implementation or execution is authorized. Main and all tags remain unchanged; experimental/v2 includes publication checkpoint bd234e5.

The execution contract binds all proposal hashes, implementation/tests, the existing input manifest, exact permitted files, fixed settings and seeds. Only the three source-fit dates can be opened during source. Only the 55 assessment dates can be opened during primary. The three source-calibration dates remain closed in this amendment phase. VAL, EVAL, all online holdouts and FALCON raw/private feedback are rejected before filesystem access. The accepted reference NPZ is reused; its later-source pickle is never deserialized.

No method, rank, penalty, stopping threshold or dataset split is selected on assessment. New modules implement the prescribed feature projection, residual/affine/full-ridge controls, same ten paid queries, isolated privileged references and independent artifact reconstruction. Unregularized historical OLS/HMM references retain their original SVD solve. Positive-definite conditioning limits apply to the new penalized systems; historical retained-spectrum diagnostics are reported rather than silently replacing these controls with ridge.

All code/configuration/input hashes and tests must be committed before source. The serialized source projection/prior audit and latency check must pass, and their exact artifacts must be committed before primary. There is no retry flag. Any failed or exhausted stage is preserved and stops; a new attempt requires owner approval.

Source plus primary are limited to 3,000 CPU seconds, analysis to 1,000, with 1,600 charged/reserved for engineering. Secondary allocations remain locked. The global ceiling is 7,200 CPU seconds and 1,000,000,000 new scratch/artifact bytes; retained scientific artifacts have a conservative 400,000,000-byte guard and no projection cache is written. Numerical libraries use one thread. CPU, failed attempts, commands, environment and artifacts are retained. No dependency or dataset is downloaded.

Run commands from the committed checkout with the existing environment and one numerical thread:

```bash
python -m benchmarks.neurobench.v3.gate3c_a1 --stage source --data-root /Users/pingashvohra/code/NeuroShift/data/raw/prit/restored_dev
# Commit the completed source artifacts, then use their exact absolute directory:
python -m benchmarks.neurobench.v3.gate3c_a1 --stage primary --source SOURCE_DIRECTORY --data-root /Users/pingashvohra/code/NeuroShift/data/raw/prit/restored_dev
python -m benchmarks.neurobench.v3.gate3c_a1_report --run PRIMARY_DIRECTORY --source SOURCE_DIRECTORY
```

Existing and new synthetic tests cover exact constrained B=0 nesting, batch equivalence, coordinate-consistent preconditioning, rank-deficient penalized systems, streaming causality, hidden-label/mask isolation, payload and timing guards, phase allowlists, and a complete synthetic source/primary/artifact-audit path. Older memory and prospective-verifier invariants remain tested without implementing a secondary stage. All implementation failures found before data access are preserved as engineering evidence.

Source diagnostics expose a calibrated task surrogate only, not human-intention correctness. Primary failure or success both return to owner review. No independent validation, closed-loop claim, clinical claim, secondary experiment or hardware work is authorized by this contract.

## Final environment verification

The actual scientific commands explicitly set `PYTHONPATH=src:.` and one numerical thread. A later auxiliary test invocation without that setting selected an old editable checkout and failed before collection. Reinstalling this local project with its declared isolated build backend (`pip install --no-deps -e .`) repaired the editable path without changing runtime dependencies; eight installed-project checks then passed. This packaging repair did not repeat a scientific stage or modify any bound model/configuration file. Both failed and successful engineering records are retained.
