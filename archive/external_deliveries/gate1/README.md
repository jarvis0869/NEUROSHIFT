# Gate 1 delivery

The Gate 1 experiment and all unsuccessful/superseded attempts are committed on `experimental/v2`. No Gate 2 research has begun.

- `GATE1_REPORT.md`: complete session-level results, uncertainty, harm, failures, limitations and next-gate recommendation.
- `headroom.csv` and `metrics.json`: all 198 comparisons, including unavailable cells, per-axis metrics and block-size sensitivity.
- `IDENTIFIABILITY.md`: mathematical assumptions, counterexamples, sufficient identifying constraints and minimum feedback requirements.
- `GATE2_RECOMMENDATION.md`: proposed bounded output correction, semantic verification, required reference repair and falsifiable criteria, all awaiting approval.
- `evidence.json`, `artifact_validation.json`, `verification.json` and `tests.xml`: machine-checkable local verification and resource accounting.
- `ci.json` and `delivery.json`: exact pushed revision, CI result and delivery hashes.

## Reproducible artifacts

[Committed Gate 1 artifacts](https://github.com/jarvis0869/NEUROSHIFT/tree/1a1c15435b65876ab170f6b9eedba9bf975b51dd/results/v2) include the committed configuration, allowed data hashes, source and calibration models, predictions, labels, split masks, optimizer status, environment, failed run and both derived reports. Raw NWB data are not duplicated or committed.

From a checkout of this revision with the declared development dependencies installed:

```sh
python -m benchmarks.neurobench.v2.validate
pytest -q -W error::RuntimeWarning
ruff check .
ruff format --check .
mypy src benchmarks
pip check
```

Artifact validation and its regression test do not require NWB data. The local full suite additionally checked only held-in-calib raw files. CI skips raw-data tests when those files are absent. No dataset acquisition command is needed to verify the stored results.

The full scientific run is implemented in `benchmarks.neurobench.v2.gate1`; it requires exactly the allowlisted local S0–S5 files and verifies their committed hashes before loading. The saved research revision is `bf39aa8a61d161685163bb81b6fd14677ea70c0a`; later scientific-model and configuration files are unchanged. The final driver additionally handles nested local extraction paths. No model was refitted for that portability change.

The first interrupted run and both analyses remain preserved. The recorded CPU ledger includes both raw attempts, both analyses and final verification; earlier incremental engineering checks are disclosed separately rather than assigned invented CPU measurements.
