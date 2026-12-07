# Reproducing and reviewing the accepted record

Use the [research index](RESEARCH_INDEX.md) and [artifact manifest](ARTIFACT_MANIFEST.md) to identify the exact run before interpreting a number. Historical environment/configuration files and recorded Git revisions are authoritative. Do not treat the latest library environment as an exact reconstruction of an unavailable historical authors' environment.

## Engineering without raw recordings

Install with `python -m pip install -e ".[dev]"`, then run:

```bash
python -m pip check
ruff check .
ruff format --check .
mypy src benchmarks
pytest -q -W error::RuntimeWarning
```

The ordinary suite uses synthetic fixtures and stored artifacts. Four existing skips concern unavailable raw H1 checks and an optional slow synthetic test. GitHub Actions runs the same checks after a clean install and adds an engineering-only synthetic smoke. Such smoke runs are plumbing evidence, not scientific confirmation.

## Gate 3C: reconstruct metrics from stored artifacts

These readers do not fit a neural decoder, open MATLAB recordings, download data or access protected outcomes. Write to a fresh scratch directory outside the tracked result tree. Never overwrite an accepted run or create a second canonical report in the directory scanned by historical regression tests.

```bash
python scripts/gate3c_artifact_audit.py \
  results/v3/gate3c/20261207T015102Z_dev \
  /tmp/neuroshift-gate3c-review-independent
```

That directory must not already exist. The audit independently reconstructs saved profiles, future curves, AUROC, coverage and causal event timing, and regenerates comparison tables/figures. Its full baseline table uses all applicable rows; the primary ten-query verdict uses the narrower eligible date set in the registered summary.

For the primary criteria, use the artifact-analysis API with an explicit fresh output directory:

```python
from pathlib import Path
from benchmarks.neurobench.v3.gate3c_report import analyse

out = Path("/tmp/neuroshift-gate3c-review-primary")
out.mkdir(exist_ok=False)
summary = analyse(Path("results/v3/gate3c/20261207T015102Z_dev"), out)
assert summary["independent_reconstruction"]["passed"]
assert not summary["validation_executed"]
assert not summary["evaluation_executed"]
```

To reconstruct the two additional controls and the corrected bias-only payload ledger:

```python
from pathlib import Path
from scripts.gate3c_control_audit import control_audit

out = Path("/tmp/neuroshift-gate3c-review-controls")
out.mkdir(exist_ok=False)
record = control_audit(Path.cwd(), out)
assert record["all_metrics_match"]
```

These are repeated analyses of accepted artifacts, not independent validation. Regenerated timing fields can differ. Original artifacts remain the cited record. Earlier scalar published-baseline agreement is not a full per-bin reconstruction, and its displacement targets cannot be mixed with the primary unit-direction metrics.

## Raw replay and data firewall

Existing PRI-T DEV data have a frozen 61-file manifest. [The restoration guide](V3_MIGRATION_VERIFICATION.md) gives exact filenames, byte counts, checksums and the durable local directory. The old truncated archive and the recovered complete archive have different full hashes; their matching compressed prefix is documented. Reuse existing data rather than downloading it again.

Raw replay is not part of this publication audit. One-attempt ledgers intentionally prevent casually rerunning accepted stages. A fresh scientific replication needs its own approved execution ledger, exact code/configuration/data hashes and review gate. Do not delete or rename historical runs to defeat these guards.

Never open PRI-T VAL/EVAL/online holdouts, FALCON reserved raw recordings or private evaluation feedback for development. Do not load a mixed authors' result container and filter it only after deserialization. Any future approved baseline comparison must distinguish causal access from privileged geometry/labels and match target conventions before claiming superiority.

## Source and provenance recovery

The [recovery manifest](publication/RECOVERED_FILES.json) records SHA256 values for byte-preserved external evidence. Older delivered reports and failed checks remain archived, with the canonical current report identified separately. Archived `.py.txt` files preserve one-off helper source, including historical paths; they are not supported current drivers. The three unexecuted Gate 2B drafts are not evidence that an experiment ran.

The [accepted-result manifest](publication/ACCEPTED_RESULTS.json) records all 1,088 result blobs through accepted Gate 3C. The publication regression checks their Git identities, retained ancestry, archived evidence hashes and research-index links. No raw dataset, credential, cache or dependency environment is required for those checks.

## Gate 3C Amendment 1 failed primary

The approved primary completed once and failed; secondary panels remain closed. [Execution contract](V3_GATE3C_A1_EXECUTION.md), [report](V3_GATE3C_A1_REPORT.md) and [artifact hashes](V3_GATE3C_A1_ARTIFACTS.json) identify the fixed code and data roles. No raw recording is required for this reconstruction:

```python
from pathlib import Path
from benchmarks.neurobench.v3.gate3c_a1_report import analyse

out = Path("/tmp/neuroshift-a1-independent-review")
out.mkdir(exist_ok=False)
gate = analyse(
    Path("results/v3/gate3c_a1/20261207T153623Z_primary"),
    Path("results/v3/gate3c_a1/20261207T153547Z_source"),
    out,
)
assert gate["status"] == "failed"
assert gate["secondary_authorized"] is False
```

The reader reconstructs learned updates and sufficient-statistic metrics; complete candidate future predictions/targets reconstruct angular error. Fixed references have aggregate-score checks and retained fit coefficients, with the scope limitation stated in the report. Synthetic and stored-artifact checks run with `pytest -q tests/v3/test_gate3c_a1.py tests/regression/test_gate3c_a1_artifacts.py`. Do not delete attempt directories or rerun source/primary: one-attempt guards intentionally reject repeats. A new algorithm, calibration budget, secondary panel or raw replication needs explicit approval.

## Gate 3C Amendment 2 completed restart

The exact approved proposal is `7dd2460`; metadata repair `7b75033`, additive restart freeze `de92230`, raw-result commit `6612822` and independent-analysis commit `ae6a222` preserve chronology. [Report](V3_GATE3C_A2_REPORT.md) and [artifact manifest](V3_GATE3C_A2_ARTIFACTS.json) locate every retained attempt and reporting output. No source fit or raw data is needed to inspect the committed session table, both bootstrap methods, source supervision, cumulative feedback and resource ledgers.

Run `pytest -q tests/regression/test_gate3c_a2_completed.py` for artifact/hash/firewall checks and independent reconstruction of the registered F20 confidence intervals from the saved rows. Full future predictions, per-trial paid label digests, parameter sufficient statistics and shared whole-session score intervals are in the raw-result NPZ files; the committed independent audit reconstructs them without another raw replay. Do not rerun the primary or artifact-analysis entry point without applicable authorization: exclusive markers preserve the one-attempt and approved-restart boundaries. The finalizer is a report-only reader of existing results, with no fit or raw-data loader. Ordinary CI uses synthetic and stored artifacts only.
