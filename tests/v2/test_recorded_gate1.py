"""Gate 1 regression uses committed predictions only, never raw reserved data."""

from benchmarks.neurobench.v2.validate import validate


def test_recorded_gate1_coverage_provenance_and_metrics():
    result = validate()
    assert result["all_checks_pass"], [c for c in result["checks"] if not c["pass"]]
