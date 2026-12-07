"""CI verifies every Gate 2 comparison without downloading raw recordings."""

from benchmarks.neurobench.v2.gate2 import ROOT
from benchmarks.neurobench.v2.gate2_validate import validate


def test_frozen_gate2_artifact_contract():
    result = validate(ROOT / "results/v2/gate2/20261205T021025Z_assessment")
    assert result["all_checks_pass"], [r for r in result["checks"] if not r["passed"]]
    assert result["comparison_rows"] == 346
    assert result["feedback_rows"] == 2430
    assert result["protected_prior_result_files"] == 404
    assert result["max_r2_discrepancy"] < 2e-10
