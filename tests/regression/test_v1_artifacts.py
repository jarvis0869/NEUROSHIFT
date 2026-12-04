"""Stored-artifact checks never load raw H1 recordings or rerun the reserved decoder."""

from pathlib import Path

from benchmarks.neurobench.audit_v1 import audit


def test_v1_headline_claims_rederive_from_frozen_artifacts():
    result = audit(Path(__file__).resolve().parents[2])
    assert result["all_checks_pass"], [c for c in result["checks"] if not c["pass"]]
    assert result["v1_tag_object"] == "aa4379bf5568fa72a46b5918585c3c97c4899b5a"
    assert result["v1_commit"] == "243b7cb5bb8c748290de1b06c1411d3a0303d528"
    assert all(d > 0 for d in result["final"]["per_session_gain"].values())
    assert not result["h5"]["passes"]
    assert result["attribution"]["unseen_recall"] == 0
    assert result["attribution"]["unseen_gain_fraction"] == 1
