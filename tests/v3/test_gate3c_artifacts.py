"""Immutable source freeze, interrupted-run firewall and independent metric checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.neurobench.v3.gate3c_report import analyse, reconstruct, sample_matches

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/v3/gate3c"
SOURCE = RUNS / "20261207T013055Z_source"
PARTIAL = RUNS / "20261207T013844Z_dev"


def test_source_freeze_hashes_and_predeclared_dates():
    cfg = json.loads((ROOT / "configs/v3/gate3c.json").read_text())
    frozen = json.loads((SOURCE / "freeze.json").read_text())
    for key, path in [
        ("config", ROOT / "configs/v3/gate3c.json"),
        ("manifest", ROOT / "configs/v3/dev_data_manifest.json"),
        ("frozen", SOURCE / "frozen.pkl"),
        ("reference", SOURCE / "reference.npz"),
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen[key]
    dates = [v["date"] for v in json.loads((SOURCE / "read_log.json").read_text())]
    assert set(dates) == set(cfg["source_dates"])
    assert not set(cfg["source_dates"]) & set(cfg["development_dates"])
    assert not json.loads((SOURCE / "environment.json").read_text())["git"]["dirty"]


def test_interrupted_development_is_not_promoted_or_retried(tmp_path):
    cfg = json.loads((PARTIAL / "config.json").read_text())
    reads = json.loads((PARTIAL / "read_log.json").read_text())
    rows = json.loads((PARTIAL / "rows_partial.json").read_text())
    dates = sorted({r["date"] for r in rows})
    assert dates == cfg["development_dates"][:35]
    assert [r["date"] for r in reads] == cfg["development_dates"][:36]
    assert all(r["split"] == "DEV" and "2016" <= r["date"] < "2019" for r in reads)
    assert json.loads((PARTIAL / "status.json").read_text())["status"] == "failed"
    assert not (PARTIAL / "rows.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        analyse(PARTIAL, tmp_path)
    for failed in [PARTIAL, RUNS / "20261207T013607Z_dev"]:
        assert json.loads((failed / "status.json").read_text())["status"] == "failed"
    assert json.loads((RUNS / "20261207T013607Z_dev/read_log.json").read_text()) == []
    # The owner later approved one unchanged-model restart; both failed records remain.
    assert 2 <= len(list(RUNS.glob("*_dev"))) <= 3


def test_all_saved_future_curves_reconstruct_independently():
    rows = json.loads((PARTIAL / "rows_partial.json").read_text())
    loaded = {}
    checked = 0
    for row in rows:
        if "coefficients" not in row:
            continue
        date = row["date"]
        if date not in loaded:
            loaded[date] = np.load(PARTIAL / (date + "_trial_stats.npz"))
        s = loaded[date]
        for theta, stored in zip(row["coefficients"], row["curves"], strict=True):
            value = reconstruct(s, np.asarray(theta), np.arange(len(s["ids"])) >= 100)
            if stored is None:
                assert value is None
            else:
                assert value == pytest.approx(stored, abs=1e-9)
            checked += 1
    assert checked > 20000


def test_partial_audit_is_labelled_and_history_verification_passed():
    audit = json.loads(
        (ROOT / "results/v3/gate3c_analysis/20261207T015500Z_partial_audit_v2/independent_audit.json").read_text()
    )
    assert audit["passed"] and audit["partial_run"]
    assert audit["registered_gate_verdict"].startswith("unevaluable")
    assert audit["completed_sessions"] == 35 and audit["recordings_read"] == 36
    assert audit["profiles_reconstructed"] == 4160
    integrity = json.loads((ROOT / "results/v3/takeover/20261207T014500Z_integrity/integrity.json").read_text())
    assert not integrity["modified_or_missing_historical_results"]
    assert integrity["all_data_hashes_match"] and integrity["original_splits_unchanged"]
    assert not integrity["raw_data_tracked"]


def test_empty_json_sample_is_verified_and_corruption_is_detected():
    sample = {"phi": [], "y": [], "theta": np.r_[np.eye(2), np.zeros((1, 2))].tolist(), "squared_error": [0, 0]}
    assert sample_matches(sample)
    sample["squared_error"] = [1, 0]
    assert not sample_matches(sample)


def test_completed_restart_preserves_prefix_and_has_only_registered_access():
    complete = RUNS / "20261207T015102Z_dev"
    assert json.loads((complete / "status.json").read_text())["status"] == "completed"
    rows = json.loads((complete / "rows.json").read_text())
    previous = json.loads((PARTIAL / "rows_partial.json").read_text())
    assert rows[: len(previous)] == previous
    cfg = json.loads((complete / "config.json").read_text())
    reads = json.loads((complete / "read_log.json").read_text())
    assert [r["date"] for r in reads] == cfg["development_dates"]
    assert len(reads) == 55 and len({r["date"] for r in rows}) == 53
    missing = {r["date"] for r in json.loads((complete / "unevaluable_sessions.json").read_text())}
    assert missing == {"2018-04-23", "2018-06-25"}
    assert missing.isdisjoint({r["date"] for r in rows})
    assert not json.loads((complete / "environment.json").read_text())["git"]["dirty"]


def test_complete_future_checkpoints_and_report_denominators():
    complete = RUNS / "20261207T015102Z_dev"
    rows = json.loads((complete / "rows.json").read_text())
    loaded = {}
    for r in rows:
        if "coefficients" not in r:
            continue
        date = r["date"]
        if date not in loaded:
            loaded[date] = np.load(complete / (date + "_trial_stats.npz"))
        s = loaded[date]
        k = min(10, len(r["coefficients"]) - 1)
        value = reconstruct(s, np.asarray(r["coefficients"][k]), np.arange(len(s["ids"])) >= 100)
        stored = r["curves"][k]
        assert (value is None and stored is None) or value == pytest.approx(stored, abs=1e-9)
    reports = [
        p
        for p in (ROOT / "results/v3/gate3c_analysis").glob("*_artifact_analysis/summary.json")
        if (p.parent / "status.json").exists()
        and json.loads((p.parent / "status.json").read_text())["status"] == "completed"
    ]
    assert len(reports) == 1
    summary = json.loads(reports[0].read_text())
    assert summary["independent_reconstruction"]["passed"]
    assert summary["denominators"]["sessions_with_rows"] == 53
    assert summary["denominators"]["sessions_delivering10"] == 52
    assert "2017-08-04" not in summary["denominators"]["primary_diagnostic_dates"]
    assert len(summary["interval_coverage"]) == 52
    assert summary["stop_before_validation"] and not summary["validation_executed"]
    assert not summary["evaluation_executed"]


def test_report_cli_resolves_relative_paths_and_records_failure(monkeypatch, tmp_path):
    import sys

    from benchmarks.neurobench.v3 import gate3c_report

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gate3c_report, "ROOT", tmp_path)
    count = 0

    def directory(root, name):
        nonlocal count
        count += 1
        path = tmp_path / f"analysis{count}"
        path.mkdir()
        return path

    def successful(run, out):
        assert run == tmp_path / "recorded_run"
        return {"criteria": {"synthetic_fixture": False}}

    monkeypatch.setattr(gate3c_report, "new_run_dir", directory)
    monkeypatch.setattr(gate3c_report, "analyse", successful)
    monkeypatch.setattr(sys, "argv", ["report", "recorded_run"])
    gate3c_report.main()
    assert json.loads((tmp_path / "analysis1/status.json").read_text())["status"] == "completed"

    def failed(run, out):
        raise ValueError("synthetic report failure")

    monkeypatch.setattr(gate3c_report, "analyse", failed)
    with pytest.raises(ValueError, match="synthetic report failure"):
        gate3c_report.main()
    assert json.loads((tmp_path / "analysis2/status.json").read_text())["status"] == "failed"
