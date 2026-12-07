"""Protect the completed, failed primary hypothesis and its causal provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.neurobench.v3.gate3c_a1_report import independent

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/v3/gate3c_a1/20261207T153547Z_source"
PRIMARY = ROOT / "results/v3/gate3c_a1/20261207T153623Z_primary"
ANALYSIS = ROOT / "results/v3/gate3c_a1/20261207T154133Z_analysis"


def test_frozen_code_and_input_roles_survived_actual_execution():
    contract = json.loads((ROOT / "configs/v3/gate3c_a1_execution.json").read_text())
    for rel, expected in contract["bound_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    cfg = json.loads((ROOT / "configs/v3/gate3c_amendment1.json").read_text())
    for folder, key in [(SOURCE, "source_fit_dates"), (PRIMARY, "assessment_dates")]:
        log = json.loads((folder / "read_log.json").read_text())
        assert [r["date"] for r in log] == cfg["data"][key]
        assert all(r["loaded"] for r in log)
        assert json.loads((folder / "status.json").read_text())["secondary_executed"] is False
    assert contract["secondary_approved"] is False
    assert len(list(PRIMARY.glob("*.npz"))) == 53
    assert len(json.loads((PRIMARY / "unevaluable.json").read_text())) == 2
    assert json.loads((ANALYSIS / "gate.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("date", ["2016-10-12", "2018-11-28", "2018-12-19"])
def test_independent_updates_and_metrics_on_first_outlier_last_dates(date):
    rows = {r["arm"]: r for r in json.loads((PRIMARY / "rows.json").read_text()) if r["date"] == date}
    with np.load(SOURCE / "models.npz", allow_pickle=False) as f:
        frozen = {k: f[k] for k in f.files}
    result = independent(PRIMARY / (date + ".npz"), rows, frozen)
    assert result["maximum_R2_difference"] < 1e-10
    assert result["checks"] > 50


def test_committed_scientific_blobs_not_silently_changed():
    def tree(rev):
        text = subprocess.check_output(["git", "ls-tree", "-r", rev, "results/v3/gate3c_a1"], cwd=ROOT, text=True)
        return {line.split("\t")[1]: line.split("\t")[0].split()[2] for line in text.splitlines()}

    original, current = tree("1fb2680f182dff66d938a5a5a2b2ff5209607180"), tree("HEAD")
    assert all(current.get(path) == blob for path, blob in original.items())
