"""Restart authorization, cumulative limits and first-date-before-next-read guards."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from benchmarks.neurobench.v3 import gate3c_a2 as original
from benchmarks.neurobench.v3 import gate3c_a2_restart as restart

ROOT = Path(__file__).resolve().parents[2]
CASE = runpy.run_path(str(ROOT / "tests/v3/test_gate3c_a2.py"))["case"]


@pytest.fixture(scope="module")
def frozen():
    with np.load(ROOT / "results/v3/gate3c_a1/20261207T153547Z_source/models.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def test_first_date_reproduction_all_arrays_and_rows_and_failure(tmp_path):
    old = restart.FAILED
    for suffix in [".npz", "_rows.json"]:
        source = old / (restart.FIRST + suffix)
        dest = tmp_path / (restart.FIRST + suffix)
        if suffix == ".npz":
            dest.symlink_to(source)
        else:
            dest.write_bytes(source.read_bytes())
    result = restart.first_date_reproduction(tmp_path)
    assert result["status"] == "passed" and result["maximum_array_difference"] == 0 and result["checks"] > 100
    rows = json.loads((tmp_path / (restart.FIRST + "_rows.json")).read_text())
    rows[0]["future_r2"] += 1e-4
    (tmp_path / (restart.FIRST + "_rows.json")).write_text(json.dumps(rows))
    with pytest.raises(AssertionError):
        restart.first_date_reproduction(tmp_path)


def test_restart_marker_preserves_original_and_cannot_be_reused(tmp_path):
    base = tmp_path / "base"
    out = base / "synthetic_restart_primary"
    out.mkdir(parents=True)
    with pytest.raises(PermissionError):
        restart.claim_restart(base, out, {"commit": "synthetic"})
    marker = base / "ATTEMPT.json"
    marker.write_text('{"attempt":1}')
    restart.claim_restart(base, out, {"commit": "synthetic"})
    assert marker.read_text() == '{"attempt":1}'
    with pytest.raises(FileExistsError):
        restart.claim_restart(base, out, {"commit": "synthetic"})


def test_budget_includes_previous_primary_cpu_and_files(tmp_path, monkeypatch):
    monkeypatch.setattr(restart, "BASE", tmp_path)
    prior = {"primary_cpu_seconds": 5.209678, "analysis_cpu_seconds": 0.80197, "engineering_charge": 1600}
    budget = restart.RestartBudget(tmp_path, prior, install_timer=False)
    monkeypatch.setattr(original, "cpu", lambda: 2995.0)
    with pytest.raises(TimeoutError):
        budget.check()
    assert budget.record()["cumulative_primary_cpu_seconds"] == 3000.209678
    monkeypatch.setattr(original, "cpu", lambda: 1.0)
    with pytest.raises(OSError):
        budget.check(700000001)


@pytest.mark.parametrize("fail", [False, True])
def test_original_loop_verifies_first_date_before_next_load(frozen, tmp_path, monkeypatch, fail):
    c = CASE(frozen)
    cfg = copy.deepcopy(json.loads(original.CONFIG.read_text()))
    dates = ["2016-10-12", "2016-10-13"]
    cfg["data"].update(assessment_dates=dates, future_panel_dates=dates, whole_panel_dates=dates)
    calls = []

    def load(root, manifest, config, role, date, reads):
        calls.append(("load", role, date))
        n = copy.deepcopy(c.neural)
        n.date = date
        return n, copy.deepcopy(c.labels)

    def verify(out):
        calls.append(("verify", restart.FIRST))
        assert (out / "rows.json").exists()
        if fail:
            raise AssertionError("synthetic first-date mismatch")
        return {"status": "passed", "synthetic": True}

    monkeypatch.setattr(original, "load_role", load)
    monkeypatch.setattr(original, "latency", lambda *args: {"p95_ms": 0.01, "synthetic": True})
    monkeypatch.setattr(original, "reproduce", lambda *args: {"status": "synthetic_prior_comparison"})
    monkeypatch.setattr(restart, "first_date_reproduction", verify)
    monkeypatch.setattr(restart, "BASE", tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    budget = restart.RestartBudget(
        out,
        dict(primary_cpu_seconds=5.209678, analysis_cpu_seconds=0.80197, engineering_charge=1600),
        install_timer=False,
    )
    if fail:
        with pytest.raises(AssertionError):
            original.primary(cfg, Path("/synthetic-only"), {}, frozen, out, budget, [])
        assert ("load", "primary", dates[1]) not in calls
        assert not budget.first_verified
    else:
        original.primary(cfg, Path("/synthetic-only"), {}, frozen, out, budget, [])
        assert calls.index(("verify", dates[0])) < calls.index(("load", "primary", dates[1]))
        assert budget.first_verified and len(json.loads((out / "rows.json").read_text())) == 40
