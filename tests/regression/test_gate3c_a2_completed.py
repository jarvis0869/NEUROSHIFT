"""Protect the completed registered A2 pass, fixed panels and independent intervals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/v3/gate3c_a2"
RUN = BASE / "20261207T193634Z_restart_primary"
ANALYSIS = BASE / "20261207T200634Z_restart_analysis"


def test_completed_restart_preserves_configuration_first_date_and_firewall():
    cfg = json.loads((ROOT / "configs/v3/gate3c_amendment2.json").read_text())
    contract = json.loads((ROOT / "configs/v3/gate3c_a2_restart.json").read_text())
    for name, digest in contract["bound_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    assert json.loads((RUN / "status.json").read_text())["status"] == "completed"
    reads = json.loads((RUN / "read_log.json").read_text())
    assert [x["date"] for x in reads] == [cfg["data"]["source_latency_only_date"]] + cfg["data"]["assessment_dates"]
    assert all(x["loaded"] for x in reads)
    assert reads[0]["role"] == "latency" and all(x["role"] == "primary" for x in reads[1:])
    assert len(list(RUN.glob("*.npz"))) == 53 and len(json.loads((RUN / "unevaluable.json").read_text())) == 2
    first = json.loads((RUN / "first_date_reproduction.json").read_text())
    assert first["checks"] == 504 and first["maximum_array_difference"] == 0
    assert first["verified_before_next_recording"] is True
    assert len(json.loads((RUN / "reproduction.json").read_text())) == 53
    assert json.loads((BASE / "20261207T180315Z_primary/status.json").read_text())["status"] == "failed"


def test_registered_pass_and_both_bootstrap_methods_from_saved_rows():
    cfg = json.loads((ROOT / "configs/v3/gate3c_amendment2.json").read_text())
    gate = json.loads((ANALYSIS / "gate.json").read_text())
    rows = {(r["date"], r["arm"]): r for r in json.loads((RUN / "rows.json").read_text())}
    dates = cfg["data"]["future_panel_dates"]
    assert gate["dates"] == dates and len(dates) == 44
    assert gate["whole_dates"] == cfg["data"]["whole_panel_dates"]
    assert gate["status"] == "passed" and gate["primary"] == "F20"
    value = np.array([rows[d, "F20"]["future_r2"] for d in dates])
    np.testing.assert_allclose(value.mean(), gate["absolute"]["F20"]["mean_R2"], rtol=0, atol=1e-12)
    for method in ["iid", "block5"]:
        rng = np.random.default_rng(0)
        n = len(dates)
        if method == "iid":
            index = rng.integers(0, n, size=(10000, n))
        else:
            starts = rng.integers(0, n, size=(10000, (n + 4) // 5))
            index = ((starts[:, :, None] + np.arange(5)) % n).reshape(10000, -1)[:, :n]
        bounds = np.quantile(value[index].mean(1), [0.025, 0.975])
        np.testing.assert_allclose(bounds, gate["absolute"]["F20"][method]["R2_CI"], rtol=0, atol=1e-12)
        assert bounds[0] >= 0.1
        for control in ["F10", "A20", "L20", "Q20"]:
            delta = value - np.array([rows[d, control]["future_r2"] for d in dates])
            interval = np.quantile(delta[index].mean(1), [0.025, 0.975])
            np.testing.assert_allclose(interval, gate["contrasts"][control][method + "_CI"], rtol=0, atol=1e-12)
            assert delta.mean() >= 0.02 and interval[0] > 0
    assert gate["absolute"]["F20"]["mean_R2"] >= 0.2 and gate["absolute"]["F20"]["median_R2"] >= 0.2
    assert gate["absolute"]["F20"]["fraction_positive"] >= 0.8 and gate["absolute"]["F20"]["mean_angle"] <= 60
    audit = json.loads((ANALYSIS / "independent_audit.json").read_text())
    assert audit["status"] == "passed" and audit["total_checks"] == 19824
    assert audit["maximum_R2_difference"] < 1e-8 and audit["maximum_coefficient_difference"] < 1e-8
