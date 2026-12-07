"""Synthetic-only primary invariants; never opens a PRI-T recording."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import r2_score

from benchmarks.neurobench.v3.gate3c_a1 import load_role
from benchmarks.neurobench.v3.gate3c_a1_eval import run_case
from benchmarks.neurobench.v3.gate3c_a1_models import fit_source, prepare, projections
from benchmarks.neurobench.v3.gate3c_a1_report import evaluate, independent
from neuroshift.v3.data import NeuralRecording, TaskLabels, causal_features
from neuroshift.v3.learning import AffineRLS
from neuroshift.v3.residual import (
    IDENTITY,
    PaidTrial,
    PrimaryBroker,
    StreamingResidual,
    TrialRidge,
    design,
    neural_projection,
    solve_spd,
)

ROOT = Path(__file__).resolve().parents[2]


def case(seed=0):
    rng = np.random.default_rng(seed)
    length, calibration, count = 8, 48, 135
    bins = calibration + length * count
    counts = rng.poisson(2, (bins, 192)).astype(float)
    blocks = np.r_[np.zeros(calibration), np.ones(bins - calibration)].astype(int)
    trials = np.c_[calibration + np.arange(count) * length, calibration + (np.arange(count) + 1) * length]
    cursor = rng.normal(size=(bins, 2))
    reference = dict(
        mean=np.ones(192) * 2,
        w=rng.normal(size=(192, 2)) * 0.05,
        noise=np.array(0.2),
        grid=np.array([[0.0, 0.0], [50.0, 0.0], [0.0, 50.0], [50.0, 50.0]]),
    )
    x = causal_features(counts, blocks, reference["mean"])
    y = x @ reference["w"] + rng.normal(size=(bins, 2)) * 0.1
    y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    target = cursor + 50 * y
    labels = TaskLabels(target, y, np.ones(bins, bool), np.ones(count))
    neural = NeuralRecording(
        "synthetic", counts, cursor, blocks, trials, np.arange(bins) * 20, x @ reference["w"], np.arange(count), []
    )
    return prepare(neural, labels, reference), reference


@pytest.fixture(scope="module")
def source():
    ref = case()[1]
    cases = [prepare(case(seed)[0].neural, case(seed)[0].labels, ref) for seed in range(3)]
    frozen, _ = fit_source(cases, ref)
    return cases[0], ref, frozen


def test_nested_B_zero_equals_original_and_is_not_posthoc_zeroing():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(24, 2))
    phi = design(v)
    z = v + rng.normal(size=v.shape) * 0.2
    y = np.c_[v[:, 0] + z[:, 0], v[:, 1] - z[:, 1]]
    new = TrialRidge(IDENTITY, np.ones(3), 0.2)
    old = AffineRLS(noise=0.2)
    joint = TrialRidge(np.r_[IDENTITY, np.zeros((2, 2))], np.array([1, 1, 1, 10, 10]), 0.2)
    for i in range(3):
        a, b = i * 8, (i + 1) * 8
        e = PaidTrial(i, a, b - 1, b - 1, y[a:b], np.ones(8, bool), 2, 1)
        new.observe(phi[a:b], e, b - 1)
        old.observe(phi[a:b].T @ phi[a:b], phi[a:b].T @ y[a:b], 8)
        joint.observe(np.c_[phi[a:b], z[a:b]], e, b - 1)
    np.testing.assert_allclose(new.coef, old.coefficients, atol=1e-12)
    assert np.linalg.norm(joint.coef[:3] - new.coef) > 0.01
    batch = np.linalg.solve(np.eye(3) + phi.T @ phi / (8 * 0.2), IDENTITY + phi.T @ y / (8 * 0.2))
    np.testing.assert_allclose(new.coef, batch, atol=1e-12)


def test_preconditioning_and_rank_deficient_data_preserve_original_objective():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 5)) * np.array([1, 1e2, 1e-2, 1, 1])
    x[:, 4] = x[:, 3]
    precision = np.diag([1, 1, 1, 10, 10]) + x.T @ x
    eta = rng.normal(size=(5, 2))
    actual, diagnostic = solve_spd(precision, eta)
    np.testing.assert_allclose(actual, np.linalg.solve(precision, eta), rtol=1e-11, atol=1e-11)
    assert diagnostic["relative_residual"] < 1e-8 and diagnostic["jitter"] == 0
    for matrix in [np.diag([-1.0, 1.0]), np.diag([1.0, 1e13]), np.full((2, 2), np.nan)]:
        with pytest.raises(FloatingPointError):
            solve_spd(matrix, np.eye(2))


def test_projection_has_frozen_nullspace_and_source_labels_cannot_choose_axes(source):
    c, ref, f = source
    proj, _ = projections(f)
    p, scale = neural_projection(f["mean"], np.eye(192), ref["w"])
    # A residual-direction perturbation can change z while preserving the original output.
    h = scale * (p.matrix[:, 0] * scale)
    np.testing.assert_allclose(h @ ref["w"], 0, atol=1e-10)
    assert np.linalg.norm(h @ p.matrix) > 0
    changed = copy.deepcopy(c)
    changed.labels.direction *= -1
    other, _ = fit_source([changed, changed, changed], ref)
    # Compare two equal-weight instances of identical neural observations with opposite labels.
    same, _ = fit_source([c, c, c], ref)
    np.testing.assert_array_equal(other["matrix"], same["matrix"])
    np.testing.assert_array_equal(other["scale"], same["scale"])
    assert np.linalg.norm(other["bs"] - same["bs"]) > 0
    assert np.isfinite(proj.transform(c.x)).all()


def test_streaming_matches_causal_batch_and_future_perturbations(source):
    c, ref, f = source
    p, _ = projections(f)
    m = np.r_[IDENTITY, f["bs"]]
    stream = StreamingResidual(f["w"], f["source_mean"], p, m)
    actual = np.array(
        [stream.step_residual(x, int(block)) for x, block in zip(c.neural.counts, c.neural.blocks, strict=True)]
    )
    expected = design(c.v, p.transform(c.x)) @ m
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    future = c.neural.counts.copy()
    future[80:] += 100
    x2 = causal_features(future, c.neural.blocks, ref["mean"])
    np.testing.assert_array_equal(x2[:80], c.x[:80])


def test_role_firewall_rejects_before_loader_or_filesystem(monkeypatch):
    cfg = json.loads((ROOT / "configs/v3/gate3c_amendment1.json").read_text())
    called = []
    monkeypatch.setattr("benchmarks.neurobench.v3.gate3c_a1.load_dev", lambda *args: called.append(args))
    for stage, date in [
        ("source", "2016-10-05"),
        ("source", "2019-01-01"),
        ("primary", "2016-09-26"),
        ("primary", "2022-06-08"),
        ("secondary", "2016-10-12"),
    ]:
        with pytest.raises(PermissionError):
            load_role(Path("/must/not/be/opened"), {}, cfg, stage, date, [])
    assert called == []


def test_paid_feedback_schedule_payload_and_same_bin_guard(source):
    c, _, _ = source
    broker = PrimaryBroker(c.trials, c.ids, c.labels.direction, c.labels.valid, c.labels.target)
    for i in [-1, 0, 50, 54]:
        with pytest.raises(PermissionError):
            broker.reveal(i, 10000)
    a, b = c.trials[4]
    with pytest.raises(PermissionError):
        broker.reveal(4, int(b - 2))
    e = broker.reveal(4, int(b - 1))
    actual_changes = 1 + int(np.any(np.diff(c.labels.target[a:b], axis=0) != 0, axis=1).sum())
    assert e.target_scalars == 2 * actual_changes and e.target_change_indices == actual_changes
    model = TrialRidge(IDENTITY, np.ones(3), 0.2)
    model.observe(design(c.v[a:b]), e, e.available)
    with pytest.raises(PermissionError):
        model.predict(design(c.v[a:b]), e.available)
    with pytest.raises(PermissionError):
        broker.reveal(4, int(b - 1))


def test_primary_hidden_targets_validity_and_future_counts_do_not_change_prefix(source):
    c, ref, f = source
    rows, arrays, diagnostics = run_case(c, f)
    changed = copy.deepcopy(c)
    queried = set(diagnostics["query_ids"])
    for trial_id, (a, b) in zip(c.ids, c.trials, strict=True):
        if trial_id not in queried:
            changed.labels.direction[a:b] *= -1
            changed.labels.valid[a:b] = False
            changed.labels.target[a:b] += 100
    _, other, d2 = run_case(changed, f)
    assert diagnostics["query_ids"] == d2["query_ids"]
    np.testing.assert_array_equal(arrays["P01_snapshots"], other["P01_snapshots"])
    changed = copy.deepcopy(c)
    cutoff = c.trials[20, 0]
    changed.neural.counts[cutoff:] += 50
    changed = prepare(changed.neural, changed.labels, ref)
    _, other, _ = run_case(changed, f)
    np.testing.assert_array_equal(arrays["P01_snapshots"][:5], other["P01_snapshots"][:5])
    assert all(r["future_eligible"] for r in rows.values())


def test_independent_reconstruction_and_actual_future_masks(source, tmp_path):
    c, _, f = source
    rows, arrays, diagnostics = run_case(c, f)
    path = tmp_path / "synthetic.npz"
    np.savez_compressed(path, **arrays)
    audit = independent(path, rows, f)
    assert audit["checks"] > 50 and audit["maximum_R2_difference"] < 1e-10
    y, pred = arrays["candidate_future_y"], arrays["candidate_future_prediction"]
    assert abs(r2_score(y, pred) - rows["P01"]["future_r2"]) < 1e-12
    assert len(diagnostics["feedback"]) == 10
    assert all(e["index"] == i * 5 + 4 for i, e in enumerate(diagnostics["feedback"]))


def test_primary_cannot_pass_on_relative_improvement_alone_or_too_few_dates():
    cfg = json.loads((ROOT / "configs/v3/gate3c_amendment1.json").read_text())
    dates = cfg["data"]["assessment_dates"][:31]
    rows = []
    for date in dates:
        for i in range(1, 15):
            rows.append(
                dict(
                    date=date,
                    arm=f"P{i:02}",
                    queries=10 if i <= 4 or i == 7 else 0,
                    future_eligible=True,
                    future_r2=0.1 if i == 1 else -0.2,
                    future_angle=55.0,
                    prequential_r2=0.1,
                )
            )
    gate = evaluate(rows, cfg, {"p95_ms": 0.1})
    assert gate["status"] == "failed" and not gate["absolute"]["P01"]["passed"]
    assert all(g["passed"] for g in gate["contrasts"].values())
    assert evaluate(rows[: 14 * 10], cfg, {"p95_ms": 0.1})["status"] == "unevaluable"


def test_source_primary_end_to_end_on_synthetic_loader_only(source, tmp_path, monkeypatch):
    import subprocess

    from benchmarks.neurobench.v3 import gate3c_a1 as runner

    c, ref, _ = source
    cfg = json.loads((ROOT / "configs/v3/gate3c_amendment1.json").read_text())
    cfg["data"]["assessment_dates"] = ["2016-10-12"]
    fake_root = tmp_path / "repo"
    reference = fake_root / "results/v3/gate3c/20261207T013055Z_source"
    reference.mkdir(parents=True)
    np.savez_compressed(reference / "reference.npz", **ref, fit_stop=np.array(100))
    contract = fake_root / "contract.json"
    contract.write_text("{}")
    monkeypatch.setattr(runner, "ROOT", fake_root)
    monkeypatch.setattr(runner, "BASE", fake_root / "results/v3/gate3c_a1")
    monkeypatch.setattr(runner, "CONTRACT", contract)
    monkeypatch.setattr(runner, "latency", lambda *args: {"p95_ms": 0.01})
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    loaded = []

    def fake_load(root, manifest, date):
        loaded.append(date)
        n = copy.deepcopy(c.neural)
        n.date = date
        return n, copy.deepcopy(c.labels)

    monkeypatch.setattr(runner, "load_dev", fake_load)

    class FakeBudget:
        def check(self, prospective_bytes=0):
            assert prospective_bytes < 400000000

    src, out = runner.BASE / "synthetic_source", runner.BASE / "synthetic_primary"
    src.mkdir(parents=True)
    out.mkdir()
    reads = []
    runner.source(cfg, Path("/synthetic-only"), {}, src, FakeBudget(), reads)
    (src / "status.json").write_text(json.dumps({"status": "completed"}))
    runner.primary(cfg, Path("/synthetic-only"), {}, src, out, FakeBudget(), reads)
    rows = json.loads((out / "rows.json").read_text())
    assert len(rows) == 14 and all(row["date"] == "2016-10-12" for row in rows)
    assert loaded == cfg["data"]["source_fit_dates"] + ["2016-10-12"]
    with np.load(src / "models.npz") as f:
        frozen = {k: f[k] for k in f.files}
    audit = independent(out / "2016-10-12.npz", {row["arm"]: row for row in rows}, frozen)
    assert audit["checks"] > 50
