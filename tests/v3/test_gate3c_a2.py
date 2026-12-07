"""Synthetic-only causal, numerical, isolation and one-attempt A2 invariants."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.neurobench.v3 import gate3c_a2 as runner
from benchmarks.neurobench.v3.gate3c_a1_models import prepare
from benchmarks.neurobench.v3.gate3c_a2_audit import independent
from benchmarks.neurobench.v3.gate3c_a2_eval import ARMS, run_case
from benchmarks.neurobench.v3.gate3c_a2_report import analyse, evaluate
from neuroshift.telemetry.record import write_json
from neuroshift.v3.budgeted import BudgetBroker, RidgePath, StreamingFull, fold, pack, unpack
from neuroshift.v3.data import NeuralRecording, TaskLabels, causal_features
from neuroshift.v3.residual import PaidTrial, TrialRidge

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def frozen():
    with np.load(ROOT / "results/v3/gate3c_a1/20261207T153547Z_source/models.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def case(f, nt=110):
    rng = np.random.default_rng(9)
    cal, length = 36, 6
    n = cal + nt * length
    counts = rng.poisson(2, (n, 192)).astype(float)
    blocks = np.r_[np.zeros(cal), np.ones(n - cal)].astype(int)
    x = causal_features(counts, blocks, f["source_mean"])
    cursor = rng.normal(size=(n, 2))
    target = cursor + 50 * rng.normal(size=(n, 2))
    delta = target - cursor
    y = delta / np.linalg.norm(delta, axis=1)[:, None]
    trials = np.c_[cal + np.arange(nt) * length, cal + (np.arange(nt) + 1) * length]
    neural = NeuralRecording(
        "2016-10-12", counts, cursor, blocks, trials, np.arange(n) * 20, x @ f["w"], np.arange(nt), []
    )
    return prepare(neural, TaskLabels(target, y, np.ones(n, bool), np.ones(nt)), dict(mean=f["source_mean"], w=f["w"]))


def test_folded_and_streaming_equal_canonical_and_no_update_is_source(frozen):
    c = case(frozen)
    coef = frozen["full_source"]
    w, b = fold(coef, frozen)
    expected = c.v + np.c_[(c.x - frozen["mean"]) / frozen["scale"], np.ones(len(c.x))] @ coef
    np.testing.assert_allclose(c.x @ w + b, expected, rtol=0, atol=1e-12)
    stream = StreamingFull(frozen, coef)
    actual = np.array([stream.predict(x, int(k)) for x, k in zip(c.neural.counts, c.neural.blocks, strict=True)])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    path = RidgePath.create(coef, np.full(193, 10.0), float(frozen["noise"]))
    np.testing.assert_allclose(path.coefficient(0, 0), coef, rtol=0, atol=1e-14)


def test_mean_trial_variance_preconditioning_and_old_ten_query_equivalence(frozen):
    rng = np.random.default_rng(2)
    prior = frozen["full_source"]
    path = RidgePath.create(prior, np.full(193, 10.0), float(frozen["noise"]))
    old = TrialRidge(prior, np.full(193, 10.0), float(frozen["noise"]))
    precision = np.eye(193) * 10
    information = 10 * prior
    for i in range(10):
        x = rng.normal(size=(4 + i, 193))
        y = rng.normal(size=(4 + i, 2))
        e = PaidTrial(i, i * 20, i * 20 + len(x) - 1, i * 20 + len(x) - 1, y, np.ones(len(x), bool), 2, 1)
        path.observe(x, e)
        old.observe(x, e, e.available)
        precision += x.T @ x / (len(x) * float(frozen["noise"]))
        information += x.T @ y / (len(x) * float(frozen["noise"]))
        np.testing.assert_allclose(path.snapshots[-1], old.coef, rtol=0, atol=1e-12)
    np.testing.assert_allclose(path.snapshots[-1], np.linalg.solve(precision, information), rtol=0, atol=1e-12)
    assert path.events[-1]["jitter"] == 0
    with pytest.raises(PermissionError):
        path.coefficient(10, path.learner.clock)


def test_packed_statistics_and_complete_synthetic_reconstruction(frozen, tmp_path):
    c = case(frozen)
    rows, a, d = run_case(c, frozen)
    m = np.arange(18, dtype=float).reshape(2, 3, 3)
    m = m + m.swapaxes(-1, -2)
    np.testing.assert_array_equal(unpack(pack(m), 3), m)
    path = tmp_path / "synthetic.npz"
    np.savez_compressed(path, **a)
    result = independent(path, {r["arm"]: r for r in rows}, frozen, d)
    assert result["checks"] > 300 and result["maximum_R2_difference"] < 1e-8
    assert len(rows) == 16 and len(d["feedback"]) == 20
    assert [r["queries"] for r in rows[:6]] == [0, 1, 2, 5, 10, 20]
    assert a["future_prediction"].shape == (60, 6, 2)


def test_prefix_freezing_hidden_labels_and_future_neural_causality(frozen):
    c = case(frozen)
    _, a, d = run_case(c, frozen)
    other = copy.deepcopy(c)
    queried = {e["index"] for e in d["feedback"]}
    for i, (start, end) in enumerate(c.trials):
        if i not in queried:
            other.labels.direction[start:end] *= -1
            other.labels.valid[start:end] = False
    _, b, _ = run_case(other, frozen)
    np.testing.assert_array_equal(a["full_snapshots"], b["full_snapshots"])
    other = copy.deepcopy(c)
    start, end = c.trials[9]
    other.labels.direction[start:end] *= -1
    _, b, _ = run_case(other, frozen)
    np.testing.assert_array_equal(a["future_prediction"][:, 1], b["future_prediction"][:, 1])
    assert not np.array_equal(a["full_snapshots"][-1], b["full_snapshots"][-1])
    other = copy.deepcopy(c)
    cut = int(c.trials[20, 0])
    other.neural.counts[cut:] += 50
    other = prepare(other.neural, other.labels, dict(mean=frozen["source_mean"], w=frozen["w"]))
    _, b, _ = run_case(other, frozen)
    np.testing.assert_array_equal(a["full_snapshots"][:5], b["full_snapshots"][:5])


def test_broker_payload_clock_caps_and_zero_valid_query(frozen):
    c = case(frozen)
    broker = BudgetBroker(c.trials, c.ids, c.labels.direction, c.labels.valid, c.labels.target, c.neural.cursor)
    for index in [-1, 0, 100, 104]:
        with pytest.raises(PermissionError):
            broker.reveal(index, 100000)
    a, b = c.trials[4]
    with pytest.raises(PermissionError):
        broker.reveal(4, int(b - 2))
    event, record, payload = broker.reveal(4, int(b - 1))
    assert record["materialized_label_array_bytes"] == event.y.nbytes + event.valid.nbytes
    assert len(payload["starts"]) * 2 == event.target_scalars
    with pytest.raises(PermissionError):
        broker.reveal(4, int(b - 1))
    model = RidgePath.create(np.zeros((3, 2)), np.ones(3), 0.2)
    empty = PaidTrial(0, 0, 2, 2, np.zeros((3, 2)), np.zeros(3, bool), 2, 1)
    model.observe(np.ones((3, 3)), empty)
    np.testing.assert_array_equal(model.snapshots[0], model.snapshots[1])
    assert len(model.events) == 1 and model.events[0]["count"] == 0


@pytest.mark.parametrize(
    "role,date",
    [
        ("source", "2016-09-26"),
        ("latency", "2016-09-28"),
        ("primary", "2016-10-05"),
        ("primary", "2022-06-08"),
        ("secondary", "2016-10-12"),
    ],
)
def test_role_rejection_precedes_any_filesystem_or_loader(role, date, monkeypatch):
    cfg = json.loads(runner.CONFIG.read_text())
    called = []
    monkeypatch.setattr(runner, "load_dev", lambda *a: called.append(a))
    with pytest.raises(PermissionError):
        runner.load_role(Path("/never/open"), {}, cfg, role, date, [])
    assert not called


def test_hard_limits_and_one_attempt_guard(tmp_path):
    runner.check_limits(2999, 699999999)
    with pytest.raises(TimeoutError):
        runner.check_limits(3001, 0)
    with pytest.raises(OSError):
        runner.check_limits(0, 699999999, 2)
    base = tmp_path / "runs"
    out = base / "synthetic_primary"
    out.mkdir(parents=True)
    runner.claim_attempt(base, out, {"commit": "synthetic"})
    with pytest.raises(FileExistsError):
        runner.claim_attempt(base, out, {"commit": "synthetic"})


@pytest.mark.parametrize("nt", [0, 3, 10])
def test_empty_short_sessions_remain_explicit_and_cannot_gain_future_scores(frozen, nt):
    if nt == 0:
        c = case(frozen, 0)
        assert len(c.trials) == 0
        return
    rows, a, _ = run_case(case(frozen, nt), frozen)
    assert all(r["future_r2"] is None and not r["future_eligible"] for r in rows)
    assert a["future_prediction"].shape == (0, 6, 2)


def test_primary_floor_and_panel_cannot_be_rescued_by_diagnostic_budget():
    cfg = copy.deepcopy(json.loads(runner.CONFIG.read_text()))
    dates = cfg["data"]["future_panel_dates"][:31]
    cfg["data"].update(assessment_dates=dates, future_panel_dates=dates, whole_panel_dates=dates)
    rows = []
    for date in dates:
        for arm in ARMS + ["H01", "H07", "H12", "H13"]:
            score = 0.1 if arm == "F20" else -0.2
            rows.append(
                dict(
                    date=date,
                    arm=arm,
                    queries=20,
                    future_eligible=True,
                    future_r2=score,
                    future_angle=50.0,
                    prequential_r2=score,
                )
            )
    gate = evaluate(rows, cfg, {"p95_ms": 0.1})
    assert gate["status"] == "failed" and all(x["passed"] for x in gate["contrasts"].values())
    assert evaluate(rows[20:], cfg, {"p95_ms": 0.1})["status"] == "unevaluable"


def test_artifact_report_path_on_synthetic_only(frozen, tmp_path, monkeypatch):
    from benchmarks.neurobench.v3 import gate3c_a2_report as report

    c = case(frozen)
    rows, arrays, diagnostic = run_case(c, frozen)
    run = tmp_path / "synthetic_primary"
    out = tmp_path / "analysis"
    run.mkdir()
    out.mkdir()
    np.savez_compressed(run / (c.neural.date + ".npz"), **arrays)
    write_json(run / (c.neural.date + "_diagnostics.json"), diagnostic)
    write_json(run / "rows.json", rows)
    write_json(run / "status.json", dict(status="completed"))
    write_json(run / "latency.json", dict(p95_ms=0.1))
    cfg = copy.deepcopy(json.loads(runner.CONFIG.read_text()))
    cfg["data"].update(
        assessment_dates=[c.neural.date], future_panel_dates=[c.neural.date], whole_panel_dates=[c.neural.date]
    )
    config = tmp_path / "config.json"
    write_json(config, cfg)
    monkeypatch.setattr(report, "CONFIG", config)
    assert analyse(run, out)["status"] == "unevaluable"
    assert json.loads((out / "independent_audit.json").read_text())["status"] == "passed"
