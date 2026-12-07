"""Gate3C synthetic algebra, causal access and independent reconstruction tests."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import r2_score

from benchmarks.neurobench.v3.gate3c_models import (
    Prepared,
    bias_statistics,
    detailed_metrics,
    hmm_pseudolabels,
    profile_score,
)
from neuroshift.v3.data import causal_features, load_dev
from neuroshift.v3.learning import IDENTITY, AffineRLS, Evidence, Feedback, VerifiedLearner, choose_memory
from neuroshift.v3.replay import FeedbackBroker, replay_trials, trial_statistics


def synthetic(n_trials=140, length=12):
    rng = np.random.default_rng(4)
    velocity = rng.normal(size=(n_trials * length, 2)) * 0.3
    phi = np.c_[velocity, np.ones(len(velocity))]
    theta = np.array([[1.2, 0.3], [-0.1, 0.8], [0.2, -0.15]])
    labels = phi @ theta
    valid = np.ones(len(labels), bool)
    trials = np.c_[np.arange(n_trials) * length, (np.arange(n_trials) + 1) * length]
    stat = trial_statistics(velocity, labels, valid, np.tile([1.0, 2.0], (len(labels), 1)), trials, np.arange(n_trials))
    return velocity, labels, stat, trials, valid


def test_rls_equals_mean_normalized_batch_and_parameter_learning():
    v, y, s, _, _ = synthetic()
    model = AffineRLS(noise=0.2)
    for i in range(10):
        model.observe(s.xx[i], s.xy[i], int(s.count[i]))
    precision = np.eye(3) + sum(s.xx[i] / (s.count[i] * 0.2) for i in range(10))
    information = IDENTITY + sum(s.xy[i] / (s.count[i] * 0.2) for i in range(10))
    np.testing.assert_allclose(model.coefficients, np.linalg.solve(precision, information), atol=1e-12)
    assert np.linalg.norm(model.coefficients - IDENTITY) > 0.01
    assert np.linalg.eigvalsh(model.covariance).min() > 0
    assert np.mean((np.c_[v, np.ones(len(v))] @ model.coefficients - y) ** 2) < np.mean((v - y) ** 2)


def test_feedback_is_not_an_earlier_trigger_and_requires_later_verification():
    _, _, s, _, _ = synthetic()
    learner = VerifiedLearner(AffineRLS())
    event = Feedback(0, 0, 11, 11, s.xx[0], s.xy[0], s.yy[0], 12, 2, 12)
    with pytest.raises(PermissionError):
        learner.observe(event, 10)
    learner.observe(event, 11)
    np.testing.assert_array_equal(learner.deployed, IDENTITY)
    assert np.linalg.norm(learner.rls.coefficients - IDENTITY) > 0.001
    learner.observe(Feedback(1, 12, 23, 23, s.xx[1], s.xy[1], s.yy[1], 12, 2, 12), 23)
    assert learner.events[-1]["pending_verdict"] == "accepted"
    assert not np.array_equal(learner.deployed, IDENTITY)
    with pytest.raises(PermissionError):
        learner.predict(np.ones((1, 2)), 23)
    learner.predict(np.ones((1, 2)), 24)


def test_unrevealed_labels_cannot_change_query_or_outputs():
    _, _, s, _, _ = synthetic()
    a = replay_trials(s, [], 1.0, 1.0, "uncertainty", 0)
    changed = copy.deepcopy(s)
    # Fixed opportunities can reveal only one trial within each completed five-trial pool.
    unqueried = np.array(sorted(set(range(len(s.ids))) - set(a["queries"])))
    changed.xy[unqueried] += 100
    changed.yy[unqueried] += 1000
    changed.count[unqueried] = 1
    b = replay_trials(changed, [], 1.0, 1.0, "uncertainty", 0)
    assert a["queries"] == b["queries"]
    np.testing.assert_array_equal(a["deployment"], b["deployment"])


def test_future_observations_and_feedback_do_not_change_prefix():
    _, _, s, _, _ = synthetic()
    a = replay_trials(s, [], 1.0, 1.0, "uncertainty", 0)
    changed = copy.deepcopy(s)
    changed.query_xx[30:] *= 20
    changed.xx[30:] *= 20
    changed.xy[30:] -= 100
    b = replay_trials(changed, [], 1.0, 1.0, "uncertainty", 0)
    np.testing.assert_array_equal(a["deployment"][:30], b["deployment"][:30])
    assert a["queries"][:6] == b["queries"][:6]


def test_budgets_payload_and_complete_trial_availability():
    _, _, s, _, _ = synthetic()
    broker = FeedbackBroker(s, 1)
    with pytest.raises(PermissionError):
        broker.reveal(0, 10)
    broker.reveal(0, 11)
    with pytest.raises(PermissionError):
        broker.reveal(0, 11)
    with pytest.raises(PermissionError):
        broker.reveal(1, 23)
    for schedule in ["fixed", "random", "uncertainty"]:
        r = replay_trials(s, [], 1.0, 1.0, schedule, 2)
        assert len(r["queries"]) == 20
        assert r["target_scalars"] == 40
        assert r["derived_label_vectors"] == 240
        assert all(e["effective_after"] >= e["available"] for e in r["events"])


def test_memory_load_reuses_weights_has_time_guard_and_fallback():
    _, _, s, _, _ = synthetic()
    r = AffineRLS()
    r.observe(s.xx[0], s.xy[0], 12)
    e = Evidence(np.zeros(10), r.precision - np.eye(3), r.information - IDENTITY, 100, "past", 1)
    choices = choose_memory([e], np.zeros(10), "selective", 1.0, np.random.default_rng(0))
    fresh = AffineRLS()
    with pytest.raises(PermissionError):
        fresh.load(choices, 100)
    fresh = AffineRLS()
    fresh.load(choices, 101)
    np.testing.assert_allclose(fresh.coefficients, r.coefficients)
    assert not np.array_equal(VerifiedLearner(fresh).deployed, IDENTITY)
    assert not choose_memory([e], np.ones(10) * 10, "selective", 1.0, np.random.default_rng(0))
    random = choose_memory([e], np.zeros(10), "random", 1.0, np.random.default_rng(0))
    assert random[0][1] == choices[0][1]


def test_trial_sufficient_metric_matches_raw_predictions():
    v, y, s, tr, valid = synthetic()
    run = replay_trials(s, [], 1.0, 1.0, "fixed", 0)
    p = Prepared("synthetic", v, y, y, valid, tr, np.arange(len(tr)), s, {}, np.zeros(10), len(v))
    got = profile_score(p, run, 10)
    theta = run["deployment"].copy()
    theta[50:] = run["coefficients"][10]
    pred = np.concatenate([np.c_[v[a:b], np.ones(b - a)] @ t for (a, b), t in zip(tr, theta, strict=True)])
    assert abs(got["r2"] - r2_score(y, pred)) < 1e-12
    metrics = detailed_metrics(p, run, 10, 1.0, 1.0)
    assert metrics["interval_total"].sum() == len(y)
    for rec in metrics["samples"]:
        error = (np.array(rec["phi"]) @ np.array(rec["theta"]) - np.array(rec["y"])) ** 2
        np.testing.assert_allclose(error.sum(0), rec["squared_error"], atol=1e-12)


def test_filter_uses_previous_block_and_no_future_spikes():
    rng = np.random.default_rng(0)
    counts = rng.poisson(2, size=(200, 192)).astype(float)
    blocks = np.repeat([0, 1], 100)
    a = causal_features(counts, blocks, np.zeros(192))
    future = counts.copy()
    future[70:] += 100
    b = causal_features(future, blocks, np.zeros(192))
    np.testing.assert_array_equal(a[:70], b[:70])
    future = counts.copy()
    future[100:] += 1000
    b = causal_features(future, blocks, np.zeros(192))
    np.testing.assert_array_equal(a[:100], b[:100])


def test_hmm_forward_filter_has_no_target_input_and_future_invariance():
    rng = np.random.default_rng(0)
    cur = rng.normal(size=(60, 2))
    v = rng.normal(size=(60, 2))
    grid = rng.normal(size=(16, 2))
    a, _ = hmm_pseudolabels(cur, v, grid)
    v[35:] *= -50
    b, _ = hmm_pseudolabels(cur, v, grid)
    np.testing.assert_array_equal(a[:35], b[:35])


def test_heldout_rejected_before_any_file_operation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("filesystem accessed")

    monkeypatch.setattr(Path, "stat", forbidden)
    m = {"files": [{"date": "2016-09-26", "split": "DEV"}]}
    for date in ["2019-01-09", "2021-04-26", "2022-05-16", "2022-06-08"]:
        with pytest.raises(PermissionError):
            load_dev(Path("/does-not-exist"), m, date)


def test_complete_synthetic_path_and_streaming_equivalence():
    from benchmarks.neurobench.v3.gate3c_models import fit_reference, prepare_session
    from neuroshift.v3.data import NeuralRecording, StreamingBase, TaskLabels

    rng = np.random.default_rng(44)
    size = 1800
    counts = rng.poisson(2.0, size=(size, 192)).astype(float)
    cursor = rng.normal(size=(size, 2))
    target = np.repeat(rng.normal(size=(150, 2)) * 3, 12, axis=0)
    diff = target - cursor
    direction = diff / np.linalg.norm(diff, axis=1, keepdims=True)
    trials = np.c_[np.arange(150) * 12, (np.arange(150) + 1) * 12]
    blocks = np.repeat([0, 1, 2], 600)
    neural = NeuralRecording(
        "synthetic", counts, cursor, blocks, trials, np.arange(size) * 20, np.zeros((size, 2)), np.arange(150), []
    )
    labels = TaskLabels(target, direction, np.ones(size, bool), np.ones(150))
    reference = fit_reference(neural, labels, 2.0)
    p = prepare_session(neural, labels, reference, 2.0)
    streaming = StreamingBase(reference["w"], reference["mean"])
    predicted = np.array([streaming.step(c, int(b), IDENTITY) for c, b in zip(counts, blocks, strict=True)])
    np.testing.assert_allclose(predicted, p.velocity, rtol=1e-11, atol=1e-11)
    run = replay_trials(p.stats, [], 1.0, float(reference["noise"]), "fixed", 0)
    assert len(run["coefficients"]) == 21
    result = profile_score(p, run, 10)
    assert np.isfinite(result["r2"])
    details = detailed_metrics(p, run, 10, float(reference["noise"]), 1.0)
    assert details["interval_total"].sum() > 0
    # Same raw observations with future target labels changed cannot change neural predictions.
    changed = copy.deepcopy(labels)
    changed.target[1000:] *= -10
    changed.direction[1000:] *= -1
    q = prepare_session(neural, changed, reference, 2.0)
    np.testing.assert_array_equal(p.velocity, q.velocity)
    np.testing.assert_array_equal(p.pseudo_y, q.pseudo_y)


def test_rls_covariance_tracks_information_not_unrevealed_semantics():
    _, _, s, _, _ = synthetic()
    a, b = AffineRLS(), AffineRLS()
    a.observe(s.xx[0], s.xy[0], 12)
    b.observe(s.xx[0], -s.xy[0], 12)
    np.testing.assert_array_equal(a.covariance, b.covariance)
    assert not np.array_equal(a.coefficients, b.coefficients)


def test_cli_normalizes_freeze_before_any_recording_access(monkeypatch, tmp_path):
    import json
    import sys

    from benchmarks.neurobench.v3 import gate3c

    monkeypatch.chdir(tmp_path)
    freeze = tmp_path / "source"
    freeze.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"budget": {}}))
    monkeypatch.setattr(gate3c, "ROOT", tmp_path)
    monkeypatch.setattr(gate3c, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(gate3c, "CONFIG", config)
    monkeypatch.setattr(gate3c, "read_manifest", lambda _: {})
    monkeypatch.setattr(gate3c, "git_state", lambda _: {"commit": "fixture", "dirty": False})
    monkeypatch.setattr(gate3c, "sha256", lambda _: "fixture")

    class SyntheticBudget:
        def __init__(self, *args):
            pass

        def record(self):
            return {"synthetic_test": True}

    def synthetic_develop(cfg, data_root, manifest, path, out, budget, reads):
        assert path == freeze
        assert path.is_absolute()
        assert reads == []

    monkeypatch.setattr(gate3c, "Budget", SyntheticBudget)
    monkeypatch.setattr(gate3c, "develop", synthetic_develop)
    monkeypatch.setattr(sys, "argv", ["gate3c", "--stage", "dev", "--data-root", "missing", "--freeze", "source"])
    gate3c.main()
    with pytest.raises(RuntimeError, match="one-attempt guard"):
        gate3c.main()
    # An owner-approved zero-read invocation repair can run once, while retaining its predecessor.
    prior = next((tmp_path / "results").iterdir())
    (prior / "status.json").write_text(json.dumps({"status": "failed"}))

    def retry_directory(root, name):
        out = root / "retry_dev"
        out.mkdir()
        return out

    monkeypatch.setattr(gate3c, "new_run_dir", retry_directory)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate3c",
            "--stage",
            "dev",
            "--data-root",
            "missing",
            "--freeze",
            "source",
            "--approved-predata-retry",
            str(prior),
        ],
    )
    gate3c.main()
    assert prior.exists()
    with pytest.raises(RuntimeError, match="one-attempt guard"):
        gate3c.main()


def test_cli_rejects_external_freeze_before_creating_attempt(monkeypatch, tmp_path):
    import sys

    from benchmarks.neurobench.v3 import gate3c

    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(gate3c, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["gate3c", "--stage", "dev", "--data-root", "missing", "--freeze", str(tmp_path)])
    with pytest.raises(ValueError, match="inside the repository"):
        gate3c.main()
    assert not (root / "results").exists()


def test_retry_cannot_override_completed_or_data_read_attempt(monkeypatch, tmp_path):
    import json
    import sys

    from benchmarks.neurobench.v3 import gate3c

    prior = tmp_path / "results" / "fixture_dev"
    prior.mkdir(parents=True)
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(gate3c, "ROOT", tmp_path)
    monkeypatch.setattr(gate3c, "RESULTS", prior.parent)
    monkeypatch.setattr(gate3c, "CONFIG", config)
    monkeypatch.setattr(gate3c, "read_manifest", lambda _: {})
    monkeypatch.setattr(gate3c, "git_state", lambda _: {"commit": "fixture", "dirty": False})
    monkeypatch.setattr(
        sys, "argv", ["gate3c", "--stage", "dev", "--data-root", "missing", "--approved-predata-retry", str(prior)]
    )
    for status, reads in [("completed", []), ("failed", [{"date": "fixture"}])]:
        (prior / "status.json").write_text(json.dumps({"status": status}))
        (prior / "read_log.json").write_text(json.dumps(reads))
        with pytest.raises(RuntimeError, match="zero recording reads"):
            gate3c.main()


def test_zero_scoring_trials_are_unevaluable_without_fabricated_metrics():
    stat = trial_statistics(
        np.empty((0, 2)), np.empty((0, 2)), np.empty(0, bool), np.empty((0, 2)), np.empty((0, 2), int), np.empty(0, int)
    )
    assert stat.xx.shape == (0, 3, 3)
    assert stat.xy.shape == (0, 3, 2)
    run = replay_trials(stat, [], 1.0, 1.0, "fixed", 0)
    assert run["curve"] == [None]
    assert run["queries"] == []
    p = Prepared(
        "synthetic",
        np.empty((0, 2)),
        np.empty((0, 2)),
        np.empty((0, 2)),
        np.empty(0, bool),
        np.empty((0, 2), int),
        np.empty(0, int),
        stat,
        {},
        np.zeros(10),
        0,
    )
    score = profile_score(p, run, 0)
    assert score["r2"] is None and score["coverage"] is None
    assert score["trial_count"] == 0 and score["scored_bins"] == 0


def test_driver_records_empty_session_without_learning_or_diagnostics(monkeypatch, tmp_path):
    import json
    import pickle

    from benchmarks.neurobench.v3 import gate3c

    freeze, out = tmp_path / "source", tmp_path / "output"
    freeze.mkdir()
    out.mkdir()
    (freeze / "freeze.json").write_text(
        json.dumps(dict.fromkeys(["config", "manifest", "frozen", "reference"], "fixture"))
    )
    (freeze / "frozen.pkl").write_bytes(
        pickle.dumps({"bank": [], "offset": 0, "ref": {"noise": 1.0}, "forgetting": 1.0})
    )
    monkeypatch.setattr(gate3c, "ROOT", tmp_path)
    monkeypatch.setattr(gate3c, "sha256", lambda _: "fixture")
    monkeypatch.setattr(gate3c, "git_state", lambda _: {"dirty": False})
    monkeypatch.setattr(gate3c.subprocess, "check_output", lambda *a, **kw: "tracked")
    s = trial_statistics(
        np.empty((0, 2)), np.empty((0, 2)), np.empty(0, bool), np.empty((0, 2)), np.empty((0, 2), int), np.empty(0, int)
    )
    p = Prepared(
        "synthetic",
        np.empty((0, 2)),
        np.empty((0, 2)),
        np.empty((0, 2)),
        np.empty(0, bool),
        np.empty((0, 2), int),
        np.empty(0, int),
        s,
        {},
        np.zeros(10),
        100,
    )
    monkeypatch.setattr(gate3c, "prepared", lambda *a: p)

    def forbidden(*args, **kwargs):
        raise AssertionError("empty session must not learn or calculate diagnostic quantiles")

    monkeypatch.setattr(gate3c, "replay_trials", forbidden)
    monkeypatch.setattr(gate3c, "detailed_metrics", forbidden)

    class SyntheticBudget:
        def check(self):
            pass

    gate3c.develop({"development_dates": ["synthetic"]}, tmp_path, {}, freeze, out, SyntheticBudget(), [])
    assert json.loads((out / "rows.json").read_text()) == []
    assert json.loads((out / "unevaluable_sessions.json").read_text())[0]["date"] == "synthetic"
    # Label-validity counts are evaluator data and cannot decide whether the learner runs.
    p.stats.ids = np.array([0])
    p.stats.count = np.array([0])
    with pytest.raises(AssertionError, match="must not learn"):
        gate3c.develop({"development_dates": ["synthetic"]}, tmp_path, {}, freeze, out, SyntheticBudget(), [])


def test_owner_approved_empty_restart_rejects_nonempty_or_additional_attempt(tmp_path):
    import json

    from benchmarks.neurobench.v3.gate3c import validate_empty_session_restart

    early, prior = tmp_path / "early_dev", tmp_path / "prior_dev"
    for p in [early, prior]:
        p.mkdir()
        (p / "status.json").write_text(json.dumps({"status": "failed"}))
    (early / "read_log.json").write_text("[]")
    (prior / "read_log.json").write_text(json.dumps([{"date": "a"}, {"date": "b"}]))
    (prior / "rows_partial.json").write_text(json.dumps([{"date": "a"}]))
    np.savez(prior / "b_trial_stats.npz", ids=np.empty(0, int))
    validate_empty_session_restart(prior, [early, prior], {"development_dates": ["a", "b", "c"]})
    np.savez(prior / "b_trial_stats.npz", ids=np.array([1]))
    with pytest.raises(RuntimeError, match="empty scoring session"):
        validate_empty_session_restart(prior, [early, prior], {"development_dates": ["a", "b", "c"]})
    with pytest.raises(RuntimeError, match="two preserved"):
        validate_empty_session_restart(prior, [early, prior, tmp_path / "extra_dev"], {})


def test_bias_control_pays_the_same_target_payload_as_full_fixed_schedule():
    v, y, stats, trials, valid = synthetic()
    stats.target_scalars = 2 * (1 + np.arange(len(stats.ids)) % 3)
    stats.index_scalars = stats.target_scalars // 2
    p = Prepared("synthetic", v, y, y, valid, trials, np.arange(len(trials)), stats, {}, np.zeros(10), len(v))
    bias = bias_statistics(p)
    full_run = replay_trials(stats, [], 1.0, 1.0, "fixed", 0)
    bias_run = replay_trials(bias, [], 1.0, 1.0, "fixed", 0)
    assert bias_run["queries"] == full_run["queries"]
    assert bias_run["target_scalars"] == full_run["target_scalars"] > 40
    assert bias_run["target_change_indices"] == full_run["target_change_indices"]
    # Payload accounting is metadata: changing it cannot alter a learned correction.
    bias.target_scalars[:] = 2
    changed = replay_trials(bias, [], 1.0, 1.0, "fixed", 0)
    np.testing.assert_array_equal(bias_run["deployment"], changed["deployment"])
