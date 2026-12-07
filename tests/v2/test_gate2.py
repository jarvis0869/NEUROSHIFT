"""Independent mathematical, information-access and timing checks for Gate 2."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import r2_score

from benchmarks.neurobench.v2.gate2 import simulate_events
from benchmarks.neurobench.v2.gate2_metrics import classification, errors, policy_row
from benchmarks.neurobench.v2.gate2_models import inputs
from neuroshift.v2.correction import (
    FeedbackEvent,
    FeedbackLearner,
    Verifier,
    candidates,
    delayed_choices,
    feedback_replay,
    multiplier,
    residual_fit,
    residual_predict,
    select_predictions,
)


def test_nested_residual_identity_and_known_recovery():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(400, 4))
    u = rng.normal(size=(400, 2))
    sd = np.array([2.0, 0.5])
    truth = x @ np.array([[1.0, 0.0], [0.0, 1.0], [0.2, 0.3], [0.4, -0.1]]) + np.array([0.1, -0.3])
    assert np.array_equal(residual_predict(x, u, residual_fit(x, truth, None), sd), u)
    fitted = residual_fit(x[:200], truth[:200], 1e-7)
    np.testing.assert_allclose(residual_predict(x[200:], u[200:], fitted, sd), u[200:] + truth[200:] * sd, atol=2e-6)
    strong = residual_fit(x, truth, 100000)
    assert np.linalg.norm(strong) < np.linalg.norm(fitted) * 0.001


def test_nested_objective_matches_augmented_normal_equations():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(20, 3))
    y = rng.normal(size=(20, 2))
    lam = 0.3
    d = residual_fit(x, y, lam)
    z = np.c_[x, np.ones(20)]
    gradient = z.T @ (z @ d - y) / 20 + lam * d
    np.testing.assert_allclose(gradient, 0, atol=1e-14)


def test_bounds_rates_and_rho_zero():
    request = np.r_[np.zeros(100), np.full(100, 4.0)]
    mult = multiplier(request, 0.25, 0.1)
    assert np.max(np.abs(np.diff(np.r_[1.0, mult]))) <= 0.002 + 1e-12
    assert np.max(mult) <= 1.25 and np.min(mult) >= 0.75
    u = np.arange(400.0).reshape(200, 2)
    bank = candidates(u, mult, np.arange(5) / 4)
    assert np.array_equal(bank[:, 0], u)
    changed = request.copy()
    changed[151:] = 0.9
    assert np.array_equal(multiplier(changed, 0.25, 0.1)[:151], mult[:151])


def toy_bundle() -> dict[str, Any]:
    rng = np.random.default_rng(0)
    return dict(
        a=np.arange(12),
        b=np.arange(12, 16),
        mean=np.ones(12),
        std=np.ones(12),
        w=rng.normal(size=(48, 7)),
        bias=np.zeros(7),
        pcs=rng.normal(size=(12, 10)),
        movement_w=np.ones(48) * 0.01,
        movement_b=0.0,
        ys=np.ones(7),
        ym=np.zeros(7),
        gain_edges=np.arange(6) / 5,
        gains=np.array([0.1, 0.5, 1, 1.5, 2]),
    )


def test_channel_firewall_and_causal_u_pipeline():
    rng = np.random.default_rng(0)
    raw = rng.poisson(1, size=(640, 16)).astype(float)
    b = toy_bundle()
    p = inputs(raw, b)
    changed = raw.copy()
    changed[:, 12:] = 999
    after = inputs(changed, b)
    for key in p:
        np.testing.assert_array_equal(p[key], after[key])
    changed = raw.copy()
    changed[551:, :12] = 99
    after = inputs(changed, b)
    for key in ("u", "static", "x", "gain", "pm", "history"):
        np.testing.assert_array_equal(p[key][:551], after[key][:551])
    assert "labels" not in inspect.signature(inputs).parameters


def simple_verifier() -> Verifier:
    return Verifier(
        np.zeros((1, 1)),
        np.zeros(1),
        np.array([[0.0], [1.0]]),
        np.zeros(1),
        np.ones(1),
        np.ones(1),
        np.zeros(1),
        np.ones(1),
        np.zeros(1),
        np.ones(1),
    )


def test_behavior_score_depends_on_candidate_null_scores_do_not():
    v = simple_verifier()
    h = np.zeros((60, 1))
    observed = np.ones((60, 1))
    pred = np.stack([np.ones((60, 1)), np.zeros((60, 1))], axis=1)
    ll, hl, il = v.scores(h, observed, pred)
    assert np.all(ll[:, 0] > ll[:, 1])
    altered = pred * 5
    ll2, hl2, il2 = v.scores(h, observed, altered)
    assert not np.array_equal(ll, ll2)
    np.testing.assert_array_equal(hl, hl2)
    np.testing.assert_array_equal(il, il2)


def test_delayed_decision_and_exact_rollback_boundary():
    scores = np.array([[0.0, 2.0, 1.0], [0.0, -1.0, -2.0], [0.0, 2.0, 1.0], [0.0, 2.0, 1.0]])
    choices, events = delayed_choices(scores, 0)
    assert choices.tolist() == [0, 1, 0, 1]
    assert events[1]["action"] == "ROLLBACK" and events[1]["effective_window"] == 2
    held, _ = delayed_choices(scores, 0, rollback=False)
    assert held.tolist() == [0, 1, 1, 1]
    future = scores.copy()
    future[2:] = 100
    np.testing.assert_array_equal(choices[:3], delayed_choices(future, 0)[0][:3])
    bank = np.arange(4 * 50 * 3 * 2).reshape(200, 3, 2)
    p = select_predictions(bank, choices)
    np.testing.assert_array_equal(p[:50], bank[:50, 0])
    np.testing.assert_array_equal(p[50:100], bank[50:100, 1])


def test_feedback_unavailable_guard_and_exact_effective_window():
    events = [FeedbackEvent(0, 3, "preference", 2, np.ones(1)), FeedbackEvent(1, 4, "preference", 2, np.ones(1))]
    learner = FeedbackLearner("preference")
    with pytest.raises(PermissionError):
        learner.observe(events[0], 2)
    choice, log = feedback_replay(events, "preference", 10)
    assert choice[:5].tolist() == [0] * 5 and choice[5] == 2
    assert log[0]["window"] == 3 and log[1]["window"] == 4
    changed = events + [FeedbackEvent(5, 8, "preference", 1, np.ones(1))]
    np.testing.assert_array_equal(choice[:9], feedback_replay(changed, "preference", 10)[0][:9])


def test_anchor_learning_uses_parameters_and_can_reject():
    learner = FeedbackLearner("anchor")
    for k in range(20):
        learner.observe(FeedbackEvent(k, k + 1, "anchor", 0, np.array([0.0, 1.0, 0.5, -0.5, -1.0])), k + 1)
    assert learner.choose() == 1 and learner.count[1] == 20
    assert learner.total[1] == 20
    worse = FeedbackLearner("anchor")
    for k in range(20):
        worse.observe(FeedbackEvent(k, k + 1, "anchor", 0, np.array([0.0, -1.0, -0.5, -0.5, -1.0])), k + 1)
    assert worse.choose() == 0


@pytest.mark.parametrize("kind", ["preference", "anchor", "error"])
def test_feedback_simulator_seed_and_future_label_isolation(kind):
    rng = np.random.default_rng(0)
    y = rng.normal(size=(2000, 2))
    u = rng.normal(size=(2000, 2))
    bank = candidates(u, np.full(2000, 1.4), np.arange(5) / 4)
    mask = np.ones(2000, dtype=bool)
    e = errors(y, bank, mask, np.ones(2))
    args = (bank, mask, np.ones(2), e, kind, 5, 1, 0.25, 1, 1.0)
    events, schedule = simulate_events(y, *args)
    again, logs = simulate_events(y, *args)
    assert schedule == logs
    changed = y.copy()
    changed[1000:] = 999
    later, _ = simulate_events(changed, *args)
    first = feedback_replay(events, kind, 40)[0]
    second = feedback_replay(later, kind, 40)[0]
    np.testing.assert_array_equal(first[:22], second[:22])
    assert len(events) == len(again)


def test_stored_window_sufficient_statistics_match_sklearn():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(550, 3)) * np.array([1.0, 3.0, 10.0])
    u = rng.normal(size=y.shape)
    q = candidates(u, np.full(len(u), 1.5), np.arange(5) / 4)
    m = rng.random(len(y)) > 0.2
    choice = rng.integers(0, 5, size=11)
    e = errors(y, q, m, np.array([1.0, 9.0, 100.0]))
    row = policy_row(e, choice)
    p = select_predictions(q, choice)
    assert row["r2"] == pytest.approx(r2_score(y[m], p[m], multioutput="variance_weighted"))
    assert row["delta_U"] == pytest.approx(row["r2"] - r2_score(y[m], u[m], multioutput="variance_weighted"))


def test_undefined_auroc_is_not_a_pass():
    result = classification(np.ones(10), np.arange(10.0))
    assert result["auroc"] is None and result["negatives"] == 0


def test_synthetic_design_to_assessment_artifacts(tmp_path):
    """Exercise fit/freeze/inference/event plumbing with synthetic data only."""
    import json
    from pathlib import Path

    from benchmarks.neurobench.v2.gate2 import Budget, assessment_allocation, design_allocation
    from neuroshift.data.types import NeuralStream, Session, SessionLabels

    cfg = json.loads((Path(__file__).resolve().parents[2] / "configs/v2/gate2.json").read_text())
    cfg.update(
        caps=[0.25], rates=[0.1], feedback_intervals=[5], feedback_delays=[1], feedback_noise=[0, 0.25], seeds=[0, 1]
    )
    rng = np.random.default_rng(2)
    sessions = []
    for k in range(5):
        x = rng.poisson(1, size=(8200, 16)).astype(float)
        y = rng.normal(size=(8200, 7))
        y[np.arange(len(y)) % 200 < 100] = 0
        sid = f"S{k}"
        sessions.append(Session(NeuralStream(sid, x), SessionLabels(sid, y, np.ones(len(y), dtype=bool)), "synthetic"))
    design = tmp_path / "design"
    design.mkdir()

    class UnrestrictedSyntheticBudget:
        def check(self):
            pass

    budget = UnrestrictedSyntheticBudget()
    settings = design_allocation(design, "p0", sessions[:4], np.arange(12), np.arange(12, 16), cfg, budget)
    out = tmp_path / "assessment"
    out.mkdir()
    assessment_allocation(out, design, "p0", sessions[4], settings, cfg, budget)
    folder = out / "S4_p0"
    rows = json.loads((folder / "rows.json").read_text())
    assert all(np.isfinite(row["r2"]) for row in rows)
    feedback = json.loads((folder / "feedback_rows.json").read_text())
    assert len(feedback) == 12
    with np.load(folder / "actions.npz") as z:
        assert z["verified"][0] == 0
        assert np.all(z["history_only_verifier"] == 0)
    assert Budget is not None


def test_design_thresholds_exclude_entire_block_and_embargo(monkeypatch):
    from benchmarks.neurobench.v2 import gate2_metrics as gm

    observed = []
    original = gm.thresholds

    def record(energy, error, valid):
        observed.append(valid.copy())
        return original(energy, error, valid)

    monkeypatch.setattr(gm, "thresholds", record)
    energy = np.linspace(0, 1, 400)
    error = np.sin(np.arange(400)) ** 2
    gm.cross_fitted_targets(energy, error, np.ones(400, dtype=bool))
    for mask, block in zip(observed, np.array_split(np.arange(400), 4), strict=True):
        assert not mask[max(0, block[0] - 10) : min(400, block[-1] + 11)].any()
        assert mask.sum() > 0


def test_reserved_neural_observations_are_past_only():
    from benchmarks.neurobench.v2.gate2_models import observed

    rng = np.random.default_rng(1)
    raw = rng.poisson(1, size=(240, 16)).astype(float)
    b = toy_bundle()
    b.update(b_mean=np.zeros(4), b_sd=np.ones(4))
    first = observed(raw, b)
    raw[151:, 12:] = 1000
    changed = observed(raw, b)
    np.testing.assert_array_equal(first[:151], changed[:151])
    assert not np.array_equal(first[151:], changed[151:])


def test_silent_reserved_channel_has_finite_gaussian_control():
    from benchmarks.neurobench.v2.gate2_models import (
        FC,
        fit_source,
        inputs,
        install_verifier,
        neural_fit,
        observed,
        verifier,
    )
    from neuroshift.data.types import NeuralStream, Session, SessionLabels

    rng = np.random.default_rng(2)
    sessions = []
    for k in range(3):
        raw = rng.poisson(1, size=(600, 16)).astype(float)
        raw[:, 15] = 0
        y = rng.normal(size=(600, 7))
        y[:200] = 0
        sessions.append(
            Session(NeuralStream(str(k), raw), SessionLabels(str(k), y, np.ones(600, dtype=bool)), "synthetic")
        )
    b = fit_source(sessions, np.arange(12), np.arange(12, 16))
    altered = []
    for s in sessions:
        spikes = s.stream.spikes.copy()
        spikes[:, 12:] = 50
        altered.append(Session(NeuralStream(s.session_id, spikes), s.labels, "synthetic"))
    other = fit_source(altered, np.arange(12), np.arange(12, 16))
    for name in ("w", "bias", "mean", "std", "pcs", "gains", "movement_w", "movement_b"):
        np.testing.assert_array_equal(b[name], other[name])
    params = neural_fit(sessions, b, 0.1)
    install_verifier(b, params, (np.ones(4), np.ones(4)))
    s = sessions[0]
    p = inputs(s.stream.spikes, b)
    ll, hl, il = verifier(b).scores(p["history"], observed(s.stream.spikes, b), p["u"][:, None])
    assert np.isfinite(ll).all() and np.isfinite(hl).all() and np.isfinite(il).all()
    assert params[-1][-1] == 0.01
    assert FC.history_bins == 24


def test_online_random_prefix_does_not_use_retrospective_coverage():
    from neuroshift.v2.correction import online_random

    prefix = online_random(50, 0.4, 3, 0)
    long = online_random(200, 0.4, 3, 0)
    np.testing.assert_array_equal(prefix, long[:50])
    np.testing.assert_array_equal(prefix, online_random(50, 0.4, 3, 0))
    assert 0 < (prefix > 0).sum() < 50


def test_second_assessment_is_blocked_even_after_interruption(tmp_path):
    from benchmarks.neurobench.v2.gate2 import ensure_assessment_unspent

    ensure_assessment_unspent(tmp_path)
    (tmp_path / "20261205T000000Z_assessment").mkdir()
    with pytest.raises(PermissionError, match="already attempted"):
        ensure_assessment_unspent(tmp_path)
