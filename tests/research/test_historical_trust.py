"""Synthetic-only invariants and independent numerical witnesses."""

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.neurobench.research import synthetic_trust as runner
from benchmarks.neurobench.research.mathematical_checks import findings
from benchmarks.neurobench.research.trust_audit import Checks, bound, reconstruct_case
from neuroshift.research.trust import Experts, FourRidges, PaidEvidence, ball, bounded_center, loss


@pytest.fixture
def cfg():
    c = json.loads((Path(__file__).parents[2] / "configs/research/trust_synthetic.json").read_text())
    c.update(warmup_days=1, assessment_days=2, rounds_per_day=16, calibration_rounds=12, source_labels=16)
    return c


def test_one_prior_stream_equals_unique_offline_likelihood():
    source = np.array([[0.2, -0.1], [0.3, 0.1]])
    x, y = np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[0.1, 0.2], [0.2, 0.3]])
    g, h = x[:1].T @ x[:1], x[:1].T @ y[:1]
    model = FourRidges(source, (g, h), (g, h), 0.5, 1)
    model.observe(1, x[1], y[1])
    expected = np.linalg.solve(10 * np.eye(2) + x.T @ x, 10 * source + x.T @ y)
    np.testing.assert_allclose(model.coef[1], expected, atol=1e-15)
    np.testing.assert_allclose(
        model.coef[0], np.linalg.solve(10 * np.eye(2) + np.outer(x[1], x[1]), 10 * source + np.outer(x[1], y[1]))
    )
    with pytest.raises(ValueError, match="duplicate"):
        model.observe(1, x[1], y[1])


def test_bounded_prior_exact_reset_endpoint_and_cap():
    source, historical = np.zeros((2, 2)), np.ones((2, 2)) * 100
    np.testing.assert_equal(bounded_center(source, historical, 0), source)
    assert np.linalg.norm(bounded_center(source, historical, 0.5) - source) == pytest.approx(0.5)
    rng = np.random.default_rng(3)
    g = rng.normal(size=(2, 2))
    g = g.T @ g
    h = rng.normal(size=(2, 2))
    model = FourRidges(source, (100 * g, h), (g, h), 0.5, 1)
    assert np.linalg.norm(model.coef[3] - model.coef[0]) <= 0.5
    model.observe(0, np.array([1.0, 0.0]), np.array([0.0, 0.0]))
    assert np.linalg.norm(model.coef[3] - model.coef[0]) <= 0.5


def test_synthetic_projection_loss_and_semantic_bound():
    r, h = ball(np.array([3.0, 4.0])), ball(np.array([-3.0, -4.0]))
    assert loss(r, h) <= 1
    evidence = PaidEvidence(0.5, 0.1, 0.05, 0.5)
    with pytest.raises(ValueError, match="disagreement"):
        evidence.observe(r, h, 0.1, None)
    with pytest.raises(ValueError, match="feedback"):
        evidence.observe(np.zeros(2), np.array([0.1, 0.0]), 0.1, np.array([2.0, 0.0]))


def test_zero_support_invalidates_global_certificate():
    e = PaidEvidence(0.5, 0.1, 0.05, 0.5)
    e.observe(np.zeros(2), np.array([0.1, 0.0]), 0, None)
    assert not e.valid and e.decisions() == (False, False)
    with pytest.raises(ValueError, match="zero propensity"):
        e.observe(np.zeros(2), np.array([0.1, 0.0]), 0, np.zeros(2))


def test_current_label_cannot_change_previous_expert_or_evidence():
    expert = Experts(0.1)
    evidence = PaidEvidence(0.5, 0.1, 0.05, 0.5)
    before = expert.weights.copy(), evidence.decisions()
    expert.observe(np.array([1.0, 0.0]))
    evidence.observe(np.zeros(2), np.array([0.1, 0.0]), 0.1, np.array([1.0, 0.0]), 0.1)
    assert np.array_equal(before[0], np.array([0.5, 0.5]))
    assert before[1] == (False, False)
    assert expert.weights[1] > before[0][1]
    assert np.exp(evidence.log_history) > 1


def test_bet_is_supermartingale_under_nonpositive_gain_and_mixture_bound():
    p, stake = 0.2, 0.5
    # Three outcomes: no query, positive queried gain, negative queried gain.
    probs, gains = np.array([1 - p, p * 0.4, p * 0.6]), np.array([0.0, 1 / p, -1 / p])
    factors = 1 + stake * p * gains
    assert factors.min() >= 0.5
    assert probs @ factors <= 1
    e = PaidEvidence(0.5, 0.1, 0.05, 0.5)
    e.log_history, e.log_current = np.log(20), np.log(1)
    assert e.log_portfolio() >= max(e.log_history, e.log_current) - np.log(2)


def test_cs_independent_bound_and_not_future_guarantee():
    e = PaidEvidence(1, 1, 0.05, 0.5)
    e.n, e.sum_z = 4096, 4096 * 0.2
    assert e.lower() == pytest.approx(0.2 - bound(4096, 1, 1, 0.05))
    assert e.lower() > 0 > -0.2  # A next-world mean can still be negative.


def test_every_counterexample_has_executable_witness():
    f = findings()
    assert f["label_requirement"]["expected_label_lower_bound"] > 20
    assert f["current_context_normalization"]["mean_gain"] < 0
    assert f["current_context_normalization"]["mean_rescaled_gain"] > 0
    assert f["cumulative_gain_not_no_harm"]["worst_harm"] > 0


def test_complete_tiny_run_independently_reconstructs(cfg, tmp_path):
    _, _, source = runner.source_data(cfg, 0)
    info = dict(seed=0, scenario="abrupt_drift", budget_expected=2, policy="disagreement")
    rows = runner.run_case(cfg, 0, "abrupt_drift", 2, "disagreement", source, tmp_path)
    with np.load(tmp_path / "abrupt_drift_seed0_B2_disagreement.npz") as a:
        checks = Checks()
        got = reconstruct_case(cfg, dict(a), source, info, checks)
    assert len(got) == len(rows) == 36
    assert checks.count > 100 and checks.max_error < 1e-12
    for actual, expected in zip(got, rows, strict=True):
        assert actual["future_loss"] == pytest.approx(expected["future_loss"], abs=1e-13)


def test_future_features_and_labels_cannot_change_earlier_output(cfg, tmp_path, monkeypatch):
    _, _, source = runner.source_data(cfg, 1)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    runner.run_case(cfg, 1, "stable_covariate_shift", 2, "uniform", source, a)
    original = runner.generated_day

    def perturb(c, seed, scenario, day):
        x, y, feedback, mean = original(c, seed, scenario, day)
        if day == 1:
            x[12:] *= -1
            y[12:] *= -1
            feedback[12:] *= -1
        return x, y, feedback, mean

    monkeypatch.setattr(runner, "generated_day", perturb)
    runner.run_case(cfg, 1, "stable_covariate_shift", 2, "uniform", source, b)
    name = "stable_covariate_shift_seed1_B2_uniform.npz"
    with np.load(a / name) as before, np.load(b / name) as after:
        for key in ["core", "weights", "flags", "queried", "propensity"]:
            np.testing.assert_array_equal(before[key][1, :12], after[key][1, :12])
        # Even changed future evaluation labels do not update the later day's learner.
        np.testing.assert_array_equal(before["core"][2], after["core"][2])


def test_unpaid_feedback_isolation(cfg, tmp_path, monkeypatch):
    _, _, source = runner.source_data(cfg, 0)
    original = runner.generated_day
    baseline = tmp_path / "base"
    changed = tmp_path / "changed"
    baseline.mkdir()
    changed.mkdir()
    runner.run_case(cfg, 0, "stable_covariate_shift", 2, "uniform", source, baseline)
    name = "stable_covariate_shift_seed0_B2_uniform.npz"
    with np.load(baseline / name) as a:
        mask = a["queried"].copy()

    def perturb(c, seed, scenario, day):
        x, y, feedback, mean = original(c, seed, scenario, day)
        feedback[~mask[day]] = np.array([100.0, 100.0])
        y[:] *= -1  # The evaluator changes too; the paid payload does not.
        return x, y, feedback, mean

    monkeypatch.setattr(runner, "generated_day", perturb)
    runner.run_case(cfg, 0, "stable_covariate_shift", 2, "uniform", source, changed)
    with np.load(baseline / name) as a, np.load(changed / name) as b:
        for key in ["core", "weights", "flags", "queried", "propensity"]:
            np.testing.assert_array_equal(a[key], b[key])


def test_auditor_rejects_future_paid_payload(cfg, tmp_path):
    _, _, source = runner.source_data(cfg, 0)
    runner.run_case(cfg, 0, "stable_covariate_shift", 2, "uniform", source, tmp_path)
    with np.load(tmp_path / "stable_covariate_shift_seed0_B2_uniform.npz") as a:
        data = dict(a)
    data["feedback"][0, 12] = np.zeros(2)
    with pytest.raises(AssertionError, match="future evaluative"):
        reconstruct_case(
            cfg,
            data,
            source,
            dict(seed=0, scenario="stable_covariate_shift", budget_expected=2, policy="uniform"),
            Checks(),
        )
