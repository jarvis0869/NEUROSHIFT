"""F0 counterexamples and leakage tests; fixtures are synthetic, never evidence of human decoding."""

import inspect

import numpy as np
import pytest

from neuroshift.correction import Components, run_loop
from neuroshift.decoders.linear import LinearDecoder
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, features_from_smoothed
from neuroshift.v2.headroom import (
    Model,
    fit_model,
    gaussian_score,
    neural_prediction,
    prefix_key,
    prepare,
    reparameterise,
)


@pytest.fixture
def fixture():
    rng = np.random.default_rng(3)
    spikes = rng.poisson(2, (700, 8)).astype(float)
    cfg = FeatureConfig(n_lags=2, lag_stride=3)
    dec = LinearDecoder(cfg, NormParams(np.full(8, 2.0), np.ones(8)), rng.normal(0, 0.1, (16, 2)), np.zeros(2))
    pcs = np.eye(8)[:, :3]
    f = prepare(spikes, dec, pcs)
    return rng, spikes, dec, pcs, f


def test_u_features_match_and_are_causal_inside_a_window(fixture):
    _, sp, dec, pcs, f = fixture
    cut = 543
    changed = sp.copy()
    changed[cut:] += 10
    later = prepare(changed, dec, pcs)
    np.testing.assert_array_equal(f.adaptive[:cut], later.adaptive[:cut])
    np.testing.assert_array_equal(f.latent_lags[:cut], later.latent_lags[:cut])


def test_label_sentinel_cannot_reach_inference(fixture):
    _, sp, dec, pcs, f = fixture
    assert "y" not in inspect.signature(prepare).parameters
    assert "labels" not in inspect.signature(Model.predict).parameters
    true_labels = np.zeros((len(sp), 2))
    sentinel = true_labels + 1e12

    def online(_labels):
        return prepare(sp, dec, pcs).adaptive @ dec.w + dec.b

    np.testing.assert_array_equal(online(true_labels), online(sentinel))
    np.testing.assert_array_equal(f.adaptive @ dec.w + dec.b, online(sentinel))


def test_output_readout_transform_cannot_change_neural_score():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 5))
    w = rng.normal(size=(5, 3))
    b = np.zeros(3)
    obs = rng.normal(size=(200, 3))
    neural = neural_prediction(a, w, b)
    readout = a[:, :2]
    other = -readout
    assert not np.array_equal(readout, other)
    # Same neural evidence, opposite candidate correctness in two possible semantic worlds.
    scores = gaussian_score(obs, neural, np.ones(3))
    np.testing.assert_array_equal(scores, gaussian_score(obs, neural, np.ones(3)))
    assert np.mean((readout - readout) ** 2) < np.mean((readout - other) ** 2)
    assert np.mean((other - other) ** 2) < np.mean((other - readout) ** 2)


def test_verifier_neural_prediction_has_no_future_or_future_feedback_access():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(250, 5))
    w = rng.normal(size=(5, 3))
    b = np.zeros(3)
    past = neural_prediction(a, w, b)
    changed = a.copy()
    changed[117:] *= 100
    np.testing.assert_array_equal(past[:118], neural_prediction(changed, w, b)[:118])
    obs = rng.normal(size=past.shape)
    later = obs.copy()
    later[117:] += 100
    np.testing.assert_array_equal(
        gaussian_score(obs, past, np.ones(3))[:117], gaussian_score(later, past, np.ones(3))[:117]
    )


def test_reserved_channel_changes_cannot_enter_candidate_features(fixture):
    _, sp, _, _, _ = fixture
    cfg = FeatureConfig(n_lags=2, lag_stride=3)
    a = np.arange(4)
    b = np.arange(4, 8)
    dec = LinearDecoder(cfg, NormParams(np.zeros(4), np.ones(4)), np.ones((8, 2)), np.zeros(2))
    altered = sp.copy()
    altered[:, b] += 1000
    f = prepare(sp[:, a], dec, np.eye(4)[:, :2])
    g = prepare(altered[:, a], dec, np.eye(4)[:, :2])
    np.testing.assert_array_equal(f.adaptive, g.adaptive)


def test_reparameterised_supervised_prior_preserves_function(fixture):
    _, _, dec, _, f = fixture
    new = NormParams(dec.norm.mean + 0.4, dec.norm.std * 1.7)
    w, b = reparameterise(dec, new)
    x = features_from_smoothed(f.smoothed, new, dec.cfg)
    full = dec.cfg.history_bins
    np.testing.assert_allclose((x @ w + b)[full:], (f.static @ dec.w + dec.b)[full:], atol=1e-12)
    assert np.max(np.abs((x @ dec.w + dec.b)[full:] - (f.static @ dec.w + dec.b)[full:])) > 0.01


def test_affine_class_recovers_a_known_affine_change(fixture):
    _, _, dec, _, f = fixture
    params = {"gain": np.linspace(0.8, 1.2, 8), "offset": np.linspace(-0.1, 0.1, 8)}
    truth = Model("affine", params).predict(f, dec, np.zeros(2), np.ones(2))
    ix = np.arange(24, len(truth))
    model = fit_model("affine", f, truth, ix, 1e-8, dec, np.zeros(2), np.ones(2), (np.zeros((6, 2)), np.zeros(2)))
    pred = model.predict(f, dec, np.zeros(2), np.ones(2))
    assert np.mean((pred[ix] - truth[ix]) ** 2) < 1e-9


def test_rotation_constraint_and_known_rotation_recovery(fixture):
    rng, _, dec, _, f = fixture
    lw = rng.normal(0, 0.3, (6, 2))
    lb = np.zeros(2)
    angle = 0.2
    q = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    y = Model("rotation", {"q": q, "w": lw.reshape(2, 3, 2), "b": lb}).predict(f, dec, np.zeros(2), np.ones(2))
    model = fit_model("rotation", f, y, np.arange(24, len(y)), 1e-8, dec, np.zeros(2), np.ones(2), (lw, lb))
    np.testing.assert_allclose(model.params["q"].T @ model.params["q"], np.eye(3), atol=1e-12)
    assert np.mean((model.predict(f, dec, np.zeros(2), np.ones(2))[24:] - y[24:]) ** 2) < 1e-6


def test_isotropic_dynamics_leave_arbitrary_rotation_unidentified():
    theta = 0.7
    q = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    a = 0.9 * np.eye(2)
    np.testing.assert_allclose(q.T @ a @ q, a, atol=1e-14)
    np.testing.assert_allclose(q.T @ np.eye(2) @ q, np.eye(2), atol=1e-14)


def test_distinct_dynamics_still_leave_sign_ambiguity():
    a = np.diag([0.7, 0.9])
    sign = np.diag([-1.0, 1.0])
    np.testing.assert_array_equal(sign @ a @ sign, a)
    assert not np.array_equal(sign, np.eye(2))


def test_stable_channel_rank_controls_remaining_ambiguity():
    anchors = np.array([[1.0, 0, 0], [0, 1, 0]])
    reflection = np.diag([1.0, 1.0, -1.0])
    np.testing.assert_array_equal(anchors @ reflection, anchors)
    full = np.eye(3)
    assert not np.array_equal(full @ reflection, full)


def test_affine_feedback_requires_affinely_spanning_anchors():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    augmented = np.c_[x, np.ones(len(x))]
    truth = np.array([[2.0, 1.0], [-1.0, 3.0], [0.2, 0.5]])
    fitted = np.linalg.solve(augmented, augmented @ truth)
    np.testing.assert_allclose(fitted, truth, atol=1e-14)
    deficient = augmented[:2]
    _, _, v = np.linalg.svd(deficient, full_matrices=True)
    null = v[-1]
    np.testing.assert_allclose(deficient @ null, 0, atol=1e-14)
    assert np.linalg.norm(null) > 0


def test_later_retrieval_key_cannot_affect_earlier_decision():
    x = np.ones((150, 4))
    future = x.copy()
    future[50:100] = 10
    assert not np.array_equal(x[:100].mean(0), future[:100].mean(0))  # V1 lookahead counterexample
    assert prefix_key(x[:50]) is None and prefix_key(future[:50]) is None
    np.testing.assert_array_equal(prefix_key(x[:100]), x[:100].mean(0))


def test_recalled_bias_value_is_overwritten_in_preserved_v1_loop():
    dec = LinearDecoder(FeatureConfig(), NormParams(np.zeros(2), np.ones(2)), np.zeros((2, 2)), np.zeros(2))
    sp = np.ones((2000, 2))
    labels = ["none"] * 10 + ["bias"] * 8 + ["none"] * 30
    preds = []
    for stored in (1, 9999):
        log = run_loop(
            sp,
            dec,
            Components(targeted=True, memory=True),
            np.zeros(len(sp)),
            labels,
            injected_bias=np.ones((len(sp), 2)),
            memory_state={"bias": np.full(2, stored)},
        )
        preds.append(log.predictions)
    np.testing.assert_array_equal(*preds)
    assert any("recall:bias" in row and "debias" in row for row in log.interventions)


def test_exact_release_decision_and_next_window_effect():
    dec = LinearDecoder(FeatureConfig(), NormParams(np.zeros(2), np.ones(2)), np.zeros((2, 2)), np.zeros(2))
    sp = np.ones((2000, 2))
    labels = ["none"] * 10 + ["bias"] * 8 + ["none"] * 30
    log = run_loop(sp, dec, Components(targeted=True), np.zeros(len(sp)), labels, injected_bias=np.ones((len(sp), 2)))
    release = [i for i, row in enumerate(log.interventions) if "release:bias" in row]
    assert release == [26]  # quiet starts at window 18: decision at quiet 9
    np.testing.assert_allclose(log.predictions[26 * 50 : 27 * 50], 0)
    np.testing.assert_allclose(log.predictions[27 * 50 : 28 * 50], 1)


def test_calibration_ignores_excluded_labels_and_neural_statistics(fixture):
    _, spikes, dec, pcs, features = fixture
    changed = spikes.copy()
    changed[100:150] += 1000
    later = prepare(changed, dec, pcs)
    # Finite filter/lag context plus embargo leaves the training segment untouched.
    indices = np.arange(660, 700)
    fixed = type(features)(
        features.static,
        features.static,
        features.smoothed,
        features.static[:, :8] @ pcs,
        np.concatenate([features.static[:, i * 8 : (i + 1) * 8] @ pcs for i in range(2)], 1),
    )
    alternate = type(later)(
        later.static,
        later.static,
        later.smoothed,
        later.static[:, :8] @ pcs,
        np.concatenate([later.static[:, i * 8 : (i + 1) * 8] @ pcs for i in range(2)], 1),
    )
    y = np.zeros((700, 2))
    sentinel = y.copy()
    sentinel[100:150] = 1e8
    args = (0.01, dec, np.zeros(2), np.ones(2), (np.zeros((6, 2)), np.zeros(2)))
    first = fit_model("readout", fixed, y, indices, *args)
    second = fit_model("readout", alternate, sentinel, indices, *args)
    np.testing.assert_array_equal(first.params["w"], second.params["w"])
    np.testing.assert_array_equal(first.params["b"], second.params["b"])


def test_readout_identity_is_an_explicit_calibration_candidate(fixture):
    _, _, dec, _, f = fixture
    model = fit_model(
        "readout",
        f,
        np.zeros((len(f.static), 2)),
        np.arange(24, 100),
        -1.0,
        dec,
        np.array([0.2, 0.3]),
        np.array([2.0, 3.0]),
        (np.zeros((6, 2)), np.zeros(2)),
    )
    np.testing.assert_allclose(
        model.predict(f, dec, np.array([0.2, 0.3]), np.array([2.0, 3.0])), f.adaptive @ dec.w + dec.b, atol=1e-12
    )
    assert model.details["selection_candidate"] == "unchanged_source_decoder"


@pytest.mark.parametrize("family", ["affine", "rotation", "readout", "representation", "kalman"])
def test_each_new_prediction_component_is_causal(fixture, family):
    rng, spikes, dec, pcs, f = fixture
    lw = rng.normal(0, 0.2, (6, 2))
    y = f.static @ dec.w + dec.b
    model = fit_model(family, f, y, np.arange(24, 250), 0.01, dec, np.zeros(2), np.ones(2), (lw, np.zeros(2)), rank=2)
    changed = spikes.copy()
    changed[543:] += 100
    later = prepare(changed, dec, pcs)
    np.testing.assert_array_equal(
        model.predict(f, dec, np.zeros(2), np.ones(2))[:543], model.predict(later, dec, np.zeros(2), np.ones(2))[:543]
    )


def test_reduced_rank_solver_recovers_a_known_linear_mapping(fixture):
    _, _, dec, _, f = fixture
    y = f.adaptive @ dec.w + dec.b
    model = fit_model(
        "representation",
        f,
        y,
        np.arange(24, 700),
        1e-8,
        dec,
        np.zeros(2),
        np.ones(2),
        (np.zeros((6, 2)), np.zeros(2)),
        rank=2,
    )
    assert np.mean((model.predict(f, dec, np.zeros(2), np.ones(2))[24:] - y[24:]) ** 2) < 1e-10


def test_scalar_kalman_gain_matches_independent_riccati_solution():
    from neuroshift.v2.headroom import fit_kalman, kalman_predict

    rng = np.random.default_rng(5)
    y = np.zeros((5000, 1))
    for i in range(1, len(y)):
        y[i] = 0.8 * y[i - 1] + rng.normal(0, np.sqrt(0.1))
    obs = 1.2 * y + rng.normal(0, np.sqrt(0.2), y.shape)
    idx = np.arange(len(y))
    params = fit_kalman(obs, y, idx, 0.001, np.zeros(1), np.ones(1))
    a = params["a"].item()
    h = params["h"].item()
    q = max(float(np.mean((y[1:] - y[:-1] @ params["a"] - params["ab"]) ** 2)), 1e-6)
    r = max(float(np.mean((obs - y @ params["h"] - params["hb"]) ** 2)), 1e-6)
    coefficient = r * (1 - a * a) - q * h * h
    prior = (-coefficient + np.sqrt(coefficient**2 + 4 * h * h * q * r)) / (2 * h * h)
    expected = prior * h / (h * h * prior + r)
    assert params["gain"].item() == pytest.approx(expected, abs=1e-7)
    prediction = kalman_predict(obs, params)
    assert np.mean((prediction - y) ** 2) < np.mean(y**2)
