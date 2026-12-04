import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from benchmarks.neurobench import metrics as M
from benchmarks.neurobench.baselines import few_shot
from neuroshift.data.types import Session, SessionLabels
from neuroshift.decoders.linear import ridge_solve

rng = np.random.default_rng(1)


def test_ridge_matches_sklearn():
    x = rng.normal(size=(500, 8))
    y = x @ rng.normal(size=(8, 3)) + 0.5 + rng.normal(scale=0.1, size=(500, 3))
    w, b = ridge_solve(x, y, alpha=3.0)
    ref = Ridge(alpha=3.0).fit(x, y)
    np.testing.assert_allclose(w, ref.coef_.T, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(b, ref.intercept_, rtol=1e-8, atol=1e-10)


def test_ridge_prior_dominates_at_large_alpha():
    x = rng.normal(size=(50, 4))
    y = rng.normal(size=(50, 2))
    prior = rng.normal(size=(4, 2))
    w, _ = ridge_solve(x, y, alpha=1e9, w_prior=prior)
    np.testing.assert_allclose(w, prior, atol=1e-5)


def test_r2_falcon_is_variance_weighted_on_mask():
    y = rng.normal(size=(100, 3)) * [1, 2, 3]
    p = y + rng.normal(scale=0.5, size=y.shape)
    mask = np.ones(100, bool)
    mask[:20] = False
    lab = SessionLabels("s", y, mask)
    assert np.isclose(M.r2_falcon(p, lab), r2_score(y[mask], p[mask], multioutput="variance_weighted"))


def test_detection_perfect_and_random():
    is_err = np.array([0, 0, 1, 1, 0, 1], bool)
    assert M.detection(is_err.astype(float), is_err)["auroc"] == 1.0
    assert np.isnan(M.detection(np.ones(3), np.zeros(3, bool))["auroc"])


def test_risk_coverage_monotone_for_informative_score():
    err = np.arange(10, dtype=float)
    cov, risk = M.risk_coverage(err, err)
    assert np.all(np.diff(risk) >= 0)
    assert cov[-1] == 1.0


def test_few_shot_reads_only_budget_labels(syn):
    """Labels after the budget must not affect the recalibrated decoder."""
    sess = syn["test"][0]
    nb = 300
    k2 = sess.labels.kinematics.copy()
    k2[nb:] = rng.normal(size=k2[nb:].shape) * 100
    altered = Session(sess.stream, SessionLabels(sess.session_id, k2, sess.labels.eval_mask), sess.split)
    a = few_shot(syn["dec"], sess, nb, alpha=5.0)
    b = few_shot(syn["dec"], altered, nb, alpha=5.0)
    np.testing.assert_array_equal(a.w, b.w)
    np.testing.assert_array_equal(a.b, b.b)


def test_few_shot_zero_budget_is_static(syn):
    d = few_shot(syn["dec"], syn["test"][0], 0, alpha=5.0)
    np.testing.assert_array_equal(d.w, syn["dec"].w)


def test_static_decoder_beats_chance_on_synthetic(syn):
    from neuroshift.preprocessing.causal import smooth

    s = syn["train"][0]
    p = syn["dec"].predict_smoothed(smooth(s.stream.spikes, syn["cfg"]))
    assert M.r2_falcon(p, s.labels) > 0.5
