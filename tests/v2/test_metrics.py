"""Independent metric identities and masking checks for recorded-artifact analysis."""

import numpy as np
import pytest
from sklearn.metrics import r2_score

from benchmarks.neurobench.v2.report import bootstrap, metric


def test_primary_metric_matches_independent_sklearn_implementation():
    rng = np.random.default_rng(8)
    y = rng.normal(size=(500, 3))
    p = y + rng.normal(0, 0.3, y.shape)
    m = np.arange(500) % 3 != 0
    assert metric(y, p, m) == pytest.approx(r2_score(y[m], p[m], multioutput="variance_weighted"), abs=1e-13)


def test_paired_bootstrap_is_exactly_zero_for_identical_candidates():
    rng = np.random.default_rng(9)
    y = rng.normal(size=(500, 2))
    p = rng.normal(size=y.shape)
    m = np.ones(500, bool)
    result = bootstrap(y, p, p, m, 50, draws=100)
    np.testing.assert_array_equal(result["delta_U_ci95"], [0, 0])


def test_bootstrap_respects_mask_and_perfect_predictions():
    rng = np.random.default_rng(10)
    y = rng.normal(size=(500, 2))
    p = y.copy()
    u = np.zeros_like(y)
    m = np.arange(500) % 4 != 0
    first = bootstrap(y, p, u, m, 50, draws=100)
    y[~m] = 1e8
    p[~m] = -1e8
    u[~m] = 1e9
    second = bootstrap(y, p, u, m, 50, draws=100)
    assert first == second
    np.testing.assert_array_equal(first["r2_ci95"], [1, 1])
