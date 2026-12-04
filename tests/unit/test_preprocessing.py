import numpy as np
import pytest

from neuroshift.data.types import NeuralStream
from neuroshift.preprocessing.causal import (
    FeatureConfig,
    NormParams,
    StreamingFeatures,
    causal_filter,
    exp_kernel,
    features_from_smoothed,
    lag_stack,
    smooth,
)
from neuroshift.preprocessing.channels import fill_missing_channels, silent_channels

rng = np.random.default_rng(0)


def test_kernel_matches_falcon_definition():
    k = exp_kernel(240.0, 20.0)
    assert len(k) == 12  # arange(0, 240, 20)
    assert np.isclose(k.sum(), 1.0)
    assert np.all(np.diff(k) < 0)


def test_causal_filter_matches_convolution():
    x = rng.poisson(2.0, size=(200, 5)).astype(float)
    k = exp_kernel()
    ref = np.stack([np.convolve(x[:, c], k, mode="full")[:200] for c in range(5)], axis=1)
    np.testing.assert_allclose(causal_filter(x, k), ref)


@pytest.mark.parametrize("fn", ["smooth", "features"])
def test_no_future_information(fn):
    """Changing bins after t must not change any output at or before t."""
    cfg = FeatureConfig(n_lags=4)
    x = rng.poisson(2.0, size=(300, 6)).astype(float)
    y = x.copy()
    y[150:] = rng.poisson(9.0, size=(150, 6))
    norm = NormParams(np.ones(6), np.ones(6) * 2)

    def f(z):
        s = smooth(z, cfg)
        return s if fn == "smooth" else features_from_smoothed(s, norm, cfg)

    np.testing.assert_array_equal(f(x)[:150], f(y)[:150])
    assert not np.allclose(f(x)[150:], f(y)[150:])


@pytest.mark.parametrize("stride", [1, 4])
def test_streaming_equals_batch(stride):
    cfg = FeatureConfig(n_lags=3, lag_stride=stride)
    x = rng.poisson(3.0, size=(120, 4)).astype(float)
    norm = NormParams(rng.normal(size=4), rng.uniform(0.5, 2, size=4))
    batch = features_from_smoothed(smooth(x, cfg), norm, cfg)
    sf = StreamingFeatures(4, cfg)
    stream = []
    for t in range(len(x)):
        sf.push(x[t])
        stream.append(sf.features(norm))
    np.testing.assert_allclose(np.array(stream), batch, atol=1e-12)


def test_lag_stack_layout():
    z = np.arange(10, dtype=float).reshape(5, 2)
    out = lag_stack(z, 2)
    np.testing.assert_array_equal(out[3], [6, 7, 4, 5])
    np.testing.assert_array_equal(out[0], [0, 1, 0, 0])


def test_stream_validation_rejects_bad_input():
    with pytest.raises(ValueError):
        NeuralStream("s", np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError):
        NeuralStream("s", np.array([[1.0, -1.0]]))
    with pytest.raises(ValueError):
        NeuralStream("s", np.ones(5))


def test_missing_channels_filled_with_training_mean():
    s = NeuralStream("s", rng.poisson(2.0, size=(50, 4)).astype(float))
    mean = np.array([1.0, 2.0, 3.0, 4.0])
    out, info = fill_missing_channels(s, np.array([2]), mean)
    assert np.all(out.spikes[:, 2] == 3.0)
    np.testing.assert_array_equal(out.spikes[:, [0, 1, 3]], s.spikes[:, [0, 1, 3]])
    assert info["filled_channels"] == [2]
    assert "filled" in out.provenance
    with pytest.raises(ValueError):
        fill_missing_channels(s, np.array([7]), mean)


def test_silent_channels():
    x = np.ones((10, 3))
    x[:, 1] = 0
    assert silent_channels(x).tolist() == [1]


def test_strided_lags_are_causal_and_placed():
    z = np.arange(20, dtype=float).reshape(10, 2)
    out = lag_stack(z, 3, stride=2)
    np.testing.assert_array_equal(out[5], [10, 11, 6, 7, 2, 3])
    np.testing.assert_array_equal(out[3], [6, 7, 2, 3, 0, 0])
