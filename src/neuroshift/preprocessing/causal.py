"""Causal preprocessing.

Every function here uses bins 0..t to produce the feature at bin t. ``tests/unit`` checks this
by changing future bins and asserting that past outputs do not change, and checks that the
streaming implementation equals the batch implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEURAL_TAU_MS = 240.0  # FALCON H1 baseline (decoder_demos/filtering.py)


def exp_kernel(tau_ms: float = NEURAL_TAU_MS, bin_ms: float = 20.0, extent: int = 1) -> np.ndarray:
    """Truncated exponential kernel, normalised to sum 1 (FALCON's apply_exponential_filter)."""
    t = np.arange(0, extent * tau_ms, bin_ms)
    k = np.exp(-t / tau_ms)
    return k / k.sum()


def causal_filter(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """y[t] = sum_j kernel[j] * x[t-j], with x[<0] = 0. Shape (T, C) -> (T, C)."""
    t_len = x.shape[0]
    y = np.zeros_like(x, dtype=np.float64)
    for j, kj in enumerate(kernel):
        if j >= t_len:
            break
        y[j:] += kj * x[: t_len - j]
    return y


def lag_stack(z: np.ndarray, n_lags: int, stride: int = 1) -> np.ndarray:
    """Concatenate z[t], z[t-stride], ..., z[t-(n_lags-1)*stride]; missing past is zero.

    (T, C) -> (T, C*n_lags).
    """
    t_len, c = z.shape
    out = np.zeros((t_len, c * n_lags))
    for k in range(n_lags):
        d = k * stride
        if d < t_len:
            out[d:, k * c : (k + 1) * c] = z[: t_len - d]
    return out


@dataclass
class NormParams:
    mean: np.ndarray
    std: np.ndarray

    def copy(self) -> NormParams:
        return NormParams(self.mean.copy(), self.std.copy())

    @staticmethod
    def fit(s: np.ndarray, min_std: float = 1e-3) -> NormParams:
        return NormParams(s.mean(axis=0), np.maximum(s.std(axis=0), min_std))


@dataclass(frozen=True)
class FeatureConfig:
    tau_ms: float = NEURAL_TAU_MS
    n_lags: int = 1
    bin_ms: float = 20.0
    lag_stride: int = 1  # bins between successive lags

    @property
    def history_bins(self) -> int:
        """Past bins (beyond the current one) that a feature at t depends on, excluding smoothing."""
        return (self.n_lags - 1) * self.lag_stride


def smooth(spikes: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    return causal_filter(spikes, exp_kernel(cfg.tau_ms, cfg.bin_ms))


def features_from_smoothed(s: np.ndarray, norm: NormParams, cfg: FeatureConfig) -> np.ndarray:
    z = (s - norm.mean[None, :]) / norm.std[None, :]
    return lag_stack(z, cfg.n_lags, cfg.lag_stride)


class StreamingFeatures:
    """Bin-by-bin version of ``smooth`` + ``features_from_smoothed``.

    Holds raw spikes for the filter and smoothed rates for the lags. Normalisation is applied
    when features are read, so an accepted normalisation update affects all lags consistently.
    """

    def __init__(self, n_channels: int, cfg: FeatureConfig):
        self.cfg = cfg
        self.kernel = exp_kernel(cfg.tau_ms, cfg.bin_ms)
        self.raw = np.zeros((len(self.kernel), n_channels))
        self.smoothed = np.zeros((cfg.history_bins + 1, n_channels))
        self.seen = 0

    def push(self, spikes_t: np.ndarray) -> np.ndarray:
        """Add one bin; return its smoothed rate."""
        self.seen += 1
        self.raw = np.roll(self.raw, 1, axis=0)
        self.raw[0] = spikes_t
        s_t = self.kernel @ self.raw
        self.smoothed = np.roll(self.smoothed, 1, axis=0)
        self.smoothed[0] = s_t
        return s_t

    def features(self, norm: NormParams) -> np.ndarray:
        z = (self.smoothed - norm.mean[None, :]) / norm.std[None, :]
        # Lags not yet observed must be zero after normalisation, matching lag_stack.
        z[self.seen :] = 0.0
        return z[:: self.cfg.lag_stride].reshape(-1)
