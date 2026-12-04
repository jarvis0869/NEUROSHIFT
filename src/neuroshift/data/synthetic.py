"""Synthetic sessions for correctness tests only.

These data are never used as evidence about decoding real neural activity. They have a known
generative model, so tests can check that a decoder recovers it and that adaptation reacts to
known shifts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroshift.data.types import NeuralStream, Session, SessionLabels


@dataclass(frozen=True)
class SyntheticSpec:
    n_channels: int = 48
    n_dims: int = 2
    n_bins: int = 6000
    base_rate_hz: float = 15.0
    tuning_strength: float = 0.8
    bin_s: float = 0.02
    trial_bins: int = 100


def make_tuning(spec: SyntheticSpec, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Log-linear tuning: rate = base * exp(b + W v)."""
    w = rng.normal(0, spec.tuning_strength, size=(spec.n_dims, spec.n_channels))
    b = rng.normal(0, 0.3, size=spec.n_channels)
    return w, b


def make_velocity(spec: SyntheticSpec, rng: np.random.Generator) -> np.ndarray:
    """Smooth bell-shaped reaches with random directions, separated by still periods."""
    v = np.zeros((spec.n_bins, spec.n_dims))
    t = np.arange(spec.trial_bins)
    profile = np.sin(np.pi * t / spec.trial_bins) ** 2
    for start in range(0, spec.n_bins - spec.trial_bins, spec.trial_bins + 20):
        d = rng.normal(size=spec.n_dims)
        d /= np.linalg.norm(d)
        v[start : start + spec.trial_bins] = profile[:, None] * d[None, :] * rng.uniform(0.5, 1.5)
    return v


def make_session(
    spec: SyntheticSpec,
    tuning: tuple[np.ndarray, np.ndarray],
    seed: int,
    session_id: str,
    gain: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> Session:
    """One session. ``gain`` and ``offset`` (per channel, log-rate units) model recording drift."""
    rng = np.random.default_rng(seed)
    w, b = tuning
    v = make_velocity(spec, rng)
    log_rate = b[None, :] + v @ w
    if offset is not None:
        log_rate = log_rate + offset[None, :]
    rate = spec.base_rate_hz * np.exp(log_rate) * spec.bin_s
    if gain is not None:
        rate = rate * gain[None, :]
    spikes = rng.poisson(rate).astype(np.float64)
    still = np.all(np.abs(v) < 1e-3, axis=1)
    tc = np.zeros(spec.n_bins, dtype=bool)
    tc[:: spec.trial_bins + 20] = True
    tc[0] = False
    return Session(
        stream=NeuralStream(session_id, spikes, spec.bin_s, tc, provenance="synthetic"),
        labels=SessionLabels(session_id, v, ~still | True),
        split="synthetic",
    )


def drifting_sessions(
    n_sessions: int, seed: int = 0, spec: SyntheticSpec | None = None, drift_per_session: float = 0.15
) -> list[Session]:
    """Sessions whose per-channel log-rate offset follows a random walk (natural-drift stand-in)."""
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(seed)
    tuning = make_tuning(spec, rng)
    offset = np.zeros(spec.n_channels)
    out = []
    for i in range(n_sessions):
        out.append(make_session(spec, tuning, seed * 1000 + i, f"syn{i}", offset=offset.copy()))
        offset = offset + rng.normal(0, drift_per_session, size=spec.n_channels)
    return out
