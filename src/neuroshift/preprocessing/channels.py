"""Explicit missing-channel handling.

A channel that is absent or dead in a stream is replaced by its training mean rate, which makes
its normalised input zero: the decoder then ignores it instead of reading a large negative
z-score. The substitution is recorded, never silent.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from neuroshift.data.types import NeuralStream


def fill_missing_channels(
    stream: NeuralStream, missing: np.ndarray, train_mean_counts: np.ndarray
) -> tuple[NeuralStream, dict[str, list[int]]]:
    """Replace listed channels with their training mean count per bin."""
    missing = np.asarray(missing, dtype=int)
    if missing.size and (missing.min() < 0 or missing.max() >= stream.n_channels):
        raise ValueError("missing channel index out of range")
    spikes = stream.spikes.copy()
    spikes[:, missing] = train_mean_counts[missing][None, :]
    out = replace(stream, spikes=spikes, provenance=f"{stream.provenance}+filled")
    return out, {"filled_channels": missing.tolist()}


def silent_channels(spikes: np.ndarray, min_count: int = 1) -> np.ndarray:
    """Channels with fewer than ``min_count`` spikes in the given (past) data."""
    return np.flatnonzero(spikes.sum(axis=0) < min_count)
