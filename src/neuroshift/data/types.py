"""Session containers.

Neural data and behavioural labels are kept in separate objects on purpose. The replay
engine receives only a :class:`NeuralStream`. Labels live in :class:`SessionLabels` and are
read by the metrics module after replay, or by an explicitly budgeted supervised mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class NeuralStream:
    """What a deployed decoder can see: binned spike counts in time order."""

    session_id: str
    spikes: np.ndarray  # (T, C) spike counts per bin
    bin_s: float = 0.02
    trial_change: np.ndarray | None = None  # (T,) bool; task timing, not behaviour
    provenance: str = "real"  # "real" | "synthetic" | "perturbed:<name>"

    def __post_init__(self) -> None:
        if self.spikes.ndim != 2:
            raise ValueError(f"spikes must be 2-D (T, C), got shape {self.spikes.shape}")
        if not np.all(np.isfinite(self.spikes)):
            raise ValueError(f"session {self.session_id}: spikes contain NaN or inf")
        if np.any(self.spikes < 0):
            raise ValueError(f"session {self.session_id}: negative spike counts")
        if self.trial_change is not None and self.trial_change.shape != (self.spikes.shape[0],):
            raise ValueError("trial_change must have shape (T,)")

    @property
    def n_bins(self) -> int:
        return int(self.spikes.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.spikes.shape[1])


@dataclass(frozen=True)
class SessionLabels:
    """Ground truth. Never passed to the replay engine in unsupervised modes."""

    session_id: str
    kinematics: np.ndarray  # (T, D)
    eval_mask: np.ndarray  # (T,) bool, FALCON evaluation mask

    def __post_init__(self) -> None:
        if self.kinematics.ndim != 2:
            raise ValueError("kinematics must be 2-D (T, D)")
        if self.eval_mask.shape != (self.kinematics.shape[0],):
            raise ValueError("eval_mask must have shape (T,)")


@dataclass(frozen=True)
class Session:
    stream: NeuralStream
    labels: SessionLabels
    split: str  # "held_in_calib" | "minival" | "held_out_calib" | "synthetic"
    source_files: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.stream.n_bins != self.labels.kinematics.shape[0]:
            raise ValueError(
                f"session {self.stream.session_id}: {self.stream.n_bins} neural bins vs "
                f"{self.labels.kinematics.shape[0]} label bins"
            )

    @property
    def session_id(self) -> str:
        return self.stream.session_id


def concat_sessions(parts: list[Session], session_id: str) -> Session:
    """Join files of one session in time order (H1 splits sessions into 'sets')."""
    if not parts:
        raise ValueError("no parts")
    channels = {p.stream.n_channels for p in parts}
    if len(channels) != 1:
        raise ValueError(f"channel count differs across files of {session_id}: {channels}")
    tc = [
        p.stream.trial_change if p.stream.trial_change is not None else np.zeros(p.stream.n_bins, bool) for p in parts
    ]
    # A file boundary is a discontinuity: mark it as a trial change.
    for t in tc[1:]:
        if t.size:
            t[0] = True
    return Session(
        stream=NeuralStream(
            session_id=session_id,
            spikes=np.concatenate([p.stream.spikes for p in parts]),
            bin_s=parts[0].stream.bin_s,
            trial_change=np.concatenate(tc),
            provenance=parts[0].stream.provenance,
        ),
        labels=SessionLabels(
            session_id=session_id,
            kinematics=np.concatenate([p.labels.kinematics for p in parts]),
            eval_mask=np.concatenate([p.labels.eval_mask for p in parts]),
        ),
        split=parts[0].split,
        source_files=tuple(f for p in parts for f in p.source_files),
    )
