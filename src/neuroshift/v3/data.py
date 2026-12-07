"""DEV-only PRI-T loader; no held-out file is opened, hashed or deserialised."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import lfilter


@dataclass
class NeuralRecording:
    date: str
    counts: np.ndarray
    cursor: np.ndarray
    blocks: np.ndarray
    trials: np.ndarray
    clock: np.ndarray
    recorded_velocity: np.ndarray
    trial_ids: np.ndarray
    excluded_trials: list[dict]


@dataclass
class TaskLabels:
    target: np.ndarray
    direction: np.ndarray
    valid: np.ndarray
    success: np.ndarray


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_dev(root: Path, manifest: dict, date: str) -> tuple[NeuralRecording, TaskLabels]:
    # Check role before path lookup, filesystem access or SciPy import of the actual file.
    records = {v["date"]: v for v in manifest["files"] if v["split"] == "DEV"}
    if date not in records or not "2016-09-26" <= date <= "2018-12-31":
        raise PermissionError("not an allowlisted DEV date")
    record = records[date]
    path = root / record["relative_path"]
    if not path.resolve().is_relative_to(root.resolve()):
        raise PermissionError("data path escaped the DEV root")
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError("PRI-T input integrity mismatch")
    d = loadmat(path)["dataset"][0][0]
    required = {"TX", "cursorPos", "targetPos", "blockNums", "sysClock", "trialEpochs", "isSuccessful"}
    if not required <= set(d.dtype.names or ()):
        raise ValueError("unverified MATLAB field layout")
    counts = np.asarray(d["TX"], float)
    cursor = np.asarray(d["cursorPos"], float)
    target = np.asarray(d["targetPos"], float)
    blocks = np.asarray(d["blockNums"]).ravel().astype(int)
    clock = np.asarray(d["sysClock"], float).ravel()
    epochs = np.asarray(d["trialEpochs"], float)
    # Confirmed on the restored first DEV file; MATLAB inclusive indices become Python half-open.
    trials = np.c_[epochs[:, 0] - 1, epochs[:, 1]].astype(int)
    if counts.shape != (len(clock), 192) or cursor.shape != (len(clock), 2) or target.shape != cursor.shape:
        raise ValueError("shape mismatch")
    if not np.isfinite(counts).all() or np.any(counts < 0) or not np.isfinite(cursor).all():
        raise ValueError("invalid causal observations")
    keep, excluded = [], []
    for trial_id, (a, b) in enumerate(trials):
        reason = None
        if a < 0 or b > len(clock) or a >= b:
            reason = "incomplete_or_out_of_bounds"
        elif np.any(blocks[a:b] != blocks[a]):
            reason = "recording_block_boundary"
        if reason is None:
            keep.append(trial_id)
        else:
            excluded.append(dict(trial=trial_id, start=int(a), end=int(b), reason=reason))
    ids = np.asarray(keep, dtype=int)
    trials = trials[ids]
    if np.any(trials[1:, 0] < trials[:-1, 1]):
        raise ValueError("overlapping complete trials")
    if not 19.9 <= np.median(np.diff(clock)) <= 20.1:
        raise ValueError("not20ms bins")
    delta = target - cursor
    norm = np.linalg.norm(delta, axis=1)
    valid = np.isfinite(delta).all(1) & (norm > 1e-8)
    direction = np.zeros_like(delta)
    direction[valid] = delta[valid] / norm[valid, None]
    return (
        NeuralRecording(date, counts, cursor, blocks, trials, clock, np.asarray(d["decVel"], float), ids, excluded),
        TaskLabels(target, direction, valid, np.asarray(d["isSuccessful"]).ravel()),
    )


def causal_features(counts: np.ndarray, blocks: np.ndarray, source_mean: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    kernel = np.exp(-0.5 * (np.arange(int(4 * sigma) + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    result = np.empty_like(counts, dtype=float)
    mean = source_mean.copy()
    edges = np.r_[0, np.flatnonzero(np.diff(blocks) != 0) + 1, len(blocks)]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        smoothed = lfilter(kernel, [1.0], counts[a:b], axis=0)
        result[a:b] = smoothed - mean
        mean = smoothed.mean(0)  # available only for the next completed block
    return result


def read_manifest(path: Path) -> dict:
    m = json.loads(path.read_text())
    if not m["files"] or any(r["split"] != "DEV" for r in m["files"]):
        raise PermissionError("execution manifest must contain DEV only")
    return m


class StreamingBase:
    """Complete per-bin half-Gaussian, prior-block mean, frozen readout and affine path."""

    def __init__(self, w: np.ndarray, mean: np.ndarray, sigma: float = 2.0):
        self.w, self.mean = w, mean.copy()
        self.kernel = np.exp(-0.5 * (np.arange(int(4 * sigma) + 1) / sigma) ** 2)
        self.kernel /= self.kernel.sum()
        self.buffer = np.zeros((len(self.kernel), len(mean)))
        self.sum = np.zeros(len(mean))
        self.count = 0
        self.block: int | None = None

    def step(self, counts: np.ndarray, block: int, theta: np.ndarray) -> np.ndarray:
        if self.block != block:
            if self.count:
                self.mean = self.sum / self.count
            self.block = block
            self.buffer[:] = 0
            self.sum[:] = 0
            self.count = 0
        self.buffer[1:] = self.buffer[:-1]
        self.buffer[0] = counts
        sm = self.kernel @ self.buffer
        self.sum += sm
        self.count += 1
        velocity = (sm - self.mean) @ self.w
        return np.r_[velocity, 1.0] @ theta
