"""Frozen rank-two residual features and mean-trial ridge updates.

Only paid Feedback objects enter the learner. No task/session object, memory bank,
calibration policy or secondary-stage experiment is implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from neuroshift.v3.data import StreamingBase

IDENTITY = np.r_[np.eye(2), np.zeros((1, 2))]


def solve_spd(precision: np.ndarray, information: np.ndarray) -> tuple[np.ndarray, dict]:
    if not np.isfinite(precision).all() or not np.isfinite(information).all():
        raise FloatingPointError("nonfinite penalized system")
    eig = np.linalg.eigvalsh(precision)
    condition = float(eig[-1] / eig[0]) if eig[0] > 0 else float("inf")
    if eig[0] <= 0 or condition > 1e12:
        raise FloatingPointError(f"penalized system condition={condition}")
    # A coordinate change for computation only. Transform the entire system,
    # preserving the canonical prior/objective and returning canonical coefficients.
    scale = np.sqrt(np.diag(precision))
    balanced = precision / scale[:, None] / scale[None, :]
    coef = cho_solve(cho_factor(balanced, lower=True), information / scale[:, None]) / scale[:, None]
    residual = float(np.linalg.norm(precision @ coef - information) / max(np.linalg.norm(information), 1e-30))
    if not np.isfinite(coef).all() or residual > 1e-8:
        raise FloatingPointError("penalized solve residual exceeded1e-8")
    return coef, dict(condition=condition, condition_warning=condition > 1e8, relative_residual=residual, jitter=0.0)


@dataclass
class Projection:
    mean: np.ndarray
    matrix: np.ndarray
    eigenvalues: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) @ self.matrix, -8, 8)


def whiten(mean: np.ndarray, covariance: np.ndarray, rank: int, prefix: np.ndarray | None = None) -> Projection:
    values, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
    order = np.argsort(values, kind="stable")[::-1][:rank]
    values, vectors = values[order], vectors[:, order]
    if len(values) != rank or np.any(values < 1e-6):
        raise ValueError(f"source representation lacks prescribed rank/eigenvalue floor: {values.tolist()}")
    for j in range(rank):
        pivot = int(np.argmax(np.abs(vectors[:, j])))
        if vectors[pivot, j] < 0:
            vectors[:, j] *= -1
    matrix = vectors / np.sqrt(values)[None, :]
    if prefix is not None:
        matrix = prefix @ matrix
    return Projection(mean, matrix, values)


def neural_projection(mean: np.ndarray, covariance: np.ndarray, w: np.ndarray) -> tuple[Projection, np.ndarray]:
    sd = np.sqrt(np.maximum(np.diag(covariance), 0))
    positive = sd[sd > 0]
    floor = max(1e-6, 1e-3 * float(np.median(positive))) if len(positive) else 1e-6
    scale = np.where(sd == 0, 1.0, np.maximum(sd, floor))
    a = scale[:, None] * w
    u, singular, _ = np.linalg.svd(a, full_matrices=False)
    rank = int(np.sum(singular > (singular[0] * 1e-10 if len(singular) else 0)))
    q = np.eye(len(mean)) - u[:, :rank] @ u[:, :rank].T
    standardized_covariance = covariance / scale[:, None] / scale[None, :]
    projection = whiten(mean, q @ standardized_covariance @ q, 2, q / scale[:, None])
    return projection, scale


def quadratic(v: np.ndarray) -> np.ndarray:
    return np.c_[v[:, 0] ** 2 - v[:, 1] ** 2, 2 * v[:, 0] * v[:, 1]]


def design(v: np.ndarray, z: np.ndarray | None = None) -> np.ndarray:
    phi = np.c_[v, np.ones(len(v))]
    return phi if z is None else np.c_[phi, z]


@dataclass(frozen=True)
class PaidTrial:
    trial_id: int
    start: int
    end: int
    available: int
    y: np.ndarray
    valid: np.ndarray
    target_scalars: int
    target_change_indices: int


class PrimaryBroker:
    """Private evaluator/broker owns labels; learner never receives this object."""

    def __init__(self, trials: np.ndarray, ids: np.ndarray, y: np.ndarray, valid: np.ndarray, target: np.ndarray):
        self._trials, self._ids = trials, ids
        self._y, self._valid, self._target = y, valid, target
        self.used: set[int] = set()

    def reveal(self, i: int, now: int) -> PaidTrial:
        if i < 0 or i >= len(self._trials) or (i + 1) % 5 or i >= 50 or i in self.used or len(self.used) >= 10:
            raise PermissionError("primary query is not the registered last-of-five prefix")
        a, b = self._trials[i]
        if now < b - 1:
            raise PermissionError("trial not complete")
        self.used.add(i)
        target = self._target[a:b]
        changes = 1 + int(np.any(np.diff(target, axis=0) != 0, axis=1).sum())
        return PaidTrial(
            int(self._ids[i]),
            int(a),
            int(b - 1),
            now,
            self._y[a:b].copy(),
            self._valid[a:b].copy(),
            2 * changes,
            changes,
        )


class TrialRidge:
    def __init__(self, prior: np.ndarray, penalty: np.ndarray, noise: float):
        if noise <= 0 or np.any(penalty <= 0):
            raise ValueError("invalid fixed ridge setting")
        self.prior, self.penalty, self.noise = prior.copy(), np.asarray(penalty, dtype=float).copy(), noise
        self.precision = np.diag(self.penalty)
        self.information = self.precision @ prior
        self.coef, self.diagnostic = solve_spd(self.precision, self.information)
        self.clock = -1
        self.events: list[dict] = []

    def predict(self, x: np.ndarray, start: int) -> np.ndarray:
        if start <= self.clock:
            raise PermissionError("feedback cannot change the same or earlier bin")
        return x @ self.coef

    def observe(self, x: np.ndarray, event: PaidTrial, now: int, base: np.ndarray | None = None) -> dict:
        if event.available > now or event.end > event.available or now < self.clock or event.start <= self.clock:
            raise PermissionError("feedback chronology violated")
        mask = event.valid
        count = int(mask.sum())
        if len(x) != len(mask):
            raise ValueError("design and paid label length differ")
        xx = x[mask].T @ x[mask]
        y = event.y[mask] if base is None else event.y[mask] - base[mask]
        xy = x[mask].T @ y
        if count:
            self.precision += xx / (count * self.noise)
            self.information += xy / (count * self.noise)
            self.coef, self.diagnostic = solve_spd(self.precision, self.information)
        self.clock = now
        record = dict(
            trial_id=event.trial_id,
            start=event.start,
            end=event.end,
            available=event.available,
            effective_after=now,
            count=count,
            target_scalars=event.target_scalars,
            target_change_indices=event.target_change_indices,
            **self.diagnostic,
        )
        self.events.append(record)
        return dict(xx=xx, xy=xy, count=count)


class StreamingResidual(StreamingBase):
    """Same causal filter/normalization as the accepted base, plus frozen z."""

    def __init__(self, w: np.ndarray, mean: np.ndarray, projection: Projection, coef: np.ndarray):
        super().__init__(w, mean)
        self.projection, self.coef = projection, coef

    def step_residual(self, counts: np.ndarray, block: int) -> np.ndarray:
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
        x = sm - self.mean
        v = x @ self.w
        z = self.projection.transform(x[None, :])[0]
        return np.r_[v, 1.0, z] @ self.coef
