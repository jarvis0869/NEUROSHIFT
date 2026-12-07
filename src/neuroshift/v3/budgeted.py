"""Fixed-budget causal ridge paths; only already paid trial labels enter learning."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from neuroshift.v3.data import StreamingBase
from neuroshift.v3.residual import IDENTITY, PaidTrial, TrialRidge, solve_spd

BUDGETS = (0, 1, 2, 5, 10, 20)


def pack(matrix: np.ndarray) -> np.ndarray:
    return matrix[..., np.triu_indices(matrix.shape[-1])[0], np.triu_indices(matrix.shape[-1])[1]]


def unpack(vector: np.ndarray, width: int) -> np.ndarray:
    result = np.zeros((*vector.shape[:-1], width, width))
    i, j = np.triu_indices(width)
    result[..., i, j] = vector
    result[..., j, i] = vector
    return result


def fold(coef: np.ndarray, frozen: dict) -> tuple[np.ndarray, np.ndarray]:
    slope = coef[:-1] / frozen["scale"][:, None]
    return frozen["w"] + slope, coef[-1] - frozen["mean"] @ slope


class StreamingFull(StreamingBase):
    def __init__(self, frozen: dict, coef: np.ndarray):
        w, b = fold(coef, frozen)
        super().__init__(w, frozen["source_mean"])
        self.theta = IDENTITY.copy()
        self.theta[-1] = b

    def predict(self, counts: np.ndarray, block: int) -> np.ndarray:
        return self.step(counts, block, self.theta)


@dataclass
class RidgePath:
    """One cumulative trajectory; a smaller budget sees only its frozen prefix."""

    learner: TrialRidge
    snapshots: list[np.ndarray]
    events: list[dict]

    @classmethod
    def create(cls, prior: np.ndarray, penalty: np.ndarray, noise: float) -> RidgePath:
        model = TrialRidge(prior, penalty, noise)
        return cls(model, [model.coef.copy()], [])

    def coefficient(self, cap: int, start: int) -> np.ndarray:
        if cap not in BUDGETS or start <= self.learner.clock:
            raise PermissionError("unregistered budget or feedback affects an earlier bin")
        return self.snapshots[min(cap, len(self.snapshots) - 1)]

    def observe(self, x: np.ndarray, event: PaidTrial, base: np.ndarray | None = None) -> dict:
        if len(self.snapshots) > 20:
            raise PermissionError("twenty-query cap")
        started = time.perf_counter_ns()
        m, now = self.learner, event.available
        if event.end > now or now < m.clock or event.start <= m.clock or len(x) != len(event.valid):
            raise PermissionError("feedback chronology or shape violated")
        count = int(event.valid.sum())
        xx = x[event.valid].T @ x[event.valid]
        y = event.y[event.valid] if base is None else event.y[event.valid] - base[event.valid]
        xy = x[event.valid].T @ y
        gram_ms = (time.perf_counter_ns() - started) / 1e6
        solving = time.perf_counter_ns()
        if count:
            m.precision += xx / (count * m.noise)
            m.information += xy / (count * m.noise)
            m.coef, m.diagnostic = solve_spd(m.precision, m.information)
        solve_ms = (time.perf_counter_ns() - solving) / 1e6
        m.clock = now
        record = dict(
            trial_id=event.trial_id,
            start=event.start,
            end=event.end,
            available=now,
            effective_after=now,
            count=count,
            target_scalars=event.target_scalars,
            target_change_indices=event.target_change_indices,
            **m.diagnostic,
            gram_ms=gram_ms,
            solve_condition_ms=solve_ms,
            update_ms=(time.perf_counter_ns() - started) / 1e6,
        )
        m.events.append(record)
        self.snapshots.append(m.coef.copy())
        self.events.append(record)
        return dict(xx=xx, xy=xy, count=count)


class BudgetBroker:
    """Evaluator-private target owner; models never receive this object or a Case."""

    def __init__(
        self,
        trials: np.ndarray,
        ids: np.ndarray,
        y: np.ndarray,
        valid: np.ndarray,
        target: np.ndarray,
        cursor: np.ndarray,
    ):
        self._trials, self._ids = trials, ids
        self._y, self._valid, self._target, self._cursor = y, valid, target, cursor
        self.used: set[int] = set()

    def reveal(self, i: int, now: int) -> tuple[PaidTrial, dict, dict]:
        if (
            i < 0
            or i >= len(self._trials)
            or (i + 1) % 5
            or i >= 100
            or i != 5 * (len(self.used) + 1) - 1
            or i in self.used
        ):
            raise PermissionError("not a registered completed last-of-five query")
        a, b = map(int, self._trials[i])
        if now < b - 1 or len(self.used) >= 20:
            raise PermissionError("query before completion or beyond cap")
        self.used.add(i)
        target = self._target[a:b]
        starts = np.r_[0, np.flatnonzero(np.any(np.diff(target, axis=0) != 0, axis=1)) + 1]
        event = PaidTrial(
            int(self._ids[i]), a, b - 1, now, self._y[a:b].copy(), self._valid[a:b].copy(), 2 * len(starts), len(starts)
        )
        # Lossless task-feedback payload and observed cursor permit a separate
        # audit of derived labels and validity, without saving neural recordings.
        payload = dict(starts=starts, targets=target[starts], cursor=self._cursor[a:b].copy())
        record = dict(
            trial_id=event.trial_id,
            index=i,
            start=a,
            end=b - 1,
            available=now,
            effective_after=now,
            target_scalars=event.target_scalars,
            target_change_indices=event.target_change_indices,
            derived_label_vectors=int(event.valid.sum()),
            trial_bins=b - a,
            duration_seconds=(b - a) * 0.02,
            compressed_target_payload_bytes=payload["starts"].nbytes + payload["targets"].nbytes,
            materialized_label_array_bytes=event.y.nbytes + event.valid.nbytes,
            observed_cursor_bytes=payload["cursor"].nbytes,
        )
        return event, record, payload
