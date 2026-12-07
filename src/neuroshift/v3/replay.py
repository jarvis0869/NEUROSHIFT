"""Trial-boundary feedback replay. Labels stay with the broker and evaluator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroshift.v3.learning import AffineRLS, Evidence, Feedback, VerifiedLearner


@dataclass
class TrialStatistics:
    ids: np.ndarray
    start: np.ndarray
    end: np.ndarray
    query_xx: np.ndarray
    query_count: np.ndarray
    xx: np.ndarray
    xy: np.ndarray
    yy: np.ndarray
    sum_y: np.ndarray
    count: np.ndarray
    energy: np.ndarray
    target_scalars: np.ndarray
    index_scalars: np.ndarray


class FeedbackBroker:
    def __init__(self, stats: TrialStatistics, budget: int):
        self.stats, self.budget = stats, budget
        self.used: set[int] = set()

    def reveal(self, trial: int, now: int) -> Feedback:
        if len(self.used) >= self.budget or trial in self.used or self.stats.end[trial] - 1 > now:
            raise PermissionError("feedback budget, duplicate or availability violation")
        self.used.add(trial)
        s = self.stats
        return Feedback(
            int(s.ids[trial]),
            int(s.start[trial]),
            int(s.end[trial]) - 1,
            now,
            s.xx[trial],
            s.xy[trial],
            s.yy[trial],
            int(s.count[trial]),
            int(s.target_scalars[trial]),
            int(s.count[trial]),
        )


def trial_statistics(
    velocity: np.ndarray,
    labels: np.ndarray,
    valid: np.ndarray,
    targets: np.ndarray,
    trials: np.ndarray,
    ids: np.ndarray,
) -> TrialStatistics:
    """Evaluator only; target-bearing sufficient statistics never enter query selection."""
    xx, xy, yy, sy, nn, energy, payload, indices = [], [], [], [], [], [], [], []
    qxx, qcount = [], []
    for a, b in trials:
        all_phi = np.c_[velocity[a:b], np.ones(b - a)]
        qxx.append(all_phi.T @ all_phi)
        qcount.append(b - a)
        ok = valid[a:b]
        phi = np.c_[velocity[a:b][ok], np.ones(int(ok.sum()))]
        y = labels[a:b][ok]
        xx.append(phi.T @ phi)
        xy.append(phi.T @ y)
        yy.append(np.sum(y * y, 0))
        sy.append(y.sum(0))
        nn.append(len(y))
        energy.append(float(np.mean(np.sum(velocity[a:b] ** 2, 1))))
        changes = 1 + int(np.any(np.diff(targets[a:b], axis=0) != 0, axis=1).sum())
        payload.append(2 * changes)
        indices.append(changes)
    return TrialStatistics(
        ids,
        trials[:, 0],
        trials[:, 1],
        np.asarray(qxx).reshape(-1, 3, 3),
        np.asarray(qcount),
        np.asarray(xx).reshape(-1, 3, 3),
        np.asarray(xy).reshape(-1, 3, 2),
        np.asarray(yy).reshape(-1, 2),
        np.asarray(sy).reshape(-1, 2),
        np.asarray(nn),
        np.asarray(energy),
        np.asarray(payload),
        np.asarray(indices),
    )


def aggregate_r2(stats: TrialStatistics, theta: np.ndarray, mask: np.ndarray) -> float | None:
    if not mask.any():
        return None
    count = int(stats.count[mask].sum())
    if count < 2:
        return None
    xx, xy, yy = stats.xx[mask].sum(0), stats.xy[mask].sum(0), stats.yy[mask].sum(0)
    denominator = yy - stats.sum_y[mask].sum(0) ** 2 / count
    if np.any(denominator <= 1e-10):
        return None
    sse = np.sum(theta * (xx @ theta), axis=0) - 2 * np.sum(theta * xy, axis=0) + yy
    return float(np.mean(1 - sse / denominator))


def replay_trials(
    stats: TrialStatistics,
    prior: list[tuple[Evidence, float]],
    forgetting: float,
    noise: float,
    schedule: str,
    seed: int,
    period: int = 5,
    budget: int = 20,
    verify: bool = True,
    global_offset: int = 0,
) -> dict:
    """All schedules query at common opportunities, selecting within the last period trials.

    The candidate pool consists only of completed trials since the last opportunity.
    Its information score depends on neural predictions and the RLS covariance, never
    labels or trial success. Updates affect trials strictly after the opportunity.
    """
    rls = AffineRLS(forgetting, noise)
    first = global_offset + int(stats.start[0]) if len(stats.start) else global_offset
    rls.load(prior, first)
    learner = VerifiedLearner(rls, verify)
    broker = FeedbackBroker(stats, budget)
    rng = np.random.default_rng(seed)
    snapshots = [learner.deployed.copy()]
    covariances = [learner.deployed_covariance.copy()]
    deployment = np.empty((len(stats.ids), 3, 2))
    variance = np.empty(len(stats.ids))
    selected: list[int] = []
    for i in range(len(stats.ids)):
        deployment[i] = learner.deployed
        variance[i] = noise * (
            1 + np.trace(learner.deployed_covariance @ stats.query_xx[i]) / max(stats.query_count[i], 1)
        )
        if (i + 1) % period or len(selected) >= budget:
            continue
        pool = np.arange(i - period + 1, i + 1)
        if schedule == "uncertainty":
            # xx and count refer to all observed bin predictions, not evaluator-valid target bins.
            scores = [learner.expected_information(stats.query_xx[j], int(stats.query_count[j])) for j in pool]
            chosen = int(pool[int(np.argmax(scores))])
        elif schedule == "random":
            chosen = int(rng.choice(pool))
        elif schedule == "fixed":
            chosen = i
        else:
            raise ValueError("unknown query schedule")
        event = broker.reveal(chosen, int(stats.end[i]) - 1)
        # Add session offsets only for chronology, not as model features.
        event = Feedback(
            event.trial,
            event.start + global_offset,
            event.end + global_offset,
            event.available + global_offset,
            event.xx,
            event.xy,
            event.yy,
            event.count,
            event.target_scalars,
            event.label_vectors,
        )
        learner.observe(event, int(stats.end[i]) - 1 + global_offset)
        selected.append(chosen)
        snapshots.append(learner.deployed.copy())
        covariances.append(learner.deployed_covariance.copy())
    common = np.arange(len(stats.ids)) >= period * budget
    curve = [aggregate_r2(stats, t, common) for t in snapshots]
    return dict(
        coefficients=np.asarray(snapshots),
        covariances=np.asarray(covariances),
        deployment=deployment,
        variance=variance,
        queries=selected,
        curve=curve,
        events=learner.events,
        target_scalars=int(stats.target_scalars[selected].sum()),
        target_change_indices=int(stats.index_scalars[selected].sum()),
        derived_label_vectors=int(stats.count[selected].sum()),
        evidence=learner.evidence(np.zeros(10), global_offset + (int(stats.end[-1]) if len(stats.end) else 0), ""),
    )
