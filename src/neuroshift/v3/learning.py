"""Small affine RLS, transactional verification and evidence-only memory.

No neural decoder runtime uses an LLM. Targets enter only through ``Feedback``.
The six affine coefficients map the frozen two-dimensional decoder output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IDENTITY = np.r_[np.eye(2), np.zeros((1, 2))]


@dataclass
class Evidence:
    key: np.ndarray
    precision: np.ndarray
    information: np.ndarray
    available_bin: int
    session: str
    queries: int


class AffineRLS:
    def __init__(self, forgetting: float = 1.0, noise: float = 1.0, strength: float = 1.0):
        if not 0 < forgetting <= 1 or min(noise, strength) <= 0:
            raise ValueError("invalid RLS settings")
        self.forgetting, self.noise, self.strength = forgetting, noise, strength
        self.precision = np.eye(3) * strength
        self.information = self.precision @ IDENTITY

    @property
    def covariance(self) -> np.ndarray:
        return np.linalg.solve(self.precision, np.eye(3))

    @property
    def coefficients(self) -> np.ndarray:
        return np.linalg.solve(self.precision, self.information)

    def observe(self, xx: np.ndarray, xy: np.ndarray, count: int) -> None:
        if count <= 0:
            return
        # Each queried trial is one information unit, not count independent confirmations.
        self.precision = (
            self.forgetting * self.precision
            + (1 - self.forgetting) * self.strength * np.eye(3)
            + xx / (count * self.noise)
        )
        self.information = (
            self.forgetting * self.information
            + (1 - self.forgetting) * self.strength * IDENTITY
            + xy / (count * self.noise)
        )
        if not np.isfinite(self.information).all() or np.linalg.eigvalsh(self.precision).min() <= 0:
            raise FloatingPointError("nonfinite or nonpositive RLS state")

    def load(self, evidence: list[tuple[Evidence, float]], now: int) -> None:
        for item, weight in evidence:
            if item.available_bin >= now or weight < 0:
                raise PermissionError("memory not chronologically available")
            self.precision += weight * item.precision
            self.information += weight * item.information


def choose_memory(
    bank: list[Evidence],
    key: np.ndarray,
    kind: str,
    radius: float,
    rng: np.random.Generator,
) -> list[tuple[Evidence, float]]:
    if not bank or kind == "none":
        return []
    if kind == "carry_all":
        return [(e, 1.0) for e in bank]
    if kind in ("most_recent", "continual"):
        selected = bank[-1:]
        return [(e, 1.0) for e in selected]
    distances = np.array([np.linalg.norm(e.key - key) for e in bank])
    nearest = int(np.argmin(distances))
    if distances[nearest] > radius:
        return []
    weight = float(np.exp(-0.5 * (distances[nearest] / max(radius, 1e-12)) ** 2))
    if kind == "random":
        # Match selective retrieval's count/weight; change only the reused parameters.
        nearest = int(rng.integers(len(bank)))
    elif kind != "selective":
        raise ValueError("unknown memory control")
    return [(bank[nearest], weight)]


def squared_error(theta: np.ndarray, xx: np.ndarray, xy: np.ndarray, yy: np.ndarray) -> float:
    return float(np.sum(theta * (xx @ theta)) - 2 * np.sum(theta * xy) + np.sum(yy))


@dataclass
class Feedback:
    trial: int
    start: int
    end: int
    available: int
    xx: np.ndarray
    xy: np.ndarray
    yy: np.ndarray
    count: int
    target_scalars: int
    label_vectors: int


class VerifiedLearner:
    def __init__(self, rls: AffineRLS, verify: bool = True):
        self.rls, self.verify = rls, verify
        self.deployed = rls.coefficients.copy()
        self.deployed_covariance = rls.covariance.copy()
        self.pending: tuple[np.ndarray, np.ndarray, int] | None = None
        self.clock = -1
        self.events: list[dict] = []
        self.queries = 0
        self.last_deployed_precision = rls.precision.copy()
        self.last_deployed_information = rls.information.copy()

    def observe(self, event: Feedback, now: int) -> None:
        if event.end > event.available or event.available > now or now < self.clock:
            raise PermissionError("feedback before availability or backwards time")
        rec = dict(
            trial=event.trial,
            available=event.available,
            effective_after=now,
            target_scalars=event.target_scalars,
            derived_label_vectors=event.label_vectors,
            count=event.count,
            pending_verdict="none",
            pre_update_coefficients=self.deployed.tolist(),
        )
        base_loss = squared_error(IDENTITY, event.xx, event.xy, event.yy)
        live_loss = squared_error(self.deployed, event.xx, event.xy, event.yy)
        if self.verify and event.count and live_loss > base_loss:
            self.deployed = IDENTITY.copy()
            self.deployed_covariance = np.eye(3) / self.rls.strength
            self.last_deployed_precision = self.rls.strength * np.eye(3)
            self.last_deployed_information = self.rls.strength * IDENTITY.copy()
            rec["rolled_back_to_reference"] = True
        if self.pending is not None:
            candidate, covariance, created = self.pending
            if event.start > created and event.count:
                before = squared_error(self.deployed, event.xx, event.xy, event.yy)
                after = squared_error(candidate, event.xx, event.xy, event.yy)
                accepted = after < min(before, base_loss)
                rec.update(
                    pending_verdict=("accepted" if accepted else "rejected") if self.verify else "ungated",
                    shadow_benefit=(before - after) / event.count,
                    harmful_proposal=after > base_loss,
                    harmful_prevented=bool(self.verify and after > base_loss),
                )
                if accepted and self.verify:
                    self.deployed, self.deployed_covariance = candidate.copy(), covariance.copy()
                    self.last_deployed_precision = np.linalg.solve(covariance, np.eye(3))
                    self.last_deployed_information = self.last_deployed_precision @ candidate
                self.pending = None
            else:
                rec["pending_verdict"] = "not_prospective"
        self.rls.observe(event.xx, event.xy, event.count)
        self.pending = (self.rls.coefficients.copy(), self.rls.covariance.copy(), now)
        if not self.verify:
            self.deployed = self.rls.coefficients.copy()
            self.deployed_covariance = self.rls.covariance.copy()
            self.last_deployed_precision = self.rls.precision.copy()
            self.last_deployed_information = self.rls.information.copy()
        self.clock, self.queries = now, self.queries + 1
        rec.update(
            deployed_coefficients=self.deployed.tolist(),
            posterior_coefficients=self.rls.coefficients.tolist(),
            posterior_precision=self.rls.precision.tolist(),
        )
        self.events.append(rec)

    def predict(self, velocity: np.ndarray, now: int) -> np.ndarray:
        if now <= self.clock:
            raise PermissionError("an arrival cannot change the same or earlier bin")
        return np.c_[velocity, np.ones(len(velocity))] @ self.deployed

    def expected_information(self, xx: np.ndarray, count: int) -> float:
        if count <= 0:
            return 0.0
        cov = self.rls.covariance
        new = np.linalg.solve(self.rls.precision + xx / (count * self.rls.noise), np.eye(3))
        return float(np.trace(cov - new))

    def evidence(self, key: np.ndarray, now: int, session: str) -> Evidence:
        return Evidence(
            key.copy(),
            self.last_deployed_precision - self.rls.strength * np.eye(3),
            self.last_deployed_information - self.rls.strength * IDENTITY,
            now,
            session,
            self.queries,
        )
