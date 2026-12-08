"""Toy-only bounded-prior and paid-evidence mechanisms. No neural ingestion or accepted-model edits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def ball(value: np.ndarray) -> np.ndarray:
    """Projection is a declared synthetic bounded-loss assumption, absent from accepted F20."""
    scale = np.maximum(1.0, np.linalg.norm(value, axis=-1, keepdims=True))
    return value / scale


def loss(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.sum((prediction - target) ** 2, axis=-1) / 4


def solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return cho_solve(cho_factor(a, lower=True, check_finite=True), b)


def bounded_center(source: np.ndarray, historical: np.ndarray, radius: float) -> np.ndarray:
    displacement = historical - source
    return source + displacement * min(1.0, radius / max(np.linalg.norm(displacement), 1e-30))


class FourRidges:
    """Reset, full pooled likelihood, most-recent likelihood, bounded prior mean.

    Each solve has one source penalty. Historical arguments contain data only.
    All four paths receive the identical current paid labels.
    """

    def __init__(self, source: np.ndarray, history: tuple, recent: tuple, radius: float, noise: float):
        width = len(source)
        self.source, self.noise = source, noise
        hgram, hcross = history
        rgram, rcross = recent
        historical = solve(10 * np.eye(width) + hgram, 10 * source + hcross)
        center = bounded_center(source, historical, radius)
        self.a = np.stack([10 * np.eye(width) + g for g in [np.zeros_like(hgram), hgram, rgram, np.zeros_like(hgram)]])
        self.b = np.stack([10 * source, 10 * source + hcross, 10 * source + rcross, 10 * center])
        self.coef = np.stack([solve(a, b) for a, b in zip(self.a, self.b, strict=True)])
        self.current_gram, self.current_cross = np.zeros_like(hgram), np.zeros_like(hcross)
        self.seen: set[int] = set()

    def predict(self, x: np.ndarray) -> np.ndarray:
        return ball(np.einsum("p,kpo->ko", x, self.coef))

    def observe(self, identity: int, x: np.ndarray, y: np.ndarray) -> None:
        if identity in self.seen:
            raise ValueError("duplicate synthetic acquisition")
        self.seen.add(identity)
        g, h = np.outer(x, x) / self.noise, np.outer(x, y) / self.noise
        self.current_gram += g
        self.current_cross += h
        self.a += g
        self.b += h
        self.coef = np.stack([solve(a, b) for a, b in zip(self.a, self.b, strict=True)])


@dataclass
class Experts:
    eta: float
    share: float = 0.0

    def __post_init__(self) -> None:
        self.weights = np.ones(2) / 2

    def observe(self, estimated_losses: np.ndarray | None) -> None:
        if estimated_losses is not None:
            logs = np.log(self.weights) - self.eta * estimated_losses
            self.weights = np.exp(logs - logs.max())
            self.weights /= self.weights.sum()
        self.weights = (1 - self.share) * self.weights + self.share / 2


class PaidEvidence:
    """Retrospective evidence, not a distribution-free future-decoding certificate.

    CS targets the running average conditional gain of predictable changing maps.
    Betting rejects the null of nonpositive conditional gain at every tested time.
    Neither target is the next epoch's risk without an additional persistence assumption.
    """

    def __init__(self, radius: float, p_floor: float, alpha: float, historical_stake: float):
        self.radius, self.p_floor, self.alpha = radius, p_floor, alpha
        self.historical_stake = float(np.clip(historical_stake, 0, 0.5))
        self.n, self.sum_z, self.sum_normalized_ipw = 0, 0.0, 0.0
        self.log_history = self.log_current = 0.0
        self.valid = True

    def lower(self) -> float:
        if not self.n or not self.valid:
            return -np.inf
        # Freedman + a summable two-sided union bound. Deterministic bounds
        # avoid plugging a random variance estimate into an unjustified inequality.
        logarithm = np.log(np.pi**2 * self.n**2 / (3 * self.alpha))
        variance = self.n * self.radius**2 / (4 * self.p_floor)
        increment = self.radius * (1 + 1 / self.p_floor) / 2
        boundary = np.sqrt(2 * variance * logarithm) + 2 * increment * logarithm / 3
        return float((self.sum_z - boundary) / self.n)

    def log_portfolio(self) -> float:
        return float(np.logaddexp(self.log_history, self.log_current) - np.log(2))

    def decisions(self) -> tuple[bool, bool]:
        return self.valid and self.lower() > 0, self.valid and self.log_portfolio() >= np.log(1 / self.alpha)

    def observe(
        self,
        reset: np.ndarray,
        historical: np.ndarray,
        propensity: float,
        feedback: np.ndarray | None,
        scale_before_x: float | None = None,
    ) -> float | None:
        delta = historical - reset
        if np.linalg.norm(delta) > self.radius + 1e-10:
            raise ValueError("toy prediction-disagreement bound violated")
        if propensity < self.p_floor - 1e-12:
            # No positive-support global-risk certificate can be issued in this cell.
            self.valid = False
        if propensity <= 0:
            if feedback is not None:
                raise ValueError("label delivered at zero propensity")
            return None
        old_stake = 0.5 * float(np.clip(self.sum_normalized_ipw / max(1, self.n), 0, 1))
        d2 = float(np.sum(historical**2) - np.sum(reset**2)) / 4
        z, normalized_ipw, observed_gain = -d2, 0.0, None
        if feedback is not None:
            if np.linalg.norm(feedback) > 1 + 1e-10:
                raise ValueError("toy feedback bound violated")
            z += float(feedback @ delta) / (2 * propensity)
            observed_gain = float(loss(reset, feedback) - loss(historical, feedback))
            scale = self.radius if scale_before_x is None else scale_before_x
            if not 0 <= scale <= self.radius + 1e-10 or abs(observed_gain) > scale + 1e-10:
                raise ValueError("pre-context disagreement bound violated")
            normalized_ipw = observed_gain / (scale * propensity) if scale > 1e-12 else 0.0
            for attribute, stake in [("log_history", self.historical_stake), ("log_current", old_stake)]:
                # Stakes depend only on past evidence. Initial wealth is always one.
                factor = 1 + stake * self.p_floor * normalized_ipw
                if factor <= 0:
                    raise FloatingPointError("nonpositive betting factor")
                setattr(self, attribute, getattr(self, attribute) + np.log(factor))
        self.n += 1
        self.sum_z += z
        self.sum_normalized_ipw += normalized_ipw
        return observed_gain
