"""Gate 2 finite correction engine. Neural inference has no behavioral-label input.

Supervised residual fitting and explicit simulated-feedback events are separate APIs.
A completed-window observation always controls a later window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit


def residual_fit(x: np.ndarray, residual: np.ndarray, lam: float | None) -> np.ndarray:
    """Mean residual loss + lambda squared distance from the immutable U readout."""
    if lam is None:
        return np.zeros((x.shape[1] + 1, residual.shape[1]))
    if lam <= 0 or len(x) == 0:
        raise ValueError("positive regularisation and calibration data required")
    z = np.c_[x, np.ones(len(x))]
    return cho_solve(cho_factor(z.T @ z + len(z) * lam * np.eye(z.shape[1])), z.T @ residual)


def residual_predict(x: np.ndarray, u: np.ndarray, delta: np.ndarray, sd: np.ndarray) -> np.ndarray:
    if not np.any(delta):
        return u.copy()
    return u + (x @ delta[:-1] + delta[-1]) * sd


def multiplier(gain: np.ndarray, cap: float, rate: float, bin_s: float = 0.02) -> np.ndarray:
    if cap <= 0 or rate <= 0:
        raise ValueError("positive bounds required")
    target = np.clip(gain, 1 - cap, 1 + cap)
    result = np.empty_like(target, dtype=float)
    state = 1.0
    for i, desired in enumerate(target):
        state += float(np.clip(desired - state, -rate * bin_s, rate * bin_s))
        result[i] = state
    return result


def candidates(u: np.ndarray, gain: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Shape (bins, candidates, outputs), exact immutable U at candidate zero."""
    p = u[:, None, :] * (1 + rho[None, :, None] * (gain[:, None, None] - 1))
    p[:, 0] = u
    return p


@dataclass
class Probability:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return expit((x - self.mean) / self.scale @ self.coef + self.intercept)


@dataclass
class Verifier:
    history_w: np.ndarray
    history_b: np.ndarray
    conditional_w: np.ndarray
    conditional_b: np.ndarray
    history_var: np.ndarray
    conditional_var: np.ndarray
    intercept: np.ndarray
    intercept_var: np.ndarray
    y_mean: np.ndarray
    y_sd: np.ndarray

    def scores(self, history: np.ndarray, observed: np.ndarray, predictions: np.ndarray) -> tuple[np.ndarray, ...]:
        """Reserved observations are consumed only when their window has completed."""
        standardized = (predictions - self.y_mean) / self.y_sd
        h = history @ self.conditional_w[: history.shape[1]] + self.conditional_b
        conditional = h[:, None, :] + standardized @ self.conditional_w[history.shape[1] :]
        err = observed[:, None, :] - conditional
        ll = -0.5 * np.mean(np.log(2 * np.pi * self.conditional_var) + err**2 / self.conditional_var, axis=2)
        hp = history @ self.history_w + self.history_b
        hl = -0.5 * np.mean(np.log(2 * np.pi * self.history_var) + (observed - hp) ** 2 / self.history_var, axis=1)
        il = -0.5 * np.mean(
            np.log(2 * np.pi * self.intercept_var) + (observed - self.intercept) ** 2 / self.intercept_var, axis=1
        )
        return ll, hl, il


def reduce_windows(values: np.ndarray, window: int = 50) -> np.ndarray:
    return np.array([values[a : a + window].mean(0) for a in range(0, len(values), window)])


def delayed_choices(
    advantages: np.ndarray, margin: float, *, abstain: bool = True, rollback: bool = True
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Scores at k affect k+1. No labels, eval mask or future score enters a choice."""
    active = 0
    choices = np.zeros(len(advantages), dtype=int)
    events = []
    for k, score in enumerate(advantages):
        choices[k] = active
        proposal = 1 + int(np.argmax(score[1:]))
        accept = not abstain or score[proposal] > margin
        new = proposal if accept else (0 if rollback else active)
        events.append(
            dict(
                observed_window=k,
                effective_window=k + 1,
                proposal=proposal,
                score=float(score[proposal]),
                accepted=bool(accept),
                previous=active,
                selected=new,
                action="ACCEPT" if accept else ("ROLLBACK" if active and new == 0 else "REJECT"),
            )
        )
        active = new
    return choices, events


def delayed_binary(probability: np.ndarray, strength: int, threshold: float = 0.5) -> np.ndarray:
    return np.r_[0, np.where(probability[:-1] > threshold, strength, 0)].astype(int)


def online_random(windows: int, coverage: float, strength: int, seed: int) -> np.ndarray:
    """Prefix-invariant random control; no retrospective coverage consumes its RNG."""
    return np.where(np.random.default_rng(seed).random(windows) < coverage, strength, 0)


def select_predictions(bank: np.ndarray, choices: np.ndarray, window: int = 50) -> np.ndarray:
    return bank[np.arange(len(bank)), np.repeat(choices, window)[: len(bank)]]


@dataclass
class FeedbackEvent:
    observed_window: int
    available_window: int
    kind: str
    candidate: int
    payload: np.ndarray


class FeedbackLearner:
    """Explicit semantic-information interface; no neural-only method calls this API."""

    def __init__(self, kind: str, n_candidates: int = 5):
        self.kind = kind
        self.count = np.zeros(n_candidates)
        self.total = np.zeros(n_candidates)
        self.square = np.zeros(n_candidates)

    def observe(self, event: FeedbackEvent, completed_window: int) -> None:
        if event.available_window > completed_window or event.observed_window >= event.available_window:
            raise PermissionError("feedback not causally available")
        if event.kind != self.kind:
            raise ValueError("feedback kind mismatch")
        idx = np.arange(len(self.count)) if self.kind == "anchor" else np.array([event.candidate])
        self.count[idx] += 1
        self.total[idx] += event.payload
        self.square[idx] += event.payload**2

    def choose(self) -> int:
        if self.kind in ("preference", "error"):
            a, b = self.total + 1, self.count - self.total + 1
            mean = a / (a + b)
            sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
            if self.kind == "preference":
                value = mean - sd - 0.5
                value[0] = 0
            else:
                value = mean[0] - sd[0] - (mean + sd)
                value[0] = 0
        else:
            n = np.maximum(self.count, 1)
            mean = self.total / n
            variance = np.maximum(self.square / n - mean**2, 0)
            # Source-standardised scale floor prevents a repeated zero-variance anchor certifying certainty.
            value = mean - np.sqrt(np.maximum(variance, 0.01) / n)
            value[self.count < 2] = -np.inf
            value[0] = 0
        return int(np.argmax(value))

    def state(self) -> dict[str, list[float]]:
        return {name: getattr(self, name).tolist() for name in ("count", "total", "square")}


def feedback_replay(events: list[FeedbackEvent], kind: str, windows: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    learner = FeedbackLearner(kind)
    active = 0
    choices = np.zeros(windows, dtype=int)
    arrivals: dict[int, list[FeedbackEvent]] = {}
    for e in events:
        arrivals.setdefault(e.available_window, []).append(e)
    log = []
    for k in range(windows):
        choices[k] = active
        for e in arrivals.get(k, []):
            learner.observe(e, k)
            log.append(
                dict(
                    window=k,
                    event=e.observed_window,
                    kind=kind,
                    candidate=e.candidate,
                    payload=e.payload.tolist(),
                    state=learner.state(),
                )
            )
        active = learner.choose()
    return choices, log
