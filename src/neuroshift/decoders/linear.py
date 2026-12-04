"""Ridge (Wiener-filter) decoder on causally smoothed, normalised, lagged spike counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroshift.data.types import Session
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, features_from_smoothed, smooth


def ridge_solve(
    x: np.ndarray, y: np.ndarray, alpha: float, w_prior: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Minimise ||y - x w - b||^2 + alpha ||w - w_prior||^2 (bias unpenalised).

    With ``w_prior`` given this is ridge shrinkage toward an earlier decoder, used for few-shot
    recalibration. Solved in closed form on centred data.
    """
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - x_mean, y - y_mean
    f = x.shape[1]
    w0 = np.zeros((f, y.shape[1])) if w_prior is None else w_prior
    a = xc.T @ xc + alpha * np.eye(f)
    rhs = xc.T @ yc + alpha * w0
    w = np.linalg.solve(a, rhs)
    b = y_mean - x_mean @ w
    return w, b


@dataclass
class LinearDecoder:
    cfg: FeatureConfig
    norm: NormParams
    w: np.ndarray  # (C * n_lags, D)
    b: np.ndarray  # (D,)

    def copy(self) -> LinearDecoder:
        return LinearDecoder(self.cfg, self.norm.copy(), self.w.copy(), self.b.copy())

    def predict_smoothed(self, s: np.ndarray, norm: NormParams | None = None) -> np.ndarray:
        x = features_from_smoothed(s, norm or self.norm, self.cfg)
        return x @ self.w + self.b

    def n_params(self) -> int:
        return int(self.w.size + self.b.size + self.norm.mean.size + self.norm.std.size)


def train_mask(session: Session, drop_still: bool = True) -> np.ndarray:
    """Bins used for fitting: FALCON eval_mask, minus still periods (as FALCON's H1 baseline)."""
    m = session.labels.eval_mask.copy()
    if drop_still:
        m &= ~np.all(np.abs(session.labels.kinematics) < 1e-3, axis=1)
    return m


def fit_linear(sessions: list[Session], cfg: FeatureConfig, alpha: float) -> LinearDecoder:
    smoothed = [smooth(s.stream.spikes, cfg) for s in sessions]
    norm = NormParams.fit(np.concatenate(smoothed))
    xs, ys = [], []
    for s, sm in zip(sessions, smoothed, strict=True):
        m = train_mask(s)
        xs.append(features_from_smoothed(sm, norm, cfg)[m])
        ys.append(s.labels.kinematics[m])
    w, b = ridge_solve(np.concatenate(xs), np.concatenate(ys), alpha)
    return LinearDecoder(cfg, norm, w, b)


def fit_ensemble(sessions: list[Session], cfg: FeatureConfig, alpha: float) -> list[LinearDecoder]:
    """Leave-one-training-session-out members, all sharing the full-data normalisation.

    Disagreement between members is a label-free reliability score at deployment. Sharing the
    normalisation keeps members comparable when the deployed normalisation is adapted.
    """
    if len(sessions) < 2:
        raise ValueError("ensemble needs at least two training sessions")
    full = fit_linear(sessions, cfg, alpha)
    members = []
    for i in range(len(sessions)):
        rest = [s for j, s in enumerate(sessions) if j != i]
        xs, ys = [], []
        for s in rest:
            m = train_mask(s)
            xs.append(features_from_smoothed(smooth(s.stream.spikes, cfg), full.norm, cfg)[m])
            ys.append(s.labels.kinematics[m])
        w, b = ridge_solve(np.concatenate(xs), np.concatenate(ys), alpha)
        members.append(LinearDecoder(cfg, full.norm.copy(), w, b))
    return members
