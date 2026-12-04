"""Supervised references: few-shot recalibration (Mode C) and a retrospective oracle.

Both read labels by design. They are never mixed with unsupervised strategies in one number:
reports label them with their label budget.
"""

from __future__ import annotations

import numpy as np

from neuroshift.data.types import Session
from neuroshift.decoders.linear import LinearDecoder, ridge_solve, train_mask
from neuroshift.preprocessing.causal import NormParams, features_from_smoothed, smooth


def few_shot(
    decoder: LinearDecoder, session: Session, budget_bins: int, alpha: float, refit_norm: bool = True
) -> LinearDecoder:
    """Refit on the first ``budget_bins`` labelled bins, shrinking toward the static decoder.

    With ``refit_norm`` the normalisation is re-estimated from the budget window (neural data
    only); otherwise the static normalisation is kept, which is less noisy for short budgets.
    Weights minimise ||y - xw - b||^2 + alpha ||w - w_static||^2 on the budget bins.
    """
    if budget_bins <= 0:
        return decoder.copy()
    s = smooth(session.stream.spikes, decoder.cfg)[:budget_bins]
    norm = NormParams.fit(s) if refit_norm else decoder.norm.copy()
    m = train_mask(session)[:budget_bins]
    if m.sum() < 10:
        out = decoder.copy()
        out.norm = norm
        return out
    x = features_from_smoothed(s, norm, decoder.cfg)[m]
    y = session.labels.kinematics[:budget_bins][m]
    w, b = ridge_solve(x, y, alpha, w_prior=decoder.w)
    return LinearDecoder(decoder.cfg, norm, w, b)


def oracle_predictions(session: Session, decoder: LinearDecoder, alpha: float, n_folds: int = 5) -> np.ndarray:
    """Retrospective upper reference: ridge fit on the same session, contiguous-block CV.

    Uses future labels of the session. Never a deployable strategy.
    """
    s = smooth(session.stream.spikes, decoder.cfg)
    norm = NormParams.fit(s)
    x = features_from_smoothed(s, norm, decoder.cfg)
    y = session.labels.kinematics
    m = train_mask(session)
    t_len = len(y)
    edges = np.linspace(0, t_len, n_folds + 1).astype(int)
    pred = np.zeros_like(y)
    gap = decoder.cfg.n_lags + 12  # exclude bins near the fold edge (filter + lag memory)
    for i in range(n_folds):
        a, b = edges[i], edges[i + 1]
        tr = m.copy()
        tr[max(0, a - gap) : min(t_len, b + gap)] = False
        w, bb = ridge_solve(x[tr], y[tr], alpha)
        pred[a:b] = x[a:b] @ w + bb
    return pred
