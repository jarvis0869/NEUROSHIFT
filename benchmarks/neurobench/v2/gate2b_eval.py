"""Gate 2B evaluator-side metrics and paired moving-block bootstrap. Labels enter only here."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr

BEN, HARM = 0.02, -0.02


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties; nan when a class is empty."""
    ok = np.isfinite(score)
    s, y = score[ok], positive[ok].astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ben_harm_auroc(score: np.ndarray, utility: np.ndarray) -> float:
    nn = np.abs(utility) > BEN
    return auroc(score[nn], utility[nn] > BEN)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(spearmanr(a[ok], b[ok]).statistic)


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    if len(p) == 0:
        return float("nan")
    k = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[k == j].mean() - y[k == j].mean()) * (k == j).mean() for j in range(bins) if (k == j).any()))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def r2_bins(y: np.ndarray, p: np.ndarray) -> float:
    """FALCON variance-weighted R2 over the given bins."""
    ss_res = ((y - p) ** 2).sum(0)
    ss_tot = ((y - y.mean(0)) ** 2).sum(0)
    return float(1 - ss_res.sum() / ss_tot.sum())


def block_sets(start: np.ndarray, part: np.ndarray, part_end: np.ndarray, block_bins: int) -> list[np.ndarray]:
    """Moving blocks anchored at every scored window start; a block never crosses a recording part."""
    sets = []
    for i, s0 in enumerate(start):
        if s0 + block_bins > part_end[i]:
            continue
        sets.append(np.flatnonzero((part == part[i]) & (start >= s0) & (start < s0 + block_bins)))
    return sets or [np.arange(len(start))]


def bootstrap(
    fn: Callable[[np.ndarray], float],
    start: np.ndarray,
    part: np.ndarray,
    part_end: np.ndarray,
    block_bins: int,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    sets = block_sets(start, part, part_end, block_bins)
    n_blocks = int(np.ceil(len(start) * 50 / block_bins))
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for d in range(draws):
        idx = np.concatenate([sets[j] for j in rng.integers(len(sets), size=n_blocks)])
        out[d] = fn(idx)
    ok = np.isfinite(out)
    lo, hi = np.quantile(out[ok], [0.025, 0.975]) if ok.sum() else (np.nan, np.nan)
    return dict(
        lower=float(lo),
        upper=float(hi),
        undefined_draws=int((~ok).sum()),
        draws=draws,
        block_s=block_bins * 0.02,
        candidate_blocks=len(sets),
        blocks_per_draw=n_blocks,
    )


def policy(pred: np.ndarray, radius: np.ndarray, harm_p: np.ndarray) -> np.ndarray:
    """Return chosen column (0..3 = rho .25/.5/.75/1) or -1 for exact U. Ties prefer smaller rho."""
    ok = (pred[:, :4] - radius[None, :4] > BEN) & (harm_p[:, :4] <= 0.10)
    masked = np.where(ok, pred[:, :4], -np.inf)
    choice = np.argmax(masked, axis=1)  # argmax returns the first (smallest rho) on ties
    choice[~ok.any(1)] = -1
    return choice


def transition(u: np.ndarray, consecutive: np.ndarray) -> dict[str, Any]:
    state = np.where(u > BEN, 2, np.where(u < HARM, 0, 1))
    m = np.zeros((3, 3), int)
    for i in np.flatnonzero(consecutive):
        m[state[i - 1], state[i]] += 1
    return dict(states=["harmful", "neutral", "beneficial"], counts=m.tolist())
