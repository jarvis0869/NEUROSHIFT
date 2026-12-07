"""Gate3C source fitting and causal, task-label-isolated base comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit, i0

from neuroshift.v3.data import NeuralRecording, TaskLabels
from neuroshift.v3.learning import IDENTITY
from neuroshift.v3.replay import TrialStatistics, trial_statistics


@dataclass
class Prepared:
    date: str
    velocity: np.ndarray
    y: np.ndarray
    pseudo_y: np.ndarray
    valid: np.ndarray
    trials: np.ndarray
    ids: np.ndarray
    stats: TrialStatistics
    baseline: dict[str, np.ndarray]
    key: np.ndarray
    n_bins: int


def filtered(counts: np.ndarray, blocks: np.ndarray, sigma: float) -> np.ndarray:
    kernel = np.exp(-0.5 * (np.arange(int(4 * sigma) + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    sm = np.empty_like(counts)
    edges = np.r_[0, np.flatnonzero(np.diff(blocks) != 0) + 1, len(blocks)]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        sm[a:b] = lfilter(kernel, [1.0], counts[a:b], axis=0)
    return sm


def fit_reference(n: NeuralRecording, labels: TaskLabels, sigma: float) -> dict[str, np.ndarray]:
    sm = filtered(n.counts, n.blocks, sigma)
    edge = np.r_[0, np.flatnonzero(np.diff(n.blocks) != 0) + 1, len(n.blocks)]
    stop = int(edge[max(1, (len(edge) - 1) // 2)])
    mean = sm[: edge[1]].mean(0)
    x = np.empty_like(sm[:stop])
    previous = mean
    for a, b in zip(edge[:-1], edge[1:], strict=True):
        if a >= stop:
            break
        x[a:b] = sm[a:b] - previous
        previous = sm[a:b].mean(0)
    ok = labels.valid[:stop]
    w = np.linalg.lstsq(x[ok], labels.direction[:stop][ok], rcond=None)[0]
    rawmean = n.counts[:stop].mean(0)
    rawsd = np.maximum(n.counts[:stop].std(0), 1e-3)
    z = (n.counts[:stop] - rawmean) / rawsd
    _, pcs = np.linalg.eigh(z.T @ z)
    pcs = pcs[:, -10:][:, ::-1]
    target = labels.target[:stop]
    xx, yy = np.meshgrid(
        np.linspace(target[:, 0].min() - 20, target[:, 0].max() + 20, 20),
        np.linspace(target[:, 1].min() - 20, target[:, 1].max() + 20, 20),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    residual = labels.direction[:stop][ok] - x[ok] @ w
    return dict(
        w=w,
        mean=mean,
        raw_mean=rawmean,
        raw_sd=rawsd,
        pcs=pcs,
        grid=grid,
        noise=np.array(max(float(np.mean(residual**2)), 1e-4)),
        fit_stop=np.array(stop),
    )


def hmm_pseudolabels(cursor: np.ndarray, output: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Source-geometry PRI-T-style forward filter, not a new published reproduction.

    Equal switching transition, distance-modulated von Mises emissions. Grid is
    fixed from the earlier reference session, never a future target-session extent.
    """
    p = np.ones(len(grid)) / len(grid)
    pseudo, weights = [], []
    for cur, vel in zip(cursor, output, strict=True):
        delta = grid - cur
        distance = np.linalg.norm(delta, axis=1)
        direction = delta / np.maximum(distance[:, None], 1e-12)
        v = vel / max(np.linalg.norm(vel), 1e-12)
        kappa = 2 * expit((distance - 70) * 0.5)
        prior = 0.999 * p + 0.001 * (1 - p) / (len(p) - 1)
        ll = np.log(np.maximum(prior, 1e-300)) + kappa * (direction @ v) - np.log(i0(kappa))
        p = np.exp(ll - ll.max())
        p /= p.sum()
        j = int(np.argmax(p))
        pseudo.append(direction[j])
        weights.append(p[j] ** 2)
    return np.asarray(pseudo), np.asarray(weights)


def prepare_session(n: NeuralRecording, labels: TaskLabels, ref: dict[str, np.ndarray], sigma: float) -> Prepared:
    sm = filtered(n.counts, n.blocks, sigma)
    edge = np.r_[0, np.flatnonzero(np.diff(n.blocks) != 0) + 1, len(n.blocks)]
    stop = int(edge[1])
    x = np.empty_like(sm)
    previous = ref["mean"]
    for a, b in zip(edge[:-1], edge[1:], strict=True):
        x[a:b] = sm[a:b] - previous
        previous = sm[a:b].mean(0)
    velocity = x @ ref["w"]
    no = (sm - ref["mean"]) @ ref["w"]
    # Two explicit recalibration references. One is privileged supervision, the other label-free.
    calx = sm[:stop] - sm[:stop].mean(0)
    ok = labels.valid[:stop]
    supervised_w = np.linalg.lstsq(calx[ok], labels.direction[:stop][ok], rcond=None)[0]
    pseudo, weights = hmm_pseudolabels(n.cursor, no, ref["grid"])
    sw = np.sqrt(np.maximum(weights[:stop], 1e-15))
    hmm_w = np.linalg.lstsq(calx * sw[:, None], pseudo[:stop] * sw[:, None], rcond=None)[0]
    which = np.flatnonzero(n.trials[:, 0] >= stop)
    trials = n.trials[which]
    stats = trial_statistics(velocity, labels.direction, labels.valid, labels.target, trials, n.trial_ids[which])
    key = ((n.counts[:stop].mean(0) - ref["raw_mean"]) / ref["raw_sd"]) @ ref["pcs"]
    return Prepared(
        n.date,
        velocity,
        labels.direction,
        pseudo,
        labels.valid,
        trials,
        n.trial_ids[which],
        stats,
        dict(
            recorded_velocity_direction=n.recorded_velocity
            / np.maximum(np.linalg.norm(n.recorded_velocity, axis=1, keepdims=True), 1e-12),
            no_recalibration=no,
            previous_block_mean=velocity,
            first_block_supervised_privileged=x @ supervised_w,
            pri_t_causal_geometry=x @ hmm_w,
        ),
        key,
        len(sm),
    )


def bias_statistics(p: Prepared) -> TrialStatistics:
    """Nested residual labels need the same revealed-target payload as the full model."""
    stats = trial_statistics(np.zeros_like(p.velocity), p.y - p.velocity, p.valid, np.zeros_like(p.y), p.trials, p.ids)
    stats.target_scalars = p.stats.target_scalars.copy()
    stats.index_scalars = p.stats.index_scalars.copy()
    return stats


def profile(run: dict, queries: int, period: int = 5) -> np.ndarray:
    theta = run["deployment"].copy()
    if queries >= len(run["coefficients"]):
        raise ValueError("requested feedback budget was not delivered")
    theta[queries * period :] = run["coefficients"][queries]
    return theta


def detailed_metrics(p: Prepared, run: dict, queries: int, noise: float, factor: float) -> dict:
    theta = profile(run, queries)
    errors, risks, covered, totals, speeds, samples = [], [], [], [], [], []
    marginal_covered, marginal_total = [], []
    variances = run["variance"].copy()
    if queries * 5 < len(variances):
        cov = run["covariances"][queries]
        variances[queries * 5 :] = noise * (
            1
            + np.einsum("ij,tji->t", cov, p.stats.query_xx[queries * 5 :])
            / np.maximum(p.stats.query_count[queries * 5 :], 1)
        )
    for i, (a, b) in enumerate(p.trials):
        ok = p.valid[a:b]
        phi = np.c_[p.velocity[a:b], np.ones(b - a)]
        pred = phi @ theta[i]
        y = p.y[a:b]
        norms = np.linalg.norm(pred, axis=1)
        cosine = np.sum(pred * y, axis=1) / np.maximum(norms, 1e-12)
        angles = np.arccos(np.clip(cosine, -1, 1))
        errors.append(float(angles[ok].mean()) if ok.any() else np.nan)
        cov = run["covariances"][min(i // 5, queries, len(run["covariances"]) - 1)]
        var = noise * factor * (1 + np.einsum("ni,ij,nj->n", phi, cov, phi))
        inside = np.abs(y[ok] - pred[ok]) <= 1.6448536269514722 * np.sqrt(var[ok, None])
        covered.append(int(np.all(inside, axis=1).sum()))
        totals.append(int(ok.sum()))
        marginal_covered.append(int(inside.sum()))
        marginal_total.append(int(inside.size))
        risks.append(float(var.mean()))
        speeds.append(p.stats.energy[i])
        if i % 25 == 0:
            take = np.flatnonzero(ok)[:8]
            samples.append(
                dict(
                    trial=i,
                    phi=phi[take].tolist(),
                    y=y[take].tolist(),
                    theta=theta[i].tolist(),
                    covariance=cov.tolist(),
                    squared_error=np.sum((y[take] - pred[take]) ** 2, axis=0).tolist(),
                )
            )
    return dict(
        angular_error=np.asarray(errors),
        risk=np.asarray(risks),
        speed=np.asarray(speeds),
        covered=np.asarray(covered),
        interval_total=np.asarray(totals),
        marginal_covered=np.asarray(marginal_covered),
        marginal_total=np.asarray(marginal_total),
        samples=samples,
    )


def profile_score(p: Prepared, run: dict, queries: int) -> dict:
    theta = profile(run, queries)
    s = p.stats
    if not len(s.ids) or not s.count.sum():
        return dict(
            r2=None,
            mse=None,
            harmful_share=None,
            coverage=None,
            beneficial_retained=0,
            first5_mse=None,
            scored_bins=0,
            trial_count=len(s.ids),
        )
    sse = np.einsum("tio,tij,tjo->to", theta, s.xx, theta) - 2 * np.sum(theta * s.xy, axis=1) + s.yy
    n = int(s.count.sum())
    denominator = s.yy.sum(0) - s.sum_y.sum(0) ** 2 / max(n, 1)
    valid = denominator > 1e-10
    r2 = float(np.mean(1 - sse.sum(0) / denominator)) if valid.all() else None
    base = np.einsum("io,tij,jo->to", IDENTITY, s.xx, IDENTITY) - 2 * np.sum(IDENTITY * s.xy, axis=1) + s.yy
    loss = (sse - base).sum(1) / np.maximum(s.count, 1)
    applied = np.linalg.norm(theta - IDENTITY, axis=(1, 2)) > 1e-8
    return dict(
        r2=r2,
        mse=float(sse.sum() / max(2 * n, 1)),
        harmful_share=float(np.mean(loss > 0)),
        coverage=float(applied.mean()),
        beneficial_retained=int(np.sum(loss < 0)),
        first5_mse=float(sse[:5].sum() / max(2 * int(s.count[:5].sum()), 1)),
        scored_bins=n,
        trial_count=len(s.ids),
    )
