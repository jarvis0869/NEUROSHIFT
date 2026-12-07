"""Fixed primary-only source fits and private evaluator references for Amendment1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benchmarks.neurobench.v3.gate3c_models import filtered, hmm_pseudolabels
from neuroshift.v3.data import NeuralRecording, TaskLabels, causal_features
from neuroshift.v3.residual import IDENTITY, Projection, design, neural_projection, quadratic, solve_spd, whiten


@dataclass
class Case:
    neural: NeuralRecording
    labels: TaskLabels
    x: np.ndarray
    v: np.ndarray
    stop: int
    trials: np.ndarray
    ids: np.ndarray


def prepare(n: NeuralRecording, labels: TaskLabels, ref: dict) -> Case:
    changes = np.flatnonzero(np.diff(n.blocks) != 0) + 1
    stop = int(changes[0]) if len(changes) else len(n.blocks)
    x = causal_features(n.counts, n.blocks, ref["mean"])
    keep = n.trials[:, 0] >= stop
    return Case(n, labels, x, x @ ref["w"], stop, n.trials[keep], n.trial_ids[keep])


def weights(case: Case, labeled: bool) -> np.ndarray:
    w = np.zeros(len(case.x))
    eligible = [(a, b) for a, b in case.trials if not labeled or case.labels.valid[a:b].any()]
    if not eligible:
        raise ValueError("source date lacks required eligible trials")
    for a, b in eligible:
        mask = case.labels.valid[a:b] if labeled else np.ones(b - a, bool)
        w[a:b][mask] = 1 / (len(eligible) * int(mask.sum()))
    return w


def moments(arrays: list[np.ndarray], weight: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    mean = sum(w @ x for x, w in zip(arrays, weight, strict=True)) / len(arrays)
    covariance = sum((x.T * w) @ x for x, w in zip(arrays, weight, strict=True)) / len(arrays)
    return mean, covariance - np.outer(mean, mean)


def source_ridge(xs: list[np.ndarray], ys: list[np.ndarray], ws: list[np.ndarray], alpha: float) -> tuple:
    width = xs[0].shape[1]
    gram = sum((x.T * w) @ x for x, w in zip(xs, ws, strict=True)) / len(xs)
    cross = sum((x.T * w) @ y for x, y, w in zip(xs, ys, ws, strict=True)) / len(xs)
    coef, diagnostics = solve_spd(gram + alpha * np.eye(width), cross)
    return coef, dict(**diagnostics, gram=gram, cross=cross, alpha=alpha)


def fit_source(cases: list[Case], ref: dict) -> tuple[dict, dict]:
    neural_weights = [weights(c, False) for c in cases]
    label_weights = [weights(c, True) for c in cases]
    mean, covariance = moments([c.x for c in cases], neural_weights)
    projection, scale = neural_projection(mean, covariance, ref["w"])
    qm, qc = moments([quadratic(c.v) for c in cases], neural_weights)
    qprojection = whiten(qm, qc, 2)
    residual = [c.labels.direction - c.v for c in cases]
    bs, ds = source_ridge([projection.transform(c.x) for c in cases], residual, label_weights, 10)
    bq, dq = source_ridge([qprojection.transform(quadratic(c.v)) for c in cases], residual, label_weights, 10)
    theta_delta, dt = source_ridge([design(c.v) for c in cases], residual, label_weights, 1)
    full, df = source_ridge(
        [np.c_[(c.x - mean) / scale, np.ones(len(c.x))] for c in cases], residual, label_weights, 10
    )
    direction = sum(w @ c.labels.direction for c, w in zip(cases, label_weights, strict=True)) / len(cases)
    direction /= max(float(np.linalg.norm(direction)), 1e-30)
    frozen = dict(
        mean=mean,
        scale=scale,
        matrix=projection.matrix,
        eigenvalues=projection.eigenvalues,
        quad_mean=qm,
        quad_matrix=qprojection.matrix,
        quad_eigenvalues=qprojection.eigenvalues,
        bs=bs,
        bq=bq,
        theta_source=IDENTITY + theta_delta,
        full_source=full,
        constant=direction,
        w=ref["w"],
        source_mean=ref["mean"],
        noise=ref["noise"],
        grid=ref["grid"],
    )
    diagnostics = dict(neural=ds, quadratic=dq, source_affine=dt, full=df, source_covariance=covariance)
    return frozen, diagnostics


def projections(f: dict) -> tuple[Projection, Projection]:
    return (
        Projection(f["mean"], f["matrix"], f["eigenvalues"]),
        Projection(f["quad_mean"], f["quad_matrix"], f["quad_eigenvalues"]),
    )


def feature_families(c: Case, f: dict) -> dict[str, np.ndarray]:
    p, q = projections(f)
    return dict(
        neural=design(c.v, p.transform(c.x)),
        affine=design(c.v),
        quadratic=design(c.v, q.transform(quadratic(c.v))),
        full=np.c_[(c.x - f["mean"]) / f["scale"], np.ones(len(c.x))],
    )


def priors(f: dict) -> dict[str, tuple]:
    r = np.array([1, 1, 1, 10, 10], float)
    return {
        "P01": ("neural", np.r_[IDENTITY, f["bs"]], r),
        "P02": ("affine", IDENTITY, np.ones(3)),
        "P03": ("affine", f["theta_source"], np.ones(3)),
        "P04": ("quadratic", np.r_[IDENTITY, f["bq"]], r),
        "P07": ("full", f["full_source"], np.ones(len(f["full_source"])) * 10),
    }


def reference_predictions(c: Case, f: dict) -> tuple[dict, dict]:
    """Evaluator-private privileged targets never enter the primary learners."""
    sm = filtered(c.neural.counts, c.neural.blocks, 2)
    no = (sm - f["source_mean"]) @ f["w"]
    calx = sm[: c.stop] - sm[: c.stop].mean(0)
    valid = c.labels.valid[: c.stop]
    y = c.labels.direction[: c.stop][valid]
    ols, _, rank, singular = np.linalg.lstsq(calx[valid], y, rcond=None)
    standardized = calx[valid] / f["scale"]
    denom = max(len(y), 1)
    ridge, diag = solve_spd(
        standardized.T @ standardized / denom + 10 * np.eye(calx.shape[1]), standardized.T @ y / denom
    )
    pseudo, probability = hmm_pseudolabels(c.neural.cursor[: c.stop], no[: c.stop], f["grid"])
    sw = np.sqrt(np.maximum(probability, 1e-15))
    hmm = np.linalg.lstsq(calx * sw[:, None], pseudo * sw[:, None], rcond=None)[0]
    velocity = c.neural.recorded_velocity
    pred = dict(
        P08=c.v,
        P09=no,
        P10=velocity / np.maximum(np.linalg.norm(velocity, axis=1, keepdims=True), 1e-12),
        P11=np.broadcast_to(f["constant"], c.v.shape),
        P12=c.x @ ols,
        P13=(c.x / f["scale"]) @ ridge,
        P14=c.x @ hmm,
    )
    retained = float(singular[0] / singular[int(rank) - 1]) if rank else None
    return pred, dict(
        OLS_coefficients=ols,
        ridge_coefficients=ridge,
        HMM_coefficients=hmm,
        OLS_rank=int(rank),
        OLS_retained_condition=retained,
        OLS_singular_values=singular,
        ridge=diag,
        privileged_label_vectors=int(valid.sum()),
        calibration_end=c.stop,
    )
