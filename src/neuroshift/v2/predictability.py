"""Gate 2B causal context and fixed statistical predictors. Inference receives no labels."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit

from neuroshift.correction import GainTable
from neuroshift.decoders.linear import LinearDecoder
from neuroshift.preprocessing.causal import FeatureConfig, NormParams
from neuroshift.v2.headroom import prepare

FC = FeatureConfig(tau_ms=240, n_lags=4, lag_stride=8)
RHOS = np.array([0.25, 0.5, 0.75, 1.0])
GROUPS = {
    "activity": (0, 16),
    "dynamics": (16, 48),
    "direction": (48, 64),
    "adaptation": (64, 71),
    "ensemble": (71, 79),
    "time": (79, 80),
}


def feature_names() -> list[str]:
    names = [f"activity_{s}s_{v}" for s in (0.2, 1, 5, 30) for v in ("mean", "sd", "silent", "shift")]
    names += [f"pc_{v}_{j}" for v in ("mean", "variance", "innovation") for j in range(10)]
    names += ["innovation_norm", "reconstruction_error"]
    names += [f"output_{j}" for j in range(7)] + [f"direction_{j}" for j in range(7)]
    names += [
        "magnitude",
        "turn",
        "mean_shift",
        "scale_shift",
        "last_mean_update",
        "min_scale",
        "update_age",
        "inferred_movement",
        "output_energy",
    ]
    names += [f"ensemble_variance_{j}" for j in range(7)] + ["ensemble_cosine", "elapsed_seconds"]
    assert len(names) == 80
    return names


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    z = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(z == 1).tolist(), np.flatnonzero(z == -1).tolist(), strict=True))


def rolling(x: np.ndarray, width: int, breaks: np.ndarray) -> np.ndarray:
    """Trailing means, reset at recording/retained-training boundaries."""
    result = np.zeros_like(x, dtype=float)
    for a, b in zip(breaks[:-1], breaks[1:], strict=True):
        q = x[a:b]
        cs = np.r_[np.zeros((1, q.shape[1])), np.cumsum(q, axis=0)]
        ends = np.arange(1, len(q) + 1)
        starts = np.maximum(0, ends - width)
        result[a:b] = (cs[ends] - cs[starts]) / (ends - starts)[:, None]
    return result


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def decoder(b: dict[str, Any]) -> LinearDecoder:
    return LinearDecoder(FC, NormParams(b["mean"], b["std"]), b["w"], b["bias"])


def neural_trace(spikes: np.ndarray, b: dict[str, Any], allowed: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Exact V1 U; excluded source intervals cannot affect training replay states."""
    n, c = spikes.shape
    active = np.ones(n, bool) if allowed is None else allowed
    out = {
        "u": np.full((n, 7), np.nan),
        "static": np.full((n, 7), np.nan),
        "pm": np.full(n, np.nan),
        "gain": np.full(n, np.nan),
        "x": np.full((n, c * 4), np.nan),
        "sm": np.full((n, c), np.nan),
        "adapt": np.full((n, 5), np.nan),
    }
    d = decoder(b)
    for a, z in spans(active):
        f = prepare(spikes[a:z], d, b["pcs"])
        out["x"][a:z], out["sm"][a:z] = f.adaptive, f.smoothed
        out["u"][a:z] = f.adaptive @ d.w + d.b
        out["static"][a:z] = f.static @ d.w + d.b
        out["pm"][a:z] = expit(f.static @ b["movement_w"] + b["movement_b"])
        out["gain"][a:z] = GainTable(b["gain_edges"], b["gains"])(out["pm"][a:z])
        norm = d.norm.copy()
        last, change = 0, 0.0
        for lo in range(0, z - a, 50):
            hi = min(lo + 50, z - a)
            indices = np.arange(lo, hi)
            block = np.c_[
                np.full(hi - lo, np.linalg.norm((norm.mean - d.norm.mean) / d.norm.std)),
                np.full(hi - lo, np.linalg.norm(np.log(norm.std / d.norm.std))),
                np.full(hi - lo, change),
                np.full(hi - lo, norm.std.min()),
                (indices + 1 - last) * 0.02,
            ]
            if hi >= 500:
                h = f.smoothed[max(0, hi - 1500) : hi]
                mu = 0.5 * norm.mean + 0.5 * h.mean(0)
                sd = np.maximum(0.5 * norm.std + 0.5 * np.maximum(h.std(0), 1e-3), 1e-3)
                change = float(np.max(np.abs(mu - norm.mean) / d.norm.std))
                norm = NormParams(mu, sd)
                last = hi
                block[-1] = [
                    np.linalg.norm((mu - d.norm.mean) / d.norm.std),
                    np.linalg.norm(np.log(sd / d.norm.std)),
                    change,
                    sd.min(),
                    0,
                ]
            out["adapt"][a + lo : a + hi] = block
    return out


def context(
    spikes: np.ndarray,
    b: dict[str, Any],
    breaks: np.ndarray,
    allowed: np.ndarray | None = None,
    frame: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Bin-end context, independent of eval masks, true movement and target labels."""
    t = neural_trace(spikes, b, allowed)
    f = b if frame is None else frame
    active = np.ones(len(spikes), bool) if allowed is None else allowed
    edges = np.unique(np.r_[breaks, [p for pair in spans(active) for p in pair]]).astype(int)
    # Finite placeholders are restricted to excluded rows, which are never training/evaluation examples.
    sm = np.nan_to_num(t["sm"])
    z = (sm - f["mean"]) / f["std"]
    pc = z @ f["pcs"]
    prev = np.r_[np.zeros((1, 10)), pc[:-1]]
    prev[edges[edges < len(prev)]] = 0
    innovation = pc - prev @ f["ar_w"] - f["ar_b"]
    u = np.nan_to_num(t["u"])
    us = u / f["ys"]
    direction = unit(us)
    before = np.r_[np.zeros((1, 7)), direction[:-1]]
    before[edges[edges < len(before)]] = 0
    turn = np.arccos(np.clip(np.sum(direction * before, 1), -1, 1))
    turn[(np.linalg.norm(us, axis=1) == 0) | (np.linalg.norm(before, axis=1) == 0)] = 0
    ens = (np.einsum("nf,mfd->nmd", np.nan_to_num(t["x"]), b["ensemble_w"]) + b["ensemble_b"]) / f["ys"]
    activity = []
    for width in (10, 50, 250, 1500):
        mean = rolling(sm, width, edges)
        zero = rolling(spikes, width, edges) == 0
        activity.append(
            np.c_[mean.mean(1), mean.std(1), zero.mean(1), np.sqrt(np.mean(((mean - f["mean"]) / f["std"]) ** 2, 1))]
        )
    reconstruction = np.mean((z - pc @ f["pcs"].T) ** 2, 1)
    norms = np.linalg.norm(innovation, axis=1)
    dyn = np.c_[
        rolling(pc, 50, edges),
        np.maximum(rolling(pc**2, 50, edges) - rolling(pc, 50, edges) ** 2, 0),
        rolling(innovation, 50, edges),
        rolling(norms[:, None], 50, edges),
        rolling(reconstruction[:, None], 50, edges),
    ]
    adaptation = np.c_[
        np.nan_to_num(t["adapt"]),
        rolling(np.nan_to_num(t["pm"])[:, None], 50, edges),
        rolling(np.mean(us**2, 1)[:, None], 50, edges),
    ]
    # Ensemble tensors have shape [time, member, output]; members share adapted feature coordinates.
    eunit = unit(ens)
    cos = np.mean([np.sum(eunit[:, i] * eunit[:, j], 1) for i, j in ((0, 1), (0, 2), (1, 2))], 0)
    raw = np.column_stack(
        [
            *activity,
            dyn,
            (u - f["ym"]) / f["ys"],
            direction,
            np.linalg.norm(us, axis=1),
            turn,
            adaptation,
            np.var(ens, axis=1),
            cos,
            np.arange(len(u)) * 0.02,
        ]
    )
    if raw.shape[1] != 80:
        raise AssertionError("feature schema drift")
    raw[~active] = np.nan
    t["raw"] = raw
    return t


def gain_bank(t: dict[str, np.ndarray]) -> np.ndarray:
    u = t["u"]
    d = (np.clip(t["gain"], 0, 2) - 1)[:, None] * u
    return np.concatenate(
        [
            u[:, None],
            u[:, None] + RHOS[None, :, None] * d[:, None],
            t["static"][:, None],
            (u * t["gain"][:, None])[:, None],
        ],
        axis=1,
    )


def utility_terms(y: np.ndarray, bank: np.ndarray, variance: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loss = np.mean((y[:, None] - bank) ** 2 / variance, axis=2)
    delta = bank[:, 4] - bank[:, 0]
    aa = np.mean((y - bank[:, 0]) * delta / variance, axis=1)
    bb = np.mean(delta**2 / variance, axis=1)
    return loss[:, :1] - loss, aa, bb


def design_matrix(x: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    missing = ~np.isfinite(x)
    x = np.where(missing, model["impute"], x)
    z = (np.clip(x, model["lower"], model["upper"]) - model["mean"]) / model["scale"]
    z = np.c_[z, missing.astype(float)]
    if model["family"] == "additive":
        z = np.hstack([z, *[np.maximum(z - knot, 0) for knot in model["knots"]]])
    return z


def predict_utility(x: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    q = design_matrix(x, model) @ model["w"] + model["bias"]
    if model["family"] == "factorised":
        q = np.c_[2 * RHOS[None] * q[:, :1] - RHOS[None] ** 2 * np.maximum(q[:, 1:2], 0), q[:, 2:]]
    return q


def probability(x: np.ndarray, model: dict[str, Any], name: str) -> np.ndarray:
    z = design_matrix(x, model)
    p = expit(z @ model[name + "_w"] + model[name + "_bias"])
    return expit(
        np.log(np.maximum(p, 1e-12) / np.maximum(1 - p, 1e-12)) * model[name + "_cal_w"] + model[name + "_cal_b"]
    )
