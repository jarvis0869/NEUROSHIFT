"""Gate 1 finite model classes and causal inference, with explicit supervised fitting.

All calibration indices and targets are supplied by the offline experiment harness.
Prediction methods accept features/neural observations only. Ridge objectives use
mean summed squared error in source-standardised output coordinates plus lambda
squared parameter distance; intercepts are unpenalised unless stated otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from neuroshift.data.types import NeuralStream
from neuroshift.decoders.linear import LinearDecoder
from neuroshift.policy.phase2 import RunningNorm, replay_policy
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, features_from_smoothed, smooth


@dataclass
class Features:
    static: np.ndarray
    adaptive: np.ndarray
    smoothed: np.ndarray
    latent: np.ndarray
    latent_lags: np.ndarray


def prepare(spikes: np.ndarray, dec: LinearDecoder, pcs: np.ndarray) -> Features:
    """Past-only filtering and U, including consistent treatment of every lag."""
    sm = smooth(spikes, dec.cfg)
    static = features_from_smoothed(sm, dec.norm, dec.cfg)
    u = RunningNorm()
    log = replay_policy(NeuralStream("features", spikes), dec, u)
    # The recorded means plus the exact window update reconstruct adapted features.
    adaptive = np.zeros_like(static)
    norm = dec.norm.copy()
    for a in range(0, len(sm), 50):
        b = min(a + 50, len(sm))
        ctx = sm[max(0, a - dec.cfg.history_bins) : b]
        adaptive[a:b] = features_from_smoothed(ctx, norm, dec.cfg)[-(b - a) :]
        if b >= 500:
            h = sm[max(0, b - 1500) : b]
            norm = NormParams(
                0.5 * norm.mean + 0.5 * h.mean(0), np.maximum(0.5 * norm.std + 0.5 * np.maximum(h.std(0), 1e-3), 1e-3)
            )
    np.testing.assert_allclose(adaptive @ dec.w + dec.b, log.predictions, atol=1e-10)
    latent = adaptive[:, : len(dec.norm.mean)] @ pcs
    # Apply the current normalisation to all lag blocks, as in V1 U.
    ll = np.concatenate(
        [adaptive[:, i * len(dec.norm.mean) : (i + 1) * len(dec.norm.mean)] @ pcs for i in range(dec.cfg.n_lags)], 1
    )
    return Features(static, adaptive, sm, latent, ll)


def ridge(x: np.ndarray, y: np.ndarray, lam: float, prior: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    alpha = len(x) * lam
    rhs = xc.T @ yc
    if prior is not None:
        rhs += alpha * prior
    w = cho_solve(cho_factor(xc.T @ xc + alpha * np.eye(x.shape[1]), check_finite=False), rhs, check_finite=False)
    return w, ym - xm @ w


def reparameterise(dec: LinearDecoder, norm: NormParams) -> tuple[np.ndarray, np.ndarray]:
    """Same affine function after changing coordinates, once all lags exist."""
    ratio = np.tile(norm.std / dec.norm.std, dec.cfg.n_lags)
    shift = np.tile((norm.mean - dec.norm.mean) / dec.norm.std, dec.cfg.n_lags)
    return ratio[:, None] * dec.w, dec.b + shift @ dec.w


@dataclass
class Model:
    family: str
    params: dict[str, Any]
    details: dict[str, Any] = field(default_factory=dict)

    def predict(self, f: Features, dec: LinearDecoder, ym: np.ndarray, ys: np.ndarray) -> np.ndarray:
        p = self.params
        if self.family in ("readout", "representation"):
            return (f.adaptive @ p["w"] + p["b"]) * ys + ym
        if self.family == "affine":
            c = len(dec.norm.mean)
            z = f.adaptive.reshape(len(f.adaptive), dec.cfg.n_lags, c)
            out = np.einsum("nlc,lcd->nd", z * p["gain"], dec.w.reshape(dec.cfg.n_lags, c, -1)) + dec.b
            for lag in range(dec.cfg.n_lags):
                start = lag * dec.cfg.lag_stride
                out[start:] += p["offset"] @ dec.w.reshape(dec.cfg.n_lags, c, -1)[lag]
            return out
        if self.family == "rotation":
            z = f.latent_lags.reshape(len(f.latent_lags), dec.cfg.n_lags, -1)
            return np.einsum("nlc,ck,lkd->nd", z, p["q"], p["w"]) + p["b"]
        if self.family == "kalman":
            return kalman_predict(f.latent, p) * ys + ym
        raise ValueError(self.family)


def fit_model(
    family: str,
    f: Features,
    y: np.ndarray,
    idx: np.ndarray,
    lam: float,
    dec: LinearDecoder,
    ym: np.ndarray,
    ys: np.ndarray,
    latent_readout: tuple[np.ndarray, np.ndarray],
    rank: int = 7,
    starts: tuple[int, ...] = (0,),
) -> Model:
    if family == "readout" and lam == -1.0:
        return Model(
            "readout",
            {"w": dec.w / ys, "b": (dec.b - ym) / ys},
            {"selection_candidate": "unchanged_source_decoder", "lambda": None},
        )
    target = (y[idx] - ym) / ys
    x = f.adaptive[idx]
    if family in ("readout", "representation"):
        prior = dec.w / ys if family == "readout" else None
        w, b = ridge(x, target, lam, prior)
        if family == "representation" and rank < y.shape[1]:
            xc = x - x.mean(0)
            gram = w.T @ (xc.T @ xc + len(x) * lam * np.eye(x.shape[1])) @ w
            _, v = np.linalg.eigh(gram)
            v = v[:, -rank:]
            w = w @ v @ v.T
            b = target.mean(0) - x.mean(0) @ w
        return Model(family, {"w": w, "b": b}, {"rank": rank, "lambda": lam})
    if family == "affine":
        c = len(dec.norm.mean)
        w = (dec.w / ys).reshape(dec.cfg.n_lags, c, -1)
        g = np.einsum("nlc,lcd->ndc", x.reshape(len(x), dec.cfg.n_lags, c), w)
        flat = g.reshape(-1, c)
        summed = g.sum(0).T
        offsets = w.sum(0)  # (channels, outputs); training indices have full lag history
        residual = target - (x @ dec.w + dec.b - ym) / ys
        gg = flat.T @ flat / len(x)
        ga = summed @ offsets.T / len(x)
        aa = offsets @ offsets.T
        gram = np.block([[gg, ga], [ga.T, aa]])
        rhs = np.r_[np.einsum("ndc,nd->c", g, residual) / len(x), offsets @ residual.mean(0)]
        theta = cho_solve(cho_factor(gram + lam * np.eye(2 * c), check_finite=False), rhs, check_finite=False)
        return Model(
            family,
            {"gain": 1 + theta[:c], "offset": theta[c:]},
            {"lambda": lam, "offset_rank": int(np.linalg.matrix_rank(offsets))},
        )
    if family == "rotation":
        lw, lb = latent_readout
        k = f.latent.shape[1]
        z = f.latent_lags[idx].reshape(len(idx), dec.cfg.n_lags, k)
        weights = (lw / ys).reshape(dec.cfg.n_lags, k, -1)
        design = np.einsum("nlc,lkd->ndck", z, weights).reshape(-1, k * k)
        rhs = design.T @ ((y[idx] - lb) / ys).ravel() / len(idx)
        gram = design.T @ design / len(idx)
        eye = np.eye(k)
        q0 = eye.ravel()
        ii, jj = np.triu_indices(k, 1)

        def objective(a: np.ndarray) -> tuple[float, np.ndarray]:
            skew = np.zeros((k, k))
            skew[ii, jj] = a
            skew[jj, ii] = -a
            inv = np.linalg.solve(eye - skew, eye)
            q = inv @ (eye + skew)
            v = q.ravel()
            loss = float(v @ gram @ v - 2 * v @ rhs + lam * np.sum((v - q0) ** 2))
            gq = (2 * (gram @ v - rhs) + 2 * lam * (v - q0)).reshape(k, k)
            gs = inv.T @ gq @ (q + eye).T
            return loss, gs[ii, jj] - gs[jj, ii]

        fits = []
        best = None
        for seed in starts:
            a = np.zeros(len(ii)) if seed == 0 else np.random.default_rng(seed).normal(0, 0.05, len(ii))
            res = minimize(
                objective, a, jac=True, method="L-BFGS-B", options={"maxiter": 100, "ftol": 1e-10, "gtol": 1e-7}
            )
            fits.append(
                {
                    "seed": seed,
                    "success": bool(res.success),
                    "iterations": int(res.nit),
                    "objective": float(res.fun),
                    "message": str(res.message),
                }
            )
            if best is None or res.fun < best.fun:
                best = res
        assert best is not None
        skew = np.zeros((k, k))
        skew[ii, jj] = best.x
        skew[jj, ii] = -best.x
        q = np.linalg.solve(eye - skew, eye + skew)
        return Model(
            family,
            {"q": q, "w": lw.reshape(dec.cfg.n_lags, k, -1), "b": lb},
            {"lambda": lam, "fits": fits, "orthogonality_error": float(np.max(np.abs(q.T @ q - eye)))},
        )
    if family == "kalman":
        return Model(family, fit_kalman(f.latent, y, idx, lam, ym, ys), {"lambda": lam})
    raise ValueError(family)


def fit_kalman(
    obs: np.ndarray, y: np.ndarray, idx: np.ndarray, lam: float, ym: np.ndarray, ys: np.ndarray
) -> dict[str, Any]:
    yy = (y - ym) / ys
    ix = np.flatnonzero(idx) if idx.dtype == bool else idx
    pair = ix[np.isin(ix - 1, ix)]
    if len(pair) < 20:
        raise ValueError("too few consecutive calibration pairs for dynamics")
    a, ab = ridge(yy[pair - 1], yy[pair], lam, np.eye(y.shape[1]))
    radius = float(np.max(np.abs(np.linalg.eigvals(a))))
    if radius >= 0.999:
        a *= 0.999 / radius
    ab = yy[pair].mean(0) - yy[pair - 1].mean(0) @ a
    h, hb = ridge(yy[ix], obs[ix], lam)

    def covariance(residual: np.ndarray) -> np.ndarray:
        cov = residual.T @ residual / len(residual)
        v, u = np.linalg.eigh(cov)
        return (u * np.maximum(v, 1e-6)) @ u.T

    q = covariance(yy[pair] - yy[pair - 1] @ a - ab)
    r = covariance(obs[ix] - yy[ix] @ h - hb)
    p = np.eye(y.shape[1])
    identity = np.eye(y.shape[1])
    for _ in range(200):
        prior = a.T @ p @ a + q
        gain = np.linalg.solve(h.T @ prior @ h + r, h.T @ prior).T
        new = (identity - gain @ h.T) @ prior
        if np.max(np.abs(new - p)) < 1e-9:
            break
        p = new
    return {"a": a, "ab": ab, "h": h, "hb": hb, "gain": gain, "spectral_radius_before_clip": radius}


def kalman_predict(obs: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    state = np.zeros(len(p["ab"]))
    out = np.zeros((len(obs), len(state)))
    for i, z in enumerate(obs):
        state = state @ p["a"] + p["ab"]
        state = state + (z - state @ p["h"] - p["hb"]) @ p["gain"].T
        out[i] = state
    return out


def gaussian_score(observed: np.ndarray, expected: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Neural predictive log score. No candidate interpretation is an argument."""
    return -0.5 * np.sum(np.log(2 * np.pi * variance) + (observed - expected) ** 2 / variance, axis=1)


def neural_prediction(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A_t predicts B_(t+1). Previous-bin input for every current prediction."""
    previous = np.vstack([np.zeros((1, x.shape[1])), x[:-1]])
    return previous @ w + b


def prefix_key(history: np.ndarray, min_bins: int = 100) -> np.ndarray | None:
    """A retrieval key is available only after the observation prefix exists."""
    return None if len(history) < min_bins else history[:min_bins].mean(0)


def raw_features(spikes: np.ndarray, norm: NormParams, cfg: FeatureConfig) -> np.ndarray:
    return features_from_smoothed(smooth(spikes, cfg), norm, cfg)
