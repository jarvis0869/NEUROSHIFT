"""Source/design fits for Gate 2; assessment inference is label isolated."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from neuroshift.correction import GainTable
from neuroshift.data.types import NeuralStream, Session
from neuroshift.decoders.linear import LinearDecoder, fit_linear, train_mask
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, smooth
from neuroshift.v2.correction import Probability, Verifier, candidates, multiplier, reduce_windows
from neuroshift.v2.headroom import prepare, ridge

FC = FeatureConfig(tau_ms=240, n_lags=4, lag_stride=8)


def subset(s: Session, channels: np.ndarray) -> Session:
    return Session(NeuralStream(s.session_id, s.stream.spikes[:, channels]), s.labels, s.split, s.source_files)


def probability_fit(x: np.ndarray, y: np.ndarray) -> Probability:
    if len(x) == 0:
        return Probability(np.zeros(x.shape[1]), np.ones(x.shape[1]), np.zeros(x.shape[1]), 0.0)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    if len(np.unique(y)) < 2:
        p = float((y.sum() + 1) / (len(y) + 2))
        return Probability(mean, scale, np.zeros(x.shape[1]), float(np.log(p / (1 - p))))
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1, max_iter=1000, random_state=0).fit(scaler.transform(x), y)
    return Probability(scaler.mean_, np.maximum(scaler.scale_, 1e-8), model.coef_[0], float(model.intercept_[0]))


def save_probability(target: dict[str, Any], name: str, model: Probability) -> None:
    for key, value in asdict(model).items():
        target[name + "_" + key] = np.asarray(value)


def read_probability(source: dict[str, Any], name: str) -> Probability:
    return Probability(**{key: source[name + "_" + key] for key in ("mean", "scale", "coef", "intercept")})


def decoder(b: dict[str, Any]) -> LinearDecoder:
    return LinearDecoder(FC, NormParams(b["mean"], b["std"]), b["w"], b["bias"])


def fit_source(sessions: list[Session], a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    src = [subset(s, a) for s in sessions]
    dec = fit_linear(src, FC, 300000)
    fs = [prepare(s.stream.spikes, dec, np.eye(len(a), 1)) for s in src]
    x = np.concatenate([f.static for f in fs])
    y = np.concatenate([s.labels.kinematics for s in src])
    valid = np.concatenate([s.labels.eval_mask for s in src])
    mask = np.concatenate([train_mask(s) for s in src])
    move = ~np.all(np.abs(y) < 1e-3, axis=1)
    idx = np.random.default_rng(0).choice(np.flatnonzero(valid), min(40000, int(valid.sum())), replace=False)
    clf = LogisticRegression(C=0.01, max_iter=500, random_state=0).fit(x[idx], move[idx])
    pm = clf.predict_proba(x)[:, 1]
    oof = []
    loo = []
    for k, s in enumerate(src):
        d = fit_linear([q for j, q in enumerate(src) if j != k], FC, 300000)
        f = prepare(s.stream.spikes, d, np.eye(len(a), 1))
        oof.append(f.adaptive @ d.w + d.b)
        loo.append(d)
    gain = GainTable.fit(np.concatenate(oof), y, pm, valid)
    z = np.concatenate([(f.smoothed - dec.norm.mean) / dec.norm.std for f in fs])
    _, pcs = np.linalg.eigh(z.T @ z)
    result = dict(
        a=a,
        b=b,
        w=dec.w,
        bias=dec.b,
        mean=dec.norm.mean,
        std=dec.norm.std,
        pcs=pcs[:, -10:][:, ::-1],
        ym=y[mask].mean(0),
        ys=np.maximum(y[mask].std(0), 1e-8),
        gain_edges=gain.edges,
        gains=gain.gains,
        loo_w=np.array([d.w for d in loo]),
        loo_b=np.array([d.b for d in loo]),
        loo_mean=np.array([d.norm.mean for d in loo]),
        loo_std=np.array([d.norm.std for d in loo]),
        movement_w=clf.coef_[0],
        movement_b=clf.intercept_[0],
    )
    if len(b):
        rates = np.concatenate([np.log1p(smooth(s.stream.spikes[:, b], FC)) for s in sessions])
        result.update(b_mean=rates.mean(0), b_sd=np.maximum(rates.std(0), 1e-8))
    return result


def inputs(spikes: np.ndarray, b: dict[str, Any]) -> dict[str, np.ndarray]:
    d = decoder(b)
    f = prepare(spikes[:, b["a"].astype(int)], d, b["pcs"])
    u = f.adaptive @ d.w + d.b
    from scipy.special import expit

    pm = expit(f.static @ b["movement_w"] + b["movement_b"])
    gain = GainTable(b["gain_edges"], b["gains"])(pm)
    history = np.r_[np.zeros((1, 10)), ((f.smoothed - b["mean"]) / b["std"] @ b["pcs"])[:-1]]
    shift = np.mean(((f.smoothed - b["mean"]) / b["std"]) ** 2, axis=1)
    features = reduce_windows(np.c_[pm, np.mean(u**2 / b["ys"] ** 2, axis=1), np.arange(len(u)) * 0.02, shift])
    return dict(x=f.adaptive, u=u, static=f.static @ d.w + d.b, pm=pm, gain=gain, history=history, features=features)


def observed(spikes: np.ndarray, b: dict[str, Any]) -> np.ndarray:
    return (np.log1p(smooth(spikes[:, b["b"].astype(int)], FC)) - b["b_mean"]) / b["b_sd"]


def neural_fit(
    sessions: list[Session], bundle: dict[str, Any], lam: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hs, ys, bs, masks = [], [], [], []
    for s in sessions:
        p = inputs(s.stream.spikes, bundle)
        hs.append(p["history"])
        ys.append((s.labels.kinematics - bundle["ym"]) / bundle["ys"])
        bs.append(observed(s.stream.spikes, bundle))
        masks.append(s.labels.eval_mask & (np.arange(s.stream.n_bins) >= 24))
    h, y, z, mask = np.concatenate(hs), np.concatenate(ys), np.concatenate(bs), np.concatenate(masks)
    hw, hb = ridge(h[mask], z[mask], lam)
    cw, cb = ridge(np.c_[h, y][mask], z[mask], lam)
    return hw, hb, cw, cb, z[mask].mean(0), np.maximum(z[mask].var(0), 0.01)


def install_verifier(bundle: dict[str, Any], params: tuple[np.ndarray, ...], variances: tuple[np.ndarray, ...]) -> None:
    for name, value in zip(
        ("history_w", "history_b", "conditional_w", "conditional_b", "intercept", "intercept_var"), params, strict=True
    ):
        bundle["verifier_" + name] = value
    bundle["verifier_history_var"], bundle["verifier_conditional_var"] = variances


def verifier(bundle: dict[str, Any]) -> Verifier:
    keys = (
        "history_w",
        "history_b",
        "conditional_w",
        "conditional_b",
        "history_var",
        "conditional_var",
        "intercept",
        "intercept_var",
    )
    return Verifier(**{k: bundle["verifier_" + k] for k in keys}, y_mean=bundle["ym"], y_sd=bundle["ys"])


def bank(p: dict[str, np.ndarray], cap: float, rate: float) -> np.ndarray:
    bounded = candidates(p["u"], multiplier(p["gain"], cap, rate), np.arange(5) / 4)
    wrong = p["u"].copy()
    wrong[:, :2] = wrong[:, :2] @ np.array([[0.0, -1.0], [1.0, 0.0]])
    return np.concatenate(
        [bounded, p["static"][:, None], (p["u"] * p["gain"][:, None])[:, None], (2 * p["u"])[:, None], wrong[:, None]],
        axis=1,
    )
