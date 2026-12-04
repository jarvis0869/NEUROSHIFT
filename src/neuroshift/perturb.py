"""Controlled perturbations with known cause, onset and parameters (Phases 4-7).

Applied to raw spike counts from onset ``t0`` (bins) onward; ``bias`` acts on decoder outputs.
All parameters are drawn from a seeded generator and returned so runs are reproducible. These are
synthetic perturbations of real recordings and are always reported separately from natural data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

KNOWN = ["none", "drift", "gain", "dropout", "noise", "remap", "bias"]
UNSEEN = ["crosstalk"]  # never used for training an attributor


@dataclass
class Perturbation:
    kind: str
    t0: int
    params: dict = field(default_factory=dict)

    def apply(self, spikes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = spikes.astype(np.float64).copy()
        n, c = x.shape
        t0, p = self.t0, self.params
        post = slice(t0, n)
        if self.kind in ("none", "bias"):
            return x
        if self.kind == "drift":  # gradual multiplicative change, linear ramp over p['ramp'] bins
            ramp = np.clip((np.arange(n - t0)) / p["ramp"], 0, 1)[:, None]
            x[post] = rng.poisson(x[post] * np.exp(ramp * p["delta"][None, :]))
        elif self.kind == "gain":  # abrupt global gain
            x[post] = rng.poisson(x[post] * p["g"])
        elif self.kind == "dropout":
            x[t0:, p["channels"]] = 0
        elif self.kind == "noise":  # transient broadband burst
            end = min(n, t0 + p["dur"])
            x[t0:end] += rng.poisson(p["lam"], size=(end - t0, c))
        elif self.kind == "remap":  # electrode shift: a subset of channels exchange signals
            idx = p["channels"]
            x[t0:, idx] = x[t0:, np.roll(idx, 1)]
        elif self.kind == "crosstalk":  # shared common-mode signal added to all channels
            common = rng.poisson(p["lam"], size=(n - t0, 1))
            x[post] += common
        return x

    def output_bias(self, n: int, d: int) -> np.ndarray:
        b = np.zeros((n, d))
        if self.kind == "bias":
            b[self.t0 :] = self.params["b"]
        return b


def sample(
    kind: str,
    n_bins: int,
    n_ch: int,
    out_sd: np.ndarray,
    rng: np.random.Generator,
    t0_range: tuple[float, float] = (0.25, 0.5),
) -> Perturbation:
    t0 = int(rng.uniform(*t0_range) * n_bins)
    if kind == "none":
        return Perturbation(kind, t0)
    if kind == "drift":
        return Perturbation(kind, t0, {"delta": rng.normal(0, 0.6, n_ch), "ramp": int(rng.uniform(500, 1500))})
    if kind == "gain":
        g = rng.uniform(1.6, 2.4) if rng.random() < 0.5 else rng.uniform(0.35, 0.6)
        return Perturbation(kind, t0, {"g": float(g)})
    if kind == "dropout":
        return Perturbation(
            kind, t0, {"channels": rng.choice(n_ch, size=int(rng.uniform(0.2, 0.4) * n_ch), replace=False)}
        )
    if kind == "noise":
        return Perturbation(kind, t0, {"lam": float(rng.uniform(1.0, 3.0)), "dur": int(rng.uniform(100, 300))})
    if kind == "remap":
        return Perturbation(
            kind, t0, {"channels": rng.choice(n_ch, size=int(rng.uniform(0.3, 0.5) * n_ch), replace=False)}
        )
    if kind == "bias":
        return Perturbation(kind, t0, {"b": rng.choice([-1, 1], size=len(out_sd)) * rng.uniform(1.0, 2.0) * out_sd})
    if kind == "crosstalk":
        return Perturbation(kind, t0, {"lam": float(rng.uniform(0.5, 1.5))})
    raise ValueError(kind)
