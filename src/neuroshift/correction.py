"""Targeted correction (Phase 5) and the integrated self-correcting loop (Phase 7).

One streaming loop with switchable components. At the end of window k the system reads only
past neural data, its own past outputs, and causally computed attribution features, then sets
the state used for window k+1:

    decode -> detect (p_move, error risk) -> identify (attributor) -> select intervention
           -> correct (renormalise, fill dead channels, hold, remove output bias, movement gain)
           -> learn (episodic memory, Phase 6) -> next window

Every intervention is logged. Nothing here reads labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neuroshift.decoders.linear import LinearDecoder
from neuroshift.preprocessing.causal import NormParams, features_from_smoothed, smooth


@dataclass
class Components:
    renorm: bool = True  # U: running normalisation
    targeted: bool = False  # use attribution to choose interventions
    fill_dropout: bool = True  # (targeted) zero-out dead channels' inputs when 'dropout' is attributed
    hold_noise: bool = True  # (targeted) fall back to zero velocity during attributed noise bursts
    remove_bias: bool = True  # (targeted) subtract rest-period output mean when 'bias' is attributed
    freeze_on_noise: bool = True  # (targeted) do not let noise bursts update normalisation
    gain: bool = False  # movement-gated output gain (from Phase 3 detector)
    memory: bool = False  # Phase 6 episodic memory warm start
    oracle_cause: str | None = None  # diagnostic only: true cause from onset, bypassing the attributor
    persist: int = 5  # consecutive windows of the same attributed cause before a targeted intervention (v3)
    release: int = 5  # see run_loop: an active intervention is released after persist + release
    # consecutive windows without its cause, because the persistence filter also applies to "none"
    abstain_risk: float | None = None  # detection-only baseline: hold output when the previous window's
    # movement-based error risk (mean p_move) exceeds this value


@dataclass
class GainTable:
    edges: np.ndarray  # p_move bin edges
    gains: np.ndarray  # per-bin multiplicative gain

    def __call__(self, pm: np.ndarray) -> np.ndarray:
        i = np.clip(np.searchsorted(self.edges, pm, side="right") - 1, 0, len(self.gains) - 1)
        return self.gains[i]

    @staticmethod
    def fit(preds: np.ndarray, y: np.ndarray, pm: np.ndarray, mask: np.ndarray, n_bins: int = 5) -> GainTable:
        edges = np.linspace(0, 1, n_bins + 1)
        g = np.ones(n_bins)
        for b in range(n_bins):
            m = mask & (pm >= edges[b]) & (pm < edges[b + 1] + (b == n_bins - 1))
            if m.sum() > 200:
                num = float(np.sum(preds[m] * y[m]))
                den = float(np.sum(preds[m] ** 2))
                g[b] = max(0.0, num / den) if den > 0 else 1.0
        return GainTable(edges, g)


@dataclass
class Log:
    predictions: np.ndarray
    attributed: list[str] = field(default_factory=list)
    interventions: list[list[str]] = field(default_factory=list)


def run_loop(
    spikes: np.ndarray,
    dec: LinearDecoder,
    comps: Components,
    pm_bins: np.ndarray,
    attr_labels: list[str] | None,
    gain: GainTable | None = None,
    train_mean_counts: np.ndarray | None = None,
    window: int = 50,
    lookback: int = 1500,
    min_obs: int = 500,
    blend: float = 0.5,
    warm_norm: NormParams | None = None,
    oracle_t0: int | None = None,
    injected_bias: np.ndarray | None = None,
    rest_ref: np.ndarray | None = None,
    memory_state: dict | None = None,
) -> Log:
    """``pm_bins``: per-bin movement probability (causal). ``attr_labels``: per-window attribution
    computed causally at window end (index k refers to the window that just ended).
    ``injected_bias``: synthetic output bias of a perturbation (added to the raw decoder output).
    ``rest_ref``: mean decoder output during rest on training data (reference for bias removal).
    ``memory_state``: persistent learning state (Phase 6), mutated in place and kept across calls:
    corrections learned for a cause are stored when they are released and recalled immediately the
    next time that cause is attributed, instead of being re-estimated from scratch."""
    s = smooth(spikes, dec.cfg)
    n = len(s)
    K = int(np.ceil(n / window))
    norm = (warm_norm or dec.norm).copy()
    dead = np.zeros(spikes.shape[1], dtype=bool)
    bias = np.zeros(dec.w.shape[1])
    hold = False
    preds = np.zeros((n, dec.w.shape[1]))
    hist: list[np.ndarray] = []
    log = Log(preds)
    rest_buf: list[np.ndarray] = []
    streak, prev_cause, active_cause, quiet = 0, None, None, 0
    learned_dead = np.zeros(spikes.shape[1], dtype=bool)
    for k in range(K):
        a, b = k * window, min((k + 1) * window, n)
        ctx = s[max(0, a - dec.cfg.history_bins) : b].copy()
        if dead.any():  # dead channels contribute z = 0
            ctx[:, dead] = norm.mean[dead]
        raw = (features_from_smoothed(ctx, norm, dec.cfg) @ dec.w + dec.b)[-(b - a) :]
        if injected_bias is not None:
            raw = raw + injected_bias[a:b]
        p = raw - bias
        if comps.gain and gain is not None:
            p = p * gain(pm_bins[a:b])[:, None]
        if hold or (
            comps.abstain_risk is not None and k > 0 and pm_bins[max(0, a - window) : a].mean() > comps.abstain_risk
        ):
            p = np.zeros_like(p)
        preds[a:b] = p
        # ---- end of window k: decide state for k+1 using data up to b
        acts: list[str] = []
        if comps.oracle_cause is not None:
            cause = comps.oracle_cause if (oracle_t0 is not None and b > oracle_t0) else "none"
        elif comps.targeted and attr_labels is not None:
            cause = attr_labels[k]
        else:
            cause = "none"
        log.attributed.append(cause)
        targeted = comps.targeted or comps.oracle_cause is not None
        # Hysteresis (v3): act on a cause only after `persist` consecutive attributions. A change back
        # to "none" passes the same persistence filter, so an active intervention is released after
        # persist + release (default 10) consecutive windows without its cause. This is the behaviour
        # that produced all Phase 5-7 results (found by tests/integration/test_self_correction.py).
        # Transient noise is the exception: it is acted on at once.
        streak = streak + 1 if cause == prev_cause else 1
        prev_cause = cause
        mem = memory_state if (comps.memory and memory_state is not None) else None
        recalled = mem is not None and cause in mem and active_cause is None and streak >= 2
        if recalled and mem is not None:  # a known, previously corrected pattern: skip the persistence wait
            if cause == "bias":
                bias = mem["bias"].copy()
            if cause == "dropout":
                dead |= mem["dropout"] & (spikes[max(0, b - 250) : b].sum(0) == 0)
            acts.append(f"recall:{cause}")
        elif comps.oracle_cause is None and cause not in ("noise",) and streak < comps.persist:
            cause = "none" if active_cause is None else active_cause
        if cause in ("bias", "dropout"):
            active_cause, quiet = cause, 0
        elif active_cause is not None and cause != "noise":
            quiet += 1
            if quiet >= comps.release:
                if mem is not None:  # learn: keep what was learned for this cause
                    mem[active_cause] = bias.copy() if active_cause == "bias" else learned_dead.copy()
                if active_cause == "bias":
                    bias = np.zeros_like(bias)
                    acts.append("release:bias")
                active_cause, quiet = None, 0
            else:
                cause = active_cause
        hold = targeted and comps.hold_noise and cause == "noise"
        if hold:
            acts.append("hold")
        # Dead-channel mask: a channel is masked only while it has been silent for the last 5 s and
        # its training rate makes that implausible; it is released as soon as it fires again.
        # (v1 kept channels masked forever; see research log, Phase 5.)
        silent = spikes[max(0, b - 250) : b].sum(0) == 0
        active = (train_mean_counts if train_mean_counts is not None else np.ones(len(dead))) > 0.05
        if targeted and comps.fill_dropout and cause == "dropout":
            new_dead = silent & active
            if (new_dead & ~dead).any():
                acts.append(f"fill:{int((new_dead & ~dead).sum())}")
            dead |= new_dead
        dead &= silent
        learned_dead |= dead
        rest = pm_bins[a:b] < 0.3
        if rest.sum() > 10:
            rest_buf.append(raw[rest])
            rest_buf = rest_buf[-30:]
        if targeted and comps.remove_bias and cause == "bias" and rest_buf:
            ref0 = rest_ref if rest_ref is not None else np.zeros_like(bias)
            bias = np.concatenate(rest_buf).mean(0) - ref0
            acts.append("debias")
        skip_update = targeted and comps.freeze_on_noise and cause == "noise"
        if not skip_update:
            hist.append(s[a:b])
        while sum(len(h) for h in hist) - len(hist[0] if hist else []) >= lookback and hist:
            hist.pop(0)
        if comps.renorm and not skip_update and sum(len(h) for h in hist) >= min_obs:
            x = np.concatenate(hist)
            m, sd = x.mean(0), np.maximum(x.std(0), 1e-3)
            norm = NormParams(
                (1 - blend) * norm.mean + blend * m, np.maximum((1 - blend) * norm.std + blend * sd, 1e-3)
            )
            acts.append("renorm")
        log.interventions.append(acts)
    return log
