"""Chronological replay with a causality contract.

``replay`` receives a :class:`NeuralStream` only. It has no access to labels, so no code path
in Modes A and B can read ground truth. Within a session:

1. The stream is cut into consecutive windows of ``window`` bins.
2. Predictions for window k use the decoder state fixed at the end of window k-1. They are
   written to the log before anything from window k is used for adaptation.
3. At the end of window k the adapter observes window k, proposes an update, and the gate
   decides. The decision affects window k+1 onward.

Smoothing is computed for the whole stream with a causal filter; this equals bin-by-bin
streaming (tested), and is much faster in Python.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from neuroshift.adaptation.running_norm import RunningNormAdapter, RunningNormConfig
from neuroshift.data.types import NeuralStream
from neuroshift.decoders.linear import LinearDecoder
from neuroshift.policy.gate import Gate, GateConfig
from neuroshift.preprocessing.causal import NormParams, smooth
from neuroshift.reliability.scores import ensemble_disagreement, prediction_jump, shift_score


@dataclass
class UpdateEvent:
    window: int
    bin_end: int  # first bin affected by an accepted update
    action: str
    reasons: list[str]
    n_clipped: int
    norm_before: NormParams
    norm_candidate: NormParams


@dataclass
class ReplayLog:
    session_id: str
    strategy: str
    provenance: str
    predictions: np.ndarray  # (T, D), recorded before any later data was used
    window_bounds: np.ndarray  # (K, 2) [start, end)
    shift: np.ndarray  # (K,) label-free scores per window, computed at window end
    disagreement: np.ndarray
    jump: np.ndarray
    events: list[UpdateEvent] = field(default_factory=list)
    compute_s_per_window: np.ndarray = field(default_factory=lambda: np.zeros(0))


@dataclass(frozen=True)
class StrategySpec:
    name: str
    adapt: bool
    gate: GateConfig | None = None
    adapter: RunningNormConfig = RunningNormConfig()


def replay(
    stream: NeuralStream,
    decoder: LinearDecoder,
    members: list[LinearDecoder],
    out_var: np.ndarray,
    spec: StrategySpec,
    window: int = 50,
) -> ReplayLog:
    if stream.n_channels != decoder.norm.mean.size:
        # Missing or extra channels must be resolved explicitly (see preprocessing.channels),
        # never by silent truncation or padding.
        raise ValueError(
            f"{stream.session_id}: stream has {stream.n_channels} channels, decoder expects {decoder.norm.mean.size}"
        )
    dec = decoder.copy()
    reference = decoder.norm.copy()  # training statistics; fixed
    s = smooth(stream.spikes, dec.cfg)
    t_len = stream.n_bins
    n_win = int(np.ceil(t_len / window))
    preds = np.zeros((t_len, dec.w.shape[1]))
    bounds = np.zeros((n_win, 2), dtype=int)
    sh, dis, jmp, cost = (np.zeros(n_win) for _ in range(4))
    events: list[UpdateEvent] = []
    adapter = RunningNormAdapter(spec.adapter) if spec.adapt else None
    gate = Gate(spec.gate or GateConfig(), reference) if spec.adapt else None
    checkpoint: NormParams | None = None

    for k in range(n_win):
        a, b = k * window, min((k + 1) * window, t_len)
        bounds[k] = (a, b)
        # Lags reach back before the window, so features are built on a context that starts
        # n_lags - 1 bins earlier (past data only) and the window part is kept.
        ctx = s[max(0, a - dec.cfg.n_lags + 1) : b]
        keep = b - a
        # (2) predict window k with the state fixed before it
        preds[a:b] = dec.predict_smoothed(ctx)[-keep:]
        t0 = time.perf_counter()
        sw = s[a:b]
        sh[k] = shift_score(sw, reference)
        dis[k] = ensemble_disagreement(ctx, members, dec.norm, out_var, keep)
        jmp[k] = prediction_jump(preds[max(0, a - 1) : b], out_var)

        if adapter is not None and gate is not None:
            if checkpoint is not None:  # an update was accepted at the end of window k-1
                dis_ckpt = ensemble_disagreement(ctx, members, checkpoint, out_var, keep)
                rb = gate.check_rollback(dis[k], dis_ckpt)
                if rb is not None:
                    events.append(UpdateEvent(k, b, rb.action, rb.reasons, 0, dec.norm.copy(), checkpoint.copy()))
                    dec.norm = checkpoint
                checkpoint = None
            adapter.observe(sw)
            raw = adapter.propose(dec.norm)
            cand, n_clip = gate.project(dec.norm, raw)
            dis_cand = ensemble_disagreement(ctx, members, cand, out_var, keep)
            d = gate.decide(adapter.n_observed, sh[k], dis[k], dis_cand)
            events.append(UpdateEvent(k, b, d.action, d.reasons, n_clip, dec.norm.copy(), cand.copy()))
            if d.action == "ACCEPT":
                checkpoint = dec.norm.copy()
                dec.norm = cand
        cost[k] = time.perf_counter() - t0

    return ReplayLog(
        session_id=stream.session_id,
        strategy=spec.name,
        provenance=stream.provenance,
        predictions=preds,
        window_bounds=bounds,
        shift=sh,
        disagreement=dis,
        jump=jmp,
        events=events,
        compute_s_per_window=cost,
    )
