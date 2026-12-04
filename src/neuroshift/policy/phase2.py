"""Phase 2 adaptation policies (docs/PHASE2_PLAN.md, candidates C1-C5).

Every policy adapts only the input normalisation of a fixed decoder, and sees only neural data
that is already in the past. ``replay_policy`` gives a policy the smoothed rates of the window
that just ended plus its own buffer; labels are not reachable from here.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from neuroshift.data.types import NeuralStream
from neuroshift.decoders.linear import LinearDecoder
from neuroshift.preprocessing.causal import NormParams, features_from_smoothed, smooth
from neuroshift.reliability.scores import ensemble_disagreement, shift_score


# ---------------------------------------------------------------- reference statistics
@dataclass
class Reference:
    """Training-time statistics needed by label-free scores. Built from training data only."""

    norm: NormParams
    pcs: np.ndarray  # (C, k) principal axes of training smoothed rates (z-scored)
    pc_var: np.ndarray  # (k,)
    corr: np.ndarray  # (C, C) training correlation of z-scored smoothed rates
    out_mean: np.ndarray  # decoded output mean on training data
    out_var: np.ndarray  # decoded output variance on training data
    window_scores: dict[str, np.ndarray] = field(default_factory=dict)  # in-distribution score samples

    @staticmethod
    def build(train_smoothed: list[np.ndarray], decoder: LinearDecoder, k: int = 10, window: int = 50) -> Reference:
        s = np.concatenate(train_smoothed)
        z = (s - decoder.norm.mean) / decoder.norm.std
        _, sv, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
        pcs = vt[:k].T
        pc_var = (sv[:k] ** 2) / (len(z) - 1)
        out = np.concatenate([decoder.predict_smoothed(x) for x in train_smoothed])
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.nan_to_num(np.corrcoef(z.T))  # silent channels: correlation 0
        ref = Reference(decoder.norm.copy(), pcs, pc_var, corr, out.mean(0), out.var(0))
        # In-distribution samples of the window scores, for threshold quantiles.
        ms, cs = [], []
        for x in train_smoothed:
            for a in range(0, len(x) - window, window):
                ms.append(mahalanobis_pc(x[a : a + window], ref))
            for a in range(0, len(x) - 1500, 500):
                cs.append(cov_change(x[a : a + 1500], ref))
        ref.window_scores = {"mahal": np.array(ms), "cov": np.array(cs)}
        return ref


def mahalanobis_pc(s_window: np.ndarray, ref: Reference) -> float:
    """Squared Mahalanobis distance of the window mean in the top-k training PC space, per PC.

    Population-level multivariate shift (C1), unlike the per-channel shift score.
    """
    z = (s_window.mean(0) - ref.norm.mean) / ref.norm.std
    p = z @ ref.pcs
    # Window means have variance ~ pc_var / effective samples; normalising by pc_var keeps the
    # score comparable across window sizes up to a constant, which thresholds absorb.
    return float(np.mean(p**2 / ref.pc_var))


def cov_change(s_recent: np.ndarray, ref: Reference) -> float:
    """Mean absolute change of the channel correlation matrix (off-diagonal) against training."""
    z = (s_recent - ref.norm.mean) / ref.norm.std
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.nan_to_num(np.corrcoef(z.T))
    iu = np.triu_indices_from(c, k=1)
    return float(np.mean(np.abs(c[iu] - ref.corr[iu])))


def output_inconsistency(s: np.ndarray, decoder: LinearDecoder, norm: NormParams, ref: Reference) -> float:
    """Distance of decoded-output statistics from the training decoded-output statistics (C4).

    Label-free: compares the decoder's outputs with its own outputs on training data, not with
    behaviour. Mean bias in training-output sd units plus log variance ratio, averaged.
    """
    p = features_from_smoothed(s, norm, decoder.cfg) @ decoder.w + decoder.b
    sd = np.sqrt(ref.out_var)
    bias = (p.mean(0) - ref.out_mean) / sd
    lvr = np.log(np.maximum(p.var(0), 1e-12) / ref.out_var)
    return float(np.mean(bias**2 + lvr**2))


# ---------------------------------------------------------------- policies
@dataclass
class Context:
    """What a policy may read at the end of window k: past neural data only."""

    k: int
    s_hist: np.ndarray  # smoothed rates of the last ``lookback`` bins (ending at window end)
    s_ctx: np.ndarray  # current window plus lag context
    keep: int
    current: NormParams


class Policy:
    name = "base"
    lookback = 1500

    def decide(self, ctx: Context) -> tuple[NormParams | None, dict]:
        raise NotImplementedError


def window_stats(s: np.ndarray, min_std: float = 1e-3) -> NormParams:
    return NormParams(s.mean(0), np.maximum(s.std(0), min_std))


class Static(Policy):
    name = "S_static"

    def decide(self, ctx: Context) -> tuple[NormParams | None, dict]:
        return None, {}


class RunningNorm(Policy):
    """Phase 1 ungated running normalisation (U), reimplemented in the Phase 2 engine."""

    def __init__(self, blend: float = 0.5, min_obs: int = 500, name: str = "U_ungated"):
        self.blend, self.min_obs, self.name = blend, min_obs, name

    def candidate(self, ctx: Context) -> NormParams:
        t = window_stats(ctx.s_hist)
        a = self.blend
        return NormParams(
            (1 - a) * ctx.current.mean + a * t.mean, np.maximum((1 - a) * ctx.current.std + a * t.std, 1e-3)
        )

    def ready(self, ctx: Context) -> bool:
        return len(ctx.s_hist) >= self.min_obs

    def decide(self, ctx: Context) -> tuple[NormParams | None, dict]:
        if not self.ready(ctx):
            return None, {"action": "OBSERVE"}
        return self.candidate(ctx), {"action": "ACCEPT"}


class ShiftTriggered(RunningNorm):
    """C1 (instantaneous) or C2 (CUSUM-accumulated) multivariate shift trigger.

    The running-norm candidate is applied only while the trigger is on. Thresholds are quantiles
    of the same score on training windows (in-distribution), never on test data.
    """

    def __init__(self, ref: Reference, q: float = 0.75, cusum_h: float | None = None, name: str = "C1"):
        super().__init__(name=name)
        self.ref, self.q, self.h = ref, q, cusum_h
        ms = ref.window_scores["mahal"]
        self.thr = float(np.quantile(ms, q))
        self.mu0, self.sd0 = float(np.median(ms)), float(np.std(ms))
        self.S = 0.0

    def decide(self, ctx: Context) -> tuple[NormParams | None, dict]:
        score = mahalanobis_pc(ctx.s_ctx[-ctx.keep :], self.ref)
        if self.h is None:
            on = score > self.thr
            info = {"score": score, "threshold": self.thr}
        else:
            # One-sided CUSUM in units of the training score sd; reference value = training q-quantile.
            self.S = max(0.0, self.S + (score - self.thr) / max(self.sd0, 1e-9))
            on = self.S > self.h
            info = {"score": score, "cusum": self.S, "h": self.h}
        if not self.ready(ctx):
            return None, {"action": "OBSERVE", **info}
        if not on:
            return None, {"action": "CONTINUE", **info}
        return self.candidate(ctx), {"action": "ACCEPT", **info}


class BoundedRateEMA(Policy):
    """C3: always-on normalisation tracking with a fixed, small update rate per window."""

    def __init__(self, eta: float, name: str = "C3"):
        self.eta, self.name = eta, name

    def decide(self, ctx: Context) -> tuple[NormParams | None, dict]:
        w = ctx.s_ctx[-ctx.keep :]
        t = window_stats(w)
        e = self.eta
        # The std of a 1 s window underestimates the session std (autocorrelation); track the
        # mean at rate eta and the second moment around the tracked mean instead.
        mean = (1 - e) * ctx.current.mean + e * t.mean
        var = (1 - e) * ctx.current.std**2 + e * np.mean((w - mean) ** 2, axis=0)
        return NormParams(mean, np.maximum(np.sqrt(var), 1e-3)), {"action": "ACCEPT"}


class ConsistencyChecked(RunningNorm):
    """C4: apply the running-norm candidate only if decoded outputs stay consistent.

    Accept iff inconsistency(candidate) <= inconsistency(current) * (1 + tol), measured on the
    last ``lookback`` bins with the decoder's own training-output statistics as reference.
    """

    def __init__(self, decoder: LinearDecoder, ref: Reference, tol: float, name: str = "C4"):
        super().__init__(name=name)
        self.decoder, self.ref, self.tol = decoder, ref, tol

    def decide(self, ctx: Context) -> tuple[NormParams | None, dict]:
        if not self.ready(ctx):
            return None, {"action": "OBSERVE"}
        cand = self.candidate(ctx)
        d_cur = output_inconsistency(ctx.s_hist, self.decoder, ctx.current, self.ref)
        d_cand = output_inconsistency(ctx.s_hist, self.decoder, cand, self.ref)
        info = {"incons_current": d_cur, "incons_candidate": d_cand}
        if d_cand <= d_cur * (1 + self.tol):
            return cand, {"action": "ACCEPT", **info}
        return None, {"action": "REJECT", **info}


def utility_features(
    ctx: Context,
    cand: NormParams,
    decoder: LinearDecoder,
    members: list[LinearDecoder],
    ref: Reference,
    out_var: np.ndarray,
) -> np.ndarray:
    """Causal features for adaptation-utility estimation (C5). Neural data and model outputs only."""
    w = ctx.s_ctx[-ctx.keep :]
    dis_cur = ensemble_disagreement(ctx.s_ctx, members, ctx.current, out_var, ctx.keep)
    dis_cand = ensemble_disagreement(ctx.s_ctx, members, cand, out_var, ctx.keep)
    inc_cur = output_inconsistency(ctx.s_hist, decoder, ctx.current, ref)
    inc_cand = output_inconsistency(ctx.s_hist, decoder, cand, ref)
    step = float(np.mean(np.abs(cand.mean - ctx.current.mean) / ref.norm.std))
    return np.array(
        [
            shift_score(w, ref.norm),
            mahalanobis_pc(w, ref),
            np.log(dis_cur + 1e-9),
            np.log(dis_cand + 1e-9) - np.log(dis_cur + 1e-9),
            np.log(inc_cur + 1e-9),
            np.log(inc_cand + 1e-9) - np.log(inc_cur + 1e-9),
            step,
        ]
    )


UTILITY_FEATURE_NAMES = [
    "shift_diag",
    "mahal_pc",
    "log_dis_current",
    "dlog_dis",
    "log_incons_current",
    "dlog_incons",
    "step_size",
]


class UtilityGated(RunningNorm):
    """C5: apply the candidate when a development-trained classifier predicts positive utility."""

    def __init__(
        self,
        decoder: LinearDecoder,
        members: list[LinearDecoder],
        ref: Reference,
        out_var: np.ndarray,
        model,
        threshold: float = 0.5,
        name: str = "C5",
    ):
        super().__init__(name=name)
        self.decoder, self.members, self.ref, self.out_var = decoder, members, ref, out_var
        self.model, self.threshold = model, threshold

    def decide(self, ctx: Context) -> tuple[NormParams | None, dict]:
        if not self.ready(ctx):
            return None, {"action": "OBSERVE"}
        cand = self.candidate(ctx)
        f = utility_features(ctx, cand, self.decoder, self.members, self.ref, self.out_var)
        p = float(self.model.predict_proba(f[None, :])[0, 1])
        if p > self.threshold:
            return cand, {"action": "ACCEPT", "p_utility": p}
        return None, {"action": "REJECT", "p_utility": p}


# ---------------------------------------------------------------- engine
@dataclass
class PolicyLog:
    session_id: str
    policy: str
    predictions: np.ndarray
    window_bounds: np.ndarray
    actions: list[str]
    info: list[dict]
    norms_mean: np.ndarray  # (K, C) normalisation in force during each window
    compute_s: np.ndarray


def replay_policy(stream: NeuralStream, decoder: LinearDecoder, policy: Policy, window: int = 50) -> PolicyLog:
    """Chronological replay. Predictions for window k use the state fixed at the end of k-1."""
    if stream.n_channels != decoder.norm.mean.size:
        raise ValueError(f"{stream.session_id}: channel count mismatch")
    import time

    s = smooth(stream.spikes, decoder.cfg)
    t_len = stream.n_bins
    n_win = int(np.ceil(t_len / window))
    preds = np.zeros((t_len, decoder.w.shape[1]))
    bounds = np.zeros((n_win, 2), dtype=int)
    norm = decoder.norm.copy()
    hist: deque[np.ndarray] = deque()
    n_hist = 0
    actions, infos, means, cost = [], [], np.zeros((n_win, len(norm.mean))), np.zeros(n_win)
    for k in range(n_win):
        a, b = k * window, min((k + 1) * window, t_len)
        bounds[k] = (a, b)
        ctx_s = s[max(0, a - decoder.cfg.history_bins) : b]
        preds[a:b] = (features_from_smoothed(ctx_s, norm, decoder.cfg) @ decoder.w + decoder.b)[-(b - a) :]
        means[k] = norm.mean
        t0 = time.perf_counter()
        hist.append(s[a:b])
        n_hist += b - a
        while hist and n_hist - len(hist[0]) >= policy.lookback:
            n_hist -= len(hist.popleft())
        ctx = Context(k, np.concatenate(hist), ctx_s, b - a, norm)
        new, info = policy.decide(ctx)
        if new is not None:
            norm = new
        actions.append(info.get("action", "NONE"))
        infos.append(info)
        cost[k] = time.perf_counter() - t0
    return PolicyLog(stream.session_id, policy.name, preds, bounds, actions, infos, means, cost)
