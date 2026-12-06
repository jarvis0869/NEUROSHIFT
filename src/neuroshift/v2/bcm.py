"""Gate 2C Bayesian correction memory (docs/V2_GATE2C_PROTOCOL.md).

Class B (output space): five movement-state cells, a conjugate Gaussian gain per cell (exactly RLS on one-hot
context with its covariance retained), continuous posterior-mean correction, prequential verification on the
*deployed* and *pre-update* predictions, uncertainty/periodic/random feedback, and similarity-gated memory of
sufficient statistics with harmful-cell suspension.

Class N (neural observation): factor-analysis observer on U-normalised smoothed rates, closed-form leave-one-out
channel predictions, exponentially weighted innovation tests, per-channel affine RLS, label-free verification and
episodic memory of verified affine parameters. Runs inside an exact re-implementation of V1 U.

Online code receives neural data, decoder outputs and *arrived* feedback payloads only. Labels for scoring are
handled by the caller.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------------------- class B


@dataclass
class BConfig:
    n_cells: int = 5
    v_query: float = 0.05**2
    query_every: int = 250
    delay: int = 250
    z90: float = 1.645
    min_verify: int = 3
    discount: float = 0.25
    abstain_w: float = 0.1
    harmful_w: float = 0.5
    retrieve_at: int = 1500
    forget: float = 0.0  # added prior variance per arrived anchor (random-walk forgetting)


@dataclass
class Evidence:
    """Sufficient statistics per cell: precision and precision-weighted mean contributions (excluding prior)."""

    prec: np.ndarray
    num: np.ndarray
    harmful: np.ndarray
    key: np.ndarray | None = None
    stats: np.ndarray | None = None  # amendment 2: per-cell (n, sum d, sum d^2) of shadow benefits

    @staticmethod
    def empty(n: int) -> Evidence:
        return Evidence(np.zeros(n), np.zeros(n), np.zeros(n, bool))


@dataclass
class BState:
    m: np.ndarray
    v: np.ndarray
    ev: Evidence
    suspended: np.ndarray
    stats: np.ndarray  # per cell: n, sum d, sum d^2 of shadow pre-update benefits
    status: np.ndarray  # 0 unverified, 1 verified, -1 harmful
    log: list[dict[str, Any]] = field(default_factory=list)
    prior_stats: np.ndarray | None = None  # amendment 2: remembered benefit pseudo-observations
    reversible: bool = False

    def deployed_gain(self) -> np.ndarray:
        g = np.clip(self.m, 0.0, 2.0)
        g[(self.status == -1) | (self.suspended & (self.status != 1))] = 1.0
        return g


def prior_state(m0: np.ndarray, v0: np.ndarray) -> BState:
    n = len(m0)
    return BState(m0.copy(), v0.copy(), Evidence.empty(n), np.zeros(n, bool), np.zeros((n, 3)), np.zeros(n, int))


def apply_memory(
    st: BState, m0: np.ndarray, v0: np.ndarray, prec: np.ndarray, num: np.ndarray, suspend: np.ndarray
) -> None:
    """Combine the source prior with retrieved (already weighted) evidence; keep this session's own evidence."""
    p = 1 / v0 + prec + st.ev.prec
    st.m = (m0 / v0 + num + st.ev.num) / p
    st.v = 1 / p
    st.suspended = suspend.copy()


def update(st: BState, c: int, x: float, z: float, sigma2: float, forget: float) -> None:
    """Conjugate update: x = U'MU, z = U'MY for one anchor bin in cell c. Equals RLS with lambda = 1."""
    v = st.v[c] + forget
    p_new = 1 / v + x / sigma2
    st.m[c] = (st.m[c] / v + z / sigma2) / p_new
    st.v[c] = 1 / p_new
    st.ev.prec[c] += x / sigma2
    st.ev.num[c] += z / sigma2


def verify(st: BState, c: int, d: float, cfg: BConfig) -> None:
    """Prequential test of the pre-update posterior mean on a newly arrived anchor (before it updates anything)."""
    s = st.stats[c]
    s += [1, d, d * d]
    if st.reversible and st.prior_stats is not None:
        s = s + st.prior_stats[c]  # pooled remembered + new evidence; status recomputed every arrival
    n = s[0]
    if n < cfg.min_verify:
        return
    mean = s[1] / n
    sd = np.sqrt(max(s[2] / n - mean**2, 1e-12) * n / (n - 1))
    lo, hi = mean - cfg.z90 * sd / np.sqrt(n), mean + cfg.z90 * sd / np.sqrt(n)
    st.status[c] = 1 if lo > 0 else (-1 if hi < 0 else 0)
    if st.reversible:
        st.ev.harmful[c] = st.status[c] == -1  # reversible: the record follows the current evidence
    elif st.status[c] == -1:
        st.ev.harmful[c] = True


def session_B(
    u: np.ndarray,
    cell: np.ndarray,
    edges: np.ndarray,
    payload: np.ndarray,
    valid: np.ndarray,
    minv: np.ndarray,
    m0: np.ndarray,
    v0: np.ndarray,
    sigma2: np.ndarray,
    cfg: BConfig,
    rule: str,
    rng: np.random.Generator,
    retrieve: Any = None,
    random_slots: np.ndarray | None = None,
    learn: bool = True,
    block: int = 1,
    c_inflate: float = 1.0,
    reversible: bool = False,
) -> dict[str, Any]:
    """Event-driven replay of one session.

    payload/valid: the anchor simulator's source (recorded kinematics and eval mask). They are read only at a
    query's anchor bin, and the result becomes available to the learner only at arrival (query end + delay).
    retrieve(st, t) -> optional callable applying memory at bin cfg.retrieve_at (it sees neural data only).
    """
    n = len(u)
    st = prior_state(m0, v0)
    st.reversible = reversible
    st.prior_stats = np.zeros((cfg.n_cells, 3))
    pred = np.empty_like(u)
    gains_at = np.empty(n)
    slots = [t for t in range(cfg.query_every - 1, n, cfg.query_every)]
    queries, skipped, last = [], 0, 0
    trajectory: list[tuple[int, np.ndarray]] = [(0, st.m.copy())]
    queries_arrived: list[int] = []
    rset = set(random_slots.tolist()) if random_slots is not None else set()
    sset = set(slots)
    dlog: list[dict[str, Any]] = []
    part = np.searchsorted(edges, np.arange(n), side="right") - 1

    def fill(upto: int) -> None:
        nonlocal last
        if upto > last:
            g = st.deployed_gain()
            gains_at[last:upto] = g[cell[last:upto]]
            pred[last:upto] = gains_at[last:upto, None] * u[last:upto]
            last = upto

    arrivals: dict[int, list[np.ndarray]] = {}
    for t in range(n):
        if t in arrivals:
            fill(t + 1)  # bins up to and including t were decided before this payload existed
            for blk in arrivals.pop(t):
                for c in np.unique(cell[blk]):
                    bb = blk[cell[blk] == c]
                    c = int(c)
                    x = float(np.sum(u[bb] * minv * u[bb]))
                    z = float(np.sum(u[bb] * minv * payload[bb]))
                    lu = np.sum(minv * (payload[bb] - u[bb]) ** 2, axis=1)
                    # Prequential: pre-update posterior mean (shadow) and the deployed predictions (already issued).
                    g_pre = float(np.clip(st.m[c], 0, 2))
                    d_shadow = float(np.mean(lu - np.sum(minv * (payload[bb] - g_pre * u[bb]) ** 2, axis=1)))
                    d_dep = float(np.mean(lu - np.sum(minv * (payload[bb] - pred[bb]) ** 2, axis=1)))
                    s2 = c_inflate * sigma2[c]
                    mean, var = st.m[c] * x, st.v[c] * x * x + s2 * x
                    dlog.append(
                        dict(
                            t=t,
                            anchor=int(bb[-1]),
                            bins=len(bb),
                            cell=c,
                            d_shadow=d_shadow,
                            d_deployed=d_dep,
                            covered=bool(abs(z - mean) <= 1.645 * np.sqrt(var)),
                            m_before=st.m[c],
                            v_before=st.v[c],
                        )
                    )
                    if learn:
                        verify(st, c, d_shadow, cfg)
                        update(st, c, x, z, s2, cfg.forget)
                    dlog[-1]["status_after"] = int(st.status[c])
                queries_arrived.append(t)
                trajectory.append((len(queries_arrived), st.m.copy()))
        if retrieve is not None and t == cfg.retrieve_at:
            fill(t + 1)
            retrieve(st, t)
            trajectory.append((len(queries_arrived), st.m.copy()))
        if t in sset or t in rset:
            ask = {"periodic": t in sset, "none": False, "uncertainty": False, "random": t in rset}[rule]
            win = slice(t - 49, t + 1)
            if rule == "uncertainty" and t in sset:
                c_dom = int(np.bincount(cell[win], minlength=cfg.n_cells).argmax())
                ask = bool(st.v[c_dom] > cfg.v_query)
            if ask:
                ok = np.flatnonzero(valid[win]) + t - 49
                arr = t + cfg.delay
                if len(ok) == 0 or arr >= n or part[arr] != part[t]:
                    skipped += 1
                else:
                    if block <= 1:
                        blk = np.array([int(rng.choice(ok))])
                    else:
                        start = t - 49 + int(rng.integers(0, 50 - block + 1)) if block < 50 else t - 49
                        blk = np.arange(start, start + block)
                        blk = blk[valid[blk]]
                    if len(blk) == 0:
                        skipped += 1
                    else:
                        arrivals.setdefault(arr, []).append(blk)
                        queries.append(t)
    fill(n)
    return dict(
        pred=pred,
        gain=gains_at,
        state=st,
        queries=queries,
        skipped=skipped,
        anchors=dlog,
        slots=len(slots),
        trajectory=trajectory,
    )


def session_key(sm: np.ndarray, base_mean: np.ndarray, base_std: np.ndarray, pcs: np.ndarray, t: int) -> np.ndarray:
    """U normalisation mean shift after the first t bins (V1 U update rule), on the source principal axes."""
    mean, std = base_mean.copy(), base_std.copy()
    for hi in range(50, t + 1, 50):
        if hi >= 500:
            h = sm[max(0, hi - 1500) : hi]
            mean = 0.5 * mean + 0.5 * h.mean(0)
            std = np.maximum(0.5 * std + 0.5 * np.maximum(h.std(0), 1e-3), 1e-3)
    return ((mean - base_mean) / base_std) @ pcs


def pooled_memory(
    store: list[Evidence], key: np.ndarray, h: float, cfg: BConfig, mode: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """mode: selective | carry_all | random. Returns weighted evidence (prec, num), suspension mask, record."""
    n = cfg.n_cells
    if not store:
        return np.zeros(n), np.zeros(n), np.zeros(n, bool), dict(abstained=True, reason="empty")
    d = np.array([np.linalg.norm(key - e.key) for e in store])
    w = np.ones(len(store)) if mode == "carry_all" else np.exp(-(d**2) / (2 * h * h))
    rec: dict[str, Any] = dict(distances=d.tolist(), weights=w.tolist())
    if mode != "carry_all" and w.max() < cfg.abstain_w:
        return np.zeros(n), np.zeros(n), np.zeros(n, bool), rec | dict(abstained=True, reason="no similar session")
    prec = sum(wi * cfg.discount * e.prec for wi, e in zip(w, store, strict=True))
    num = sum(wi * cfg.discount * e.num for wi, e in zip(w, store, strict=True))
    if mode == "random":
        perm = rng.permutation(n)
        prec, num = prec[perm], num[perm]
    suspend = np.zeros(n, bool)
    if mode == "selective":
        for wi, e in zip(w, store, strict=True):
            if wi >= cfg.harmful_w:
                suspend |= e.harmful
    return np.asarray(prec), np.asarray(num), suspend, rec | dict(abstained=False, suspended=suspend.tolist())


def pooled_memory_a2(
    store: list[Evidence],
    key: np.ndarray,
    h: float,
    cfg: BConfig,
    mode: str,
    rng: np.random.Generator,
    half_life: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Amendment 2: similarity x discount x age decay; returns gain evidence and benefit pseudo-observations.

    mode: selective | carry_all (weight 1, no decay) | random (selective with permuted cell mapping).
    """
    n = cfg.n_cells
    zero = (np.zeros(n), np.zeros(n), np.zeros((n, 3)))
    if not store:
        return (*zero, dict(abstained=True, reason="empty"))
    d = np.array([np.linalg.norm(key - e.key) for e in store])
    age = np.arange(len(store), 0, -1)
    if mode == "carry_all":
        w = np.ones(len(store))
    else:
        w = np.exp(-(d**2) / (2 * h * h)) * (0.5 ** (age / half_life) if np.isfinite(half_life) else 1.0)
    rec: dict[str, Any] = dict(distances=d.tolist(), weights=w.tolist())
    if mode != "carry_all" and np.exp(-(d**2) / (2 * h * h)).max() < cfg.abstain_w:
        return (*zero, rec | dict(abstained=True, reason="no similar session"))
    k = cfg.discount
    prec = np.sum([wi * k * e.prec for wi, e in zip(w, store, strict=True)], axis=0)
    num = np.sum([wi * k * e.num for wi, e in zip(w, store, strict=True)], axis=0)
    stats = np.sum(
        [wi * k * (e.stats if e.stats is not None else np.zeros((n, 3))) for wi, e in zip(w, store, strict=True)],
        axis=0,
    )
    if mode == "random":
        perm = rng.permutation(n)
        prec, num, stats = prec[perm], num[perm], stats[perm]
    return prec, num, stats, rec | dict(abstained=False)


def apply_memory_a2(
    st: BState, m0: np.ndarray, v0: np.ndarray, prec: np.ndarray, num: np.ndarray, stats: np.ndarray
) -> None:
    apply_memory(st, m0, v0, prec, num, np.zeros(len(m0), bool))
    st.prior_stats = stats.copy()


# ----------------------------------------------------------------------------------------- class N


@dataclass
class NConfig:
    k: int = 10
    half_life: int = 50  # EW innovation statistics, 1 s
    rls_half_life: int = 250  # affine RLS, 5 s
    huber: float = 3.0
    a_min: float = 0.2
    q_max: float = 4.0
    release_bins: int = 100
    verify_after: int = 50
    max_faulty_frac: float = 0.25
    group_bins: int = 25
    retrieve_after: int = 25
    jaccard: float = 0.5
    prior_cov_inflate: float = 4.0
    e_clip: float = 6.0


@dataclass
class Observer:
    lam: np.ndarray  # C x k
    psi: np.ndarray  # C
    mu: np.ndarray  # C
    tau: float  # flag threshold on EW mean squared innovation
    h: float = 1.0  # retrieval radius on signatures
    scale: np.ndarray | None = None  # per-channel empirical innovation SD on clean source (model SD units)
    tau_mean: float = np.inf  # flag threshold on |EW mean innovation| / its clean source SD
    m1_sd: np.ndarray | None = None  # per-channel clean source SD of the EW mean innovation


def loo_predict(z: np.ndarray, obs: Observer, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form leave-one-out prediction of each channel from the others (weights w scale 1/psi)."""
    lam, psi = obs.lam, obs.psi
    a = w / psi
    prec = np.eye(lam.shape[1]) + lam.T @ (a[:, None] * lam)
    sig = np.linalg.inv(prec)
    r = z - obs.mu
    f = sig @ (lam.T @ (a * r))
    q = np.einsum("ik,kl,il->i", lam, sig, lam)
    den = 1 - a * q
    pred = (lam @ f - a * q * r) / den
    var = psi + q / den
    return obs.mu + pred, var


def robust_loo(z: np.ndarray, obs: Observer, active: np.ndarray, huber: float) -> tuple[np.ndarray, np.ndarray]:
    w = (~active).astype(float)
    pred, var = loo_predict(z, obs, w)
    e = np.abs(z - pred) / np.sqrt(var)
    w2 = w * np.minimum(1.0, huber / np.maximum(e, 1e-12))
    return loo_predict(z, obs, w2)


@dataclass
class Episode:
    channels: np.ndarray
    signature: np.ndarray  # per channel (a, b, log q)
    theta: np.ndarray  # per channel (a, b)
    cov: np.ndarray  # per channel 2x2
    verified: bool
    labels: list[str]


def type_label(a: float, b: float, q: float) -> str:
    if q > 4.0:
        return "noise"
    if abs(a) < 0.2:
        return "dropout"
    if (a < 0.8 or a > 1.25) and abs(b) < 0.5:
        return "gain"
    if abs(b) >= 0.5 and 0.8 <= a <= 1.25:
        return "offset"
    return "unresolved"


def run_stream(
    sm: np.ndarray,
    dec_w: np.ndarray,
    dec_b: np.ndarray,
    base_mean: np.ndarray,
    base_std: np.ndarray,
    obs: Observer | None,
    cfg: NConfig,
    n_lags: int = 4,
    stride: int = 8,
    memory: list[Episode] | None = None,
    mode: str = "none",
    rng: np.random.Generator | None = None,
    sham: tuple[int, float] | None = None,
    timing: bool = False,
) -> dict[str, Any]:
    """Per-bin V1 U decoding on (optionally) observer-corrected smoothed rates.

    obs=None reproduces V1 U exactly. mode: none | selective | random (memory use). sham=(start, channel, a):
    from bin start, force a wrong affine a on one flagged channel to test that verification rejects it.
    """
    n, c = sm.shape
    mean, std = base_mean.copy(), base_std.copy()
    hist = np.zeros_like(sm)  # corrected smoothed history used by U and lags
    out = np.empty((n, len(dec_b)))
    flags = np.zeros((n, c), bool) if obs is not None else None
    alpha = 1 - 0.5 ** (1 / cfg.half_life)
    lam_f = 0.5 ** (1 / cfg.rls_half_life)
    m2 = np.ones(c)
    m1 = np.zeros(c)
    cq = np.ones(c)
    active = np.zeros(c, bool)
    quiet = np.zeros(c, int)
    since = np.zeros(c, int)
    theta = np.tile([1.0, 0.0], (c, 1))
    cov = np.tile(np.eye(2) * 10.0, (c, 1, 1))
    events: list[dict[str, Any]] = []
    open_eps: list[dict[str, Any]] = []  # amendment 1: each episode closes when its own channels are released
    store = memory if memory is not None else []
    rng = rng or np.random.default_rng(0)
    tim = np.zeros(n) if timing else None
    for t in range(n):
        t_start = time.perf_counter() if timing else 0.0
        s = sm[t]
        if obs is not None:
            z = (s - mean) / std
            pred, var = robust_loo(z, obs, active, cfg.huber)
            sd = np.sqrt(var) * (obs.scale if obs.scale is not None else 1.0)
            e = np.clip((z - pred) / sd, -cfg.e_clip, cfg.e_clip)
            m2 = (1 - alpha) * m2 + alpha * e * e
            m1 = (1 - alpha) * m1 + alpha * e
            tm = np.abs(m1) / (obs.m1_sd if obs.m1_sd is not None else np.inf)
            evidence = (m2 > obs.tau) | (tm > obs.tau_mean)
            # Per-channel affine RLS z ~ a * pred + b, all channels, vectorised.
            phi = np.stack([pred, np.ones(c)], 1)
            pp = np.einsum("cij,cj->ci", cov, phi)
            gain = pp / (lam_f + np.einsum("ci,ci->c", phi, pp))[:, None]
            err = z - np.einsum("ci,ci->c", phi, theta)
            theta += gain * err[:, None]
            cov = (cov - np.einsum("ci,cj->cij", gain, pp)) / lam_f
            res = (z - theta[:, 0] * pred - theta[:, 1]) / sd
            cq = (1 - alpha) * cq + alpha * np.minimum(res * res, cfg.e_clip**2)
            newly = (~active) & evidence
            if newly.any() and (active.sum() + newly.sum()) <= cfg.max_faulty_frac * c:
                active |= newly
                since[newly] = 0
                ch_new = set(np.flatnonzero(newly).tolist())
                recent = [e for e in open_eps if t - e["start"] <= cfg.group_bins]
                if recent:
                    recent[-1]["channels"] |= ch_new
                else:
                    open_eps.append(dict(start=t, channels=ch_new, retrieved=None, verified=None, labels=None))
            for ep in open_eps:
                if ep["retrieved"] is None and t - ep["start"] == cfg.retrieve_after:
                    ep["retrieved"] = retrieve_episode(ep, theta, cq, store, obs.h, cfg, mode, rng, cov)
            since[active] += 1
            quiet = np.where(active & (m2 < obs.tau / 2) & (tm < obs.tau_mean / 2), quiet + 1, 0)
            released = active & (quiet >= cfg.release_bins)
            a_, b_ = theta[:, 0], theta[:, 1]
            if sham is not None and t >= sham[0]:
                a_ = np.where(active, a_ * sham[1], a_)
            affine = active & (a_ >= cfg.a_min) & (cq <= cfg.q_max)
            zc = z.copy()
            zc[affine] = (z[affine] - b_[affine]) / a_[affine]
            imp = active & ~affine
            zc[imp] = pred[imp]
            for ep in open_eps:
                if ep["verified"] is None and t - ep["start"] == cfg.verify_after:
                    ch = np.array(sorted(ep["channels"]))
                    corr_res = (zc[ch] - pred[ch]) / sd[ch]
                    ok_aff = affine[ch] & (np.abs(corr_res) < 3.0) & (cq[ch] <= obs.tau)
                    ok_imp = imp[ch] & evidence[ch]  # imputation is consistent while the fault evidence persists
                    ep["verified"] = bool(np.mean(ok_aff | ok_imp) >= 0.5)
                    ep["labels"] = [type_label(float(a_[i]), float(b_[i]), float(cq[i])) for i in ch]
                    ep["signature"] = np.c_[a_[ch], b_[ch], np.log(np.maximum(cq[ch], 1e-6))]
                    ep["affine_frac"] = float(np.mean(affine[ch]))
                    ep["theta"] = np.c_[a_[ch], b_[ch]]
                    ep["cov"] = cov[ch].copy()
            if released.any():
                active &= ~released
                theta[released] = [1.0, 0.0]
                cov[released] = np.eye(2) * 10.0
            still = []
            for ep in open_eps:
                ch = np.array(sorted(ep["channels"]))
                if not active[ch].any() and t - ep["start"] > cfg.verify_after:
                    ep["end"] = t
                    events.append(ep)
                    if ep.get("signature") is not None:
                        store.append(
                            Episode(ch, ep["signature"], ep["theta"], ep["cov"], bool(ep["verified"]), ep["labels"])
                        )
                else:
                    still.append(ep)
            open_eps = still
            s_corr = mean + std * zc
            flags[t] = active  # type: ignore[index]
        else:
            s_corr = s
        hist[t] = s_corr
        x = np.concatenate(
            [(hist[t - j * stride] - mean) / std if t - j * stride >= 0 else np.zeros(c) for j in range(n_lags)]
        )
        out[t] = x @ dec_w + dec_b
        if (t + 1) % 50 == 0 and t + 1 >= 500:
            h = hist[max(0, t + 1 - 1500) : t + 1]
            mean = 0.5 * mean + 0.5 * h.mean(0)
            std = np.maximum(0.5 * std + 0.5 * np.maximum(h.std(0), 1e-3), 1e-3)
        if tim is not None:
            tim[t] = time.perf_counter() - t_start
    for ep in open_eps:
        ep["end"] = n
        events.append(ep)
    return dict(pred=out, flags=flags, events=events, memory=store, bin_seconds=tim)


def retrieve_episode(
    current: dict[str, Any],
    theta: np.ndarray,
    cq: np.ndarray,
    store: list[Episode],
    h: float,
    cfg: NConfig,
    mode: str,
    rng: np.random.Generator,
    cov: np.ndarray,
) -> dict[str, Any]:
    """Nearest verified episode on overlapping channels; loads its affine parameters as the RLS prior."""
    if mode == "none" or not store:
        return dict(used=False, reason="no memory" if mode != "none" else "disabled")
    ch = np.array(sorted(current["channels"]))
    if mode == "random":
        ep = store[int(rng.integers(len(store)))]
        k = min(len(ch), len(ep.channels))
        theta[ch[:k]] = ep.theta[:k]
        cov[ch[:k]] = ep.cov[:k] * cfg.prior_cov_inflate
        return dict(used=True, mode="random")
    sig = np.c_[theta[ch], np.log(np.maximum(cq[ch], 1e-6))]
    best, best_d = None, np.inf
    for ep in store:
        if not ep.verified:
            continue
        inter = np.intersect1d(ch, ep.channels)
        jac = len(inter) / len(np.union1d(ch, ep.channels))
        if jac < cfg.jaccard:
            continue
        d = float(
            np.median(np.linalg.norm(sig[np.isin(ch, inter)] - ep.signature[np.isin(ep.channels, inter)], axis=1))
        )
        if d < best_d:
            best, best_d = ep, d
    if best is None or best_d > h:
        return dict(used=False, reason="abstain", distance=None if best is None else best_d)
    inter = np.intersect1d(ch, best.channels)
    sel = np.isin(best.channels, inter)
    theta[inter] = best.theta[sel]
    cov[inter] = best.cov[sel] * cfg.prior_cov_inflate
    return dict(used=True, mode="selective", distance=best_d, channels=len(inter))
