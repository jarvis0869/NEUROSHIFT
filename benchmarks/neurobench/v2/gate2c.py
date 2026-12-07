"""Gate 2C development experiments (docs/V2_GATE2C_PROTOCOL.md). H1 S0-S5 only; all results are development evidence.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.neurobench.v2.gate2c source
(commit the source freeze; set configs/v2/gate2c.json:source_freeze)
OMP_NUM_THREADS=1 ... python -m benchmarks.neurobench.v2.gate2c dev
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import pickle
import resource
import sys
import time
import traceback
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import FactorAnalysis

from benchmarks.neurobench.v2.gate1 import load_allowed
from benchmarks.neurobench.v2.gate2b_data import SourceFits
from neuroshift.data.types import Session
from neuroshift.preprocessing.causal import smooth
from neuroshift.telemetry.record import environment, git_state
from neuroshift.v2 import bcm
from neuroshift.v2.predictability import FC, neural_trace

REPO = Path(__file__).resolve().parents[3]
CFG = REPO / "configs/v2/gate2c.json"
MANIFEST = REPO / "configs/v2/gate2c_data_manifest.json"
RESULTS = REPO / "results/v2/gate2c"
STAGES = {"source": ("S0", "S1"), "dev": ("S2", "S3", "S4", "S5"), "devN2": ("S2", "S3", "S4", "S5")}
SCORE_FROM = 3000


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cpu() -> float:
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def read(ids: list[str], stage: str, log: list[dict[str, Any]]) -> list[Session]:
    if not set(ids) <= set(STAGES[stage]):
        raise PermissionError(f"Gate 2C firewall: {ids} not permitted in stage {stage}")
    return load_allowed(ids, json.loads(MANIFEST.read_text()), log)


def edges_of(sid: str) -> np.ndarray:
    meta = json.loads(MANIFEST.read_text())
    parts = sorted((r for r in meta["files"] if r["session"] == sid), key=lambda r: r["part"])
    return np.r_[0, np.cumsum([r["n_bins"] for r in parts])].astype(int)


def cells_of(pm: np.ndarray, edges: np.ndarray) -> np.ndarray:
    tr = np.convolve(np.nan_to_num(pm), np.ones(50) / 50)[: len(pm)]
    return np.digitize(tr, edges).astype(int)


def loss_rows(y: np.ndarray, p: np.ndarray, minv: np.ndarray) -> np.ndarray:
    return np.mean((y - p) ** 2 * minv, axis=1)


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


# --------------------------------------------------------------------------------- source stage
def stage_source(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    log: list[dict[str, Any]] = []
    ss = read(["S0", "S1"], "source", log)
    (out / "fits").mkdir()

    class _B:
        def check(self) -> None:
            if cpu() > cfg["budget"]["dev_cpu_seconds"]:
                raise RuntimeError("Gate 2C CPU allocation reached")

    fits = SourceFits(ss, out / "fits", _B())
    full = [np.ones(s.stream.n_bins, bool) for s in ss]
    final = fits.pipeline(full, "final")
    minv = 1 / np.concatenate([s.labels.kinematics[s.labels.eval_mask] for s in ss]).var(0)
    traces = [neural_trace(s.stream.spikes, final) for s in ss]
    pm_all = np.concatenate([np.convolve(np.nan_to_num(t["pm"]), np.ones(50) / 50)[: len(t["pm"])] for t in traces])
    cell_edges = np.quantile(pm_all, [0.2, 0.4, 0.6, 0.8])
    # Honest per-cell gain prior: decoder on one source session, gains estimated on the other.
    g_folds, s2_folds = [], []
    for k in (0, 1):
        masks = [np.full(s.stream.n_bins, i == k) for i, s in enumerate(ss)]
        dk = dict(fits.decoder(masks))
        dk.update(
            pcs=final["pcs"],
            movement_w=final["movement_w"],
            movement_b=final["movement_b"],
            gain_edges=final["gain_edges"],
            gains=final["gains"],
        )
        other = ss[1 - k]
        u = neural_trace(other.stream.spikes, dk)["u"]
        cell = cells_of(traces[1 - k]["pm"], cell_edges)
        m = other.labels.eval_mask
        y = other.labels.kinematics
        g = np.array(
            [np.sum((u * minv * y)[m & (cell == c)]) / np.sum((u * minv * u)[m & (cell == c)]) for c in range(5)]
        )
        s2 = np.array([np.mean(((y - g[c] * u) ** 2 * minv)[m & (cell == c)]) for c in range(5)])
        g_folds.append(g)
        s2_folds.append(s2)
    m0 = np.mean(g_folds, 0)
    v0 = np.maximum(0.5 * (g_folds[0] - g_folds[1]) ** 2, cfg["B"]["min_prior_sd"] ** 2)
    sigma2 = np.mean(s2_folds, 0)
    # Forgetting chosen on source prequential shadow loss (fixed-schedule anchors, flat prior).
    forget_scores = {}
    for omega in cfg["B"]["forget_grid"]:
        tot = 0.0
        for k in (0, 1):
            s = ss[1 - k]
            u = traces[1 - k]["u"]
            cell = cells_of(traces[1 - k]["pm"], cell_edges)
            bc = bcm.BConfig(forget=omega)
            r = bcm.session_B(
                u,
                cell,
                edges_of(s.session_id),
                s.labels.kinematics,
                s.labels.eval_mask,
                minv,
                np.ones(5),
                np.full(5, 0.3**2),
                sigma2,
                bc,
                "periodic",
                np.random.default_rng(0),
            )
            tot += -sum(a["d_shadow"] for a in r["anchors"])
        forget_scores[str(omega)] = tot
    forget = float(min(cfg["B"]["forget_grid"], key=lambda o: forget_scores[str(o)]))
    # Session-key radius: 30 s key segments at several offsets; median cross-session distance.
    keys = {}
    for s in ss:
        sm = smooth(s.stream.spikes, FC)
        keys[s.session_id] = [
            bcm.session_key(sm[o:], final["mean"], final["std"], final["pcs"], 1500)
            for o in range(0, s.stream.n_bins - 3000, 5000)
        ]
    cross = [np.linalg.norm(a - b) for a in keys["S0"] for b in keys["S1"]]
    within = [np.linalg.norm(a - b) for kk in keys.values() for a, b in itertools.combinations(kk, 2)]
    h_b = float(np.median(cross))
    # Class N observer: FA on U-normalised current-lag smoothed rates of S0/S1 (final decoder's U trace).
    zs = np.concatenate([t["x"][:, : len(final["mean"])][np.isfinite(t["x"][:, 0])] for t in traces])
    fa = FactorAnalysis(n_components=cfg["N"]["k"], random_state=0).fit(zs[::2])
    obs = bcm.Observer(
        fa.components_.T.copy(), np.maximum(fa.noise_variance_, cfg["N"]["psi_floor"]), fa.mean_.copy(), tau=np.inf
    )
    tau, tau_curve = calibrate_tau(zs, obs, cfg)
    obs.tau = tau
    # Retrieval radius from injected different-type faults on source S1 (same channels).
    h_n, sigs = calibrate_hn(ss[1], final, obs, cfg)
    obs.h = h_n
    frozen = dict(
        final=final, minv=minv, cell_edges=cell_edges, m0=m0, v0=v0, sigma2=sigma2, forget=forget, h_b=h_b, observer=obs
    )
    with open(out / "frozen.pkl", "wb") as fh:
        pickle.dump(frozen, fh, protocol=5)
    summary = dict(
        read_log=log,
        cell_edges=cell_edges,
        prior_gain_mean=m0,
        prior_gain_sd=np.sqrt(v0),
        prior_folds=g_folds,
        sigma2=sigma2,
        forget_scores=forget_scores,
        forget=forget,
        key_radius_h=h_b,
        key_cross_session=cross,
        key_within_session=within,
        fa_noise_median=float(np.median(obs.psi)),
        tau=tau,
        tau_curve=tau_curve,
        tau_mean=obs.tau_mean,
        h_n=h_n,
        h_n_signature_distances=sigs,
    )
    dump(out / "source_summary.json", summary)
    hashes = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    dump(out / "freeze.json", dict(artifacts=hashes, config_sha256=sha(CFG), manifest_sha256=sha(MANIFEST)))
    return summary


def innovations(zs: np.ndarray, obs: bcm.Observer) -> np.ndarray:
    """Clean-data standardised LOO innovations, all channels used (vectorised)."""
    lam, psi = obs.lam, obs.psi
    a = 1 / psi
    sig = np.linalg.inv(np.eye(lam.shape[1]) + lam.T @ (a[:, None] * lam))
    r = zs - obs.mu
    f = r @ (a[:, None] * lam) @ sig
    q = np.einsum("ik,kl,il->i", lam, sig, lam)
    den = 1 - a * q
    pred = (f @ lam.T - a * q * r) / den
    return (r - pred) / np.sqrt(psi + q / den)


def ew_paths(e: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    m1, m2 = np.zeros(e.shape[1]), np.ones(e.shape[1])
    o1, o2 = np.empty_like(e), np.empty_like(e)
    for t in range(len(e)):
        m1 = (1 - alpha) * m1 + alpha * e[t]
        m2 = (1 - alpha) * m2 + alpha * e[t] ** 2
        o1[t], o2[t] = m1, m2
    return o1, o2


def threshold(mx: np.ndarray, minutes: float, budget: float, grid: np.ndarray) -> tuple[float, list[list[float]]]:
    curve = []
    for tau in grid:
        up = int(np.sum((mx[1:] > tau) & (mx[:-1] <= tau)))
        frac = float(np.mean(mx > tau))
        curve.append([float(tau), up / minutes * 10, frac])
        if up / minutes * 10 <= budget and frac <= 0.001:  # rare upward crossings AND rarely above threshold
            return float(tau), curve
    return float(grid[-1]), curve


def calibrate_tau(zs: np.ndarray, obs: bcm.Observer, cfg: dict[str, Any]) -> tuple[float, list[list[float]]]:
    """Variance and mean tests, each with half of the clean false-flag budget (max over channels, rising crossings)."""
    e = innovations(zs, obs)
    obs.scale = np.sqrt(np.maximum(np.median(e**2, axis=0) / 0.455, 1e-6))  # robust SD (chi2_1 median 0.455)
    e = np.clip(e / obs.scale, -cfg["N"]["e_clip"], cfg["N"]["e_clip"])
    alpha = 1 - 0.5 ** (1 / cfg["N"]["half_life"])
    m1, m2 = ew_paths(e, alpha)
    obs.m1_sd = np.maximum(m1.std(0), 1e-6)
    minutes = len(zs) * 0.02 / 60
    half = cfg["N"]["false_flags_per_10min"] / 2
    grid = np.unique(np.r_[np.arange(1.0, 30.0, 0.25), np.arange(30.0, 200.01, 1.0)])
    tau2, c2 = threshold(m2.max(1), minutes, half, grid)
    obs.tau_mean, c1 = threshold((np.abs(m1) / obs.m1_sd).max(1), minutes, half, grid)
    return tau2, [[*a, *b] for a, b in zip(c2, c1, strict=False)]


def inject(spikes: np.ndarray, kind: str, chans: np.ndarray, a: int, b: int, rng: np.random.Generator) -> np.ndarray:
    x = spikes.astype(float).copy()
    seg = slice(a, b)
    if kind == "dropout":
        x[seg][:, chans] = 0
    elif kind == "gain":
        x[seg][:, chans] = rng.binomial(spikes[seg][:, chans].astype(int), 0.5)
    elif kind == "offset":
        x[seg][:, chans] += rng.poisson(0.4, (b - a, len(chans)))
    elif kind == "noise":
        x[seg][:, chans] += rng.poisson(2.0, (b - a, len(chans)))
    elif kind == "crosstalk":
        x[seg][:, chans] += rng.poisson(0.5, (b - a, 1))
    return x


FRACTION = {"dropout": 0.10, "gain": 0.15, "offset": 0.15, "noise": 0.10, "crosstalk": 0.20}
DURATION = {"dropout": 1000, "gain": 1000, "offset": 1000, "noise": 250, "crosstalk": 1000}


def calibrate_hn(
    s: Session, final: dict[str, Any], obs: bcm.Observer, cfg: dict[str, Any]
) -> tuple[float, list[float]]:
    rng = np.random.default_rng(11)
    chans = rng.choice(s.stream.n_channels, int(0.15 * s.stream.n_channels), replace=False)
    sigs = {}
    for kind in ("dropout", "gain", "offset", "noise"):
        x = inject(s.stream.spikes, kind, chans, 4000, 4000 + DURATION[kind], rng)
        r = bcm.run_stream(
            smooth(x, FC)[:7000], final["w"], final["bias"], final["mean"], final["std"], obs, bcm.NConfig()
        )
        ev = [e for e in r["events"] if e.get("signature") is not None and e["start"] >= 4000]
        if ev:
            sigs[kind] = (np.array(sorted(ev[0]["channels"])), ev[0]["signature"])
    d = []
    for (_k1, (c1, s1)), (_k2, (c2, s2)) in itertools.combinations(sigs.items(), 2):
        inter = np.intersect1d(c1, c2)
        if len(inter):
            d.append(float(np.median(np.linalg.norm(s1[np.isin(c1, inter)] - s2[np.isin(c2, inter)], axis=1))))
    return (float(np.quantile(d, 0.05)) if d else 0.5), d


# --------------------------------------------------------------------------------- dev stage
def verify_freeze(cfg: dict[str, Any]) -> Path:
    fz = cfg.get("source_freeze") or {}
    if not fz:
        raise PermissionError("no committed Gate 2C source freeze")
    path = REPO / fz["path"]
    if sha(path / "freeze.json") != fz["freeze_sha256"]:
        raise ValueError("freeze record hash mismatch")
    for name, h in json.loads((path / "freeze.json").read_text())["artifacts"].items():
        if sha(path / name) != h:
            raise ValueError(f"frozen artifact mismatch: {name}")
    return path


def stage_dev(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    if [p for p in RESULTS.glob("*_dev") if p != out]:
        raise PermissionError("Gate 2C development run already attempted; stop for review")
    with open(verify_freeze(cfg) / "frozen.pkl", "rb") as fh:
        fz = pickle.load(fh)
    log: list[dict[str, Any]] = []
    ss = read(list(STAGES["dev"]), "dev", log)
    sessions = {}
    for s in ss:
        t = neural_trace(s.stream.spikes, fz["final"])
        sessions[s.session_id] = dict(
            s=s,
            u=t["u"],
            cell=cells_of(t["pm"], fz["cell_edges"]),
            sm=smooth(s.stream.spikes, FC),
            edges=edges_of(s.session_id),
        )
    res_b = experiment_B(sessions, fz, cfg)
    dump(out / "B_rows.json", res_b)
    res_n = experiment_N(sessions, fz, cfg)
    dump(out / "N_rows.json", res_n)
    dump(out / "read_log.json", log)
    return dict(B=res_b["summary"], N=res_n["summary"])


def session_metrics(
    v: dict[str, Any], pred: np.ndarray, u: np.ndarray, fz: dict[str, Any], flagged: np.ndarray | None = None
) -> dict[str, Any]:
    s = v["s"]
    y, m = s.labels.kinematics, s.labels.eval_mask
    sc = m & (np.arange(len(y)) >= SCORE_FROM)
    harm, rep, nwin = 0, 0, 0
    for a in range(SCORE_FROM, len(y) - 49, 50):
        w = slice(a, a + 50)
        if m[w].sum() < 25:
            continue
        nwin += 1
        util = np.mean(loss_rows(y[w][m[w]], u[w][m[w]], fz["minv"]) - loss_rows(y[w][m[w]], pred[w][m[w]], fz["minv"]))
        if util < -0.02:
            harm += 1
            if flagged is not None and flagged[a]:
                rep += 1
    return dict(
        r2=r2(y[sc], pred[sc]),
        r2_U=r2(y[sc], u[sc]),
        delta_r2=r2(y[sc], pred[sc]) - r2(y[sc], u[sc]),
        harmful_share=harm / max(nwin, 1),
        harmful_windows=harm,
        repeated_harm=rep,
        windows=nwin,
    )


def oracle_gain(v: dict[str, Any], u: np.ndarray, fz: dict[str, Any], cell: np.ndarray) -> np.ndarray:
    y, m = v["s"].labels.kinematics, v["s"].labels.eval_mask
    return np.array(
        [
            np.sum((u * fz["minv"] * y)[m & (cell == c)]) / max(np.sum((u * fz["minv"] * u)[m & (cell == c)]), 1e-12)
            for c in range(5)
        ]
    )


ARMS = {  # name: (rule, memory mode, verify gating, flat prior / ratio)
    "Fixed": ("none", "none", True, False),
    "NoMem_periodic": ("periodic", "none", True, False),
    "CarryAll_periodic": ("periodic", "carry_all", True, False),
    "Selective_periodic": ("periodic", "selective", True, False),
    "Selective_uncertainty": ("uncertainty", "selective", True, False),
    "Selective_random_matched": ("random", "selective", True, False),
    "NoMem_uncertainty": ("uncertainty", "none", True, False),
    "RandomMem_periodic": ("periodic", "random", True, False),
    "NoUncertainty_periodic": ("periodic", "selective", False, False),
    "EWratio_periodic": ("periodic", "none", False, True),
}


def run_sequence(
    order: list[str],
    sessions: dict[str, Any],
    fz: dict[str, Any],
    cfg: dict[str, Any],
    distort: dict[str, float],
    shift: dict[str, bool],
    seed: int,
) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    stores: dict[str, list[bcm.Evidence]] = {a: [] for a in ARMS}
    matched: dict[str, int] = {}
    for arm in ["Selective_uncertainty"] + [a for a in ARMS if a != "Selective_uncertainty"]:
        rule, mode, gating, ratio = ARMS[arm]
        for j, sid in enumerate(order):
            v = sessions[sid]
            s = v["s"]
            sh = bool(shift.get(sid))
            u = (v["u_shift"] if sh else v["u"]) * distort.get(sid, 1.0)
            sm = v["sm_shift"] if sh else v["sm"]
            cell = v["cell_shift"] if sh else v["cell"]
            bc = bcm.BConfig(forget=fz["forget"], min_verify=cfg["B"]["min_verify"] if gating else 10**9)
            m0, v0 = (np.ones(5), np.full(5, 1e6)) if ratio else (fz["m0"], fz["v0"])
            rng = np.random.default_rng(seed * 1000 + j)
            key = bcm.session_key(sm, fz["final"]["mean"], fz["final"]["std"], fz["final"]["pcs"], 1500)
            mem_rec: dict[str, Any] = {}

            def retrieve(
                st: bcm.BState, t: int, key=key, mode=mode, arm=arm, rng=rng, m0=m0, v0=v0, mem_rec=mem_rec
            ) -> None:
                if mode == "none":
                    return
                prec, num, susp, rec = bcm.pooled_memory(stores[arm], key, fz["h_b"], bcm.BConfig(), mode, rng)
                mem_rec.update(rec)
                bcm.apply_memory(st, m0, v0, prec, num, susp)

            slots = None
            if rule == "random":
                n_q = matched.get(f"{sid}_{j}", 0)
                cand = np.arange(bc.query_every - 1, len(u), bc.query_every)
                slots = np.sort(rng.choice(cand, min(n_q, len(cand)), replace=False))
            r = bcm.session_B(
                u,
                cell,
                v["edges"],
                s.labels.kinematics,
                s.labels.eval_mask,
                fz["minv"],
                m0,
                v0,
                fz["sigma2"],
                bc,
                rule,
                rng,
                retrieve=retrieve if mode != "none" else None,
                random_slots=slots,
                learn=rule != "none",
            )
            if arm == "Selective_uncertainty":
                matched[f"{sid}_{j}"] = len(r["queries"])
            st = r["state"]
            ev = bcm.Evidence(st.ev.prec.copy(), st.ev.num.copy(), st.ev.harmful.copy(), key)
            stores[arm].append(ev)
            # Repeated mistakes: harmful windows in cells already marked harmful/suspended before that window.
            flagged_bins = np.zeros(len(u), bool)
            susp0 = np.array(mem_rec.get("suspended", [False] * 5), bool)
            flagged_bins |= susp0[cell] & (np.arange(len(u)) >= bc.retrieve_at)
            harmful_times = {}
            for a in r["anchors"]:
                stc = a["cell"]
                if stc not in harmful_times and a["d_shadow"] < 0 and st.ev.harmful[stc]:
                    harmful_times[stc] = a["t"]
            for c, t0 in harmful_times.items():
                flagged_bins |= (cell == c) & (np.arange(len(u)) >= t0)
            met = session_metrics(v, r["pred"], u, fz, flagged_bins)
            g_star = oracle_gain(v, u, fz, cell)
            occ = np.bincount(cell[s.labels.eval_mask], minlength=5) / s.labels.eval_mask.sum()
            final_err = float(occ @ np.abs(np.clip(st.m, 0, 2) - g_star))
            n_to = next(
                (n for n, mm in r["trajectory"] if float(occ @ np.abs(np.clip(mm, 0, 2) - g_star)) <= 0.05), None
            )
            cov = [a["covered"] for a in r["anchors"]]
            harmful_cells = np.flatnonzero(st.status == -1).tolist()
            prec_harm = [
                bool(
                    abs(g_star[c] - 1) < abs(np.clip(st.m[c], 0, 2) - 1)
                    or np.sign(g_star[c] - 1) != np.sign(st.m[c] - 1)
                )
                for c in harmful_cells
            ]
            rows[arm].append(
                dict(
                    session=sid,
                    position=j,
                    distort=distort.get(sid, 1.0),
                    shift=bool(shift.get(sid)),
                    queries=len(r["queries"]),
                    skipped=r["skipped"],
                    final_param_error=final_err,
                    queries_to_param_error_0_05=n_to,
                    anchor_interval_coverage=float(np.mean(cov)) if cov else None,
                    harmful_cells=harmful_cells,
                    harmful_cell_oracle_consistent=prec_harm,
                    memory=mem_rec,
                    oracle_gain=g_star,
                    final_gain=np.clip(st.m, 0, 2),
                    verified_cells=np.flatnonzero(st.status == 1).tolist(),
                    **met,
                )
            )
    return rows


def experiment_B(sessions: dict[str, Any], fz: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(5)
    for v in sessions.values():  # neural context shift used only in the context-change scenario
        x = v["s"].stream.spikes.astype(float).copy()
        ch = rng.choice(x.shape[1], int(0.3 * x.shape[1]), replace=False)
        x[:, ch] += rng.poisson(0.6, (len(x), len(ch)))
        v["sm_shift"] = smooth(x, FC)
        t = neural_trace(x, fz["final"])
        v["u_shift"], v["cell_shift"] = t["u"], cells_of(t["pm"], fz["cell_edges"])
    chron = ["S2", "S3", "S4", "S5"]
    scenarios = {
        "natural_chronological": (chron, {}, {}),
        "contradiction_S4_output_x0.5": (chron, {"S4": 0.5}, {}),
        "context_change_S5_neural_shift": (chron, {}, {"S5": True}),
    }
    out: dict[str, Any] = {"scenarios": {}}
    for name, (order, dist, shift) in scenarios.items():
        out["scenarios"][name] = run_sequence(order, sessions, fz, cfg, dist, shift, seed=0)
    perms = {
        "-".join(p): run_sequence(list(p), sessions, fz, cfg, {}, {}, seed=1 + i)
        for i, p in enumerate(itertools.permutations(chron))
    }
    out["permutations"] = perms
    out["summary"] = summarise_B(out)
    return out


def summarise_B(out: dict[str, Any]) -> dict[str, Any]:
    nat = out["scenarios"]["natural_chronological"]
    s: dict[str, Any] = {
        "natural_chronological": {
            a: dict(
                delta_r2=[r["delta_r2"] for r in rows],
                harmful_share=[r["harmful_share"] for r in rows],
                queries=[r["queries"] for r in rows],
                final_param_error=[r["final_param_error"] for r in rows],
                q_to_acc=[r["queries_to_param_error_0_05"] for r in rows],
            )
            for a, rows in nat.items()
        }
    }
    # Learning across positions over all 24 orders: later sessions vs first session, per arm.
    perm = out["permutations"]
    agg: dict[str, Any] = {}
    for a in ARMS:
        by_pos = {p: [] for p in range(4)}
        for rows in perm.values():
            for r in rows[a]:
                by_pos[r["position"]].append(r)
        agg[a] = {
            p: dict(
                delta_r2=float(np.mean([r["delta_r2"] for r in v])),
                queries=float(np.mean([r["queries"] for r in v])),
                param_error=float(np.mean([r["final_param_error"] for r in v])),
                harmful_share=float(np.mean([r["harmful_share"] for r in v])),
            )
            for p, v in by_pos.items()
        }
    s["permutations_by_position"] = agg
    return s


def experiment_N(sessions: dict[str, Any], fz: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    final, obs = fz["final"], fz["observer"]
    nc = bcm.NConfig(k=cfg["N"]["k"], half_life=cfg["N"]["half_life"])
    known = ["dropout", "gain", "offset", "noise"]
    rows, summary = [], {}
    for si, (sid, v) in enumerate(sessions.items()):
        s = v["s"]
        y, m = s.labels.kinematics, s.labels.eval_mask
        clean = bcm.run_stream(v["sm"], final["w"], final["bias"], final["mean"], final["std"], None, nc)["pred"]
        np.testing.assert_allclose(clean, v["u"], atol=1e-8)  # exact V1 U equivalence on real data
        nat = bcm.run_stream(v["sm"], final["w"], final["bias"], final["mean"], final["std"], obs, nc)
        minutes = len(y) * 0.02 / 60
        ev_nat = [e for e in nat["events"] if len(e["channels"]) >= 3]
        rows.append(
            dict(
                session=sid,
                stream="clean_natural",
                events=len(nat["events"]),
                events_ge3=len(ev_nat),
                events_ge3_per_10min=len(ev_nat) / minutes * 10,
                single_channel_flag_fraction=float(nat["flags"].mean()),
                delta_r2_clean=session_metrics(v, nat["pred"], v["u"], fz)["delta_r2"],
            )
        )
        rng = np.random.default_rng(100 + si)
        for kind in known + ["crosstalk"]:
            chans = rng.choice(s.stream.n_channels, int(FRACTION[kind] * s.stream.n_channels), replace=False)
            other = known[(known.index(kind) + 1) % 4] if kind in known else "dropout"
            other_ch = rng.choice(s.stream.n_channels, int(FRACTION[other] * s.stream.n_channels), replace=False)
            onsets = [4000, 7000, 10000]
            x = s.stream.spikes.astype(float)
            for o in onsets:
                x = inject(x, kind, chans, o, o + DURATION[kind], rng)
            ctrl = 13000
            x = inject(x, other, other_ch, ctrl, ctrl + DURATION[other], rng)
            sm = smooth(x, FC)
            arms = {"U": None, "NoMem": "none", "Selective": "selective", "RandomMem": "random"}
            res = {}
            for arm, mode in arms.items():
                r = bcm.run_stream(
                    sm,
                    final["w"],
                    final["bias"],
                    final["mean"],
                    final["std"],
                    None if mode is None else obs,
                    nc,
                    mode=mode or "none",
                    rng=np.random.default_rng(7),
                )
                res[arm] = r
            sham = (
                bcm.run_stream(sm, final["w"], final["bias"], final["mean"], final["std"], obs, nc, sham=(0, 3.0))
                if kind in ("gain", "offset")
                else None
            )
            for k_o, o in enumerate(onsets + [ctrl]):
                dur = DURATION[kind] if k_o < 3 else DURATION[other]
                true_ch = chans if k_o < 3 else other_ch
                w = slice(o, o + dur)
                row: dict[str, Any] = dict(
                    session=sid, kind=kind if k_o < 3 else f"control_{other}", occurrence=k_o + 1
                )
                base = np.mean(loss_rows(y[w][m[w]], clean[w][m[w]], fz["minv"]))
                for arm, r in res.items():
                    excess = float(np.mean(loss_rows(y[w][m[w]], r["pred"][w][m[w]], fz["minv"])) - base)
                    row[f"excess_{arm}"] = excess
                    if r["flags"] is not None:
                        hit = r["flags"][w][:, true_ch].sum(1) >= 3
                        det = int(np.argmax(hit)) if hit.any() else None
                        row[f"delay_s_{arm}"] = None if det is None else det * 0.02
                        if det is not None:
                            pw = slice(o + det, o + dur)
                            row[f"post_detection_excess_{arm}"] = float(
                                np.mean(loss_rows(y[pw][m[pw]], r["pred"][pw][m[pw]], fz["minv"]))
                                - np.mean(loss_rows(y[pw][m[pw]], clean[pw][m[pw]], fz["minv"]))
                            )
                            u_pw = float(
                                np.mean(loss_rows(y[pw][m[pw]], res["U"]["pred"][pw][m[pw]], fz["minv"]))
                                - np.mean(loss_rows(y[pw][m[pw]], clean[pw][m[pw]], fz["minv"]))
                            )
                            row[f"post_detection_excess_U_ref_{arm}"] = u_pw
                        fl = r["flags"][w].any(0)
                        row[f"channel_precision_{arm}"] = (
                            float(np.isin(np.flatnonzero(fl), true_ch).mean()) if fl.any() else None
                        )
                        row[f"channel_recall_{arm}"] = float(fl[true_ch].mean())
                        evs = [e for e in r["events"] if o - 50 <= e["start"] < o + dur]
                        row[f"event_{arm}"] = [
                            dict(
                                start=e["start"] - o,
                                verified=e.get("verified"),
                                labels=e.get("labels"),
                                retrieved=e.get("retrieved"),
                                affine_frac=e.get("affine_frac"),
                            )
                            for e in evs
                        ]
                row["recovered_fraction_Selective"] = (
                    (row["excess_U"] - row["excess_Selective"]) / row["excess_U"] if row["excess_U"] > 0 else None
                )
                row["recovered_fraction_NoMem"] = (
                    (row["excess_U"] - row["excess_NoMem"]) / row["excess_U"] if row["excess_U"] > 0 else None
                )
                if sham is not None:
                    evs = [e for e in sham["events"] if o - 50 <= e["start"] < o + dur]
                    row["sham_verified"] = [e.get("verified") for e in evs]
                rows.append(row)
    summary = summarise_N(rows)
    return dict(rows=rows, summary=summary)


def summarise_N(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean = [r for r in rows if r.get("stream") == "clean_natural"]
    fault = [r for r in rows if "kind" in r]
    out: dict[str, Any] = dict(
        clean_events_ge3_per_10min=[r["events_ge3_per_10min"] for r in clean],
        clean_delta_r2=[r["delta_r2_clean"] for r in clean],
    )
    for kind in ["dropout", "gain", "offset", "noise", "crosstalk"]:
        rs = [r for r in fault if r["kind"] == kind]
        d = [r.get("delay_s_NoMem") for r in rs]
        out[kind] = dict(
            detected=sum(x is not None for x in d),
            occurrences=len(d),
            median_delay_s=float(np.median([x for x in d if x is not None])) if any(x is not None for x in d) else None,
            recovered_fraction_NoMem=[r["recovered_fraction_NoMem"] for r in rs],
            recovered_fraction_Selective=[r["recovered_fraction_Selective"] for r in rs],
            post_detection_excess={
                a: [r.get(f"post_detection_excess_{a}") for r in rs] for a in ("NoMem", "Selective", "RandomMem")
            },
            labels=[[lab for e in r.get("event_NoMem", []) for lab in (e["labels"] or [])] for r in rs],
            verified=[[e["verified"] for e in r.get("event_NoMem", [])] for r in rs],
            sham_verified=[r.get("sham_verified") for r in rs if "sham_verified" in r],
        )
    ctrl = [r for r in fault if str(r["kind"]).startswith("control")]
    out["control_retrieval"] = [
        [(e.get("retrieved") or {}).get("used") for e in r.get("event_Selective", [])] for r in ctrl
    ]
    return out


def stage_devN2(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Amendment 1: rerun only the channel-fault experiment with per-episode bookkeeping; same frozen observer."""
    if [p for p in RESULTS.glob("*_devN2") if p != out]:
        raise PermissionError("class N amendment-1 rerun already attempted; stop for review")
    with open(verify_freeze(cfg) / "frozen.pkl", "rb") as fh:
        fz = pickle.load(fh)
    log: list[dict[str, Any]] = []
    ss = read(list(STAGES["devN2"]), "devN2", log)
    sessions = {}
    for s in ss:
        t = neural_trace(s.stream.spikes, fz["final"])
        sessions[s.session_id] = dict(
            s=s,
            u=t["u"],
            cell=cells_of(t["pm"], fz["cell_edges"]),
            sm=smooth(s.stream.spikes, FC),
            edges=edges_of(s.session_id),
        )
    res_n = experiment_N(sessions, fz, cfg)
    dump(out / "N_rows.json", res_n)
    lat = latency(sessions["S2"], fz, cfg)
    dump(out / "latency.json", lat)
    dump(out / "read_log.json", log)
    return dict(N=res_n["summary"], latency=lat)


def latency(v: dict[str, Any], fz: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Per-bin wall time of the full causal loop (U only vs U + class N observer), and class B decision cost."""
    final, nc = fz["final"], bcm.NConfig(k=cfg["N"]["k"], half_life=cfg["N"]["half_life"])
    out: dict[str, Any] = {}
    for name, obs in (("U_only", None), ("U_plus_classN", fz["observer"])):
        tim = bcm.run_stream(v["sm"], final["w"], final["bias"], final["mean"], final["std"], obs, nc, timing=True)[
            "bin_seconds"
        ]
        out[name] = dict(
            median_us=float(np.median(tim) * 1e6),
            p99_us=float(np.quantile(tim, 0.99) * 1e6),
            max_us=float(tim.max() * 1e6),
            bins=len(tim),
        )
    t0 = time.perf_counter()
    r = bcm.session_B(
        v["u"],
        v["cell"],
        v["edges"],
        v["s"].labels.kinematics,
        v["s"].labels.eval_mask,
        fz["minv"],
        fz["m0"],
        fz["v0"],
        fz["sigma2"],
        bcm.BConfig(forget=fz["forget"]),
        "periodic",
        np.random.default_rng(0),
    )
    out["classB_session_replay"] = dict(
        total_s=time.perf_counter() - t0,
        per_bin_us=(time.perf_counter() - t0) / len(v["u"]) * 1e6,
        anchors=len(r["anchors"]),
        note="event-driven replay including the feedback simulator; deployed per-bin work is one gain lookup and a 7-vector scale",
    )
    out["classN_overhead_median_us"] = out["U_plus_classN"]["median_us"] - out["U_only"]["median_us"]
    out["budget_note"] = "bin period 20 ms = 20000 us; Python single thread on the cloud workspace CPU"
    return out


# --------------------------------------------------------------------------------- entry
def main() -> None:
    stage = sys.argv[1]
    if stage not in ("source", "dev", "devN2"):
        raise SystemExit("usage: gate2c source|dev|devN2")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(var) != "1":
            raise SystemExit(f"set {var}=1")
    cfg = json.loads(CFG.read_text())
    git = git_state(REPO)
    if git["dirty"]:
        raise SystemExit(f"clean tree required: {git['dirty_paths']}")
    out = RESULTS / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{stage}"
    out.mkdir(parents=True)
    dump(
        out / "environment.json",
        dict(git=git, environment=environment(), config_sha256=sha(CFG), manifest_sha256=sha(MANIFEST), argv=sys.argv),
    )
    limit = cfg["budget"]["dev_cpu_seconds"] - sum(
        json.loads(p.read_text())["cpu_seconds"] for p in RESULTS.glob("*/resources.json")
    )
    if limit <= 60:
        raise SystemExit("Gate 2C development CPU allocation exhausted")
    used = resource.getrusage(resource.RUSAGE_SELF)
    resource.setrlimit(resource.RLIMIT_CPU, (int(used.ru_utime + used.ru_stime + limit),) * 2)
    warnings.simplefilter("error", RuntimeWarning)
    status: dict[str, Any] = dict(stage=stage, started_utc=datetime.now(UTC).isoformat())
    t0, w0 = cpu(), time.monotonic()
    try:
        res = {"source": stage_source, "dev": stage_dev, "devN2": stage_devN2}[stage](out, cfg)
        status.update(status="completed", summary="see *_summary/*_rows.json" if stage == "dev" else res)
    except BaseException as exc:
        status.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        status["finished_utc"] = datetime.now(UTC).isoformat()
        dump(out / "status.json", status)
        dump(out / "resources.json", dict(cpu_seconds=cpu() - t0, wall_seconds=time.monotonic() - w0))
    print(json.dumps(status.get("summary"), default=str)[:2000])


if __name__ == "__main__":
    main()
