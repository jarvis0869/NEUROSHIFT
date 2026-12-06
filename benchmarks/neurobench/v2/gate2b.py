"""Gate 2B Experiment A driver (docs/V2_GATE2B_PROTOCOL.md, approved at 73ead37).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.neurobench.v2.gate2b source
    (commit the source freeze, set configs/v2/gate2b.json:source_freeze)
    OMP_NUM_THREADS=1 ... python -m benchmarks.neurobench.v2.gate2b A

Stage "source" reads only S0/S1 and freezes every model, setting and hash. Stage "A" reads only S2/S3, once, after
verifying the committed freeze; it scores Experiment A and stops (B/C need A to pass and run separately).
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import resource
import signal
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from benchmarks.neurobench.v2 import gate2b_eval as ev
from benchmarks.neurobench.v2.gate2b_data import SourceFits, build_dataset, folds, read, transfer_scale
from benchmarks.neurobench.v2.gate2b_models import (
    VARIANTS,
    calibrate,
    combine,
    fit_model,
    prior_settings,
    score_model,
    source_select,
)
from neuroshift.telemetry.record import environment, git_state
from neuroshift.v2.headroom import ridge
from neuroshift.v2.predictability import design_matrix, gain_bank, probability

REPO = Path(__file__).resolve().parents[3]
CFG = REPO / "configs/v2/gate2b.json"
MANIFEST = REPO / "configs/v2/gate2b_data_manifest.json"
RESULTS = REPO / "results/v2/gate2b"
PRIMARY, SECONDARY = "50_future", ("10_future", "250_future", "50_current")
COL = 2  # rho .75 among utility columns [rho.25, rho.5, rho.75, rho1, static, uncapped]
A1_INDICES = list(range(104))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cpu() -> float:
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


class Budget:
    """Cumulative A-stage allocation (source + A runs, failed attempts included)."""

    def __init__(self, out: Path, cfg: dict[str, Any]):
        self.out, self.start, self.wall = out, cpu(), time.monotonic()
        self.limit, self.bytes = cfg["budget"]["A_cpu_seconds"], cfg["budget"]["A_bytes"]
        self.previous = sum(
            json.loads(p.read_text())["cpu_seconds"]
            for p in RESULTS.glob("*_*/resources.json")
            if p.parent.name.split("_", 1)[1] in ("source", "A")
        )
        self.remaining = self.limit - self.previous
        if self.remaining <= 60:
            raise RuntimeError("Gate 2B A allocation exhausted")
        used = resource.getrusage(resource.RUSAGE_SELF)
        soft = int(used.ru_utime + used.ru_stime + self.remaining)
        signal.signal(signal.SIGXCPU, self._stop)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 2))

    @staticmethod
    def _stop(_s: int, _f: Any) -> None:
        raise RuntimeError("Gate 2B A CPU allocation reached")

    def record(self) -> dict[str, Any]:
        return dict(
            cpu_seconds=cpu() - self.start,
            wall_seconds=time.monotonic() - self.wall,
            previous_A_allocation_cpu_seconds=self.previous,
            A_cpu_limit=self.limit,
            gate2b_artifact_bytes=sum(p.stat().st_size for p in RESULTS.rglob("*") if p.is_file()),
            A_bytes_limit=self.bytes,
        )

    def check(self) -> None:
        r = self.record()
        if r["cpu_seconds"] >= self.remaining or r["gate2b_artifact_bytes"] >= self.bytes:
            raise RuntimeError("Gate 2B A resource allocation exhausted")


def dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def tag(dsl: list[dict[str, Any]], key: str, sids: list[int]) -> dict[str, np.ndarray]:
    parts = []
    for d, i in zip(dsl, sids, strict=True):
        q = dict(d[key])
        q["session"] = np.full(len(q["start"]), i)
        parts.append(q)
    return combine(parts)


def scored(d: dict[str, np.ndarray]) -> np.ndarray:
    return d["score"].astype(bool) & np.isfinite(d["utility"]).all(1)


# ----------------------------------------------------------------------------------------------- source stage
def stage_source(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    meta = json.loads(MANIFEST.read_text())
    log: list[dict[str, Any]] = []
    budget = Budget(out, cfg)
    ss = read(["S0", "S1"], meta, log, "source")
    variance = np.concatenate([s.labels.kinematics[s.labels.eval_mask] for s in ss]).var(0)
    (out / "fits").mkdir()
    fits = SourceFits(ss, out / "fits", budget)
    full = [np.ones(s.stream.n_bins, bool) for s in ss]
    final = fits.pipeline(full, "final")
    bank: dict[str, list[dict[str, Any]]] = {}
    prefix_err: dict[str, list[float]] = {}
    for k, (tr, va) in enumerate(folds(full)):
        bk = fits.pipeline(tr, f"outer{k}")
        res = [build_dataset(s, bk, meta, variance, va[i], final) for i, s in enumerate(ss)]
        bank[f"oof{k}_final"] = [r["data"] for r in res]
        # Source pseudo-prefix evaluation of supervised residual references (outer-k decoder, fold-k region).
        for i, (s, r) in enumerate(zip(ss, res, strict=True)):
            region = np.flatnonzero(va[i])
            x, y, m = r["trace"]["x"], s.labels.kinematics, s.labels.eval_mask
            moving = m & ~np.all(np.abs(y) < 1e-3, axis=1) & np.isfinite(x).all(1)
            for secs in (10, 30, 60):
                pre = np.zeros(len(y), bool)
                pre[region[: secs * 50]] = True
                rest = np.zeros(len(y), bool)
                rest[region[secs * 50 :]] = True
                rest &= m & np.isfinite(x).all(1)
                for lam in ("no_change", 1.0, 10.0, 100.0):
                    if lam == "no_change" or (pre & moving).sum() < 10:
                        w, b = bk["w"], bk["bias"]
                    else:
                        w, b = ridge(x[pre & moving], y[pre & moving], float(lam), prior=bk["w"])
                    e = float(np.mean((x[rest] @ w + b - y[rest]) ** 2 / variance))
                    prefix_err.setdefault(f"{secs}_{lam}", []).append(e)
        del res
        if k in (0, 1):
            bank[f"oof{k}_outer"] = [build_dataset(s, bk, meta, variance, va[i], bk)["data"] for i, s in enumerate(ss)]
            inner: list[dict[str, Any]] = []
            for j, (itr, iva) in enumerate(folds(tr)):
                bj = fits.pipeline(itr, f"outer{k}_inner{j}")
                inner += [build_dataset(s, bj, meta, variance, iva[i], bk)["data"] for i, s in enumerate(ss)]
            bank[f"inner{k}"] = inner
        budget.check()
    two = [0, 1]
    sel = [
        (tag(bank[f"inner{k}"], PRIMARY, [0, 1, 0, 1, 0, 1]), tag(bank[f"oof{k}_outer"], PRIMARY, two)) for k in (0, 1)
    ]
    train = {key: tag(bank["oof0_final"] + bank["oof1_final"], key, [0, 1, 0, 1]) for key in (PRIMARY, *SECONDARY)}
    calib = {key: tag(bank["oof2_final"], key, two) for key in (PRIMARY, *SECONDARY)}
    ledger: list[dict[str, Any]] = []
    variants = {"A0": VARIANTS["full"], "A1": A1_INDICES, **{k: v for k, v in VARIANTS.items() if k != "full"}}
    models, families = {}, {}
    for name, idx in variants.items():
        models[name], families[name] = source_select(sel, train[PRIMARY], calib[PRIMARY], idx, ledger, name)
        budget.check()
    # Secondary horizons: primary family/penalty refit per horizon (no reselection), diagnostics only.
    secondary: dict[str, dict[str, Any]] = {}
    for tier in ("A0", "A1"):
        for key in SECONDARY:
            mk = fit_model(train[key], models[tier]["indices"], models[tier]["family"], models[tier]["penalty"])
            calibrate(mk, train[key], calib[key])
            secondary[f"{tier}_{key}"] = mk
    t, c = train[PRIMARY], calib[PRIMARY]
    st, sc = scored(t), scored(c)
    best_rho = int(np.argmax(t["utility"][st, :4].mean(0)))
    coverage = {}
    for tier in ("A0", "A1"):
        m = models[tier]
        choice = ev.policy(
            score_model(c, m)[sc], m["interval_radius"], probability(c["raw"][sc][:, m["indices"]], m, "harm")
        )
        coverage[tier] = float(np.mean(choice >= 0))
    # F3: source-only energy quintiles, 80th percentile static loss per quintile, logistic C=1 on A0 context.
    cur = train["50_current"]
    ok = scored(cur)
    edges = np.quantile(cur["energy"][ok], [0.2, 0.4, 0.6, 0.8])
    q = np.digitize(cur["energy"][ok], edges)
    thr = np.array([np.quantile(cur["loss"][ok][q == j, 5], 0.8) for j in range(5)])
    ev_u = cur["loss"][ok][:, 0] > thr[q]
    z = design_matrix(cur["raw"][ok][:, models["A0"]["indices"]], models["A0"])
    f3 = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(z, ev_u)
    zm = design_matrix(cur["raw"][ok][:, VARIANTS["movement"]], models["movement"])
    f3m = LogisticRegression(C=1.0, max_iter=2000, random_state=0).fit(zm, ev_u)
    movement_edges = np.quantile(t["raw"][st, 69], [0.2, 0.4, 0.6, 0.8])
    prefix_lam: dict[int, Any] = {}
    for secs in (10, 30, 60):  # source pseudo-prefix error; ties keep the earlier option (no_change first)
        opts: list[Any] = ["no_change", 1.0, 10.0, 100.0]
        prefix_lam[secs] = opts[int(np.argmin([np.mean(prefix_err[f"{secs}_{o}"]) for o in opts]))]
    priors = {tier: prior_settings(t, models[tier]) for tier in ("A0", "A1")}
    frozen = dict(
        models=models,
        families=families,
        secondary=secondary,
        variance=variance,
        best_rho=best_rho,
        bernoulli_coverage=coverage,
        f3=dict(
            energy_edges=edges, thresholds=thr, w=f3.coef_[0], b=f3.intercept_[0], mw=f3m.coef_[0], mb=f3m.intercept_[0]
        ),
        movement_edges=movement_edges,
        prefix_penalty=prefix_lam,
        B_prior_settings=priors,
        C_transfer_scale=transfer_scale(design_matrix(t["raw"][st][:, VARIANTS["full"]], models["A0"])),
        source_mean_utility=t["utility"][st].mean(0),
    )
    with open(out / "frozen.pkl", "wb") as fh:
        pickle.dump(frozen, fh, protocol=5)
    # Source-side diagnostics (calibration fold, honest OOF; not target evidence).
    diag = {}
    for tier in ("A0", "A1", "movement", "time", "history"):
        p = score_model(c, models[tier])[sc, COL]
        diag[tier] = dict(
            spearman=ev.spearman(p, c["utility"][sc, COL]), auroc=ev.ben_harm_auroc(p, c["utility"][sc, COL])
        )
    every = {
        k: tag(bank["oof0_final"] + bank["oof1_final"] + bank["oof2_final"], k, [0, 1] * 3)
        for k in (PRIMARY, *SECONDARY)
    }
    autocorr = {k: lag1(v) for k, v in every.items()}
    summary = dict(
        selected={
            n: dict(
                family=m["family"],
                penalty=m["penalty"],
                fit_windows=m["fit_windows"],
                calibration_windows=m["interval_calibration_windows"],
            )
            for n, m in models.items()
        },
        best_fixed_rho=[0.25, 0.5, 0.75, 1.0][best_rho],
        bernoulli_coverage=coverage,
        prefix_penalty=prefix_lam,
        prefix_source_error={k: float(np.mean(v)) for k, v in prefix_err.items()},
        B_prior=dict((k, dict(effective_prior=v["effective_prior"], trials=v["trials"])) for k, v in priors.items()),
        source_calibration_fold=diag,
        source_utility_autocorrelation=autocorr,
        bank_windows={k: int(scored(v).sum()) for k, v in every.items()},
        f3_thresholds=thr,
        read_log=log,
    )
    dump(out / "selection_ledger.json", ledger)
    dump(out / "fit_ledger.json", fits.ledger)
    dump(out / "source_summary.json", summary)
    hashes = {
        str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "freeze.json"
    }
    dump(
        out / "freeze.json",
        dict(stage="source", artifacts=hashes, config_sha256=sha(CFG), manifest_sha256=sha(MANIFEST)),
    )
    return summary


def lag1(d: dict[str, np.ndarray]) -> dict[str, Any]:
    """Utility autocorrelation, transitions and optimal-candidate turnover between consecutive scored windows."""
    ok = scored(d)
    u, start, sess = d["utility"][ok], d["start"][ok], d["session"][ok]
    width = int(np.median(d["end"] - d["start"]))
    cons = np.r_[False, (np.diff(start) == width) & (np.diff(sess) == 0)]
    i = np.flatnonzero(cons)
    best = np.argmax(np.c_[np.zeros(len(u)), u[:, :4]], axis=1)
    return dict(
        n_pairs=len(i),
        rho75_lag1_corr=float(np.corrcoef(u[i - 1, COL], u[i, COL])[0, 1]) if len(i) > 2 else None,
        transitions=ev.transition(u[:, COL], cons),
        optimal_turnover=float(np.mean(best[i] != best[i - 1])) if len(i) else None,
    )


# ----------------------------------------------------------------------------------------------- A stage
def verify_freeze(cfg: dict[str, Any]) -> Path:
    fz = cfg.get("source_freeze")
    if not fz:
        raise PermissionError("no committed source freeze in configs/v2/gate2b.json")
    path = REPO / fz["path"]
    if sha(path / "freeze.json") != fz["freeze_sha256"]:
        raise ValueError("freeze record hash mismatch")
    rec = json.loads((path / "freeze.json").read_text())
    for name, h in rec["artifacts"].items():
        if sha(path / name) != h:
            raise ValueError(f"frozen artifact hash mismatch: {name}")
    if rec["manifest_sha256"] != sha(MANIFEST):
        raise ValueError("manifest changed after freeze")
    return path


def stage_A(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    prior = [p for p in RESULTS.glob("*_A") if p != out]
    if prior:
        raise PermissionError(f"Experiment A target stage already attempted: {prior}; stop for owner review")
    src = verify_freeze(cfg)
    with open(src / "frozen.pkl", "rb") as fh:
        fz = pickle.load(fh)
    with np.load(src / "fits/pipeline_final.npz") as z:
        final = {k: z[k] for k in z.files}
    meta = json.loads(MANIFEST.read_text())
    log: list[dict[str, Any]] = []
    budget = Budget(out, cfg)
    ss = read(["S2", "S3"], meta, log, "A")
    sessions: dict[str, Any] = {}
    for s in ss:
        r = build_dataset(s, final, meta, fz["variance"])
        tr = r["trace"]
        sessions[s.session_id] = dict(
            data=r["data"],
            bank=gain_bank(tr),
            x=tr["x"],
            y=s.labels.kinematics,
            final_w=final["w"],
            final_b=final["bias"],
            m=s.labels.eval_mask,
            n=s.stream.n_bins,
            events=r["events"],
        )
        budget.check()
    rows = {sid: evaluate(sid, v, sessions, fz, cfg, budget) for sid, v in sessions.items()}
    gate = decide(rows, cfg)
    dump(out / "rows.json", rows)
    dump(out / "gate.json", gate)
    dump(out / "feedback_events.json", {sid: v["events"] for sid, v in sessions.items()})
    dump(out / "read_log.json", log)
    return gate


def tier_X(d: dict[str, np.ndarray], tier: str) -> np.ndarray:
    if tier.startswith("A1_seed") and tier != "A1_seed0":
        return np.c_[d["raw"][:, :80], d[f"hist{tier[-1]}"]]
    return d["raw"]


def evaluate(
    sid: str, v: dict[str, Any], sessions: dict[str, Any], fz: dict[str, Any], cfg: dict[str, Any], budget: Budget
) -> dict[str, Any]:
    bcfg = cfg["bootstrap"]
    d = v["data"][PRIMARY]
    ok = scored(d)
    u = d["utility"][ok]
    uu = u[:, COL]
    start, part = d["start"][ok], d["part"][ok]
    pend = np.array([np.max(d["end"][d["part"] == p]) for p in part])
    models = fz["models"]

    def boot(fn: Any, block_s: int = bcfg["block_s"]) -> dict[str, Any]:
        return ev.bootstrap(fn, start, part, pend, block_s * 50, bcfg["draws"], bcfg["seed"])

    def pred(name: str, tier: str = "A0") -> np.ndarray:
        m = models[name]
        x = tier_X(d, tier)[ok]
        return score_model(dict(raw=x), m)

    nn = np.abs(uu) > ev.BEN
    out: dict[str, Any] = dict(
        n_windows=int(ok.sum()),
        beneficial=int((uu > ev.BEN).sum()),
        harmful=int((uu < ev.HARM).sum()),
        blocks_30s=len(np.unique(start // 1500 + 1000 * part)),
        prevalence_beneficial_among_nonneutral=float(np.mean(uu[nn] > ev.BEN)) if nn.any() else None,
    )
    ctrl_scores = {c: pred(c)[:, COL] for c in ("movement", "time")}
    ctrl_scores["historical_average"] = np.full(len(uu), fz["source_mean_utility"][COL])
    for seed in (0, 1, 2):
        ctrl_scores[f"random_seed{seed}"] = np.random.default_rng(seed).random(len(uu))
    out["controls"] = {
        c: dict(auroc=ev.ben_harm_auroc(s, uu), spearman=ev.spearman(s, uu)) for c, s in ctrl_scores.items()
    }
    out["ablations"] = {}
    for name in VARIANTS:
        if name in ("full", "movement", "time", "history"):
            continue
        s = pred(name)[:, COL]
        out["ablations"][name] = dict(auroc=ev.ben_harm_auroc(s, uu), spearman=ev.spearman(s, uu))
    # Negative controls aligned with the primary windows.
    other = [k for k in sessions if k != sid][0]
    od = sessions[other]["data"][PRIMARY]
    ou = od["utility"][scored(od), COL]
    mismatch = np.full(len(uu), np.nan)
    mismatch[: min(len(uu), len(ou))] = ou[: len(uu)]
    shift_idx = np.array(
        [np.flatnonzero((start == s0 - 1500) & (part == p0))[:1] for s0, p0 in zip(start, part, strict=True)],
        dtype=object,
    )
    q_move = np.digitize(d["raw"][ok][:, 69], fz["movement_edges"])
    tiers: dict[str, Any] = {}
    for tier in ("A0", "A1_seed0", "A1_seed1", "A1_seed2"):
        model = models["A0" if tier == "A0" else "A1"]
        x = tier_X(d, tier)[ok][:, model["indices"]]
        p = score_model(dict(raw=tier_X(d, tier)[ok]), model)
        s = p[:, COL]
        hist_s = score_model(dict(raw=tier_X(d, tier)[ok]), models["history"])[:, COL] if tier != "A0" else None
        negs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        blk = start // 1500 + 1000 * part
        for seed in (0, 1, 2):
            order = np.random.default_rng(seed).permutation(np.unique(blk))
            negs[f"block_permutation_seed{seed}"] = (s, np.concatenate([uu[blk == b] for b in order]))
        perm = uu.copy()
        rng = np.random.default_rng(0)
        for qq in range(5):
            idx = np.flatnonzero(q_move == qq)
            perm[idx] = uu[rng.permutation(idx)]
        negs["movement_quintile_permutation"] = (s, perm)
        negs["session_mismatch"] = (s, mismatch)
        negs["time_shift_30s"] = (np.array([s[j[0]] if len(j) else np.nan for j in shift_idx]), uu)
        neg_auc = {k: ev.ben_harm_auroc(a, b) for k, (a, b) in negs.items()}
        strongest = max((k for k in neg_auc if np.isfinite(neg_auc[k])), key=lambda k: neg_auc[k])
        mov = ctrl_scores["movement"]
        r: dict[str, Any] = dict(
            spearman=ev.spearman(s, uu),
            auroc=ev.ben_harm_auroc(s, uu),
            auprc=float(average_precision_score(uu[nn] > ev.BEN, s[nn]))
            if nn.any() and len(np.unique(uu[nn] > ev.BEN)) == 2
            else None,
            rmse=float(np.sqrt(np.mean((s - uu) ** 2))),
            negative_controls=neg_auc,
            strongest_negative=strongest,
        )
        r["auroc_minus_movement"] = r["auroc"] - out["controls"]["movement"]["auroc"]
        if hist_s is not None:
            r["history_auroc"] = ev.ben_harm_auroc(hist_s, uu)
        # Uncertainty heads at rho .75, and the nuisance (movement) heads.
        pb = probability(x, model, "beneficial")[:, COL]
        ph = probability(x, model, "harm")[:, COL]
        xm = d["raw"][ok][:, VARIANTS["movement"]]
        nb = probability(xm, models["movement"], "beneficial")[:, COL]
        nh = probability(xm, models["movement"], "harm")[:, COL]
        yb, yh = (uu[nn] > ev.BEN).astype(float), (uu < ev.HARM).astype(float)
        r["uncertainty"] = dict(
            beneficial_ece=ev.ece(pb[nn], yb),
            beneficial_brier=ev.brier(pb[nn], yb),
            nuisance_beneficial_brier=ev.brier(nb[nn], yb),
            harm_ece=ev.ece(ph, yh),
            harm_brier=ev.brier(ph, yh),
            nuisance_harm_brier=ev.brier(nh, yh),
        )
        un = r["uncertainty"]
        un["beneficial_brier_skill"] = 1 - un["beneficial_brier"] / un["nuisance_beneficial_brier"]
        un["harm_brier_skill"] = 1 - un["harm_brier"] / un["nuisance_harm_brier"]
        rad = model["interval_radius"][COL]
        cover = np.abs(uu - s) <= rad
        un.update(
            interval_coverage=float(cover.mean()),
            interval_width=float(2 * rad),
            interval_n=len(uu),
            coverage_by_movement_quintile=[
                float(cover[q_move == j].mean()) if (q_move == j).any() else None for j in range(5)
            ],
        )
        # Paired block-bootstrap intervals.
        r["ci"] = dict(
            spearman=boot(lambda i, s=s: ev.spearman(s[i], uu[i])),
            auroc=boot(lambda i, s=s: ev.ben_harm_auroc(s[i], uu[i])),
            auroc_minus_movement=boot(
                lambda i, s=s, mov=mov: ev.ben_harm_auroc(s[i], uu[i]) - ev.ben_harm_auroc(mov[i], uu[i])
            ),
            auroc_minus_strongest_negative=boot(
                lambda i, s=s: (
                    ev.ben_harm_auroc(s[i], uu[i]) - ev.ben_harm_auroc(negs[strongest][0][i], negs[strongest][1][i])
                )
            ),
        )
        if hist_s is not None:
            r["ci"]["auroc_minus_history"] = boot(
                lambda i, s=s, h=hist_s: ev.ben_harm_auroc(s[i], uu[i]) - ev.ben_harm_auroc(h[i], uu[i])
            )
        if tier in ("A0", "A1_seed0"):
            r["ci_sensitivity"] = {
                f"{b}s": dict(
                    spearman=boot(lambda i, s=s: ev.spearman(s[i], uu[i]), b),
                    auroc=boot(lambda i, s=s: ev.ben_harm_auroc(s[i], uu[i]), b),
                )
                for b in (10, 60)
            }
            r["policy"] = policy_metrics(v, d, ok, p, model, x, fz)
            r["f1_pooled"] = f1_contract(p, u, pred("movement"), pred("time"))
            r["secondary"] = secondary(v, fz, tier)
            fam = fz["families"]["A0" if tier == "A0" else "A1"].get("factorised")
            if fam is not None:  # privileged diagnostic: predicted A with observed future B
                qq = design_matrix(tier_X(d, tier)[ok][:, fam["indices"]], fam) @ fam["w"] + fam["bias"]
                priv = 2 * 0.75 * qq[:, 0] - 0.75**2 * d["b"][ok]
                r["privileged_true_future_B"] = dict(spearman=ev.spearman(priv, uu), auroc=ev.ben_harm_auroc(priv, uu))
        tiers[tier] = r
        budget.check()
    out["tiers"] = tiers
    out["f3"] = f3(v, fz)
    out["target_utility_structure"] = {k: lag1(tag([v["data"]], k, [0])) for k in (PRIMARY, *SECONDARY)}
    out["fixed_and_reference_r2"] = references(v, d, ok, fz)
    return out


def window_bins(d: dict[str, np.ndarray], ok: np.ndarray, m: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(m[a:b]) + a for a, b in zip(d["start"][ok], d["end"][ok], strict=True)]


def policy_metrics(
    v: dict[str, Any],
    d: dict[str, np.ndarray],
    ok: np.ndarray,
    p: np.ndarray,
    model: dict[str, Any],
    x: np.ndarray,
    fz: dict[str, Any],
) -> dict[str, Any]:
    choice = ev.policy(p, model["interval_radius"], probability(x, model, "harm"))
    u = d["utility"][ok]
    got = np.where(choice >= 0, u[np.arange(len(u)), np.maximum(choice, 0)], 0.0)
    bins = window_bins(d, ok, v["m"])
    allb = np.concatenate(bins)
    deployed = v["bank"][allb, 0].copy()
    pos = 0
    for c, b in zip(choice, bins, strict=True):
        if c >= 0:
            deployed[pos : pos + len(b)] = v["bank"][b, 1 + c]
        pos += len(b)
    acc = choice >= 0
    acc_nn = acc & (np.abs(got) > ev.BEN)
    y = v["y"][allb]
    return dict(
        accepted=int(acc.sum()),
        coverage=float(acc.mean()),
        accepted_nonneutral=int(acc_nn.sum()),
        harmful_acceptance=float(np.mean(got[acc_nn] < ev.HARM)) if acc_nn.any() else None,
        harmful_window_share_increase=float(np.mean(got < ev.HARM)),
        cumulative_utility=float(got.sum()),
        r2_policy=ev.r2_bins(y, deployed),
        r2_U=ev.r2_bins(y, v["bank"][allb, 0]),
        delta_r2=ev.r2_bins(y, deployed) - ev.r2_bins(y, v["bank"][allb, 0]),
        choices={str(k): int((choice == k).sum()) for k in (-1, 0, 1, 2, 3)},
    )


def references(v: dict[str, Any], d: dict[str, np.ndarray], ok: np.ndarray, fz: dict[str, Any]) -> dict[str, Any]:
    bins = window_bins(d, ok, v["m"])
    allb = np.concatenate(bins)
    y, bank = v["y"][allb], v["bank"][allb]
    names = ["U", "rho0.25", "rho0.5", "rho0.75", "rho1", "static", "uncapped_gain"]
    out = {n: ev.r2_bins(y, bank[:, j]) for j, n in enumerate(names)}
    out["source_best_fixed"] = dict(rho=[0.25, 0.5, 0.75, 1.0][fz["best_rho"]], r2=out[names[1 + fz["best_rho"]]])
    u = d["utility"][ok]
    for seed in (0, 1, 2):
        acc = np.random.default_rng(seed).random(len(u)) < fz["bernoulli_coverage"]["A0"]
        dep = bank[:, 0].copy()
        pos = 0
        for a, b in zip(acc, bins, strict=True):
            if a:
                dep[pos : pos + len(b)] = bank[pos : pos + len(b), 1 + fz["best_rho"]]
            pos += len(b)
        out[f"bernoulli_best_rho_seed{seed}"] = ev.r2_bins(y, dep)
    # Nondeployable oracles (privileged labels): current-window and previous-window choice among U and rhos.
    for name, lag in (("oracle_current_window", 0), ("oracle_previous_window", 1)):
        best = np.argmax(np.c_[np.zeros(len(u)), u[:, :4]], axis=1)
        if lag:
            cons = np.r_[False, np.diff(d["start"][ok]) == 50]
            best = np.where(cons, np.r_[0, best[:-1]], 0)
        dep, pos = bank[:, 0].copy(), 0
        for c, b in zip(best, bins, strict=True):
            dep[pos : pos + len(b)] = bank[pos : pos + len(b), c]
            pos += len(b)
        out[name] = ev.r2_bins(y, dep)
    # Supervised residual prefix references (source-selected penalties), scored on the same bins.
    return out | {"prefix": prefix_refs(v, allb, fz)}


def prefix_refs(v: dict[str, Any], allb: np.ndarray, fz: dict[str, Any]) -> dict[str, Any]:
    x, y, m = v["x"], v["y"], v["m"]
    w0, b0 = v["final_w"], v["final_b"]
    moving = m & ~np.all(np.abs(y) < 1e-3, axis=1) & np.isfinite(x).all(1)
    res = {}
    for secs, lam in fz["prefix_penalty"].items():
        pre = np.zeros(len(y), bool)
        pre[: int(secs) * 50] = True
        sel = pre & moving
        w, b = (w0, b0) if lam == "no_change" or sel.sum() < 10 else ridge(x[sel], y[sel], float(lam), prior=w0)
        res[f"{secs}s"] = dict(penalty=lam, labels=int(sel.sum()), r2=ev.r2_bins(y[allb], x[allb] @ w + b))
    return res


def f1_contract(p: np.ndarray, u: np.ndarray, pm: np.ndarray, pt: np.ndarray) -> dict[str, Any]:
    s, uu = p[:, 4:6].ravel(), u[:, 4:6].ravel()
    r = dict(
        spearman=ev.spearman(s, uu),
        auroc=ev.ben_harm_auroc(s, uu),
        beneficial=int((uu > ev.BEN).sum()),
        harmful=int((uu < ev.HARM).sum()),
        movement_identity_auroc=ev.ben_harm_auroc(pm[:, 4:6].ravel(), uu),
        time_identity_auroc=ev.ben_harm_auroc(pt[:, 4:6].ravel(), uu),
    )
    r["pass"] = bool(
        r["spearman"] >= 0.30
        and r["auroc"] >= 0.65
        and r["beneficial"] >= 20
        and r["harmful"] >= 20
        and r["auroc"] > r["movement_identity_auroc"]
        and r["auroc"] > r["time_identity_auroc"]
    )
    return r


def secondary(v: dict[str, Any], fz: dict[str, Any], tier: str) -> dict[str, Any]:
    out = {}
    for key in SECONDARY:
        d = v["data"][key]
        ok = scored(d)
        m = fz["secondary"][f"{'A0' if tier == 'A0' else 'A1'}_{key}"]
        s = score_model(dict(raw=d["raw"][ok]), m)[:, COL]
        out[key] = dict(
            n=int(ok.sum()),
            spearman=ev.spearman(s, d["utility"][ok, COL]),
            auroc=ev.ben_harm_auroc(s, d["utility"][ok, COL]),
        )
    return out


def f3(v: dict[str, Any], fz: dict[str, Any]) -> dict[str, Any]:
    d = v["data"]["50_current"]
    ok = scored(d)
    f = fz["f3"]
    q = np.digitize(d["energy"][ok], f["energy_edges"])
    from scipy.special import expit

    z = design_matrix(d["raw"][ok][:, fz["models"]["A0"]["indices"]], fz["models"]["A0"])
    zm = design_matrix(d["raw"][ok][:, VARIANTS["movement"]], fz["models"]["movement"])
    s, sm = expit(z @ f["w"] + f["b"]), expit(zm @ f["mw"] + f["mb"])
    out = {}
    for name, col in (("U_errors_primary", 0), ("static_errors", 5)):
        e = d["loss"][ok][:, col] > f["thresholds"][q]
        per = [ev.auroc(s[q == j], e[q == j]) for j in range(5)]
        perm = [ev.auroc(sm[q == j], e[q == j]) for j in range(5)]
        strat = float(np.nanmean(per)) if np.isfinite(per).any() else float("nan")
        strat_m = float(np.nanmean(perm)) if np.isfinite(perm).any() else float("nan")
        out[name] = dict(
            positives=int(e.sum()),
            negatives=int((~e).sum()),
            stratified_auroc=strat,
            per_stratum=per,
            movement_only_stratified_auroc=strat_m,
            pass_=bool(strat >= 0.65 and strat_m <= 0.55 and e.sum() >= 20 and (~e).sum() >= 20),
        )
    return out


def decide(rows: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    g = cfg["gate_A"]
    result: dict[str, Any] = {}
    for tier in ("A0", "A1_seed0"):
        per = {}
        for sid, r in rows.items():
            t, c, un = r["tiers"][tier], r["controls"], r["tiers"][tier]["uncertainty"]
            crit = dict(
                adequacy=r["beneficial"] >= 20 and r["harmful"] >= 20 and r["blocks_30s"] >= 10,
                spearman=t["spearman"] >= g["spearman_min"] and t["ci"]["spearman"]["lower"] > 0,
                auroc=t["auroc"] >= g["auroc_min"] and t["ci"]["auroc"]["lower"] > 0.5,
                exceeds_controls=all(t["auroc"] > c[k]["auroc"] for k in ("movement", "time", "historical_average")),
                increment_vs_movement=t["auroc_minus_movement"] >= g["auroc_increment_vs_movement_min"]
                and t["ci"]["auroc_minus_movement"]["lower"] > 0,
                exceeds_negative_controls=t["auroc"] > max(v for v in t["negative_controls"].values() if np.isfinite(v))
                and t["ci"]["auroc_minus_strongest_negative"]["lower"] > 0,
                calibration=un["beneficial_ece"] <= 0.10
                and un["harm_ece"] <= 0.10
                and un["beneficial_brier_skill"] > 0
                and un["harm_brier_skill"] > 0,
                interval=0.85 <= un["interval_coverage"] <= 0.95
                and un["interval_n"] >= 100
                and np.isfinite(un["interval_width"]),
            )
            if tier.startswith("A1"):
                crit["exceeds_history"] = (
                    t["auroc"] > t["history_auroc"] and t["ci"]["auroc_minus_history"]["lower"] > 0
                )
            crit = {k: bool(v) for k, v in crit.items()}
            per[sid] = dict(criteria=crit, passed=all(crit.values()))
        result[tier] = dict(sessions=per, passed=all(p["passed"] for p in per.values()))
    passed = [t for t, r in result.items() if r["passed"]]
    pol = {sid: r["tiers"]["A0"]["policy"] for sid, r in rows.items()}
    return dict(
        tiers=result,
        A_passed=bool(passed),
        passing_tiers=passed,
        decision="advance to B (frozen settings)" if passed else "STOP: A failed; B and C not executed",
        f1_pooled={sid: {t: rows[sid]["tiers"][t]["f1_pooled"]["pass"] for t in ("A0", "A1_seed0")} for sid in rows},
        f3={sid: {k: v["pass_"] for k, v in rows[sid]["f3"].items()} for sid in rows},
        a0_policy=pol,
    )


# ----------------------------------------------------------------------------------------------- entry
def main() -> None:
    stage = sys.argv[1]
    if stage not in ("source", "A"):
        raise SystemExit("usage: gate2b source|A")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(var) != "1":
            raise SystemExit(f"set {var}=1 (protocol: one numerical thread)")
    cfg = json.loads(CFG.read_text())
    git = git_state(REPO)
    if git["dirty"]:
        raise SystemExit(f"working tree must be clean before a frozen execution: {git['dirty_paths']}")
    out = RESULTS / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{stage}"
    out.mkdir(parents=True)
    dump(
        out / "environment.json",
        dict(
            git=git,
            environment=environment(),
            config_sha256=sha(CFG),
            manifest_sha256=sha(MANIFEST),
            argv=sys.argv,
            threads={v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        ),
    )
    import warnings

    warnings.simplefilter("error", RuntimeWarning)
    status: dict[str, Any] = dict(stage=stage, started_utc=datetime.now(UTC).isoformat())
    budget_rec: dict[str, Any] = {}
    t0 = cpu()
    try:
        res = stage_source(out, cfg) if stage == "source" else stage_A(out, cfg)
        status.update(status="completed", summary=res if stage == "A" else "see source_summary.json")
    except BaseException as exc:  # preserve failed attempts
        status.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        status["finished_utc"] = datetime.now(UTC).isoformat()
        dump(out / "status.json", status)
        budget_rec = dict(
            cpu_seconds=cpu() - t0,
            gate2b_artifact_bytes=sum(p.stat().st_size for p in RESULTS.rglob("*") if p.is_file()),
        )
        dump(out / "resources.json", budget_rec)
    print(json.dumps(status.get("summary"), default=str)[:3000])


if __name__ == "__main__":
    main()
