"""Gate 2C amendment 2 (docs/V2_GATE2C_AMENDMENT2.md). H1 S0-S5 only; development evidence.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.neurobench.v2.gate2c_a2 source2
(commit the freeze; set configs/v2/gate2c_a2.json:source2_freeze)
OMP_NUM_THREADS=1 ... python -m benchmarks.neurobench.v2.gate2c_a2 dev2B
"""

from __future__ import annotations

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
from scipy.stats import binomtest

from benchmarks.neurobench.v2 import gate2c as g
from benchmarks.neurobench.v2.gate1 import load_allowed
from benchmarks.neurobench.v2.gate2b_data import SourceFits, folds
from neuroshift.data.types import Session
from neuroshift.preprocessing.causal import smooth
from neuroshift.telemetry.record import environment, git_state
from neuroshift.v2 import bcm
from neuroshift.v2.predictability import FC, neural_trace

REPO = Path(__file__).resolve().parents[3]
CFG = REPO / "configs/v2/gate2c_a2.json"
RESULTS = REPO / "results/v2/gate2c"
STAGES = {"source2": ("S0", "S1"), "dev2B": ("S2", "S3", "S4", "S5")}
LS = (1, 5, 25, 50)
KS = (0, 5, 10, 20, 40)


def read(ids: list[str], stage: str, log: list[dict[str, Any]]) -> list[Session]:
    if not set(ids) <= set(STAGES[stage]):
        raise PermissionError(f"amendment-2 firewall: {ids} not permitted in stage {stage}")
    return load_allowed(ids, json.loads(g.MANIFEST.read_text()), log)


def base_freeze() -> dict[str, Any]:
    with open(g.verify_freeze(json.loads(g.CFG.read_text())) / "frozen.pkl", "rb") as fh:
        return pickle.load(fh)


# ----------------------------------------------------------------------------------- source2
def stage_source2(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    fz = base_freeze()
    final, minv = fz["final"], fz["minv"]
    log: list[dict[str, Any]] = []
    ss = read(["S0", "S1"], "source2", log)
    (out / "fits").mkdir()

    class _B:
        def check(self) -> None:
            return None

    fits = SourceFits(ss, out / "fits", _B())
    full = [np.ones(s.stream.n_bins, bool) for s in ss]
    cells = [g.cells_of(neural_trace(s.stream.spikes, final)["pm"], fz["cell_edges"]) for s in ss]
    regions, est = [], []
    zsum, xsum = np.zeros(5), np.zeros(5)
    for tr, va in folds(full):
        dk = dict(fits.decoder(tr))
        dk.update(
            pcs=final["pcs"],
            movement_w=final["movement_w"],
            movement_b=final["movement_b"],
            gain_edges=final["gain_edges"],
            gains=final["gains"],
        )
        for i, s in enumerate(ss):
            u = neural_trace(s.stream.spikes, dk, va[i])["u"]
            ok = va[i] & s.labels.eval_mask & np.isfinite(u).all(1)
            y = s.labels.kinematics
            uu = np.nan_to_num(u)
            z = np.array([np.sum((uu * minv * y)[ok & (cells[i] == c)]) for c in range(5)])
            x = np.array([np.sum((uu * minv * uu)[ok & (cells[i] == c)]) for c in range(5)])
            zsum += z
            xsum += x
            est.append(z / np.maximum(x, 1e-12))
            regions.append(dict(u=np.where(ok[:, None], uu, 0.0), cell=cells[i], valid=ok, y=y, sid=s.session_id))
    m0 = zsum / xsum
    v0 = np.maximum(np.var(np.array(est), axis=0), cfg["B"]["min_prior_sd"] ** 2)
    res, cnt = np.zeros(5), np.zeros(5)
    for r in regions:
        e = np.mean((r["y"] - m0[r["cell"]][:, None] * r["u"]) ** 2 * minv, axis=1)
        for c in range(5):
            sel = r["valid"] & (r["cell"] == c)
            res[c] += e[sel].sum()
            cnt[c] += sel.sum()
    sigma2 = res / cnt
    c_l: dict[str, float] = {}
    curves: dict[str, list[list[float]]] = {}
    for L in LS:
        curves[str(L)] = []
        chosen = float(cfg["B"]["c_grid"][-1])
        for c in cfg["B"]["c_grid"]:
            cov = []
            for r in regions:
                rr = bcm.session_B(
                    r["u"],
                    r["cell"],
                    np.array([0, len(r["u"])]),
                    r["y"],
                    r["valid"],
                    minv,
                    m0,
                    v0,
                    sigma2,
                    bcm.BConfig(forget=fz["forget"]),
                    "periodic",
                    np.random.default_rng(0),
                    block=L,
                    c_inflate=float(c),
                    reversible=True,
                )
                cov += [a["covered"] for a in rr["anchors"]]
            curves[str(L)].append([float(c), float(np.mean(cov)), len(cov)])
            if np.mean(cov) >= 0.90:
                chosen = float(c)
                break
        c_l[str(L)] = chosen
    frozen = dict(m0=m0, v0=v0, sigma2=sigma2, c_L=c_l, region_estimates=np.array(est))
    with open(out / "frozen2.pkl", "wb") as fh:
        pickle.dump(frozen, fh, protocol=5)
    summary = dict(
        read_log=log,
        prior_gain_mean=m0,
        prior_gain_sd=np.sqrt(v0),
        region_estimates=np.array(est),
        sigma2=sigma2,
        c_L=c_l,
        calibration_curves=curves,
        gate2c_prior_mean_for_comparison=fz["m0"],
    )
    g.dump(out / "source2_summary.json", summary)
    hashes = {str(p.relative_to(out)): g.sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    g.dump(out / "freeze.json", dict(artifacts=hashes, config_sha256=g.sha(CFG)))
    return summary


# ----------------------------------------------------------------------------------- dev2B
ARMS: dict[str, dict[str, Any]] = {
    "Fixed-A2": dict(rule="none", mode="none"),
    "NoMem": dict(mode="none"),
    "CarryAll": dict(mode="carry_all"),
    "Selective-A2": dict(mode="selective"),
    "Selective-G2C": dict(mode="g2c"),
    "RandomMem": dict(mode="random"),
    "NoVerify": dict(mode="selective", verify=False),
    "Selective-decay1": dict(mode="selective", half_life=1.0),
    "Selective-decayInf": dict(mode="selective", half_life=float("inf")),
    **{f"NoMem_L{L}": dict(mode="none", block=L) for L in (1, 5, 50)},
    **{f"Selective-A2_L{L}": dict(mode="selective", block=L) for L in (1, 5, 50)},
}


def verify2(cfg: dict[str, Any]) -> Path:
    fz = cfg.get("source2_freeze") or {}
    if not fz:
        raise PermissionError("no committed amendment-2 source freeze")
    path = REPO / fz["path"]
    if g.sha(path / "freeze.json") != fz["freeze_sha256"]:
        raise ValueError("source2 freeze hash mismatch")
    for name, h in json.loads((path / "freeze.json").read_text())["artifacts"].items():
        if g.sha(path / name) != h:
            raise ValueError(f"source2 artifact mismatch: {name}")
    return path


def windows(
    v: dict[str, Any], pred: np.ndarray, u: np.ndarray, gain: np.ndarray, minv: np.ndarray
) -> dict[str, np.ndarray]:
    y, m = v["s"].labels.kinematics, v["s"].labels.eval_mask
    util, applied = [], []
    for a in range(g.SCORE_FROM, len(y) - 49, 50):
        w = slice(a, a + 50)
        if m[w].sum() < 25:
            continue
        util.append(
            float(np.mean(g.loss_rows(y[w][m[w]], u[w][m[w]], minv) - g.loss_rows(y[w][m[w]], pred[w][m[w]], minv)))
        )
        applied.append(bool(np.mean(np.abs(gain[w] - 1)) > 0.05))
    return dict(util=np.array(util), applied=np.array(applied))


def run_sequence(
    order: list[str],
    sessions: dict[str, Any],
    fz: dict[str, Any],
    fz2: dict[str, Any],
    cfg: dict[str, Any],
    distort: dict[str, float],
    shift: dict[str, bool],
    seed: int,
) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    stores: dict[str, list[bcm.Evidence]] = {a: [] for a in ARMS}
    ref: dict[str, dict[str, np.ndarray]] = {}
    for arm in ["NoMem"] + [a for a in ARMS if a != "NoMem"]:
        spec = ARMS[arm]
        mode, L = spec["mode"], spec.get("block", 25)
        for j, sid in enumerate(order):
            v = sessions[sid]
            sh = bool(shift.get(sid))
            u = (v["u_shift"] if sh else v["u"]) * distort.get(sid, 1.0)
            sm = v["sm_shift"] if sh else v["sm"]
            cell = v["cell_shift"] if sh else v["cell"]
            bc = bcm.BConfig(
                forget=fz["forget"], min_verify=cfg["B"]["min_verify"] if spec.get("verify", True) else 10**9
            )
            rng = np.random.default_rng(seed * 1000 + j)
            key = bcm.session_key(sm, fz["final"]["mean"], fz["final"]["std"], fz["final"]["pcs"], 1500)
            mem: dict[str, Any] = {}

            def retrieve(st: bcm.BState, t: int, key=key, mode=mode, arm=arm, rng=rng, spec=spec, mem=mem) -> None:
                if mode == "g2c":
                    prec, num, susp, rec = bcm.pooled_memory(
                        stores[arm], key, fz["h_b"], bcm.BConfig(), "selective", rng
                    )
                    bcm.apply_memory(st, fz2["m0"], fz2["v0"], prec, num, susp)
                else:
                    prec, num, stats, rec = bcm.pooled_memory_a2(
                        stores[arm],
                        key,
                        fz["h_b"],
                        bcm.BConfig(),
                        mode,
                        rng,
                        spec.get("half_life", cfg["B"]["memory_half_life_sessions"]),
                    )
                    bcm.apply_memory_a2(st, fz2["m0"], fz2["v0"], prec, num, stats)
                mem.update(rec)

            rule = spec.get("rule", "periodic")
            r = bcm.session_B(
                u,
                cell,
                v["edges"],
                v["s"].labels.kinematics,
                v["s"].labels.eval_mask,
                fz["minv"],
                fz2["m0"],
                fz2["v0"],
                fz2["sigma2"],
                bc,
                rule,
                rng,
                retrieve=retrieve if mode != "none" else None,
                learn=rule != "none",
                block=L,
                c_inflate=fz2["c_L"][str(L)],
                reversible=mode != "g2c",
            )
            st = r["state"]
            stores[arm].append(
                bcm.Evidence(st.ev.prec.copy(), st.ev.num.copy(), st.ev.harmful.copy(), key, st.stats.copy())
            )
            wnd = windows(v, r["pred"], u, r["gain"], fz["minv"])
            if arm == "NoMem":
                ref[f"{j}"] = wnd
            base = ref[f"{j}"]
            met = g.session_metrics(v, r["pred"], u, fz)
            y, msk = v["s"].labels.kinematics, v["s"].labels.eval_mask
            g_star = g.oracle_gain(v, u, fz, cell)
            occ = np.bincount(cell[msk], minlength=5) / msk.sum()
            curve = {}
            for k in KS:
                mk = [mm for n_, mm in r["trajectory"] if n_ <= k][-1]
                curve[str(k)] = float(occ @ np.abs(np.clip(mk, 0, 2) - g_star))
            ut, ap = wnd["util"], wnd["applied"]
            nn = ap & (np.abs(ut) > 0.02)
            reinstated = []
            for c in range(5):
                stat = [a["status_after"] for a in r["anchors"] if a["cell"] == c]
                if -1 in stat and stat.index(-1) < len(stat) - 1 and stat[-1] != -1:
                    reinstated.append(c)
            sc = msk & (np.arange(len(y)) >= g.SCORE_FROM)
            rows[arm].append(
                dict(
                    session=sid,
                    position=j,
                    distort=distort.get(sid, 1.0),
                    shift=sh,
                    queries=len(r["queries"]),
                    labelled_bins=int(sum(a["bins"] for a in r["anchors"])),
                    memory=mem,
                    coverage=float(ap.mean()),
                    decision_precision=float(np.mean(ut[nn] > 0.02)) if nn.any() else None,
                    beneficial_retained=float(np.mean(ut[base["util"] > 0.02] > 0.02))
                    if (base["util"] > 0.02).any()
                    else None,
                    harmful_prevented=float(np.mean(ut[base["util"] < -0.02] >= -0.02))
                    if (base["util"] < -0.02).any()
                    else None,
                    cumulative_error=float(
                        np.sum(g.loss_rows(y[sc], r["pred"][sc], fz["minv"]))
                        - np.sum(g.loss_rows(y[sc], u[sc], fz["minv"]))
                    ),
                    anchor_coverage=float(np.mean([a["covered"] for a in r["anchors"]])) if r["anchors"] else None,
                    error_curve=curve,
                    reinstated_cells=reinstated,
                    final_gain=np.clip(st.m, 0, 2),
                    oracle_gain=g_star,
                    **met,
                )
            )
    return rows


def stage_dev2B(out: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    if [p for p in RESULTS.glob("*_dev2B") if p != out]:
        raise PermissionError("amendment-2 development run already attempted; stop for review")
    fz = base_freeze()
    with open(verify2(cfg) / "frozen2.pkl", "rb") as fh:
        fz2 = pickle.load(fh)
    log: list[dict[str, Any]] = []
    ss = read(list(STAGES["dev2B"]), "dev2B", log)
    rng = np.random.default_rng(5)
    sessions = {}
    for s in ss:
        t = neural_trace(s.stream.spikes, fz["final"])
        v = dict(
            s=s,
            u=t["u"],
            cell=g.cells_of(t["pm"], fz["cell_edges"]),
            sm=smooth(s.stream.spikes, FC),
            edges=g.edges_of(s.session_id),
        )
        x = s.stream.spikes.astype(float).copy()
        ch = rng.choice(x.shape[1], int(0.3 * x.shape[1]), replace=False)
        x[:, ch] += rng.poisson(0.6, (len(x), len(ch)))
        ts = neural_trace(x, fz["final"])
        v.update(sm_shift=smooth(x, FC), u_shift=ts["u"], cell_shift=g.cells_of(ts["pm"], fz["cell_edges"]))
        sessions[s.session_id] = v
    chron = ["S2", "S3", "S4", "S5"]
    scen = {
        "natural_chronological": (chron, {}, {}),
        "contradiction_S4_output_x0.5": (chron, {"S4": 0.5}, {}),
        "context_change_S5_neural_shift": (chron, {}, {"S5": True}),
    }
    res: dict[str, Any] = {
        "scenarios": {k: run_sequence(o, sessions, fz, fz2, cfg, d, sh, 0) for k, (o, d, sh) in scen.items()}
    }
    res["permutations"] = {
        "-".join(p): run_sequence(list(p), sessions, fz, fz2, cfg, {}, {}, 1 + i)
        for i, p in enumerate(itertools.permutations(chron))
    }
    t0 = time.perf_counter()
    v = sessions["S2"]
    for _ in range(20):
        _ = fz2["m0"][v["cell"]][:, None] * v["u"]
    res["latency_classB_deployed_per_bin_us"] = (time.perf_counter() - t0) / 20 / len(v["u"]) * 1e6
    res["criteria"] = criteria(res)
    g.dump(out / "A2_rows.json", res)
    g.dump(out / "read_log.json", log)
    return res["criteria"]


def by_pos(res: dict[str, Any], arm: str, key: str, pos: tuple[int, ...]) -> float:
    vals = [
        r[key]
        for rows in res["permutations"].values()
        for r in rows[arm]
        if r["position"] in pos and r[key] is not None
    ]
    return float(np.mean(vals)) if vals else float("nan")


def curve_pos(res: dict[str, Any], arm: str, k: int, pos: tuple[int, ...]) -> float:
    return float(
        np.mean(
            [
                r["error_curve"][str(k)]
                for rows in res["permutations"].values()
                for r in rows[arm]
                if r["position"] in pos
            ]
        )
    )


def criteria(res: dict[str, Any]) -> dict[str, Any]:
    p234, p34 = (1, 2, 3), (2, 3)
    sel, nm = "Selective-A2", "NoMem"
    diff = [
        np.mean([r["delta_r2"] for r in rows[sel] if r["position"] in p234])
        - np.mean([r["delta_r2"] for r in rows[nm] if r["position"] in p234])
        for rows in res["permutations"].values()
    ]
    d1v = dict(
        sel=by_pos(res, sel, "delta_r2", p234),
        nomem=by_pos(res, nm, "delta_r2", p234),
        orders_sel_better=int(np.sum(np.array(diff) > 0)),
        orders=len(diff),
        sign_test_p=float(binomtest(int(np.sum(np.array(diff) > 0)), len(diff)).pvalue),
    )
    d2v = dict(
        harm_sel=by_pos(res, sel, "harmful_share", p34),
        harm_nomem=by_pos(res, nm, "harmful_share", p34),
        cov_sel=by_pos(res, sel, "coverage", p34),
        cov_nomem=by_pos(res, nm, "coverage", p34),
        beneficial_retained=by_pos(res, sel, "beneficial_retained", p34),
        harmful_prevented=by_pos(res, sel, "harmful_prevented", p34),
        decision_precision_sel=by_pos(res, sel, "decision_precision", p34),
        decision_precision_nomem=by_pos(res, nm, "decision_precision", p34),
    )
    con = res["scenarios"]["contradiction_S4_output_x0.5"]
    s4 = {a: [r for r in con[a] if r["session"] == "S4"][0]["delta_r2"] for a in (sel, nm, "Selective-G2C")}
    reinst = sum(len(r["reinstated_cells"]) for sc in res["scenarios"].values() for r in sc[sel]) + sum(
        len(r["reinstated_cells"]) for rows in res["permutations"].values() for r in rows[sel]
    )
    agg = {f"L{L}": curve_pos(res, "NoMem" if L == 25 else f"NoMem_L{L}", 10, (0, 1, 2, 3)) for L in LS}
    steps = [agg[f"L{a}"] > agg[f"L{b}"] for a, b in zip(LS[:-1], LS[1:], strict=True)]
    nat = res["scenarios"]["natural_chronological"]
    cov5 = {a: [r["anchor_coverage"] for r in nat[a]] for a in (sel, nm)}
    rnd = dict(
        harm_random=by_pos(res, "RandomMem", "harmful_share", p234),
        harm_nomem=by_pos(res, nm, "harmful_share", p234),
        dr2_random=by_pos(res, "RandomMem", "delta_r2", p234),
        dr2_nomem=by_pos(res, nm, "delta_r2", p234),
    )
    d7v = dict(
        sel_err10=curve_pos(res, sel, 10, p34),
        nomem_err10=curve_pos(res, nm, 10, p34),
        nomem_err40=curve_pos(res, nm, 40, p34),
        sel_err0=curve_pos(res, sel, 0, p34),
        nomem_err0=curve_pos(res, nm, 0, p34),
    )
    return dict(
        D1=dict(values=d1v, passed=bool(d1v["sel"] > 0 and d1v["sel"] > d1v["nomem"])),
        D2=dict(
            values=d2v,
            passed=bool(
                d2v["harm_sel"] <= 0.5 * d2v["harm_nomem"]
                and d2v["cov_sel"] >= 0.5 * d2v["cov_nomem"]
                and d2v["beneficial_retained"] >= 0.7
            ),
        ),
        D3=dict(
            values=dict(s4_delta_r2=s4, reinstated_cells_total=reinst),
            passed=bool(s4[sel] >= s4[nm] - 0.01 and reinst > 0),
        ),
        D4=dict(
            values=dict(
                nomem_error_after10=agg,
                decreasing_steps=steps,
                note="protocol text says 3 of 4 steps; with four block lengths there are three steps, so all three are required",
            ),
            passed=bool(all(steps)),
        ),
        D5=dict(values=cov5, passed=bool(all(x is not None and 0.85 <= x <= 0.95 for v in cov5.values() for x in v))),
        D6=dict(
            values=rnd,
            passed=bool(not (rnd["harm_random"] < rnd["harm_nomem"] or rnd["dr2_random"] > rnd["dr2_nomem"])),
        ),
        D7=dict(
            values=d7v, passed=bool(d7v["sel_err10"] < d7v["nomem_err10"] and d7v["sel_err10"] <= d7v["nomem_err40"])
        ),
        D8=dict(values=dict(classB_deployed_per_bin_us=res["latency_classB_deployed_per_bin_us"]), passed=True),
        decay_ablation={
            a: dict(
                dr2=by_pos(res, a, "delta_r2", p234),
                harm=by_pos(res, a, "harmful_share", p234),
                cov=by_pos(res, a, "coverage", p234),
            )
            for a in (
                "Selective-A2",
                "Selective-decay1",
                "Selective-decayInf",
                "CarryAll",
                "Selective-G2C",
                "NoVerify",
                "Fixed-A2",
            )
        },
    )


def main() -> None:
    stage = sys.argv[1]
    if stage not in STAGES:
        raise SystemExit("usage: gate2c_a2 source2|dev2B")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(var) != "1":
            raise SystemExit(f"set {var}=1")
    cfg = json.loads(CFG.read_text())
    git = git_state(REPO)
    if git["dirty"]:
        raise SystemExit(f"clean tree required: {git['dirty_paths']}")
    out = RESULTS / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{stage}"
    out.mkdir(parents=True)
    g.dump(out / "environment.json", dict(git=git, environment=environment(), config_sha256=g.sha(CFG), argv=sys.argv))
    used = resource.getrusage(resource.RUSAGE_SELF)
    resource.setrlimit(resource.RLIMIT_CPU, (int(used.ru_utime + used.ru_stime + cfg["budget"]["cpu_seconds"]),) * 2)
    warnings.simplefilter("error", RuntimeWarning)
    status: dict[str, Any] = dict(stage=stage, started_utc=datetime.now(UTC).isoformat())
    t0, w0 = g.cpu(), time.monotonic()
    try:
        res = stage_source2(out, cfg) if stage == "source2" else stage_dev2B(out, cfg)
        status.update(status="completed", summary=res if stage == "dev2B" else "see source2_summary.json")
    except BaseException as exc:
        status.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        status["finished_utc"] = datetime.now(UTC).isoformat()
        g.dump(out / "status.json", status)
        g.dump(out / "resources.json", dict(cpu_seconds=g.cpu() - t0, wall_seconds=time.monotonic() - w0))
    print(json.dumps(status.get("summary"), default=str)[:3000])


if __name__ == "__main__":
    main()
