"""Execute approved C0/C1 and F0 only. Configuration and input hashes must be committed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from neuroshift.correction import GainTable
from neuroshift.data.falcon_h1 import load_h1_file, parse_h1_filename
from neuroshift.data.types import Session, concat_sessions
from neuroshift.decoders.linear import fit_linear, ridge_solve, train_mask
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, features_from_smoothed, smooth
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json
from neuroshift.v2.headroom import (
    Features,
    fit_model,
    gaussian_score,
    kalman_predict,
    neural_prediction,
    prepare,
    reparameterise,
    ridge,
)

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs/v2/gate1.json"
MANIFEST = REPO / "configs/v2/gate1_data_manifest.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cpu() -> float:
    a = resource.getrusage(resource.RUSAGE_SELF)
    b = resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


class Budget:
    def __init__(self, out: Path, cfg: dict[str, Any]):
        self.start = cpu()
        self.out = out
        self.limit = cfg["budget"]
        self.previous_cpu = sum(json.loads(p.read_text())["cpu_seconds"] for p in out.parent.glob("*/resources.json"))
        self.remaining = self.limit["cpu_seconds"] - self.previous_cpu - 120
        if self.remaining <= 0:
            raise RuntimeError("cumulative Gate 1 CPU budget exhausted")
        self.wall = time.monotonic()
        # Process CPU time includes all numerical threads. Child processes are not used for fits.
        used = resource.getrusage(resource.RUSAGE_SELF)
        soft = int(used.ru_utime + used.ru_stime + self.remaining)

        def stop_on_cpu(_signal: int, _frame: Any) -> None:
            raise RuntimeError("CPU limit reached; preserve the failed run")

        signal.signal(signal.SIGXCPU, stop_on_cpu)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 2))

    def check(self) -> None:
        usage = self.record()
        if usage["cpu_seconds"] >= self.remaining or usage["artifact_bytes"] >= self.limit["scratch_bytes"]:
            raise RuntimeError("Gate 1 resource budget exhausted; stop without adding candidates")

    def record(self) -> dict[str, Any]:
        return {
            "cpu_seconds": cpu() - self.start,
            "wall_seconds": time.monotonic() - self.wall,
            "artifact_bytes": sum(p.stat().st_size for p in self.out.parent.rglob("*") if p.is_file()),
            "previous_runs_cpu_seconds": self.previous_cpu,
            "reserved_engineering_cpu_seconds": 120,
            "limit": self.limit,
        }


def load_allowed(ids: list[str], meta: dict[str, Any], read_log: list[dict[str, Any]]) -> list[Session]:
    if not set(ids) <= set(meta["session_bins"]) or any(int(s[1:]) > 5 for s in ids):
        raise PermissionError("forbidden session")
    out = []
    for sid in ids:
        parts = []
        for record in sorted([r for r in meta["files"] if r["session"] == sid], key=lambda r: r["part"]):
            # DANDI can be nested below an extraction directory. Match only an
            # allowlisted basename; never enumerate or load another split.
            matches = list((REPO / "data/raw/000954").rglob(record["file"]))
            if len(matches) != 1:
                raise FileNotFoundError(f"expected one allowlisted file: {record['file']}")
            path = matches[0]
            split, found, _ = parse_h1_filename(path)
            if split != "held_in_calib" or found != sid:
                raise PermissionError("input allowlist mismatch")
            if sha(path) != record["sha256"]:
                raise ValueError("data hash mismatch")
            parts.append(load_h1_file(path))
            read_log.append({"session": sid, "file": record["file"], "sha256": record["sha256"], "split": split})
        sess = concat_sessions(parts, sid)
        if sess.stream.n_bins != meta["session_bins"][sid]:
            raise ValueError("bin manifest mismatch")
        out.append(sess)
    return out


def cat_features(fs: list[Features]) -> Features:
    return Features(
        *(
            np.concatenate([getattr(f, k) for f in fs])
            for k in ("static", "adaptive", "smoothed", "latent", "latent_lags")
        )
    )


def mask_for(s: Session, hist: int) -> np.ndarray:
    return train_mask(s) & (np.arange(s.stream.n_bins) >= hist)


def r2(y: np.ndarray, p: np.ndarray, m: np.ndarray) -> float:
    return float(r2_score(y[m], p[m], multioutput="variance_weighted")) if m.sum() >= 2 else float("nan")


def source_bundle(
    train: list[Session],
    fc: FeatureConfig,
    cfg: dict[str, Any],
    choice: dict[str, Any] | None = None,
    design: Session | None = None,
) -> dict[str, Any]:
    dec = fit_linear(train, fc, cfg["frozen_ridge_alpha"])
    sm = [smooth(s.stream.spikes, fc) for s in train]
    z = np.concatenate([(x - dec.norm.mean) / dec.norm.std for x in sm])
    _, v = np.linalg.eigh(z.T @ z)
    pcs = v[:, -cfg["latent_dimension"] :][:, ::-1]
    fs = [prepare(s.stream.spikes, dec, pcs) for s in train]
    f = cat_features(fs)
    y = np.concatenate([s.labels.kinematics for s in train])
    mask = np.concatenate([mask_for(s, fc.history_bins) for s in train])
    ym, ys = y[mask].mean(0), np.maximum(y[mask].std(0), 1e-8)
    # Source-only capacity controls use frozen source coordinates, not target statistics.
    source_f = Features(
        f.static,
        f.static,
        f.smoothed,
        f.static[:, : len(dec.norm.mean)] @ pcs,
        np.concatenate(
            [f.static[:, i * len(dec.norm.mean) : (i + 1) * len(dec.norm.mean)] @ pcs for i in range(fc.n_lags)], 1
        ),
    )
    idx = np.flatnonzero(mask)
    candidates = []
    if choice is None:
        assert design is not None
        fd = prepare(design.stream.spikes, dec, pcs)
        valid = design.labels.eval_mask & (np.arange(design.stream.n_bins) >= fc.history_bins)
        choices: dict[str, Any] = {}
        for family in ("representation", "kalman", "latent"):
            best = None
            for lam in cfg["lambdas"]:
                for rank in cfg["reduced_rank_candidates"] if family == "representation" else [7]:
                    if family == "latent":
                        w, b = ridge(source_f.latent_lags[idx], (y[idx] - ym) / ys, lam)
                        pred = (
                            np.concatenate(
                                [
                                    fd.static[:, i * len(dec.norm.mean) : (i + 1) * len(dec.norm.mean)] @ pcs
                                    for i in range(fc.n_lags)
                                ],
                                1,
                            )
                            @ w
                            + b
                        ) * ys + ym
                    else:
                        model = fit_model(
                            family,
                            source_f,
                            y,
                            idx,
                            lam,
                            dec,
                            ym,
                            ys,
                            (np.zeros((fc.n_lags * pcs.shape[1], 7)), np.zeros(7)),
                            rank,
                        )
                        if family == "kalman":
                            pred = kalman_predict(fd.static[:, : len(dec.norm.mean)] @ pcs, model.params) * ys + ym
                        else:
                            pred = (fd.static @ model.params["w"] + model.params["b"]) * ys + ym
                    score = r2(design.labels.kinematics, pred, valid)
                    row = {"family": family, "lambda": lam, "rank": rank, "S3_r2": score}
                    candidates.append(row)
                    if best is None or score > best["S3_r2"]:
                        best = row
            assert best is not None
            choices[family] = best
        choice = choices
    assert choice is not None
    models = {}
    for family in ("representation", "kalman"):
        entry = choice[family]
        models[family] = fit_model(
            family,
            source_f,
            y,
            idx,
            entry["lambda"],
            dec,
            ym,
            ys,
            (np.zeros((fc.n_lags * pcs.shape[1], 7)), np.zeros(7)),
            entry["rank"],
        )
    lw, lb = ridge(source_f.latent_lags[idx], (y[idx] - ym) / ys, choice["latent"]["lambda"])
    latent_readout = (lw * ys, lb * ys + ym)
    # Five fixed movement-probability bins, fitted on source data only. OOF U avoids readout resubstitution.
    move = np.concatenate([~np.all(np.abs(s.labels.kinematics) < 1e-3, axis=1) for s in train])
    valid = np.concatenate([s.labels.eval_mask for s in train])
    rng = np.random.default_rng(0)
    ii = rng.choice(np.flatnonzero(valid), min(40000, int(valid.sum())), replace=False)
    clf = LogisticRegression(C=0.01, max_iter=500).fit(f.static[ii], move[ii])
    probs = clf.predict_proba(f.static)[:, 1]
    oof = []
    for k, s in enumerate(train):
        d = fit_linear([t for j, t in enumerate(train) if j != k], fc, cfg["frozen_ridge_alpha"])
        ff = prepare(s.stream.spikes, d, np.eye(len(d.norm.mean), 1))
        oof.append(ff.adaptive @ d.w + d.b)
    gain = GainTable.fit(np.concatenate(oof), y, probs, valid)
    return {
        "dec": dec,
        "pcs": pcs,
        "ym": ym,
        "ys": ys,
        "models": models,
        "latent_readout": latent_readout,
        "choice": choice,
        "selection_rows": candidates,
        "gain": gain,
        "move": clf,
        "source_sessions": [s.session_id for s in train],
    }


def save_source(out: Path, name: str, bundle: dict[str, Any]) -> None:
    dec = bundle["dec"]
    arrays: dict[str, Any] = {
        "w": dec.w,
        "b": dec.b,
        "mean": dec.norm.mean,
        "std": dec.norm.std,
        "pcs": bundle["pcs"],
        "output_mean": bundle["ym"],
        "output_std": bundle["ys"],
        "latent_w": bundle["latent_readout"][0],
        "latent_b": bundle["latent_readout"][1],
        "gain_edges": bundle["gain"].edges,
        "gains": bundle["gain"].gains,
        "movement_w": bundle["move"].coef_,
        "movement_b": bundle["move"].intercept_,
    }
    for family, model in bundle["models"].items():
        for key, value in model.params.items():
            arrays[family + "_" + key] = value
    np.savez_compressed(out / (name + ".npz"), **arrays)


def baselines(f: Features, b: dict[str, Any]) -> dict[str, np.ndarray]:
    dec = b["dec"]
    lw, lb = b["latent_readout"]
    pm = b["move"].predict_proba(f.static)[:, 1]
    u = f.adaptive @ dec.w + dec.b
    c = len(dec.norm.mean)
    latent_static = np.concatenate([f.static[:, i * c : (i + 1) * c] @ b["pcs"] for i in range(dec.cfg.n_lags)], 1)
    rep = b["models"]["representation"].params
    kal = b["models"]["kalman"].params
    return {
        "zero": np.zeros_like(u),
        "source_mean": np.broadcast_to(b["ym"], u.shape).copy(),
        "ridge_static": f.static @ dec.w + dec.b,
        "U": u,
        "output_gain_U": u * b["gain"](pm)[:, None],
        "latent_PCA10_static": latent_static @ lw + lb,
        "latent_PCA10_U": f.latent_lags @ lw + lb,
        "reduced_rank_static": (f.static @ rep["w"] + rep["b"]) * b["ys"] + b["ym"],
        "kalman_static": kalman_predict(f.static[:, :c] @ b["pcs"], kal) * b["ys"] + b["ym"],
        "kalman_U": kalman_predict(f.latent, kal) * b["ys"] + b["ym"],
    }


def inner_select(
    family: str, f: Features, y: np.ndarray, cal: np.ndarray, b: dict[str, Any], cfg: dict[str, Any], budget: Budget
) -> tuple[float | None, list[dict[str, Any]]]:
    n = len(y)
    edges = np.linspace(0, n, 4).astype(int)
    grid = [-1.0, *cfg["lambdas"]] if family == "readout" else cfg["lambdas"]
    scores: dict[float, list[float]] = {lam: [] for lam in grid}
    details = []
    # Split the available calibration interval, not the full assessment stream for prefixes.
    indices = np.flatnonzero(cal)
    if not len(indices):
        return None, [{"reason": "no calibration labels"}]
    edges = np.linspace(indices.min(), indices.max() + 1, 4).astype(int)
    for fold, (a, z) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        tr = cal.copy()
        tr[max(0, a - 500) : min(n, z + 500)] = False
        va = cal & (np.arange(n) >= a) & (np.arange(n) < z)
        if tr.sum() < cfg["min_fit_bins"] or va.sum() < 20:
            details.append(
                {"inner_fold": fold, "status": "unavailable", "train_bins": int(tr.sum()), "valid_bins": int(va.sum())}
            )
            continue
        for lam in grid:
            budget.check()
            try:
                m = fit_model(
                    family,
                    f,
                    y,
                    np.flatnonzero(tr),
                    lam,
                    b["dec"],
                    b["ym"],
                    b["ys"],
                    b["latent_readout"],
                    b["choice"]["representation"]["rank"],
                )
                score = r2(y, m.predict(f, b["dec"], b["ym"], b["ys"]), va)
                scores[lam].append(score)
                details.append({"inner_fold": fold, "lambda": lam, "score": score, "status": "ok", "fit": m.details})
            except (ValueError, np.linalg.LinAlgError) as exc:
                details.append({"inner_fold": fold, "lambda": lam, "status": "failed", "error": str(exc)})
    valid = [lam for lam in scores if len(scores[lam]) >= cfg["min_inner_folds"] and np.isfinite(scores[lam]).all()]
    return (max(valid, key=lambda lam: np.mean(scores[lam])) if valid else None), details


def evaluate_session(
    s: Session, b: dict[str, Any], cfg: dict[str, Any], out: Path, budget: Budget
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    f = prepare(s.stream.spikes, b["dec"], b["pcs"])
    # Offline privileged calibration never estimates target normalisation from
    # evaluation-fold observations. All five classes use immutable source coordinates.
    c = len(b["dec"].norm.mean)
    privileged = Features(
        f.static,
        f.static,
        f.smoothed,
        f.static[:, :c] @ b["pcs"],
        np.concatenate([f.static[:, i * c : (i + 1) * c] @ b["pcs"] for i in range(b["dec"].cfg.n_lags)], 1),
    )
    base = baselines(f, b)
    y = s.labels.kinematics
    n = len(y)
    eligible = s.labels.eval_mask & (np.arange(n) >= b["dec"].cfg.history_bins)
    calbase = mask_for(s, b["dec"].cfg.history_bins)
    predictions: dict[str, np.ndarray] = {
        "labels": y,
        "eval_mask": s.labels.eval_mask,
        "eligible": eligible,
        "out_var": b["ys"] ** 2,
    }
    rows = []
    fits = []

    def add(method: str, mode: str, seconds: int, pred: np.ndarray | None, reason: str | None = None) -> None:
        m = eligible.copy()
        if mode == "prefix":
            m &= np.arange(n) >= 3000
        row: dict[str, Any] = {
            "session": s.session_id,
            "role": "design" if s.session_id == "S3" else "retrospective_assessment",
            "method": method,
            "mode": mode,
            "label_budget_s": seconds,
            "status": "ok" if pred is not None else "unavailable",
            "reason": reason,
            "n_eval": int(m.sum()),
        }
        if pred is not None:
            row["r2"] = r2(y, pred, m)
            row["delta_r2_U"] = row["r2"] - r2(y, base["U"], m)
            key = f"{mode}/{seconds}/{method}"
            predictions[key] = pred.astype(np.float32)
        rows.append(row)

    for mode in ("CV", "prefix"):
        for seconds in [0] if mode == "CV" else cfg["prefix_seconds"]:
            for name, p in base.items():
                add(name, mode, seconds, p)
    for family in cfg["privileged_families"]:
        # Five-block noncausal privileged cross-validation with exact evaluation coverage.
        pred = np.full_like(y, np.nan)
        complete = True
        for fold, (a, z) in enumerate(
            zip(np.linspace(0, n, 6).astype(int)[:-1], np.linspace(0, n, 6).astype(int)[1:], strict=True)
        ):
            cal = calbase.copy()
            cal[max(0, a - 500) : min(n, z + 500)] = False
            lam, inner = inner_select(family, privileged, y, cal, b, cfg, budget)
            record = {
                "session": s.session_id,
                "family": family,
                "mode": "CV",
                "outer_fold": fold,
                "bounds": [int(a), int(z)],
                "lambda": lam,
                "inner": inner,
            }
            if lam is None:
                complete = False
                record["status"] = "unavailable"
            else:
                budget.check()
                model = fit_model(
                    family,
                    privileged,
                    y,
                    np.flatnonzero(cal),
                    lam,
                    b["dec"],
                    b["ym"],
                    b["ys"],
                    b["latent_readout"],
                    b["choice"]["representation"]["rank"],
                    tuple(cfg["rotation_optimiser"]["final_starts"]) if family == "rotation" else (0,),
                )
                pred[a:z] = model.predict(privileged, b["dec"], b["ym"], b["ys"])[a:z]
                record["status"] = "ok"
                record["fit"] = model.details
                record["fold_r2"] = r2(y[a:z], pred[a:z], eligible[a:z])
            if record["status"] == "ok":
                np.savez_compressed(
                    out / f"{s.session_id}_{family}_CV_{fold}_model.npz", **dict[str, Any](model.params)
                )
            fits.append(record)
            write_json(out / "fits_partial.json", fits)
        add(
            "privileged_" + family,
            "CV",
            0,
            pred if complete else None,
            None if complete else "one or more outer folds unavailable",
        )
        for seconds in cfg["prefix_seconds"]:
            cal = calbase & (np.arange(n) < round(seconds / 0.02))
            lam, inner = inner_select(family, privileged, y, cal, b, cfg, budget)
            record = {
                "session": s.session_id,
                "family": family,
                "mode": "prefix",
                "label_budget_s": seconds,
                "lambda": lam,
                "inner": inner,
            }
            if lam is None:
                add(
                    "privileged_" + family,
                    "prefix",
                    seconds,
                    None,
                    "insufficient inner folds after the committed 10-second embargo",
                )
                record["status"] = "unavailable"
            else:
                model = fit_model(
                    family,
                    privileged,
                    y,
                    np.flatnonzero(cal),
                    lam,
                    b["dec"],
                    b["ym"],
                    b["ys"],
                    b["latent_readout"],
                    b["choice"]["representation"]["rank"],
                    tuple(cfg["rotation_optimiser"]["final_starts"]) if family == "rotation" else (0,),
                )
                add("privileged_" + family, "prefix", seconds, model.predict(privileged, b["dec"], b["ym"], b["ys"]))
                record["status"] = "ok"
                record["fit"] = model.details
            if record["status"] == "ok":
                np.savez_compressed(
                    out / f"{s.session_id}_{family}_prefix_{seconds}_model.npz", **dict[str, Any](model.params)
                )
            fits.append(record)
        np.savez_compressed(out / f"{s.session_id}_predictions_partial.npz", **dict[str, Any](predictions))
        write_json(out / f"{s.session_id}_rows_partial.json", rows)
        write_json(out / f"{s.session_id}_fits_partial.json", fits)
        print(s.session_id, family, "finished", flush=True)
        budget.check()
    for seconds in cfg["prefix_seconds"]:
        ix = np.flatnonzero(calbase & (np.arange(n) < round(seconds / 0.02)))
        for refit, name in ((False, "fewshot_fixed_norm"), (True, "fewshot_coordinate_norm")):
            norm = NormParams.fit(f.smoothed[: round(seconds / 0.02)]) if refit else b["dec"].norm
            x = features_from_smoothed(f.smoothed, norm, b["dec"].cfg)
            prior, _ = reparameterise(b["dec"], norm)
            w, bb = ridge_solve(x[ix], y[ix], cfg["frozen_ridge_alpha"], prior)
            add(name, "prefix", seconds, x @ w + bb)
    np.savez_compressed(out / f"{s.session_id}_predictions.npz", **dict[str, Any](predictions))
    write_json(out / f"{s.session_id}_rows.json", rows)
    write_json(out / f"{s.session_id}_fits.json", fits)
    return rows, fits


def f0(source: list[Session], targets: list[Session], meta: dict[str, Any], out: Path) -> dict[str, Any]:
    # These fits diagnose invariance only. No candidate ranking or behavioral-utility test is run.
    checks = []
    cfg = FeatureConfig(n_lags=1)
    for part, bch in enumerate(meta["channel_partitions"]):
        ach = np.array(sorted(set(range(176)) - set(bch)))
        bch = np.array(bch)
        aa = [smooth(s.stream.spikes[:, ach], cfg) for s in source]
        bb = [smooth(s.stream.spikes[:, bch], cfg) for s in source]
        norm = NormParams.fit(np.concatenate(aa))
        z = np.concatenate(bb)
        # Preserve individual session starts in a causal predictor.
        xp = np.concatenate([np.vstack([np.zeros((1, len(ach))), ((a - norm.mean) / norm.std)[:-1]]) for a in aa])
        w, b = ridge(xp, z, 0.01)
        var = np.maximum(np.mean((z - xp @ w - b) ** 2, 0), 1e-6)
        for s in targets:
            a = (smooth(s.stream.spikes[:, ach], cfg) - norm.mean) / norm.std
            observed = smooth(s.stream.spikes[:, bch], cfg)
            expected = neural_prediction(a, w, b)
            score = gaussian_score(observed, expected, var)
            # Different intentions/readouts on exactly the same observed neural trajectory.
            candidate = a[:, :7]
            rotated = -candidate
            scaled = 2 * candidate
            scores = [gaussian_score(observed, expected, var) for _ in (candidate, rotated, scaled)]
            error = float(max(np.max(np.abs(v - score)) for v in scores))
            cut = len(a) // 2
            changed = a.copy()
            changed[cut:] += 100
            causal = bool(np.array_equal(expected[:cut], neural_prediction(changed, w, b)[:cut]))
            checks.append(
                {
                    "session": s.session_id,
                    "partition": part,
                    "candidate_score_max_difference": error,
                    "future_neural_invariance": causal,
                    "pass": error == 0 and causal,
                    "n_neural_channels": len(ach),
                    "n_verifier_channels": len(bch),
                }
            )
    result = {
        "scope": "F0 invariance only; neural score is not interpreted as intention accuracy",
        "checks": checks,
        "all_checks_pass": all(c["pass"] for c in checks),
    }
    write_json(out / "f0.json", result)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIG)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    meta = json.loads(MANIFEST.read_text())
    state = git_state(REPO)
    if state["dirty"] or state["commit"] is None:
        raise RuntimeError("commit code, configuration and manifests before execution")
    if os.environ.get("NEUROSHIFT_ALLOW_HELDOUT"):
        raise PermissionError("held-out opt-in must be unset")
    out = new_run_dir(REPO / "results/v2/gate1", "C0_C1_F0")
    budget = Budget(out, cfg)
    read_log: list[dict[str, Any]] = []
    write_json(out / "config.json", cfg)
    write_json(out / "input_manifest.json", meta)
    write_json(
        out / "environment.json",
        {
            "env": environment(),
            "git": state,
            "config_sha256": sha(args.config),
            "manifest_sha256": sha(MANIFEST),
            "package_freeze": subprocess.run(
                [sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True, check=True
            ).stdout.splitlines(),
        },
    )
    rows = []
    fits = []
    try:
        with threadpool_limits(limits=1):
            fc = FeatureConfig(**cfg["features"])
            source = load_allowed(["S0", "S1", "S2", "S3"], meta, read_log)
            initial = source_bundle(source[:3], fc, cfg, design=source[3])
            save_source(out, "source_initial", initial)
            write_json(out / "source_selection.json", initial["selection_rows"])
            write_json(out / "source_frozen_choices.json", initial["choice"])
            r, ff = evaluate_session(source[3], initial, cfg, out, budget)
            rows += r
            fits += ff
            final = source_bundle(source, fc, cfg, choice=initial["choice"])
            save_source(out, "source_final", final)
            targets = []
            for sid in ("S4", "S5"):
                s = load_allowed([sid], meta, read_log)[0]
                targets.append(s)
                r, ff = evaluate_session(s, final, cfg, out, budget)
                rows += r
                fits += ff
                write_json(out / "rows.json", rows)
                write_json(out / "fits.json", fits)
                write_json(out / "resources.json", budget.record())
            f0(source, targets, meta, out)
            tests = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "tests/v2",
                    "-q",
                    "-W",
                    "error::RuntimeWarning",
                    "--junitxml",
                    str(out / "f0_tests.xml"),
                ],
                cwd=REPO,
                text=True,
                capture_output=True,
            )
            (out / "f0_tests.log").write_text(tests.stdout + tests.stderr)
            if tests.returncode:
                raise RuntimeError("F0 synthetic invariance/leakage tests failed")
            write_json(out / "status.json", {"status": "completed", "C2_F1_F2_F3_executed": False})
    except BaseException as exc:
        write_json(out / "status.json", {"status": "failed", "error": str(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        write_json(out / "read_log.json", read_log)
        write_json(out / "resources.json", budget.record())
        print(out, flush=True)


if __name__ == "__main__":
    main()
