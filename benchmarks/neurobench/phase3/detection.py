"""Phase 3: why error detection fails, and what information restores it.

    python -m benchmarks.neurobench.phase3.detection

Design folds k=1..3 (whole S1-S3); validation folds k=4,5 (S4, S5 from bin 5,000).
Meta-detectors are trained on design windows only. Validation is evaluated once.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmarks.neurobench.baselines import oracle_pooled_predictions
from benchmarks.neurobench.phase2.compare import ALPHA, CFG
from benchmarks.neurobench.phase2.root_cause import REPO, load
from neuroshift.data.types import NeuralStream, Session, SessionLabels
from neuroshift.decoders.linear import fit_linear
from neuroshift.detection.features import FEATURE_NAMES, DetectorReference, window_features
from neuroshift.policy.phase2 import RunningNorm, replay_policy
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

W = 50
DESIGN, VALID = [1, 2, 3], [4, 5]
VALID_START = 5000
E_ABS_THR, E_CORR_THR = 0.800638, 0.0767096
FAMILIES = {
    "output": ["pred_energy", "pred_peak", "pred_jump", "ar_residual"],
    "ensemble": ["ens_disagreement"],
    "latent_shift": ["latent_mahal", "recon_error", "dyn_residual", "pop_rate", "pop_rate_sd", "cusum_recon"],
    "movement": ["p_move"],
}


def tail(s: Session, start: int) -> Session:
    return Session(
        NeuralStream(
            s.session_id,
            s.stream.spikes[start:],
            s.stream.bin_s,
            None if s.stream.trial_change is None else s.stream.trial_change[start:],
            s.stream.provenance,
        ),
        SessionLabels(s.session_id, s.labels.kinematics[start:], s.labels.eval_mask[start:]),
        s.split,
        s.source_files,
    )


def werr(pred, sess, ov, n_win):
    e = np.full(n_win, np.nan)
    en = np.full(n_win, np.nan)
    for k in range(n_win):
        a, b = k * W, min((k + 1) * W, len(pred))
        m = sess.labels.eval_mask[a:b]
        if m.mean() >= 0.5:
            y = sess.labels.kinematics[a:b][m]
            e[k] = float(np.mean((y - pred[a:b][m]) ** 2 / ov))
            en[k] = float(np.mean(y**2 / ov))
    return e, en


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def fold_data(held: list[Session], k: int, start: int) -> dict[str, Any]:
    train = held[:k]
    full = held[k]
    test = tail(full, start) if start else full
    dec = fit_linear(train, CFG, ALPHA)
    ref = DetectorReference.build(train, dec)
    F = window_features(test.stream.spikes, dec, ref, W)
    n_win = len(F)
    ov = ref.out_var
    p_s = dec.predict_smoothed(
        __import__("neuroshift.preprocessing.causal", fromlist=["smooth"]).smooth(test.stream.spikes, CFG)
    )
    e_s, energy = werr(p_s, test, ov, n_win)
    p_u = replay_policy(test.stream, dec, RunningNorm(), W).predictions
    e_u, _ = werr(p_u, test, ov, n_win)
    F_u = window_features(test.stream.spikes, dec, ref, W, preds=p_u)
    p_ref = oracle_pooled_predictions(test, train, dec, ALPHA)
    e_r, _ = werr(p_ref, test, ov, n_win)
    return {
        "session": full.session_id,
        "F": F,
        "F_u": F_u,
        "e_s": e_s,
        "e_u": e_u,
        "energy": energy,
        "e_ref": e_r,
        "test": test,
        "dec": dec,
        "ref": ref,
    }


def targets(d: dict[str, Any], deployed: str = "static") -> dict[str, np.ndarray]:
    e = d["e_s"] if deployed == "static" else d["e_u"]
    rel = e / np.maximum(d["energy"], 1e-6)
    ok = np.isfinite(e)
    rq = np.nanquantile(rel[ok], 0.8)
    return {"E_abs": e > E_ABS_THR, "E_rel": rel > rq, "E_corr": (d["e_s"] - d["e_ref"]) > E_CORR_THR, "ok": ok}


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else float("nan")


def main() -> None:
    held, _ = load()
    out = new_run_dir(REPO / "results/phase3/detection", "detection")
    write_json(out / "environment.json", {"env": environment(), "git": git_state(REPO)})
    design = {k: fold_data(held, k, 0) for k in DESIGN}
    valid = {k: fold_data(held, k, VALID_START) for k in VALID}
    res: dict[str, Any] = {"features": FEATURE_NAMES}

    # 1. Single features and label-informed ceilings, design and validation.
    single: dict[str, Any] = {}
    for split, data in (("design", design), ("validation", valid)):
        for _k, d in data.items():
            t = targets(d)
            ok = t["ok"]
            row = {}
            for tn in ("E_abs", "E_rel", "E_corr"):
                y = t[tn][ok]
                row[tn] = {n: auc(y, d["F"][ok, i]) for i, n in enumerate(FEATURE_NAMES)}
                row[tn]["CEILING_true_energy"] = auc(y, d["energy"][ok])
            row["spearman_err_energy"] = float(
                np.corrcoef(np.argsort(np.argsort(d["e_s"][ok])), np.argsort(np.argsort(d["energy"][ok])))[0, 1]
            )
            row["event_rate_E_abs"] = float(t["E_abs"][ok].mean())
            single[f"{split}/{d['session']}"] = row
    res["single_features"] = single

    # 2. Learned detectors on design windows (LOSO within design for design estimates).
    def stack(data, keys, use_u=False):
        X, Y, G = [], {t: [] for t in ("E_abs", "E_rel", "E_corr")}, []
        for k in keys:
            d = data[k]
            t = targets(d, "U" if use_u else "static")
            ok = t["ok"]
            X.append((d["F_u"] if use_u else d["F"])[ok])
            for tn in Y:
                Y[tn].append(t[tn][ok])
            G.append(np.full(ok.sum(), k))
        return np.concatenate(X), {tn: np.concatenate(v) for tn, v in Y.items()}, np.concatenate(G)

    def model(kind):
        if kind == "logreg":
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)

    def cols(fams):
        return [FEATURE_NAMES.index(f) for fam in fams for f in FAMILIES[fam]]

    variants = {
        "all": list(FAMILIES),
        "output_only": ["output"],
        "ensemble_only": ["ensemble"],
        "latent_shift_only": ["latent_shift"],
        "movement_only": ["movement"],
        "all_but_movement": ["output", "ensemble", "latent_shift"],
    }
    learned: dict[str, Any] = {}
    Xd, Yd, Gd = stack(design, DESIGN)
    Xv, Yv, Gv = stack(valid, VALID)
    for deployed in ("static", "U"):
        if deployed == "U":
            Xd, Yd, Gd = stack(design, DESIGN, True)
            Xv, Yv, Gv = stack(valid, VALID, True)
        for tn in ("E_abs", "E_rel", "E_corr"):
            if deployed == "U" and tn == "E_corr":
                continue
            for vname, fams in variants.items():
                for kind in ("logreg", "gbm"):
                    if kind == "gbm" and vname != "all":
                        continue
                    c = cols(fams)
                    # design LOSO
                    loso = {}
                    for g in DESIGN:
                        tr, te = Gd != g, Gd == g
                        m = model(kind).fit(Xd[tr][:, c], Yd[tn][tr])
                        loso[str(g)] = auc(Yd[tn][te], m.predict_proba(Xd[te][:, c])[:, 1])
                    m = model(kind).fit(Xd[:, c], Yd[tn])
                    pv = m.predict_proba(Xv[:, c])[:, 1]
                    val = {}
                    for g in VALID:
                        sel = Gv == g
                        y = Yv[tn][sel]
                        fpr, tpr, _ = (
                            roc_curve(y, pv[sel])
                            if 0 < y.mean() < 1
                            else (np.array([np.nan]), np.array([np.nan]), None)
                        )
                        val[str(g)] = {
                            "auroc": auc(y, pv[sel]),
                            "auprc": float(average_precision_score(y, pv[sel])) if y.any() else float("nan"),
                            "base_rate": float(y.mean()),
                            "ece": ece(y.astype(float), pv[sel]),
                            "fpr_at_tpr80": float(np.interp(0.8, tpr, fpr)) if np.isfinite(tpr).all() else float("nan"),
                        }
                    learned[f"{deployed}/{tn}/{vname}/{kind}"] = {"design_loso_auroc": loso, "validation": val}
                    if vname == "all" and kind == "logreg":
                        np.savez_compressed(out / f"val_scores_{deployed}_{tn}.npz", y=Yv[tn], p=pv, g=Gv)
    res["learned"] = learned
    write_json(out / "detection.json", res)
    np.savez_compressed(
        out / "windows.npz",
        **{
            f"{split}_{k}_{n}": d[n]
            for split, data in (("design", design), ("valid", valid))
            for k, d in data.items()
            for n in ("F", "F_u", "e_s", "e_u", "energy", "e_ref")
        },
    )
    print(out)


if __name__ == "__main__":
    main()
