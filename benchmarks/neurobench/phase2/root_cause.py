"""Phase 2A root-cause analyses on held-in data only (docs/PHASE2_PLAN.md).

    python -m benchmarks.neurobench.phase2.root_cause

Writes results/phase2/root_cause/<timestamp>/root_cause.json and environment.json.
Ground truth is used here for retrospective diagnosis only; nothing here runs online.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, roc_auc_score

from benchmarks.neurobench.baselines import oracle_pooled_predictions, oracle_predictions
from benchmarks.neurobench.metrics import r2_falcon, windowed_error
from benchmarks.neurobench.runner import crop
from neuroshift.data.falcon_h1 import load_h1_cached
from neuroshift.data.types import Session
from neuroshift.decoders.linear import fit_ensemble, fit_linear, ridge_solve, train_mask
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, features_from_smoothed, smooth
from neuroshift.replay.engine import StrategySpec, replay
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

REPO = Path(__file__).resolve().parents[3]
FOLDS = {"f2": 2, "f3": 3, "f4": 4, "f5": 5}
ALPHAS = [1e2, 1e3, 1e4, 1e5, 1e6]
CFG = FeatureConfig(n_lags=1)
STREAM_BINS = 5000
WINDOW = 50
HORIZON = 500


def load() -> tuple[list[Session], list[Session]]:
    root, cache = REPO / "data/raw/000954", REPO / "data/cache"
    return load_h1_cached(root, "held_in_calib", cache), load_h1_cached(root, "minival", cache)


def predict_with_norm(dec, s: np.ndarray, norm: NormParams) -> np.ndarray:
    return features_from_smoothed(s, norm, dec.cfg) @ dec.w + dec.b


def a1_static_decomposition(held: list[Session], mini: list[Session]) -> dict[str, Any]:
    """Where is performance lost? Same decoder family under different data access."""
    out: dict[str, Any] = {}
    # FALCON-style contiguous 80/20 split of concatenated held-in data (README reports 0.26).
    allx, ally, allm = [], [], []
    for s in held:
        allx.append(smooth(s.stream.spikes, CFG))
        ally.append(s.labels.kinematics)
        allm.append(train_mask(s))
    x, y, m = np.concatenate(allx), np.concatenate(ally), np.concatenate(allm)
    cut = int(0.8 * len(x))
    norm = NormParams.fit(x[:cut])
    fx = features_from_smoothed(x, norm, CFG)
    falcon_cv = {}
    for a in ALPHAS:
        w, b = ridge_solve(fx[:cut][m[:cut]], y[:cut][m[:cut]], a)
        te = m.copy()
        te[:cut] = False
        falcon_cv[str(a)] = float(r2_score(y[te], fx[te] @ w + b, multioutput="variance_weighted"))
    out["falcon_style_cv_80_20"] = falcon_cv
    # Held-in minival (README: sklearn sample "Held In Mean of 0.195").
    mv = {}
    for a in ALPHAS:
        d = fit_linear(held, CFG, a)
        mv[str(a)] = {
            "global_norm": [r2_falcon(d.predict_smoothed(smooth(s.stream.spikes, CFG)), s.labels) for s in mini],
            "session_norm": [
                r2_falcon(
                    predict_with_norm(d, smooth(s.stream.spikes, CFG), NormParams.fit(smooth(s.stream.spikes, CFG))),
                    s.labels,
                )
                for s in mini
            ],
        }
    out["minival_by_alpha"] = mv
    # Rolling-origin cross-session decomposition.
    folds: dict[str, Any] = {}
    for fname, k in FOLDS.items():
        train, test = held[:k], crop(held[k], STREAM_BINS)
        s_te = smooth(test.stream.spikes, CFG)
        row: dict[str, Any] = {}
        for a in ALPHAS:
            d = fit_linear(train, CFG, a)
            row[str(a)] = {
                "static_global_norm": r2_falcon(d.predict_smoothed(s_te), test.labels),
                # FALCON zero-shot baseline normalises each file with its own neural statistics:
                # label-free but non-causal (uses the whole stream). Reference only.
                "falcon_session_norm_noncausal": r2_falcon(
                    predict_with_norm(d, s_te, NormParams.fit(s_te)), test.labels
                ),
                "oracle_within_session": r2_falcon(oracle_predictions(test, d, a), test.labels),
                "oracle_pooled": r2_falcon(oracle_pooled_predictions(test, train, d, a), test.labels),
            }
        folds[fname] = row
    out["cross_session_by_alpha"] = folds
    return out


def a2_temporal_alignment(held: list[Session]) -> dict[str, Any]:
    """R^2 as a function of prediction shift: is the decoded signal aligned with kinematics?"""
    res = {}
    for fname, k in FOLDS.items():
        train, test = held[:k], crop(held[k], STREAM_BINS)
        d = fit_linear(train, CFG, 1e5)
        p = d.predict_smoothed(smooth(test.stream.spikes, CFG))
        y, m = test.labels.kinematics, test.labels.eval_mask
        curve = {}
        for lag in range(-15, 16, 3):  # positive lag: prediction at t compared with kinematics at t+lag
            if lag >= 0:
                yy, pp, mm = y[lag:], p[: len(p) - lag], m[lag:]
            else:
                yy, pp, mm = y[:lag], p[-lag:], m[:lag]
            curve[lag] = float(r2_score(yy[mm], pp[mm], multioutput="variance_weighted"))
        res[fname] = {"curve": curve, "best_lag_bins": max(curve, key=lambda q: curve[q])}
    # In-sample alignment on training data of the largest fold, to separate model lag from drift.
    d = fit_linear(held[:5], CFG, 1e5)
    s = held[4]
    p, y, m = d.predict_smoothed(smooth(s.stream.spikes, CFG)), s.labels.kinematics, s.labels.eval_mask
    ins = {}
    for lag in range(-15, 16, 3):
        if lag >= 0:
            yy, pp, mm = y[lag:], p[: len(p) - lag], m[lag:]
        else:
            yy, pp, mm = y[:lag], p[-lag:], m[:lag]
        ins[lag] = float(r2_score(yy[mm], pp[mm], multioutput="variance_weighted"))
    res["in_sample_S4"] = {"curve": ins, "best_lag_bins": max(ins, key=lambda q: ins[q])}
    return res


def a3_channels_and_kinematics(held: list[Session]) -> dict[str, Any]:
    rates = np.stack([s.stream.spikes.mean(axis=0) / 0.02 for s in held])  # Hz, (6, C)
    silent = [int((r < 0.1).sum()) for r in rates]
    ratio = rates[1:] / np.maximum(rates[0], 1e-3)
    corr = np.corrcoef(rates)
    kin = {}
    for s in held:
        mm = s.labels.eval_mask
        kin[s.session_id] = {
            "var_per_axis": s.labels.kinematics[mm].var(axis=0).tolist(),
            "fraction_still_bins": float(np.mean(np.all(np.abs(s.labels.kinematics) < 1e-3, axis=1))),
        }
    return {
        "mean_rate_hz_per_session": rates.mean(axis=1).tolist(),
        "silent_channels_lt_0p1hz": silent,
        "channels_rate_change_gt_2x_vs_S0": [int(((r > 2) | (r < 0.5)).sum()) for r in ratio],
        "session_rate_vector_correlation": corr.tolist(),
        "kinematics": kin,
    }


def a4_a5_signals(held: list[Session]) -> dict[str, Any]:
    """Why do label-free scores sit at AUROC 0.5? And is the error event meaningful?"""
    per_fold: dict[str, Any] = {}
    pooled: dict[str, list[np.ndarray]] = {
        k: [] for k in ("err", "excess", "rel", "energy", "shift", "dis", "jump", "mag")
    }
    for fname, k in FOLDS.items():
        train, test = held[:k], crop(held[k], STREAM_BINS)
        d = fit_linear(train, CFG, 1e5)
        members = fit_ensemble(train, CFG, 1e5)
        ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
        log = replay(test.stream, d, members, ov, StrategySpec("static", adapt=False), WINDOW)
        err = windowed_error(log, test.labels, ov)
        # Target energy per window (label-based, diagnostic only).
        energy = np.array([float(np.mean(test.labels.kinematics[a:b] ** 2 / ov)) for a, b in log.window_bounds])
        # Excess error over the pooled oracle: the part of the error a better decoder removes.
        po = oracle_pooled_predictions(test, train, d, 1e5)
        po_log = type(log)(**{**log.__dict__, "predictions": po})
        err_po = windowed_error(po_log, test.labels, ov)
        excess = err - err_po
        rel = err / np.maximum(energy, 1e-6)
        mag = np.array([float(np.mean(log.predictions[a:b] ** 2 / ov)) for a, b in log.window_bounds])
        ok = np.isfinite(err) & np.isfinite(err_po)
        row: dict[str, Any] = {
            "spearman_error_vs_target_energy": float(spearmanr(err[ok], energy[ok]).statistic),
            "spearman_shift_vs_time": float(spearmanr(np.arange(ok.sum()), log.shift[ok]).statistic),
            "spearman_shift_vs_error": float(spearmanr(log.shift[ok], err[ok]).statistic),
            "fraction_error_events_in_top_energy_quintile": float(
                np.mean(energy[ok][err[ok] > np.nanquantile(err[ok], 0.8)] > np.nanquantile(energy[ok], 0.8))
            ),
        }
        for tname, target in (("error", err), ("excess_over_oracle", excess), ("relative_error", rel)):
            ev = target[ok] > np.nanquantile(target[ok], 0.8)
            row[f"auroc_{tname}"] = {
                n: float(roc_auc_score(ev, s[ok]))
                for n, s in (
                    ("shift", log.shift),
                    ("disagreement", log.disagreement),
                    ("jump", log.jump),
                    ("pred_magnitude", mag),
                    ("target_energy_DIAGNOSTIC", energy),
                )
            }
        per_fold[fname] = row
        for key, v in (
            ("err", err),
            ("excess", excess),
            ("rel", rel),
            ("energy", energy),
            ("shift", log.shift),
            ("dis", log.disagreement),
            ("jump", log.jump),
            ("mag", mag),
        ):
            pooled[key].append(v[ok])
    # Session level: does mean drift relate to the static decoder's loss? (n = 4, descriptive)
    sess = []
    for fname, k in FOLDS.items():
        train, test = held[:k], crop(held[k], STREAM_BINS)
        d = fit_linear(train, CFG, 1e5)
        s_te = smooth(test.stream.spikes, CFG)
        z = (s_te.mean(axis=0) - d.norm.mean) / d.norm.std
        sess.append(
            {
                "fold": fname,
                "session_shift": float(np.mean(z**2)),
                "static_r2": r2_falcon(d.predict_smoothed(s_te), test.labels),
                "gain_from_session_norm": r2_falcon(predict_with_norm(d, s_te, NormParams.fit(s_te)), test.labels)
                - r2_falcon(d.predict_smoothed(s_te), test.labels),
            }
        )
    return {"per_fold": per_fold, "session_level": sess}


def a6_adaptation_utility(held: list[Session]) -> dict[str, Any]:
    """U_k = error(next H | static normalisation) - error(next H | running-norm estimate at k).

    Retrospective label of whether adapting the normalisation to recent statistics helps.
    """
    out: dict[str, Any] = {}
    for fname, k in FOLDS.items():
        train, test = held[:k], crop(held[k], STREAM_BINS)
        d = fit_linear(train, CFG, 1e5)
        ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
        s = smooth(test.stream.spikes, CFG)
        y, m = test.labels.kinematics, test.labels.eval_mask
        u = []
        for t in range(500, len(s) - HORIZON, WINDOW):
            cand = NormParams.fit(s[max(0, t - 1500) : t])
            a, b = t, t + HORIZON
            mm = m[a:b]
            e_static = np.mean((y[a:b][mm] - predict_with_norm(d, s[a:b], d.norm)[mm]) ** 2 / ov)
            e_cand = np.mean((y[a:b][mm] - predict_with_norm(d, s[a:b], cand)[mm]) ** 2 / ov)
            u.append(float(e_static - e_cand))
        ua = np.array(u)
        out[fname] = {
            "n": len(ua),
            "fraction_positive": float((ua > 0).mean()),
            "mean": float(ua.mean()),
            "median": float(np.median(ua)),
            "q10": float(np.quantile(ua, 0.1)),
            "q90": float(np.quantile(ua, 0.9)),
        }
    return out


def main() -> None:
    held, mini = load()
    out_dir = new_run_dir(REPO / "results/phase2/root_cause", "root_cause")
    write_json(out_dir / "environment.json", {"env": environment(), "git": git_state(REPO)})
    res = {
        "a1_static_decomposition": a1_static_decomposition(held, mini),
        "a2_temporal_alignment": a2_temporal_alignment(held),
        "a3_channels_and_kinematics": a3_channels_and_kinematics(held),
        "a4_a5_signals_and_error_definition": a4_a5_signals(held),
        "a6_adaptation_utility": a6_adaptation_utility(held),
    }
    write_json(out_dir / "root_cause.json", res)
    print(out_dir)


if __name__ == "__main__":
    main()
