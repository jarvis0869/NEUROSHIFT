"""Phase 2D comparison on rolling-origin development folds (docs/PHASE2_PLAN.md).

    python -m benchmarks.neurobench.phase2.compare

Writes results/phase2/compare/<timestamp>/ with per-fold, per-configuration rows, utility
training data, detection results, the selection decision, and per-window traces.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmarks.neurobench.baselines import few_shot, oracle_pooled_predictions
from benchmarks.neurobench.metrics import r2_falcon
from benchmarks.neurobench.phase2.root_cause import FOLDS, REPO, STREAM_BINS, load
from benchmarks.neurobench.runner import crop
from neuroshift.data.types import Session
from neuroshift.decoders.linear import LinearDecoder, fit_ensemble, fit_linear, train_mask
from neuroshift.policy.gate import GateConfig
from neuroshift.policy.phase2 import (
    UTILITY_FEATURE_NAMES,
    BoundedRateEMA,
    ConsistencyChecked,
    Context,
    Policy,
    Reference,
    RunningNorm,
    ShiftTriggered,
    Static,
    UtilityGated,
    cov_change,
    mahalanobis_pc,
    replay_policy,
    utility_features,
)
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, features_from_smoothed, smooth
from neuroshift.reliability.scores import shift_score
from neuroshift.replay.engine import StrategySpec, replay
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

# Decoder chosen in Phase 2A (results/phase2/decoder_grid): 4 lags, stride 8 bins, alpha 3e5.
CFG = FeatureConfig(n_lags=4, lag_stride=8)
ALPHA = 3e5
WINDOW, HORIZON, MARGIN = 50, 500, 0.02
BUDGETS_S = [5, 10, 20, 30]


def werr(pred: np.ndarray, sess: Session, out_var: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    e = np.full(len(bounds), np.nan)
    for k, (a, b) in enumerate(bounds):
        m = sess.labels.eval_mask[a:b]
        if m.mean() >= 0.5:
            e[k] = float(np.mean((sess.labels.kinematics[a:b][m] - pred[a:b][m]) ** 2 / out_var))
    return e


def time_to_benefit(e_adapt: np.ndarray, e_static: np.ndarray) -> float:
    """Seconds until the cumulative error difference (static - adaptive) becomes and stays > 0."""
    ok = np.isfinite(e_adapt) & np.isfinite(e_static)
    c = np.cumsum(np.where(ok, e_static - e_adapt, 0.0))
    pos = c > 0
    if not pos[-1]:
        return float("nan")
    last_neg = np.flatnonzero(~pos)
    return float((last_neg[-1] + 1) if last_neg.size else 0) * WINDOW * 0.02


def utility_dataset(test: Session, dec: LinearDecoder, members, ref: Reference, out_var: np.ndarray) -> tuple:
    """Features and retrospective utility labels along the ungated (U) trajectory."""
    u = RunningNorm()
    s = smooth(test.stream.spikes, dec.cfg)
    y, m = test.labels.kinematics, test.labels.eval_mask
    norm = dec.norm.copy()
    X, U = [], []
    for k in range(int(np.ceil(len(s) / WINDOW))):
        a, b = k * WINDOW, min((k + 1) * WINDOW, len(s))
        hist = s[max(0, b - u.lookback) : b]
        ctx = Context(k, hist, s[max(0, a - dec.cfg.history_bins) : b], b - a, norm)
        if not u.ready(ctx):
            continue
        cand = u.candidate(ctx)
        if b + HORIZON <= len(s):
            f = utility_features(ctx, cand, dec, members, ref, out_var)
            c2 = s[max(0, b - dec.cfg.history_bins) : b + HORIZON]
            mm = m[b : b + HORIZON]
            p_cur = (features_from_smoothed(c2, norm, dec.cfg) @ dec.w + dec.b)[-HORIZON:]
            p_cand = (features_from_smoothed(c2, cand, dec.cfg) @ dec.w + dec.b)[-HORIZON:]
            e_cur = np.mean((y[b : b + HORIZON][mm] - p_cur[mm]) ** 2 / out_var)
            e_cand = np.mean((y[b : b + HORIZON][mm] - p_cand[mm]) ** 2 / out_var)
            X.append(f)
            U.append(float(e_cur - e_cand))
        norm = cand
    return np.array(X), np.array(U)


def make_policies(dec, members, ref, out_var, utility_model) -> list[Policy]:
    ps: list[Policy] = [Static(), RunningNorm()]
    for q in (0.5, 0.75, 0.9):
        ps.append(ShiftTriggered(ref, q=q, name=f"C1_mahal_q{q}"))
    for h in (2.0, 5.0, 10.0):
        ps.append(ShiftTriggered(ref, q=0.5, cusum_h=h, name=f"C2_cusum_h{h:g}"))
    for eta in (0.01, 0.03, 0.1):
        ps.append(BoundedRateEMA(eta, name=f"C3_ema_eta{eta}"))
    for tol in (0.0, 0.1, 0.5):
        ps.append(ConsistencyChecked(dec, ref, tol, name=f"C4_consistency_tol{tol}"))
    if utility_model is not None:
        ps.append(UtilityGated(dec, members, ref, out_var, utility_model, name="C5_utility"))
    return ps


def main() -> None:
    held, _ = load()
    out_dir = new_run_dir(REPO / "results/phase2/compare", "phase2_compare")
    write_json(
        out_dir / "environment.json",
        {
            "env": environment(),
            "git": git_state(REPO),
            "decoder": {"n_lags": CFG.n_lags, "lag_stride": CFG.lag_stride, "alpha": ALPHA},
        },
    )
    fold_data: dict[str, dict[str, Any]] = {}
    for fname, k in FOLDS.items():
        train, test = held[:k], crop(held[k], STREAM_BINS)
        dec = fit_linear(train, CFG, ALPHA)
        members = fit_ensemble(train, CFG, ALPHA)
        out_var = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
        ref = Reference.build([smooth(s.stream.spikes, CFG) for s in train], dec, window=WINDOW)
        X, U = utility_dataset(test, dec, members, ref, out_var)
        fold_data[fname] = {
            "train": train,
            "test": test,
            "dec": dec,
            "members": members,
            "out_var": out_var,
            "ref": ref,
            "X": X,
            "U": U,
        }
        print(fname, "utility samples", len(U), "positive", float((U > 0).mean()))

    # ---- H5: can causal features predict the sign of adaptation utility? Leave one fold out.
    h5: dict[str, Any] = {"features": UTILITY_FEATURE_NAMES, "per_fold": {}}
    models = {}
    for fname in FOLDS:
        Xtr = np.concatenate([fold_data[f]["X"] for f in FOLDS if f != fname])
        Ytr = np.concatenate([fold_data[f]["U"] for f in FOLDS if f != fname]) > 0
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(Xtr, Ytr)
        Xte, Yte = fold_data[fname]["X"], fold_data[fname]["U"] > 0
        p = clf.predict_proba(Xte)[:, 1]
        auc = float(roc_auc_score(Yte, p)) if 0 < Yte.mean() < 1 else float("nan")
        h5["per_fold"][fname] = {
            "auroc": auc,
            "base_rate_positive": float(Yte.mean()),
            "n": int(len(Yte)),
            "univariate_auroc": {
                n: float(roc_auc_score(Yte, Xte[:, i])) if 0 < Yte.mean() < 1 else float("nan")
                for i, n in enumerate(UTILITY_FEATURE_NAMES)
            },
        }
        models[fname] = clf
    aucs = [v["auroc"] for v in h5["per_fold"].values()]
    h5["passes"] = bool(sum(a > 0.60 for a in aucs if np.isfinite(a)) >= 3)
    write_json(out_dir / "h5_utility.json", h5)
    print("H5", [round(a, 3) for a in aucs], "passes", h5["passes"])

    rows: list[dict[str, Any]] = []
    detection: list[dict[str, Any]] = []
    traces: dict[str, np.ndarray] = {}
    for fname, fd in fold_data.items():
        test, dec, ov, ref = fd["test"], fd["dec"], fd["out_var"], fd["ref"]
        bounds = np.array([(a, min(a + WINDOW, test.stream.n_bins)) for a in range(0, test.stream.n_bins, WINDOW)])
        s_te = smooth(test.stream.spikes, CFG)
        static_pred = dec.predict_smoothed(s_te)
        e_static = werr(static_pred, test, ov, bounds)
        r2_static = r2_falcon(static_pred, test.labels)
        pooled = oracle_pooled_predictions(test, fd["train"], dec, ALPHA)
        e_pooled = werr(pooled, test, ov, bounds)
        policies = make_policies(dec, fd["members"], ref, ov, models[fname] if h5["passes"] else None)
        results: list[tuple[str, np.ndarray, list[str], np.ndarray]] = []
        for pol in policies:
            log = replay_policy(test.stream, dec, pol, WINDOW)
            results.append((pol.name, log.predictions, log.actions, log.compute_s))
        # G: the original Phase 1 reliability gate, Phase 1 settings and trigger rule (medians of
        # the static run's window scores on this test stream: slightly optimistic for G).
        st_log = replay(test.stream, dec, fd["members"], ov, StrategySpec("s", adapt=False), WINDOW)
        gcfg = GateConfig(
            min_observation_bins=500,
            shift_trigger=float(np.median(st_log.shift)),
            disagreement_trigger=float(np.median(st_log.disagreement)),
        )
        glog = replay(test.stream, dec, fd["members"], ov, StrategySpec("G_phase1_gate", True, gcfg), WINDOW)
        results.append(("G_phase1_gate", glog.predictions, [e.action for e in glog.events], glog.compute_s_per_window))
        for name, pred, actions, cost in results:
            e = werr(pred, test, ov, bounds)
            ok = np.isfinite(e) & np.isfinite(e_static)
            d = e[ok] - e_static[ok]
            harm = d[d > MARGIN]
            rows.append(
                {
                    "fold": fname,
                    "session": test.session_id,
                    "config": name,
                    "r2": r2_falcon(pred, test.labels),
                    "delta_vs_static": r2_falcon(pred, test.labels) - r2_static,
                    "harmful_windows": int((d > MARGIN).sum()),
                    "beneficial_windows": int((d < -MARGIN).sum()),
                    "windows": int(ok.sum()),
                    "harm_mean_excess": float(harm.mean()) if harm.size else 0.0,
                    "harm_max_excess": float(d.max()) if d.size else float("nan"),
                    "time_to_benefit_s": time_to_benefit(e, e_static) if name != "S_static" else float("nan"),
                    "accepted_per_min": actions.count("ACCEPT") / (test.stream.n_bins * 0.02 / 60),
                    "ms_per_window_median": 1e3 * float(np.median(cost)),
                    "ms_per_window_p95": 1e3 * float(np.percentile(cost, 95)),
                }
            )
            traces[f"{fname}/{name}/window_error"] = e
        # References
        sess_norm_pred = features_from_smoothed(s_te, NormParams.fit(s_te), CFG) @ dec.w + dec.b
        for name, pred in (("R_falcon_session_norm_noncausal", sess_norm_pred), ("R_oracle_pooled", pooled)):
            rows.append(
                {
                    "fold": fname,
                    "session": test.session_id,
                    "config": name,
                    "r2": r2_falcon(pred, test.labels),
                    "delta_vs_static": r2_falcon(pred, test.labels) - r2_static,
                }
            )
        # M: limited supervision, scored after the largest budget (all compared on the same bins).
        cut = np.arange(test.stream.n_bins) >= int(max(BUDGETS_S) / 0.02)
        rows.append(
            {
                "fold": fname,
                "session": test.session_id,
                "config": "S_static@after30s",
                "r2": r2_falcon(static_pred, test.labels, cut),
            }
        )
        for name, pred, _, _ in results:
            if name in ("U_ungated",):
                rows.append(
                    {
                        "fold": fname,
                        "session": test.session_id,
                        "config": f"{name}@after30s",
                        "r2": r2_falcon(pred, test.labels, cut),
                    }
                )
        for bs in BUDGETS_S:
            for tag, refit in (("w", False), ("w+norm", True)):
                p = few_shot(dec, test, int(bs / 0.02), ALPHA, refit_norm=refit).predict_smoothed(s_te)
                rows.append(
                    {
                        "fold": fname,
                        "session": test.session_id,
                        "config": f"M_fewshot[{tag}]_{bs}s@after30s",
                        "r2": r2_falcon(p, test.labels, cut),
                        "label_s": bs,
                    }
                )
        # Detection on the static decoder: error events vs decoder-attributable (excess) events.
        mah = np.array([mahalanobis_pc(s_te[a:b], ref) for a, b in bounds])
        cov = np.array([cov_change(s_te[max(0, b - 1500) : b], ref) if b >= 500 else np.nan for a, b in bounds])
        diag = np.array([shift_score(s_te[a:b], ref.norm) for a, b in bounds])
        scores = {
            "shift_diag": diag,
            "mahal_pc": mah,
            "cov_change": cov,
            "disagreement": st_log.disagreement[: len(bounds)],
        }
        excess = e_static - e_pooled
        for tname, target in (("window_error", e_static), ("excess_over_pooled_oracle", excess)):
            ok = np.isfinite(target)
            ev = target > np.nanquantile(target, 0.8)
            for sname, sc in scores.items():
                okk = ok & np.isfinite(sc)
                detection.append(
                    {
                        "fold": fname,
                        "target": tname,
                        "score": sname,
                        "auroc": float(roc_auc_score(ev[okk], sc[okk])),
                        "auprc": float(average_precision_score(ev[okk], sc[okk])),
                        "base_rate": float(ev[okk].mean()),
                    }
                )
        traces[f"{fname}/scores"] = np.stack([diag, mah, cov])
        traces[f"{fname}/static_error"] = e_static
        traces[f"{fname}/pooled_error"] = e_pooled
        print(fname, "done")

    write_json(out_dir / "rows.json", rows)
    write_json(out_dir / "detection.json", detection)
    np.savez_compressed(out_dir / "traces.npz", **traces)  # type: ignore[arg-type]
    np.savez_compressed(
        out_dir / "utility_data.npz",
        **{f"{f}_X": fold_data[f]["X"] for f in FOLDS},
        **{f"{f}_U": fold_data[f]["U"] for f in FOLDS},
    )
    write_json(out_dir / "selection.json", select(rows))
    print(json.dumps(select(rows), indent=1))
    print(out_dir)


def select(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pre-registered rule (docs/PHASE2_PLAN.md): beat U on all three criteria, else keep U."""
    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        if "harmful_windows" in r:
            by.setdefault(r["config"], {})[r["fold"]] = r
    u = by["U_ungated"]
    out: dict[str, Any] = {"criteria": {}, "selected": "U_ungated"}
    passing = []
    for cfgname, per in by.items():
        if not cfgname.startswith("C"):
            continue
        dr = [per[f]["r2"] - u[f]["r2"] for f in u]
        hf = sum(per[f]["harmful_windows"] for f in u) / sum(per[f]["windows"] for f in u)
        hu = sum(u[f]["harmful_windows"] for f in u) / sum(u[f]["windows"] for f in u)
        worst, worst_u = min(per[f]["r2"] for f in u), min(u[f]["r2"] for f in u)
        c = {
            "mean_delta_vs_U": float(np.mean(dr)),
            "folds_ge_U": int(sum(x >= 0 for x in dr)),
            "harmful_fraction": hf,
            "harmful_fraction_U": hu,
            "worst": worst,
            "worst_U": worst_u,
        }
        c["pass"] = bool(c["mean_delta_vs_U"] > 0 and c["folds_ge_U"] >= 3 and hf <= hu and worst >= worst_u - 0.005)
        out["criteria"][cfgname] = c
        if c["pass"]:
            passing.append((c["mean_delta_vs_U"], cfgname))
    if passing:
        out["selected"] = max(passing)[1]
        out["note"] = "Highest mean delta among passing configs; simplicity tie-break applied manually if within 0.002."
    else:
        out["note"] = "No candidate met all three criteria; negative result accepted (PHASE2_PLAN.md)."
    return out


if __name__ == "__main__":
    main()
