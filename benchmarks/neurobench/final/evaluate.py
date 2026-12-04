"""Locked reserved evaluation on S6-S12 (configs/h1_final.yaml).

Guards, in order, before any held-out byte is read:
1. the config must say ``approved: true``;
2. ``NEUROSHIFT_ALLOW_HELDOUT=1`` must be set;
3. no earlier attempt may exist in results/final/ATTEMPTS.jsonl, unless ``--infrastructure-retry
   "<reason>"`` is given; the reason is logged and the scientific settings cannot differ (same
   config hash).

    NEUROSHIFT_ALLOW_HELDOUT=1 python -m benchmarks.neurobench.final.evaluate configs/h1_final.yaml

``run_final`` contains the whole computation and is exercised on synthetic data by the tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from benchmarks.neurobench.baselines import few_shot, oracle_pooled_predictions
from benchmarks.neurobench.metrics import per_axis, r2_falcon
from neuroshift.data.types import Session
from neuroshift.decoders.linear import LinearDecoder, fit_ensemble, fit_linear, train_mask
from neuroshift.policy.gate import GateConfig
from neuroshift.policy.phase2 import ConsistencyChecked, Reference, RunningNorm, Static, replay_policy
from neuroshift.preprocessing.causal import (
    FeatureConfig,
    NormParams,
    StreamingFeatures,
    features_from_smoothed,
    smooth,
)
from neuroshift.replay.engine import StrategySpec, replay
from neuroshift.telemetry.record import environment, file_sha256, git_state, new_run_dir, write_json

REPO = Path(__file__).resolve().parents[3]
HELDOUT_ENV = "NEUROSHIFT_ALLOW_HELDOUT"


def config_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_approved(cfg: dict[str, Any]) -> None:
    if cfg.get("approved") is not True:
        raise PermissionError("final configuration is not approved")
    if os.environ.get(HELDOUT_ENV) != "1":
        raise PermissionError(f"set {HELDOUT_ENV}=1 for the approved final evaluation")


def check_attempts(attempts: Path, chash: str, retry_reason: str | None) -> dict[str, Any]:
    """One-shot rule. Returns the attempt record to append before data is loaded."""
    prior = [json.loads(x) for x in attempts.read_text().splitlines()] if attempts.exists() else []
    if prior and retry_reason is None:
        raise PermissionError(f"{len(prior)} earlier attempt(s) recorded in {attempts}; reserved evaluation runs once")
    if prior and any(p["config_sha256"] != chash for p in prior):
        raise PermissionError("an infrastructure retry must use the identical configuration")
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": chash,
        "attempt": len(prior) + 1,
        "infrastructure_retry_reason": retry_reason,
    }


def windows(n: int, w: int) -> np.ndarray:
    return np.array([(a, min(a + w, n)) for a in range(0, n, w)])


def window_error(
    pred: np.ndarray, sess: Session, out_var: np.ndarray, bounds: np.ndarray, min_frac: float
) -> np.ndarray:
    e = np.full(len(bounds), np.nan)
    for k, (a, b) in enumerate(bounds):
        m = sess.labels.eval_mask[a:b]
        if m.mean() >= min_frac:
            e[k] = float(np.mean((sess.labels.kinematics[a:b][m] - pred[a:b][m]) ** 2 / out_var))
    return e


def time_to_benefit(e_adapt: np.ndarray, e_static: np.ndarray, window_s: float) -> float:
    ok = np.isfinite(e_adapt) & np.isfinite(e_static)
    c = np.cumsum(np.where(ok, e_static - e_adapt, 0.0))
    if not c.size or c[-1] <= 0:
        return float("nan")
    neg = np.flatnonzero(c <= 0)
    return float(neg[-1] + 1 if neg.size else 0) * window_s


def streaming_latency(dec: LinearDecoder, spikes: np.ndarray, n: int = 2000) -> dict[str, float]:
    """Per-bin causal inference latency: filter update, feature build and linear readout."""
    sf = StreamingFeatures(spikes.shape[1], dec.cfg)
    ts = []
    for t in range(min(n, len(spikes))):
        t0 = time.perf_counter()
        sf.push(spikes[t])
        _ = sf.features(dec.norm) @ dec.w + dec.b
        ts.append(time.perf_counter() - t0)
    a = np.array(ts) * 1e6
    return {"median_us": float(np.median(a)), "p95_us": float(np.percentile(a, 95)), "max_us": float(a.max())}


def run_final(cfg: dict[str, Any], train: list[Session], test: list[Session], out: Path) -> None:
    d, ad, ev, st, dt = cfg["decoder"], cfg["adapter"], cfg["evaluation"], cfg["strategies"], cfg["detection"]
    fc = FeatureConfig(n_lags=d["n_lags"], lag_stride=d["lag_stride"], tau_ms=d["tau_ms"])
    t0 = time.perf_counter()
    dec, members = fit_linear(train, fc, d["alpha"]), fit_ensemble(train, fc, d["alpha"])
    fit_s = time.perf_counter() - t0
    ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
    ref = Reference.build([smooth(s.stream.spikes, fc) for s in train], dec, window=ev["window_bins"])
    W, mf, margin = ev["window_bins"], ev["window_min_eval_fraction"], ev["harm_margin"]
    wsec = W * 0.02
    g = st["gate_G"]
    gcfg = GateConfig(
        min_observation_bins=g["min_observation_bins"],
        shift_trigger=g["shift_trigger"],
        disagreement_trigger=g["disagreement_trigger"],
    )

    def u_policy() -> RunningNorm:
        p = RunningNorm(blend=ad["blend"], min_obs=ad["min_observation_bins"])
        p.lookback = ad["lookback_bins"]
        return p

    def c4_policy() -> ConsistencyChecked:
        p = ConsistencyChecked(dec, ref, st["C4"]["tol"], name="C4_consistency_tol0.0")
        p.blend, p.min_obs, p.lookback = ad["blend"], ad["min_observation_bins"], ad["lookback_bins"]
        return p

    rows: list[dict[str, Any]] = []
    det_rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    events: list[dict[str, Any]] = []
    for t in test:
        sid, n = t.session_id, t.stream.n_bins
        bounds = windows(n, W)
        s_te = smooth(t.stream.spikes, fc)
        logs = {
            "S_static": replay_policy(t.stream, dec, Static(), W),
            "U_ungated": replay_policy(t.stream, dec, u_policy(), W),
            "C4_consistency_tol0.0": replay_policy(t.stream, dec, c4_policy(), W),
        }
        preds = {k: v.predictions for k, v in logs.items()}
        acts = {k: v.actions for k, v in logs.items()}
        cost = {k: v.compute_s for k, v in logs.items()}
        glog = replay(t.stream, dec, members, ov, StrategySpec("G_phase1_gate", True, gcfg), W)
        preds["G_phase1_gate"] = glog.predictions
        g_acc = ["NONE"] * len(bounds)  # one entry per window (rollback events are extra rows in glog)
        for e_ in glog.events:
            if e_.action == "ACCEPT":
                g_acc[e_.window] = "ACCEPT"
        acts["G_phase1_gate"] = g_acc
        cost["G_phase1_gate"] = glog.compute_s_per_window
        e_s = window_error(preds["S_static"], t, ov, bounds, mf)
        cut = np.arange(n) >= int(round(ev["fewshot_scored_after_s"] / 0.02))
        for name, p in preds.items():
            e = window_error(p, t, ov, bounds, mf)
            ok = np.isfinite(e) & np.isfinite(e_s)
            dd = e[ok] - e_s[ok]
            harm = dd[dd > margin]
            rows.append(
                {
                    "session": sid,
                    "config": name,
                    "label_s": 0,
                    "r2": r2_falcon(p, t.labels),
                    "r2_after_cut": r2_falcon(p, t.labels, cut),
                    **{f"axis_{k}": v for k, v in per_axis(p, t.labels).items()},
                    "windows": int(ok.sum()),
                    "harmful_windows": int((dd > margin).sum()),
                    "beneficial_windows": int((dd < -margin).sum()),
                    "harm_mean_excess": float(harm.mean()) if harm.size else 0.0,
                    "harm_max_excess": float(dd.max()) if dd.size else float("nan"),
                    "time_to_benefit_s": time_to_benefit(e, e_s, wsec) if name != "S_static" else float("nan"),
                    "updates": int(acts[name].count("ACCEPT")),
                    "updates_per_min": acts[name].count("ACCEPT") / (n * 0.02 / 60),
                    "policy_ms_per_window_median": 1e3 * float(np.median(cost[name])),
                    "policy_ms_per_window_p95": 1e3 * float(np.percentile(cost[name], 95)),
                    "stream_s": n * 0.02,
                }
            )
            arrays[f"{sid}/{name}/pred"] = p.astype(np.float32)
            arrays[f"{sid}/{name}/window_error"] = e
            arrays[f"{sid}/{name}/accept"] = np.array([a == "ACCEPT" for a in acts[name]])
        for k, v in logs.items():
            for i, (a, info) in enumerate(zip(v.actions, v.info, strict=True)):
                if a not in ("NONE", "OBSERVE"):
                    events.append(
                        {
                            "session": sid,
                            "config": k,
                            "window": i,
                            "action": a,
                            **{kk: float(vv) for kk, vv in info.items() if kk != "action"},
                        }
                    )
        for e_ in glog.events:
            events.append(
                {
                    "session": sid,
                    "config": "G_phase1_gate",
                    "window": e_.window,
                    "action": e_.action,
                    "reasons": e_.reasons,
                }
            )
        # References (label-free non-causal; label-informed). Neither is a strict upper bound.
        sn = features_from_smoothed(s_te, NormParams.fit(s_te), fc) @ dec.w + dec.b
        pooled = oracle_pooled_predictions(t, train, dec, d["alpha"])
        for name, p in (("R_falcon_session_norm_noncausal", sn), ("R_reference_pooled", pooled)):
            rows.append(
                {
                    "session": sid,
                    "config": name,
                    "label_s": 0 if "session_norm" in name else n * 0.02,
                    "r2": r2_falcon(p, t.labels),
                    "r2_after_cut": r2_falcon(p, t.labels, cut),
                }
            )
            arrays[f"{sid}/{name}/pred"] = p.astype(np.float32)
        # Mode C: labels from the first B seconds; every strategy is also scored after the same cut.
        for b_s in st["fewshot"]["budgets_s"]:
            for tag in st["fewshot"]["variants"]:
                p = few_shot(
                    dec, t, int(round(b_s / 0.02)), st["fewshot"]["alpha"], refit_norm=(tag == "w+norm")
                ).predict_smoothed(s_te)
                rows.append(
                    {
                        "session": sid,
                        "config": f"M_fewshot[{tag}]_{b_s}s",
                        "label_s": b_s,
                        "r2": float("nan"),
                        "r2_after_cut": r2_falcon(p, t.labels, cut),
                    }
                )
        # Detection: static decoder, label-free window scores computed at window end.
        sl = replay(t.stream, dec, members, ov, StrategySpec("s", adapt=False), W)
        e_ref = window_error(pooled, t, ov, bounds, mf)
        targets = {
            "window_error": (e_s, dt["h1_error_threshold"]),
            "correctable_error": (e_s - e_ref, dt["h1b_excess_threshold"]),
        }
        scores = {"shift_diag": sl.shift, "disagreement": sl.disagreement, "jump": sl.jump}
        for tn, (tv, thr) in targets.items():
            ok = np.isfinite(tv)
            arrays[f"{sid}/target/{tn}"] = tv
            for sn_, sc in scores.items():
                arrays[f"{sid}/score/{sn_}"] = sc
                y = tv[ok] > thr
                both = 0 < y.mean() < 1
                det_rows.append(
                    {
                        "session": sid,
                        "target": tn,
                        "score": sn_,
                        "threshold": thr,
                        "event_rate": float(y.mean()),
                        "n_windows": int(ok.sum()),
                        "auroc": float(roc_auc_score(y, sc[ok])) if both else float("nan"),
                        "auprc": float(average_precision_score(y, sc[ok])) if both else float("nan"),
                    }
                )
        arrays[f"{sid}/labels/kinematics"] = t.labels.kinematics.astype(np.float32)
        arrays[f"{sid}/labels/eval_mask"] = t.labels.eval_mask
        arrays[f"{sid}/bounds"] = bounds
    lat = streaming_latency(dec, test[0].stream.spikes)
    write_json(out / "rows.json", rows)
    write_json(out / "detection.json", det_rows)
    write_json(
        out / "run.json",
        {
            "fit_seconds": fit_s,
            "runtime_seconds": time.perf_counter() - t0,
            "inference_latency_per_bin": lat,
            "n_decoder_params": dec.n_params(),
            "n_features": int(dec.w.shape[0]),
            "n_ensemble": len(members),
            "out_var": ov.tolist(),
        },
    )
    with open(out / "events.jsonl", "w") as f:
        for rec_ in events:
            f.write(json.dumps(rec_) + "\n")
    np.savez_compressed(out / "arrays.npz", **arrays)  # type: ignore[arg-type]
    np.savez_compressed(out / "decoder.npz", w=dec.w, b=dec.b, mean=dec.norm.mean, std=dec.norm.std)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--infrastructure-retry", default=None, help="reason; only for non-scientific failures")
    a = ap.parse_args()
    cpath = Path(a.config)
    cfg = yaml.safe_load(cpath.read_text())
    check_approved(cfg)
    chash = config_hash(cpath)
    attempts = REPO / "results/final/ATTEMPTS.jsonl"
    attempts.parent.mkdir(parents=True, exist_ok=True)
    rec = check_attempts(attempts, chash, a.infrastructure_retry)
    with open(attempts, "a") as f:  # recorded before any held-out data is read
        f.write(json.dumps({**rec, "git": git_state(REPO)}) + "\n")
    from neuroshift.data.falcon_h1 import load_h1_cached

    root, cache = REPO / "data/raw/000954", REPO / "data/cache"
    dc = cfg["data"]
    train = [s for s in load_h1_cached(root, dc["train_split"], cache) if s.session_id in dc["train_sessions"]]
    test = [s for s in load_h1_cached(root, dc["test_split"], cache) if s.session_id in dc["test_sessions"]]
    out = new_run_dir(REPO / "results/final", cfg["name"])
    write_json(out / "config.json", cfg)
    write_json(
        out / "environment.json",
        {
            "env": environment(),
            "git": git_state(REPO),
            "config_sha256": chash,
            "attempt": rec,
            "cache_sha256": {sp: file_sha256(cache / f"h1_{sp}.npz") for sp in (dc["train_split"], dc["test_split"])},
            "test_sessions": [s.session_id for s in test],
            "test_files": {s.session_id: list(s.source_files) for s in test},
        },
    )
    run_final(cfg, train, test, out)
    print(out)


if __name__ == "__main__":
    main()
