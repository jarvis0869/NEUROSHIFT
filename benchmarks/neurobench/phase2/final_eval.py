"""SUPERSEDED by benchmarks/neurobench/final/evaluate.py (kept for history).

Single final evaluation (configs/h1_final_proposed.yaml).

Refuses to run unless the config is approved and NEUROSHIFT_ALLOW_HELDOUT=1. Run once.

    NEUROSHIFT_ALLOW_HELDOUT=1 python -m benchmarks.neurobench.phase2.final_eval configs/h1_final_proposed.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

from benchmarks.neurobench.baselines import few_shot, oracle_pooled_predictions
from benchmarks.neurobench.metrics import r2_falcon
from benchmarks.neurobench.phase2.compare import time_to_benefit, werr
from neuroshift.data.falcon_h1 import HELDOUT_ENV, load_h1_cached
from neuroshift.decoders.linear import fit_ensemble, fit_linear, train_mask
from neuroshift.policy.gate import GateConfig
from neuroshift.policy.phase2 import ConsistencyChecked, Reference, RunningNorm, Static, replay_policy
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, features_from_smoothed, smooth
from neuroshift.replay.engine import StrategySpec, replay
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

REPO = Path(__file__).resolve().parents[3]


def check_approved(cfg: dict[str, Any]) -> None:
    import os

    if cfg.get("approved") is not True:
        raise PermissionError("final configuration is not approved")
    if os.environ.get(HELDOUT_ENV) != "1":
        raise PermissionError(f"set {HELDOUT_ENV}=1 for the approved final evaluation")


def main(path: str) -> None:
    cfg = yaml.safe_load(Path(path).read_text())
    check_approved(cfg)
    root, cache = REPO / "data/raw/000954", REPO / "data/cache"
    train = [s for s in load_h1_cached(root, "held_in_calib", cache) if s.session_id in cfg["train_sessions"]]
    test_all = [s for s in load_h1_cached(root, "held_out_calib", cache) if s.session_id in cfg["test_sessions"]]
    d = cfg["decoder"]
    fc = FeatureConfig(n_lags=d["n_lags"], lag_stride=d["lag_stride"], tau_ms=d["tau_ms"])
    dec, members = fit_linear(train, fc, d["alpha"]), fit_ensemble(train, fc, d["alpha"])
    ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
    ref = Reference.build([smooth(s.stream.spikes, fc) for s in train], dec, window=cfg["window_bins"])
    out = new_run_dir(REPO / "results/final", cfg["name"])
    write_json(out / "config.json", cfg)
    write_json(out / "environment.json", {"env": environment(), "git": git_state(REPO)})
    W, margin = cfg["window_bins"], cfg["harm_margin"]
    rows, det = [], []
    for t in test_all:
        s_te = smooth(t.stream.spikes, fc)
        bounds = np.array([(a, min(a + W, t.stream.n_bins)) for a in range(0, t.stream.n_bins, W)])
        st_pred = dec.predict_smoothed(s_te)
        e_st = werr(st_pred, t, ov, bounds)
        runs = {
            "S_static": replay_policy(t.stream, dec, Static(), W).predictions,
            "U_ungated": replay_policy(t.stream, dec, RunningNorm(), W).predictions,
            "C4_consistency_tol0.0": replay_policy(t.stream, dec, ConsistencyChecked(dec, ref, 0.0), W).predictions,
        }
        g = cfg["gate_G"]
        glog = replay(
            t.stream,
            dec,
            members,
            ov,
            StrategySpec(
                "G",
                True,
                GateConfig(
                    min_observation_bins=g["min_observation_bins"],
                    shift_trigger=g["shift_trigger"],
                    disagreement_trigger=g["disagreement_trigger"],
                ),
            ),
            W,
        )
        runs["G_phase1_gate"] = glog.predictions
        for name, p in runs.items():
            e = werr(p, t, ov, bounds)
            ok = np.isfinite(e) & np.isfinite(e_st)
            dd = e[ok] - e_st[ok]
            rows.append(
                {
                    "session": t.session_id,
                    "config": name,
                    "r2": r2_falcon(p, t.labels),
                    "harmful_windows": int((dd > margin).sum()),
                    "windows": int(ok.sum()),
                    "time_to_benefit_s": time_to_benefit(e, e_st) if name != "S_static" else None,
                }
            )
        pooled = oracle_pooled_predictions(t, train, dec, d["alpha"])
        rows.append({"session": t.session_id, "config": "R_oracle_pooled", "r2": r2_falcon(pooled, t.labels)})
        sn = features_from_smoothed(s_te, NormParams.fit(s_te), fc) @ dec.w + dec.b
        rows.append(
            {"session": t.session_id, "config": "R_falcon_session_norm_noncausal", "r2": r2_falcon(sn, t.labels)}
        )
        cut = np.arange(t.stream.n_bins) >= int(max(cfg["label_budgets_s"]) / 0.02)
        for name in ("S_static", "U_ungated"):
            rows.append(
                {"session": t.session_id, "config": f"{name}@after30s", "r2": r2_falcon(runs[name], t.labels, cut)}
            )
        for bs in cfg["label_budgets_s"]:
            for tag, refit in (("w", False), ("w+norm", True)):
                p = few_shot(dec, t, int(bs / 0.02), cfg["fewshot_alpha"], refit_norm=refit).predict_smoothed(s_te)
                rows.append(
                    {
                        "session": t.session_id,
                        "config": f"M_fewshot[{tag}]_{bs}s@after30s",
                        "r2": r2_falcon(p, t.labels, cut),
                    }
                )
        st_log = replay(t.stream, dec, members, ov, StrategySpec("s", adapt=False), W)
        e_po = werr(pooled, t, ov, bounds)
        for tname, target, thr in (
            ("window_error", e_st, cfg["h1_error_threshold"]),
            ("excess_over_pooled_oracle", e_st - e_po, cfg["h1b_excess_threshold"]),
        ):
            ok = np.isfinite(target)
            ev = target[ok] > thr
            for sname, sc in (
                ("shift_diag", st_log.shift),
                ("disagreement", st_log.disagreement),
                ("jump", st_log.jump),
            ):
                auc = float(roc_auc_score(ev, sc[ok])) if 0 < ev.mean() < 1 else float("nan")
                det.append(
                    {
                        "session": t.session_id,
                        "target": tname,
                        "score": sname,
                        "auroc": auc,
                        "event_rate": float(ev.mean()),
                    }
                )
    write_json(out / "rows.json", rows)
    write_json(out / "detection.json", det)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
