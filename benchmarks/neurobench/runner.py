"""NeuroBench runner.

    python -m benchmarks.neurobench.runner --config configs/smoke_synthetic.yaml
    python -m benchmarks.neurobench.runner --config configs/h1_dev.yaml
    python -m benchmarks.neurobench.runner --config configs/h1_heldout.yaml

Writes results/<timestamp>_<name>/ with config, environment, git state, data manifest hash,
per-session predictions (npz), events (jsonl) and metrics (json).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from benchmarks.neurobench import metrics as M
from benchmarks.neurobench.baselines import few_shot, oracle_pooled_predictions, oracle_predictions
from neuroshift.adaptation.running_norm import RunningNormConfig
from neuroshift.data.types import Session
from neuroshift.decoders.linear import fit_ensemble, fit_linear, train_mask
from neuroshift.policy.gate import GateConfig, ungated_config
from neuroshift.preprocessing.causal import FeatureConfig, smooth
from neuroshift.replay.engine import ReplayLog, StrategySpec, replay
from neuroshift.telemetry.record import environment, file_sha256, git_state, new_run_dir, write_json

REPO = Path(__file__).resolve().parents[2]


def load_data(cfg: dict[str, Any]) -> tuple[list[Session], list[Session], dict[str, Any]]:
    d = cfg["data"]
    if d["source"] == "synthetic":
        from neuroshift.data.synthetic import SyntheticSpec, drifting_sessions

        spec = SyntheticSpec(**d.get("spec", {}))
        sess = drifting_sessions(
            d["n_train"] + d["n_test"], seed=d["seed"], spec=spec, drift_per_session=d.get("drift", 0.15)
        )
        return sess[: d["n_train"]], sess[d["n_train"] :], {"source": "synthetic", "seed": d["seed"]}
    if d["source"] == "falcon_h1":
        from neuroshift.data.falcon_h1 import load_h1_cached

        root = REPO / d["root"]
        cache = REPO / d.get("cache", "data/cache")
        train_all = load_h1_cached(root, "held_in_calib", cache)
        test_split = d["test_split"]
        test_all = train_all if test_split == "held_in_calib" else load_h1_cached(root, test_split, cache)
        train = [s for s in train_all if s.session_id in d["train_sessions"]]
        test = [s for s in test_all if s.session_id in d["test_sessions"]]
        if d.get("max_test_bins"):
            test = [crop(s, int(d["max_test_bins"])) for s in test]
        manifest = REPO / d.get("manifest", "data/manifest.json")
        info = {
            "source": "falcon_h1",
            "train": [s.session_id for s in train],
            "test": [s.session_id for s in test],
            "test_split": test_split,
            "manifest_sha256": file_sha256(manifest) if manifest.exists() else None,
            "files": {s.session_id: list(s.source_files) for s in train + test},
        }
        if set(info["train"]) & set(info["test"]) and test_split == "held_in_calib":
            raise ValueError("train and test sessions overlap")
        return train, test, info
    raise ValueError(f"unknown data source {d['source']}")


def crop(s: Session, n: int) -> Session:
    """First n bins of a session (development streams matched to held-out length)."""
    from dataclasses import replace

    return Session(
        stream=replace(
            s.stream,
            spikes=s.stream.spikes[:n],
            trial_change=None if s.stream.trial_change is None else s.stream.trial_change[:n],
        ),
        labels=replace(s.labels, kinematics=s.labels.kinematics[:n], eval_mask=s.labels.eval_mask[:n]),
        split=s.split,
        source_files=s.source_files,
    )


def strategies(cfg: dict[str, Any]) -> list[StrategySpec]:
    gate_kw = cfg.get("gate", {})
    rn = RunningNormConfig(**cfg.get("adapter", {}))
    full = GateConfig(**gate_kw)
    out = [
        StrategySpec("A_static", adapt=False),
        StrategySpec("E_runnorm_ungated", adapt=True, gate=ungated_config(), adapter=rn),
        StrategySpec("F_runnorm_gated", adapt=True, gate=full, adapter=rn),
    ]
    if cfg.get("ablations", False):
        for flag in ("use_trigger", "use_acceptance_test", "use_bounds", "use_rollback"):
            out.append(
                StrategySpec(
                    f"F_minus_{flag[4:]}", adapt=True, gate=dataclasses.replace(full, **_off(flag)), adapter=rn
                )
            )
    return out


def _off(flag: str) -> dict[str, Any]:
    return {flag: False}


def check_frozen(cfg: dict[str, Any]) -> None:
    """Held-out runs must not start with any unfrozen (null) choice."""
    if cfg.get("protocol") != "heldout":
        return
    missing = [k for k, v in _flatten(cfg).items() if v is None]
    if missing:
        raise ValueError(f"held-out config has unfrozen values: {missing}")


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def run(cfg: dict[str, Any]) -> Path:
    check_frozen(cfg)
    # All randomness is seeded explicitly where used (data generation); no global RNG is read.
    train, test, data_info = load_data(cfg)
    fcfg = FeatureConfig(**cfg.get("features", {}))
    alpha = float(cfg.get("alpha", 1.0))
    window = int(cfg.get("window_bins", 50))
    horizon = int(cfg.get("horizon_bins", 500))

    t0 = time.perf_counter()
    decoder = fit_linear(train, fcfg, alpha)
    members = fit_ensemble(train, fcfg, alpha)
    fit_s = time.perf_counter() - t0
    y_train = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train])
    out_var = y_train.var(axis=0)

    out_dir = new_run_dir(REPO / cfg.get("results_dir", "results"), cfg["name"])
    write_json(out_dir / "config.json", cfg)
    write_json(out_dir / "environment.json", {"env": environment(), "git": git_state(REPO), "data": data_info})

    specs = strategies(cfg)
    budgets_s = cfg.get("label_budgets_s", [])
    session_rows: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    effect_rows: list[dict[str, Any]] = []
    events_f = open(out_dir / "events.jsonl", "w")
    preds_store: dict[str, np.ndarray] = {}
    tracemalloc.start()
    for sess in test:
        sm = smooth(sess.stream.spikes, fcfg)
        logs: dict[str, ReplayLog] = {}
        for spec in specs:
            # Labels are not passed: replay sees the NeuralStream only.
            log = replay(sess.stream, decoder, members, out_var, spec, window=window)
            logs[spec.name] = log
            preds_store[f"{sess.session_id}/{spec.name}"] = log.predictions.astype(np.float32)
            row = {
                "session": sess.session_id,
                "strategy": spec.name,
                "label_bins": 0,
                "r2": M.r2_falcon(log.predictions, sess.labels),
                **_events_summary(log),
                "median_ms_per_window": 1e3 * float(np.median(log.compute_s_per_window)),
                "p95_ms_per_window": 1e3 * float(np.percentile(log.compute_s_per_window, 95)),
            }
            row["per_axis"] = M.per_axis(log.predictions, sess.labels)
            if spec.adapt:
                row.update(M.state_vs_static(log, logs["A_static"], sess.labels, out_var))
                eff = M.update_effects(log, sess.labels, decoder, sm, out_var, horizon)
                row.update(M.summarise_effects(eff))
                for e in eff:
                    effect_rows.append({"session": sess.session_id, "strategy": spec.name, **e})
            session_rows.append(row)
            for ev in log.events:
                events_f.write(
                    json.dumps(
                        {
                            "session": sess.session_id,
                            "strategy": spec.name,
                            "window": ev.window,
                            "bin_end": ev.bin_end,
                            "action": ev.action,
                            "reasons": ev.reasons,
                            "n_clipped": ev.n_clipped,
                        }
                    )
                    + "\n"
                )
        # Reliability: do label-free scores of the static decoder predict its own window error?
        st = logs["A_static"]
        err = M.windowed_error(st, sess.labels, out_var)
        thr = cfg.get("error_threshold")
        if thr is None:  # development run: report the quantile, do not freeze here
            thr = float(np.nanquantile(err, 0.8))
        is_err = err > thr
        mag = np.array([float(np.mean(st.predictions[a:b] ** 2 / out_var)) for a, b in st.window_bounds])
        for name, score in (
            ("shift", st.shift),
            ("disagreement", st.disagreement),
            ("jump", st.jump),
            ("pred_magnitude", mag),
        ):
            detection_rows.append(
                {
                    "session": sess.session_id,
                    "score": name,
                    "threshold": thr,
                    **M.detection(np.where(np.isfinite(err), score, np.nan), is_err),
                }
            )
        np.savez_compressed(
            out_dir / f"windows_{sess.session_id}.npz",
            error=err,
            shift=st.shift,
            disagreement=st.disagreement,
            jump=st.jump,
            bounds=st.window_bounds,
        )
        # Mode C and oracle (label-reading references, reported separately)
        fs_alphas = [float(a) for a in cfg.get("fewshot_alphas", [alpha])]
        for b_s, fs_alpha in ((b, a) for b in budgets_s for a in fs_alphas):
            nb = int(round(b_s / sess.stream.bin_s))
            score_mask = np.arange(sess.stream.n_bins) >= int(round(max(budgets_s) / sess.stream.bin_s))
            for tag, refit in (("w", False), ("w+norm", True)):
                p = few_shot(decoder, sess, nb, fs_alpha, refit_norm=refit).predict_smoothed(sm)
                session_rows.append(
                    {
                        "session": sess.session_id,
                        "strategy": f"G_fewshot[{tag},a={fs_alpha:g}]_{b_s}s",
                        "label_bins": nb,
                        "r2": M.r2_falcon(p, sess.labels, score_mask),
                        "scored_after_s": max(budgets_s),
                    }
                )
        if cfg.get("oracle", True):
            p = oracle_predictions(sess, decoder, float(cfg.get("oracle_alpha", alpha)))
            session_rows.append(
                {
                    "session": sess.session_id,
                    "strategy": "H_oracle_retrospective",
                    "label_bins": sess.stream.n_bins,
                    "r2": M.r2_falcon(p, sess.labels),
                }
            )
            p = oracle_pooled_predictions(sess, train, decoder, alpha)
            session_rows.append(
                {
                    "session": sess.session_id,
                    "strategy": "H_oracle_pooled_retrospective",
                    "label_bins": sess.stream.n_bins,
                    "r2": M.r2_falcon(p, sess.labels),
                }
            )
        if budgets_s:  # static and adaptive scored on the same post-budget bins, for the Mode C table
            cut = np.arange(sess.stream.n_bins) >= int(round(max(budgets_s) / sess.stream.bin_s))
            for name, log in logs.items():
                session_rows.append(
                    {
                        "session": sess.session_id,
                        "strategy": name,
                        "label_bins": 0,
                        "r2": M.r2_falcon(log.predictions, sess.labels, cut),
                        "scored_after_s": max(budgets_s),
                    }
                )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    events_f.close()
    np.savez_compressed(out_dir / "predictions.npz", **preds_store)  # type: ignore[arg-type]
    write_json(out_dir / "sessions.json", session_rows)
    write_json(out_dir / "detection.json", detection_rows)
    write_json(out_dir / "effects.json", effect_rows)
    write_json(
        out_dir / "run.json",
        {
            "fit_seconds": fit_s,
            "runtime_seconds": time.perf_counter() - t0,
            "peak_traced_mb": peak / 1e6,
            "n_params": decoder.n_params(),
            "n_ensemble": len(members),
            "out_var": out_var,
        },
    )
    np.savez_compressed(out_dir / "decoder.npz", w=decoder.w, b=decoder.b, mean=decoder.norm.mean, std=decoder.norm.std)
    return out_dir


def _events_summary(log: ReplayLog) -> dict[str, int]:
    acts = [e.action for e in log.events]
    return {f"n_{a.lower()}": acts.count(a) for a in ("ACCEPT", "REJECT", "ROLLBACK", "CONTINUE", "OBSERVE", "FROZEN")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = run(cfg)
    print(out)


if __name__ == "__main__":
    main()
