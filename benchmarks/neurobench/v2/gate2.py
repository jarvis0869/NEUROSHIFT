"""Two committed freezes: permitted design, then a single Gate 2 assessment pass."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import resource
import signal
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.neurobench.v2.gate1 import load_allowed, sha
from benchmarks.neurobench.v2.gate2_h5 import fit_h5, replay_h5
from benchmarks.neurobench.v2.gate2_metrics import cross_fitted_targets, errors, policy_row, thresholds
from benchmarks.neurobench.v2.gate2_models import (
    bank,
    fit_source,
    inputs,
    install_verifier,
    neural_fit,
    observed,
    probability_fit,
    read_probability,
    save_probability,
    verifier,
)
from neuroshift.data.types import Session
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json
from neuroshift.v2.correction import (
    FeedbackEvent,
    candidates,
    delayed_binary,
    delayed_choices,
    feedback_replay,
    multiplier,
    online_random,
    reduce_windows,
    residual_fit,
    residual_predict,
)

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/v2/gate2.json"
NAMES = [
    "U",
    "rho25",
    "rho50",
    "rho75",
    "rho100",
    "static",
    "ungated_gain",
    "wrong_2x",
    "wrong_rotation",
    "zero",
    "source_mean",
]


def cpu() -> float:
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


class Budget:
    def __init__(self, out: Path, cfg: dict[str, Any]):
        self.out, self.cfg, self.start, self.wall = out, cfg, cpu(), time.monotonic()
        self.previous = sum(json.loads(p.read_text())["cpu_seconds"] for p in out.parent.glob("*/resources.json"))
        self.remaining = cfg["budget"]["cpu_seconds"] - self.previous - cfg["budget"]["engineering_reserve"]
        used = resource.getrusage(resource.RUSAGE_SELF)
        limit = int(used.ru_utime + used.ru_stime + max(1, self.remaining))
        signal.signal(signal.SIGXCPU, self.stop)
        resource.setrlimit(resource.RLIMIT_CPU, (limit, limit + 2))
        self.check()

    @staticmethod
    def stop(_s: int, _f: Any) -> None:
        raise RuntimeError("Gate 2 CPU cap reached")

    def record(self) -> dict[str, Any]:
        return dict(
            cpu_seconds=cpu() - self.start,
            wall_seconds=time.monotonic() - self.wall,
            previous_cpu_seconds=self.previous,
            artifact_bytes=sum(p.stat().st_size for p in self.out.parent.rglob("*") if p.is_file()),
            limit=self.cfg["budget"],
        )

    def check(self) -> None:
        r = self.record()
        if r["cpu_seconds"] >= self.remaining or r["artifact_bytes"] >= self.cfg["budget"]["scratch_bytes"]:
            raise RuntimeError("Gate 2 resource budget exhausted")


def arrays(path: Path) -> dict[str, Any]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def save(path: Path, values: dict[str, Any]) -> None:
    np.savez_compressed(path, **values)


def prediction_bank(p: dict[str, np.ndarray], b: dict[str, Any], cap: float, rate: float) -> np.ndarray:
    q = bank(p, cap, rate)
    return np.concatenate([q, np.zeros_like(p["u"])[:, None], np.broadcast_to(b["ym"], p["u"].shape)[:, None]], axis=1)


def mask(s: Session) -> np.ndarray:
    return s.labels.eval_mask & (np.arange(s.stream.n_bins) >= 3000)


def ensure_assessment_unspent(results: Path) -> None:
    if any(p.is_dir() for p in results.glob("*_assessment")):
        raise PermissionError("Gate 2 assessment already attempted; stop for owner review and an approved amendment")


def design_allocation(
    out: Path,
    allocation: str,
    sessions: list[Session],
    a: np.ndarray,
    bchannels: np.ndarray,
    cfg: dict[str, Any],
    budget: Budget,
) -> dict[str, Any]:
    print("design", allocation, flush=True)
    source = fit_source(sessions[:3], a, bchannels)
    save(out / f"{allocation}_source_initial.npz", source)
    s = sessions[3]
    p = inputs(s.stream.spikes, source)
    y = s.labels.kinematics
    m = mask(s)
    settings: dict[str, Any] = dict(allocation=allocation, a=a.tolist(), b=bchannels.tolist(), residual={})
    residual_rows = []
    residual_models = {}
    design_score = m & (np.arange(len(m)) >= 3500)
    for seconds in cfg["prefix_seconds"]:
        idx = np.flatnonzero(s.labels.eval_mask & (np.arange(len(m)) < seconds * 50) & (np.arange(len(m)) >= 24))
        for lam in cfg["residual_lambdas"]:
            d = residual_fit(p["x"][idx], (y[idx] - p["u"][idx]) / source["ys"], lam)
            pred = residual_predict(p["x"], p["u"], d, source["ys"])
            score = 1 - np.sum((y[design_score] - pred[design_score]) ** 2) / np.sum(
                (y[design_score] - y[design_score].mean(0)) ** 2
            )
            residual_rows.append(dict(prefix_s=seconds, lam=lam, r2=float(score), calibration_bins=len(idx)))
            residual_models[f"prefix{seconds}_lambda{lam}"] = d
            budget.check()
        rows = [r for r in residual_rows if r["prefix_s"] == seconds]
        best = max(rows, key=lambda r: r["r2"])
        settings["residual"][str(seconds)] = best
    write_json(out / f"{allocation}_residual_selection.json", residual_rows)
    save(out / f"{allocation}_design_residual_models.npz", residual_models)
    correction_rows = []
    for cap, rate in itertools.product(cfg["caps"], cfg["rates"]):
        q = prediction_bank(p, source, cap, rate)
        e = errors(y, q, m, source["ys"] ** 2)
        for strength in range(1, 5):
            row = policy_row(e, np.full(len(e["count"]), strength))
            correction_rows.append(
                dict(cap=cap, rate=rate, strength=strength, objective=row["r2"] - 0.1 * row["harmful_share"], **row)
            )
    best = max(correction_rows, key=lambda r: r["objective"])
    settings.update(cap=best["cap"], rate=best["rate"], fixed_strength=best["strength"])
    write_json(out / f"{allocation}_correction_grid.json", correction_rows)
    q = prediction_bank(p, source, settings["cap"], settings["rate"])
    e = errors(y, q, m, source["ys"] ** 2)
    final = fit_source(sessions, a, bchannels)
    if len(bchannels):
        h = p["history"]
        z = observed(s.stream.spikes, source)
        target = (y - source["ym"]) / source["ys"]
        first = s.labels.eval_mask & (np.arange(len(m)) >= 3000) & (np.arange(len(m)) < len(m) // 2)
        second = s.labels.eval_mask & (np.arange(len(m)) >= len(m) // 2 + 500)
        selection = []
        all_params = []
        for lam in cfg["verifier_lambdas"]:
            params = neural_fit(sessions[:3], source, lam)
            hw, hb, cw, cb, _, _ = params
            er = z - (np.c_[h, target] @ cw + cb)
            loss = float(np.mean(er[first] ** 2))
            hv = np.maximum(np.mean((z[second] - (h @ hw + hb)[second]) ** 2, axis=0), 0.01)
            cv = np.maximum(np.mean(er[second] ** 2, axis=0), 0.01)
            selection.append(dict(lam=lam, design_neural_mse=loss))
            all_params.append((params, (hv, cv)))
            budget.check()
        chosen = int(np.argmin([r["design_neural_mse"] for r in selection]))
        settings["verifier"] = selection[chosen]
        params, variances = all_params[chosen]
        install_verifier(source, params, variances)
        install_verifier(final, neural_fit(sessions, final, selection[chosen]["lam"]), variances)
        save(out / f"{allocation}_source_initial.npz", source)
        write_json(out / f"{allocation}_verifier_selection.json", selection)
        ll, hl, il = verifier(source).scores(h, z, q)
        scores = reduce_windows(ll)
        adv = scores - scores[:, [0]]
        utility = e["mse"][:, [0]] - e["mse"]
        positive = adv[e["eligible"], 1:5].max(1)
        positive = positive[positive >= 0]
        margins = sorted(
            set([0.0] + [float(np.quantile(positive, v)) for v in cfg["margin_quantiles"]] if len(positive) else [0.0])
        )
        grid = []
        for margin in margins:
            choices, _ = delayed_choices(adv[:, :5], margin)
            row = policy_row(e, choices)
            grid.append(dict(margin=margin, **row))
        feasible = [
            r
            for r in grid
            if r["coverage"] >= 0.2 and r["harmful_acceptance"] is not None and r["harmful_acceptance"] <= 0.1
        ]
        pool = feasible or [r for r in grid if r["coverage"] >= 0.2] or grid
        selected = max(pool, key=lambda r: r["r2"])
        settings["margin"] = selected["margin"]
        settings["design_safety_feasible"] = bool(feasible)
        settings["design_coverage"] = selected["coverage"]
        write_json(out / f"{allocation}_margin_grid.json", grid)
        features = p["features"]
        # Baselines predict future-window utility, never same-window labels at inference.
        usable = e["eligible"][1:] & np.isfinite(utility[1:, 6]) & (np.abs(utility[1:, 6]) > 0.02)
        for name, cols in [("movement", [0, 1]), ("timeshift", [0, 1, 2, 3])]:
            model = probability_fit(features[:-1][usable][:, cols], utility[1:, 6][usable] > 0)
            save_probability(final, name, model)
            final[name + "_fit_examples"] = np.array([int(usable.sum()), int((utility[1:, 6][usable] > 0).sum())])
        detection = errors(y, q, m, final["ys"] ** 2)
        for name, cols in [("ranking_movement", [0, 1]), ("ranking_timeshift", [0, 1, 2, 3])]:
            xx = np.broadcast_to(features[:, None, cols], (len(features), 2, len(cols)))
            vv = utility[:, [5, 6]]
            valid_rank = np.broadcast_to(e["eligible"][:, None], vv.shape) & (np.abs(vv) > 0.02)
            save_probability(final, name, probability_fit(xx[valid_rank], vv[valid_rank] > 0))
            final[name + "_fit_examples"] = np.array([int(valid_rank.sum()), int((vv[valid_rank] > 0).sum())])
        target_error = cross_fitted_targets(detection["energy"], detection["mse"][:, 5], e["eligible"])
        edge, cut = thresholds(detection["energy"], detection["mse"][:, 5], e["eligible"])
        final["energy_edges"], final["error_cuts"] = edge, cut
        final["feedback_error_cut"] = np.median(detection["mse"][e["eligible"], 5])
        error_x = np.c_[
            -scores[:, 0], reduce_windows(hl), features[:, 0], features[:, 1], features[:, 3], features[:, 2]
        ]
        for name, x in [("error", error_x), ("error_movement", features[:, :2]), ("error_timeshift", features)]:
            save_probability(final, name, probability_fit(x[e["eligible"]], target_error[e["eligible"]]))
        primary = np.array([5, 6])
        valid = np.broadcast_to(e["eligible"][:, None], utility[:, primary].shape) & (
            np.abs(utility[:, primary]) > 0.02
        )
        save_probability(
            final, "score_calibration", probability_fit(adv[:, primary][valid, None], utility[:, primary][valid] > 0)
        )
        save(
            out / f"{allocation}_design_scores.npz",
            dict(
                scores=scores,
                history=reduce_windows(hl),
                intercept=reduce_windows(il),
                features=features,
                utility=utility,
                error_target=target_error,
                energy=detection["energy"],
                eligible=e["eligible"],
            ),
        )
    save(out / f"{allocation}_source_final.npz", final)
    save(
        out / f"{allocation}_design_predictions.npz",
        dict(labels=y, bank=q, mask=m, var=source["ys"] ** 2, gain=p["gain"]),
    )
    write_json(out / f"{allocation}_settings.json", settings)
    return settings


def simulate_events(
    y: np.ndarray,
    q: np.ndarray,
    eval_mask: np.ndarray,
    var: np.ndarray,
    e: dict[str, np.ndarray],
    kind: str,
    interval: int,
    delay: int,
    noise: float,
    seed: int,
    cut: float,
) -> tuple[list[FeedbackEvent], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    events = []
    schedule = []
    for order, k in enumerate(range(interval - 1, len(e["count"]), interval)):
        a, b = k * 50, min((k + 1) * 50, len(y))
        m = eval_mask[a:b]
        selected = (order % 4) + 1 if kind != "error" else order % 5
        entry: dict[str, Any] = dict(
            window=k, available_window=k + delay, candidate=selected, eligible=bool(m.sum() >= 25)
        )
        if m.sum() < 25:
            schedule.append(entry)
            continue
        if kind == "anchor":
            i = a + int(np.flatnonzero(m)[-1])
            label = y[i] + rng.normal(0, noise * np.sqrt(var))
            err = np.mean((label - q[i, :5]) ** 2 / var, axis=1)
            payload = err[0] - err
            entry.update(anchor_bin=i, revealed_noisy_anchor=label.tolist())
        else:
            losses = np.mean((y[a:b][m, None, :] - q[a:b, :5][m]) ** 2 / var, axis=(0, 2))
            value = losses[selected] < losses[0] if kind == "preference" else losses[selected] > cut
            flip = bool(rng.random() < noise)
            payload = np.array([float(bool(value) ^ flip)])
            entry["flip"] = flip
        entry["payload"] = payload.tolist()
        schedule.append(entry)
        events.append(FeedbackEvent(k, k + delay, kind, selected, payload))
    return events, schedule


def assessment_allocation(
    out: Path,
    design: Path,
    allocation: str,
    s: Session,
    setting: dict[str, Any],
    cfg: dict[str, Any],
    budget: Budget,
) -> None:
    print("assessment", s.session_id, allocation, flush=True)
    folder = out / (s.session_id + "_" + allocation)
    folder.mkdir()
    b = arrays(design / f"{allocation}_source_final.npz")
    p = inputs(s.stream.spikes, b)
    q = prediction_bank(p, b, setting["cap"], setting["rate"])
    y = s.labels.kinematics
    m = mask(s)
    e = errors(y, q, m, b["ys"] ** 2)
    windows = len(e["count"])
    save(
        folder / "prediction_bank.npz",
        dict(
            labels=y,
            bank=q,
            mask=m,
            eval_mask=s.labels.eval_mask,
            var=b["ys"] ** 2,
            raw_gain=p["gain"],
            features=p["features"],
        ),
    )
    rows = []
    actions = {}
    events_log = {}

    def add(name: str, choice: np.ndarray, kind: str = "base", other: np.ndarray | None = None) -> None:
        ee = e if other is None else errors(y, other, m, b["ys"] ** 2)
        rows.append(
            dict(session=s.session_id, allocation=allocation, method=name, bank_kind=kind, **policy_row(ee, choice))
        )
        actions[name] = choice.astype(np.uint8)

    for idx, name in enumerate(NAMES):
        add(name, np.full(windows, idx))
    add("fixed_selected", np.full(windows, setting["fixed_strength"]))
    add("retrospective_oracle", np.argmin(np.nan_to_num(e["mse"][:, :5], nan=np.inf), axis=1))
    privileged = errors(y, q, s.labels.eval_mask, b["ys"] ** 2)
    previous_best = np.argmin(np.nan_to_num(privileged["mse"][:, :5], nan=np.inf), axis=1)
    add("previous_window_label_oracle", np.r_[0, previous_best[:-1]])
    # Calibration is explicitly supervised and only the committed prefix is revealed.
    for seconds in cfg["prefix_seconds"]:
        selected = setting["residual"][str(seconds)]["lam"]
        ii = np.flatnonzero(s.labels.eval_mask & (np.arange(len(y)) < seconds * 50) & (np.arange(len(y)) >= 24))
        d = residual_fit(p["x"][ii], (y[ii] - p["u"][ii]) / b["ys"], selected)
        pred = residual_predict(p["x"], p["u"], d, b["ys"])
        save(folder / f"supervised_prefix{seconds}.npz", dict(delta=d, predictions=pred, indices=ii))
        er = errors(y, np.stack([p["u"], pred], axis=1), m, b["ys"] ** 2)
        rows.append(
            dict(
                session=s.session_id,
                allocation=allocation,
                method=f"supervised_residual_{seconds}s",
                prefix_s=seconds,
                calibration_label_vectors=len(ii),
                lam=selected,
                **policy_row(er, np.ones(windows, dtype=int)),
            )
        )
        budget.check()
    if allocation != "all":
        ll, hl, il = verifier(b).scores(p["history"], observed(s.stream.spikes, b), q)
        scores = reduce_windows(ll)
        history = reduce_windows(hl)
        intercept = reduce_windows(il)
        adv = scores - scores[:, [0]]
        choices, log = delayed_choices(adv[:, :5], setting["margin"])
        add("verified", choices)
        events_log["verified"] = log
        for name, kw in [("no_abstention", dict(abstain=False)), ("no_rollback", dict(rollback=False))]:
            ch, log = delayed_choices(adv[:, :5], setting["margin"], **kw)
            add(name, ch)
            events_log[name] = log
        ch, log = delayed_choices(np.zeros_like(adv[:, :5]), setting["margin"])
        add("history_only_verifier", ch)
        events_log["history_only_verifier"] = log
        for name, cap, rate in [("no_bounds", 10.0, 1e12), ("no_rate_limit", setting["cap"], 1e12)]:
            # No bounds means the original nonnegative source table, with no artificial cap.
            alt = q.copy()
            gain = p["gain"] if name == "no_bounds" else multiplier(p["gain"], cap, rate)
            alt[:, :5] = candidates(p["u"], gain, np.arange(5) / 4)
            alt_ll = reduce_windows(verifier(b).scores(p["history"], observed(s.stream.spikes, b), alt)[0])
            alt_adv = alt_ll - alt_ll[:, [0]]
            ch, log = delayed_choices(alt_adv[:, :5], setting["margin"])
            add(name, ch, name, alt)
            events_log[name] = log
        probabilities = {}
        for name, cols in [("movement", [0, 1]), ("timeshift", [0, 1, 2, 3])]:
            prob = read_probability(b, name).predict(p["features"][:, cols])
            probabilities[name] = prob
            add(name + "_gate", delayed_binary(prob, setting["fixed_strength"]))
        valid_idx = np.flatnonzero(e["eligible"])
        accepted = choices[valid_idx][choices[valid_idx] > 0]
        for seed in cfg["seeds"]:
            rng = np.random.default_rng(seed)
            ch = np.zeros(windows, dtype=int)
            if len(accepted):
                ch[rng.choice(valid_idx, len(accepted), replace=False)] = rng.permutation(accepted)
            add(f"matched_random_{seed}", ch)
            ch = online_random(windows, setting["design_coverage"], setting["fixed_strength"], seed)
            add(f"online_random_{seed}", ch)
        for name, cols in [("ranking_movement", [0, 1]), ("ranking_timeshift", [0, 1, 2, 3])]:
            probabilities[name] = read_probability(b, name).predict(p["features"][:, cols])
        error_x = np.c_[
            -scores[:, 0], history, p["features"][:, 0], p["features"][:, 1], p["features"][:, 3], p["features"][:, 2]
        ]
        for name, x in [
            ("error", error_x),
            ("error_movement", p["features"][:, :2]),
            ("error_timeshift", p["features"]),
        ]:
            probabilities[name] = read_probability(b, name).predict(x)
        probabilities["score_calibration"] = (
            read_probability(b, "score_calibration").predict(adv[:, [5, 6]].reshape(-1, 1)).reshape(windows, 2)
        )
        save(folder / "scores.npz", dict(conditional=scores, history=history, intercept=intercept, **probabilities))
        with gzip.open(folder / "events.json.gz", "wt") as f:
            json.dump(events_log, f)
        feedback_rows = []
        feedback_actions = {}
        with gzip.open(folder / "feedback_events.jsonl.gz", "wt") as f:
            for kind, interval, delay, noise, seed in itertools.product(
                cfg["feedback_types"],
                cfg["feedback_intervals"],
                cfg["feedback_delays"],
                cfg["feedback_noise"],
                cfg["seeds"],
            ):
                key = f"{kind}_interval{interval}_delay{delay}_noise{noise}_seed{seed}"
                events, schedule = simulate_events(
                    y,
                    q,
                    s.labels.eval_mask,
                    b["ys"] ** 2,
                    e,
                    kind,
                    interval,
                    delay,
                    noise,
                    seed,
                    float(b["feedback_error_cut"]),
                )
                ch, updates = feedback_replay(events, kind, windows)
                row = dict(
                    session=s.session_id,
                    allocation=allocation,
                    method=key,
                    kind=kind,
                    interval_s=interval,
                    delay_s=delay,
                    noise=noise,
                    seed=seed,
                    queries=len(events),
                    arrived_queries=sum(ev.available_window < windows for ev in events),
                    scored_period_queries=sum(ev.observed_window >= 60 for ev in events),
                    semantic_units_per_query=7 if kind == "anchor" else 1,
                    **policy_row(e, ch),
                )
                feedback_rows.append(row)
                feedback_actions[key] = ch.astype(np.uint8)
                f.write(json.dumps(dict(policy=key, schedule=schedule, updates=updates)) + "\n")
                if len(feedback_rows) % 27 == 0:
                    budget.check()
        save(folder / "feedback_actions.npz", feedback_actions)
        write_json(folder / "feedback_rows.json", feedback_rows)
    else:
        h5 = arrays(design / "historical_h5.npz")
        pred = replay_h5(s, h5)
        save(folder / "historical_h5_predictions.npz", dict(predictions=pred))
        er = errors(y, np.stack([p["u"], pred], axis=1), m, b["ys"] ** 2)
        rows.append(
            dict(
                session=s.session_id,
                allocation=allocation,
                method="historical_H5_normalization_gate",
                **policy_row(er, np.ones(windows, dtype=int)),
            )
        )
    save(folder / "actions.npz", actions)
    write_json(folder / "rows.json", rows)
    budget.check()


def run(stage: str, design: Path | None) -> Path:
    warnings.simplefilter("error", RuntimeWarning)
    cfg = json.loads(CONFIG.read_text())
    meta = json.loads((ROOT / cfg["manifest"]).read_text())
    state = git_state(ROOT)
    if state["dirty"]:
        raise RuntimeError("commit protocol, code and configurations before execution")
    if stage == "assessment":
        ensure_assessment_unspent(ROOT / "results/v2/gate2")
        if design is None:
            raise ValueError("committed design freeze required")
        freeze = json.loads((ROOT / "configs/v2/gate2_assessment.json").read_text())
        if sha(CONFIG) != freeze["config_sha256"] or sha(ROOT / cfg["protocol"]) != freeze["protocol_sha256"]:
            raise ValueError("configuration or protocol differs from the assessment freeze")
        if freeze["design_path"] != str(design.relative_to(ROOT)):
            raise ValueError("wrong design freeze")
        for name, expected in freeze["sha256"].items():
            if sha(design / name) != expected:
                raise ValueError("changed design artifact")
        selection = json.loads((design / "selection.json").read_text())
    else:
        selection = {}
    out = new_run_dir(ROOT / "results/v2/gate2", stage)
    budget = Budget(out, cfg)
    read_log: list[dict[str, Any]] = []
    write_json(
        out / "environment.json",
        dict(
            git=state,
            environment=environment(),
            stage=stage,
            config_sha256=sha(CONFIG),
            manifest_sha256=sha(ROOT / cfg["manifest"]),
            design_path=str(design) if design else None,
        ),
    )
    write_json(out / "config.json", cfg)
    write_json(out / "input_manifest.json", meta)
    (out / "package_freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    status: dict[str, Any] = dict(status="running", stage=stage, Gate3_executed=False)
    try:
        with threadpool_limits(limits=1):
            sessions = load_allowed(cfg["final_sources"] if stage == "design" else cfg["assessment"], meta, read_log)
            if stage == "design":
                for allocation in cfg["allocations"]:
                    bc = (
                        np.array([], dtype=int)
                        if allocation == "all"
                        else np.array(meta["channel_partitions"][int(allocation[1:])], dtype=int)
                    )
                    a = np.setdiff1d(np.arange(176), bc)
                    selection[allocation] = design_allocation(out, allocation, sessions, a, bc, cfg, budget)
                    write_json(out / "selection.json", selection)
                    budget.check()
                h5, ledger = fit_h5(sessions)
                save(out / "historical_h5.npz", h5)
                write_json(out / "historical_h5_fit_ledger.json", ledger)
            else:
                for s in sessions:
                    for allocation in cfg["allocations"]:
                        assessment_allocation(out, design, allocation, s, selection[allocation], cfg, budget)  # type: ignore[arg-type]
        status["status"] = "completed"
    except BaseException as exc:
        status.update(status="failed", exception=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        write_json(out / "status.json", status)
        write_json(out / "read_log.json", read_log)
        write_json(out / "resources.json", budget.record())
        print("RUN_DIRECTORY=" + str(out), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["design", "assessment"])
    ap.add_argument("--design", type=Path)
    args = ap.parse_args()
    run(args.stage, args.design)


if __name__ == "__main__":
    main()
