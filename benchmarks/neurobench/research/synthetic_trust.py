"""One frozen synthetic study. This module has no neural-recording input argument or loader."""

from __future__ import annotations

import argparse
import json
import resource
import signal
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.neurobench.research.mathematical_checks import findings
from neuroshift.research.trust import Experts, FourRidges, PaidEvidence, ball, loss, solve
from neuroshift.telemetry.record import environment, file_sha256, git_state, new_run_dir, write_json

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/trust_synthetic.json"
BASE = ROOT / "results/research/historical_trust"
METHODS = [
    "source_only",
    "reset",
    "pooled",
    "recent",
    "bounded_prior",
    "fixed_025",
    "fixed_050",
    "fixed_075",
    "label_efficient_hedge",
    "label_efficient_fixed_share",
    "residual_CS_gate",
    "portfolio_gate",
]


def cpu() -> float:
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def features(seed: int, day: int, count: int, dimension: int, shift: float = 0) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, day + 10, 0]))
    z = rng.normal(size=(count, dimension))
    z[:, 2] += shift
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.column_stack([z, np.ones(count)]) / np.sqrt(2)


def noise(seed: int, day: int, count: int, stream: int, amplitude: float) -> np.ndarray:
    z = np.random.default_rng(np.random.SeedSequence([seed, day + 10, stream])).normal(size=(count, 2))
    return amplitude * z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-30)


def base_map(width: int) -> np.ndarray:
    w = np.zeros((width, 2))
    w[0, 0] = w[1, 1] = 0.5
    return w


def source_data(cfg: dict, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = features(seed, -1, cfg["source_labels"], cfg["feature_dimension"])
    y = x @ base_map(x.shape[1]) + noise(seed, -1, len(x), 1, 0.02)
    a = 10 * np.eye(x.shape[1]) + x.T @ x / cfg["noise_variance"]
    c = solve(a, x.T @ y / cfg["noise_variance"])
    return x, y, c


def generated_day(
    cfg: dict, seed: int, scenario: str, day: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stage = day - cfg["warmup_days"]
    angle, shift = 0.0, 0.0
    if stage >= 0:
        if scenario == "stable_covariate_shift":
            shift = 0.5 * np.sin(stage)
        elif scenario == "gradual_drift":
            angle = np.pi * stage / (cfg["assessment_days"] - 1)
        elif scenario == "abrupt_drift":
            angle = np.pi if stage >= cfg["assessment_days"] // 2 else 0.0
        elif scenario == "recurring_states":
            state = (stage // 2) % 2
            angle, shift = state * np.pi / 2, (2 * state - 1) * 0.8
        elif scenario == "misleading_history":
            angle = np.pi
    x = features(seed, day, cfg["rounds_per_day"], cfg["feature_dimension"], shift)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    mean = x @ (base_map(x.shape[1]) @ rotation)
    if stage >= 0 and scenario == "late_hidden_flip":
        mean[cfg["calibration_rounds"] :] *= -1
    if stage >= 0 and scenario == "support_gap":
        mean[x[:, 0] < 0] *= -1
    y = mean + noise(seed, day, len(x), 1, 0.02)
    feedback = y + noise(seed, day, len(x), 2, 0.25 if scenario == "noisy_feedback" else 0.0)
    assert np.linalg.norm(x, axis=1).max() <= 1 + 1e-12
    assert np.linalg.norm(feedback, axis=1).max() <= 1
    return x, y, feedback, mean


def predictions(core: np.ndarray, source: np.ndarray, weights: np.ndarray, flags: np.ndarray) -> np.ndarray:
    reset, bounded = core[0], core[3]
    result = [source, *core]
    result += [(1 - w) * reset + w * bounded for w in [0.25, 0.5, 0.75, *weights, *flags]]
    return np.asarray(result)


def run_case(
    cfg: dict, seed: int, scenario: str, budget: int, policy: str, source: np.ndarray, out: Path
) -> list[dict]:
    days, rounds = cfg["warmup_days"] + cfg["assessment_days"], cfg["rounds_per_day"]
    calibration, radius, variance = cfg["calibration_rounds"], cfg["prior_radius"], cfg["noise_variance"]
    nominal, floor = budget / calibration, budget / (2 * calibration)
    horizon = days * calibration
    eta = np.sqrt(2 * floor * np.log(2) / horizon)
    hedge, fixed_share = Experts(eta), Experts(eta, 1 / horizon)
    width = len(source)
    history = (np.zeros((width, width)), np.zeros_like(source))
    recent = (np.zeros((width, width)), np.zeros_like(source))
    old_queries = 0
    old_paid_normalized: list[float] = []
    data: dict[str, Any] = dict(
        x=np.zeros((days, rounds, width)),
        target=np.zeros((days, rounds, 2)),
        target_mean=np.zeros((days, rounds, 2)),
        feedback=np.full((days, rounds, 2), np.nan),
        core=np.zeros((days, rounds, 4, 2)),
        weights=np.zeros((days, rounds, 2)),
        flags=np.zeros((days, rounds, 2), dtype=bool),
        propensity=np.zeros((days, rounds)),
        queried=np.zeros((days, rounds), dtype=bool),
    )
    metrics = []
    for day in range(days):
        x, y, possible_feedback, mean = generated_day(cfg, seed, scenario, day)
        models = FourRidges(source, history, recent, radius, variance)
        historical_stake = 0.5 * float(np.clip(np.mean(old_paid_normalized), 0, 1)) if old_paid_normalized else 0.5
        evidence = PaidEvidence(radius, floor, cfg["alpha"], historical_stake)
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, day, budget, 10 + ["uniform", "disagreement"].index(policy)])
        )
        uniforms = rng.random(rounds)
        losses = np.zeros((rounds, len(METHODS)))
        paid_this_day = []
        for t in range(rounds):
            # This bound is known before the current feature and label. It is not
            # the observed-context disagreement used as an unsafe marginal scale.
            pre_x_scale = float(np.linalg.norm(models.coef[3] - models.coef[0]))
            core = models.predict(x[t])
            weight = np.array([hedge.weights[1], fixed_share.weights[1]])
            flag = np.array(evidence.decisions(), dtype=bool)
            pred = predictions(core, ball(x[t] @ source), weight, flag)
            losses[t] = loss(pred, y[t])  # evaluator only; never passed to learners
            data["x"][day, t], data["target"][day, t], data["target_mean"][day, t] = x[t], y[t], mean[t]
            data["core"][day, t], data["weights"][day, t], data["flags"][day, t] = core, weight, flag
            if t >= calibration:
                continue
            p = (
                nominal
                if policy == "uniform"
                else floor + nominal * min(1.0, np.linalg.norm(core[3] - core[0]) ** 2 / radius**2)
            )
            if scenario == "support_gap" and day >= cfg["warmup_days"]:
                p = 2 * nominal if x[t, 0] > 0 else 0.0
            queried = bool(uniforms[t] < p)
            feedback = possible_feedback[t] if queried else None
            data["propensity"][day, t], data["queried"][day, t] = p, queried
            observed_gain = evidence.observe(core[0], core[3], p, feedback, pre_x_scale)
            estimates = None
            if feedback is not None:
                assert observed_gain is not None
                data["feedback"][day, t] = feedback
                estimates = loss(core[[0, 3]], feedback) / p
                paid_this_day.append(observed_gain / pre_x_scale if pre_x_scale > 1e-12 else 0.0)
                models.observe(t, x[t], feedback)
            hedge.observe(estimates)
            fixed_share.observe(estimates)
        acquired = len(models.seen)
        for j, method in enumerate(METHODS):
            metrics.append(
                dict(
                    seed=seed,
                    scenario=scenario,
                    budget_expected=budget,
                    policy=policy,
                    day=day,
                    role="warmup" if day < cfg["warmup_days"] else "assessment",
                    method=method,
                    mean_loss=float(losses[:, j].mean()),
                    future_loss=float(losses[calibration:, j].mean()),
                    future_excess_vs_reset=float((losses[calibration:, j] - losses[calibration:, 1]).mean()),
                    current_queries=0 if method == "source_only" else acquired,
                    current_target_scalars=0 if method == "source_only" else acquired * 2,
                    historical_acquired_queries=0 if method == "source_only" else old_queries,
                    source_scalars=cfg["source_labels"] * 2,
                    prediction_coverage=1.0,
                    future_history_use=(
                        float(data["flags"][day, calibration:, 1].mean())
                        if method == "portfolio_gate"
                        else float(data["flags"][day, calibration:, 0].mean())
                        if method == "residual_CS_gate"
                        else None
                    ),
                    evidence_valid=bool(evidence.valid),
                    theoretical_future_safety_claim=False,
                )
            )
        recent = models.current_gram.copy(), models.current_cross.copy()
        history = history[0] + recent[0], history[1] + recent[1]
        old_queries += acquired
        old_paid_normalized.extend(paid_this_day)
    name = f"{scenario}_seed{seed}_B{budget}_{policy}"
    np.savez_compressed(out / (name + ".npz"), **data)
    write_json(out / (name + "_rows.json"), metrics)
    return metrics


def scalar_stress(cfg: dict, out: Path) -> dict:
    cases = ["null", "helpful", "harmful", "late_flip", "feedback_bias", "propensity_mismatch"]
    rows, arrays = [], {}
    n, radius = cfg["verification_rounds"], cfg["prior_radius"]
    for case_id, case in enumerate(cases):
        for p in [0.125, 1.0]:
            for seed in range(cfg["verification_seeds"]):
                rng = np.random.default_rng(np.random.SeedSequence([seed, case_id, int(p * 1000), 991]))
                mean = (
                    np.zeros(n)
                    if case == "null"
                    else np.full(n, -0.2 if case in ["harmful", "feedback_bias", "propensity_mismatch"] else 0.2)
                )
                if case == "late_flip":
                    mean[n // 2 :] = -0.2
                true_gain = radius * (2 * (rng.random(n) < (mean / radius + 1) / 2) - 1)
                feedback_gain = -true_gain if case == "feedback_bias" else true_gain.copy()
                actual_p = np.where(feedback_gain > 0, min(1.0, 2 * p), 0.0) if case == "propensity_mismatch" else p
                q = rng.random(n) < actual_p
                # Scalar score observation: each synthetic target below gives the
                # exact desired gain for fixed predictions r=-1/2, h=+1/2.
                # Targets +/-1 make normalized gain +/-1/2. Their disagreement
                # scale is one, separate from the ridge prior-radius setting.
                evidence = PaidEvidence(1.0, p, cfg["alpha"], 0.5)
                estimates, lower, evalues = [], [], []
                for t in range(n):
                    feedback = np.array([2 * feedback_gain[t], 0.0]) if q[t] else None
                    evidence.observe(np.array([-0.5, 0.0]), np.array([0.5, 0.0]), p, feedback)
                    estimates.append(evidence.sum_z / evidence.n)
                    lower.append(evidence.lower())
                    evalues.append(evidence.log_portfolio())
                target_average = np.cumsum(mean) / np.arange(1, n + 1)
                observed_average = -target_average if case == "feedback_bias" else target_average
                shift = np.asarray(estimates) - np.asarray(lower)
                positive = np.asarray(lower) > 0
                cumulative_queries = np.cumsum(q)
                for target_name, truth in [("true_average", target_average), ("proxy_average", observed_average)]:
                    covered = bool(np.all(np.abs(np.asarray(estimates) - truth) <= shift + 1e-12))
                    rows.append(
                        dict(
                            case=case,
                            p=p,
                            seed=seed,
                            estimand=target_name,
                            all_time_covered=covered,
                            assumptions_hold=case not in ["feedback_bias", "propensity_mismatch"]
                            or target_name == "proxy_average"
                            and case == "feedback_bias",
                            queries=int(q.sum()),
                            portfolio_crossed=bool(max(evalues) >= np.log(1 / cfg["alpha"])),
                            positive_lower_at_10_queries=bool(np.any(positive & (cumulative_queries <= 10))),
                            positive_lower_at_20_queries=bool(np.any(positive & (cumulative_queries <= 20))),
                            forecast_stationary=case != "late_flip",
                            final_lower=float(lower[-1]),
                            final_target_mean=float(mean[-1]),
                            final_average=float(target_average[-1]),
                            final_log_portfolio=float(evalues[-1]),
                        )
                    )
                key = f"{case}_p{int(p * 1000)}_seed{seed}"
                arrays[key + "_true"] = true_gain
                arrays[key + "_feedback"] = feedback_gain
                arrays[key + "_q"] = q
    np.savez_compressed(out / "scalar_stress.npz", **arrays)
    write_json(out / "scalar_stress.json", rows)
    return dict(cases=len(cases), trajectories=len(cases) * 2 * cfg["verification_seeds"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    state = git_state(ROOT)
    if state["dirty"] or not cfg["approved_synthetic"] or cfg["approved_neural_data"]:
        raise PermissionError("committed synthetic-only authorization required")
    if not cfg["frozen_sha256"]:
        raise PermissionError("empty scientific freeze")
    for name, expected in cfg["frozen_sha256"].items():
        if file_sha256(ROOT / name) != expected:
            raise ValueError("frozen scientific input changed")
    if any(BASE.glob("*_synthetic")):
        raise RuntimeError("synthetic attempt already exists; stop for review")
    out = new_run_dir(BASE, "synthetic")
    start, wall = cpu(), time.monotonic()

    def stop(_signum, _frame):
        raise TimeoutError("synthetic CPU budget exhausted")

    signal.signal(signal.SIGPROF, stop)
    signal.setitimer(signal.ITIMER_PROF, cfg["CPU_ceiling"])
    write_json(out / "environment.json", dict(environment=environment(), git=state, config=cfg))
    all_rows: list[dict] = []
    try:
        with threadpool_limits(limits=1):
            write_json(out / "mathematical_witnesses.json", findings())
            sources = {}
            for seed in cfg["seeds"]:
                x, y, c = source_data(cfg, seed)
                sources[seed] = c
                np.savez_compressed(out / f"source_seed{seed}.npz", x=x, y=y, coef=c)
            for scenario in cfg["scenarios"]:
                for seed in cfg["seeds"]:
                    for budget in cfg["expected_queries"]:
                        for policy in cfg["query_policies"]:
                            all_rows.extend(run_case(cfg, seed, scenario, budget, policy, sources[seed], out))
                            size = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
                            if size > cfg["artifact_byte_ceiling"] or cpu() - start > cfg["CPU_ceiling"]:
                                raise RuntimeError("frozen synthetic resource limit")
            stress = scalar_stress(cfg, out)
        write_json(out / "rows.json", all_rows)
        write_json(
            out / "status.json",
            dict(
                status="completed",
                real_recording_reads=0,
                protected_reads=0,
                new_neural_model_fits=0,
                simulated_source_fits=len(sources),
                cells=len(cfg["scenarios"])
                * len(cfg["seeds"])
                * len(cfg["expected_queries"])
                * len(cfg["query_policies"]),
                scalar_stress=stress,
            ),
        )
    except Exception as exc:
        write_json(
            out / "status.json",
            dict(
                status="failed",
                error=str(exc),
                traceback=traceback.format_exc(),
                real_recording_reads=0,
                protected_reads=0,
            ),
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        write_json(
            out / "resources.json",
            dict(
                CPU_seconds=cpu() - start,
                wall_seconds=time.monotonic() - wall,
                artifact_bytes=sum(p.stat().st_size for p in out.iterdir() if p.is_file()),
                peak_RSS_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                new_dependencies=0,
                downloads=0,
                real_recording_reads=0,
            ),
        )
    print(out)


if __name__ == "__main__":
    main()
