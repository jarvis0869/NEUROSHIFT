"""Independent synthetic reconstruction. Does not import the learner or generator."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import signal
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from neuroshift.telemetry.record import file_sha256, git_state, new_run_dir, write_json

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


def project(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(1, np.sqrt((v * v).sum(axis=-1, keepdims=True)))


def bound(n: int, radius: float, p: float, alpha: float) -> float:
    if n == 0:
        return np.inf
    a = np.log(np.pi**2 * n**2 / (3 * alpha))
    return float((np.sqrt(n * radius**2 * a / (2 * p)) + radius * (1 + 1 / p) * a / 3) / n)


class Checks:
    def __init__(self):
        self.count = 0
        self.max_error = 0.0

    def same(self, actual, expected, tolerance: float = 2e-10) -> None:
        aa, bb = np.asarray(actual), np.asarray(expected)
        if aa.shape != bb.shape:
            raise AssertionError("reconstruction shape mismatch")
        error = float(np.max(np.abs(aa.astype(float) - bb.astype(float)))) if aa.size else 0.0
        self.max_error = max(self.max_error, error)
        self.count += 1
        if not np.isfinite(error) or error > tolerance:
            raise AssertionError(f"independent mismatch {error} > {tolerance}")


def reconstruct_case(cfg: dict, data: dict, source: np.ndarray, info: dict, checks: Checks) -> list[dict]:
    days, rounds, width = data["x"].shape
    variance, radius, alpha = cfg["noise_variance"], cfg["prior_radius"], cfg["alpha"]
    cutoff, budget, policy = cfg["calibration_rounds"], info["budget_expected"], info["policy"]
    floor, nominal = budget / (2 * cutoff), budget / cutoff
    eta, share = np.sqrt(2 * floor * np.log(2) / (days * cutoff)), 1 / (days * cutoff)
    weights = np.ones((2, 2)) / 2
    gh, hh = np.zeros((width, width)), np.zeros_like(source)
    gr, hr = gh.copy(), hh.copy()
    old_scores: list[float] = []
    old_queries = 0
    rows = []
    for day in range(days):
        historical = np.linalg.solve(10 * np.eye(width) + gh, 10 * source + hh)
        d = historical - source
        center = source + d * min(1, radius / max(np.linalg.norm(d), 1e-30))
        bases_a = np.array([10 * np.eye(width) + g for g in [np.zeros_like(gh), gh, gr, np.zeros_like(gh)]])
        bases_b = np.array([10 * source, 10 * source + hh, 10 * source + hr, 10 * center])
        gq, hq = np.zeros_like(gh), np.zeros_like(hh)
        n, sum_z, sum_normalized = 0, 0.0, 0.0
        log_e = np.zeros(2)
        historical_stake = 0.5 * float(np.clip(np.mean(old_scores), 0, 1)) if old_scores else 0.5
        valid, new_scores = True, []
        rng = np.random.default_rng(
            np.random.SeedSequence([info["seed"], day, budget, 10 + ["uniform", "disagreement"].index(policy)])
        )
        uniforms = rng.random(rounds)
        all_loss = np.zeros((rounds, len(METHODS)))
        queried = 0
        flags_last = np.zeros(2, dtype=bool)
        for t in range(rounds):
            coefs = np.linalg.solve(bases_a + gq, bases_b + hq)
            x = data["x"][day, t]
            core = project(np.einsum("p,kpo->ko", x, coefs))
            checks.same(core, data["core"][day, t])
            flags = np.array(
                [
                    valid and n > 0 and sum_z / n - bound(n, radius, floor, alpha) > 0,
                    valid and np.logaddexp(*log_e) - np.log(2) >= np.log(1 / alpha),
                ]
            )
            checks.same(flags, data["flags"][day, t])
            checks.same(weights[:, 1], data["weights"][day, t])
            mixtures = [0.25, 0.5, 0.75, *weights[:, 1], *flags]
            preds = np.array([project(x @ source), *core, *[(1 - w) * core[0] + w * core[3] for w in mixtures]])
            all_loss[t] = np.square(preds - data["target"][day, t]).sum(axis=1) / 4
            flags_last = flags
            if t >= cutoff:
                checks.same(data["propensity"][day, t], 0)
                checks.same(data["queried"][day, t], False)
                if np.isfinite(data["feedback"][day, t]).any():
                    raise AssertionError("future evaluative label leaked")
                continue
            p = (
                nominal
                if policy == "uniform"
                else floor + nominal * min(1, np.sum((core[3] - core[0]) ** 2) / radius**2)
            )
            if info["scenario"] == "support_gap" and day >= cfg["warmup_days"]:
                p = 2 * nominal if x[0] > 0 else 0.0
            checks.same(p, data["propensity"][day, t])
            q = uniforms[t] < p
            checks.same(q, data["queried"][day, t])
            valid = valid and p >= floor - 1e-12
            estimated = None
            if p > 0:
                old_stake = 0.5 * np.clip(sum_normalized / max(1, n), 0, 1)
                z = -(np.sum(core[3] ** 2) - np.sum(core[0] ** 2)) / 4
                if q:
                    y = data["feedback"][day, t]
                    if not np.isfinite(y).all() or np.linalg.norm(y) > 1 + 1e-12:
                        raise AssertionError("invalid paid payload")
                    delta = core[3] - core[0]
                    z += y @ delta / (2 * p)
                    gain = (np.sum((core[0] - y) ** 2) - np.sum((core[3] - y) ** 2)) / 4
                    scale = np.linalg.norm(coefs[3] - coefs[0])
                    normalized = gain / scale if scale > 1e-12 else 0.0
                    log_e += np.log1p(np.array([historical_stake, old_stake]) * floor * normalized / p)
                    sum_normalized += normalized / p
                    new_scores.append(float(normalized))
                    estimated = np.square(core[[0, 3]] - y).sum(axis=1) / (4 * p)
                    gq += np.outer(x, x) / variance
                    hq += np.outer(x, y) / variance
                    queried += 1
                elif np.isfinite(data["feedback"][day, t]).any():
                    raise AssertionError("unpaid payload leakage")
                n, sum_z = n + 1, sum_z + z
            elif np.isfinite(data["feedback"][day, t]).any():
                raise AssertionError("zero-support label")
            if estimated is not None:
                updated = np.log(weights) - eta * estimated
                weights = np.exp(updated - updated.max(axis=1, keepdims=True))
                weights /= weights.sum(axis=1, keepdims=True)
            weights[1] = (1 - share) * weights[1] + share / 2
        for j, method in enumerate(METHODS):
            rows.append(
                dict(
                    **info,
                    day=day,
                    role="warmup" if day < cfg["warmup_days"] else "assessment",
                    method=method,
                    mean_loss=float(all_loss[:, j].mean()),
                    future_loss=float(all_loss[cutoff:, j].mean()),
                    future_excess_vs_reset=float((all_loss[cutoff:, j] - all_loss[cutoff:, 1]).mean()),
                    current_queries=0 if method == "source_only" else queried,
                    current_target_scalars=0 if method == "source_only" else 2 * queried,
                    historical_acquired_queries=0 if method == "source_only" else old_queries,
                    source_scalars=2 * cfg["source_labels"],
                    prediction_coverage=1.0,
                    future_history_use=float(flags_last[1])
                    if method == "portfolio_gate"
                    else float(flags_last[0])
                    if method == "residual_CS_gate"
                    else None,
                    evidence_valid=bool(valid),
                    theoretical_future_safety_claim=False,
                )
            )
        gh, hh = gh + gq, hh + hq
        gr, hr = gq, hq
        old_queries += queried
        old_scores.extend(new_scores)
    return rows


def scalar_audit(cfg: dict, run: Path, checks: Checks) -> dict:
    rows = json.loads((run / "scalar_stress.json").read_text())
    with np.load(run / "scalar_stress.npz", allow_pickle=False) as a:
        for row in rows:
            case, p, seed = row["case"], row["p"], row["seed"]
            prefix = f"{case}_p{int(p * 1000)}_seed{seed}"
            gain, q = a[prefix + "_feedback"], a[prefix + "_q"]
            n = np.arange(1, len(gain) + 1)
            ipw = q * gain / p
            estimate = np.cumsum(ipw) / n
            previous = np.r_[0, np.cumsum(ipw)[:-1]] / np.maximum(1, n - 1)
            stake = 0.5 * np.clip(previous, 0, 1)
            h = np.cumsum(np.log1p(0.5 * p * ipw))
            c = np.cumsum(np.log1p(stake * p * ipw))
            portfolio = np.logaddexp(h, c) - np.log(2)
            log = np.log(np.pi**2 * n**2 / (3 * cfg["alpha"]))
            margin = (np.sqrt(n * log / (2 * p)) + (1 + 1 / p) * log / 3) / n
            lower = estimate - margin
            checks.same(row["final_lower"], lower[-1])
            checks.same(row["final_log_portfolio"], portfolio[-1])
            checks.same(row["queries"], q.sum())
            checks.same(row["portfolio_crossed"], portfolio.max() >= np.log(1 / cfg["alpha"]))
            checks.same(row["positive_lower_at_10_queries"], np.any((lower > 0) & (np.cumsum(q) <= 10)))
            checks.same(row["positive_lower_at_20_queries"], np.any((lower > 0) & (np.cumsum(q) <= 20)))
            means = (
                np.zeros(len(n))
                if case == "null"
                else np.full(len(n), -0.2 if case in ["harmful", "feedback_bias", "propensity_mismatch"] else 0.2)
            )
            if case == "late_flip":
                means[len(n) // 2 :] = -0.2
            truth = np.cumsum(means) / n
            if row["estimand"] == "proxy_average" and case == "feedback_bias":
                truth = -truth
            checks.same(row["all_time_covered"], np.all(np.abs(estimate - truth) <= margin + 1e-12))
    return dict(rows=len(rows), all_fields_reconstructed=True)


def screen(cfg: dict, rows: list[dict]) -> dict:
    selected = [
        r
        for r in rows
        if r["role"] == "assessment"
        and r["scenario"] in cfg["primary_scenarios"]
        and r["budget_expected"] == cfg["primary_cell"]["budget_expected"]
        and r["policy"] == cfg["primary_cell"]["policy"]
    ]
    keys = [
        (s, d, c)
        for s in cfg["seeds"]
        for d in range(cfg["warmup_days"], cfg["warmup_days"] + cfg["assessment_days"])
        for c in cfg["primary_scenarios"]
    ]
    table = {(r["seed"], r["day"], r["scenario"], r["method"]): r for r in selected}
    candidate = cfg["primary_candidate"]
    by_seed = lambda v: np.array(v).reshape(len(cfg["seeds"]), -1).mean(axis=1)  # noqa: E731
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.integers(0, len(cfg["seeds"]), size=(cfg["bootstrap_resamples"], len(cfg["seeds"])))
    comparisons = {}
    passed = []
    rules = cfg["screen"]
    for control in rules["controls"]:
        gains = [table[(*k, control)]["future_loss"] - table[(*k, candidate)]["future_loss"] for k in keys]
        ci = np.quantile(by_seed(gains)[draws].mean(axis=1), [0.025, 0.975])
        ok = np.mean(gains) >= rules["minimum_loss_gain_over_each"] and ci[0] > 0
        comparisons[control] = dict(mean_gain=float(np.mean(gains)), seed_bootstrap_95=ci.tolist(), passed=bool(ok))
        passed.append(bool(ok))
    excess = np.array([table[(*k, candidate)]["future_loss"] - table[(*k, "reset")]["future_loss"] for k in keys])
    harm = excess > rules["harmful_episode_if_excess_loss_above"]
    harm_upper = float(np.quantile(by_seed(harm)[draws].mean(axis=1), 0.975))
    use = float(
        np.mean(
            [
                r["future_history_use"]
                for r in selected
                if r["method"] == candidate and r["scenario"] in ["stable_covariate_shift", "recurring_states"]
            ]
        )
    )
    conditions = dict(
        harm_rate=bool(harm.mean() <= rules["harmful_episode_fraction_max"]),
        harm_upper=harm_upper <= rules["harm_fraction_bootstrap_upper_max"],
        worst_excess=bool(excess.max() <= rules["worst_episode_excess_loss_max"]),
        history_use=use >= rules["minimum_history_use_on_stable_recurring"],
        coverage=all(r["prediction_coverage"] == rules["prediction_coverage"] for r in selected),
    )
    return dict(
        candidate=candidate,
        passed=all(passed) and all(conditions.values()),
        comparisons=comparisons,
        conditions=conditions,
        harmful_episode_fraction=float(harm.mean()),
        harm_fraction_upper95=harm_upper,
        worst_episode_excess=float(excess.max()),
        stable_recurring_history_use=use,
        episodes=len(keys),
        independent_seed_clusters=len(cfg["seeds"]),
        automatic_neural_advancement=False,
    )


def audit(run: Path, out: Path) -> dict:
    cfg = json.loads((run / "environment.json").read_text())["config"]
    checks, rows = Checks(), []
    for scenario in cfg["scenarios"]:
        for seed in cfg["seeds"]:
            with np.load(run / f"source_seed{seed}.npz", allow_pickle=False) as s:
                x, y = s["x"], s["y"]
                source = np.linalg.solve(
                    10 * np.eye(x.shape[1]) + x.T @ x / cfg["noise_variance"], x.T @ y / cfg["noise_variance"]
                )
                checks.same(source, s["coef"])
            for budget in cfg["expected_queries"]:
                for policy in cfg["query_policies"]:
                    name = f"{scenario}_seed{seed}_B{budget}_{policy}"
                    with np.load(run / (name + ".npz"), allow_pickle=False) as data:
                        got = reconstruct_case(
                            cfg,
                            dict(data),
                            source,
                            dict(seed=seed, scenario=scenario, budget_expected=budget, policy=policy),
                            checks,
                        )
                    expected = json.loads((run / (name + "_rows.json")).read_text())
                    for a, b in zip(got, expected, strict=True):
                        for k in a:
                            if isinstance(a[k], (float, int)):
                                checks.same(a[k], b[k])
                            elif a[k] != b[k]:
                                raise AssertionError(f"metadata mismatch {k}")
                    rows.extend(got)
    scalar = scalar_audit(cfg, run, checks)
    recorded = json.loads((run / "rows.json").read_text())
    if rows != recorded:
        # Exact float equality is not expected from independently solved linear algebra.
        if len(rows) != len(recorded):
            raise AssertionError("global row count mismatch")
        for a, b in zip(rows, recorded, strict=True):
            checks.same(a["future_loss"], b["future_loss"])
    with (out / "independent_rows.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "screen.json", screen(cfg, rows))
    result = dict(
        passed=True,
        checks=checks.count,
        maximum_absolute_difference=checks.max_error,
        scalar=scalar,
        rows=len(rows),
        real_recording_reads=0,
        input_sha256={p.name: file_sha256(p) for p in sorted(run.iterdir()) if p.is_file()},
        git=git_state(Path(__file__).resolve().parents[3]),
    )
    write_json(out / "verification.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = new_run_dir(args.run.parent, "independent_audit")
    start = time.process_time()

    def timeout(_signum, _frame):
        raise TimeoutError("independent audit CPU ceiling")

    signal.signal(signal.SIGPROF, timeout)
    signal.setitimer(signal.ITIMER_PROF, 300)
    with threadpool_limits(limits=1):
        audit(args.run, out)
    signal.setitimer(signal.ITIMER_PROF, 0)
    write_json(
        out / "resources.json",
        dict(
            CPU_seconds=time.process_time() - start,
            peak_RSS_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            real_recording_reads=0,
        ),
    )
    print(out)


if __name__ == "__main__":
    main()
