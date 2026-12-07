"""Approved Gate3C DEV pilot. Separate source freeze, single development pass, no protected reads."""

from __future__ import annotations

import argparse
import json
import pickle
import resource
import signal
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from benchmarks.neurobench.v3.gate3c_models import (
    Prepared,
    detailed_metrics,
    fit_reference,
    prepare_session,
    profile_score,
)
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json
from neuroshift.v3.data import load_dev, read_manifest, sha256
from neuroshift.v3.learning import Evidence, choose_memory
from neuroshift.v3.replay import aggregate_r2, replay_trials, trial_statistics

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/v3/gate3c"
CONFIG = ROOT / "configs/v3/gate3c.json"
MANIFEST = ROOT / "configs/v3/dev_data_manifest.json"


def cpu() -> float:
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


class Budget:
    def __init__(self, cfg: dict, out: Path):
        self.limit, self.out, self.wall = cfg["budget"], out, time.monotonic()
        self.previous = sum(json.loads(p.read_text())["cpu_seconds"] for p in RESULTS.glob("*/resources.json"))
        remaining = self.limit["cpu_seconds"] - self.previous - 600
        if remaining <= 0:
            raise RuntimeError("CPU reserve exhausted")
        soft = int(remaining)

        def stop(_signal: int, _frame: Any) -> None:
            raise RuntimeError("CPU budget exhausted")

        signal.signal(signal.SIGXCPU, stop)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 2))

    def check(self) -> None:
        if self.previous + cpu() >= self.limit["cpu_seconds"] - 600:
            raise RuntimeError("CPU reserve exhausted")
        if sum(p.stat().st_size for p in RESULTS.rglob("*") if p.is_file()) >= self.limit["new_artifact_bytes"]:
            raise RuntimeError("artifact budget exhausted")

    def record(self) -> dict:
        return dict(
            cpu_seconds=cpu(),
            previous_runs_cpu=self.previous,
            wall_seconds=time.monotonic() - self.wall,
            bytes=sum(p.stat().st_size for p in RESULTS.rglob("*") if p.is_file()),
            limit=self.limit,
        )


def prepared(
    date: str, allowed: list[str], root: Path, manifest: dict, ref: dict, reads: list[dict], sigma: float
) -> Prepared:
    if date not in allowed:
        raise PermissionError("stage-level DEV role firewall")
    n, labels = load_dev(root, manifest, date)
    reads.append(
        dict(date=date, split="DEV", file=next(v["relative_path"] for v in manifest["files"] if v["date"] == date))
    )
    return prepare_session(n, labels, ref, sigma)


def source(cfg: dict, root: Path, manifest: dict, out: Path, budget: Budget, reads: list[dict]) -> None:
    allowed = cfg["source_dates"]
    n, labels = load_dev(root, manifest, allowed[0])
    reads.append(dict(date=allowed[0], split="DEV", role="reference"))
    ref = fit_reference(n, labels, cfg["base"]["half_gaussian_sigma_bins"])
    del n, labels
    cases = [prepared(d, allowed, root, manifest, ref, reads, 2) for d in allowed]
    trials = []
    for lam in cfg["rls"]["forgetting_grid"]:
        scores = []
        for p in cases:
            if p.date not in cfg["tuning_dates"]:
                continue
            run = replay_trials(p.stats, [], lam, float(ref["noise"]), "fixed", 0)
            if len(run["curve"]) > 10 and run["curve"][10] is not None:
                scores.append(run["curve"][10])
        trials.append(dict(forgetting=lam, score=float(np.mean(scores)) if scores else None, pairs=len(scores)))
        budget.check()
    valid = [t for t in trials if t["score"] is not None]
    if not valid:
        raise RuntimeError("source hyperparameter selection unevaluable")
    lam = max(valid, key=lambda t: (t["score"], t["forgetting"]))["forgetting"]
    cover = []
    for factor in cfg["uncertainty"]["factor_grid"]:
        count, total = 0, 0
        for p in cases:
            if p.date not in cfg["calibration_dates"]:
                continue
            run = replay_trials(p.stats, [], lam, float(ref["noise"]), "fixed", 0)
            k = min(10, len(run["coefficients"]) - 1)
            m = detailed_metrics(p, run, k, float(ref["noise"]), factor)
            count += int(m["covered"].sum())
            total += int(m["interval_total"].sum())
        cover.append(dict(factor=factor, coverage=count / total if total else None, dimensions=total))
        budget.check()
    passing = [v for v in cover if v["coverage"] is not None and v["coverage"] >= 0.9]
    if not passing:
        raise RuntimeError("source interval scale unevaluable")
    factor = min(v["factor"] for v in passing)
    keys = np.array([p.key for p in cases])
    radius = float(np.median([np.linalg.norm(a - b) for i, a in enumerate(keys) for b in keys[i + 1 :]]))
    bank, offset = [], 0
    dx, dy = [], []
    for p in cases:
        run = replay_trials(p.stats, [], lam, float(ref["noise"]), "fixed", 0, budget=10, global_offset=offset)
        e = run["evidence"]
        e.key, e.session = p.key, p.date
        bank.append(e)
        metrics = detailed_metrics(p, run, min(10, len(run["coefficients"]) - 1), float(ref["noise"]), factor)
        err = metrics["angular_error"]
        ok = np.isfinite(err)
        # Source-supervised movement-only error-risk control, then frozen.
        dx.append(np.c_[metrics["speed"][ok], np.sqrt(np.maximum(metrics["speed"][ok], 0))])
        dy.append(err[ok] > np.quantile(err[ok], 0.75))
        offset += p.n_bins
    x, y = np.concatenate(dx), np.concatenate(dy)
    mean, sd = x.mean(0), np.maximum(x.std(0), 1e-8)
    clf = LogisticRegression(C=1, random_state=0, max_iter=1000).fit((x - mean) / sd, y)
    frozen = dict(
        ref=ref,
        forgetting=lam,
        factor=factor,
        radius=max(radius, 1e-8),
        bank=bank,
        offset=offset,
        movement=dict(mean=mean, scale=sd, w=clf.coef_[0], bias=clf.intercept_[0]),
    )
    (out / "frozen.pkl").write_bytes(pickle.dumps(frozen, protocol=5))
    np.savez_compressed(out / "reference.npz", **dict[str, Any](ref))
    write_json(out / "source_trials.json", dict(forgetting=trials, calibration=cover))
    write_json(
        out / "selection.json",
        dict(forgetting=lam, factor=factor, radius=radius, reference=allowed[0], source_dates=allowed),
    )
    write_json(
        out / "freeze.json",
        dict(
            config=sha256(CONFIG),
            manifest=sha256(MANIFEST),
            frozen=sha256(out / "frozen.pkl"),
            reference=sha256(out / "reference.npz"),
        ),
    )


def baseline_rows(p: Prepared) -> dict:
    rows = {}
    for name, prediction in p.baseline.items():
        stat = trial_statistics(prediction, p.y, p.valid, np.zeros_like(p.y), p.trials, p.ids)
        rows[name] = aggregate_r2(stat, np.r_[np.eye(2), np.zeros((1, 2))], np.ones(len(p.trials), bool))
    return rows


def develop(cfg: dict, root: Path, manifest: dict, freeze: Path, out: Path, budget: Budget, reads: list[dict]) -> None:
    hashes = json.loads((freeze / "freeze.json").read_text())
    for name, path in [
        ("config", CONFIG),
        ("manifest", MANIFEST),
        ("frozen", freeze / "frozen.pkl"),
        ("reference", freeze / "reference.npz"),
    ]:
        if sha256(path) != hashes[name]:
            raise RuntimeError("source freeze mismatch")
    state = git_state(ROOT)
    tracked = subprocess.check_output(
        ["git", "ls-files", "--error-unmatch", str((freeze / "frozen.pkl").relative_to(ROOT))], cwd=ROOT, text=True
    ).strip()
    if not tracked or state["dirty"]:
        raise RuntimeError("source freeze must be committed before development")
    frozen = pickle.loads((freeze / "frozen.pkl").read_bytes())
    bank, offset, rows, diagnostics = frozen["bank"], frozen["offset"], [], []
    selected_events = []
    unevaluable: list[dict] = []
    continued_prior: list[tuple[Evidence, float]] = [(bank[-1], 1.0)] if bank else []
    for date in cfg["development_dates"]:
        budget.check()
        p = prepared(date, cfg["development_dates"], root, manifest, frozen["ref"], reads, 2)
        if not len(p.stats.ids) or not p.stats.count.sum():
            unevaluable.append(dict(date=date, reason="no scored trials after the mandatory calibration block"))
            write_json(out / "unevaluable_sessions.json", unevaluable)
            offset += p.n_bins
            print(date, "unevaluable: no scoring trials", flush=True)
            continue
        base = baseline_rows(p)
        np.savez_compressed(out / (date + "_trial_stats.npz"), **dict[str, Any](vars(p.stats)))
        teacher = replay_trials(
            p.stats,
            [],
            frozen["forgetting"],
            float(frozen["ref"]["noise"]),
            "fixed",
            0,
            budget=10,
            global_offset=offset,
        )
        detail_by_arm = {}
        for memory in cfg["memory"]["arms"]:
            seeds = (0, 1, 2) if memory == "random" else (0,)
            for seed in seeds:
                if memory == "continual":
                    prior = continued_prior
                else:
                    prior = choose_memory(
                        bank,
                        p.key,
                        memory,
                        frozen["radius"],
                        np.random.default_rng(np.random.SeedSequence([seed, int(date.replace("-", ""))])),
                    )
                for schedule in cfg["feedback"]["schedules"]:
                    schedule_seeds = (0, 1, 2) if schedule == "random" else (seed,)
                    for qseed in schedule_seeds:
                        run = replay_trials(
                            p.stats,
                            prior,
                            frozen["forgetting"],
                            float(frozen["ref"]["noise"]),
                            schedule,
                            int(np.random.SeedSequence([qseed, int(date.replace("-", ""))]).generate_state(1)[0]),
                            global_offset=offset,
                        )
                        row: dict[str, Any] = dict(
                            date=date,
                            reference=cfg["source_dates"][0],
                            memory=memory,
                            memory_seed=seed,
                            schedule=schedule,
                            feedback_seed=qseed,
                            curves=run["curve"],
                            delivered_queries=len(run["queries"]),
                            target_scalars=run["target_scalars"],
                            target_change_indices=run["target_change_indices"],
                            derived_label_vectors=run["derived_label_vectors"],
                            baseline=base,
                            memory_sessions=[e.session for e, _ in prior],
                            weights=[w for _, w in prior],
                            historical_library_queries=sum(e.queries for e in bank),
                            retained_history_queries=sum(e.queries for e, _ in prior),
                        )
                        for k in (0, 5, 10):
                            row["score_" + str(k)] = profile_score(p, run, k) if len(run["coefficients"]) > k else None
                        if schedule == "fixed" and seed == 0 and memory in ("selective", "none"):
                            k = min(10, len(run["coefficients"]) - 1)
                            d = detailed_metrics(p, run, k, float(frozen["ref"]["noise"]), frozen["factor"])
                            movement = frozen["movement"]
                            mx = np.c_[d["speed"], np.sqrt(np.maximum(d["speed"], 0))]
                            risk = (mx - movement["mean"]) / movement["scale"] @ movement["w"] + movement["bias"]
                            valid = np.isfinite(d["angular_error"])
                            event = d["angular_error"][valid] > np.quantile(d["angular_error"][valid], 0.75)
                            drow = dict(
                                date=date,
                                memory=memory,
                                interval_coverage=float(d["covered"].sum() / d["interval_total"].sum()),
                                risk_auroc=float(roc_auc_score(event, d["risk"][valid])),
                                movement_auroc=float(roc_auc_score(event, risk[valid])),
                                samples=d["samples"],
                                angular_error=d["angular_error"].tolist(),
                                risk=d["risk"].tolist(),
                                movement=risk.tolist(),
                                covered=d["covered"].tolist(),
                                interval_total=d["interval_total"].tolist(),
                            )
                            diagnostics.append(drow)
                            detail_by_arm[memory] = drow
                            selected_events.append(dict(date=date, memory=memory, events=run["events"][:10]))
                        if memory == "continual" and schedule == "fixed":
                            e = run["evidence"]
                            e.key, e.session = p.key, date
                            e.queries += sum(v.queries for v, _ in prior)
                            continued_prior = [(e, 1.0)]
                        row.update(
                            coefficients=run["coefficients"].tolist(),
                            covariances=run["covariances"].tolist(),
                            queried_trials=run["queries"],
                            payload_curve=np.r_[0, np.cumsum(p.stats.target_scalars[run["queries"]])].tolist(),
                            label_vector_curve=np.r_[0, np.cumsum(p.stats.count[run["queries"]])].tolist(),
                        )
                        rows.append(row)
                        budget.check()
        # Isolate verification under exactly the selective arm's fixed query schedule and memory.
        prior = choose_memory(bank, p.key, "selective", frozen["radius"], np.random.default_rng(0))
        noverify = replay_trials(
            p.stats,
            prior,
            frozen["forgetting"],
            float(frozen["ref"]["noise"]),
            "fixed",
            0,
            verify=False,
            global_offset=offset,
        )
        rows.append(
            dict(
                date=date,
                reference=cfg["source_dates"][0],
                memory="selective_no_verification",
                memory_seed=0,
                schedule="fixed",
                feedback_seed=0,
                curves=noverify["curve"],
                delivered_queries=len(noverify["queries"]),
                target_scalars=noverify["target_scalars"],
                derived_label_vectors=noverify["derived_label_vectors"],
                baseline=base,
                score_10=profile_score(p, noverify, 10) if len(noverify["coefficients"]) > 10 else None,
            )
        )
        selected_events.append(dict(date=date, memory="selective_no_verification", events=noverify["events"][:10]))
        e = teacher["evidence"]
        e.key, e.session = p.key, date
        bank.append(e)
        offset += p.n_bins
        # Nested two-parameter baseline: A fixed to identity, only the feedback-learned bias changes.
        bias_stats = trial_statistics(
            np.zeros_like(p.velocity), p.y - p.velocity, p.valid, np.zeros_like(p.y), p.trials, p.ids
        )
        bias_run = replay_trials(
            bias_stats,
            [],
            frozen["forgetting"],
            float(frozen["ref"]["noise"]),
            "fixed",
            0,
            global_offset=offset - p.n_bins,
        )
        common = np.arange(len(p.trials)) >= 100
        rows.append(
            dict(
                date=date,
                reference=cfg["source_dates"][0],
                memory="bias_only",
                memory_seed=0,
                schedule="fixed",
                feedback_seed=0,
                delivered_queries=len(bias_run["queries"]),
                target_scalars=bias_run["target_scalars"],
                derived_label_vectors=bias_run["derived_label_vectors"],
                baseline=base,
                score_10=profile_score(p, bias_run, 10) if len(bias_run["coefficients"]) > 10 else None,
                curves=[aggregate_r2(p.stats, t, common) for t in bias_run["coefficients"]],
            )
        )
        # Registered zero-feedback control: inferred task targets, never actual target labels.
        pseudo_valid = np.isfinite(p.pseudo_y).all(1) & (np.linalg.norm(p.pseudo_y, axis=1) > 1e-8)
        pseudo_stats = trial_statistics(
            p.velocity, p.pseudo_y, pseudo_valid, np.zeros_like(p.pseudo_y), p.trials, p.ids
        )
        pseudo_stats.target_scalars[:] = 0
        pseudo_stats.index_scalars[:] = 0
        pseudo_run = replay_trials(
            pseudo_stats,
            [],
            frozen["forgetting"],
            float(frozen["ref"]["noise"]),
            "fixed",
            0,
            global_offset=offset - p.n_bins,
        )
        k_pseudo = min(20, len(pseudo_run["coefficients"]) - 1)
        rows.append(
            dict(
                date=date,
                reference=cfg["source_dates"][0],
                memory="pseudo_inferred",
                memory_seed=0,
                schedule="label_free",
                feedback_seed=0,
                delivered_queries=0,
                pseudo_updates=k_pseudo,
                target_scalars=0,
                derived_label_vectors=0,
                baseline=base,
                score_0=profile_score(p, pseudo_run, k_pseudo),
                curves=[pseudo_run["curve"][k_pseudo]],
                information_source="source-known target geometry and observed cursor; not verified intention",
            )
        )
        # Per-session checkpoints preserve interrupted runs and actual parameter reuse.
        write_json(out / "rows_partial.json", rows)
        write_json(out / "diagnostics_partial.json", diagnostics)
        write_json(out / "events_partial.json", selected_events)
        print(date, "complete", len(rows), "cells", flush=True)
    write_json(out / "rows.json", rows)
    write_json(out / "diagnostics.json", diagnostics)
    write_json(out / "events.json", selected_events)
    write_json(out / "unevaluable_sessions.json", unevaluable)


def validate_empty_session_restart(prior: Path, attempted: list[Path], cfg: dict) -> None:
    """Narrow owner-approved engineering restart; never a scientific retuning escape."""
    if len(attempted) != 2 or prior.resolve() not in [p.resolve() for p in attempted]:
        raise RuntimeError("empty-session restart requires the two preserved failed invocations")
    for run in attempted:
        if json.loads((run / "status.json").read_text())["status"] != "failed":
            raise RuntimeError("cannot restart a completed attempt")
        if run.resolve() != prior.resolve() and json.loads((run / "read_log.json").read_text()) != []:
            raise RuntimeError("the earlier invocation must have zero recording reads")
    dates = [r["date"] for r in json.loads((prior / "read_log.json").read_text())]
    rows = json.loads((prior / "rows_partial.json").read_text())
    completed = sorted({r["date"] for r in rows})
    if not dates or dates != cfg["development_dates"][: len(dates)] or completed != dates[:-1]:
        raise RuntimeError("restart predecessor is not a chronological completed prefix plus one failed session")
    with np.load(prior / (dates[-1] + "_trial_stats.npz")) as stats:
        if len(stats["ids"]) != 0:
            raise RuntimeError("restart predecessor must have failed on an empty scoring session")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["source", "dev"], required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument(
        "--approved-predata-retry", type=Path, help="owner-approved retry of a failed, zero-read DEV invocation"
    )
    ap.add_argument(
        "--approved-empty-session-restart", type=Path, help="owner-approved restart after empty-session repair"
    )
    args = ap.parse_args()
    if args.freeze is not None:
        args.freeze = args.freeze.resolve()
        if not args.freeze.is_relative_to(ROOT):
            raise ValueError("source freeze must be inside the repository")
    cfg = json.loads(CONFIG.read_text())
    manifest = read_manifest(MANIFEST)
    state = git_state(ROOT)
    if state["dirty"] or not state["commit"]:
        raise RuntimeError("commit code/config/data hashes before execution")
    attempted = [p for p in RESULTS.glob("*") if p.name.endswith("_" + args.stage)]
    if args.approved_empty_session_restart is not None:
        if args.stage != "dev" or args.approved_predata_retry is not None:
            raise ValueError("empty-session restart is a separate DEV-only owner approval")
        validate_empty_session_restart(args.approved_empty_session_restart, attempted, cfg)
    elif attempted:
        prior = args.approved_predata_retry
        if args.stage != "dev" or prior is None or len(attempted) != 1 or prior.resolve() != attempted[0].resolve():
            raise RuntimeError("one-attempt guard: stage already attempted")
        prior_status = json.loads((prior / "status.json").read_text())
        prior_reads = json.loads((prior / "read_log.json").read_text())
        if (
            prior_status["status"] != "failed"
            or prior_reads != []
            or any(prior.glob("*rows*"))
            or any(prior.glob("*.npz"))
        ):
            raise RuntimeError("retry requires a failed invocation with zero recording reads and no experimental rows")
    elif args.approved_predata_retry is not None:
        raise ValueError("retry predecessor does not exist")
    if args.stage == "dev" and args.freeze is None:
        raise ValueError("source freeze required")
    out = new_run_dir(RESULTS, args.stage)
    budget = Budget(cfg, out)
    reads: list[dict] = []
    write_json(
        out / "environment.json",
        dict(
            git=state,
            environment=environment(),
            config_sha256=sha256(CONFIG),
            manifest_sha256=sha256(MANIFEST),
            thread_limit=1,
            approved_predata_retry=str(args.approved_predata_retry)
            if args.approved_predata_retry is not None
            else None,
            approved_empty_session_restart=str(args.approved_empty_session_restart)
            if args.approved_empty_session_restart is not None
            else None,
        ),
    )
    write_json(out / "config.json", cfg)
    try:
        with threadpool_limits(limits=1):
            if args.stage == "source":
                source(cfg, args.data_root, manifest, out, budget, reads)
            else:
                assert args.freeze is not None
                develop(cfg, args.data_root, manifest, args.freeze, out, budget, reads)
        write_json(out / "status.json", dict(status="completed", stage=args.stage, validation_executed=False))
    except BaseException as exc:
        write_json(out / "status.json", dict(status="failed", error=str(exc), traceback=traceback.format_exc()))
        raise
    finally:
        write_json(out / "read_log.json", reads)
        write_json(out / "resources.json", budget.record())
        print(out, flush=True)


if __name__ == "__main__":
    main()
