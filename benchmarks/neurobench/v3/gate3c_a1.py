"""Owner-approved single source/primary execution. Secondary stages are absent."""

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

from benchmarks.neurobench.v3.gate3c_a1_audit import audit_source
from benchmarks.neurobench.v3.gate3c_a1_eval import run_case
from benchmarks.neurobench.v3.gate3c_a1_models import fit_source, prepare, projections
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json
from neuroshift.v3.data import load_dev, read_manifest, sha256
from neuroshift.v3.residual import IDENTITY, StreamingResidual

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/v3/gate3c_a1"
CONTRACT = ROOT / "configs/v3/gate3c_a1_execution.json"
CONFIG = ROOT / "configs/v3/gate3c_amendment1.json"
MANIFEST = ROOT / "configs/v3/dev_data_manifest.json"


def cpu() -> float:
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def validate_role(cfg: dict, stage: str, date: str) -> None:
    allowed = cfg["data"]["source_fit_dates" if stage == "source" else "assessment_dates"]
    if stage not in ("source", "primary") or date not in allowed:
        raise PermissionError("date or stage outside approved primary roles")


def load_role(root: Path, manifest: dict, cfg: dict, stage: str, date: str, reads: list) -> tuple:
    validate_role(cfg, stage, date)  # must precede path construction, stat, hash, loadmat
    record = dict(date=date, role=stage, loaded=False)
    reads.append(record)
    pair = load_dev(root, manifest, date)
    record["loaded"] = True
    return pair


class Budget:
    def __init__(self, stage: str):
        self.start = 0.0
        self.wall = time.monotonic()
        prior = 0.0
        for p in BASE.glob("*/resources.json"):
            obj = json.loads(p.read_text())
            if obj["stage"] in ("source", "primary"):
                prior += obj["cpu_seconds"]
        self.prior = prior
        self.stage = stage
        remaining = 3000 - prior - cpu()
        if remaining <= 0:
            raise RuntimeError("source/primary CPU allocation exhausted")
        signal.signal(signal.SIGPROF, self.timeout)
        signal.setitimer(signal.ITIMER_PROF, remaining)

    @staticmethod
    def timeout(_signal: int, _frame: object) -> None:
        raise TimeoutError("source/primary CPU allocation exhausted")

    def record(self) -> dict:
        size = sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file())
        return dict(
            stage=self.stage,
            cpu_seconds=cpu() - self.start,
            wall_seconds=time.monotonic() - self.wall,
            prior_source_primary_cpu_seconds=self.prior,
            new_research_artifact_bytes=size,
            engineering_reserve_charged=1600,
            secondary_cpu_seconds=0,
        )

    def check(self, prospective_bytes: int = 0) -> None:
        r = self.record()
        if r["cpu_seconds"] + self.prior > 3000:
            raise TimeoutError("source/primary CPU allocation exhausted")
        if r["new_research_artifact_bytes"] + prospective_bytes > 400000000:
            raise OSError("retained-artifact allocation exhausted")


def latency(case, frozen: dict) -> dict:
    p, _ = projections(frozen)
    model = StreamingResidual(frozen["w"], frozen["source_mean"], p, np.r_[IDENTITY, frozen["bs"]])
    if len(case.neural.counts) < 11000:
        raise ValueError("source latency sample shorter than frozen11000 bins")
    samples = []
    for i in range(11000):
        t = time.perf_counter_ns()
        model.step_residual(case.neural.counts[i], int(case.neural.blocks[i]))
        elapsed = (time.perf_counter_ns() - t) / 1e6
        if i >= 1000:
            samples.append(elapsed)
    return dict(
        source_bins=10000,
        warmup_bins=1000,
        p50_ms=float(np.quantile(samples, 0.5)),
        p95_ms=float(np.quantile(samples, 0.95)),
        p99_ms=float(np.quantile(samples, 0.99)),
        excludes=["I/O", "feedback updates", "hardware scheduling"],
    )


def source(cfg: dict, root: Path, manifest: dict, out: Path, budget: Budget, reads: list) -> None:
    ref_path = ROOT / "results/v3/gate3c/20261207T013055Z_source/reference.npz"
    with np.load(ref_path, allow_pickle=False) as loaded:
        ref = {k: loaded[k] for k in loaded.files}
    cases = []
    for date in cfg["data"]["source_fit_dates"]:
        n, y = load_role(root, manifest, cfg, "source", date, reads)
        cases.append(prepare(n, y, ref))
        budget.check()
    frozen, diagnostics = fit_source(cases, ref)
    budget.check()
    np.savez_compressed(out / "models.npz", **frozen)
    write_json(out / "diagnostics.json", diagnostics)
    timing = latency(cases[0], frozen)
    write_json(out / "latency.json", timing)
    if timing["p95_ms"] >= 1:
        raise RuntimeError("frozen p95 source latency criterion failed")
    # Source-only examples support independent coordinate/feature verification.
    source_samples: dict[str, Any] = {}
    for i, c in enumerate(cases):
        p, q = projections(frozen)
        ids = np.flatnonzero(np.arange(len(c.x)) >= c.stop)[::500][:128]
        source_samples[f"s{i}_x"] = c.x[ids]
        source_samples[f"s{i}_v"] = c.v[ids]
        source_samples[f"s{i}_z"] = p.transform(c.x[ids])
        from neuroshift.v3.residual import quadratic

        source_samples[f"s{i}_qz"] = q.transform(quadratic(c.v[ids]))
    np.savez_compressed(out / "source_samples.npz", **source_samples)
    supervision = []
    for c in cases:
        changes = []
        for trial_id, (a, b) in zip(c.ids, c.trials, strict=True):
            target = c.labels.target[a:b]
            k = 1 + int(np.any(np.diff(target, axis=0) != 0, axis=1).sum())
            changes.append(
                dict(
                    trial_id=int(trial_id),
                    start=int(a),
                    end=int(b),
                    target_scalars=2 * k,
                    target_change_indices=k,
                    label_vectors=int(c.labels.valid[a:b].sum()),
                )
            )
        used = np.zeros(len(c.x), bool)
        for a, b in c.trials:
            used[a:b] = True
        reference_cost = None
        if c.neural.date == "2016-09-26":
            ref_end = int(ref["fit_stop"])
            used[:ref_end] = True
            k = 1 + int(np.any(np.diff(c.labels.target[:ref_end], axis=0) != 0, axis=1).sum())
            reference_cost = dict(
                start=0,
                end=ref_end,
                target_scalars=2 * k,
                target_change_indices=k,
                label_vectors=int(c.labels.valid[:ref_end].sum()),
            )
        edges = np.flatnonzero(np.diff(np.r_[False, used, False].astype(int)))
        union_scalars = 0
        for a, b in edges.reshape(-1, 2):
            union_scalars += 2 * (1 + int(np.any(np.diff(c.labels.target[a:b], axis=0) != 0, axis=1).sum()))
        supervision.append(
            dict(
                date=c.neural.date,
                role="supervised_source_prior",
                trials=changes,
                inherited_reference_supervision=reference_cost,
                union_target_scalars=union_scalars,
                union_label_vectors=int((used & c.labels.valid).sum()),
                structural_trial_count=len(c.trials),
                reference_pretraining_end=int(ref["fit_stop"]) if c.neural.date == "2016-09-26" else None,
            )
        )
    write_json(out / "source_supervision.json", supervision)
    write_json(out / "source_audit.json", audit_source(out))
    write_json(
        out / "freeze.json",
        dict(
            proposal_commit="8c4093d022838d9c07be3f534a17f5ceb137e140",
            config=sha256(CONFIG),
            execution=sha256(CONTRACT),
            manifest=sha256(MANIFEST),
            models=sha256(out / "models.npz"),
            source_samples=sha256(out / "source_samples.npz"),
            source_audit=sha256(out / "source_audit.json"),
            source_dates=cfg["data"]["source_fit_dates"],
            latency_passed=True,
            selected_settings=1,
            secondary_executed=False,
        ),
    )


def primary(cfg: dict, root: Path, manifest: dict, source_path: Path, out: Path, budget: Budget, reads: list) -> None:
    frozen_record = json.loads((source_path / "freeze.json").read_text())
    if (
        frozen_record["config"] != sha256(CONFIG)
        or frozen_record["execution"] != sha256(CONTRACT)
        or frozen_record["models"] != sha256(source_path / "models.npz")
        or frozen_record["source_audit"] != sha256(source_path / "source_audit.json")
    ):
        raise ValueError("source freeze changed")
    if json.loads((source_path / "status.json").read_text())["status"] != "completed":
        raise PermissionError("source did not complete")
    for name in ["models.npz", "freeze.json", "status.json", "source_audit.json"]:
        rel = (source_path / name).relative_to(ROOT).as_posix()
        import subprocess

        subprocess.run(["git", "cat-file", "-e", "HEAD:" + rel], cwd=ROOT, check=True)
    with np.load(source_path / "models.npz", allow_pickle=False) as loaded:
        frozen = {k: loaded[k] for k in loaded.files}
    all_rows: list[dict] = []
    unevaluable: list[dict] = []
    for date in cfg["data"]["assessment_dates"]:
        budget.check()
        n, labels = load_role(root, manifest, cfg, "primary", date, reads)
        c = prepare(n, labels, {"mean": frozen["source_mean"], "w": frozen["w"]})
        if not len(c.trials):
            unevaluable.append(dict(date=date, reason="no structural post-calibration trials"))
            write_json(out / "unevaluable.json", unevaluable)
            continue
        rows, arrays, diagnostics = run_case(c, frozen)
        budget.check(sum(v.nbytes for v in arrays.values()))
        np.savez_compressed(out / (date + ".npz"), **arrays)
        write_json(out / (date + "_diagnostics.json"), diagnostics)
        all_rows.extend(rows.values())
        write_json(out / "rows.json", all_rows)
        write_json(out / "unevaluable.json", unevaluable)
        write_json(out / "read_log.json", reads)
        print(date, "primary cells", len(rows), flush=True)
        budget.check()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["source", "primary"], required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--source", type=Path)
    args = ap.parse_args()
    cfg, contract = json.loads(CONFIG.read_text()), json.loads(CONTRACT.read_text())
    if contract["approved_scope"] != "source_and_primary_only" or contract["secondary_approved"]:
        raise PermissionError("execution approval scope mismatch")
    for rel, expected in contract["bound_sha256"].items():
        if sha256(ROOT / rel) != expected:
            raise ValueError("execution-bound file changed: " + rel)
    state = git_state(ROOT)
    if state["dirty"] or not state["commit"]:
        raise RuntimeError("commit all code/config/tests before a real fit")
    if list(BASE.glob("*_" + args.stage)):
        raise RuntimeError("one-attempt guard: stage already attempted; explicit approval needed to retry")
    if args.stage == "primary":
        if args.source is None:
            raise ValueError("committed source freeze required")
        args.source = args.source.resolve()
        if not args.source.is_relative_to(BASE.resolve()):
            raise PermissionError("source path outside Amendment1")
    if args.data_root.resolve() != Path(contract["approved_data_root"]).resolve():
        raise PermissionError("data root differs from owner-approved existing restoration")
    manifest = read_manifest(MANIFEST)
    out = new_run_dir(BASE, args.stage)
    budget = Budget(args.stage)
    reads: list[dict] = []
    write_json(
        out / "environment.json",
        dict(
            git=state,
            environment=environment(),
            proposal=sha256(CONFIG),
            contract=sha256(CONTRACT),
            manifest=sha256(MANIFEST),
            threads=1,
        ),
    )
    try:
        with threadpool_limits(limits=1):
            if args.stage == "source":
                source(cfg, args.data_root, manifest, out, budget, reads)
            else:
                assert args.source is not None
                primary(cfg, args.data_root, manifest, args.source, out, budget, reads)
        write_json(
            out / "status.json",
            dict(status="completed", stage=args.stage, secondary_executed=False, protected_data_access=False),
        )
    except BaseException as exc:
        write_json(
            out / "status.json",
            dict(status="failed", error=str(exc), traceback=traceback.format_exc(), secondary_executed=False),
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        write_json(out / "read_log.json", reads)
        write_json(out / "resources.json", budget.record())
        print(out, flush=True)


if __name__ == "__main__":
    main()
