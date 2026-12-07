"""One owner-approved A2 attempt, with inherited source state and no secondary path."""

from __future__ import annotations

import argparse
import json
import signal
import time
import traceback
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.neurobench.v3.gate3c_a1 import cpu
from benchmarks.neurobench.v3.gate3c_a1_models import prepare
from benchmarks.neurobench.v3.gate3c_a2_eval import run_case
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json
from neuroshift.v3.budgeted import StreamingFull
from neuroshift.v3.data import load_dev, read_manifest, sha256

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/v3/gate3c_a2"
CONFIG = ROOT / "configs/v3/gate3c_amendment2.json"
CONTRACT = ROOT / "configs/v3/gate3c_a2_execution.json"
OLD = ROOT / "results/v3/gate3c_a1/20261207T153623Z_primary"


def validate_role(cfg: dict, role: str, date: str) -> None:
    if role == "primary" and date in cfg["data"]["assessment_dates"]:
        return
    if role == "latency" and date == cfg["data"]["source_latency_only_date"]:
        return
    raise PermissionError("outside approved A2 roles; reject before any filesystem access")


def load_role(root: Path, manifest: dict, cfg: dict, role: str, date: str, reads: list) -> tuple:
    validate_role(cfg, role, date)
    record = dict(date=date, role=role, loaded=False)
    reads.append(record)
    started = time.perf_counter_ns()
    result = load_dev(root, manifest, date)
    record.update(loaded=True, load_integrity_io_ms=(time.perf_counter_ns() - started) / 1e6)
    return result


def claim_attempt(base: Path, out: Path, state: dict) -> None:
    if list(base.glob("*_primary")) != [out]:
        raise RuntimeError("one-attempt guard: preserve all prior attempts; no retry")
    with (base / "ATTEMPT.json").open("x") as handle:
        json.dump(dict(run=str(out), git=state, attempt=1, source_fits=0, secondary_approved=False), handle, indent=2)


def check_limits(used_cpu: float, size: int, prospective: int = 0) -> None:
    if used_cpu > 3000:
        raise TimeoutError("registered replay/latency CPU allocation exhausted")
    if size + prospective > 700000000:
        raise OSError("registered retained-artifact allocation exhausted")


class Budget:
    def __init__(self):
        self.wall = time.monotonic()
        remaining = 3000 - cpu()
        check_limits(cpu(), 0)
        signal.signal(signal.SIGPROF, self.timeout)
        signal.setitimer(signal.ITIMER_PROF, remaining)

    @staticmethod
    def timeout(_signal: int, _frame: object) -> None:
        raise TimeoutError("registered replay/latency CPU allocation exhausted")

    def check(self, prospective: int = 0) -> None:
        size = sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file()) if prospective else 0
        check_limits(cpu(), size, prospective)

    def record(self) -> dict:
        import resource

        return dict(
            stage="primary",
            cpu_seconds=cpu(),
            wall_seconds=time.monotonic() - self.wall,
            new_research_artifact_bytes=sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file()),
            engineering_reserve_charged_once=1600,
            analysis_allocation=1000,
            max_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            max_rss_note="bytes on Darwin, KiB on Linux",
            source_fits=0,
            secondary_cpu_seconds=0,
        )


def storage_preflight(cfg: dict) -> dict:
    rows = [r for r in json.loads((OLD / "rows.json").read_text()) if r["arm"] == "P07"]
    total = 20000000
    details = []
    for row in rows:
        date = row["date"]
        with np.load(OLD / (date + ".npz"), allow_pickle=False) as f:
            trials = f["trials"]
        n = len(trials)
        q = min(n // 5, 20)
        nf = int(row["future_count"])
        # Exact array-shape bound, including a worst-case target change every paid bin.
        trial_bytes = n * (16 * 2 * 8 + 16 * 8 + 8 + 2 * 8 + 2 * 8 + 2 * 8 + 8)
        payload_bytes = sum(int(trials[i, 1] - trials[i, 0]) * 40 for i in range(4, min(n, 100), 5))
        shape_bytes = trial_bytes + nf * 128 + payload_bytes + (q + 2) * 8
        for width in [193, 3, 5]:
            stat_bytes = (width * (width + 1) // 2 + width * 2 + 6) * 8 + 8
            shape_bytes += (2 * q + 2) * stat_bytes
        shape_bytes += (q + 1) * (193 + 3 + 3 + 5) * 2 * 8
        # ZIP/NPY headers, small JSON and read/event ledgers are covered by the20 MB margin.
        total += shape_bytes
        details.append(dict(date=date, array_byte_bound=shape_bytes, queries=q, future_bins=nf))
    if total > cfg["budget"]["allocations_bytes"]["retained"]:
        raise OSError("preflight retention plan exceeds frozen700 MB; do not start")
    return dict(
        status="passed",
        retained_upper_bound_bytes=total,
        retained_cap_bytes=700000000,
        margin_bytes=20000000,
        dates=details,
        raw_recordings_opened=0,
        source_fits=0,
        data_hashes="copied from approved manifest/contract, no raw stat/hash in preflight",
    )


def reproduce(date: str, rows: list[dict], arrays: dict) -> dict:
    old = {r["arm"]: r for r in json.loads((OLD / "rows.json").read_text()) if r["date"] == date}
    current = {r["arm"]: r for r in rows}
    maximum = 0.0
    checks = 0
    for new, prior in [("F10", "P07"), ("A10", "P03"), ("L10", "P02"), ("U00", "P08")]:
        for field in ["prequential_r2", "future_r2", "prequential_angle", "future_angle", "count", "future_count"]:
            a, b = current[new][field], old[prior][field]
            if a is None or b is None:
                if a is not b:
                    raise AssertionError("reproduction missing-score mismatch")
            else:
                maximum = max(maximum, abs(a - b))
                if abs(a - b) > 1e-8:
                    raise AssertionError(f"A1 reproduction failed {date}/{new}/{field}")
            checks += 1
        for field in ["sum_y", "sum_yy", "future_sum_y", "future_sum_yy"]:
            np.testing.assert_allclose(current[new][field], old[prior][field], rtol=0, atol=1e-8)
            checks += 1
    with np.load(OLD / (date + ".npz"), allow_pickle=False) as f:
        for family, arm in [("full", "P07"), ("affine", "P03"), ("legacy", "P02"), ("quadratic", "P04")]:
            expected = f[arm + "_snapshots"]
            actual = arrays[family + "_snapshots"][: len(expected)]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
            checks += len(expected)
        np.testing.assert_array_equal(arrays["trials"], f["trials"])
        np.testing.assert_array_equal(arrays["target_trial_counts"], f["target_trial_counts"])
    return dict(date=date, checks=checks, maximum_difference=maximum, status="passed")


def latency(n, frozen: dict) -> dict:
    model = StreamingFull(frozen, frozen["full_source"])
    if len(n.counts) < 11000:
        raise ValueError("latency source too short")
    samples = []
    for i in range(11000):
        t = time.perf_counter_ns()
        model.predict(n.counts[i], int(n.blocks[i]))
        elapsed = (time.perf_counter_ns() - t) / 1e6
        if i >= 1000:
            samples.append(elapsed)
    result: dict = dict(
        source_bins=10000,
        warmup_bins=1000,
        p50_ms=float(np.quantile(samples, 0.5)),
        p95_ms=float(np.quantile(samples, 0.95)),
        p99_ms=float(np.quantile(samples, 0.99)),
        include="192-channel causal preprocessing and folded initial full-neural map",
        exclude=["I/O", "feedback updates", "hardware scheduling"],
        source_labels_used=False,
    )
    if result["p95_ms"] >= 1:
        raise RuntimeError("registered source inference p95 failed")
    return result


def primary(cfg: dict, root: Path, manifest: dict, frozen: dict, out: Path, budget: Budget, reads: list) -> None:
    n, labels = load_role(root, manifest, cfg, "latency", cfg["data"]["source_latency_only_date"], reads)
    del labels
    write_json(out / "latency.json", latency(n, frozen))
    del n
    all_rows = []
    empty = []
    reproductions = []
    archived = json.loads((OLD / "rows.json").read_text())
    for date in cfg["data"]["assessment_dates"]:
        budget.check()
        n, y = load_role(root, manifest, cfg, "primary", date, reads)
        c = prepare(n, y, dict(mean=frozen["source_mean"], w=frozen["w"]))
        if not len(c.trials):
            empty.append(dict(date=date, reason="no structural post-calibration trials"))
        else:
            rows, arrays, diagnostics = run_case(c, frozen, budget.check)
            budget.check(sum(v.nbytes for v in arrays.values()) + 500000)
            np.savez_compressed(out / (date + ".npz"), **arrays)
            write_json(out / (date + "_diagnostics.json"), diagnostics)
            write_json(out / (date + "_rows.json"), rows)
            # Retain this date before checking invariants, including any failed comparison.
            reproductions.append(reproduce(date, rows, arrays))
            expected = date in cfg["data"]["future_panel_dates"]
            if any(r["future_eligible"] != expected for r in rows):
                raise RuntimeError("fixed future panel changed; attempt unevaluable")
            for old_arm, new_arm in [("P01", "H01"), ("P07", "H07"), ("P12", "H12"), ("P13", "H13")]:
                original = next(r for r in archived if r["date"] == date and r["arm"] == old_arm)
                rows.append(
                    dict(
                        **{k: v for k, v in original.items() if k != "arm"},
                        arm=new_arm,
                        archival_only=True,
                        archival_source=str(OLD.relative_to(ROOT)),
                        label_access="archived_" + original["label_access"],
                    )
                )
            all_rows.extend(rows)
            print(date, "scored", len(rows), "future", expected, flush=True)
        write_json(out / "rows.json", all_rows)
        write_json(out / "unevaluable.json", empty)
        write_json(out / "read_log.json", reads)
        write_json(out / "reproduction.json", reproductions)
        del c, n, y
        budget.check(1)
    actual = [r["date"] for r in all_rows if r["arm"] == "F20" and r["queries"] >= 10]
    if actual != cfg["data"]["whole_panel_dates"]:
        raise RuntimeError("fixed whole-session panel changed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    contract = json.loads(CONTRACT.read_text())
    if (
        contract["approved_scope"] != "one_primary_only"
        or contract["proposal_commit"] != "7dd2460dd9a360da85a647252121d00541e42e13"
    ):
        raise PermissionError("owner approval mismatch")
    for name, digest in contract["bound_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("execution-bound file changed: " + name)
    state = git_state(ROOT)
    if state["dirty"] or not state["commit"]:
        raise RuntimeError("commit complete implementation/config/test freeze first")
    if (BASE / "ATTEMPT.json").exists() or list(BASE.glob("*_primary")):
        raise RuntimeError("one-attempt guard: no retry")
    if args.data_root.resolve() != Path(contract["approved_data_root"]).resolve():
        raise PermissionError("not the approved existing restoration")
    preflight = json.loads((ROOT / contract["preflight"]).read_text())
    if preflight["status"] != "passed":
        raise PermissionError("storage preflight must pass")
    manifest = read_manifest(ROOT / cfg["data"]["manifest"])
    with np.load(ROOT / cfg["frozen_source"]["path"], allow_pickle=False) as source:
        frozen = {k: source[k] for k in source.files}
    out = new_run_dir(BASE, "primary")
    claim_attempt(BASE, out, state)
    budget = Budget()
    reads: list[dict] = []
    write_json(
        out / "environment.json",
        dict(
            git=state,
            environment=environment(),
            contract=sha256(CONTRACT),
            proposal=sha256(CONFIG),
            frozen_source=cfg["frozen_source"],
            threads=1,
            source_fits=0,
        ),
    )
    try:
        with threadpool_limits(limits=1):
            primary(cfg, args.data_root, manifest, frozen, out, budget, reads)
        write_json(
            out / "status.json",
            dict(
                status="completed",
                stage="primary",
                secondary_executed=False,
                source_fits=0,
                protected_recordings_opened=0,
                owner_review_required=True,
            ),
        )
    except BaseException as exc:
        write_json(
            out / "status.json",
            dict(
                status="failed",
                error=str(exc),
                traceback=traceback.format_exc(),
                source_fits=0,
                secondary_executed=False,
                owner_review_required=True,
            ),
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        write_json(out / "read_log.json", reads)
        write_json(out / "resources.json", budget.record())
        print(out, flush=True)


if __name__ == "__main__":
    main()
