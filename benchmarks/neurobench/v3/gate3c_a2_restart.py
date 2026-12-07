"""Exactly one owner-approved unchanged-method restart; cumulative accounting."""

from __future__ import annotations

import argparse
import json
import signal
import time
import traceback
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.neurobench.v3 import gate3c_a2 as original
from benchmarks.neurobench.v3 import gate3c_a2_report as report
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json
from neuroshift.v3.data import read_manifest, sha256

ROOT = original.ROOT
BASE = original.BASE
CONFIG = original.CONFIG
CONTRACT = ROOT / "configs/v3/gate3c_a2_restart.json"
REPAIR = "7b75033c6b3962be74702f96bd9371161dcfe87e"
FAILED = BASE / "20261207T180315Z_primary"
FIRST = "2016-10-12"


def first_date_reproduction(out: Path, failed: Path = FAILED) -> dict:
    """No new fit/read: compare all deterministic saved arrays and live rows."""
    old_rows = json.loads((failed / (FIRST + "_rows.json")).read_text())
    new_rows = json.loads((out / (FIRST + "_rows.json")).read_text())
    assert len(new_rows) == len(old_rows) == 16
    checks, maximum = 0, 0.0
    for actual, expected in zip(new_rows, old_rows, strict=True):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, (int, float, list)) and not isinstance(value, bool):
                np.testing.assert_allclose(actual[key], value, rtol=0, atol=1e-8, equal_nan=True)
            else:
                assert actual[key] == value, key
            checks += 1
    with (
        np.load(failed / (FIRST + ".npz"), allow_pickle=False) as old,
        np.load(out / (FIRST + ".npz"), allow_pickle=False) as new,
    ):
        assert set(old.files) == set(new.files)
        for key in old.files:
            actual, expected = new[key], old[key]
            assert actual.shape == expected.shape and actual.dtype == expected.dtype, key
            if np.issubdtype(expected.dtype, np.floating):
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8, equal_nan=True, err_msg=key)
                finite = np.isfinite(actual) & np.isfinite(expected)
                if finite.any():
                    maximum = max(maximum, float(np.max(np.abs(actual[finite] - expected[finite]))))
            else:
                np.testing.assert_array_equal(actual, expected, err_msg=key)
            checks += 1
    return dict(
        status="passed",
        date=FIRST,
        checks=checks,
        maximum_array_difference=maximum,
        absolute_tolerance=1e-8,
        relative_tolerance=0,
        scope="all sixteen live rows, six budgets, all numerical arrays and paid payloads; timing excluded",
        verified_before_next_recording=True,
    )


def claim_restart(base: Path, out: Path, state: dict) -> None:
    if not (base / "ATTEMPT.json").exists():
        raise PermissionError("original attempt marker must remain")
    if list(base.glob("*_restart_primary")) != [out]:
        raise RuntimeError("exactly one approved restart, no further automatic retry")
    with (base / "RESTART_ATTEMPT.json").open("x") as handle:
        json.dump(
            dict(
                run=str(out),
                study_attempt=2,
                approved_restarts=1,
                git=state,
                repair_checkpoint=REPAIR,
                original_marker="ATTEMPT.json",
            ),
            handle,
            indent=2,
        )


class RestartBudget(original.Budget):
    def __init__(self, out: Path, prior: dict, install_timer: bool = True):
        self.out, self.prior = out, prior
        self.wall = time.monotonic()
        self.first_verified = False
        remaining = 3000 - prior["primary_cpu_seconds"] - original.cpu()
        if remaining <= 0:
            raise TimeoutError("cumulative replay allocation exhausted before restart")
        if install_timer:
            signal.signal(signal.SIGPROF, self.timeout)
            signal.setitimer(signal.ITIMER_PROF, remaining)

    @staticmethod
    def timeout(_signal: int, _frame: object) -> None:
        raise TimeoutError("cumulative replay allocation exhausted")

    def check(self, prospective: int = 0) -> None:
        size = sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file()) if prospective else 0
        original.check_limits(original.cpu() + self.prior["primary_cpu_seconds"], size, prospective)
        # The hash-bound original driver calls check(1) after persisting each date,
        # before returning to its next load_role call. No learner or scorer changes.
        if prospective == 1 and not self.first_verified:
            result = first_date_reproduction(self.out)
            write_json(self.out / "first_date_reproduction.json", result)
            self.first_verified = True
            print("first-date numerical reproduction passed before next DEV load", flush=True)

    def record(self) -> dict:
        import resource

        return dict(
            stage="primary_restart",
            cpu_seconds=original.cpu(),
            prior_primary_cpu_seconds=self.prior["primary_cpu_seconds"],
            cumulative_primary_cpu_seconds=self.prior["primary_cpu_seconds"] + original.cpu(),
            prior_analysis_cpu_seconds=self.prior["analysis_cpu_seconds"],
            prior_engineering_charge_preserved=self.prior["engineering_charge"],
            wall_seconds=time.monotonic() - self.wall,
            new_research_artifact_bytes=sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file()),
            first_date_verified_before_next_recording=self.first_verified,
            max_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_fits=0,
            secondary_cpu_seconds=0,
        )


def validate(contract: dict) -> None:
    if contract["approved_scope"] != "exactly_one_unchanged_method_restart" or contract["repair_checkpoint"] != REPAIR:
        raise PermissionError("restart approval scope mismatch")
    if contract["source_fits"] != 0 or contract["secondary_approved"] or contract["protected_data_approved"]:
        raise PermissionError("unauthorized additional scope")
    for name, digest in contract["bound_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("restart-bound file changed: " + name)
    if json.loads((FAILED / "status.json").read_text())["status"] != "failed":
        raise PermissionError("original failed attempt must be preserved")
    if not contract["preflight_passed"]:
        raise PermissionError("cumulative resource preflight must pass")
    if git_state(ROOT)["dirty"]:
        raise RuntimeError("commit complete additive authorization/code/tests before raw access")


def execute(contract: dict, data_root: Path) -> None:
    if (BASE / "RESTART_ATTEMPT.json").exists() or list(BASE.glob("*_restart_primary")):
        raise RuntimeError("approved restart already spent; stop for owner review")
    if data_root.resolve() != Path(contract["approved_data_root"]).resolve():
        raise PermissionError("not the approved existing restoration")
    cfg = json.loads(CONFIG.read_text())
    manifest = read_manifest(ROOT / cfg["data"]["manifest"])
    with np.load(ROOT / cfg["frozen_source"]["path"], allow_pickle=False) as source:
        frozen = {k: source[k] for k in source.files}
    out = new_run_dir(BASE, "restart_primary")
    state = git_state(ROOT)
    claim_restart(BASE, out, state)
    budget = RestartBudget(out, contract["prior_resources"])
    reads: list[dict] = []
    write_json(
        out / "environment.json",
        dict(
            git=state,
            environment=environment(),
            contract=sha256(CONTRACT),
            proposal=sha256(CONFIG),
            threads=1,
            source_fits=0,
            prior_resources=contract["prior_resources"],
        ),
    )
    try:
        with threadpool_limits(limits=1):
            original.primary(cfg, data_root, manifest, frozen, out, budget, reads)
        if not budget.first_verified:
            raise AssertionError("first-date reproduction never completed")
        write_json(
            out / "status.json",
            dict(
                status="completed",
                stage="primary_restart",
                source_fits=0,
                secondary_executed=False,
                protected_recordings_opened=0,
                owner_review_required=True,
                no_further_retry=True,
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
                no_further_retry=True,
            ),
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        write_json(out / "read_log.json", reads)
        write_json(out / "resources.json", budget.record())
        print(out, flush=True)


def analyse(contract: dict, run: Path) -> None:
    run = run.resolve()
    if not run.is_relative_to(BASE.resolve()) or not run.name.endswith("_restart_primary"):
        raise PermissionError("not the authorized restart artifact directory")
    if list(BASE.glob("*_restart_analysis")):
        raise RuntimeError("restart report already attempted; stop for review")
    import subprocess

    subprocess.run(
        ["git", "cat-file", "-e", "HEAD:" + str((run / "status.json").relative_to(ROOT))], cwd=ROOT, check=True
    )
    out = new_run_dir(BASE, "restart_analysis")
    remaining = 1000 - contract["prior_resources"]["analysis_cpu_seconds"] - original.cpu()
    if remaining <= 0:
        raise TimeoutError("cumulative analysis budget exhausted")
    signal.signal(signal.SIGPROF, RestartBudget.timeout)
    signal.setitimer(signal.ITIMER_PROF, remaining)
    write_json(
        out / "environment.json",
        dict(
            git=git_state(ROOT),
            environment=environment(),
            contract=sha256(CONTRACT),
            run=str(run),
            raw_recordings_opened=0,
        ),
    )
    try:
        with threadpool_limits(limits=1):
            gate = report.analyse(run, out)
        write_json(
            out / "status.json", dict(status="completed", primary_status=gate["status"], owner_review_required=True)
        )
    except BaseException as exc:
        write_json(out / "status.json", dict(status="failed", error=str(exc), traceback=traceback.format_exc()))
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        write_json(
            out / "resources.json",
            dict(
                stage="restart_analysis",
                cpu_seconds=original.cpu(),
                prior_analysis_cpu_seconds=contract["prior_resources"]["analysis_cpu_seconds"],
                cumulative_analysis_cpu_seconds=original.cpu() + contract["prior_resources"]["analysis_cpu_seconds"],
                raw_recordings_opened=0,
                source_fits=0,
                secondary_experiments=0,
            ),
        )
        print(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["primary", "analysis"], required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    contract = json.loads(CONTRACT.read_text())
    validate(contract)
    if args.stage == "primary":
        if args.data_root is None:
            raise ValueError("approved data root required")
        execute(contract, args.data_root)
    else:
        if args.run is None:
            raise ValueError("committed restart run required")
        analyse(contract, args.run)


if __name__ == "__main__":
    main()
