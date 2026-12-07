"""One approved A3 attempt with a committed pre-data contract and strict role firewall."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import signal
import time
import traceback
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.neurobench.v3.gate3c_a1 import cpu
from benchmarks.neurobench.v3.gate3c_a1_models import prepare
from benchmarks.neurobench.v3.gate3c_a3_eval import NEW, initialize, run_case
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json
from neuroshift.v3.budgeted import BUDGETS, unpack
from neuroshift.v3.data import load_dev, read_manifest, sha256
from neuroshift.v3.evidence import Evidence, EvidenceBank

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/v3/gate3c_a3"
CONFIG = ROOT / "configs/v3/gate3c_amendment3.json"
CONTRACT = ROOT / "configs/v3/gate3c_a3_execution.json"
OLD = ROOT / "results/v3/gate3c_a2/20261207T193634Z_restart_primary"
PROPOSAL = "6ace784250237cf0d89ded7ea43ff824bfa80a0d"
PREPARATION = [p for p in (ROOT / "results/protocol_review").glob("*gate3c_amendment3*") if p.is_dir()]


def schema_hash(cfg: dict) -> str:
    return hashlib.sha256(
        json.dumps(dict(model=cfg["accepted_decoder"], hashes=cfg["accepted_sha256"]), sort_keys=True).encode()
    ).hexdigest()


def validate_role(cfg: dict, role: str, date: str) -> None:
    if role != "primary" or date not in cfg["data"]["assessment_dates"]:
        raise PermissionError("not an approved A3 DEV assessment role; reject before any filesystem access")


def load_role(root: Path, manifest: dict, cfg: dict, role: str, date: str, reads: list) -> tuple:
    validate_role(cfg, role, date)
    entry = dict(date=date, role=role, loaded=False)
    reads.append(entry)
    started = time.perf_counter_ns()
    result = load_dev(root, manifest, date)
    entry.update(loaded=True, integrity_and_load_ms=(time.perf_counter_ns() - started) / 1e6)
    return result


def claim_attempt(base: Path, out: Path, state: dict) -> None:
    if list(base.glob("*_primary")) != [out]:
        raise RuntimeError("one registered A3 attempt; no automatic resume or retry")
    with (base / "ATTEMPT.json").open("x") as f:
        json.dump(dict(run=str(out), git=state, proposal=PROPOSAL, primary="P10", attempt=1), f, indent=2)


def logical_bytes() -> int:
    return sum(p.stat().st_size for d in [BASE, *PREPARATION] for p in d.rglob("*") if p.is_file())


def check_limits(used_cpu: float, retained: int, prospective: int = 0, allocation: float = 3000) -> None:
    if used_cpu > allocation:
        raise TimeoutError("registered A3 stage CPU allocation exhausted")
    if retained + prospective > 700000000:
        raise OSError("registered A3 retained allocation exhausted; preserve all files")


class Budget:
    def __init__(self, allocation: int = 3000, timer: bool = True):
        self.allocation, self.wall = allocation, time.monotonic()
        check_limits(cpu(), logical_bytes(), allocation=allocation)
        if timer:
            signal.signal(signal.SIGPROF, self.timeout)
            signal.setitimer(signal.ITIMER_PROF, max(0.001, allocation - cpu()))

    @staticmethod
    def timeout(_signum: int, _frame: object) -> None:
        raise TimeoutError("registered A3 CPU timer exhausted")

    def check(self, prospective: int = 0) -> None:
        check_limits(cpu(), logical_bytes() if prospective else 0, prospective, self.allocation)

    def record(self) -> dict:
        return dict(
            cpu_seconds=cpu(),
            wall_seconds=time.monotonic() - self.wall,
            cumulative_A3_retained_bytes=logical_bytes(),
            engineering_and_reserve_charge_once=3200,
            engineering_charge_scope=(
                "includes all proposal/implementation/checks/CI; "
                "original 1600 plus reserve 1600 fully charged once, never reset"
            ),
            replay_allocation=3000,
            analysis_allocation=1000,
            total_CPU_ceiling=7200,
            max_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            max_rss_note="Darwin bytes; Linux KiB; RAM is separate from file budget",
            source_fits=0,
            new_dependencies=0,
            downloads=0,
        )


def storage_preflight() -> dict:
    rows = [r for r in json.loads((OLD / "rows.json").read_text()) if r["arm"] == "F20"]
    total, details = 60000000, []
    for r in rows:
        nt, nq, nf = r["trial_count"], r["queries"], r["future_count"]
        # Exactly the arrays written by run_case. All are float64/int64; zero aliases share storage.
        trial = nt * (23 * 2 + 23 + 1 + 2 + 2) * 8
        new_coef = 3 * sum(min(k, nq) + 1 for k in BUDGETS if k) * 193 * 2 * 8
        reset_coef = (nq + 1) * 193 * 2 * 8
        latency = max(0, min(10000, r["count"] - 1000)) * 16
        size = trial + nf * len(NEW) * 2 * 8 + new_coef + reset_coef + latency
        details.append(dict(date=r["date"], array_bytes=size, future_bins=nf, trials=nt, paid_queries=nq))
        total += size
    prior = sum(p.stat().st_size for d in [BASE, *PREPARATION] for p in d.rglob("*") if p.is_file())
    if total > 674410576 or total + prior > 700000000:
        raise OSError("exact implementation preflight exceeds frozen allocation; do not start")
    free = shutil.disk_usage(BASE.parent if BASE.parent.exists() else ROOT).free
    if free < 1000000000:
        raise OSError("insufficient free disk for the frozen A3 attempt")
    return dict(
        status="passed",
        array_and_metadata_bound=total,
        metadata_header_margin=60000000,
        prior_proposal_evidence_bytes=prior,
        cumulative_bound=total + prior,
        retained_ceiling=700000000,
        total_incremental_file_ceiling=1000000000,
        free_disk_bytes=free,
        dates=details,
        raw_recordings_opened=0,
        input_hashes="copied from accepted metadata; no raw stat or hash",
        source_fits=0,
    )


def apply_archival_references(date: str, rows: list[dict]) -> dict:
    accepted = {r["arm"]: r for r in json.loads((OLD / "rows.json").read_text()) if r["date"] == date}
    measured = {}
    fields = [
        "prequential_r2",
        "future_r2",
        "prequential_angle",
        "future_angle",
        "count",
        "future_count",
        "sum_y",
        "sum_yy",
        "future_sum_y",
        "future_sum_yy",
    ]
    for alias, original in [("F20_reference", "F20"), ("U00_reference", "U00")]:
        row = next(r for r in rows if r["arm"] == alias)
        measured[alias] = {k: row[k] for k in fields}
        for key in fields:
            row[key] = accepted[original][key]
        row["archival_source"] = str(OLD.relative_to(ROOT)) if OLD.is_relative_to(ROOT) else str(OLD)
    return measured


def reproduce(date: str, rows: list[dict], arrays: dict, temporary: dict, noise: float) -> tuple[dict, list[Evidence]]:
    expected_rows = {r["arm"]: r for r in json.loads((OLD / "rows.json").read_text()) if r["date"] == date}
    table = {r["arm"]: r for r in rows}
    checked, maximum = 0, 0.0

    def equal(a, b) -> None:
        nonlocal checked, maximum
        if a is None or b is None:
            assert a is b
        else:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-8, equal_nan=True)
            aa, bb = np.asarray(a), np.asarray(b)
            if aa.size:
                maximum = max(maximum, float(np.max(np.abs(aa - bb))))
        checked += 1

    for cap in BUDGETS:
        actual, prior = table[f"R{cap:02}"], expected_rows[f"F{cap:02}"]
        for key in [
            "prequential_r2",
            "future_r2",
            "prequential_angle",
            "future_angle",
            "queries",
            "count",
            "future_count",
            "sum_y",
            "sum_yy",
            "future_sum_y",
            "future_sum_yy",
        ]:
            equal(actual[key], prior[key])
    for alias, original in [("F20_reference", "F20"), ("U00_reference", "U00")]:
        for key, value in temporary.get("reference_measurements", {}).get(alias, {}).items():
            equal(value, expected_rows[original][key])
    prior_events = json.loads((OLD / (date + "_diagnostics.json")).read_text())["feedback"]
    assert len(prior_events) == len(temporary["records"])
    canonical = []
    with np.load(OLD / (date + ".npz"), allow_pickle=False) as old:
        equal(arrays["reset_snapshots"], old["full_snapshots"])
        equal(temporary["reset_future_prediction"], old["future_prediction"])
        equal(temporary["future_y"], old["future_y"])
        for key in ["target_trial_counts", "target_trial_sum", "target_trial_square"]:
            equal(arrays[key], old[key])
        xx = unpack(old["full_query_xx"], 193)
        xy, ns = old["full_query_xy"], old["full_query_count"]
        for j, record in enumerate(temporary["records"]):
            for key, value in prior_events[j].items():
                assert record.meta[key] == value, key
            equal(temporary["raw_stats"][j]["xx"], xx[j])
            equal(temporary["raw_stats"][j]["xy"], xy[j])
            equal(record.meta["count"], ns[j])
            canonical.append(Evidence.create(dict(record.meta), xx[j], xy[j], noise))
    return dict(
        status="passed",
        date=date,
        checks=checked,
        maximum_difference=maximum,
        reset_budgets=list(BUDGETS),
        verified_before_next_recording=True,
        history_storage="canonical accepted A2 data-only query records, reused only after live equality checks",
    ), canonical


def primary(cfg: dict, root: Path, manifest: dict, frozen: dict, out: Path, budget: Budget, reads: list) -> None:
    schema = schema_hash(cfg)
    bank = EvidenceBank(cfg["allowed_inputs"], schema)
    rows_all, empty, reproductions = [], [], []
    for ordinal, date in enumerate(cfg["data"]["assessment_dates"]):
        bank.begin(ordinal)
        budget.check()
        # Histories and all retrieval choices are frozen before current raw access.
        bundle = initialize(bank, ordinal, frozen)
        n, y = load_role(root, manifest, cfg, "primary", date, reads)
        c = prepare(n, y, dict(mean=frozen["source_mean"], w=frozen["w"]))
        try:
            if not len(c.trials):
                empty.append(dict(date=date, reason="no structural post-calibration trials"))
                bank.finish(ordinal, [], len(n.counts) - 1)
            else:
                meta = dict(
                    session=ordinal, date=date, dataset_sha256=cfg["allowed_inputs"][ordinal]["sha256"], schema=schema
                )
                rows, arrays, diag, temp = run_case(c, frozen, bundle, meta, budget.check)
                temp["reference_measurements"] = apply_archival_references(date, rows)
                budget.check(sum(v.nbytes for v in arrays.values()) + 1000000)
                np.savez_compressed(out / (date + ".npz"), **arrays)
                write_json(out / (date + "_diagnostics.json"), diag)
                write_json(out / (date + "_rows.json"), rows)
                # Preserve date outputs before checking reproduction or allowing donation/next load.
                result, canonical = reproduce(date, rows, arrays, temp, float(frozen["noise"]))
                reproductions.append(result)
                write_json(out / (date + "_evidence.json"), [r.reference() for r in canonical])
                if any(r["future_eligible"] != (date in cfg["data"]["future_panel_dates"]) for r in rows):
                    raise AssertionError("fixed future panel changed")
                bank.finish(ordinal, canonical, len(n.counts) - 1)
                rows_all.extend(rows)
                print(date, "scored", len(rows), "reset reproduced", result["maximum_difference"], flush=True)
                del arrays, temp, diag, canonical
        except BaseException as exc:
            partial = getattr(exc, "a3_partial", None)
            if partial is not None:
                write_json(out / (date + "_partial_state.json"), partial)
            raise
        finally:
            write_json(out / "rows.json", rows_all)
            write_json(out / "unevaluable.json", empty)
            write_json(out / "read_log.json", reads)
            write_json(out / "reproduction.json", reproductions)
        del bundle, c, n, y
        budget.check(1)
    actual = [r["date"] for r in rows_all if r["arm"] == "R20" and r["queries"] >= 10]
    if actual != cfg["data"]["whole_panel_dates"]:
        raise AssertionError("fixed whole-session panel changed")
    write_json(
        out / "bank_summary.json",
        dict(
            records=len(bank.records),
            completed_dates=bank.next_session,
            history_is_data_only=True,
            source_prior_copies_per_solve=1,
        ),
    )


def verify_contract() -> tuple[dict, dict]:
    cfg, contract = json.loads(CONFIG.read_text()), json.loads(CONTRACT.read_text())
    if (
        contract.get("approved") is not True
        or contract["proposal_commit"] != PROPOSAL
        or contract["approved_scope"] != "one_complete_A3_primary_grid"
        or contract.get("primary_id") != "P10"
        or contract.get("authorized_attempts") != 1
        or contract.get("protected_recording_access") is not False
    ):
        raise PermissionError("not the exact owner-approved A3 protocol")
    for name, digest in contract["bound_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("execution-bound file changed: " + name)
    if git_state(ROOT)["dirty"]:
        raise RuntimeError("commit all implementation, tests, configuration and evidence before raw access")
    return cfg, contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    cfg, contract = verify_contract()
    if (BASE / "ATTEMPT.json").exists() or list(BASE.glob("*_primary")):
        raise RuntimeError("A3 attempt already spent; no automatic retry")
    if args.data_root.resolve() != Path(contract["approved_data_root"]).resolve():
        raise PermissionError("not the approved existing restoration")
    if json.loads((ROOT / contract["preflight"]).read_text())["status"] != "passed":
        raise PermissionError("storage preflight missing")
    manifest = read_manifest(ROOT / cfg["data"]["manifest"])
    with np.load(ROOT / cfg["frozen_source"]["path"], allow_pickle=False) as src:
        frozen = {k: src[k] for k in src.files}
    out = new_run_dir(BASE, "primary")
    claim_attempt(BASE, out, git_state(ROOT))
    budget = Budget()
    reads: list[dict] = []
    write_json(
        out / "environment.json",
        dict(
            git=git_state(ROOT),
            environment=environment(),
            contract_sha256=sha256(CONTRACT),
            proposal_sha256=sha256(CONFIG),
            schema=schema_hash(cfg),
            threads=1,
        ),
    )
    try:
        with threadpool_limits(limits=1):
            primary(cfg, args.data_root, manifest, frozen, out, budget, reads)
        write_json(
            out / "status.json",
            dict(
                status="completed",
                primary="P10",
                owner_review_required=True,
                protected_recordings_opened=0,
                source_fits=0,
                no_diagnostic_rescue=True,
            ),
        )
    except BaseException as exc:
        write_json(
            out / "status.json",
            dict(
                status="failed",
                error=str(exc),
                traceback=traceback.format_exc(),
                scientific_verdict="unevaluable",
                owner_review_required=True,
                retry_authorized=False,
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
