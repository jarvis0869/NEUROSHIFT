"""Synthetic engineering only: chronological/self-funded evidence and complete A3 replay."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from benchmarks.neurobench.v3 import gate3c_a3 as runner
from benchmarks.neurobench.v3.gate3c_a2_eval import run_case as old_case
from benchmarks.neurobench.v3.gate3c_a3_audit import audit_run
from benchmarks.neurobench.v3.gate3c_a3_eval import initialize, run_case
from benchmarks.neurobench.v3.gate3c_a3_report import analyse, evaluate
from neuroshift.telemetry.record import write_json
from neuroshift.v3.evidence import Evidence, EvidenceBank, EvidenceLearner, add_unique

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC = runpy.run_path(str(ROOT / "tests/v3/test_gate3c_a2.py"))["case"]


@pytest.fixture(scope="module")
def frozen():
    with np.load(ROOT / "results/v3/gate3c_a1/20261207T153547Z_source/models.npz", allow_pickle=False) as src:
        return {k: src[k] for k in src.files}


def evidence(session=0, query=1, width=4, count=3, sign=1):
    x = np.random.default_rng(session * 50 + query).normal(size=(count, width))
    y = np.ones((count, 2)) * sign
    meta = dict(
        date=f"2000-01-{session + 1:02}",
        session=session,
        query=query,
        schema="synthetic",
        dataset_sha256=str(session),
        trial_id=query,
        start=query * 10,
        end=query * 10 + count,
        available=query * 10 + count,
        count=count,
    )
    return Evidence.create(meta, x.T @ x, x.T @ y, 0.2)


def test_data_only_union_one_prior_and_no_double_supervision():
    prior = np.ones((4, 2)) * 0.3
    first, second, current = evidence(query=1), evidence(query=2), evidence(session=1)
    model = EvidenceLearner(prior, (first, second), 10, 1, "synthetic")
    model.observe(current)
    precision = np.eye(4) * 10 + first.gram + second.gram + current.gram
    information = 10 * prior + first.cross + second.cross + current.cross
    np.testing.assert_allclose(model.precision, precision, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.coef, np.linalg.solve(precision, information), rtol=0, atol=1e-12)
    store = {}
    assert add_unique(store, first) and not add_unique(store, first) and len(store) == 1
    with pytest.raises(ValueError):
        add_unique(store, evidence(sign=-1))
    with pytest.raises(PermissionError):
        EvidenceLearner(prior, (first, first), 10, 1, "synthetic")
    with pytest.raises(TypeError):
        first.meta["query"] = 20
    with pytest.raises(ValueError):
        first.gram[0, 0] = 5


def test_chronology_caps_recent_random_and_future_records():
    inputs = [dict(date=f"2000-01-{i + 1:02}", sha256=str(i)) for i in range(3)]
    bank = EvidenceBank(inputs, "synthetic", width=4)
    bank.begin(0)
    assert bank.view(0, 10, "P") == ()
    records = [evidence(query=q) for q in range(1, 21)]
    with pytest.raises(PermissionError):
        bank.finish(0, records, 0)
    with pytest.raises(PermissionError):
        bank.view(1, 10, "P")
    assert bank.view(0, 10, "P") == ()
    bank.finish(0, records, 1000)
    bank.begin(1)
    view = bank.view(1, 10, "P")
    assert len(view) == 10 and all(r.meta["query"] <= 10 and r.meta["session"] < 1 for r in view)
    assert len(bank.view(1, 10, "J")) == len(bank.view(1, 10, "M")) == 10
    assert [r.identity for r in bank.view(1, 10, "J")] == [r.identity for r in bank.view(1, 10, "J")]
    assert bank.view(1, 0, "P") == ()
    with pytest.raises(PermissionError):
        EvidenceLearner(np.zeros((4, 2)), (records[-1],), 10, 1, "synthetic")
    with pytest.raises(PermissionError):
        EvidenceLearner(np.zeros((4, 2)), (evidence(session=1),), 10, 1, "synthetic")
    with pytest.raises(PermissionError):
        EvidenceLearner(np.zeros((4, 2)), (records[0],), 10, 1, "different-schema")


def test_zero_valid_query_charged_without_information_and_prefix_clock():
    model = EvidenceLearner(np.ones((4, 2)), (), 1, 0, "synthetic")
    initial = model.coef.copy()
    record = evidence(count=0)
    model.observe(record)
    np.testing.assert_array_equal(initial, model.coef)
    assert len(model.current_ids) == 1
    with pytest.raises(PermissionError):
        model.predict(np.ones((2, 4)), record.meta["available"])
    with pytest.raises(PermissionError):
        model.observe(evidence(query=2))
    model.predict(np.ones((2, 4)), record.meta["available"] + 1)


def test_P10_ignores_earlier_queries_11_to_20():
    def build(changed):
        bank = EvidenceBank([dict(date="2000-01-01", sha256="0"), dict(date="2000-01-02", sha256="1")], "synthetic", 4)
        bank.begin(0)
        bank.finish(0, [evidence(query=q, sign=-100 if changed and q > 10 else 1) for q in range(1, 21)], 1000)
        bank.begin(1)
        return bank

    a, b = build(False), build(True)
    for family in ["P", "M", "J"]:
        x = EvidenceLearner(np.zeros((4, 2)), a.view(1, 10, family), 10, 1, "synthetic")
        y = EvidenceLearner(np.zeros((4, 2)), b.view(1, 10, family), 10, 1, "synthetic")
        np.testing.assert_array_equal(x.coef, y.coef)
    x = EvidenceLearner(np.zeros((4, 2)), a.view(1, 20, "P"), 20, 1, "synthetic")
    y = EvidenceLearner(np.zeros((4, 2)), b.view(1, 20, "P"), 20, 1, "synthetic")
    assert not np.array_equal(x.coef, y.coef)


@pytest.mark.parametrize(
    "role,date",
    [("source", "2016-09-26"), ("primary", "2016-10-05"), ("primary", "2022-06-08"), ("latency", "2016-10-12")],
)
def test_role_guard_before_loader(role, date, monkeypatch):
    cfg = json.loads(runner.CONFIG.read_text())
    monkeypatch.setattr(runner, "load_dev", lambda *args: pytest.fail("forbidden filesystem access"))
    with pytest.raises(PermissionError):
        runner.load_role(Path("/never/resolve"), {}, cfg, role, date, [])


def fixture_run(tmp_path, frozen, monkeypatch, fail_second=False):
    cfg = json.loads(runner.CONFIG.read_text())
    dates = ["2000-01-01", "2000-01-02", "2000-01-03"]
    cfg["data"].update(assessment_dates=dates, future_panel_dates=dates[:2], whole_panel_dates=dates[:2])
    cfg["allowed_inputs"] = [dict(date=d, sha256=str(i)) for i, d in enumerate(dates)]
    cases = {}
    old = tmp_path / "synthetic_A2_reference"
    old.mkdir()
    all_old = []
    for i, date in enumerate(dates):
        c = SYNTHETIC(frozen, nt=110 if i < 2 else 0)
        c.neural.date = date
        cases[date] = c
        if i < 2:
            rows, arrays, diagnostics = old_case(c, frozen)
            np.savez_compressed(old / (date + ".npz"), **arrays)
            write_json(old / (date + "_diagnostics.json"), diagnostics)
            all_old.extend(rows)
    write_json(old / "rows.json", all_old)
    monkeypatch.setattr(runner, "OLD", old)
    monkeypatch.setattr(runner, "load_dev", lambda root, manifest, date: (cases[date].neural, cases[date].labels))
    if fail_second:
        original = runner.reproduce

        def reject(date, *args):
            if date == dates[1]:
                raise AssertionError("synthetic injected reproduction failure")
            return original(date, *args)

        monkeypatch.setattr(runner, "reproduce", reject)
    out = tmp_path / "synthetic_primary"
    out.mkdir()
    reads = []
    runner.primary(cfg, Path("/synthetic-only"), {}, frozen, out, runner.Budget(timer=False), reads)
    return cfg, out, old


def test_full_driver_all_reset_points_empty_date_and_independent_reader(tmp_path, frozen, monkeypatch):
    cfg, out, old = fixture_run(tmp_path, frozen, monkeypatch)
    assert len(json.loads((out / "rows.json").read_text())) == 56
    assert len(json.loads((out / "read_log.json").read_text())) == 3
    assert len(json.loads((out / "unevaluable.json").read_text())) == 1
    audit = audit_run(out, old, cfg, frozen)
    assert audit["status"] == "passed" and audit["total_checks"] > 500
    assert audit["maximum_coefficient_difference"] < 1e-8
    write_json(out / "status.json", dict(status="completed"))
    report = tmp_path / "synthetic_analysis"
    report.mkdir()
    gate = analyse(out, report, cfg, old)
    assert gate["status"] == "unevaluable"  # fewer than thirty dates, never a real primary result
    with np.load(out / "2000-01-01.npz", allow_pickle=False) as a:
        for family in ["P", "M", "J"]:
            np.testing.assert_allclose(a[family + "10_snapshots"], a["reset_snapshots"][:11], rtol=0, atol=1e-12)


def test_reproduction_failure_preserves_date_and_blocks_next_load(tmp_path, frozen, monkeypatch):
    with pytest.raises(AssertionError, match="synthetic injected reproduction"):
        fixture_run(tmp_path, frozen, monkeypatch, True)
    out = tmp_path / "synthetic_primary"
    assert (out / "2000-01-02.npz").exists()
    assert len(json.loads((out / "rows.json").read_text())) == 28
    assert [r["date"] for r in json.loads((out / "read_log.json").read_text())] == ["2000-01-01", "2000-01-02"]


def test_future_neural_and_unpaid_target_causality(frozen):
    cfg = json.loads(runner.CONFIG.read_text())
    schema = runner.schema_hash(cfg)

    def run(c):
        bank = EvidenceBank([dict(date=c.neural.date, sha256="synthetic")], schema)
        bank.begin(0)
        b = initialize(bank, 0, frozen)
        return run_case(c, frozen, b, dict(date=c.neural.date, dataset_sha256="synthetic", session=0, schema=schema))

    c = SYNTHETIC(frozen)
    _, a, diag, _ = run(c)
    changed = copy.deepcopy(c)
    paid = {e["index"] for e in diag["feedback"]}
    for i, (start, end) in enumerate(c.trials):
        if i not in paid:
            changed.labels.direction[start:end] *= -1
            changed.labels.valid[start:end] = False
    _, b, _, _ = run(changed)
    np.testing.assert_array_equal(a["P10_snapshots"], b["P10_snapshots"])
    changed = copy.deepcopy(c)
    start = int(c.trials[25, 0])
    changed.neural.counts[start:] += 12
    from benchmarks.neurobench.v3.gate3c_a1_models import prepare

    changed = prepare(changed.neural, changed.labels, dict(mean=frozen["source_mean"], w=frozen["w"]))
    _, b, _, _ = run(changed)
    np.testing.assert_array_equal(a["P10_snapshots"][:6], b["P10_snapshots"][:6])


def test_hard_limits_and_single_attempt_guard(tmp_path):
    for cpu, size in [(3001, 0), (0, 700000001)]:
        with pytest.raises((TimeoutError, OSError)):
            runner.check_limits(cpu, size)
    out = tmp_path / "synthetic_primary"
    out.mkdir()
    runner.claim_attempt(tmp_path, out, dict(commit="synthetic", dirty=False))
    with pytest.raises(FileExistsError):
        runner.claim_attempt(tmp_path, out, dict(commit="synthetic", dirty=False))


def test_registered_verdict_cannot_promote_a_diagnostic():
    cfg = json.loads(runner.CONFIG.read_text())
    assert cfg["primary_id"] == "P10"
    assert evaluate([], cfg, {}, False)["status"] == "unevaluable"


def synthetic_verdict_fixture():
    from benchmarks.neurobench.v3.gate3c_a3_eval import ARMS

    cfg = json.loads(runner.CONFIG.read_text())
    dates = [f"synthetic-date-{i:02}" for i in range(40)]
    cfg["data"].update(assessment_dates=dates, future_panel_dates=dates, whole_panel_dates=dates)
    rows = []
    for date in dates:
        for arm in ARMS:
            cap = 20 if arm == "F20_reference" else int(arm[1:]) if arm[0] in "RPMJ" else 0
            rows.append(
                dict(
                    date=date,
                    arm=arm,
                    future_eligible=True,
                    queries=cap,
                    cap=cap,
                    future_r2=0.20 if arm == "R10" else 0.25,
                    prequential_r2=0.16 if arm == "R10" else 0.22,
                    future_angle=56.0 if arm == "R10" else 50.0,
                    target_scalars=cap * 2,
                )
            )
    return cfg, rows, dict(inherited_source_p95_ms=0.1, P10_DEV_p95_ms=0.1)


def test_registered_conjunction_and_diagnostics_cannot_rescue_primary():
    cfg, rows, timing = synthetic_verdict_fixture()
    assert evaluate(rows, cfg, timing, True)["status"] == "passed"
    for row in rows:
        if row["arm"] == "P10":
            row["future_r2"] = 0.19
    gate = evaluate(rows, cfg, timing, True)
    assert gate["status"] == "failed" and gate["primary"] == "P10"
    assert gate["absolute"]["M10"]["passed"] and not gate["criteria"]["absolute"]
    assert gate["diagnostic_rescue"] is False


@pytest.mark.parametrize(
    "failure", ["future_NI", "whole_NI", "angle_NI", "added", "cost", "worst_harm", "rate_harm", "latency"]
)
def test_every_frozen_primary_criterion_is_enforced(failure):
    cfg, rows, timing = synthetic_verdict_fixture()
    primary = [r for r in rows if r["arm"] == "P10"]
    if failure == "future_NI":
        for row in primary:
            row["future_r2"] = 0.229999
    elif failure == "whole_NI":
        for row in primary:
            row["prequential_r2"] = 0.199999
    elif failure == "angle_NI":
        for row in primary:
            row["future_angle"] = 53.00001
    elif failure == "added":
        for row in rows:
            if row["arm"] == "R10":
                row["future_r2"] = 0.235
    elif failure == "cost":
        for row in primary:
            row["target_scalars"] = 25
    elif failure == "worst_harm":
        primary[0]["future_r2"] = 0.05
    elif failure == "rate_harm":
        for row in primary[:5]:
            row["future_r2"] = 0.17
    elif failure == "latency":
        timing["P10_DEV_p95_ms"] = 1.0
    gate = evaluate(rows, cfg, timing, True)
    key = {
        "future_NI": "noninferiority",
        "whole_NI": "noninferiority",
        "angle_NI": "noninferiority",
        "added": "added_value",
        "cost": "feedback_reduction",
        "worst_harm": "harmful_transfer",
        "rate_harm": "harmful_transfer",
        "latency": "computational",
    }[failure]
    assert gate["status"] == "failed" and not gate["criteria"][key]


def test_exact_storage_preflight_is_artifact_only(monkeypatch):
    original = Path.open

    def guard(self, *args, **kwargs):
        assert self.suffix != ".mat" and "/data/raw/" not in str(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    p = runner.storage_preflight()
    assert p["status"] == "passed" and p["array_and_metadata_bound"] <= 674410576
    assert p["raw_recordings_opened"] == 0


def test_current_queries_11_to_20_do_not_change_P10(frozen):
    cfg = json.loads(runner.CONFIG.read_text())
    schema = runner.schema_hash(cfg)

    def execute(c):
        bank = EvidenceBank([dict(date=c.neural.date, sha256="synthetic")], schema)
        bank.begin(0)
        return run_case(
            c,
            frozen,
            initialize(bank, 0, frozen),
            dict(date=c.neural.date, dataset_sha256="synthetic", session=0, schema=schema),
        )

    c = SYNTHETIC(frozen)
    _, a, _, _ = execute(c)
    changed = copy.deepcopy(c)
    for index in range(54, 100, 5):
        left, right = changed.trials[index]
        changed.labels.direction[left:right] *= -1
    _, b, _, _ = execute(changed)
    np.testing.assert_array_equal(a["P10_snapshots"], b["P10_snapshots"])
    from benchmarks.neurobench.v3.gate3c_a3_eval import NEW

    np.testing.assert_array_equal(
        a["future_prediction"][:, NEW.index("P10")], b["future_prediction"][:, NEW.index("P10")]
    )
    assert not np.array_equal(a["P20_snapshots"], b["P20_snapshots"])


def test_partial_state_contains_only_completed_scoring_trials(frozen, monkeypatch):
    from benchmarks.neurobench.v3.gate3c_a3_eval import LatencyProbe

    cfg = json.loads(runner.CONFIG.read_text())
    schema = runner.schema_hash(cfg)
    c = SYNTHETIC(frozen)
    bank = EvidenceBank([dict(date=c.neural.date, sha256="synthetic")], schema)
    bank.begin(0)

    def fail(*args):
        raise RuntimeError("synthetic interruption before first paid query")

    monkeypatch.setattr(LatencyProbe, "advance", fail)
    with pytest.raises(RuntimeError) as captured:
        run_case(
            c,
            frozen,
            initialize(bank, 0, frozen),
            dict(date=c.neural.date, dataset_sha256="synthetic", session=0, schema=schema),
        )
    partial = captured.value.a3_partial
    assert partial["completed_scoring_trials"] == 1
    assert len(partial["trial_sse"]) == 1 and partial["completed_queries"] == 0


def test_registered_latency_sample_and_changing_folded_map(frozen):
    from benchmarks.neurobench.v3.gate3c_a3_eval import LatencyProbe
    from neuroshift.v3.budgeted import fold

    c = SYNTHETIC(frozen, nt=2000)
    coef = frozen["full_source"].copy()
    probe = LatencyProbe(c, frozen, coef)
    for i, (a, b) in enumerate(c.trials):
        if i == 50:
            coef = coef + 0.001
            probe.update(coef)
        w, bias = fold(coef, frozen)
        probe.advance(int(a), int(b), c.x[a:b] @ w + bias, c.labels.valid[a:b])
    assert len(probe.samples) == len(probe.positions) == 10000
    assert probe.positions[0] == c.trials[0, 0] + 1000
    assert probe.maximum_difference < 1e-8


def test_artifact_analysis_requires_committed_raw_files(tmp_path, monkeypatch):
    from benchmarks.neurobench.v3 import gate3c_a3_report

    run = tmp_path / "synthetic_primary"
    run.mkdir()
    (run / "status.json").write_text('{"status":"synthetic-only"}')
    monkeypatch.setattr(gate3c_a3_report.subprocess, "check_output", lambda *args, **kwargs: "")
    with pytest.raises(RuntimeError, match="commit every raw"):
        gate3c_a3_report.require_committed_run(run, tmp_path)
    monkeypatch.setattr(
        gate3c_a3_report.subprocess, "check_output", lambda *args, **kwargs: "synthetic_primary/status.json\n"
    )
    gate3c_a3_report.require_committed_run(run, tmp_path)


def test_recent_and_random_with_two_earlier_dates_have_matched_counts():
    bank = EvidenceBank([dict(date=f"2000-01-{i + 1:02}", sha256=str(i)) for i in range(3)], "synthetic", 4)
    bank.begin(0)
    bank.finish(0, [evidence(query=q) for q in range(1, 21)], 1000)
    bank.begin(1)
    bank.finish(1, [evidence(session=1, query=q) for q in range(1, 4)], 1000)
    bank.begin(2)
    assert len(bank.view(2, 10, "P")) == 13
    recent, random = bank.view(2, 10, "M"), bank.view(2, 10, "J")
    assert len(recent) == len(random) == 3
    assert all(r.meta["session"] == 1 for r in recent)
    assert all(r.meta["session"] < 2 and r.meta["query"] <= 10 for r in random)


@pytest.mark.parametrize("zero_valid", [False, True])
def test_short_and_zero_valid_case_without_missing_model_exclusion(frozen, zero_valid):
    cfg = json.loads(runner.CONFIG.read_text())
    schema = runner.schema_hash(cfg)
    c = SYNTHETIC(frozen, nt=12 if zero_valid else 3)
    if zero_valid:
        c.labels.valid[:] = False
    bank = EvidenceBank([dict(date=c.neural.date, sha256="synthetic")], schema)
    bank.begin(0)
    rows, arrays, _diag, temp = run_case(
        c,
        frozen,
        initialize(bank, 0, frozen),
        dict(date=c.neural.date, dataset_sha256="synthetic", session=0, schema=schema),
    )
    assert len(rows) == 28 and all(r["future_r2"] is None and not r["future_eligible"] for r in rows)
    if zero_valid:
        assert len(temp["records"]) == 2 and all(r.meta["count"] == 0 for r in temp["records"])
        np.testing.assert_array_equal(arrays["P10_snapshots"][0], arrays["P10_snapshots"][-1])


def test_unapproved_execution_contract_rejected_before_bound_inputs(tmp_path, monkeypatch):
    cfg = tmp_path / "proposal.json"
    cfg.write_text("{}")
    contract = tmp_path / "authorization.json"
    contract.write_text(json.dumps(dict(approved=False)))
    monkeypatch.setattr(runner, "CONFIG", cfg)
    monkeypatch.setattr(runner, "CONTRACT", contract)
    with pytest.raises(PermissionError, match="not the exact owner-approved"):
        runner.verify_contract()
