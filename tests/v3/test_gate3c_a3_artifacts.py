"""Locked A3 results, independently checked from stored summaries without recordings or fits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/v3/gate3c_a3"
RUN = BASE / "20261207T235854Z_primary"
ANALYSIS = BASE / "20261208T001218Z_analysis"


def read(path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def artifacts():
    rows = read(RUN / "rows.json")
    return read(ANALYSIS / "gate.json"), {(r["date"], r["arm"]): r for r in rows}


def test_completed_original_grid_and_all_reset_points(artifacts):
    gate, table = artifacts
    cfg = read(ROOT / "configs/v3/gate3c_amendment3.json")
    reads = read(RUN / "read_log.json")
    assert [r["date"] for r in reads] == cfg["data"]["assessment_dates"]
    assert len(reads) == 55 and all(r["loaded"] and r["role"] == "primary" for r in reads)
    assert len(table) == 53 * 28
    assert gate["dates"] == cfg["data"]["future_panel_dates"] and len(gate["dates"]) == 44
    assert gate["whole_dates"] == cfg["data"]["whole_panel_dates"] and len(gate["whole_dates"]) == 52
    assert {r["date"] for r in read(RUN / "unevaluable.json")} == {"2018-04-23", "2018-06-25"}
    assert set(cfg["adverse_dates"]).issubset(gate["dates"])
    repro = read(RUN / "reproduction.json")
    assert len(repro) == 53
    assert all(r["maximum_difference"] == 0 and r["reset_budgets"] == [0, 1, 2, 5, 10, 20] for r in repro)
    assert all(r["status"] == "passed" and r["verified_before_next_recording"] for r in repro)
    marker = read(BASE / "ATTEMPT.json")
    assert marker["attempt"] == 1 and marker["git"]["commit"] == "e7b8a3d23d24447390aa08547d9e25492f18de7e"
    assert len(list(BASE.glob("*_primary"))) == 1 and len(list(BASE.glob("*_analysis"))) == 1


@pytest.mark.parametrize("method", ["iid", "block5"])
def test_complete_curve_intervals_and_primary_contrasts_from_dates(artifacts, method):
    gate, table = artifacts

    def ci(values):
        v = np.array(values, dtype=float)
        rng = np.random.default_rng(0)
        n = len(v)
        if method == "iid":
            samples = rng.integers(n, size=(10000, n))
        else:
            starts = rng.integers(n, size=(10000, (n + 4) // 5))
            samples = np.concatenate([(starts + offset)[:, :, None] for offset in range(5)], axis=2)
            samples = (samples.reshape(10000, -1) % n)[:, :n]
        return np.percentile(v[samples].mean(axis=1), [2.5, 97.5])

    dates, whole = gate["dates"], gate["whole_dates"]
    for arm, level in gate["absolute"].items():
        future = [table[d, arm]["future_r2"] for d in dates]
        np.testing.assert_allclose(np.mean(future), level["mean_R2"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.median(future), level["median_R2"], rtol=0, atol=1e-14)
        assert np.mean(np.array(future) > 0) == level["fraction_positive"]
        for key, field, panel in [
            ("R2_CI", "future_r2", dates),
            ("angle_CI", "future_angle", dates),
            ("whole_R2_CI", "prequential_r2", whole),
        ]:
            np.testing.assert_allclose(ci([table[d, arm][field] for d in panel]), level[method][key], atol=1e-12)
    for metric, field, panel in [
        ("future_R2", "future_r2", dates),
        ("angle", "future_angle", dates),
        ("whole_R2", "prequential_r2", whole),
    ]:
        difference = [table[d, "P10"][field] - table[d, "F20_reference"][field] for d in panel]
        np.testing.assert_allclose(ci(difference), gate["noninferiority"][metric][method + "_CI"], atol=1e-12)
    delta = np.array([table[d, "P10"]["future_r2"] - table[d, "R10"]["future_r2"] for d in dates])
    np.testing.assert_allclose(ci(delta), gate["added_value"][method + "_CI"], atol=1e-12)
    np.testing.assert_allclose(ci(delta < -0.02), gate["harmful_transfer"][method + "_CI"], atol=1e-12)
    assert np.sum(delta < -0.02) == 24
    assert dates[np.argmin(delta)] == "2017-05-24"
    assert delta.min() == pytest.approx(-0.5224355605474368)


def test_self_funded_history_prefix_and_actual_paid_payload(artifacts):
    gate, table = artifacts
    cfg = read(ROOT / "configs/v3/gate3c_amendment3.json")
    ordinal = {d: i for i, d in enumerate(cfg["data"]["assessment_dates"])}
    ledger = read(ANALYSIS / "feedback_accounting.json")
    events = ledger["events"]
    paid = {(r["date"], r["query"]): r for r in events}
    assert len(paid) == len(events) == 1012
    p10_union = [r for r in events if r["query"] <= 10]
    assert len(p10_union) == 529
    assert sum(r["target_scalars"] for r in p10_union) == 1664
    for file in RUN.glob("*_diagnostics.json"):
        date = file.name.split("_")[0]
        diag = read(file)
        expected = {(r["date"], r["query"]) for r in p10_union if r["session"] < ordinal[date]}
        actual = {(r["date"], r["query"]) for r in diag["histories"]["P10"]}
        assert expected == actual
        for arm, records in diag["histories"].items():
            assert len({(r["date"], r["query"]) for r in records}) == len(records)
            assert all(ordinal[r["date"]] < ordinal[date] and r["query"] <= int(arm[1:]) for r in records)
            assert all(r["digest"] == paid[r["date"], r["query"]]["digest"] for r in records)
    assert ledger["source_supervision_once"] == {"target_scalars": 3294, "derived_vectors": 165736}
    for arm in ["P10", "R10", "M10", "J10"]:
        assert ledger["self_funded_trajectory_totals"][arm]["total_source_plus_trajectory_scalars"] == 4958
    assert ledger["self_funded_trajectory_totals"]["R20"]["total_source_plus_trajectory_scalars"] == 6376
    for date in gate["dates"]:
        assert table[date, "P10"]["queries"] == 10 and table[date, "R20"]["queries"] == 20


def test_negative_primary_and_foundation_cannot_be_replaced(artifacts):
    gate, _ = artifacts
    assert gate["status"] == "failed" and gate["primary"] == "P10"
    assert gate["criteria"] == dict(
        absolute=False,
        noninferiority=False,
        added_value=False,
        feedback_reduction=True,
        harmful_transfer=False,
        computational=True,
        exact_panels_and_coverage=True,
    )
    assert gate["default_decoding_foundation"] == "F20 at 03daeeb remains accepted"
    assert gate["diagnostic_rescue"] is False and gate["further_experiments_authorized"] is False
    assert gate["owner_review_required"] is True
    audit = read(ANALYSIS / "independent_audit.json")
    assert audit["status"] == "passed" and audit["total_checks"] == 29298
    assert audit["maximum_coefficient_difference"] < 1e-8 and audit["maximum_metric_difference"] < 1e-8
    assert read(RUN / "bank_summary.json")["source_prior_copies_per_solve"] == 1


def test_frozen_bindings_unchanged_after_negative_result():
    contract = read(ROOT / "configs/v3/gate3c_a3_execution.json")
    assert len(contract["bound_sha256"]) == 240
    for relative, expected in contract["bound_sha256"].items():
        h = hashlib.sha256()
        with (ROOT / relative).open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                h.update(block)
        assert h.hexdigest() == expected, relative


def test_completed_storage_correctly_blocks_an_additional_run(monkeypatch):
    from benchmarks.neurobench.v3 import gate3c_a3

    # The fresh-state unit test must pass, but a second full allocation on top of
    # the completed artifacts must still fail. Nothing is deleted or excluded.
    monkeypatch.setattr(gate3c_a3, "BASE", BASE)
    with pytest.raises(OSError, match="preflight exceeds frozen allocation"):
        gate3c_a3.storage_preflight()
