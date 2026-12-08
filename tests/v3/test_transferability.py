"""Artifact-reader and algebra checks. No scientific model fitting or recording reads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.neurobench.v3.transferability import (
    LIVE,
    Reader,
    analyse,
    association,
    digest,
    distribution_difference,
    moments,
    paid_prequential,
    prediction_disagreement,
    sensitivity,
)


def test_trial_moments_are_not_label_free_and_match_direct_algebra():
    x = np.array([[2.0, -1, 1], [4.0, 3, 1]])
    gram = x.T @ x / len(x)
    mean, covariance = moments(gram)
    np.testing.assert_allclose(mean, x[:, :-1].mean(0))
    centered = x[:, :-1] - mean
    np.testing.assert_allclose(covariance, centered.T @ centered / len(x))
    assert distribution_difference(gram, gram) == (0, 0)
    assert distribution_difference(np.zeros_like(gram), gram) == (None, None)
    delta = np.ones((3, 2))
    assert prediction_disagreement(delta, gram) == pytest.approx(np.mean((x @ delta) ** 2))


def test_generalized_sensitivity_has_exact_scalar_reference():
    result = sensitivity(30 * np.eye(3), 10 * np.eye(3))
    assert result["generalized_history_eigen_median"] == pytest.approx(1.5)
    assert result["mean_reset_relative_cross_response"] == pytest.approx(0.4)
    assert result["minimum_reset_relative_cross_response"] == pytest.approx(0.4)
    empty = sensitivity(np.zeros((3, 3)), np.eye(3))
    assert empty["mean_reset_relative_cross_response"] == 1
    with pytest.raises(FloatingPointError):
        sensitivity(-np.eye(3), np.eye(3))


def test_paid_prequential_uses_only_actual_first_ten_before_reveal_summaries():
    sse = np.ones((120, len(LIVE), 2))
    sse[:, LIVE.index("R10")] *= 2
    counts = np.ones(120, dtype=int) * 2
    events = [dict(index=5 * q - 1) for q in range(1, 21)]
    before = paid_prequential(sse, counts, events)
    assert before[1] == 0.5 and len(before[0]) == 10
    sse[50:] *= -1000
    assert paid_prequential(sse, counts, events) == before
    counts[4] = 0
    values, mean = paid_prequential(sse, counts, events)
    assert values[0]["pre_reveal_MSE_gain"] is None and mean == 0.5


def test_reader_rejects_unregistered_path_and_future_arrays_before_open(monkeypatch, tmp_path):
    reader = Reader(tmp_path, {"results/frozen.npz": "0" * 64}, {"results/frozen.npz": ["full_query_xx"]})

    def forbidden(*args, **kwargs):
        pytest.fail("unregistered path/array reached filesystem open")

    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(PermissionError):
        reader.path("data/raw/protected.mat")
    with pytest.raises(PermissionError):
        reader.arrays("results/frozen.npz", ["future_y"])
    with pytest.raises(PermissionError):
        Reader(tmp_path, {"results/../data/raw/protected.mat": "0" * 64}, {})


def test_reader_rejects_changed_artifact(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    (folder / "frozen.json").write_text("{}")
    reader = Reader(tmp_path, {"results/frozen.json": "0" * 64}, {})
    with pytest.raises(ValueError, match="hash changed"):
        reader.json("results/frozen.json")


def test_associations_are_descriptive_and_missing_values_are_explicit():
    rows = [dict(x=1, y=3), dict(x=2, y=2), dict(x=3, y=1), dict(x=None, y=0)]
    result = association(rows, "x", "y")
    assert result["n"] == 3 and result["spearman"] == -1
    assert "no predictor fit" in result["scope"]
    assert association([dict(x=0, y=0)] * 3, "x", "y")["spearman"] is None


def test_complete_artifact_reader_on_fixed_zero_coefficients(tmp_path):
    # Fixed arithmetic fixture only: no fitting or prediction generation.
    root = tmp_path / "inputs"
    root.mkdir()
    inputs = {}
    keys = {}

    def save(name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith("npz"):
            np.savez(path, **value)
            keys[name] = list(value)
        else:
            path.write_text(json.dumps(value))
        inputs[name] = digest(path)

    save("results/source.npz", dict(full_source=np.zeros((3, 2)), noise=np.array(1.0)))
    rows = [
        dict(date="2000-01-01", arm=a, target_scalars=20, future_count=1, future_r2=0) for a in ["R10", "P10", "R20"]
    ]
    save("results/run/rows.json", rows)
    save("results/analysis/gate.json", dict(status="failed", primary="P10", dates=["2000-01-01"]))
    save(
        "results/run/2000-01-01_diagnostics.json",
        dict(
            histories=dict(P10=[]),
            history_trace=dict(P10=0),
            current_trace=dict(P10=30),
            feedback=[dict(index=5 * q - 1) for q in range(1, 11)],
        ),
    )
    save(
        "results/run/2000-01-01_evidence.json", [dict(date="2000-01-01", query=q, digest=str(q)) for q in range(1, 11)]
    )
    save(
        "results/run/2000-01-01.npz",
        dict(
            reset_snapshots=np.zeros((11, 3, 2)),
            P10_snapshots=np.zeros((11, 3, 2)),
            trial_sse=np.ones((101, len(LIVE), 2)),
            target_trial_counts=np.ones(101, dtype=int),
        ),
    )
    save(
        "results/old/2000-01-01.npz",
        dict(
            full_query_xx=np.tile(np.eye(3)[np.triu_indices(3)], (10, 1)),
            full_query_xy=np.zeros((10, 3, 2)),
            full_query_count=np.ones(10, dtype=int),
        ),
    )
    cfg = dict(
        A3_primary="results/run",
        A3_analysis="results/analysis",
        A2_primary="results/old",
        source_model="results/source.npz",
        dates=["2000-01-01"],
        accepted_checkpoint="synthetic-unit-only",
        descriptive_association_fields=["ordinal"],
        measurement_limits=["unit-test, not empirical evidence"],
    )
    out = tmp_path / "output"
    out.mkdir()
    result = analyse(cfg, Reader(root, inputs, keys), out)
    assert result["new_model_fits"] == result["new_predictions"] == result["recording_reads"] == 0
    assert result["dates"] == 1 and result["P10_acquisition_prefix_records"] == 10
    assert result["maximum_relative_equation_residual"] == 0
    assert not result["new_primary_or_replacement"] and (out / "dates.csv").exists()
