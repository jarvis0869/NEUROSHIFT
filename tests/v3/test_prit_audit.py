"""Synthetic tests for the PRI-T audit (no real data)."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "benchmarks", "neurobench", "v3"))
import prit_audit  # noqa: E402

scipy_io = pytest.importorskip("scipy.io")


def _fake_session(path: str, n_bins: int = 600, success: tuple[int, ...] = (1, 0, 1)) -> None:
    rng = np.random.default_rng(0)
    n_tr = len(success)
    edges = np.linspace(0, n_bins, n_tr + 1).astype(int)
    fields = [
        np.array([[1, 2]]),  # 0 block labels
        np.full((n_bins, 2), 30.0),  # 1 target size
        np.full((n_bins, 2), 10.0),  # 2 cursor size
        np.repeat([1, 2], n_bins // 2)[:, None],  # 3 block num
        (np.arange(n_bins) * 0.02)[:, None],  # 4 sys clock (s)
        np.column_stack([np.arange(n_bins) * 600, np.arange(n_bins) * 600]),  # 5 nsp clocks (30 kHz samples)
        rng.normal(size=(n_bins, 2)),  # 6 cursor pos
        rng.normal(size=(n_bins, 2)),  # 7 target pos
        rng.integers(0, 2, size=(n_bins, 1)),  # 8 on target
        np.zeros((1, 1)),  # 9 unused
        rng.normal(size=(n_bins, 2)),  # 10 decoded vel
        np.zeros((1, 1)),  # 11 click (unused here)
        rng.poisson(1.0, size=(n_bins, 192)).astype(float),  # 12 neural
        np.full((1, 192), -4.5),  # 13 rms threshold
        np.zeros((1, 1)),  # 14
        np.column_stack([edges[:-1] + 1, edges[1:]]).astype(float),  # 15 trial epochs
        np.zeros((1, 1)),  # 16
        np.column_stack([edges[:-1] + 1, edges[1:]]).astype(float),  # 17 active trial times
        np.array([["CursorTask"], ["CursorTask"]], dtype=object),  # 18 block names
        np.array(success, dtype=float)[:, None],  # 19 success
    ]
    dtype = [(f"f{i}", object) for i in range(len(fields))]
    rec = np.empty((1, 1), dtype=dtype)
    for i, f in enumerate(fields):
        rec[0, 0][f"f{i}"] = f
    scipy_io.savemat(path, {"dataset": rec})


def test_audit_reads_structure_and_hides_heldout_outcomes(tmp_path):
    root = tmp_path / "T5" / "raw_data"
    (root / "historical").mkdir(parents=True)
    (root / "new").mkdir(parents=True)
    _fake_session(str(root / "historical" / "t5.2017.03.30.mat"))  # DEV
    _fake_session(str(root / "historical" / "t5.2019.05.01.mat"))  # VAL
    _fake_session(str(root / "new" / "t5.2021.05.03.mat"))  # EVAL
    out = tmp_path / "report.json"
    rep = prit_audit.run(str(tmp_path), str(out))

    assert rep["session_counts_by_split"] == {"DEV": 1, "VAL": 1, "EVAL": 1}
    by_split = {s["split"]: s for s in rep["sessions"]}
    dev = by_split["DEV"]
    assert dev["n_channels"] == 192 and dev["n_bins"] == 600
    assert abs(dev["sys_clock_step"]["median_diff"] - 0.02) < 1e-9
    assert dev["n_trials"] == 3 and dev["n_blocks"] == 2
    assert dev["dev_outcomes"]["n_failure"] == 1
    for name in ("VAL", "EVAL"):
        assert "dev_outcomes" not in by_split[name]
        assert by_split[name]["fields"]["trial_success"]["present"]
    text = out.read_text()
    assert json.loads(text)["expected_counts_from_code"]["DEV"] == 66


def test_split_assignment_boundaries():
    s = prit_audit.load_splits()
    import datetime as dt

    assert prit_audit.split_of(dt.date(2018, 12, 31), s) == "DEV"
    assert prit_audit.split_of(dt.date(2019, 1, 1), s) == "VAL"
    assert prit_audit.split_of(dt.date(2020, 6, 1), s) == "UNASSIGNED"
    assert prit_audit.split_of(dt.date(2022, 7, 6), s) == "ONLINE_HOLDOUT"
