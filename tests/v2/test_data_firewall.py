"""Portable allowlist resolution must neither open nor hash forbidden inputs."""

import hashlib

import numpy as np
import pytest

from benchmarks.neurobench.v2 import gate1
from neuroshift.data.types import NeuralStream, Session, SessionLabels


def test_nested_local_layout_reads_only_committed_allowlist(tmp_path, monkeypatch):
    root = tmp_path / "data/raw/000954/nested"
    root.mkdir(parents=True)
    name = "sub-HumanPitt-held-in-calib_ses-19250101T111740.nwb"
    path = root / name
    path.write_bytes(b"synthetic allowed fixture")
    (root / "sub-HumanPitt-held-out-calib_ses-19250126T113454.nwb").write_bytes(b"must never read")
    session = Session(
        NeuralStream("S0_set_1", np.ones((10, 2))),
        SessionLabels("S0_set_1", np.zeros((10, 2)), np.ones(10, bool)),
        "held_in_calib",
        (name,),
    )
    monkeypatch.setattr(gate1, "REPO", tmp_path)
    monkeypatch.setattr(gate1, "load_h1_file", lambda p: session)
    original = gate1.sha

    def guarded(p):
        assert "held-out" not in str(p)
        return original(p)

    monkeypatch.setattr(gate1, "sha", guarded)
    meta = {
        "session_bins": {"S0": 10},
        "files": [{"session": "S0", "part": 1, "file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}],
    }
    log = []
    result = gate1.load_allowed(["S0"], meta, log)
    assert result[0].stream.n_bins == 10 and len(log) == 1 and log[0]["session"] == "S0"


def test_forbidden_session_is_refused_before_any_file_access(tmp_path, monkeypatch):
    monkeypatch.setattr(gate1, "REPO", tmp_path)
    with pytest.raises(PermissionError):
        gate1.load_allowed(["S6"], {"session_bins": {"S6": 10}, "files": []}, [])
