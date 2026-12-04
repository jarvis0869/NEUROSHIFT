from pathlib import Path

import numpy as np
import pytest

from neuroshift.data.falcon_h1 import H1_NEW_TO_OLD, bin_spike_times, parse_h1_filename
from neuroshift.data.types import NeuralStream, Session, SessionLabels, concat_sessions


def test_parse_filename():
    p = Path("sub-HumanPitt-held-out-calib_ses-19250126T113454.nwb")
    assert parse_h1_filename(p) == ("held_out_calib", "S6", 1)
    p = Path("sub-HumanPitt-held-in-minival_ses-19250101T112404.nwb")
    assert parse_h1_filename(p) == ("minival", "S0", 2)
    with pytest.raises(ValueError):
        parse_h1_filename(Path("sub-HumanPitt-held-in-calib_ses-20000101T000000.nwb"))


def test_session_map_covers_13_sessions():
    sessions = {v.split("_set_")[0] for v in H1_NEW_TO_OLD.values()}
    assert sessions == {f"S{i}" for i in range(13)}


def test_bin_spike_times_right_closed_bins():
    ends = np.array([0.02, 0.04, 0.06])
    counts = bin_spike_times([np.array([0.001, 0.02, 0.021, 0.059]), np.array([])], ends, 0.02)
    # np.histogram bins are [a, b) except the last, which is [a, b]
    assert counts[:, 0].tolist() == [1, 2, 1]
    assert counts[:, 1].tolist() == [0, 0, 0]


def test_bin_spike_times_rejects_gaps():
    with pytest.raises(ValueError):
        bin_spike_times([np.array([0.01])], np.array([0.02, 0.04, 0.10]), 0.02)


def test_concat_marks_file_boundary():
    def part(n):
        return Session(
            NeuralStream("x", np.ones((n, 2)), trial_change=np.zeros(n, bool)),
            SessionLabels("x", np.zeros((n, 1)), np.ones(n, bool)),
            "held_in_calib",
            ("f",),
        )

    s = concat_sessions([part(3), part(4)], "S0")
    assert s.stream.n_bins == 7
    assert s.stream.trial_change.tolist() == [False, False, False, True, False, False, False]


def test_heldout_split_requires_opt_in(monkeypatch, tmp_path):
    from neuroshift.data.falcon_h1 import HELDOUT_ENV, load_h1_cached, load_h1_sessions

    monkeypatch.delenv(HELDOUT_ENV, raising=False)
    with pytest.raises(PermissionError):
        load_h1_cached(tmp_path, "held_out_calib", tmp_path)
    with pytest.raises(PermissionError):
        load_h1_sessions(tmp_path, "held_out_calib")


def test_direct_file_loader_cannot_bypass_heldout_guard(monkeypatch, tmp_path):
    from neuroshift.data.falcon_h1 import HELDOUT_ENV, load_h1_file

    monkeypatch.delenv(HELDOUT_ENV, raising=False)
    # This file need not exist: refusal must happen before opening any NWB data.
    path = tmp_path / "sub-HumanPitt-held-out-calib_ses-19250126T113454.nwb"
    with pytest.raises(PermissionError, match=HELDOUT_ENV):
        load_h1_file(path)
