"""Regression checks on permitted held-in FALCON H1 files. Skipped when data/raw is absent.

``official_bin_units`` is copied from falcon_challenge/dataloaders.py::bin_units
(github.com/snel-repo/falcon-challenge, MIT licence), evenly-spaced branch only, so that our
loader can be compared with the official binning without installing the challenge package.
"""

from pathlib import Path

import numpy as np
import pytest

from neuroshift.data.falcon_h1 import load_h1_file, parse_h1_filename

ROOT = Path(__file__).resolve().parents[2] / "data/raw/000954"
FILES = sorted(p for p in ROOT.rglob("*.nwb") if "held-in-calib" in p.name) if ROOT.exists() else []
pytestmark = [pytest.mark.realdata, pytest.mark.skipif(not FILES, reason="FALCON H1 not downloaded")]


def official_bin_units(units, bin_size_s, bin_timestamps):
    bin_end_timestamps = bin_timestamps
    gaps = np.diff(bin_end_timestamps)
    assert np.allclose(gaps, bin_size_s)
    bin_mask = np.ones(len(bin_end_timestamps), dtype=bool)
    spike_arr = np.zeros((bin_mask.sum(), len(units)), dtype=np.uint8)
    bin_edges = np.concatenate([np.array([bin_end_timestamps[0] - bin_size_s]), bin_end_timestamps])
    for idx, (_, unit) in enumerate(units.iterrows()):
        spike_cnt, _ = np.histogram(unit.spike_times, bins=bin_edges)
        spike_arr[:, idx] = spike_cnt[bin_mask]
    return spike_arr


@pytest.mark.parametrize("path", [FILES[0], FILES[-1]] if FILES else [], ids=lambda p: p.name[-30:])
def test_binning_matches_official(path):
    from pynwb import NWBHDF5IO

    s = load_h1_file(path)
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        units = nwb.units.to_dataframe()
        ok = nwb.acquisition["OpenLoopKinematics"]
        kin = nwb.acquisition["OpenLoopKinematicsVelocity"].data[:]
        ts = ok.offset + np.arange(kin.shape[0]) * ok.rate
        ref = official_bin_units(units, 0.02, ts)
        np.testing.assert_array_equal(s.labels.kinematics, kin)
    # uint8 in the official loader: check no count exceeds 255, then compare exactly
    assert s.stream.spikes.max() < 256
    np.testing.assert_array_equal(s.stream.spikes, ref.astype(float))


def test_every_file_parses_and_has_176_channels_and_7_dims():
    for f in FILES:
        parse_h1_filename(f)
    s = load_h1_file(FILES[0])
    assert s.stream.n_channels == 176
    assert s.labels.kinematics.shape[1] == 7
