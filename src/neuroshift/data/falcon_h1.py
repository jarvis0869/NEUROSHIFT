"""FALCON H1 loading.

Binning follows ``falcon_challenge.dataloaders.load_nwb`` and ``bin_units``
(github.com/snel-repo/falcon-challenge, MIT licence) so that bins match the official
evaluator. We reimplement instead of importing because the package pulls in hydra and torch.
Differences from the official loader must be covered by ``tests/regression``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from neuroshift.data.types import NeuralStream, Session, SessionLabels, concat_sessions

BIN_S = 0.02

# From falcon_challenge/config.py (H1_NEW_TO_OLD): DANDI date hash -> session/set.
H1_NEW_TO_OLD = {
    "19250101T111740": "S0_set_1", "19250101T112404": "S0_set_2",
    "19250108T110520": "S1_set_1", "19250108T111022": "S1_set_2", "19250108T111455": "S1_set_3",
    "19250113T120811": "S2_set_1", "19250113T121303": "S2_set_2",
    "19250115T110633": "S3_set_1", "19250115T111328": "S3_set_2",
    "19250119T113543": "S4_set_1", "19250119T114045": "S4_set_2",
    "19250120T115044": "S5_set_1", "19250120T115537": "S5_set_2",
    "19250126T113454": "S6_set_1", "19250126T114029": "S6_set_2",
    "19250127T120333": "S7_set_1", "19250127T120826": "S7_set_2",
    "19250129T112555": "S8_set_1", "19250129T113059": "S8_set_2",
    "19250202T113958": "S9_set_1", "19250202T114452": "S9_set_2",
    "19250203T113515": "S10_set_1", "19250203T114018": "S10_set_2",
    "19250206T112219": "S11_set_1", "19250206T112712": "S11_set_2",
    "19250209T111826": "S12_set_1", "19250209T112327": "S12_set_2",
}  # fmt: skip

HELD_IN = [f"S{i}" for i in range(6)]
HELD_OUT = [f"S{i}" for i in range(6, 13)]


def parse_h1_filename(path: Path) -> tuple[str, str, int]:
    """Return (split, session, set index) for a DANDI H1 file name.

    Example: ``sub-HumanPitt-held-in-calib_ses-19250101T111740.nwb``.
    """
    stem = path.stem
    m = re.search(r"held-(in|out)-(calib|minival)", stem)
    if m is None:
        raise ValueError(f"cannot find split in {path.name}")
    split = "minival" if m.group(2) == "minival" else f"held_{m.group(1)}_calib"
    date_hash = stem.split("_ses-")[-1].split("_")[0]
    if date_hash not in H1_NEW_TO_OLD:
        raise ValueError(f"unknown H1 session hash {date_hash} in {path.name}")
    session, _, set_idx = H1_NEW_TO_OLD[date_hash].partition("_set_")
    return split, session, int(set_idx)


def bin_spike_times(unit_spike_times: list[np.ndarray], bin_end_times: np.ndarray, bin_s: float) -> np.ndarray:
    """Count spikes per unit in bins (t_end - bin_s, t_end].

    Matches ``bin_units`` for evenly spaced timestamps. Non-contiguous timestamps raise,
    rather than silently reproducing the official loader's gap handling: the regression test
    on real files decides whether gap handling is needed.
    """
    gaps = np.diff(bin_end_times)
    if np.any(gaps <= 0):
        raise ValueError("bin timestamps must increase")
    if not np.allclose(gaps, bin_s):
        raise ValueError(f"{int((~np.isclose(gaps, bin_s)).sum())} bin gaps differ from {bin_s} s")
    edges = np.concatenate([[bin_end_times[0] - bin_s], bin_end_times])
    out = np.zeros((len(bin_end_times), len(unit_spike_times)), dtype=np.float64)
    for i, st in enumerate(unit_spike_times):
        out[:, i], _ = np.histogram(np.asarray(st), bins=edges)
    return out


def load_h1_file(path: Path) -> Session:
    split, session, set_idx = parse_h1_filename(path)
    _guard_heldout(split)
    from pynwb import NWBHDF5IO  # local import: heavy dependency, after access guard

    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        units = nwb.units.to_dataframe()
        kin = np.asarray(nwb.acquisition["OpenLoopKinematicsVelocity"].data[:], dtype=np.float64)
        ok = nwb.acquisition["OpenLoopKinematics"]
        if "eval_mask" in nwb.acquisition:
            eval_mask = np.asarray(nwb.acquisition["eval_mask"].data[:]).astype(bool)
            step = float(ok.rate)  # official loader multiplies by .rate (seconds per sample here)
        else:
            eval_mask = ~np.asarray(nwb.acquisition["Blacklist"].data[:]).astype(bool)
            step = BIN_S
        timestamps = float(ok.offset) + np.arange(kin.shape[0]) * step
        trial_num = np.asarray(nwb.acquisition["TrialNum"].data[:])
    spikes = bin_spike_times(list(units.spike_times), timestamps, BIN_S)
    trial_change = np.concatenate([[False], np.diff(trial_num) > 0])
    sid = f"{session}_set_{set_idx}"
    return Session(
        stream=NeuralStream(sid, spikes, BIN_S, trial_change, provenance="real"),
        labels=SessionLabels(sid, kin, eval_mask),
        split=split,
        source_files=(path.name,),
    )


def load_h1_sessions(root: Path, split: str) -> list[Session]:
    """Load every file of a split and join the sets of each session in time order."""
    _guard_heldout(split)
    files = sorted(root.rglob("*.nwb"))
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for f in files:
        sp, sess, idx = parse_h1_filename(f)
        if sp == split:
            groups[sess].append((idx, f))
    order = sorted(groups, key=lambda s: int(s[1:]))
    out = []
    for sess in order:
        parts = [load_h1_file(f) for _, f in sorted(groups[sess])]
        out.append(concat_sessions(parts, sess))
    return out


HELDOUT_ENV = "NEUROSHIFT_ALLOW_HELDOUT"


def _guard_heldout(split: str) -> None:
    """S6-S12 are a reserved evaluation set: loading requires an explicit opt-in."""
    import os

    if split == "held_out_calib" and os.environ.get(HELDOUT_ENV) != "1":
        raise PermissionError(
            f"held-out split is reserved for the approved final evaluation; set {HELDOUT_ENV}=1 to load it"
        )


def load_h1_cached(root: Path, split: str, cache_dir: Path) -> list[Session]:
    """``load_h1_sessions`` with an npz cache keyed by split (data/cache is git-ignored).

    The cache stores exactly the arrays the loader returns, plus source file names, so a run
    can be traced to the files in data/manifest.json.
    """
    _guard_heldout(split)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"h1_{split}.npz"
    if not f.exists():
        sessions = load_h1_sessions(root, split)
        arrays: dict[str, np.ndarray] = {}
        for s in sessions:
            k = s.session_id
            arrays[f"{k}|spikes"] = s.stream.spikes.astype(np.uint8)
            arrays[f"{k}|tc"] = (
                s.stream.trial_change if s.stream.trial_change is not None else np.zeros(s.stream.n_bins, bool)
            )
            arrays[f"{k}|kin"] = s.labels.kinematics
            arrays[f"{k}|mask"] = s.labels.eval_mask
            arrays[f"{k}|files"] = np.array(s.source_files)
        np.savez_compressed(f, **arrays)  # type: ignore[arg-type]
    z = np.load(f)
    ids = sorted({k.split("|")[0] for k in z.files}, key=lambda s: int(s[1:]))
    return [
        Session(
            stream=NeuralStream(i, z[f"{i}|spikes"].astype(np.float64), BIN_S, z[f"{i}|tc"], provenance="real"),
            labels=SessionLabels(i, z[f"{i}|kin"], z[f"{i}|mask"]),
            split=split,
            source_files=tuple(str(x) for x in z[f"{i}|files"]),
        )
        for i in ids
    ]
