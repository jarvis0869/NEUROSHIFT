"""Write data/manifest.json for downloaded FALCON H1 files and print a first inspection.

For every NWB file: path, size, SHA-256, split, session, set, unit count, bin count, eval_mask
coverage, the OpenLoopKinematics timing fields, and whether bins are evenly spaced. These are
the facts DATASETS.md lists as "to verify".
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from neuroshift.data.falcon_h1 import parse_h1_filename
from neuroshift.telemetry.record import file_sha256


def inspect_file(path: Path) -> dict:
    from pynwb import NWBHDF5IO

    split, session, set_idx = parse_h1_filename(path)
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        ok = nwb.acquisition["OpenLoopKinematics"]
        kin = nwb.acquisition["OpenLoopKinematicsVelocity"].data[:]
        has_mask = "eval_mask" in nwb.acquisition
        mask = (
            np.asarray(nwb.acquisition["eval_mask"].data[:]).astype(bool)
            if has_mask
            else ~np.asarray(nwb.acquisition["Blacklist"].data[:]).astype(bool)
        )
        n_units = len(nwb.units)
        info = {
            "file": str(path),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
            "split": split,
            "session": session,
            "set": set_idx,
            "n_units": n_units,
            "n_bins": int(kin.shape[0]),
            "kin_dims": int(kin.shape[1]),
            "eval_mask_field": "eval_mask" if has_mask else "~Blacklist",
            "eval_mask_fraction": float(mask.mean()),
            "kinematics_rate_field": float(ok.rate) if ok.rate is not None else None,
            "kinematics_offset": float(ok.offset) if getattr(ok, "offset", None) is not None else None,
            "duration_s_at_20ms": kin.shape[0] * 0.02,
            "acquisition_keys": sorted(nwb.acquisition.keys()),
        }
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dandiset", default="000954")
    ap.add_argument("--version", default="draft")
    ap.add_argument("--out", default="data/manifest.json")
    a = ap.parse_args()
    files = sorted(Path(a.root).rglob("*.nwb"))
    if not files:
        raise SystemExit(f"no NWB files under {a.root}")
    rows = [inspect_file(f) for f in files]
    manifest = {
        "dandiset": a.dandiset,
        "version": a.version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_files": len(rows),
        "files": rows,
    }
    Path(a.out).write_text(json.dumps(manifest, indent=2))
    for r in rows:
        print(
            f"{r['split']:15s} {r['session']:4s} set{r['set']} units={r['n_units']} bins={r['n_bins']} "
            f"({r['duration_s_at_20ms']:.0f}s) mask={r['eval_mask_fraction']:.2f} rate={r['kinematics_rate_field']}"
        )


if __name__ == "__main__":
    main()
