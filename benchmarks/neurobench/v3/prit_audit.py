"""PRI-T file-level audit (Gate 3A).

Reads the T5 historical/new session .mat files described in the PRI-T README
(scipy.io.loadmat(path)["dataset"][0][0], fields by position) and the
one-month online pickle files, and writes a JSON report.

Split discipline (configs/v3/splits.json):
- Structural facts (shapes, bin width, block and trial counts, which fields
  exist) are recorded for every session.
- Outcome statistics (trial success rate, failure count) are computed only for
  DEV sessions. For VAL, EVAL and ONLINE_HOLDOUT only the presence and shape of
  outcome fields is recorded, never their values.

Usage:
    python -I benchmarks/neurobench/v3/prit_audit.py --root <extracted archive> --out <report.json>
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import re
from typing import Any

import numpy as np

SPLITS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "configs", "v3", "splits.json")

# README field positions for the historical and new .mat files.
FIELDS = {
    "block_labels": 0,
    "target_size": 1,
    "cursor_size": 2,
    "block_num": 3,
    "sys_clock": 4,
    "nsp_clock": 5,
    "cursor_pos": 6,
    "target_pos": 7,
    "on_target": 8,
    "spike_pow": 9,
    "decoded_vel": 10,
    "decoded_click": 11,
    "neural": 12,
    "rms_threshold": 13,
    "decoding_click": 14,
    "trial_epochs": 15,
    "instructed_delays": 16,
    "active_trial_times": 17,
    "block_names": 18,
    "trial_success": 19,
}
OUTCOME_FIELDS = {"trial_success", "on_target"}
DATE_RE = re.compile(r"t5\.(\d{4})\.(\d{2})\.(\d{2})")


def load_splits(path: str = SPLITS_PATH) -> dict[str, tuple[dt.date, dt.date]]:
    with open(path) as fh:
        spec = json.load(fh)["splits"]
    return {k: (dt.date.fromisoformat(v["range"][0]), dt.date.fromisoformat(v["range"][1])) for k, v in spec.items()}


def split_of(date: dt.date, splits: dict[str, tuple[dt.date, dt.date]]) -> str:
    for name, (lo, hi) in splits.items():
        if lo <= date <= hi:
            return name
    return "UNASSIGNED"


def date_of(path: str) -> dt.date | None:
    m = DATE_RE.search(os.path.basename(path)) or DATE_RE.search(path)
    return dt.date(*map(int, m.groups())) if m else None


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _shape(x: Any) -> list[int] | None:
    try:
        return list(np.asarray(x).shape)
    except Exception:  # pragma: no cover - defensive for odd MATLAB objects
        return None


def bin_width_s(clock: Any) -> dict[str, float | None]:
    """Median and spread of successive clock differences (units as stored)."""
    c = np.asarray(clock, dtype=float).ravel()
    c = c[np.isfinite(c)]
    if c.size < 3:
        return {"median_diff": None, "p05_diff": None, "p95_diff": None}
    d = np.diff(c)
    return {
        "median_diff": float(np.median(d)),
        "p05_diff": float(np.percentile(d, 5)),
        "p95_diff": float(np.percentile(d, 95)),
    }


def audit_mat(path: str, split: str) -> dict[str, Any]:
    from scipy.io import loadmat

    dat = loadmat(path)["dataset"][0][0]
    n_fields = len(dat)
    rec: dict[str, Any] = {"n_struct_fields": n_fields, "fields": {}}
    names = getattr(getattr(dat, "dtype", None), "names", None)
    rec["struct_field_names"] = list(names) if names else None
    rec["tx_threshold_value"] = (
        float(np.asarray(dat[FIELDS["rms_threshold"]], dtype=float).ravel()[0])
        if FIELDS["rms_threshold"] < n_fields
        else None
    )
    for name, idx in FIELDS.items():
        if idx >= n_fields:
            rec["fields"][name] = {"present": False}
            continue
        rec["fields"][name] = {"present": True, "shape": _shape(dat[idx])}

    neural = np.asarray(dat[FIELDS["neural"]])
    rec["n_bins"] = int(neural.shape[0]) if neural.ndim == 2 else None
    rec["n_channels"] = int(neural.shape[1]) if neural.ndim == 2 else None
    rec["neural_dtype"] = str(neural.dtype)
    rec["neural_is_integer_valued"] = (
        bool(np.all(np.mod(neural[: min(len(neural), 5000)], 1) == 0)) if neural.size else None
    )
    rec["sys_clock_step"] = bin_width_s(dat[FIELDS["sys_clock"]])
    rec["nsp_clock_step"] = bin_width_s(
        np.asarray(dat[FIELDS["nsp_clock"]])[:, 0]
        if np.asarray(dat[FIELDS["nsp_clock"]]).ndim == 2
        else dat[FIELDS["nsp_clock"]]
    )
    thr = np.asarray(dat[FIELDS["rms_threshold"]], dtype=float)
    rec["rms_threshold_shape"] = list(thr.shape)
    rec["rms_threshold_varies_within_session"] = bool(
        thr.ndim == 2 and min(thr.shape) > 1 and np.any(np.ptp(thr, axis=0) > 0)
    )
    rec["n_blocks"] = int(np.unique(np.asarray(dat[FIELDS["block_num"]]).ravel()).size)
    rec["block_names"] = sorted(
        {str(np.asarray(x).ravel()[0]) for x in np.asarray(dat[FIELDS["block_names"]]).ravel() if np.asarray(x).size}
    )
    epochs = np.asarray(dat[FIELDS["trial_epochs"]])
    rec["n_trials"] = int(epochs.shape[0]) if epochs.ndim == 2 else None
    rec["decoded_vel_present"] = rec["fields"]["decoded_vel"]["present"]

    if split == "DEV":
        succ = np.asarray(dat[FIELDS["trial_success"]], dtype=float).ravel()
        rec["dev_outcomes"] = {
            "n_success": int(np.nansum(succ == 1)),
            "n_failure": int(np.nansum(succ == 0)),
            "success_rate": float(np.nanmean(succ)) if succ.size else None,
        }
    return rec


def audit_online_pickle(path: str) -> dict[str, Any]:
    import pandas as pd

    obj = pd.read_pickle(path)
    df = obj["task_df"] if isinstance(obj, dict) else obj.task_df
    rec: dict[str, Any] = {"columns": sorted(map(str, df.columns)), "n_rows": int(len(df))}
    if "neural" in df:
        first = np.asarray(df["neural"].iloc[0])
        rec["n_channels"] = int(first.size)
    if "xPC_clock" in df:
        rec["xpc_clock_step"] = bin_width_s(df["xPC_clock"].to_numpy())
    # ONLINE_HOLDOUT: no outcome values are read (game 'state' is not summarised).
    return rec


def run(root: str, out: str) -> dict[str, Any]:
    splits = load_splits()
    report: dict[str, Any] = {"root": os.path.abspath(root), "sessions": [], "online_blocks": [], "unparsed": []}
    mats = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True))
    for path in mats:
        d = date_of(path)
        if d is None:
            report["unparsed"].append(os.path.relpath(path, root))
            continue
        split = split_of(d, splits)
        entry = {
            "file": os.path.relpath(path, root),
            "date": d.isoformat(),
            "split": split,
            "bytes": os.path.getsize(path),
        }
        try:
            entry.update(audit_mat(path, split))
        except Exception as exc:  # recorded, not hidden
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["sessions"].append(entry)

    for path in sorted(glob.glob(os.path.join(root, "**", "one_month_recal", "**", "*.pkl"), recursive=True)):
        d = date_of(path)
        entry = {
            "file": os.path.relpath(path, root),
            "date": d.isoformat() if d else None,
            "split": split_of(d, splits) if d else "UNASSIGNED",
        }
        try:
            entry.update(audit_online_pickle(path))
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["online_blocks"].append(entry)

    counts: dict[str, int] = {}
    for s in report["sessions"]:
        counts[s["split"]] = counts.get(s["split"], 0) + 1
    report["session_counts_by_split"] = counts
    with open(SPLITS_PATH) as fh:
        spec = json.load(fh)["splits"]
    report["expected_counts_from_code"] = {k: v["expected_sessions_from_code"] for k, v in spec.items()}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = run(args.root, args.out)
    print(
        json.dumps(
            {
                "session_counts_by_split": rep["session_counts_by_split"],
                "expected": rep["expected_counts_from_code"],
                "online_blocks": len(rep["online_blocks"]),
                "unparsed": len(rep["unparsed"]),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
