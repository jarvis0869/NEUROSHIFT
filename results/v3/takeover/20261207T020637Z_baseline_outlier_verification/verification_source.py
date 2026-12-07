"""Reconstruct three exact registered OLS baselines; no alternatives or tuning."""

import json
import pickle
import resource
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

from benchmarks.neurobench.v3.gate3c_models import filtered
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json
from neuroshift.v3.data import causal_features, load_dev

root = Path("/private/tmp/neuroshift-v3-takeover")
out = new_run_dir(root / "results/v3/takeover", "baseline_outlier_verification")
manifest = json.loads((root / "configs/v3/dev_data_manifest.json").read_text())
frozen = pickle.loads((root / "results/v3/gate3c/20261207T013055Z_source/frozen.pkl").read_bytes())
rows = json.loads((root / "results/v3/gate3c/20261207T015102Z_dev/rows.json").read_text())
records = []
for date in ["2018-11-21", "2018-11-28", "2018-12-12"]:
    n, labels = load_dev(Path("/Users/pingashvohra/code/NeuroShift/data/raw/prit/restored_dev"), manifest, date)
    sm = filtered(n.counts, n.blocks, 2)
    end = int(np.flatnonzero(n.blocks != n.blocks[0])[0])
    cal = sm[:end] - sm[:end].mean(0)
    valid = labels.valid[:end]
    w, residual, rank, singular = np.linalg.lstsq(cal[valid], labels.direction[:end][valid], rcond=None)
    features = causal_features(n.counts, n.blocks, frozen["ref"]["mean"])
    trials = n.trials[n.trials[:, 0] >= end]
    indices = np.concatenate([np.arange(a, b)[labels.valid[a:b]] for a, b in trials])
    score = r2_score(labels.direction[indices], features[indices] @ w)
    expected = next(r["baseline"]["first_block_supervised_privileged"] for r in rows if r["date"] == date)
    nonzero = singular[singular > singular[0] * max(cal[valid].shape) * np.finfo(float).eps]
    records.append(
        {
            "date": date,
            "calibration_bins": end,
            "valid_calibration_bins": int(valid.sum()),
            "effective_rank": int(rank),
            "condition_number_retained_spectrum": float(nonzero[0] / nonzero[-1]),
            "largest_singular": float(singular[0]),
            "smallest_retained_singular": float(nonzero[-1]),
            "readout_frobenius_norm": float(np.linalg.norm(w)),
            "independent_raw_r2": float(score),
            "stored_r2": expected,
            "absolute_error": abs(score - expected),
            "scored_bins": len(indices),
        }
    )
write_json(
    out / "verification.json",
    {
        "verification_only": True,
        "same_registered_baseline_fit": True,
        "alternative_fits": 0,
        "records": records,
        "all_r2_match": all(r["absolute_error"] < 1e-8 for r in records),
        "cpu_seconds": resource.getrusage(resource.RUSAGE_SELF).ru_utime
        + resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        "git": git_state(root),
        "environment": environment(),
    },
)
print(out)
print(json.dumps(records, indent=2))
assert all(r["absolute_error"] < 1e-8 for r in records)
