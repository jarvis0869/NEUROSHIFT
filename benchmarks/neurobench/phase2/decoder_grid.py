"""Phase 2A decoder check: does neural history that covers the neural-behaviour lead help?

Static decoders only, rolling-origin development folds (docs/PHASE2_PLAN.md). Selection rule,
written before running: highest mean R^2 over folds f2-f5; ties (within 0.002) go to fewer
parameters.

    python -m benchmarks.neurobench.phase2.decoder_grid
"""

from __future__ import annotations

from typing import Any

import numpy as np

from benchmarks.neurobench.metrics import r2_falcon
from benchmarks.neurobench.phase2.root_cause import FOLDS, REPO, STREAM_BINS, load
from benchmarks.neurobench.runner import crop
from neuroshift.decoders.linear import fit_linear
from neuroshift.preprocessing.causal import FeatureConfig, smooth
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

GRID = [(1, 1), (4, 5), (4, 8), (6, 5)]
ALPHAS = [1e4, 3e4, 1e5, 3e5, 1e6]


def main() -> None:
    held, _ = load()
    out_dir = new_run_dir(REPO / "results/phase2/decoder_grid", "decoder_grid")
    write_json(out_dir / "environment.json", {"env": environment(), "git": git_state(REPO)})
    rows: list[dict[str, Any]] = []
    for n_lags, stride in GRID:
        cfg = FeatureConfig(n_lags=n_lags, lag_stride=stride)
        for a in ALPHAS:
            per = {}
            for fname, k in FOLDS.items():
                d = fit_linear(held[:k], cfg, a)
                t = crop(held[k], STREAM_BINS)
                per[fname] = r2_falcon(d.predict_smoothed(smooth(t.stream.spikes, cfg)), t.labels)
            rows.append(
                {
                    "n_lags": n_lags,
                    "lag_stride": stride,
                    "alpha": a,
                    "per_fold": per,
                    "mean": float(np.mean(list(per.values()))),
                    "n_features": 176 * n_lags,
                }
            )
            print(n_lags, stride, a, {k: round(v, 3) for k, v in per.items()}, round(rows[-1]["mean"], 3))
    best = max(rows, key=lambda r: r["mean"])
    near = [r for r in rows if r["mean"] >= best["mean"] - 0.002]
    chosen = min(near, key=lambda r: (r["n_features"], -r["mean"]))
    write_json(out_dir / "decoder_grid.json", {"rule": __doc__, "rows": rows, "chosen": chosen})
    print("chosen", chosen)
    print(out_dir)


if __name__ == "__main__":
    main()
