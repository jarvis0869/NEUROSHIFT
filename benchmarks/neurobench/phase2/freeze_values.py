"""Compute the numeric values the proposed frozen configuration needs, from development folds only.

Rules (fixed before computing):
* G (Phase 1 gate) triggers: median over all development windows of the static decoder's
  shift and disagreement scores (Phase 1 rule, pooled over folds f2-f5 instead of per stream,
  so held-out thresholds do not depend on held-out data).
* H1 error-event threshold: 80th percentile of pooled development static window error.
* H1b excess-error threshold: 80th percentile of pooled development excess error over the pooled
  oracle.

    python -m benchmarks.neurobench.phase2.freeze_values
"""

from __future__ import annotations

import numpy as np

from benchmarks.neurobench.baselines import oracle_pooled_predictions
from benchmarks.neurobench.phase2.compare import ALPHA, CFG, WINDOW, werr
from benchmarks.neurobench.phase2.root_cause import FOLDS, REPO, STREAM_BINS, load
from benchmarks.neurobench.runner import crop
from neuroshift.decoders.linear import fit_ensemble, fit_linear, train_mask
from neuroshift.replay.engine import StrategySpec, replay
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json


def main() -> None:
    held, _ = load()
    sh, dis, err, exc = [], [], [], []
    for _, k in FOLDS.items():
        train, test = held[:k], crop(held[k], STREAM_BINS)
        dec, members = fit_linear(train, CFG, ALPHA), fit_ensemble(train, CFG, ALPHA)
        ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
        log = replay(test.stream, dec, members, ov, StrategySpec("s", adapt=False), WINDOW)
        e = werr(log.predictions, test, ov, log.window_bounds)
        ep = werr(oracle_pooled_predictions(test, train, dec, ALPHA), test, ov, log.window_bounds)
        sh.append(log.shift)
        dis.append(log.disagreement)
        err.append(e)
        exc.append(e - ep)
    vals = {
        "gate_shift_trigger": float(np.median(np.concatenate(sh))),
        "gate_disagreement_trigger": float(np.median(np.concatenate(dis))),
        "h1_error_threshold": float(np.nanquantile(np.concatenate(err), 0.8)),
        "h1b_excess_threshold": float(np.nanquantile(np.concatenate(exc), 0.8)),
        "rules": __doc__,
    }
    out = new_run_dir(REPO / "results/phase2/freeze_values", "freeze_values")
    write_json(out / "environment.json", {"env": environment(), "git": git_state(REPO)})
    write_json(out / "frozen_values.json", vals)
    print(vals, out)


if __name__ == "__main__":
    main()
