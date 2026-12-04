"""Preflight audit of the H1b target (development folds only).

The pooled reference refits the normalisation on training + target neural data and the weights on
training + target labels (other folds). If shift scores detect 'correctable error' only because
the reference re-normalised to the target session, the target partly encodes the score itself.
Variant B keeps the training normalisation and adds only target labels. We report the shift and
disagreement AUROC for both targets; nothing is tuned.

    python -m benchmarks.neurobench.final.audit_reference
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from benchmarks.neurobench.baselines import oracle_pooled_predictions
from benchmarks.neurobench.final.evaluate import window_error, windows
from benchmarks.neurobench.phase2.compare import ALPHA, CFG, WINDOW
from benchmarks.neurobench.phase2.root_cause import FOLDS, REPO, STREAM_BINS, load
from benchmarks.neurobench.runner import crop
from neuroshift.decoders.linear import fit_ensemble, fit_linear, ridge_solve, train_mask
from neuroshift.preprocessing.causal import features_from_smoothed, smooth
from neuroshift.replay.engine import StrategySpec, replay
from neuroshift.telemetry.record import git_state, write_json


def pooled_fixed_norm(test, train, dec, alpha, n_folds=5):
    cfg = dec.cfg
    x_tr = np.concatenate(
        [features_from_smoothed(smooth(s.stream.spikes, cfg), dec.norm, cfg)[train_mask(s)] for s in train]
    )
    y_tr = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train])
    x = features_from_smoothed(smooth(test.stream.spikes, cfg), dec.norm, cfg)
    y, m = test.labels.kinematics, train_mask(test)
    edges = np.linspace(0, len(y), n_folds + 1).astype(int)
    pred = np.zeros_like(y)
    gap = cfg.history_bins + 12
    for i in range(n_folds):
        a, b = edges[i], edges[i + 1]
        tr = m.copy()
        tr[max(0, a - gap) : b + gap] = False
        w, bb = ridge_solve(np.concatenate([x_tr, x[tr]]), np.concatenate([y_tr, y[tr]]), alpha)
        pred[a:b] = x[a:b] @ w + bb
    return pred


def main() -> None:
    held, _ = load()
    out = {}
    for f, k in FOLDS.items():
        train, test = held[:k], crop(held[k], STREAM_BINS)
        dec, mem = fit_linear(train, CFG, ALPHA), fit_ensemble(train, CFG, ALPHA)
        ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
        bnd = windows(test.stream.n_bins, WINDOW)
        sl = replay(test.stream, dec, mem, ov, StrategySpec("s", adapt=False), WINDOW)
        e_s = window_error(sl.predictions, test, ov, bnd, 0.5)
        row = {}
        for name, ref in (
            ("A_pooled_refit_norm", oracle_pooled_predictions(test, train, dec, ALPHA)),
            ("B_pooled_training_norm", pooled_fixed_norm(test, train, dec, ALPHA)),
        ):
            ex = e_s - window_error(ref, test, ov, bnd, 0.5)
            ok = np.isfinite(ex)
            y = ex[ok] > np.quantile(ex[ok], 0.8)
            row[name] = {
                "shift_auroc": float(roc_auc_score(y, sl.shift[ok])),
                "disagreement_auroc": float(roc_auc_score(y, sl.disagreement[ok])),
                "mean_excess": float(np.nanmean(ex)),
                "fraction_negative_excess": float(np.mean(ex[ok] < 0)),
            }
        out[f] = row
        print(f, row)
    write_json(REPO / "results/preflight/audit_reference.json", {"git": git_state(REPO), "folds": out, "doc": __doc__})


if __name__ == "__main__":
    main()
