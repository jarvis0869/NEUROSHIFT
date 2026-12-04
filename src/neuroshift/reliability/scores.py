"""Label-free reliability scores, computed on a window of past bins.

Two families are kept apart on purpose:

* **shift scores** say the inputs look different from training. They do not say the output
  is wrong.
* **predictive scores** (ensemble disagreement, prediction jumps) are properties of the
  decoder's outputs.

Whether either predicts actual decoding error is an empirical question (hypothesis H1), tested
by ``benchmarks/neurobench/metrics.py`` against ground truth after replay.
"""

from __future__ import annotations

import numpy as np

from neuroshift.decoders.linear import LinearDecoder
from neuroshift.preprocessing.causal import NormParams


def shift_score(s_window: np.ndarray, ref: NormParams) -> float:
    """Mean over channels of the squared z-score of the window mean rate against a reference."""
    z = (s_window.mean(axis=0) - ref.mean) / ref.std
    return float(np.mean(z**2))


def ensemble_disagreement(
    s_ctx: np.ndarray,
    members: list[LinearDecoder],
    norm: NormParams,
    out_var: np.ndarray,
    keep: int | None = None,
) -> float:
    """Mean across bins of the across-member prediction variance, per output variance, averaged.

    ``s_ctx`` may include earlier bins as lag context; only the last ``keep`` bins are scored.
    """
    preds = np.stack([m.predict_smoothed(s_ctx, norm) for m in members])  # (M, T, D)
    if keep is not None:
        preds = preds[:, -keep:]
    return float(np.mean(preds.var(axis=0) / out_var[None, :]))


def prediction_jump(pred_window: np.ndarray, out_var: np.ndarray) -> float:
    """Mean squared first difference of the deployed output, per output variance."""
    if pred_window.shape[0] < 2:
        return 0.0
    d = np.diff(pred_window, axis=0)
    return float(np.mean(d**2 / out_var[None, :]))
