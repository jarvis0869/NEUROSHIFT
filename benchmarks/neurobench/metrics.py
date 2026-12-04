"""Retrospective metrics. This is the only module that reads ground truth for scoring.

Definitions follow docs/EXPERIMENT_PROTOCOL.md.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

from neuroshift.data.types import SessionLabels
from neuroshift.decoders.linear import LinearDecoder
from neuroshift.preprocessing.causal import NormParams
from neuroshift.replay.engine import ReplayLog


def r2_falcon(pred: np.ndarray, labels: SessionLabels, mask: np.ndarray | None = None) -> float:
    """FALCON metric: variance-weighted R^2 over eval_mask bins of one session."""
    m = labels.eval_mask if mask is None else labels.eval_mask & mask
    return float(r2_score(labels.kinematics[m], pred[m], multioutput="variance_weighted"))


def per_axis(pred: np.ndarray, labels: SessionLabels) -> dict[str, list[float]]:
    m = labels.eval_mask
    y, p = labels.kinematics[m], pred[m]
    r2 = r2_score(y, p, multioutput="raw_values")
    rmse = np.sqrt(np.mean((y - p) ** 2, axis=0))
    with np.errstate(invalid="ignore"):
        corr = [float(np.corrcoef(y[:, d], p[:, d])[0, 1]) for d in range(y.shape[1])]
    return {"r2": [float(v) for v in r2], "rmse": [float(v) for v in rmse], "pearson": corr}


def windowed_error(log: ReplayLog, labels: SessionLabels, out_var: np.ndarray, min_valid: float = 0.5) -> np.ndarray:
    """Variance-normalised MSE per window (training output variance). NaN if too few eval bins."""
    err = np.full(len(log.window_bounds), np.nan)
    for k, (a, b) in enumerate(log.window_bounds):
        m = labels.eval_mask[a:b]
        if m.mean() < min_valid:
            continue
        d = (labels.kinematics[a:b][m] - log.predictions[a:b][m]) ** 2 / out_var[None, :]
        err[k] = float(d.mean())
    return err


def detection(score: np.ndarray, is_error: np.ndarray) -> dict[str, float]:
    """AUROC/AUPRC of a score for error windows. Lag: score of window k predicts error of window k."""
    ok = np.isfinite(score)
    y, s = is_error[ok].astype(bool), score[ok]
    if y.all() or (~y).all():
        return {"auroc": float("nan"), "auprc": float("nan"), "base_rate": float(y.mean()), "n": int(ok.sum())}
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "base_rate": float(y.mean()),
        "n": int(ok.sum()),
    }


def risk_coverage(score: np.ndarray, err: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean error of the retained windows when abstaining on the highest-score windows."""
    ok = np.isfinite(err) & np.isfinite(score)
    order = np.argsort(score[ok])
    e = err[ok][order]
    n = len(e)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(e) / np.arange(1, n + 1)
    return coverage, risk


def update_effects(
    log: ReplayLog,
    labels: SessionLabels,
    decoder: LinearDecoder,
    smoothed: np.ndarray,
    out_var: np.ndarray,
    horizon: int,
    margin: float = 0.02,
) -> list[dict]:
    """Counterfactual effect of each proposal over the next ``horizon`` bins.

    For every ACCEPT and REJECT event, predictions with the candidate normalisation are compared
    with predictions with the pre-update normalisation, on the same future bins, other things
    equal. delta > 0 means the candidate would have reduced error. The quantity is
    delta = (MSE_before - MSE_candidate) / training output variance, averaged over outputs,
    i.e. a change in R^2 measured against the fixed training variance.
    """
    out = []
    lags = decoder.cfg.history_bins + 1
    for ev in log.events:
        if ev.action not in ("ACCEPT", "REJECT"):
            continue
        a, b = ev.bin_end, min(ev.bin_end + horizon, len(smoothed))
        if b <= a:
            continue
        m = labels.eval_mask[a:b]
        if m.sum() < 0.5 * (b - a):
            continue
        ctx = smoothed[max(0, a - lags + 1) : b]

        def mse(norm: NormParams, ctx: np.ndarray = ctx, a: int = a, b: int = b, m: np.ndarray = m) -> float:
            p = decoder.predict_smoothed(ctx, norm)[-(b - a) :]
            return float(np.mean((labels.kinematics[a:b][m] - p[m]) ** 2 / out_var[None, :]))

        delta = mse(ev.norm_before) - mse(ev.norm_candidate)
        label = "beneficial" if delta > margin else "harmful" if delta < -margin else "neutral"
        out.append({"window": ev.window, "action": ev.action, "delta": delta, "effect": label})
    return out


def summarise_effects(effects: list[dict]) -> dict[str, int | float]:
    acc = [e for e in effects if e["action"] == "ACCEPT"]
    rej = [e for e in effects if e["action"] == "REJECT"]

    def count(xs: list[dict], lab: str) -> int:
        return sum(1 for e in xs if e["effect"] == lab)

    n = len(acc)
    return {
        "accepted": n,
        "accepted_harmful": count(acc, "harmful"),
        "accepted_beneficial": count(acc, "beneficial"),
        "accepted_neutral": count(acc, "neutral"),
        "harmful_fraction": count(acc, "harmful") / n if n else float("nan"),
        "rejected": len(rej),
        "rejected_would_harm": count(rej, "harmful"),
        "rejected_would_help": count(rej, "beneficial"),
    }


def state_vs_static(
    log: ReplayLog, static: ReplayLog, labels: SessionLabels, out_var: np.ndarray, margin: float = 0.02
) -> dict[str, float | int]:
    """Is the adapted decoder, as deployed, worse than the static decoder in each window?

    Per-update deltas are tiny when updates are small and frequent, so harm is also measured on
    the deployed state: window error (training-variance normalised) of the adaptive run minus
    that of the static run. Harmful window: adaptive error higher by more than ``margin``.
    """
    ea = windowed_error(log, labels, out_var)
    es = windowed_error(static, labels, out_var)
    ok = np.isfinite(ea) & np.isfinite(es)
    d = ea[ok] - es[ok]
    return {
        "windows_scored": int(ok.sum()),
        "harmful_windows": int((d > margin).sum()),
        "beneficial_windows": int((d < -margin).sum()),
        "harmful_window_fraction": float((d > margin).mean()) if ok.any() else float("nan"),
        "worst_window_excess_error": float(d.max()) if ok.any() else float("nan"),
    }
