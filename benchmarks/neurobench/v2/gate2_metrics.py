"""Offline Gate 2 metrics. Ground truth stays outside causal policy APIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def errors(y: np.ndarray, bank: np.ndarray, mask: np.ndarray, var: np.ndarray) -> dict[str, np.ndarray]:
    n = len(y)
    sse, mse, count, energy = [], [], [], []
    for a in range(0, n, 50):
        b = min(a + 50, n)
        m = mask[a:b]
        count.append(int(m.sum()))
        if m.any():
            diff = (y[a:b][m, None, :] - bank[a:b][m]) ** 2
            sse.append(diff.sum(0))
            mse.append(np.mean(diff / var, axis=(0, 2)))
            energy.append(float(np.mean(y[a:b][m] ** 2 / var)))
        else:
            sse.append(np.zeros(bank.shape[1:]))
            mse.append(np.full(bank.shape[1], np.nan))
            energy.append(float("nan"))
    return dict(
        sse=np.array(sse),
        mse=np.array(mse),
        count=np.array(count),
        energy=np.array(energy),
        denominator=np.sum((y[mask] - y[mask].mean(0)) ** 2, axis=0),
        eligible=np.array(count) >= 25,
    )


def policy_row(e: dict[str, np.ndarray], choices: np.ndarray) -> dict[str, Any]:
    idx = np.arange(len(choices))
    sse = e["sse"][idx, choices].sum(0)
    base = e["sse"][:, 0].sum(0)
    den = e["denominator"]
    ok = e["eligible"]
    mse = e["mse"][idx, choices]
    excess = mse - e["mse"][:, 0]
    accepted = ok & (choices > 0)
    nonneutral = accepted & (np.abs(excess) > 0.02)
    nonzero = int(nonneutral.sum())
    return dict(
        r2=float(1 - sse.sum() / den.sum()),
        delta_U=float((base.sum() - sse.sum()) / den.sum()),
        axis_r2=(1 - sse / den).tolist(),
        axis_rmse=np.sqrt(sse / e["count"].sum()).tolist(),
        scored_bins=int(e["count"].sum()),
        eligible_windows=int(ok.sum()),
        normalized_mse=float(np.nansum(mse * e["count"]) / e["count"].sum()),
        cumulative_window_error=float(np.sum(mse[ok])),
        harmful_share=float(np.mean(excess[ok] > 0.02)),
        worst_excess=float(excess[ok].max()),
        coverage=float(accepted.sum() / ok.sum()),
        accepted=int(accepted.sum()),
        accepted_nonneutral=nonzero,
        harmful_acceptance=float(np.sum(nonneutral & (excess > 0.02)) / nonzero) if nonzero else None,
        accepted_support_20=nonzero >= 20,
    )


def classification(y: np.ndarray, score: np.ndarray, probability: np.ndarray | None = None) -> dict[str, Any]:
    ok = np.isfinite(score)
    y, score = y[ok].astype(bool), score[ok]
    result: dict[str, Any] = dict(
        n=len(y),
        positives=int(y.sum()),
        negatives=int((~y).sum()),
        prevalence=float(y.mean()) if len(y) else None,
        auroc=float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        auprc=float(average_precision_score(y, score)) if y.any() else None,
    )
    if probability is not None and len(y):
        p = np.clip(probability[ok], 0, 1)
        result["brier"] = float(brier_score_loss(y, p))
        result["ece"] = float(
            sum(
                abs(y[(p >= a) & (p < b)].mean() - p[(p >= a) & (p < b)].mean()) * np.mean((p >= a) & (p < b))
                for a, b in zip(np.arange(10) / 10, np.arange(1, 11) / 10 + 1e-12, strict=True)
                if ((p >= a) & (p < b)).any()
            )
        )
    return result


def ranking(
    score: np.ndarray, utility: np.ndarray, eligible: np.ndarray, probability: np.ndarray | None = None
) -> dict[str, Any]:
    ok = np.broadcast_to(eligible[:, None], utility.shape) & np.isfinite(utility) & np.isfinite(score)
    s, v = score[ok], utility[ok]
    corr = float(spearmanr(s, v).statistic) if len(s) > 2 and np.ptp(s) > 0 and np.ptp(v) > 0 else None
    non = np.abs(v) > 0.02
    p = probability[ok][non] if probability is not None else None
    r = classification(v[non] > 0, s[non], p)
    r.update(
        spearman=corr,
        neutral=int((~non).sum()),
        ties=int(len(s) - len(np.unique(s))),
        adequate_support=r["positives"] >= 20 and r["negatives"] >= 20,
    )
    return r


def thresholds(energy: np.ndarray, error: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.quantile(energy[valid], np.arange(1, 5) / 5)
    strata = np.searchsorted(edges, energy)
    cuts = np.array(
        [np.quantile(error[valid & (strata == j)], 0.8) if (valid & (strata == j)).any() else np.inf for j in range(5)]
    )
    return edges, cuts


def cross_fitted_targets(energy: np.ndarray, error: np.ndarray, valid: np.ndarray) -> np.ndarray:
    target = np.zeros(len(energy), dtype=bool)
    for block in np.array_split(np.arange(len(energy)), 4):
        training = valid.copy()
        training[max(0, int(block[0]) - 10) : min(len(valid), int(block[-1]) + 11)] = False
        edges, cuts = thresholds(energy, error, training)
        target[block] = error[block] > cuts[np.searchsorted(edges, energy[block])]
    return target
