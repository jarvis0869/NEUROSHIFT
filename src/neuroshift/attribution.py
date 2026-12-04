"""Causal error-cause attribution features and a calibrated attributor with an unknown class (Phase 4).

Features for window k use the trailing ``ctx`` bins ending at window k (neural data and decoder
outputs only). The attributor is a multinomial logistic regression; ``unknown`` is returned when
the top probability is below a threshold set on design data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuroshift.decoders.linear import LinearDecoder
from neuroshift.detection.features import DetectorReference
from neuroshift.preprocessing.causal import features_from_smoothed, smooth

ATTR_FEATURES = [
    "silent_frac_excess",
    "log_ratio_median",
    "log_ratio_iqr",
    "frac_ratio_gt_e",
    "burst_z",
    "change_speed",
    "recon_error",
    "latent_mahal",
    "dyn_residual",
    "corr_change",
    "rest_output_bias",
    "p_move",
]


@dataclass
class TrainingStats:
    mean_counts: np.ndarray
    silent_frac: float
    corr: np.ndarray

    @staticmethod
    def build(train_spikes: list[np.ndarray], dec: LinearDecoder) -> TrainingStats:
        x = np.concatenate(train_spikes)
        s = np.concatenate([smooth(t, dec.cfg) for t in train_spikes])
        z = (s - dec.norm.mean) / dec.norm.std
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.nan_to_num(np.corrcoef(z[::5].T))
        sil = np.mean([np.mean(x[a : a + 100].sum(0) == 0) for a in range(0, len(x) - 100, 1000)])
        return TrainingStats(x.mean(0), float(sil), corr)


def attribution_features(
    spikes: np.ndarray,
    preds: np.ndarray,
    dec: LinearDecoder,
    ref: DetectorReference,
    ts: TrainingStats,
    window: int = 50,
    ctx: int = 250,
    long: int = 1500,
) -> np.ndarray:
    s = smooth(spikes, dec.cfg)
    z = (s - dec.norm.mean) / dec.norm.std
    lat = z @ ref.pcs
    recon = np.mean((z - lat @ ref.pcs.T) ** 2, axis=1)
    dyn = np.r_[0.0, np.mean((lat[1:] - lat[:-1] @ ref.dyn_A) ** 2, axis=1)]
    pm = ref.move_clf.predict_proba(features_from_smoothed(s, dec.norm, dec.cfg))[:, 1]
    iu = np.triu_indices(spikes.shape[1], k=1)
    n = len(spikes)
    K = int(np.ceil(n / window))
    F = np.zeros((K, len(ATTR_FEATURES)))
    base = np.maximum(ts.mean_counts, 1e-3)
    for k in range(K):
        b = min((k + 1) * window, n)
        a = max(0, b - ctx)
        al = max(0, b - long)
        xr = spikes[a:b]
        ratio = np.log((xr.mean(0) + 1e-3) / base)
        silent = float(np.mean(spikes[max(0, b - 100) : b].sum(0) == 0))
        cur = spikes[max(0, b - window) : b].mean()
        hist = spikes[al : max(al + 1, b - window)]
        burst = (cur - hist.mean()) / (hist.mean(1).std() + 1e-6) if len(hist) > 50 else 0.0
        prev = z[al : max(al + 1, a)].mean(0) if a - al > 50 else z[a:b].mean(0)
        speed = float(np.mean(np.abs(z[a:b].mean(0) - prev)))
        if b - a >= 200:
            with np.errstate(invalid="ignore", divide="ignore"):
                c = np.nan_to_num(np.corrcoef(z[a:b:2].T))
            cc = float(np.mean(np.abs(c[iu] - ts.corr[iu])))
        else:
            cc = 0.0
        rest = pm[a:b] < 0.3
        rb = float(np.mean(np.abs(preds[a:b][rest].mean(0)) / np.sqrt(ref.out_var))) if rest.sum() > 20 else 0.0
        F[k] = [
            silent - ts.silent_frac,
            float(np.median(ratio)),
            float(np.subtract(*np.percentile(ratio, [75, 25]))),
            float(np.mean(np.abs(ratio) > 1)),
            burst,
            speed,
            recon[a:b].mean(),
            float(np.mean(lat[a:b].mean(0) ** 2 / ref.pc_var)),
            dyn[a:b].mean(),
            cc,
            rb,
            pm[a:b].mean(),
        ]
    return F


class Attributor:
    def __init__(self, classes: list[str], C: float = 0.5):
        self.classes = classes
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        self.tau = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, known_coverage: float = 0.9) -> Attributor:
        self.model.fit(X, y)
        p = self.model.predict_proba(X).max(1)
        self.tau = float(np.quantile(p, 1 - known_coverage))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)
        lab = np.array(self.model.classes_)[p.argmax(1)].astype(object)
        lab[p.max(1) < self.tau] = "unknown"
        return lab
