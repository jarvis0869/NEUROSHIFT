"""Causal window features for error detection (Phase 3).

Every feature of window k is a function of neural data and model outputs up to the end of
window k. Nothing here receives labels. Feature families:

* output: predicted movement energy and peak, prediction jump, temporal-residual of an AR(2)
  model of the decoder's own output (predictive consistency across time);
* ensemble: bootstrap-ensemble disagreement (the deep-ensemble idea applied to a linear decoder);
* latent: Mahalanobis distance in training PC space (OOD), PCA reconstruction error (a linear
  autoencoder, i.e. a self-supervised representation), one-step residual of a linear latent
  dynamics model, population rate;
* change point: one-sided CUSUM on the reconstruction error;
* movement: probability of movement from a neural movement-vs-rest classifier trained on
  training sessions (a decoder-independent estimate of the quantity the decoder underestimates).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from neuroshift.data.types import Session
from neuroshift.decoders.linear import LinearDecoder, ridge_solve, train_mask
from neuroshift.preprocessing.causal import features_from_smoothed, smooth

FEATURE_NAMES = [
    "pred_energy",
    "pred_peak",
    "pred_jump",
    "ar_residual",
    "ens_disagreement",
    "latent_mahal",
    "recon_error",
    "dyn_residual",
    "pop_rate",
    "pop_rate_sd",
    "cusum_recon",
    "p_move",
]


@dataclass
class DetectorReference:
    """Everything estimated from training sessions only."""

    pcs: np.ndarray
    pc_var: np.ndarray
    dyn_A: np.ndarray
    ar: np.ndarray  # (2, D) AR(2) coefficients per output, on decoder outputs
    out_var: np.ndarray
    recon_mu: float
    recon_sd: float
    move_clf: LogisticRegression
    members: list[LinearDecoder]

    @staticmethod
    def build(
        train: list[Session], dec: LinearDecoder, n_members: int = 8, k: int = 10, seed: int = 0
    ) -> DetectorReference:
        cfg = dec.cfg
        sm = [smooth(s.stream.spikes, cfg) for s in train]
        z = np.concatenate([(x - dec.norm.mean) / dec.norm.std for x in sm])
        _, sv, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
        pcs = vt[:k].T
        pc_var = sv[:k] ** 2 / (len(z) - 1)
        # Linear latent dynamics: l_{t+1} = A l_t, per training session.
        lat = [((x - dec.norm.mean) / dec.norm.std) @ pcs for x in sm]
        X0 = np.concatenate([lt[:-1] for lt in lat])
        X1 = np.concatenate([lt[1:] for lt in lat])
        A = np.linalg.lstsq(X0, X1, rcond=None)[0]
        recon = np.concatenate(
            [np.mean((zz - (zz @ pcs) @ pcs.T) ** 2, axis=1) for zz in [(x - dec.norm.mean) / dec.norm.std for x in sm]]
        )
        # AR(2) on decoder outputs (training data, in-sample).
        outs = [dec.predict_smoothed(x) for x in sm]
        D = outs[0].shape[1]
        ar = np.zeros((2, D))
        for d in range(D):
            Y = np.concatenate([o[2:, d] for o in outs])
            Xa = np.concatenate([np.stack([o[1:-1, d], o[:-2, d]], 1) for o in outs])
            ar[:, d] = np.linalg.lstsq(Xa, Y, rcond=None)[0]
        y_tr = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train])
        out_var = y_tr.var(axis=0)
        # Movement-vs-rest classifier on neural features (labels from training sessions only).
        Xm = np.concatenate([features_from_smoothed(x, dec.norm, cfg) for x in sm])
        ym = np.concatenate([~np.all(np.abs(s.labels.kinematics) < 1e-3, axis=1) for s in train])
        mm = np.concatenate([s.labels.eval_mask for s in train])
        rng = np.random.default_rng(seed)
        idx = rng.choice(np.flatnonzero(mm), size=min(40_000, int(mm.sum())), replace=False)
        clf = LogisticRegression(C=0.01, max_iter=500).fit(Xm[idx], ym[idx])
        # Bootstrap ensemble over 10 s blocks of the training data.
        x_all = np.concatenate(
            [features_from_smoothed(x, dec.norm, cfg)[train_mask(s)] for s, x in zip(train, sm, strict=True)]
        )
        y_all = y_tr
        nb = len(x_all) // 500
        members = []
        alpha = 3e5  # Phase 2 decoder strength
        for _ in range(n_members):
            blocks = rng.integers(0, nb, size=nb)
            ii = np.concatenate([np.arange(b * 500, (b + 1) * 500) for b in blocks])
            w, b = ridge_solve(x_all[ii], y_all[ii], alpha)
            members.append(LinearDecoder(cfg, dec.norm.copy(), w, b))
        return DetectorReference(pcs, pc_var, A, ar, out_var, float(recon.mean()), float(recon.std()), clf, members)


def window_features(
    stream_spikes: np.ndarray,
    dec: LinearDecoder,
    ref: DetectorReference,
    window: int = 50,
    preds: np.ndarray | None = None,
) -> np.ndarray:
    """(K, F) causal features for consecutive windows, using the decoder's normalisation.

    ``preds`` lets the caller pass the deployed decoder's predictions (for example after
    adaptation); otherwise the static decoder's predictions are used.
    """
    cfg = dec.cfg
    s = smooth(stream_spikes, cfg)
    z = (s - dec.norm.mean) / dec.norm.std
    x = features_from_smoothed(s, dec.norm, cfg)
    p = x @ dec.w + dec.b if preds is None else preds
    lat = z @ ref.pcs
    recon = np.mean((z - lat @ ref.pcs.T) ** 2, axis=1)
    dyn = np.r_[0.0, np.mean((lat[1:] - lat[:-1] @ ref.dyn_A) ** 2, axis=1)]
    p_ar = np.zeros_like(p)
    p_ar[2:] = p[1:-1] * ref.ar[0] + p[:-2] * ref.ar[1]
    ar_res = np.mean((p - p_ar) ** 2 / ref.out_var, axis=1)
    ar_res[:2] = 0.0
    ens = np.stack([x @ m.w + m.b for m in ref.members])
    dis = np.mean(ens.var(axis=0) / ref.out_var, axis=1)
    pm = ref.move_clf.predict_proba(x)[:, 1]
    n = len(s)
    K = int(np.ceil(n / window))
    F = np.zeros((K, len(FEATURE_NAMES)))
    cus = 0.0
    for k in range(K):
        a, b = k * window, min((k + 1) * window, n)
        e = np.mean(p[a:b] ** 2 / ref.out_var, axis=1)
        jm = np.mean(np.diff(p[max(0, a - 1) : b], axis=0) ** 2 / ref.out_var) if b - max(0, a - 1) > 1 else 0.0
        zr = (recon[a:b].mean() - ref.recon_mu) / max(ref.recon_sd, 1e-9)
        cus = max(0.0, cus + zr - 0.5)
        F[k] = [
            e.mean(),
            e.max(),
            jm,
            ar_res[a:b].mean(),
            dis[a:b].mean(),
            float(np.mean((lat[a:b].mean(0)) ** 2 / ref.pc_var)),
            recon[a:b].mean(),
            dyn[a:b].mean(),
            z[a:b].mean(),
            z[a:b].mean(axis=0).std(),
            cus,
            pm[a:b].mean(),
        ]
    return F
