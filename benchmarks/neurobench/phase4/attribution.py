"""Phase 4: error-cause attribution on controlled perturbations of real recordings.

    python -m benchmarks.neurobench.phase4.attribution

Design: S1-S3 (first 240 s), seeds 0-2. Validation: S4, S5 tails (bins 5,000-17,000), seeds 100-102,
plus an unseen cause (crosstalk) and unperturbed natural streams.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from benchmarks.neurobench.phase2.compare import ALPHA, CFG
from benchmarks.neurobench.phase2.root_cause import REPO, load
from benchmarks.neurobench.phase3.detection import tail
from neuroshift.attribution import ATTR_FEATURES, Attributor, TrainingStats, attribution_features
from neuroshift.decoders.linear import fit_linear
from neuroshift.detection.features import DetectorReference
from neuroshift.perturb import KNOWN, UNSEEN, sample
from neuroshift.preprocessing.causal import smooth
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

W = 50
SEG = 12000


def segment(s, start, n):
    t = tail(s, start) if start else s
    from benchmarks.neurobench.runner import crop

    return crop(t, n)


def make_fold(held, k):
    train = held[:k]
    dec = fit_linear(train, CFG, ALPHA)
    ref = DetectorReference.build(train, dec)
    ts = TrainingStats.build([s.stream.spikes for s in train], dec)
    return dec, ref, ts


def run_kind(sess, dec, ref, ts, kind, seed):
    rng = np.random.default_rng(seed)
    n, c = sess.stream.spikes.shape
    pert = sample(kind, n, c, np.sqrt(ref.out_var), rng)
    x = pert.apply(sess.stream.spikes, rng)
    preds = dec.predict_smoothed(smooth(x, CFG)) + pert.output_bias(n, len(ref.out_var))
    F = attribution_features(x, preds, dec, ref, ts, W)
    if kind == "noise":  # transient: score the windows inside the burst
        k0 = pert.t0 // W + 1
        k1 = pert.t0 // W + pert.params["dur"] // W
    else:  # sustained: from 5 s after onset, 35 windows
        k0 = pert.t0 // W + 5
        k1 = k0 + 35
    k1 = min(k1, len(F))
    return F[k0:k1], pert


def ece_top(y_true, proba, classes):
    conf = proba.max(1)
    pred = np.array(classes)[proba.argmax(1)]
    acc = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, 11)
    e = 0.0
    for i in range(10):
        m = (conf >= edges[i]) & (conf < edges[i + 1] + (i == 9))
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def main() -> None:
    held, _ = load()
    out = new_run_dir(REPO / "results/phase4/attribution", "attribution")
    write_json(out / "environment.json", {"env": environment(), "git": git_state(REPO)})
    X, y = [], []
    for k in (1, 2, 3):
        dec, ref, ts = make_fold(held, k)
        sess = segment(held[k], 0, SEG)
        for kind in KNOWN:
            for seed in range(3):
                F, _ = run_kind(sess, dec, ref, ts, kind, 1000 * k + seed)
                X.append(F)
                y += [kind] * len(F)
    X = np.concatenate(X)
    y = np.array(y)
    att = Attributor(KNOWN).fit(X, y)
    classes = list(att.model.classes_)
    res: dict[str, Any] = {
        "features": ATTR_FEATURES,
        "classes": classes,
        "tau_unknown": att.tau,
        "design_n": {c: int((y == c).sum()) for c in classes},
    }
    # validation
    Xv, yv, natural = [], [], {}
    for k in (4, 5):
        dec, ref, ts = make_fold(held, k)
        sess = segment(held[k], 5000, SEG)
        for kind in KNOWN + UNSEEN:
            for seed in range(100, 103):
                F, _ = run_kind(sess, dec, ref, ts, kind, 1000 * k + seed)
                Xv.append(F)
                yv += [kind] * len(F)
        # natural, unperturbed whole tail
        full = tail(held[k], 5000)
        p = dec.predict_smoothed(smooth(full.stream.spikes, CFG))
        Fn = attribution_features(full.stream.spikes, p, dec, ref, ts, W)[10:]
        lab = att.predict(Fn)
        natural[held[k].session_id] = {c: float(np.mean(lab == c)) for c in classes + ["unknown"]}
        # natural drift with an older decoder (trained on S0 only) on the same tail
        dec0, ref0, ts0 = make_fold(held, 1)
        p0 = dec0.predict_smoothed(smooth(full.stream.spikes, CFG))
        F0 = attribution_features(full.stream.spikes, p0, dec0, ref0, ts0, W)[10:]
        lab0 = att.predict(F0)
        natural[f"{held[k].session_id}_decoder_from_S0_only"] = {
            c: float(np.mean(lab0 == c)) for c in classes + ["unknown"]
        }
    Xv = np.concatenate(Xv)
    yv = np.array(yv)
    known = np.isin(yv, KNOWN)
    pred = att.predict(Xv)
    proba = att.predict_proba(Xv)
    res["validation"] = {
        "macro_f1_known": float(f1_score(yv[known], pred[known], labels=KNOWN, average="macro")),
        "per_class_recall": {c: float(np.mean(pred[yv == c] == c)) for c in KNOWN},
        "unknown_rate_on_known": float(np.mean(pred[known] == "unknown")),
        "unseen_to_unknown_recall": float(np.mean(pred[~known] == "unknown")),
        "unseen_assigned_as": {c: float(np.mean(pred[~known] == c)) for c in classes + ["unknown"]},
        "ece_top_label_known": ece_top(yv[known], proba[known], classes),
        "confusion_known": {
            "labels": KNOWN + ["unknown"],
            "matrix": confusion_matrix(yv[known], pred[known], labels=KNOWN + ["unknown"]).tolist(),
        },
    }
    res["natural_unperturbed_attribution"] = natural
    # design (in-sample) for reference
    pd_ = att.predict(X)
    res["design_in_sample_macro_f1"] = float(f1_score(y, pd_, labels=KNOWN, average="macro"))
    write_json(out / "attribution.json", res)
    np.savez_compressed(out / "data.npz", X=X, y=y, Xv=Xv, yv=yv, proba_v=proba)
    print(out)


if __name__ == "__main__":
    main()
