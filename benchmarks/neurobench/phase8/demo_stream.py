"""Streaming demonstration of the NeuroShift loop on a validation recording (S5 tail, held-in).

    python -m benchmarks.neurobench.phase8.demo_stream [--realtime] [--speed 10]

A 280 s stretch of S5 is replayed in 1 s windows. Two faults are injected: an output bias from 30-60 s
that recurs at 120-150 s, and a broadband noise burst at 90-95 s. For every window the demo prints what
the system detected (movement-state risk), what it attributed the window to, and what it did. It then
writes a timeline figure and a JSON log to results/phase8/demo/. Everything is causal: the same outputs are
produced whether the stream is replayed fast or at wall-clock speed (--realtime). Meta-models come from
design folds S1-S3 only. This is a demonstration on one recording, not evidence.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.neurobench.phase2.root_cause import load  # noqa: E402
from benchmarks.neurobench.phase4.attribution import make_fold, segment  # noqa: E402
from benchmarks.neurobench.phase5.correction import CFG, build_meta, pm_bins  # noqa: E402
from benchmarks.neurobench.phase7.integrated import FULL  # noqa: E402
from neuroshift.attribution import attribution_features  # noqa: E402
from neuroshift.correction import Components, run_loop  # noqa: E402
from neuroshift.decoders.linear import train_mask  # noqa: E402
from neuroshift.preprocessing.causal import smooth  # noqa: E402

W, OUT = 50, Path("results/phase8/demo")


def window_r2(p, y, m, ov):
    k = len(p) // W
    e = np.full(k, np.nan)
    for i in range(k):
        s = slice(i * W, (i + 1) * W)
        if m[s].sum() > 10:
            e[i] = float(np.mean(((p[s] - y[s])[m[s]] ** 2) / ov))
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier with --realtime")
    a = ap.parse_args()
    held, _ = load()
    att, gain, rest_ref = build_meta(held)
    dec, ref, ts = make_fold(held, 5)
    seg = segment(held[5], 5000, 14000)
    x = seg.stream.spikes.astype(float).copy()
    y, m = seg.labels.kinematics, seg.labels.eval_mask
    n, d = len(x), y.shape[1]
    ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in held[:5]]).var(axis=0)
    rng = np.random.default_rng(800)
    ib = np.zeros((n, d))
    bvec = rng.choice([-1, 1], size=d) * 1.5 * np.sqrt(ref.out_var)
    for t0 in (1500, 6000):
        ib[t0 : t0 + 1500] = bvec
    x[4500:4750] += rng.poisson(2.0, size=(250, x.shape[1]))
    truth = np.array(["none"] * (n // W), dtype=object)
    truth[30:60] = truth[120:150] = "bias"
    truth[90:95] = "noise"

    pm = pm_bins(x, dec, ref)
    labels = list(att.predict(attribution_features(x, dec.predict_smoothed(smooth(x, CFG)) + ib, dec, ref, ts, W)))
    full = run_loop(
        x, dec, FULL, pm, labels, gain, ts.mean_counts, injected_bias=ib, rest_ref=rest_ref, memory_state={}
    )
    base = run_loop(x, dec, Components(), pm, labels, injected_bias=ib)
    e_full, e_base = window_r2(full.predictions, y, m, ov), window_r2(base.predictions, y, m, ov)
    risk = np.array([pm[i * W : (i + 1) * W].mean() for i in range(n // W)])

    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    print(f"{'t(s)':>5} {'truth':>6} {'risk':>5} {'attributed':>10} {'err U':>7} {'err NS':>7}  actions")
    for i in range(n // W):
        acts = full.interventions[i] if i < len(full.interventions) else []
        row = {
            "t_s": i,
            "truth": str(truth[i]),
            "risk": float(risk[i]),
            "attributed": full.attributed[i] if i < len(full.attributed) else "",
            "err_U": float(e_base[i]),
            "err_neuroshift": float(e_full[i]),
            "actions": acts,
        }
        log.append(row)
        print(
            f"{i:5d} {row['truth']:>6} {row['risk']:5.2f} {row['attributed']:>10} {row['err_U']:7.2f} {row['err_neuroshift']:7.2f}  {', '.join(acts)}"
        )
        if a.realtime:
            time.sleep(1.0 / a.speed)
    (OUT / "demo_log.json").write_text(json.dumps(log, indent=1))

    t = np.arange(n // W)
    fig, ax = plt.subplots(3, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
    for lo, hi, lab, col in (
        (30, 60, "injected bias", "#f2a600"),
        (120, 150, "bias recurs", "#f2a600"),
        (90, 95, "noise burst", "#ec4647"),
    ):
        for axx in ax:
            axx.axvspan(lo, hi, color=col, alpha=0.15, lw=0)
        ax[0].text((lo + hi) / 2, 1.02, lab, transform=ax[0].get_xaxis_transform(), ha="center", fontsize=7)
    ax[0].plot(t, e_base, color="#257de0", lw=1.5, label="ungated adaptation (U)")
    ax[0].plot(t, e_full, color="#f47230", lw=1.5, label="NeuroShift (full loop)")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("window error (log)")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[1].plot(t, risk, color="#6a4ce2", lw=1.2)
    ax[1].set_ylabel("detector risk")
    cats = ["none", "drift", "gain", "dropout", "noise", "remap", "bias", "unknown"]
    yy = [cats.index(c) if c in cats else len(cats) - 1 for c in full.attributed[: len(t)]]
    ax[2].scatter(t[: len(yy)], yy, s=6, color="#191919")
    ax[2].set_yticks(range(len(cats)), cats, fontsize=7)
    ax[2].set_ylabel("attributed")
    ax[2].set_xlabel("time (s)")
    fig.suptitle("Streaming demo on S5 (validation): detect, identify, correct, recall", x=0.01, ha="left", fontsize=10)
    fig.savefig(OUT / "demo_timeline.png", dpi=150, bbox_inches="tight")
    occ = [np.nanmean(e_full[lo:hi]) for lo, hi in ((30, 60), (120, 150))]
    occ_u = [np.nanmean(e_base[lo:hi]) for lo, hi in ((30, 60), (120, 150))]
    spans, prev = [], None
    for r in log:
        k = tuple(r["actions"])
        if k != prev:
            spans.append([r["t_s"], r["t_s"], list(k)])
            prev = k
        else:
            spans[-1][1] = r["t_s"]
    print("action spans (s):", "; ".join(f"{a}-{b} {'+'.join(k) or 'none'}" for a, b, k in spans))
    (OUT / "demo_spans.json").write_text(json.dumps(spans))
    print(
        f"mean window error during bias, 1st vs 2nd occurrence: NeuroShift {occ[0]:.2f} -> {occ[1]:.2f}; U {occ_u[0]:.2f} -> {occ_u[1]:.2f}"
    )


if __name__ == "__main__":
    main()
