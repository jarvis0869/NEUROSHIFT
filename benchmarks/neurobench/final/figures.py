"""Figures for the reserved evaluation, generated only from stored artifacts.

    python -m benchmarks.neurobench.final.figures results/final/<run_dir>

All seven sessions appear in every per-session figure. Colours: reference categorical palette
(dataviz skill), fixed order by method, never by rank.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

SESS = [f"S{i}" for i in range(6, 13)]
COLOR = {  # fixed categorical order: slot 1..7
    "S_static": "#257de0",
    "U_ungated": "#f47230",
    "G_phase1_gate": "#00b894",
    "C4_consistency_tol0.0": "#f2a600",
    "R_falcon_session_norm_noncausal": "#ee7fac",
    "R_reference_pooled": "#008a17",
    "fewshot": "#6a4ce2",
}
LABEL = {
    "S_static": "Static (S)",
    "U_ungated": "Ungated adaptation (U)",
    "G_phase1_gate": "Phase 1 gate (G)",
    "C4_consistency_tol0.0": "Consistency check (C4)",
    "R_falcon_session_norm_noncausal": "Session norm, non-causal (ref.)",
    "R_reference_pooled": "Pooled, label-informed (ref.)",
}
SCORE_COLOR = {"shift_diag": "#257de0", "disagreement": "#f47230", "jump": "#00b894"}
TEXT, GRID = "#191919", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.labelcolor": TEXT,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "lines.linewidth": 1.6,
    }
)


def load(d: Path):
    rows = json.loads((d / "rows.json").read_text())
    det = json.loads((d / "detection.json").read_text())
    arr = np.load(d / "arrays.npz")
    run = json.loads((d / "run.json").read_text())
    return rows, det, arr, run


def r2(rows, key="r2"):
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(r["config"], {})[r["session"]] = r[key]
    return out


def foot(fig, text, y: float = -0.02):
    fig.text(0.0, y, text, fontsize=7, color="#666666", ha="left", va="top")


def fig1(rows, out):
    v = r2(rows)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(SESS))
    off = {"S_static": -0.24, "U_ungated": -0.08, "G_phase1_gate": 0.08, "C4_consistency_tol0.0": 0.24}
    for m, o in off.items():
        ax.scatter(
            x + o,
            [v[m][s] for s in SESS],
            s=36,
            color=COLOR[m],
            label=LABEL[m],
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )
    for s_i, s in enumerate(SESS):
        ax.plot([s_i - 0.24, s_i - 0.08], [v["S_static"][s], v["U_ungated"][s]], color="#999999", lw=0.8, zorder=2)
    ax.set_xticks(x, SESS)
    ax.set_ylabel("R² (FALCON, variance-weighted)")
    ax.set_title("Static vs adaptive decoding on reserved sessions S6–S12", loc="left", fontsize=10)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    foot(
        fig,
        "Offline replay of open-loop FALCON H1 data. S6–S12: reserved set with documented prior exposure of a different\n"
        "(Phase 1) static decoder. Grey segments join S and U of the same session.",
        y=-0.1,
    )
    fig.savefig(out / "fig1_static_vs_adaptive.png")
    plt.close(fig)


def fig2(rows, verdicts, out):
    v = r2(rows)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(SESS))
    ms = ["U_ungated", "G_phase1_gate", "C4_consistency_tol0.0"]
    w = 0.26
    for i, m in enumerate(ms):
        g = [v[m][s] - v["S_static"][s] for s in SESS]
        ax.bar(x + (i - 1) * w, g, width=w - 0.03, color=COLOR[m], label=LABEL[m], zorder=3)
    ci = verdicts["paired_U_vs_S"]["bootstrap_ci95_mean"]
    mu = verdicts["paired_U_vs_S"]["mean"]
    ax.axhline(mu, color=COLOR["U_ungated"], lw=1, ls="--", zorder=2)
    ax.axhspan(ci[0], ci[1], color=COLOR["U_ungated"], alpha=0.12, zorder=1)
    ax.text(
        len(SESS) - 0.5,
        mu,
        f" U mean {mu:+.3f}\n 95% session-bootstrap CI [{ci[0]:.3f}, {ci[1]:.3f}]",
        fontsize=7,
        va="center",
        color=TEXT,
    )
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(x, SESS)
    ax.set_xlim(-0.6, len(SESS) + 1.6)
    ax.set_ylabel("ΔR² vs static")
    ax.set_title("Per-session adaptation gain", loc="left", fontsize=10)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.12), fontsize=8)
    fig.savefig(out / "fig2_per_session_gain.png")
    plt.close(fig)


def fig3(arr, out, t0_s: float = 40.0, dur_s: float = 15.0):
    """Fixed excerpt (40-55 s) of the same axis for every session: no session or segment chosen by result.

    The axis is the one with the highest pooled kinematic variance (a property of the labels, not of
    any decoder result).
    """
    axis_idx = int(np.argmax(np.concatenate([arr[f"{s}/labels/kinematics"] for s in SESS]).var(axis=0)))
    fig, axes = plt.subplots(len(SESS), 1, figsize=(7, 1.15 * len(SESS)), sharex=True)
    a, b = int(t0_s / 0.02), int((t0_s + dur_s) / 0.02)
    for ax, s in zip(axes, SESS, strict=True):
        n = len(arr[f"{s}/labels/kinematics"])
        aa, bb = min(a, max(0, n - 1)), min(b, n)  # streams shorter than 55 s (synthetic tests only)
        tt = np.arange(aa, bb) * 0.02
        y = arr[f"{s}/labels/kinematics"][aa:bb, axis_idx]
        ax.plot(tt, y, color="#191919", lw=1.4, label="Observed")
        ax.plot(
            tt, arr[f"{s}/S_static/pred"][aa:bb, axis_idx], color=COLOR["S_static"], lw=1.2, label=LABEL["S_static"]
        )
        ax.plot(
            tt, arr[f"{s}/U_ungated/pred"][aa:bb, axis_idx], color=COLOR["U_ungated"], lw=1.2, label=LABEL["U_ungated"]
        )
        ax.set_ylabel(s, rotation=0, labelpad=14, fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_title(
        f"Observed vs decoded velocity, axis {axis_idx} (highest-variance axis), {t0_s:.0f}–{t0_s + dur_s:.0f} s of every session",
        loc="left",
        fontsize=10,
    )
    axes[0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.25), fontsize=8)
    axes[-1].set_xlabel("time in held-out calibration stream (s)")
    fig.savefig(out / "fig3_trajectories.png")
    plt.close(fig)


def fig4(arr, out, smooth_w: int = 5):
    fig, axes = plt.subplots(len(SESS), 1, figsize=(7, 1.2 * len(SESS)), sharex=True)
    k = np.ones(smooth_w) / smooth_w
    for ax, s in zip(axes, SESS, strict=True):
        n = len(arr[f"{s}/bounds"])
        t = np.arange(n)
        for m in ("S_static", "U_ungated", "G_phase1_gate"):
            e = np.nan_to_num(arr[f"{s}/{m}/window_error"], nan=np.nanmean(arr[f"{s}/{m}/window_error"]))
            ax.plot(t, np.convolve(e, k, mode="same"), color=COLOR[m], lw=1.1, label=LABEL[m])
        acc = np.flatnonzero(arr[f"{s}/G_phase1_gate/accept"])
        ax.plot(acc, np.zeros_like(acc), "|", color=COLOR["G_phase1_gate"], ms=6, label="G accepted update")
        ax.axvline(10, color="#999999", lw=0.8, ls=":")
        ax.set_ylabel(s, rotation=0, labelpad=14, fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_title(
        "Rolling window error (5 s mean, training-variance units) and adaptation events", loc="left", fontsize=10
    )
    axes[0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.25), fontsize=8)
    axes[-1].set_xlabel("time (s); dotted line: end of the 10 s observation period. U updates every window after it.")
    fig.savefig(out / "fig4_rolling_error_events.png")
    plt.close(fig)


def fig5(rows, out):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for m in ("S_static", "U_ungated", "G_phase1_gate", "C4_consistency_tol0.0"):
        rs = [r for r in rows if r["config"] == m]
        x = np.median([r["policy_ms_per_window_median"] for r in rs])
        y = np.mean([r["r2"] for r in rs])
        ax.scatter(x, y, s=50, color=COLOR[m], edgecolor="white", linewidth=1.5, zorder=3)
        dy = -12 if m == "G_phase1_gate" else 4
        ax.annotate(LABEL[m], (x, y), xytext=(6, dy), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlim(0.08, 30)
    ax.set_xlabel("policy compute per 1 s window, median (ms, log scale)")
    ax.set_ylabel("mean R² over S6–S12")
    ax.set_title("Decoding performance vs adaptation overhead", loc="left", fontsize=10)
    foot(
        fig, "Excludes per-bin decoding (median ≈ 21 µs, shared by all methods). Single-threaded Python on a cloud CPU."
    )
    fig.savefig(out / "fig5_performance_vs_compute.png")
    plt.close(fig)


def fig6(arr, det, out):
    fig, axes = plt.subplots(2, 2, figsize=(7, 6))
    for row, (tg, thrkey) in enumerate(
        (("window_error", "H1: Phase 1 error events"), ("correctable_error", "H1b (new): correctable error"))
    ):
        thr = next(r["threshold"] for r in det if r["target"] == tg)
        for sc in ("shift_diag", "disagreement", "jump"):
            ys, ss = [], []
            for s in SESS:
                t = arr[f"{s}/target/{tg}"]
                ok = np.isfinite(t)
                ys.append(t[ok] > thr)
                ss.append(arr[f"{s}/score/{sc}"][ok])
            y, sv = np.concatenate(ys), np.concatenate(ss)
            fpr, tpr, _ = roc_curve(y, sv)
            pr, rc, _ = precision_recall_curve(y, sv)
            mean_auc = np.mean([r["auroc"] for r in det if r["target"] == tg and r["score"] == sc])
            axes[row, 0].plot(fpr, tpr, color=SCORE_COLOR[sc], label=f"{sc} (mean per-session AUROC {mean_auc:.2f})")
            axes[row, 1].plot(rc, pr, color=SCORE_COLOR[sc], label=sc)
        axes[row, 0].plot([0, 1], [0, 1], color="#999999", lw=0.8, ls=":")
        axes[row, 1].axhline(y.mean(), color="#999999", lw=0.8, ls=":")
        axes[row, 0].set_title(f"{thrkey}: ROC", loc="left", fontsize=9)
        axes[row, 1].set_title(f"{thrkey}: precision–recall", loc="left", fontsize=9)
        axes[row, 0].set_xlabel("false positive rate")
        axes[row, 0].set_ylabel("true positive rate")
        axes[row, 1].set_xlabel("recall")
        axes[row, 1].set_ylabel("precision")
        axes[row, 0].legend(fontsize=7, loc="lower right")
    foot(
        fig,
        "Curves pool the windows of all seven sessions for display; verdicts use per-session AUROC. Dotted: chance.",
    )
    fig.tight_layout()
    fig.savefig(out / "fig6_detection_roc_pr.png")
    plt.close(fig)


def fig7(rows, out):
    va = r2(rows, "r2_after_cut")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for tag, ls in (("w", "-"), ("w+norm", "--")):
        xs, mu, lo, hi = [], [], [], []
        for b in (5, 10, 20, 30):
            v = [va[f"M_fewshot[{tag}]_{b}s"][s] for s in SESS]
            xs.append(b)
            mu.append(np.mean(v))
            lo.append(np.min(v))
            hi.append(np.max(v))
        ax.plot(xs, mu, ls, marker="o", ms=5, color=COLOR["fewshot"], label=f"Few-shot recalibration [{tag}] (mean)")
        if tag == "w":
            ax.fill_between(xs, lo, hi, color=COLOR["fewshot"], alpha=0.08)
    for m in ("S_static", "U_ungated"):
        mu = np.mean([va[m][s] for s in SESS])
        ax.axhline(mu, color=COLOR[m], lw=1.4, label=f"{LABEL[m]}, 0 labels")
    ax.set_xlabel("labelled seconds per session")
    ax.set_ylabel("R² after the first 30 s")
    ax.set_ylim(-0.4, 0.3)
    ax.set_title("Performance vs supervision budget (all methods scored on the same bins)", loc="left", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    foot(
        fig,
        "Shaded: min–max over sessions for weights-only few-shot. The weights+norm 5 s and 10 s session minima fall below the axis\n"
        "(see FINAL_REPORT.md for all values).",
    )
    fig.savefig(out / "fig7_supervision_budget.png")
    plt.close(fig)


def fig8(rows, out):
    v = r2(rows)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for m in ("U_ungated", "G_phase1_gate", "C4_consistency_tol0.0"):
        rs = {r["session"]: r for r in rows if r["config"] == m}
        x = [100 * rs[s]["harmful_windows"] / rs[s]["windows"] for s in SESS]
        y = [v[m][s] - v["S_static"][s] for s in SESS]
        ax.scatter(x, y, s=30, color=COLOR[m], edgecolor="white", linewidth=1, label=LABEL[m], zorder=3)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("harmful windows (% of scored windows; adaptive worse than static by > 0.02)")
    ax.set_ylabel("ΔR² vs static")
    ax.set_title("Adaptation benefit vs harm, one point per session", loc="left", fontsize=10)
    ax.legend(fontsize=7)
    fig.savefig(out / "fig8_benefit_vs_harm.png")
    plt.close(fig)


def main() -> None:
    d = Path(sys.argv[1])
    out = d / "figures"
    out.mkdir(exist_ok=True)
    rows, det, arr, _ = load(d)
    verdicts = json.loads((d / "verdicts.json").read_text())
    fig1(rows, out)
    fig2(rows, verdicts, out)
    fig3(arr, out)
    fig4(arr, out)
    fig5(rows, out)
    fig6(arr, det, out)
    fig7(rows, out)
    fig8(rows, out)
    print(out)


if __name__ == "__main__":
    main()
