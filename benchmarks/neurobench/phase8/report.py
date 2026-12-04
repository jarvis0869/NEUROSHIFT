"""results/PHASES3_7_REPORT.md and figures, generated only from stored Phase 3-7 runs.

python -m benchmarks.neurobench.phase8.report <det> <attr> <corr> <learn> <integ>
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.neurobench.final.figures import COLOR  # noqa: E402  (shared palette)

OUT = Path("results/phase8")
C_SEQ = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def j(p: Path, name: str):
    return json.loads((p / name).read_text())


def f(x, nd=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def detection(d: Path, L: list[str]) -> None:
    r = j(d, "detection.json")
    L += [
        "## Phase 3: detection",
        "",
        f"Run `{d.name}`. Validation = S4/S5 tails; learned detectors trained on design folds S1–S3.",
        "",
        "| Deployed decoder / target / features / model | design LOSO AUROC (S1, S2, S3) | validation AUROC S4, S5 | ECE S4, S5 | AUPRC S4, S5 (base) | FPR @ 80% TPR |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in r["learned"].items():
        dl = ", ".join(f(x, 2) for x in v["design_loso_auroc"].values())
        va = v["validation"]
        L.append(
            f"| {k} | {dl} | {f(va['4']['auroc'], 2)}, {f(va['5']['auroc'], 2)} | {f(va['4']['ece'], 2)}, {f(va['5']['ece'], 2)} | "
            f"{f(va['4']['auprc'], 2)}, {f(va['5']['auprc'], 2)} ({f(va['4']['base_rate'], 2)}) | {f(va['4']['fpr_at_tpr80'], 2)}, {f(va['5']['fpr_at_tpr80'], 2)} |"
        )
    L += [
        "",
        "Single features (validation, E_abs) and the label-informed ceiling:",
        "",
        "| Session | " + " | ".join(r["features"]) + " | ceiling: true energy |",
        "|---|" + "---|" * (len(r["features"]) + 1),
    ]
    for s, v in r["single_features"].items():
        if s.startswith("validation"):
            L.append(
                f"| {s} | "
                + " | ".join(f(v["E_abs"][n], 2) for n in r["features"])
                + f" | {f(v['E_abs']['CEILING_true_energy'], 2)} |"
            )
    fams = ["output_only", "ensemble_only", "latent_shift_only", "all_but_movement", "movement_only", "all"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = np.arange(len(fams))
    for i, sess in enumerate(("4", "5")):
        ax.bar(
            x + (i - 0.5) * 0.38,
            [r["learned"][f"static/E_abs/{fa}/logreg"]["validation"][sess]["auroc"] for fa in fams],
            width=0.34,
            color=C_SEQ[i],
            label=f"S{sess} (validation)",
        )
    ceil = np.mean(
        [v["E_abs"]["CEILING_true_energy"] for s, v in r["single_features"].items() if s.startswith("validation")]
    )
    ax.axhline(ceil, color="#191919", ls="--", lw=1)
    ax.text(len(fams) - 0.5, ceil, " label-informed ceiling", va="bottom", ha="right", fontsize=7)
    ax.axhline(0.5, color="#999999", lw=0.8, ls=":")
    ax.axhline(0.7, color="#999999", lw=0.8)
    ax.set_xticks(x, [s.replace("_", "\n") for s in fams], fontsize=7)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("AUROC for E_abs (static decoder)")
    ax.set_title("Detection: which information predicts decoding error", loc="left", fontsize=10)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 0.92))
    fig.savefig(OUT / "fig_p3_detection_families.png")
    plt.close(fig)


def attribution(d: Path, L: list[str]) -> None:
    r = j(d, "attribution.json")
    v = r["validation"]
    L += [
        "",
        "## Phase 4: identification",
        "",
        f"Run `{d.name}` (an earlier run with a window-selection bug is kept as `…194136Z`).",
        "",
        f"- Validation macro-F1 (known causes) {f(v['macro_f1_known'])}; top-label ECE {f(v['ece_top_label_known'])}; "
        f"{100 * v['unknown_rate_on_known']:.1f}% of known windows rejected as unknown.",
        f"- Unseen cause (crosstalk) flagged as unknown: {100 * v['unseen_to_unknown_recall']:.0f}%; assigned to gain: {100 * v['unseen_assigned_as']['gain']:.0f}%.",
        "- Per-class recall: " + ", ".join(f"{c} {f(x, 2)}" for c, x in v["per_class_recall"].items()),
        "- Natural, unperturbed windows: "
        + "; ".join(
            f"{s}: " + ", ".join(f"{c} {100 * x:.0f}%" for c, x in dd.items() if x > 0.005)
            for s, dd in r["natural_unperturbed_attribution"].items()
        ),
        "",
    ]
    labels = v["confusion_known"]["labels"]
    M = np.array(v["confusion_known"]["matrix"], dtype=float)
    rows = M.sum(1, keepdims=True)
    P = np.divide(M, rows, out=np.zeros_like(M), where=rows > 0)
    keep = rows[:, 0] > 0
    P, ylab = P[keep], [lb for lb, kk in zip(labels, keep, strict=True) if kk]
    fig, ax = plt.subplots(figsize=(5.4, 4))
    ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(ylab)), ylab)
    for i in range(P.shape[0]):
        for jj in range(P.shape[1]):
            if P[i, jj] > 0.005:
                ax.text(
                    jj,
                    i,
                    f"{P[i, jj]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if P[i, jj] > 0.6 else "#191919",
                )
    ax.grid(False)
    ax.set_xlabel("attributed cause")
    ax.set_ylabel("injected cause")
    ax.set_title("Identification on injected causes (validation, row-normalised)", loc="left", fontsize=10)
    fig.savefig(OUT / "fig_p4_attribution_confusion.png")
    plt.close(fig)


def correction(d: Path, L: list[str]) -> None:
    rows = j(d, "rows.json")
    L += [
        "",
        "## Phase 5: targeted correction (v3, validation-informed)",
        "",
        f"Run `{d.name}`. Earlier runs v1 `…194729Z`, v2 `…195107Z` kept.",
        "",
        "| Stream | policy | R² | event R² | stable R² | harmful windows vs U | helpful windows vs U | recovery latency s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    agg: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = "natural" if r["stream"] == "natural" else r["kind"]
        agg[(key, r["policy"])]["r"].append(r)
    for (key, pol), v in sorted(agg.items()):
        rs = v["r"]
        g = lambda kk: np.nanmean([x.get(kk, np.nan) for x in rs])  # noqa: E731
        L.append(
            f"| {key} | {pol} | {f(g('r2'))} | {f(g('r2_event'))} | {f(g('r2_stable'))} | {f(g('harmful_windows_vs_U'), 1)} | "
            f"{f(g('helpful_windows_vs_U'), 1)} | {f(g('recovery_latency_s'), 1)} |"
        )
    kinds = ["drift", "gain", "dropout", "noise", "remap", "bias", "crosstalk"]
    pols = ["U_ungated", "T_targeted", "O_oracle_cause", "U+gain"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(kinds))
    for i, p in enumerate(pols):
        vals = [np.mean([r["r2_event"] for r in agg[(kd, p)]["r"]]) if agg[(kd, p)]["r"] else np.nan for kd in kinds]
        ax.bar(x + (i - 1.5) * 0.2, np.clip(vals, -1.0, None), width=0.18, color=C_SEQ[i], label=p)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(x, kinds)
    ax.set_ylim(-1.05, 0.35)
    ax.set_ylabel("R² after onset (clipped at −1)")
    ax.set_title("Correction by injected cause (validation)", loc="left", fontsize=10)
    ax.legend(ncol=4, fontsize=7, loc="lower left")
    below = [
        (p_, kd, np.mean([r["r2_event"] for r in agg[(kd, p_)]["r"]]))
        for kd in kinds
        for p_ in pols
        if agg[(kd, p_)]["r"]
    ]
    below = [f"{p_} on {kd} {v:.2f}" for p_, kd, v in below if v < -1.0]
    fig.text(
        0,
        -0.03,
        "Below the axis: " + "; ".join(below) + ". Oracle not defined for crosstalk.",
        fontsize=7,
        color="#666666",
    )
    fig.savefig(OUT / "fig_p5_correction_by_cause.png")
    plt.close(fig)


def learning(d: Path, L: list[str]) -> None:
    r = j(d, "learning.json")
    L += [
        "",
        "## Phase 6: persistent learning",
        "",
        f"Run `{d.name}`.",
        "",
        "Warm start (decoder trained on S0; sessions in order):",
        "",
        "| Session | split | start | R² first 10 s | R² first 30 s | R² full |",
        "|---|---|---|---|---|---|",
    ]
    for s, v in r["A_C"]["warm_start"].items():
        for name, x in v.items():
            if name != "split":
                L.append(
                    f"| {s} | {v['split']} | {name} | {f(x['r2_first10s'])} | {f(x['r2_first30s'])} | {f(x['r2_full'])} |"
                )
    L += [
        "",
        "Retention (revisit S1 after S5): "
        + ", ".join(
            f"{k}: first-30 s {f(x['r2_first30s'])}"
            for k, x in r["A_C"]["retention_revisit_S1"].items()
            if isinstance(x, dict)
        ),
        "",
        "Recurring errors (mean window error per occurrence, lower is better):",
        "",
        "| Scenario / policy | occurrence 1 | 2 | 3 | event R² 1, 2, 3 |",
        "|---|---|---|---|---|",
    ]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, (k, runs) in enumerate(r["B"].items()):
        occ = np.array([[o["mean_window_error"] for o in run["occurrences"]] for run in runs]).mean(0)
        r2e = np.array([[o["r2_event"] for o in run["occurrences"]] for run in runs]).mean(0)
        L.append(f"| {k} | {f(occ[0])} | {f(occ[1])} | {f(occ[2])} | {', '.join(f(x) for x in r2e)} |")
        if k.startswith("bias/"):
            ax.plot(
                [1, 2, 3],
                occ,
                marker="o",
                color=C_SEQ[0] if "memoryless" in k else C_SEQ[1],
                label=k.replace("bias/", "same bias recurring: "),
            )
        if k.startswith("bias_unseen/"):
            ax.plot(
                [1, 2, 3],
                occ,
                marker="s",
                ls="--",
                color=C_SEQ[0] if "memoryless" in k else C_SEQ[1],
                label=k.replace("bias_unseen/", "different bias: "),
            )
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("occurrence")
    ax.set_ylabel("mean window error during event")
    ax.set_title("Learning from a recurring error (validation)", loc="left", fontsize=10)
    ax.legend(fontsize=7)
    fig.savefig(OUT / "fig_p6_recurring_error.png")
    plt.close(fig)


def integrated(d: Path, L: list[str]) -> None:
    rows = j(d, "rows.json")
    systems = [
        "1_static",
        "2_ungated_U",
        "3b_detection_only_abstain",
        "4_correction_no_memory",
        "5_full_neuroshift",
        "5g_full_plus_gain",
        "abl_no_hysteresis",
        "abl_no_bias_removal",
        "abl_no_noise_hold",
        "abl_no_dropout_fill",
        "abl_no_renorm",
    ]
    scen = ["natural", "drift", "gain", "dropout", "noise", "remap", "bias", "crosstalk", "recurring_bias"]
    T = np.full((len(systems), len(scen)), np.nan)
    for i, s in enumerate(systems):
        for jj, sc in enumerate(scen):
            sel = [r for r in rows if r["system"] == s and (r["scenario"] == sc or r.get("kind") == sc)]
            base = [r for r in rows if r["system"] == "2_ungated_U" and (r["scenario"] == sc or r.get("kind") == sc)]
            key = "r2" if sc == "natural" else "r2_event"
            if sel:
                T[i, jj] = np.mean([r[key] for r in sel]) - np.mean([r[key] for r in base])
    L += [
        "",
        "## Phase 7: integrated system and ablations",
        "",
        f"Run `{d.name}`. Cells: R² minus U's R² (natural: whole stream; others: after onset).",
        "",
        "| System | " + " | ".join(scen) + " |",
        "|---|" + "---|" * len(scen),
    ]
    for i, s in enumerate(systems):
        L.append(f"| {s} | " + " | ".join(f"{x:+.3f}" for x in T[i]) + " |")
    ref = [r["r2"] for r in rows if r["system"] == "R_falcon_session_norm_noncausal"]
    L += [
        "",
        f"Reference: FALCON-style per-file normalisation (non-causal) on natural streams, mean R² {np.mean(ref):.3f}.",
        "",
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    lim = 0.3
    ax.imshow(np.clip(T, -lim, lim), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(scen)), scen, rotation=30, ha="right")
    ax.set_yticks(range(len(systems)), systems)
    for i in range(T.shape[0]):
        for jj in range(T.shape[1]):
            ax.text(
                jj,
                i,
                f"{T[i, jj]:+.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if abs(T[i, jj]) > 0.2 else "#191919",
            )
    ax.grid(False)
    ax.set_title("ΔR² vs ungated adaptation (blue better, red worse; colour clipped at ±0.3)", loc="left", fontsize=10)
    fig.savefig(OUT / "fig_p7_ablation_heatmap.png")
    plt.close(fig)


def main() -> None:
    det, att, cor, lea, itg = (Path(a) for a in sys.argv[1:6])
    OUT.mkdir(parents=True, exist_ok=True)
    L = [
        "# Phases 3–7 report (development and validation data, FALCON H1 held-in)",
        "",
        "Generated by `benchmarks/neurobench/phase8/report.py` from stored runs. Validation = S4/S5 tails (bins ≥ 5,000), never used in Phase 2. "
        "Phase 5 v3 and everything after it are validation-informed (see `docs/RESEARCH_LOG.md`). Synthetic perturbations of real recordings are "
        "reported separately from natural data. S6–S12 were not used.",
        "",
    ]
    detection(det, L)
    attribution(att, L)
    correction(cor, L)
    learning(lea, L)
    integrated(itg, L)
    L += ["## Figures", ""] + [f"![{p.stem}](phase8/{p.name})" for p in sorted(OUT.glob("*.png"))] + [""]
    Path("results/PHASES3_7_REPORT.md").write_text("\n".join(L))
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
