"""Recompute Gate 1 metrics, descriptive uncertainty and tables from recorded predictions only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neuroshift.telemetry.record import git_state, new_run_dir, write_json


def metric(y: np.ndarray, p: np.ndarray, m: np.ndarray) -> float:
    yy = y[m]
    pp = p[m]
    return float(1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean(0)) ** 2))


def bootstrap(
    y: np.ndarray, p: np.ndarray, u: np.ndarray, m: np.ndarray, block: int, draws: int = 10000
) -> dict[str, Any]:
    """Paired moving blocks on full time, preserving masking, with final block truncated."""
    n = len(y)
    block = min(block, n)
    count = int(np.ceil(n / block))
    last = n - (count - 1) * block
    values = np.c_[m, m[:, None] * y, m[:, None] * y * y, m * np.sum((y - p) ** 2, 1), m * np.sum((y - u) ** 2, 1)]
    prefix = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    rng = np.random.default_rng(0)
    starts = rng.integers(0, n - block + 1, size=(draws, count))
    sums = np.zeros((draws, values.shape[1]))
    for k in range(count):
        length = last if k == count - 1 else block
        sums += prefix[starts[:, k] + length] - prefix[starts[:, k]]
    d = y.shape[1]
    cnt = sums[:, 0]
    den = sums[:, 1 + d : 1 + 2 * d].sum(1) - (sums[:, 1 : 1 + d] ** 2).sum(1) / np.maximum(cnt, 1)
    ok = (cnt > 1) & (den > 0)
    r = 1 - sums[ok, -2] / den[ok]
    delta = (sums[ok, -1] - sums[ok, -2]) / den[ok]
    return {
        "block_s": block * 0.02,
        "r2_ci95": np.percentile(r, [2.5, 97.5]).tolist(),
        "delta_U_ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
        "valid_draws": int(ok.sum()),
    }


def enriched(row: dict[str, Any], z: Any) -> dict[str, Any]:
    result = dict(row)
    if row["status"] != "ok":
        return result
    key = f"{row['mode']}/{row['label_budget_s']}/{row['method']}"
    y = z["labels"]
    p = z[key].astype(float)
    u = z[f"{row['mode']}/{row['label_budget_s']}/U"].astype(float)
    m = z["eligible"].copy()
    if row["mode"] == "prefix":
        m &= np.arange(len(m)) >= 3000
    r = metric(y, p, m)
    if abs(r - row["r2"]) > 2e-7:
        raise AssertionError(("recorded metric mismatch", row, r))
    result["r2"] = r
    result["delta_r2_U"] = r - metric(y, u, m)
    yy = y[m]
    pp = p[m]
    sst = np.sum((yy - yy.mean(0)) ** 2, 0)
    result["axis_r2"] = (1 - np.sum((yy - pp) ** 2, 0) / sst).tolist()
    result["axis_rmse"] = np.sqrt(np.mean((yy - pp) ** 2, 0)).tolist()
    var = z["out_var"]
    result["normalised_mse"] = float(np.mean((yy - pp) ** 2 / var))
    result["prediction_sd_over_target_sd"] = (pp.std(0) / np.maximum(yy.std(0), 1e-12)).tolist()
    result["prediction_bias_in_target_sd"] = ((pp.mean(0) - yy.mean(0)) / np.maximum(yy.std(0), 1e-12)).tolist()
    rest = np.all(np.abs(y) < 1e-3, axis=1)
    for name, subset in [("rest", rest), ("movement", ~rest)]:
        selected = m & subset
        result[name + "_bins"] = int(selected.sum())
        result[name + "_normalised_mse"] = (
            float(np.mean((y[selected] - p[selected]) ** 2 / var)) if selected.any() else None
        )
    errors = []
    excess = []
    first = (np.arange(len(m)) < 1500) & m
    result["first30s_normalised_mse"] = float(np.mean((y[first] - p[first]) ** 2 / var)) if first.any() else None
    for a in range(0, len(y), 50):
        b = min(a + 50, len(y))
        mask = m[a:b]
        if mask.mean() < 0.5:
            continue
        error = float(np.mean((y[a:b][mask] - p[a:b][mask]) ** 2 / var))
        base = float(np.mean((y[a:b][mask] - u[a:b][mask]) ** 2 / var))
        errors.append(error)
        excess.append(error - base)
    ex = np.array(excess)
    result["evaluable_windows"] = len(excess)
    result["harmful_window_fraction_U"] = float(np.mean(ex > 0.02))
    result["worst_window_excess_U"] = float(ex.max())
    result["bootstrap"] = [bootstrap(y, p, u, m, round(seconds / 0.02)) for seconds in (10, 30, 60)]
    result["actual_target_labels"] = (
        "none"
        if not row["method"].startswith(("privileged_", "fewshot_"))
        else (
            "future training folds, noncausal diagnostic"
            if row["mode"] == "CV"
            else f"first {row['label_budget_s']} seconds only"
        )
    )
    own = {
        "privileged_affine": "ridge_static",
        "privileged_rotation": "latent_PCA10_static",
        "privileged_readout": "ridge_static",
        "privileged_representation": "reduced_rank_static",
        "privileged_kalman": "kalman_static",
    }.get(row["method"])
    if own:
        result["delta_own_source_model"] = r - metric(
            y, z[f"{row['mode']}/{row['label_budget_s']}/{own}"].astype(float), m
        )
    return result


def table(rows: list[dict[str, Any]], mode: str, budget: int, role: str) -> str:
    subset = [r for r in rows if r["mode"] == mode and r["label_budget_s"] == budget and r["role"] == role]
    sessions = ["S3"] if role == "design" else ["S4", "S5"]
    methods = list(dict.fromkeys(r["method"] for r in subset))
    by = {(r["method"], r["session"]): r for r in subset}
    headers = ["Method"] + [f"{s} R² / ΔU / 95% paired Δ interval" for s in sessions]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for method in methods:
        cells = []
        for sid in sessions:
            r = by[method, sid]
            if r["status"] != "ok":
                cells.append("unavailable: " + str(r["reason"]))
                continue
            ci = r["bootstrap"][1]["delta_U_ci95"]
            cells.append(f"{r['r2']:.4f} / {r['delta_r2_U']:+.4f} / [{ci[0]:+.4f}, {ci[1]:+.4f}]")
        lines.append("| " + method + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build(run: Path, out: Path) -> None:
    start = time.process_time()
    cfg = json.loads((run / "config.json").read_text())
    raw = json.loads((run / "rows.json").read_text())
    rows = []
    for sid in ("S3", "S4", "S5"):
        with np.load(run / f"{sid}_predictions.npz") as z:
            for row in raw:
                if row["session"] == sid:
                    rows.append(enriched(row, z))
    write_json(out / "metrics.json", rows)
    fields = [
        "session",
        "role",
        "mode",
        "label_budget_s",
        "method",
        "status",
        "reason",
        "actual_target_labels",
        "n_eval",
        "r2",
        "delta_r2_U",
        "normalised_mse",
        "harmful_window_fraction_U",
        "worst_window_excess_U",
        "first30s_normalised_mse",
        "rest_bins",
        "rest_normalised_mse",
        "movement_bins",
        "movement_normalised_mse",
        "delta_own_source_model",
    ]
    with (out / "headroom.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    fits = json.loads((run / "fits.json").read_text())
    convergence: list[dict[str, Any]] = []
    for f in fits:
        if f["family"] == "rotation" and f.get("fit"):
            convergence.extend(
                {
                    "session": f["session"],
                    "mode": f["mode"],
                    "fold_or_budget": f.get("outer_fold", f.get("label_budget_s")),
                    **x,
                }
                for x in f["fit"]["fits"]
            )
    write_json(out / "rotation_convergence.json", convergence)
    conditions: list[dict[str, Any]] = []
    for mode, budget in [("CV", 0), ("prefix", 10), ("prefix", 30), ("prefix", 60)]:
        group = {
            r["session"]: r
            for r in rows
            if r["mode"] == mode
            and r["label_budget_s"] == budget
            and r["method"] == "privileged_readout"
            and r["session"] in ("S4", "S5")
        }
        c0 = all(group[s]["status"] == "ok" and group[s]["delta_r2_U"] >= 0.02 for s in ("S4", "S5"))
        ratios = {}
        for fam in ("affine", "rotation"):
            values = []
            for sid in ("S4", "S5"):
                r = next(
                    r
                    for r in rows
                    if r["mode"] == mode
                    and r["label_budget_s"] == budget
                    and r["method"] == "privileged_" + fam
                    and r["session"] == sid
                )
                gain = group[sid].get("delta_r2_U", 0)
                values.append(r.get("delta_r2_U", 0) / gain if gain > 0 and r["status"] == "ok" else None)
            ratios[fam] = {
                "S4": values[0],
                "S5": values[1],
                "C1_half_readout_gain_in_both": None
                if any(v is None for v in values)
                else all(v is not None and v >= 0.5 for v in values),
                "interpretation": "not evaluable without positive readout headroom in both sessions"
                if any(v is None for v in values)
                else "finite-class ratio",
            }
        conditions.append({"mode": mode, "budget": budget, "C0_readout_threshold_both_sessions": c0, "C1": ratios})
    write_json(out / "criteria.json", conditions)
    stability: list[dict[str, Any]] = []
    for path in sorted(run.glob("*model.npz")) + sorted(run.glob("source_*.npz")):
        if "kalman" not in path.name and not path.name.startswith("source_"):
            continue
        with np.load(path) as params:
            prefix = "kalman_" if path.name.startswith("source_") else ""
            if prefix + "a" not in params.files:
                continue
            a = params[prefix + "a"]
            h = params[prefix + "h"]
            k = params[prefix + "gain"]
            transition = (np.eye(len(a)) - k @ h.T) @ a.T
            stability.append(
                {
                    "file": path.name,
                    "state_radius": float(np.max(np.abs(np.linalg.eigvals(a)))),
                    "filter_radius": float(np.max(np.abs(np.linalg.eigvals(transition)))),
                }
            )
    write_json(
        out / "model_diagnostics.json",
        {
            "kalman_stability": stability,
            "all_saved_filters_spectral_radius_below_one": all(r["filter_radius"] < 1 for r in stability),
            "note": "A stable filter can still predict intention poorly under an incorrect observation model or shift; stability is not behavioral validity.",
        },
    )
    # Prespecified source-only choices were made on S3, not from these two assessment outcomes.
    assessment = [
        r for r in rows if r["role"] == "retrospective_assessment" and r["mode"] == "CV" and r["status"] == "ok"
    ]
    methods = list(dict.fromkeys(r["method"] for r in assessment))
    means = {
        method: float(np.mean([r["delta_r2_U"] for r in assessment if r["method"] == method])) for method in methods
    }
    best = max(means, key=lambda method: means[method])
    write_json(
        out / "mechanism_summary.json",
        {"mean_delta_U": means, "largest_observed_finite_comparison": best, "confirmation": False},
    )
    f0 = json.loads((run / "f0.json").read_text())
    tests = ET.parse(run / "f0_tests.xml").getroot()
    test_count = sum(int(s.attrib.get("tests", "0")) for s in tests.iter("testsuite"))
    resource_records = {p.parent.name: json.loads(p.read_text()) for p in run.parent.glob("*/resources.json")}
    total_cpu = sum(r["cpu_seconds"] for r in resource_records.values())
    text = [
        "# NeuroShift Gate 1 report",
        "",
        f"Raw execution: `{run.relative_to(run.parents[3])}`. Research code `{json.loads((run / 'environment.json').read_text())['git']['commit']}`. The approved model classes and data manifest were committed before execution.",
        "",
        "## Scope and interpretation",
        "",
        "These are real, open-loop H1 held-in recordings. S3 is design data; S4/S5 were already examined in V1 and remain retrospective development assessments. Results do not constitute independent participant-level validation or a FALCON submission. Privileged CV uses future calibration labels and is noncausal as a method; labelled-prefix results are scored only after the common 60-second cut. Source-only methods use no target labels. The displayed intervals are descriptive within-session moving-block bootstrap intervals, not population confidence guarantees.",
        "",
        f"The complete comparison contains {len(rows)} session/method/evaluation rows, of which {sum(r['status'] != 'ok' for r in rows)} are explicitly unavailable. The expanded experiment contains {len(fits)} outer/prefix calibration cells. No unavailable cell is replaced by an unregistered fit.",
        "",
        "## Retrospective five-block headroom",
        "",
        table(rows, "CV", 0, "retrospective_assessment"),
        "",
    ]
    for budget in (10, 30, 60):
        text += [
            f"## Labelled prefix {budget} seconds",
            "",
            "All methods below are scored after the same 60-second cut. The budget is available calibration time, not labels consumed by source-only baselines.",
            "",
            table(rows, "prefix", budget, "retrospective_assessment"),
            "",
        ]
    text += ["## Design results", "", table(rows, "CV", 0, "design"), ""]
    for budget in (10, 30, 60):
        text += [f"### Design prefix {budget} seconds", "", table(rows, "prefix", budget, "design"), ""]
    text += ["## Criteria and mechanism attribution", ""]
    for c in conditions:
        text.append(
            f"- {c['mode']} / {c['budget']} seconds: C0 readout improvement at least 0.02 in both sessions = **{c['C0_readout_threshold_both_sessions']}**. C1 affine = {c['C1']['affine']['C1_half_readout_gain_in_both']}; C1 rotation = {c['C1']['rotation']['C1_half_readout_gain_in_both']}."
        )
    text += [
        "",
        f"The largest observed mean ΔU among this finite CV comparison is `{best}` ({means[best]:+.4f}). This is a descriptive comparison for choosing a Gate 2 hypothesis, not a newly confirmed winner. Consult `criteria.json` for per-session headroom fractions and `metrics.json` for each method's gain over its own source model. A latent representation's baseline gain must not be attributed to its rotation step.",
        "",
        "The static affine and rotation classes operate in fixed source coordinates, preventing target evaluation-fold statistics from entering offline calibration. They do not contain all trajectories of time-varying U. An unsuccessful class therefore does not establish a universal ceiling. Reduced-rank controls test a linear supervised representation; they do not rule out richer nonlinear representations. The Kalman model is a causal, linear, fixed-dimensional state-space comparison, not a test of every possible neural-dynamics decoder.",
        "",
        "## Uncertainty, harm and operational limits",
        "",
        "The main tables use paired 30-second blocks and 10,000 seeded draws. `metrics.json` also contains 10- and 60-second block sensitivity, per-axis R² and RMSE, first-30-second loss where scoreable, movement/rest losses, harmful-window fractions and worst excess error. All methods are compared against U on matching bins. Equal-axis training-variance MSE is different from FALCON variance-weighted R². Source mean/variance, masks and exact predictions are saved. No near-rest relative-error denominator is used.",
        "",
        "The 10-second prefix has no trainable inner calibration fold after a 10-second embargo. Its privileged cells are unavailable under the protocol; fixed-setting few-shot comparators still run. Other unavailable cells also retain their fit counts and reasons. A small labelled prefix with a high-dimensional readout is heavily prior-dependent.",
        "",
        f"Rotation optimisation records {len(convergence)} final starts; {sum(not c['success'] for c in convergence)} did not satisfy the optimiser's convergence criterion. These fits are retained and their finite predictions reported. No claim of a globally optimal rotation or a certified rotational upper bound is made.",
        "",
        "## Failure diagnosis",
        "",
        "The reduced-rank and fixed-latent source controls selected the largest permitted regularisation value on S3. The registered grid did not establish a strong source baseline for those classes; its boundary optimum is a limitation, not proof that representations cannot help. The registered grid is not widened after assessment.",
        "",
        "Kalman errors are large. Saved state/filter eigenvalues and prediction bias/scale diagnostics are retained in model_diagnostics.json and metrics.json. The independent scalar Riccati test checks the gain algebra, and component causality tests check future isolation. Numerical stability alone cannot certify the neural observation model, temporal assumptions or behavioral interpretation. These negative comparisons reject only this fixed state-space formulation and calibration regime.",
        "",
        "The unchanged source decoder is often selected instead of an overfitted recalibration. The privileged finite classes are not nested around the full time-varying U trajectory. Failure to beat U therefore leaves recoverable headroom unresolved, especially because the separately prespecified source output-gain baseline does improve on U. C0 fails under its operational rule; a headroom-oracle failure is not an information-theoretic ceiling.",
        "",
        "## Output gain and the audit findings",
        "",
        "Historical V1 output-gain gains of about +0.039 and +0.048 R² remain familiar assessment-informed evidence. Their training folds and tail scoring differ from this study. The new `output_gain_U` baseline uses source-only, session-out gain training and appears in every matching-bin table; historical numbers are not calibration targets or independent validation. Gain can amplify errors under shift, so an offline benefit does not supply its own verification signal.",
        "",
        "Noncausal retrieval, overwritten recalled bias and the exact release boundary are investigated using retained synthetic engineering tests, not new memory experiments. The coordinate-consistent supervised comparator fixes a representation error without altering V1 results. The separate mathematical analysis distinguishes these implementation failures from identifiability limits.",
        "",
        "## F0 and information requirements",
        "",
        f"The real-recording F0 check passes = **{f0['all_checks_pass']}** across {len(f0['checks'])} session/channel partitions. The committed synthetic test suite reports {test_count} tests. Neural scores are invariant to output-only candidate changes and prior predictions are invariant to later observations. The mathematical analysis supplies exact counterexamples for rotational/signed dynamics ambiguity and rank-deficient stable anchors, and sufficient-rank affine feedback examples.",
        "",
        "No candidate-utility correlation, error AUROC, acceptance policy or feedback learning curve was evaluated. Those would be F1/F2/F3 or later feedback experiments. A high neural likelihood is not evidence that human intention has been interpreted correctly. Additional information is needed whenever the permitted observation model leaves competing intentions indistinguishable. Under stated model assumptions, stable full-rank anchors or sufficiently informative semantic feedback can remove the ambiguity.",
        "",
        "## Reproducibility and failures",
        "",
        f"The interrupted first run is preserved alongside the replacement run. Its omitted unchanged-source readout candidate was an implementation error; it was corrected before a new run without adding a family or tuning on assessment outcomes. Total recorded raw-experiment CPU is {total_cpu:.3f} seconds. Analysis CPU is recorded separately in `analysis_resources.json`; the configured overall ceiling is {cfg['budget']['cpu_seconds']} CPU seconds. All raw run resource records and the one-GB artifact cap are retained.",
        "",
        "The read log contains only the allowlisted held-in files. Code, configuration hashes, full package freeze, input hashes, fitted models, optimizer statuses, predictions and calibration selections are stored. Every successful, unavailable and superseded comparison remains visible. No V1 artifact, baseline tag or historical attribution was changed.",
        "",
        "## Gate 2 review",
        "",
        "Gate 2 must select one justified mechanism from the per-session tables and keep a stronger fixed-decoder comparator. The accompanying recommendation specifies the mathematical update, identifying assumptions and a falsifiable pilot. It remains a proposal: no Gate 2 implementation or experiment is authorised by these results.",
    ]
    text += [
        "",
        "## Gain benefit and harm on the same bins",
        "",
        "| Session | Whole-session ΔR² | Harmful windows relative to U | Worst normalised window excess |",
        "|---|---|---|---|",
    ]
    for sid in ("S4", "S5"):
        gain = next(r for r in assessment if r["session"] == sid and r["method"] == "output_gain_U")
        text.append(
            f"| {sid} | {gain['delta_r2_U']:+.6f} | {100 * gain['harmful_window_fraction_U']:.2f}% | {gain['worst_window_excess_U']:.6f} |"
        )
    text += [
        "",
        "Positive aggregate gain does not establish safe correction. S4's ten-second-block sensitivity interval includes zero even when the primary longer-block interval is positive. These are dependent observations from familiar sessions.",
        "",
        (Path(__file__).resolve().parents[3] / "docs/V2_GATE2_RECOMMENDATION.md").read_text(),
    ]
    (out / "REPORT.md").write_text("\n".join(text) + "\n")
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    groups = [
        ["U", "output_gain_U", "privileged_affine", "privileged_readout", "privileged_rotation"],
        [
            "latent_PCA10_U",
            "reduced_rank_static",
            "kalman_static",
            "kalman_U",
            "privileged_representation",
            "privileged_kalman",
        ],
    ]
    for group_index, chosen in enumerate(groups):
        for i, sid in enumerate(("S4", "S5")):
            rr = [next(r for r in assessment if r["session"] == sid and r["method"] == m) for m in chosen]
            axes = ax[group_index, i]
            axes.barh(
                np.arange(len(chosen)),
                [r["r2"] for r in rr],
                color=["#d38b29" if m.startswith("privileged") else "#345775" for m in chosen],
            )
            axes.set_yticks(np.arange(len(chosen)), chosen)
            axes.set_title(sid + (" comparisons" if group_index == 0 else " failed controls, full scale"))
            axes.set_xlabel("Variance-weighted R²")
            axes.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Real open-loop H1, familiar assessment sessions\nBlue: source-only training; orange: privileged target-label CV"
    )
    fig.tight_layout()
    fig.savefig(out / "headroom.png", dpi=160)
    plt.close(fig)
    write_json(
        out / "analysis_resources.json",
        {
            "cpu_seconds": time.process_time() - start,
            "raw_run_cpu_seconds": total_cpu,
            "total_so_far_cpu_seconds": time.process_time() - start + total_cpu,
            "max_cpu_seconds": cfg["budget"]["cpu_seconds"],
            "output_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
        },
    )
    hashes = {
        str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob("*") if p.is_file()
    }
    write_json(
        out / "provenance.json",
        {"input_run": str(run), "input_sha256": hashes, "analysis_git": git_state(Path(__file__).resolve().parents[3])},
    )
    print(
        json.dumps(
            {
                "rows": len(rows),
                "raw_cpu_seconds": total_cpu,
                "best_mean_CV_comparison": best,
                "mean_delta_U": means[best],
                "out": str(out),
            }
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[3]
    out = new_run_dir(repo / "results/v2/gate1_analysis", args.run.name + "_report")
    build(args.run.resolve(), out)


if __name__ == "__main__":
    main()
