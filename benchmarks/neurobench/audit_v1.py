"""Read-only re-derivation of V1 claims from stored artifacts, never raw neural data.

This is an audit of historical runs, not a V2 experiment. No decoder is trained and
no candidate or threshold is selected. H5's exact historical classifier is refitted
only to reproduce its stored leave-one-fold-out analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FINAL = "results/final/20261204T192257Z_h1_final"
DETECT = "results/phase3/detection/20261204T193822Z_detection"
ATTR = "results/phase4/attribution/20261204T194350Z_attribution"
COMPARE = "results/phase2/compare/20261204T190914Z_phase2_compare"
LEARN = "results/phase6/learning/20261204T200421Z_learning"


def read(repo: Path, path: str) -> Any:
    return json.loads((repo / path).read_text())


def weighted_r2(y: np.ndarray, p: np.ndarray) -> float:
    """For nonconstant axes, variance-weighted R² = 1 - total SSE / total SST."""
    y, p = y.astype(float), p.astype(float)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean(0)) ** 2))


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, text=True, capture_output=True).stdout.strip()


def audit(repo: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def close(name: str, actual: Any, expected: Any, atol: float = 1e-10) -> None:
        checks.append(
            {
                "name": name,
                "pass": bool(np.allclose(actual, expected, atol=atol, rtol=0, equal_nan=True)),
                "max_abs_difference": float(np.nanmax(np.abs(np.asarray(actual) - np.asarray(expected)))),
            }
        )

    rows = read(repo, FINAL + "/rows.json")
    cfg = read(repo, FINAL + "/config.json")
    ov = np.array(read(repo, FINAL + "/run.json")["out_var"])
    recomputed: dict[str, dict[str, float]] = {}
    with np.load(repo / FINAL / "arrays.npz") as arr:
        for r in rows:
            sid, method = r["session"], r["config"]
            key = f"{sid}/{method}"
            if key + "/pred" not in arr:
                continue  # few-shot predictions were not stored
            y = arr[f"{sid}/labels/kinematics"].astype(float)
            m = arr[f"{sid}/labels/eval_mask"]
            p = arr[key + "/pred"].astype(float)
            score = weighted_r2(y[m], p[m])
            recomputed.setdefault(method, {})[sid] = score
            close(key + "/r2", score, r["r2"], 1e-7)  # stored predictions and labels are float32
            cut = m & (np.arange(len(m)) >= round(cfg["evaluation"]["fewshot_scored_after_s"] / 0.02))
            close(key + "/r2_after_cut", weighted_r2(y[cut], p[cut]), r["r2_after_cut"], 1e-7)
            if "windows" in r:
                ew = np.full(len(arr[f"{sid}/bounds"]), np.nan)
                for i, (a, b) in enumerate(arr[f"{sid}/bounds"]):
                    mm = m[a:b]
                    if mm.mean() >= cfg["evaluation"]["window_min_eval_fraction"]:
                        ew[i] = np.mean((y[a:b][mm] - p[a:b][mm]) ** 2 / ov)
                close(key + "/window_error", ew, arr[key + "/window_error"], 2e-7)
                delta = ew - arr[f"{sid}/S_static/window_error"]
                close(key + "/harmful_windows", np.sum(delta > cfg["evaluation"]["harm_margin"]), r["harmful_windows"])
                close(key + "/updates", arr[key + "/accept"].sum(), r["updates"])
        for r in read(repo, FINAL + "/detection.json"):
            sid, target, score = r["session"], r["target"], r["score"]
            t, s = arr[f"{sid}/target/{target}"], arr[f"{sid}/score/{score}"]
            ok = np.isfinite(t)
            y = t[ok] > r["threshold"]
            close(f"{sid}/{target}/{score}/auroc", roc_auc_score(y, s[ok]), r["auroc"])
            close(f"{sid}/{target}/{score}/auprc", average_precision_score(y, s[ok]), r["auprc"])

    sessions = sorted(recomputed["S_static"], key=lambda s: int(s[1:]))
    static = np.array([recomputed["S_static"][s] for s in sessions])
    u = np.array([recomputed["U_ungated"][s] for s in sessions])
    # Exact historical bootstrap uses float64 rows, not quantised archived predictions.
    row_s = {r["session"]: r["r2"] for r in rows if r["config"] == "S_static"}
    row_u = {r["session"]: r["r2"] for r in rows if r["config"] == "U_ungated"}
    d = np.array([row_u[s] - row_s[s] for s in sessions])
    seeds = cfg["evaluation"]["seeds"]
    boot = (
        np.random.default_rng(seeds["bootstrap_seed"])
        .choice(d, size=(seeds["bootstrap_draws"], len(d)), replace=True)
        .mean(1)
    )
    ci = np.percentile(boot, [2.5, 97.5])
    k, n = int(np.sum(d > 0)), int(np.sum(d != 0))
    sign_p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n)
    stored = read(repo, FINAL + "/verdicts.json")["paired_U_vs_S"]
    close("paired/mean", d.mean(), stored["mean"])
    close("paired/bootstrap", ci, stored["bootstrap_ci95_mean"])
    close("paired/sign_p", sign_p, stored["sign_test_p_two_sided"])
    final = {
        "sessions": sessions,
        "static_mean_from_predictions": float(static.mean()),
        "u_mean_from_predictions": float(u.mean()),
        "gain_from_predictions": float((u - static).mean()),
        "gain_from_rows": float(d.mean()),
        "per_session_gain": dict(zip(sessions, d.tolist(), strict=True)),
        "bootstrap_ci95": ci.tolist(),
        "exact_sign_p_two_sided": sign_p,
        "worst_static": float(static.min()),
        "worst_u": float(u.min()),
        "method_means": {method: float(np.mean(list(per.values()))) for method, per in recomputed.items()},
        "harm_share": {
            method: sum(r["harmful_windows"] for r in rows if r["config"] == method)
            / sum(r["windows"] for r in rows if r["config"] == method)
            for method in ("U_ungated", "G_phase1_gate", "C4_consistency_tol0.0")
        },
    }

    movement: dict[str, Any] = {}
    dj = read(repo, DETECT + "/detection.json")
    with np.load(repo / DETECT / "windows.npz") as z:
        for group, ks in (("design", (1, 2, 3)), ("valid", (4, 5))):
            for k in ks:
                prefix = f"{group}_{k}"
                e, energy = z[prefix + "_e_s"], z[prefix + "_energy"]
                ok = np.isfinite(e) & np.isfinite(energy)
                rho = float(spearmanr(e[ok], energy[ok]).statistic)
                auc = float(roc_auc_score(e[ok] > 0.800638, energy[ok]))
                stored_key = f"{'design' if group == 'design' else 'validation'}/S{k}"
                close(prefix + "/spearman", rho, dj["single_features"][stored_key]["spearman_err_energy"])
                close(prefix + "/energy_auc", auc, dj["single_features"][stored_key]["E_abs"]["CEILING_true_energy"])
                movement[prefix] = {"spearman": rho, "true_energy_auroc": auc, "n": int(ok.sum())}
    root = read(repo, "results/phase2/root_cause/20261204T190547Z_root_cause/root_cause.json")
    # Phase 2 retains summary correlations, not its underlying error/energy arrays.
    movement["phase2_summary_only"] = {
        k: {
            "spearman": v["spearman_error_vs_target_energy"],
            "true_energy_auroc": v["auroc_error"]["target_energy_DIAGNOSTIC"],
        }
        for k, v in root["a4_a5_signals_and_error_definition"]["per_fold"].items()
    }

    aj = read(repo, ATTR + "/attribution.json")
    with np.load(repo / ATTR / "data.npz") as z:
        classes = np.array(aj["classes"])
        proba, y = z["proba_v"], z["yv"]
        p = classes[proba.argmax(1)].astype(object)
        p[proba.max(1) < aj["tau_unknown"]] = "unknown"
        known = np.isin(y, classes)
        unknown = ~known
        matrix = confusion_matrix(y[known], p[known], labels=aj["validation"]["confusion_known"]["labels"])
        attribution = {
            "known_macro_f1": float(f1_score(y[known], p[known], labels=classes, average="macro")),
            "known_rejected": float(np.mean(p[known] == "unknown")),
            "unseen_recall": float(np.mean(p[unknown] == "unknown")),
            "unseen_gain_fraction": float(np.mean(p[unknown] == "gain")),
            "unseen_n": int(unknown.sum()),
        }
        close("attribution/confusion", matrix, aj["validation"]["confusion_known"]["matrix"])
        close("attribution/f1", attribution["known_macro_f1"], aj["validation"]["macro_f1_known"])
        close("attribution/unknown", attribution["unseen_recall"], aj["validation"]["unseen_to_unknown_recall"])

    h5: dict[str, Any] = {}
    hj = read(repo, COMPARE + "/h5_utility.json")
    folds = ("f2", "f3", "f4", "f5")
    with np.load(repo / COMPARE / "utility_data.npz") as z:
        for fold in folds:
            x = np.concatenate([z[f + "_X"] for f in folds if f != fold])
            y = np.concatenate([z[f + "_U"] for f in folds if f != fold]) > 0
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(x, y)
            auc = float(roc_auc_score(z[fold + "_U"] > 0, model.predict_proba(z[fold + "_X"])[:, 1]))
            h5[fold] = {"auroc": auc, "n": len(z[fold + "_U"])}
            close(f"h5/{fold}", auc, hj["per_fold"][fold]["auroc"])
    h5["passes"] = sum(h5[f]["auroc"] > 0.60 for f in folds) >= 3

    lj = read(repo, LEARN + "/learning.json")
    memory = {
        s: {
            method: {metric: value - per["cold_U"][metric] for metric, value in scores.items()}
            for method, scores in per.items()
            if method not in ("split", "cold_U")
        }
        for s, per in lj["A_C"]["warm_start"].items()
        if "last_state" in per
    }
    recurring = {
        method: np.mean([[o["mean_window_error"] for o in r["occurrences"]] for r in rs], axis=0).tolist()
        for method, rs in lj["B"].items()
    }

    integrity = []
    for line in git(repo, "ls-tree", "-r", "v1-research-baseline", "--", "results").splitlines():
        meta, path = line.split("\t", 1)
        expected = meta.split()[2]
        actual = git(repo, "hash-object", "--", path)
        integrity.append({"path": path, "unchanged": actual == expected})
    checks.append({"name": "all_V1_results_unchanged", "pass": all(r["unchanged"] for r in integrity)})
    inputs = {}
    for directory in (FINAL, DETECT, ATTR, COMPARE, LEARN):
        for p in sorted((repo / directory).iterdir()):
            if p.is_file():
                inputs[str(p.relative_to(repo))] = hashlib.sha256(p.read_bytes()).hexdigest()
    provenance = []
    for directory, module in (
        (FINAL, "benchmarks/neurobench/final/evaluate.py"),
        (DETECT, "benchmarks/neurobench/phase3/detection.py"),
        (ATTR, "benchmarks/neurobench/phase4/attribution.py"),
        (LEARN, "benchmarks/neurobench/phase6/learning.py"),
    ):
        state = read(repo, directory + "/environment.json")["git"]
        present = (
            subprocess.run(
                ["git", "cat-file", "-e", f"{state['commit']}:{module}"], cwd=repo, capture_output=True
            ).returncode
            == 0
        )
        provenance.append({"run": directory, "recorded_git": state, "module": module, "module_at_commit": present})
    return {
        "scope": "Historical stored-artifact audit only; no raw H1 or private feedback loaded; no V2 experiments",
        "head": git(repo, "rev-parse", "HEAD"),
        "audit_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "audit_environment": {
            "python": sys.version,
            "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn")},
        },
        "v1_tag_object": git(repo, "rev-parse", "v1-research-baseline"),
        "v1_commit": git(repo, "rev-parse", "v1-research-baseline^{commit}"),
        "final": final,
        "movement_confound": movement,
        "attribution": attribution,
        "h5": h5,
        "memory_delta_vs_cold": memory,
        "recurring_mean_window_error": recurring,
        "input_sha256": inputs,
        "provenance": provenance,
        "checks": checks,
        "all_checks_pass": all(c["pass"] for c in checks),
        "v1_result_files_checked": len(integrity),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="New JSON file outside results/")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    output = args.out.resolve()
    if output.is_relative_to(repo / "results"):
        ap.error("audit output must not be written into V1 results/")
    result = audit(repo)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        json.dumps({"all_checks_pass": result["all_checks_pass"], "checks": len(result["checks"]), "out": str(output)})
    )
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
