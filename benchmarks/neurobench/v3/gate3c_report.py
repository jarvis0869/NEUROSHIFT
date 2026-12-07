"""Artifact-only independent reconstruction and prespecified development verdicts."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

ROOT = Path(__file__).resolve().parents[3]


def contrast(a: dict[str, Any], b: dict[str, Any]) -> dict:
    differences: list[float] = []
    for key in sorted(a.keys() & b.keys()):
        left, right = a[key], b[key]
        if left is not None and right is not None and np.isfinite(left) and np.isfinite(right):
            differences.append(float(left) - float(right))
    values = np.asarray(differences, dtype=np.float64)
    if len(values) < 2:
        return dict(status="unevaluable", pairs=len(values), mean=None, ci=None, passes=False)
    rng = np.random.default_rng(0)
    boot = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    return dict(
        status="evaluated",
        pairs=len(values),
        mean=float(values.mean()),
        ci=ci,
        passes=ci[0] > 0,
        worst=float(values.min()),
        negative_pairs=int((values < 0).sum()),
    )


def average_by_date(rows: list[dict], memory: str, schedule: str, value: Any) -> dict:
    groups: dict[str, list[float]] = {}
    for r in rows:
        if r["memory"] != memory or r["schedule"] != schedule:
            continue
        v = value(r)
        if v is not None and np.isfinite(v):
            groups.setdefault(r["date"], []).append(float(v))
    return {k: float(np.mean(v)) for k, v in groups.items()}


def area(row: dict, information: bool = False) -> float | None:
    curve = row["curves"]
    if len(curve) < 21 or any(v is None for v in curve):
        return None
    if information:
        cost = np.asarray(row["payload_curve"])
        if len(cost) < 21:
            return None
        values = [curve[int(np.flatnonzero(cost <= limit)[-1])] for limit in range(2, 41, 2)]
    else:
        values = curve[1:21]
    return float(np.mean(values))


def reconstruct(stats: Any, theta: np.ndarray, mask: np.ndarray) -> float | None:
    if not mask.any():
        return None
    xx, xy, yy = stats["xx"][mask].sum(0), stats["xy"][mask].sum(0), stats["yy"][mask].sum(0)
    count = int(stats["count"][mask].sum())
    denominator = yy - stats["sum_y"][mask].sum(0) ** 2 / max(count, 1)
    if count < 2 or (denominator <= 1e-10).any():
        return None
    # Independent per-axis quadratic, without calling runtime scoring.
    sse = np.array([theta[:, j] @ xx @ theta[:, j] - 2 * theta[:, j] @ xy[:, j] + yy[j] for j in range(2)])
    return float(np.mean((denominator - sse) / denominator))


def sample_matches(sample: dict) -> bool:
    # JSON loses trailing dimensions for an empty sampled trial.
    phi = np.asarray(sample["phi"], dtype=float).reshape(-1, 3)
    y = np.asarray(sample["y"], dtype=float).reshape(-1, 2)
    theta = np.asarray(sample["theta"], dtype=float)
    return bool(np.allclose(np.sum((phi @ theta - y) ** 2, axis=0), sample["squared_error"], atol=1e-10))


def analyse(run: Path, out: Path) -> dict:
    run = run.resolve()
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        raise ValueError("cannot promote an incomplete development run")
    rows = json.loads((run / "rows.json").read_text())
    diag = json.loads((run / "diagnostics.json").read_text())
    events = json.loads((run / "events.json").read_text())
    eligible10 = {
        r["date"]
        for r in rows
        if r["memory"] == "selective" and r["schedule"] == "fixed" and r.get("score_10") is not None
    }
    checks = []
    loaded = {}
    max_error = 0.0
    for r in rows:
        date = r["date"]
        if date not in loaded:
            loaded[date] = np.load(run / (date + "_trial_stats.npz"))
        s = loaded[date]
        if "coefficients" not in r:
            continue
        theta = np.array(r["coefficients"])
        mask = np.arange(len(s["ids"])) >= 100
        for k, t in enumerate(theta):
            value = reconstruct(s, t, mask)
            stored = r["curves"][k]
            ok = (value is None and stored is None) or (
                value is not None and stored is not None and abs(value - stored) < 1e-9
            )
            checks.append(ok)
            if value is not None and stored is not None:
                max_error = max(max_error, abs(value - stored))
    for d in diag:
        for sample in d["samples"]:
            checks.append(sample_matches(sample))
    corrected = average_by_date(rows, "selective", "fixed", lambda r: (r.get("score_10") or {}).get("r2"))
    baselines = {}
    for name in (
        "no_recalibration",
        "previous_block_mean",
        "pri_t_causal_geometry",
        "first_block_supervised_privileged",
    ):
        baselines[name] = average_by_date(rows, "selective", "fixed", lambda r, name=name: r["baseline"][name])
    test2 = {name: contrast(corrected, base) for name, base in baselines.items()}
    risk = {d["date"]: d["risk_auroc"] for d in diag if d["memory"] == "selective" and d["date"] in eligible10}
    movement = {d["date"]: d["movement_auroc"] for d in diag if d["memory"] == "selective" and d["date"] in eligible10}
    test1 = contrast(risk, movement)
    auc = {
        schedule: average_by_date(rows, "selective", schedule, area) for schedule in ("fixed", "random", "uncertainty")
    }
    cost_auc = {schedule: average_by_date(rows, "selective", schedule, lambda r: area(r, True)) for schedule in auc}
    test3 = {s: contrast(auc["uncertainty"], auc[s]) for s in ("fixed", "random")}
    cost3 = {s: contrast(cost_auc["uncertainty"], cost_auc[s]) for s in ("fixed", "random")}
    test4 = {}
    for k in (0, 5):
        select = average_by_date(
            rows, "selective", "fixed", lambda r, k=k: r["curves"][k] if len(r["curves"]) > k else None
        )
        for control in ("random", "carry_all", "none"):
            other = average_by_date(
                rows, control, "fixed", lambda r, k=k: r["curves"][k] if len(r["curves"]) > k else None
            )
            test4[f"k{k}_vs_{control}"] = contrast(select, other)
    coverage = {
        d["date"]: d["interval_coverage"] for d in diag if d["memory"] == "selective" and d["date"] in eligible10
    }
    calibration_ok = bool(coverage) and all(0.85 <= v <= 0.95 for v in coverage.values())
    prevented, ungated = {}, {}
    for e in events:
        if e["date"] not in eligible10:
            continue
        value = float(sum(v.get("harmful_proposal", False) for v in e["events"])) / max(len(e["events"]) - 1, 1)
        if e["memory"] == "selective":
            prevented[e["date"]] = float(sum(v.get("harmful_prevented", False) for v in e["events"])) / max(
                len(e["events"]) - 1, 1
            )
        elif e["memory"] == "selective_no_verification":
            ungated[e["date"]] = 0.0 * value
    test5 = contrast(prevented, ungated)
    decision_coverage = average_by_date(rows, "selective", "fixed", lambda r: (r.get("score_10") or {}).get("coverage"))
    test5["coverage_min"] = min(decision_coverage.values()) if decision_coverage else None
    test5["passes"] = test5["passes"] and test5["coverage_min"] is not None and test5["coverage_min"] >= 0.8
    no_mem = average_by_date(rows, "none", "fixed", lambda r: (r.get("score_10") or {}).get("r2"))
    negatives = contrast(corrected, no_mem)
    early_select = average_by_date(rows, "selective", "fixed", lambda r: (r.get("score_10") or {}).get("first5_mse"))
    early_none = average_by_date(rows, "none", "fixed", lambda r: (r.get("score_10") or {}).get("first5_mse"))
    criteria = {
        "V3-1_detect": test1["passes"],
        "V3-2_correct": all(test2[n]["passes"] for n in ("no_recalibration", "previous_block_mean")),
        "V3-3_query_efficiency": all(v["passes"] for v in test3.values()),
        "V3-4_remember": all(v["passes"] for v in test4.values()),
        "V3-5_verify": test5["passes"],
        "V3-6_calibrate_DEV_indication": calibration_ok,
    }
    summary = dict(
        criteria=criteria,
        denominators=dict(
            sessions_with_rows=len({r["date"] for r in rows}),
            sessions_delivering10=len(eligible10),
            primary_diagnostic_dates=sorted(eligible10),
            unevaluable_sessions=json.loads((run / "unevaluable_sessions.json").read_text()),
            note="Below-budget fallback diagnostics remain stored but are excluded from registered k10 comparisons.",
        ),
        test1=test1,
        test2=test2,
        test3=test3,
        information_matched=cost3,
        test4=test4,
        test5=test5,
        interval_coverage=coverage,
        versus_no_retention=negatives,
        early_negative_transfer=contrast(early_select, early_none),
        independent_reconstruction=dict(passed=all(checks), checks=len(checks), maximum_r2_error=max_error),
        validation_executed=False,
        evaluation_executed=False,
        published_baseline_superiority="unevaluable: legacy displacement targets and half-block scoring differ",
        stop_before_validation=True,
    )
    write_json(out / "summary.json", summary)
    table = [
        "| Method / fixed schedule /10 queries | Mean R2 | Mean coverage | Mean harmful-trial share |",
        "|---|---:|---:|---:|",
    ]
    for memory in (
        "none",
        "selective",
        "random",
        "carry_all",
        "most_recent",
        "continual",
        "bias_only",
        "selective_no_verification",
    ):
        r2 = average_by_date(rows, memory, "fixed", lambda r: (r.get("score_10") or {}).get("r2"))
        cov = average_by_date(rows, memory, "fixed", lambda r: (r.get("score_10") or {}).get("coverage"))
        harm = average_by_date(rows, memory, "fixed", lambda r: (r.get("score_10") or {}).get("harmful_share"))
        table.append(
            f"| {memory} | {np.mean(list(r2.values())):.6f} | {np.mean(list(cov.values())):.4f} | {np.mean(list(harm.values())):.4f} |"
        )
    report = [
        "# Gate 3C development results",
        "",
        f"Raw run: `{run.relative_to(ROOT)}`. Analysis: `{out.relative_to(ROOT)}`.",
        "",
        "Real PRI-T DEV recordings in offline replay; simulated end-of-trial target revelation. No counterfactual closed-loop or intention-awareness claim. Source-only settings were frozen before this development pass.",
        "",
        *table,
        "",
        "## Prespecified verdicts",
        "",
        *["- " + k + ": **" + ("met on DEV" if v else "failed or unevaluable") + "**." for k, v in criteria.items()],
        "",
        "Full paired contrasts,10000-resample descriptive intervals, uncertainty by date, negative transfer and reconstruction checks are in `summary.json`. All share one source participant/reference; seeds are not independent subjects.",
        "",
        "Published PRI-T superiority remains unevaluable because its retained reproduction uses different targets and scoring. The source-geometry HMM is a causal comparison variant. RMS-threshold timing remains unresolved.",
        "",
        "Validation/evaluation and all online holdouts remain closed. Every failure is retained; development is not independent confirmation.",
    ]
    (out / "REPORT.md").write_text("\n".join(report) + "\n")
    if not all(checks):
        raise RuntimeError("independent metric reconstruction failed")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    args.run = args.run.resolve()
    out = new_run_dir(ROOT / "results/v3/gate3c_analysis", "artifact_analysis")
    write_json(
        out / "environment.json",
        dict(git=git_state(ROOT), environment=environment(), raw_run=str(args.run), analysis_only=True),
    )
    try:
        summary = analyse(args.run, out)
    except BaseException:
        write_json(out / "status.json", dict(status="failed", traceback=traceback.format_exc(), analysis_only=True))
        raise
    write_json(out / "status.json", dict(status="completed", analysis_only=True))
    print(json.dumps(summary["criteria"]))
    print(out)


if __name__ == "__main__":
    main()
