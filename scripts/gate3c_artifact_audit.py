"""Independent artifact reconstruction, descriptive tables and scientific figures; no fits."""

import argparse
import csv
import json
import resource
import time
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.neurobench.v3.gate3c_report import average_by_date, contrast, reconstruct


def analyse(run: Path, out: Path) -> dict:
    start = time.monotonic()
    status = json.loads((run / "status.json").read_text())
    partial = status["status"] != "completed"
    rows = json.loads((run / ("rows_partial.json" if partial else "rows.json")).read_text())
    diag = json.loads((run / ("diagnostics_partial.json" if partial else "diagnostics.json")).read_text())
    events = json.loads((run / ("events_partial.json" if partial else "events.json")).read_text())
    cfg = json.loads((run / "config.json").read_text())
    checks = []
    errors = []
    trial_cache = {}
    checked_profiles = 0
    for r in rows:
        if "coefficients" not in r:
            continue
        date = r["date"]
        if date not in trial_cache:
            trial_cache[date] = np.load(run / (date + "_trial_stats.npz"))
        s = trial_cache[date]
        coeff = np.array(r["coefficients"])
        n = len(s["ids"])
        den = s["yy"].sum(0) - s["sum_y"].sum(0) ** 2 / s["count"].sum()
        future = np.arange(n) >= 100
        for k, t in enumerate(coeff):
            value = reconstruct(s, t, future)
            stored = r["curves"][k]
            checks.append(
                (value is None and stored is None)
                or (value is not None and stored is not None and abs(value - stored) < 1e-9)
            )
        for k in [0, 5, 10]:
            score = r.get("score_" + str(k))
            if score is None:
                continue
            theta = coeff[np.minimum(np.arange(n) // 5, k)]
            sse = np.empty((n, 2))
            for j in range(2):
                t = theta[:, :, j]
                sse[:, j] = (
                    (np.matmul(s["xx"], t[:, :, None])[:, :, 0] * t).sum(1)
                    - 2 * (t * s["xy"][:, :, j]).sum(1)
                    + s["yy"][:, j]
                )
            r2 = float(np.mean(1 - sse.sum(0) / den)) if (den > 1e-10).all() else None
            checks.append(
                r2 is None
                and score["r2"] is None
                or r2 is not None
                and score["r2"] is not None
                and abs(r2 - score["r2"]) < 1e-9
            )
            if r2 is not None:
                errors.append(abs(r2 - score["r2"]))
            cov = float((np.linalg.norm(theta - np.r_[np.eye(2), np.zeros((1, 2))], axis=(1, 2)) > 1e-8).mean())
            checks.append(abs(cov - score["coverage"]) < 1e-12)
            mse = float(sse[:5].sum() / (2 * s["count"][:5].sum()))
            checks.append(abs(mse - score["first5_mse"]) < 1e-9)
            checked_profiles += 1
    # Independently reconstruct AUROC and joint coverage from retained diagnostics.
    for d in diag:
        angle = np.array(d["angular_error"])
        ok = np.isfinite(angle)
        label = angle[ok] > np.quantile(angle[ok], 0.75)
        for key, stored in [("risk", "risk_auroc"), ("movement", "movement_auroc")]:
            checks.append(abs(roc_auc_score(label, np.array(d[key])[ok]) - d[stored]) < 1e-12)
        checks.append(abs(sum(d["covered"]) / sum(d["interval_total"]) - d["interval_coverage"]) < 1e-12)
    # Fixed schedules have exactly five completed eligible trials per opportunity.
    for e in events:
        date = e["date"]
        s = trial_cache[date]
        offsets = []
        for q, v in enumerate(e["events"]):
            i = (q + 1) * 5 - 1
            checks.append(int(s["ids"][i]) == v["trial"])
            offsets.append(v["available"] - int(s["end"][i]) + 1)
            checks.append(v["effective_after"] >= v["available"])
            if i + 1 < len(s["start"]):
                checks.append(int(s["start"][i + 1]) + offsets[-1] > v["effective_after"])
        checks.append(len(set(offsets)) <= 1)
    reads = json.loads((run / "read_log.json").read_text())
    checks.append([r["date"] for r in reads] == cfg["development_dates"][: len(reads)])
    completed = sorted({r["date"] for r in rows})
    if partial:
        checks.append(completed == cfg["development_dates"][: len(completed)])
    else:
        omitted = json.loads((run / "unevaluable_sessions.json").read_text())
        skipped = {r["date"] for r in omitted}
        checks.append(completed == [date for date in cfg["development_dates"] if date not in skipped])
        checks.append(len(reads) == len(cfg["development_dates"]))
    checks.append(all(r["split"] == "DEV" for r in reads))
    methods = {}
    session = []
    select = average_by_date(rows, "selective", "fixed", lambda r: (r.get("score_10") or {}).get("r2"))
    for memory in [
        "none",
        "selective",
        "random",
        "carry_all",
        "most_recent",
        "continual",
        "bias_only",
        "selective_no_verification",
    ]:
        m = {
            key: average_by_date(rows, memory, "fixed", lambda r, key=key: (r.get("score_10") or {}).get(key))
            for key in ["r2", "coverage", "harmful_share", "first5_mse"]
        }
        methods[memory] = {
            "sessions_at10": len(m["r2"]),
            "means": {k: float(np.mean(list(v.values()))) for k, v in m.items()},
            "selective_minus_method": contrast(select, m["r2"]),
        }
        for date in m["r2"]:
            session.append({"date": date, "method": memory, **{key: values.get(date) for key, values in m.items()}})
    for name in rows[0]["baseline"]:
        values = average_by_date(rows, "selective", "fixed", lambda r, name=name: r["baseline"][name])
        methods[name] = {
            "means": {"r2": float(np.mean(list(values.values())))},
            "selective_minus_method": contrast(select, values),
        }
        session.extend({"date": date, "method": name, "r2": v} for date, v in values.items())
    pseudo = {r["date"]: r["score_0"]["r2"] for r in rows if r["memory"] == "pseudo_inferred"}
    methods["pseudo_inferred"] = {
        "means": {"r2": float(np.mean(list(pseudo.values())))},
        "selective_minus_method": contrast(select, pseudo),
    }
    session.extend({"date": date, "method": "pseudo_inferred", "r2": value} for date, value in pseudo.items())
    with (out / "session_comparisons.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "method", "r2", "coverage", "harmful_share", "first5_mse"])
        writer.writeheader()
        writer.writerows(session)
    coverage = {m: {d["date"]: d["interval_coverage"] for d in diag if d["memory"] == m} for m in ["none", "selective"]}
    fig, ax = plt.subplots(figsize=(8, 4))
    for schedule in ["fixed", "random", "uncertainty"]:
        vals = []
        for k in range(21):
            by = average_by_date(
                rows,
                "selective",
                schedule,
                lambda r, k=k: (
                    r["curves"][k] - r["curves"][0]
                    if len(r["curves"]) > k and r["curves"][k] is not None and r["curves"][0] is not None
                    else None
                ),
            )
            vals.append(np.mean(list(by.values())))
        ax.plot(range(21), vals, label=schedule, marker=".", ms=3)
    ax.set(
        xlabel="Revealed completed trials",
        ylabel="Mean future-segment R2 gain over k=0",
        title="Incomplete DEV replay: simulated target feedback, descriptive only"
        if partial
        else "Real DEV replay: simulated target feedback",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "feedback_curves.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    dates = sorted(coverage["selective"])
    for m in coverage:
        ax.plot(range(len(dates)), [coverage[m][d] for d in dates], label=m)
    ax.axhspan(0.85, 0.95, alpha=0.15, color="green", label="Registered acceptable interval")
    ax.set(
        xlabel="Chronological DEV session",
        ylabel="Joint-bin interval coverage",
        title="Frozen source factor, real recordings in offline replay",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=180)
    plt.close(fig)
    # Query count, coordinate payload and derived bin labels are distinct units.
    info = []
    for schedule in ["fixed", "random", "uncertainty"]:
        selected = [r for r in rows if r["memory"] == "selective" and r["schedule"] == schedule]
        info.append(
            {
                "schedule": schedule,
                "mean_actual_delivered_queries": float(np.mean([r["delivered_queries"] for r in selected])),
                "sessions_delivering20": len({r["date"] for r in selected if r["delivered_queries"] == 20}),
                "mean_coordinate_scalars_at_delivered_cap20": float(np.mean([r["target_scalars"] for r in selected])),
                "mean_derived_label_vectors_at_delivered_cap20": float(
                    np.mean([r["derived_label_vectors"] for r in selected])
                ),
                "historical_library_queries_min": min(r["historical_library_queries"] for r in selected),
                "historical_library_queries_max": max(r["historical_library_queries"] for r in selected),
                "retrieval_applied_sessions": len({r["date"] for r in selected if r["memory_sessions"]}),
            }
        )
    record = {
        "passed": all(checks),
        "checks": len(checks),
        "profiles_reconstructed": checked_profiles,
        "maximum_whole_profile_r2_error": max(errors),
        "recordings_read": len(reads),
        "completed_sessions": len(completed),
        "partial_run": partial,
        "registered_gate_verdict": "unevaluable: interrupted execution" if partial else "see frozen primary report",
        "rows": len(rows),
        "methods": methods,
        "feedback_information": info,
        "coverage_by_date": coverage,
        "cpu_seconds": resource.getrusage(resource.RUSAGE_SELF).ru_utime
        + resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        "wall_seconds": time.monotonic() - start,
        "supersedes": (
            "20261207T015000Z_partial_audit field labels: means use actual delivered budgets up to20, not necessarily20"
        ),
        "data_access": "stored DEV artifacts only; no raw recordings or model fits",
    }
    (out / "independent_audit.json").write_text(json.dumps(record, indent=2))
    assert all(checks), "Artifact audit failed; preserve all outputs and investigate without retuning"
    print(
        json.dumps(
            {
                k: record[k]
                for k in ["passed", "checks", "profiles_reconstructed", "maximum_whole_profile_r2_error", "rows"]
            }
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    analyse(args.run, args.output)
