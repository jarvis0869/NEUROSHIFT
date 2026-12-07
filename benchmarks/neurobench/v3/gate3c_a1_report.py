"""Independent stored-artifact reconstruction and the frozen primary decision."""

from __future__ import annotations

import argparse
import csv
import json
import signal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.neurobench.v3.gate3c_a1 import BASE, CONFIG, ROOT, cpu
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

FAMILIES = {
    "P01": "neural",
    "P02": "affine",
    "P03": "affine",
    "P04": "quadratic",
    "P05": "neural",
    "P06": "full",
    "P07": "full",
}


def score(sse: np.ndarray, sy: np.ndarray, yy: np.ndarray, count: int) -> float | None:
    if count < 2 or np.any(yy - sy**2 / count <= 1e-10):
        return None
    return float(np.mean(1 - sse / (yy - sy**2 / count)))


def independent(case: Path, rows: dict, frozen: dict) -> dict:
    with np.load(case, allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    identity = np.array([[1.0, 0], [0, 1], [0, 0]])
    priors = {
        "P01": np.concatenate([identity, frozen["bs"]]),
        "P02": identity,
        "P03": frozen["theta_source"],
        "P04": np.concatenate([identity, frozen["bq"]]),
        "P05": np.concatenate([identity, frozen["bs"]]),
        "P06": frozen["full_source"],
        "P07": frozen["full_source"],
    }
    maximum, coef_error, checked = 0.0, 0.0, 0
    for arm, family in FAMILIES.items():
        initial = priors[arm]
        if arm not in ("P05", "P06"):
            penalty = np.ones(len(initial))
            if arm in ("P01", "P04"):
                penalty[3:] = 10
            elif arm == "P07":
                penalty[:] = 10
            precision, information = np.diag(penalty), penalty[:, None] * initial
            snapshots = a[arm + "_snapshots"]
            for k in range(len(snapshots)):
                if k:
                    n = int(a[family + "_query_count"][k - 1])
                    if n:
                        precision += a[family + "_query_xx"][k - 1] / (n * float(frozen["noise"]))
                        information += a[family + "_query_xy"][k - 1] / (n * float(frozen["noise"]))
                expected = np.linalg.solve(precision, information)
                err = float(np.max(np.abs(expected - snapshots[k])))
                coef_error = max(coef_error, err)
                np.testing.assert_allclose(expected, snapshots[k], rtol=2e-8, atol=2e-8)
                checked += 1
        else:
            intervals = len(a[family + "_interval_count"])
            snapshots = np.repeat(initial[None, :, :], intervals, axis=0)
        for suffix, field in [("interval", "prequential_r2"), ("future", "future_r2")]:
            if suffix == "interval":
                xx, xy, yy = (a[family + "_interval_" + k] for k in ("xx", "xy", "residual_yy"))
                sse = (
                    np.einsum("tio,tij,tjo->o", snapshots, xx, snapshots)
                    - 2 * np.sum(snapshots * xy, axis=(0, 1))
                    + yy.sum(0)
                )
                sy = a[family + "_interval_sum_y"].sum(0)
                target_yy = a[family + "_interval_yy"].sum(0)
                n = int(a[family + "_interval_count"].sum())
            else:
                m = snapshots[-1]
                xx, xy, yy = (a[family + "_future_" + k] for k in ("xx", "xy", "residual_yy"))
                sse = np.diag(m.T @ xx @ m) - 2 * np.sum(m * xy, axis=0) + yy
                sy, target_yy = a[family + "_future_sum_y"], a[family + "_future_yy"]
                n = int(a[family + "_future_count"])
            recovered, recorded = score(sse, sy, target_yy, n), rows[arm][field]
            if recovered is None or recorded is None:
                assert recovered is recorded
            else:
                maximum = max(maximum, abs(recovered - recorded))
                assert abs(recovered - recorded) <= 2e-8 * max(1, abs(recorded))
            checked += 1
    y, pred = a["candidate_future_y"], a["candidate_future_prediction"]
    if len(y):
        angles = np.degrees(
            np.arccos(np.clip(np.sum(y * pred, axis=1) / np.maximum(np.linalg.norm(pred, axis=1), 1e-12), -1, 1))
        )
        cursor, trial_means = 0, []
        for n in a["candidate_future_trial_counts"]:
            n = int(n)
            if n:
                trial_means.append(float(angles[cursor : cursor + n].mean()))
            cursor += n
        assert cursor == len(y)
        np.testing.assert_allclose(np.mean(trial_means), rows["P01"]["future_angle"], atol=1e-10)
        raw_r2 = score(np.sum((y - pred) ** 2, axis=0), y.sum(0), np.sum(y * y, axis=0), len(y))
        if raw_r2 is not None:
            np.testing.assert_allclose(raw_r2, rows["P01"]["future_r2"], atol=1e-10)
        else:
            assert rows["P01"]["future_r2"] is None
        checked += 2
    for arm in [f"P{i:02}" for i in range(8, 15)]:
        row = rows[arm]
        recovered = score(
            a[arm + "_reference_future_sse"],
            np.asarray(row["future_sum_y"]),
            np.asarray(row["future_sum_yy"]),
            int(row["future_count"]),
        )
        if recovered is not None:
            np.testing.assert_allclose(recovered, row["future_r2"], rtol=2e-8, atol=2e-8)
        else:
            assert row["future_r2"] is None
        checked += 1
    return dict(
        checks=checked,
        maximum_R2_difference=maximum,
        maximum_coefficient_difference=coef_error,
        primary_future_angles="complete prediction/target reconstruction",
        reference_scope="saved SSE and target aggregates; fixed baseline coefficients and code retained",
    )


def indices(n: int, method: str) -> np.ndarray:
    rng = np.random.default_rng(0)
    if method == "iid":
        return rng.integers(0, n, (10000, n))
    starts = rng.integers(0, n, (10000, (n + 4) // 5))
    return ((starts[:, :, None] + np.arange(5)) % n).reshape(10000, -1)[:, :n]


def interval(values: np.ndarray, method: str) -> list:
    samples = values[indices(len(values), method)].mean(1)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def absolute(future: dict, whole: dict, arm: str, dates: list[str], whole_dates: list[str], cfg: dict) -> dict:
    r = np.array([future[d][arm]["future_r2"] for d in dates])
    angle = np.array([future[d][arm]["future_angle"] for d in dates])
    w = np.array([whole[d][arm]["prequential_r2"] for d in whole_dates])
    threshold = cfg["primary"]["absolute"]
    result: dict = dict(
        mean_R2=float(r.mean()),
        median_R2=float(np.median(r)),
        fraction_positive=float(np.mean(r > 0)),
        mean_angle=float(angle.mean()),
        whole_mean_R2=float(w.mean()),
        dates=len(dates),
        whole_dates=len(w),
    )
    checks = [
        result["mean_R2"] >= threshold["mean_R2_min"],
        result["median_R2"] >= threshold["median_R2_min"],
        result["fraction_positive"] >= threshold["fraction_dates_positive_R2_min"],
        result["mean_angle"] <= threshold["mean_trial_angular_error_deg_max"],
    ]
    for method in ["iid", "block5"]:
        result[method] = dict(
            R2_CI=interval(r, method), angle_CI=interval(angle, method), whole_R2_CI=interval(w, method)
        )
        checks.extend(
            [
                result[method]["R2_CI"][0] >= threshold["mean_R2_CI_lower_min"],
                result[method]["angle_CI"][1] <= threshold["angular_error_CI_upper_deg_max"],
                result[method]["whole_R2_CI"][0] > threshold["prequential_session_mean_R2_CI_lower_min"],
            ]
        )
    result["passed"] = all(checks)
    return result


def evaluate(rows: list[dict], cfg: dict, latency_record: dict) -> dict:
    by_date: dict = {}
    for row in rows:
        by_date.setdefault(row["date"], {})[row["arm"]] = row
    dates = [d for d in cfg["data"]["assessment_dates"] if d in by_date and by_date[d]["P01"]["future_eligible"]]
    whole = [
        d
        for d in cfg["data"]["assessment_dates"]
        if d in by_date and by_date[d]["P01"]["queries"] == 10 and by_date[d]["P01"]["prequential_r2"] is not None
    ]
    if len(dates) < 30 or len(whole) < 30:
        return dict(
            status="unevaluable", reason="fewer than30 paired eligible dates", dates=dates, secondary_authorized=False
        )
    arm_ids = [f"P{i:02}" for i in range(1, 15)]
    levels = {a: absolute(by_date, by_date, a, dates, whole, cfg) for a in arm_ids}
    contrasts = {}
    controls = ["P02", "P03", "P04"]
    simpler = [a for a in ["P05", "P06", "P08", "P09", "P11", "P14"] if levels[a]["passed"]]
    for arm in dict.fromkeys(controls + simpler):
        difference = np.array([by_date[d]["P01"]["future_r2"] - by_date[d][arm]["future_r2"] for d in dates])
        record: dict = dict(
            mean_gain=float(difference.mean()),
            iid_CI=interval(difference, "iid"),
            block5_CI=interval(difference, "block5"),
        )
        record["passed"] = bool(record["mean_gain"] >= 0.02 and record["iid_CI"][0] > 0 and record["block5_CI"][0] > 0)
        contrasts[arm] = record
    passed = levels["P01"]["passed"] and all(v["passed"] for v in contrasts.values()) and latency_record["p95_ms"] < 1
    return dict(
        status="passed" if passed else "failed",
        dates=dates,
        whole_dates=whole,
        absolute=levels,
        contrasts=contrasts,
        qualifying_zero_current_feedback_baselines=simpler,
        source_latency=latency_record,
        secondary_authorized=False,
        owner_review_required=True,
        inference_scope="descriptive familiar DEV, one participant, real recordings with simulated target feedback",
    )


def analyse(run: Path, source: Path, out: Path) -> dict:
    cfg = json.loads(CONFIG.read_text())
    rows = json.loads((run / "rows.json").read_text())
    with np.load(source / "models.npz", allow_pickle=False) as loaded:
        frozen = {k: loaded[k] for k in loaded.files}
    audit = {}
    for date in sorted({r["date"] for r in rows}):
        audit[date] = independent(run / (date + ".npz"), {r["arm"]: r for r in rows if r["date"] == date}, frozen)
    write_json(
        out / "independent_audit.json",
        dict(status="passed", dates=audit, total_checks=sum(v["checks"] for v in audit.values())),
    )
    if json.loads((run / "status.json").read_text())["status"] != "completed":
        gate: dict = dict(status="unevaluable", reason="scientific stage did not complete", secondary_authorized=False)
    else:
        gate = evaluate(rows, cfg, json.loads((source / "latency.json").read_text()))
    write_json(out / "gate.json", gate)
    with (out / "session_comparisons.csv").open("w", newline="") as handle:
        fields = [
            "date",
            "arm",
            "queries",
            "prequential_r2",
            "future_r2",
            "future_angle",
            "prequential_angle",
            "future_eligible",
            "trial_count",
            "harmful_trial_share",
            "label_access",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Gate 3C Amendment 1 primary results",
        "",
        "Primary status: **" + gate["status"] + "**.",
        "No secondary stage or protected recording was accessed. All findings are familiar one-participant DEV replay with simulated target feedback.",
        "",
    ]
    if "absolute" in gate:
        report += [
            "| Arm | Mean future R2 | Median future R2 | Mean angular error | Whole-session mean R2 | Absolute floor |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for arm, value in gate["absolute"].items():
            report.append(
                f"| {arm} | {value['mean_R2']:.6f} | {value['median_R2']:.6f} | {value['mean_angle']:.3f} | {value['whole_mean_R2']:.6f} | {value['passed']} |"
            )
        report += [
            "",
            "| Candidate minus control | Gain | IID95% interval | Block595% interval | Pass |",
            "|---|---:|---|---|---|",
        ]
        for arm, value in gate["contrasts"].items():
            report.append(
                f"| P01 minus {arm} | {value['mean_gain']:.6f} | {value['iid_CI']} | {value['block5_CI']} | {value['passed']} |"
            )
        dates = gate["dates"]
        fig, ax = plt.subplots(figsize=(12, 5))
        for arm in ["P01", "P02", "P03", "P04", "P07"]:
            ax.plot(
                range(len(dates)),
                [next(r["future_r2"] for r in rows if r["date"] == d and r["arm"] == arm) for d in dates],
                label=arm,
            )
        ax.axhline(0.2, color="black", linestyle="--", label="absolute floor0.20")
        ax.set(
            xlabel="Chronological eligible DEV date",
            ylabel="Future unit-direction R2",
            title="Real PRI-T recordings; simulated ten-query target feedback",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "future_performance.png", dpi=160)
        plt.close(fig)
        if gate["status"] == "passed":
            recommendation = "The fixed candidate met the primary DEV criteria. Return for owner review before any secondary panel, independent validation or deployment."
        elif gate["absolute"]["P06"]["passed"]:
            recommendation = "Evaluate the fixed source-only full-neural ridge baseline as the simpler foundation; do not infer a need for memory complexity. Further work requires owner review."
        elif gate["absolute"]["P07"]["passed"] and not gate["absolute"]["P01"]["passed"]:
            recommendation = "The matched-feedback full-neural ridge reference meets the absolute floor while the rank-two candidate does not. A separately approved protocol could test that stronger readout; do not switch or retune this candidate."
        else:
            recommendation = "Do not add memory or verification complexity to this failed foundation. Review representation, source transfer and feedback headroom using these fixed controls before approving another algorithm."
        report += ["", "## Recommendation", "", recommendation]
    report += [
        "",
        "## Interpretation and limits",
        "",
        "The primary contains no memory, query-selection comparison or verifier. Those capabilities were not revalidated. Numerical ridge uniqueness and neural prediction do not establish correct human intention. No clinical or closed-loop intervention performance is claimed. Published PRI-T displacement scores remain non-comparable to these unit-direction scores. Fourteen primary arms include privileged references; they are not14 searched architectures. All failed and empty dates remain recorded.",
        "",
        "`independent_audit.json` reconstructs mean-trial updates, coefficient snapshots, sufficient-statistic R2 and complete candidate future angles. Reference-only baselines have aggregate-score verification and retained fit coefficients, not a second raw replay. `gate.json` contains all criteria and both bootstrap methods. Stop for owner review regardless of outcome.",
    ]
    (out / "REPORT.md").write_text("\n".join(report) + "\n")
    return gate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    args = ap.parse_args()
    out = new_run_dir(BASE, "analysis")
    start = 0.0

    def stop(_signum, _frame):
        raise TimeoutError("analysis CPU allocation exhausted")

    signal.signal(signal.SIGPROF, stop)
    signal.setitimer(signal.ITIMER_PROF, 1000)
    try:
        write_json(out / "environment.json", dict(git=git_state(ROOT), environment=environment(), artifact_only=True))
        gate = analyse(args.run.resolve(), args.source.resolve(), out)
        write_json(
            out / "status.json", dict(status="completed", primary_status=gate["status"], secondary_executed=False)
        )
    except BaseException as exc:
        import traceback

        write_json(out / "status.json", dict(status="failed", error=str(exc), traceback=traceback.format_exc()))
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        write_json(out / "resources.json", dict(stage="analysis", cpu_seconds=cpu() - start))
        print(out)


if __name__ == "__main__":
    main()
