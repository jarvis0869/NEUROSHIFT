"""Frozen A2 verdict, independent reconstruction and reports from stored artifacts only."""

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

from benchmarks.neurobench.v3.gate3c_a1_report import absolute, interval
from benchmarks.neurobench.v3.gate3c_a2 import BASE, CONFIG, CONTRACT, OLD, ROOT, cpu
from benchmarks.neurobench.v3.gate3c_a2_audit import ARMS, BUDGETS, audit_run
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json


def evaluate(rows: list[dict], cfg: dict, timing: dict, completed: bool = True) -> dict:
    table: dict = {}
    for row in rows:
        table.setdefault(row["date"], {})[row["arm"]] = row
    dates = cfg["data"]["future_panel_dates"]
    whole = cfg["data"]["whole_panel_dates"]
    actual = [d for d in cfg["data"]["assessment_dates"] if d in table and table[d]["F20"]["future_eligible"]]
    actual_whole = [d for d in cfg["data"]["assessment_dates"] if d in table and table[d]["F20"]["queries"] >= 10]
    valid = all(
        d in table
        and all(table[d][a]["future_r2"] is not None and table[d][a]["future_angle"] is not None for a in ARMS)
        for d in dates
    )
    valid = valid and all(d in table and all(table[d][a]["prequential_r2"] is not None for a in ARMS) for d in whole)
    if not completed or actual != dates or actual_whole != whole or len(dates) < 30 or not valid:
        return dict(
            status="unevaluable",
            reason="incomplete attempt, fixed panel or required score mismatch",
            dates=actual,
            whole_dates=actual_whole,
            owner_review_required=True,
            secondary_authorized=False,
        )
    old_cfg = dict(primary=dict(absolute=cfg["absolute"]))
    arms = ARMS + ["H01", "H07", "H12", "H13"]
    levels = {arm: absolute(table, table, arm, dates, whole, old_cfg) for arm in arms}
    simpler = [a for a in ["F00", "A00", "U00"] if levels[a]["passed"]]
    contrasts = {}
    for arm in dict.fromkeys(["A20", "L20", "Q20", "F10"] + simpler):
        delta = np.array([table[d]["F20"]["future_r2"] - table[d][arm]["future_r2"] for d in dates])
        record: dict = dict(
            mean_gain=float(delta.mean()), iid_CI=interval(delta, "iid"), block5_CI=interval(delta, "block5")
        )
        record["passed"] = bool(record["mean_gain"] >= 0.02 and record["iid_CI"][0] > 0 and record["block5_CI"][0] > 0)
        contrasts[arm] = record
    passed = levels["F20"]["passed"] and all(c["passed"] for c in contrasts.values()) and timing["p95_ms"] < 1
    return dict(
        status="passed" if passed else "failed",
        primary="F20",
        dates=dates,
        whole_dates=whole,
        absolute=levels,
        contrasts=contrasts,
        qualifying_zero_query_controls=simpler,
        source_latency=timing,
        secondary_authorized=False,
        owner_review_required=True,
        scope="one-participant familiar DEV, real recordings with simulated target feedback; no intention verification",
    )


def accounting(run: Path, rows: list[dict], cfg: dict) -> tuple[dict, dict]:
    dates = sorted({r["date"] for r in rows})
    events: list[dict] = []
    timings: dict[str, list[float]] = {}
    conditions: dict[str, float] = {}
    for date in dates:
        d = json.loads((run / (date + "_diagnostics.json")).read_text())
        events.extend(dict(date=date, **e) for e in d["feedback"])
        for family, records in d["learner_events"].items():
            conditions[family] = max(conditions.get(family, 0), max((e["condition"] for e in records), default=0))
            for key in ["gram_ms", "solve_condition_ms", "update_ms", "fold_ms"]:
                timings.setdefault(family + "_" + key, []).extend(e[key] for e in records if key in e)
    summaries: dict = {}
    for name, dateset in [("common_future_44", cfg["data"]["future_panel_dates"]), ("all_scored_53", dates)]:
        summaries[name] = {}
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm and r["date"] in dateset]
            summaries[name][arm] = {
                k: dict(
                    mean=float(np.mean([r[k] for r in subset])),
                    total=float(sum(r[k] for r in subset)),
                    minimum=float(min(r[k] for r in subset)),
                    maximum=float(max(r[k] for r in subset)),
                )
                for k in [
                    "queries",
                    "target_scalars",
                    "target_change_indices",
                    "derived_label_vectors",
                    "compressed_target_payload_bytes",
                    "materialized_label_array_bytes",
                    "duration_seconds",
                ]
            }
    historical: list[tuple[str, int]] = []
    for date in dates:
        d = json.loads((OLD / (date + "_diagnostics.json")).read_text())
        historical.extend((date, e["trial_id"]) for e in d["feedback"])
    acquired = {(e["date"], e["trial_id"]) for e in events}
    assert len(acquired) == len(events)
    account = dict(
        cost_scope="simulated per-policy label access, not newly acquired human feedback; DEV/A1 exposures remain disclosed",
        prefix_summaries=summaries,
        unique_A2_query_union=len(acquired),
        events=events,
        unique_union_with_A1=len(acquired | set(historical)),
        overlap_with_historical_A1_queries=len(acquired & set(historical)),
        newly_used_beyond_A1=len(acquired - set(historical)),
        source_supervision=json.loads((ROOT / cfg["frozen_source"]["source_label_cost_ledger"]).read_text())
        if "source_label_cost_ledger" in cfg["frozen_source"]
        else None,
        source_fits=0,
        historical_memory_acquisition=0,
        privileged_reference_cost="existing derived-label counts retained; scalar/index totals missing, never imputed or information-matched",
    )
    timing = {
        key: dict(
            count=len(values),
            p50_ms=float(np.quantile(values, 0.5)),
            p95_ms=float(np.quantile(values, 0.95)),
            p99_ms=float(np.quantile(values, 0.99)),
        )
        for key, values in timings.items()
        if values
    }
    return account, dict(
        update_latency=timing,
        maximum_penalized_conditions=conditions,
        latency_scope="includes Gram/cross formation, canonical condition check, solve and full-map folding; feature construction and I/O recorded separately",
        zero_jitter=True,
        source_fits=0,
        secondary_experiments=0,
    )


def analyse(run: Path, out: Path) -> dict:
    cfg = json.loads(CONFIG.read_text())
    rows = json.loads((run / "rows.json").read_text()) if (run / "rows.json").exists() else []
    with np.load(ROOT / cfg["frozen_source"]["path"], allow_pickle=False) as f:
        frozen = {k: f[k] for k in f.files}
    audit = audit_run(run, frozen) if rows else dict(status="no_scored_dates", total_checks=0)
    write_json(out / "independent_audit.json", audit)
    completed = json.loads((run / "status.json").read_text())["status"] == "completed"
    timing = json.loads((run / "latency.json").read_text()) if (run / "latency.json").exists() else {}
    gate = evaluate(rows, cfg, timing, completed)
    write_json(out / "gate.json", gate)
    if gate["status"] == "unevaluable":
        (out / "REPORT.md").write_text(
            "# A2 primary unevaluable\n\n"
            + gate["reason"]
            + "\nPreserve the attempt; no retry or retuning. Stop for owner review.\n"
        )
        return gate
    cost, diagnostics = accounting(run, rows, cfg)
    write_json(out / "feedback_accounting.json", cost)
    write_json(out / "numerical_latency.json", diagnostics)
    fields = [
        "date",
        "arm",
        "cap",
        "queries",
        "label_access",
        "prequential_r2",
        "future_r2",
        "future_angle",
        "prequential_angle",
        "harmful_trial_share",
        "count",
        "future_count",
        "target_scalars",
        "target_change_indices",
        "derived_label_vectors",
        "compressed_target_payload_bytes",
        "materialized_label_array_bytes",
        "duration_seconds",
    ]
    with (out / "session_comparisons.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text = (
        "# Gate 3C Amendment 2 primary results\n\nPrimary F20 status: **"
        + gate["status"]
        + "**. All results are familiar one-participant DEV replay with simulated task-target feedback. No source fit, memory, verifier, detector or protected-recording access occurred.\n\n"
    )
    text += "| Arm | Mean future R² | Median R² | Positive dates | Angle degrees | Whole R² | Absolute floor |\n|---|---:|---:|---:|---:|---:|---|\n"
    for arm, m in gate["absolute"].items():
        text += f"| {arm} | {m['mean_R2']:.6f} | {m['median_R2']:.6f} | {m['fraction_positive']:.3f} | {m['mean_angle']:.3f} | {m['whole_mean_R2']:.6f} | {m['passed']} |\n"
    text += "\n| F20 minus control | Mean gain | IID 95% | Block-five 95% | Pass |\n|---|---:|---|---|---|\n"
    for arm, c in gate["contrasts"].items():
        text += f"| {arm} | {c['mean_gain']:.6f} | {c['iid_CI']} | {c['block5_CI']} | {c['passed']} |\n"
    text += "\nAll six budget points use the same44 dates and future trials101 onward. Whole-session results use the fixed52-date panel. The F10 washout is longer than F20; quantity and feedback recency are coupled. The curve is diagnostic and no smaller point can rescue a failed F20. H01/H07/H12/H13 are copied archival A1 results, not new fits; privileged H12/H13 are not information-matched.\n\n"
    text += "| Full-neural budget | Mean target scalars | Mean change indices | Mean derived vectors | Mean materialized label bytes |\n|---|---:|---:|---:|---:|\n"
    for k in BUDGETS:
        c = cost["prefix_summaries"]["common_future_44"][f"F{k:02}"]
        text += f"| {k} | {c['target_scalars']['mean']:.3f} | {c['target_change_indices']['mean']:.3f} | {c['derived_label_vectors']['mean']:.3f} | {c['materialized_label_array_bytes']['mean']:.1f} |\n"
    text += f"\nIndependent reconstruction passed {audit['total_checks']} checks; maximum R² difference {audit['maximum_R2_difference']:.6g}, maximum coefficient difference {audit['maximum_coefficient_difference']:.6g}. Complete future metrics and paid direction/validity digests were reconstructed; whole-session R² uses shared score-interval sufficient statistics. No second raw replay was performed.\n"
    text += f"\nSource-only folded inference p95 was {timing['p95_ms']:.6f} ms/bin. Full-neural update timing: {diagnostics['update_latency'].get('full_update_ms')}. This includes solve/condition checks and folding; it does not certify hardware scheduling or real-time feedback deadlines. Condition maxima: {diagnostics['maximum_penalized_conditions']}. Full machine diagnostics are in numerical_latency.json.\n"
    text += "\nOriginal absolute thresholds and both bootstrap methods remain conjunctive. Full intervals and every criterion are retained in gate.json. No outlier was removed, no penalty or prior was changed and no result is independent validation. Unit cursor-to-target prediction does not verify human intention. Published displacement scores are not comparable superiority evidence. No novelty, clinical or reliable autonomous-correction claim follows. Accurate decoding remains a prerequisite for the larger NeuroShift ambition, not its completion.\n\nStop for owner review regardless of verdict. Do not retune, add feedback budgets, access protected data or run another family.\n"
    (out / "REPORT.md").write_text(text)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for family, label in [("F", "Full neural"), ("A", "Source affine")]:
        means = [gate["absolute"][f"{family}{k:02}"]["mean_R2"] for k in BUDGETS]
        axes[0].plot(BUDGETS, means, marker="o", label=label)
        payload = [
            cost["prefix_summaries"]["common_future_44"][f"{family}{k:02}"]["target_scalars"]["mean"] for k in BUDGETS
        ]
        axes[1].plot(payload, means, marker="o", label=label)
    for ax in axes:
        ax.axhline(0.2, color="black", ls="--", label="Registered mean floor")
        ax.set_ylabel("Mean future R²")
        ax.legend()
    axes[0].set_xlabel("Paid queries")
    axes[1].set_xlabel("Mean actual target-coordinate scalars")
    fig.suptitle("PRI-T DEV real recordings, simulated feedback; identical future bins")
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=160)
    plt.close(fig)
    return gate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(BASE.resolve()) or not run.name.endswith("_primary"):
        raise PermissionError("not an A2 primary run")
    if list(BASE.glob("*_analysis")):
        raise RuntimeError("artifact analysis already attempted; preserve all outcomes")
    from neuroshift.v3.data import sha256

    contract = json.loads(CONTRACT.read_text())
    for name, digest in contract["bound_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("execution-bound analysis input changed: " + name)
    if git_state(ROOT)["dirty"]:
        raise RuntimeError("commit the raw primary artifacts before independent analysis")
    out = new_run_dir(BASE, "analysis")
    started = cpu()
    signal.signal(signal.SIGPROF, lambda *_: (_ for _ in ()).throw(TimeoutError("analysis CPU allocation exhausted")))
    signal.setitimer(signal.ITIMER_PROF, max(0.001, 1000 - cpu()))
    write_json(
        out / "environment.json",
        dict(git=git_state(ROOT), environment=environment(), run=str(run), contract=str(CONTRACT)),
    )
    try:
        gate = analyse(run, out)
        write_json(
            out / "status.json", dict(status="completed", primary_status=gate["status"], owner_review_required=True)
        )
    except BaseException as exc:
        import traceback

        write_json(out / "status.json", dict(status="failed", error=str(exc), traceback=traceback.format_exc()))
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        write_json(
            out / "resources.json",
            dict(
                stage="analysis",
                cpu_seconds=cpu() - started,
                engineering_reserve_charged_once=1600,
                source_fits=0,
                raw_recordings_opened=0,
                secondary_experiments=0,
            ),
        )
        print(out)


if __name__ == "__main__":
    main()
